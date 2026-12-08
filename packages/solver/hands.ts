import {
    HAND_JOINT_COUNT,
    HAND_JOINT_PARENTS,
    LEFT_HAND_REST_DIRECTIONS,
    RIGHT_HAND_REST_DIRECTIONS,
    type CaptureHand,
    type HandFrame,
    type JointState,
} from '@/schema';
import { MathUtils, Matrix4, Quaternion, Vector3 } from 'three';
import { continueQuaternion, readPoint } from './aim';

export type Side = 'left' | 'right';

const HOLD_SECONDS = 0.3; // a lost hand keeps its shape this long
const RELAX_SECONDS = 0.4; // then takes this long to relax
const RETURN_SECONDS = 0.15; // and this long to rejoin tracking
const SKIP_SECONDS = 0.2; // the tracker may skip frames, so a hand isn't lost until this long

const degrees = (value: number) => (value * Math.PI) / 180;

/** MediaPipe's landmark for each joint: the wrist is 0, then four per finger from the base. */
const landmarkOf = (joint: number) => 1 + Math.floor(joint / 3) * 4 + (joint % 3);

interface Limit {
    curl: [number, number]; // towards the palm is positive
    spread: number; // either side
}

/** Fingers bend mostly one way. These stop noise from bending them backwards or sideways. */
const FINGER_LIMITS: readonly Limit[] = [
    { curl: [degrees(-20), degrees(95)], spread: degrees(25) },
    { curl: [degrees(-5), degrees(110)], spread: degrees(5) },
    { curl: [degrees(-5), degrees(90)], spread: degrees(5) },
];
const THUMB_LIMITS: readonly Limit[] = [
    { curl: [degrees(-30), degrees(60)], spread: degrees(45) },
    { curl: [degrees(-10), degrees(70)], spread: degrees(15) },
    { curl: [degrees(-15), degrees(90)], spread: degrees(10) },
];
const limitOf = (joint: number) => (joint < 3 ? THUMB_LIMITS : FINGER_LIMITS)[joint % 3]!;

/** A loose, slightly curled hand, as curl angles per joint. */
const RELAXED_CURL = [10, 10, 10, 15, 25, 15, 18, 28, 15, 20, 30, 15, 22, 30, 15].map(degrees);

/** The palm faces -Y in the T-pose, for both hands. */
const PALM = new Vector3(0, -1, 0);

export interface HandSolution {
    frame: HandFrame;
    /** The palm's world rotation when the hand is measured, for the body's wrist. */
    palm: Quaternion | null;
}

/** Each bone's rest direction, from a joint to its child, or on to the fingertip for the last. */
function boneDirections(side: Side): Vector3[] {
    const rest = side === 'left' ? LEFT_HAND_REST_DIRECTIONS : RIGHT_HAND_REST_DIRECTIONS;
    return Array.from({ length: HAND_JOINT_COUNT }, (_, joint) => {
        const child = joint % 3 === 2 ? joint : joint + 1;
        return new Vector3(...rest[child]!);
    });
}

/** Splits a direction into curl and spread around a rest direction, as in `Limit`. */
function decompose(rest: Vector3, direction: Vector3): { curl: number; spread: number } {
    const side = rest.clone().cross(PALM).normalize();
    const towardsPalm = side.clone().cross(rest).normalize();
    return {
        curl: Math.atan2(direction.dot(towardsPalm), direction.dot(rest)),
        spread: Math.asin(MathUtils.clamp(direction.dot(side), -1, 1)),
    };
}

function compose(rest: Vector3, curl: number, spread: number): Vector3 {
    const side = rest.clone().cross(PALM).normalize();
    const towardsPalm = side.clone().cross(rest).normalize();
    return rest
        .clone()
        .multiplyScalar(Math.cos(curl) * Math.cos(spread))
        .addScaledVector(towardsPalm, Math.sin(curl) * Math.cos(spread))
        .addScaledVector(side, Math.sin(spread));
}

/** The palm's world rotation: wrist to middle finger along ±X (left/right hand), pinky to index towards +Z. */
export function palmRotation(points: Float32Array, side: Side): Quaternion | null {
    const wrist = readPoint(points, 0);
    const forward = readPoint(points, 9).sub(wrist);
    const thumbSide = readPoint(points, 5).sub(readPoint(points, 17));
    if (forward.lengthSq() < 1e-10) return null;
    forward.normalize();
    thumbSide.addScaledVector(forward, -thumbSide.dot(forward));
    if (thumbSide.lengthSq() < 1e-10) return null;
    thumbSide.normalize();
    const x = side === 'left' ? forward : forward.clone().negate();
    const y = thumbSide.clone().cross(x);
    return new Quaternion().setFromRotationMatrix(new Matrix4().makeBasis(x, y, thumbSide));
}

/** Local rotations for a hand shaped by curl and spread angles per joint. */
function shapeHand(side: Side, angles: (joint: number) => { curl: number; spread: number }): Float32Array {
    const bones = boneDirections(side);
    const rotations = new Float32Array(HAND_JOINT_COUNT * 4);
    for (let joint = 0; joint < HAND_JOINT_COUNT; joint++) {
        const { curl, spread } = angles(joint);
        const rest = bones[joint]!;
        new Quaternion().setFromUnitVectors(rest, compose(rest, curl, spread)).toArray(rotations, joint * 4);
    }
    return rotations;
}

/** The hand that hidden hands relax into. */
export function relaxedHand(side: Side): Float32Array {
    return shapeHand(side, (joint) => ({ curl: RELAXED_CURL[joint]!, spread: 0 }));
}

/** 21 hand points to 15 finger rotations relative to the palm, within finger limits. A lost hand holds, then relaxes. */
export class HandSolver {
    private readonly bones: Vector3[];
    private readonly relaxed: Float32Array;
    private readonly output = Array.from({ length: HAND_JOINT_COUNT }, () => new Quaternion());
    private readonly from = Array.from({ length: HAND_JOINT_COUNT }, () => new Quaternion());
    private state: JointState = 'inferred';
    private since = -Infinity;
    private fade = 0;
    private lastSeen = -Infinity;
    private lastScore = 0;
    private lastMeasured: Quaternion[] | null = null;
    private lastPalm: Quaternion | null = null;

    constructor(private readonly side: Side) {
        this.bones = boneDirections(side);
        this.relaxed = relaxedHand(side);
        this.output.forEach((rotation, joint) => rotation.fromArray(this.relaxed, joint * 4));
    }

    /** Finger rotations relative to the palm, from tracked points. */
    measure(points: Float32Array): { rotations: Quaternion[]; palm: Quaternion } | null {
        const palm = palmRotation(points, this.side);
        if (!palm) return null;
        const toPalm = palm.clone().invert();
        const world: Quaternion[] = [];
        const rotations: Quaternion[] = [];
        for (let joint = 0; joint < HAND_JOINT_COUNT; joint++) {
            const parent = HAND_JOINT_PARENTS[joint]!;
            const parentRotation = parent < 0 ? new Quaternion() : world[parent]!;
            const from = readPoint(points, landmarkOf(joint));
            const to = readPoint(points, landmarkOf(joint) + 1);
            const direction = to.sub(from).applyQuaternion(toPalm);
            if (direction.lengthSq() < 1e-12) return null;
            // Into the parent's frame, where the bone's rest direction is fixed.
            const local = direction.normalize().applyQuaternion(parentRotation.clone().invert());
            const rest = this.bones[joint]!;
            const { curl, spread } = decompose(rest, local);
            const limit = limitOf(joint);
            const limited = compose(
                rest,
                MathUtils.clamp(curl, limit.curl[0], limit.curl[1]),
                MathUtils.clamp(spread, -limit.spread, limit.spread),
            );
            const rotation = new Quaternion().setFromUnitVectors(rest, limited);
            rotations.push(rotation);
            world.push(parentRotation.clone().multiply(rotation));
        }
        return { rotations, palm };
    }

    /** A missing hand keeps its last measurement for a moment, since the tracker may skip frames. */
    update(t: number, hand: CaptureHand | undefined): HandSolution {
        let measured: Quaternion[] | null = null;
        let palm: Quaternion | null = null;
        if (hand) {
            const result = this.measure(hand.landmarks.pos3d);
            if (result) {
                measured = result.rotations;
                palm = result.palm;
                this.lastSeen = t;
                this.lastScore = hand.landmarks.conf[0]!; // the whole hand's score
                this.lastMeasured = measured;
                this.lastPalm = palm;
            }
        } else if (this.lastMeasured && t - this.lastSeen < SKIP_SECONDS) {
            measured = this.lastMeasured;
            palm = this.lastPalm;
        }

        const next: JointState = measured ? 'observed' : t - this.lastSeen < HOLD_SECONDS ? 'persisted' : 'inferred';
        if (next !== this.state) {
            this.from.forEach((rotation, joint) => rotation.copy(this.output[joint]!));
            this.since = t;
            this.fade = next === 'observed' ? RETURN_SECONDS : next === 'inferred' ? RELAX_SECONDS : 0;
            this.state = next;
        }

        const progress = this.fade > 0 ? MathUtils.smoothstep(t - this.since, 0, this.fade) : 1;
        const localRots = new Float32Array(HAND_JOINT_COUNT * 4);
        for (let joint = 0; joint < HAND_JOINT_COUNT; joint++) {
            const target =
                next === 'observed'
                    ? measured![joint]!
                    : next === 'persisted'
                        ? this.from[joint]!
                        : new Quaternion().fromArray(this.relaxed, joint * 4);
            const output = this.from[joint]!.clone().slerp(target, progress).normalize();
            this.output[joint]!.copy(continueQuaternion(output, this.output[joint]!));
            this.output[joint]!.toArray(localRots, joint * 4);
        }

        const confidence =
            next === 'observed'
                ? this.lastScore
                : next === 'persisted'
                    ? this.lastScore * (1 - (t - this.lastSeen) / HOLD_SECONDS)
                    : 0;
        return {
            frame: { localRots, srcs: next, conf: MathUtils.clamp(confidence, 0, 1) },
            palm: next === 'observed' ? palm : null,
        };
    }
}
