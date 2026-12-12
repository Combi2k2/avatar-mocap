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
import { readPoint } from './rotation';

export type Side = 'left' | 'right';

const HOLD_SECONDS = 0.3;       // a missing hand keeps its last measurement this long (the tracker skips frames)
const RELAX_SECONDS = 0.4;      // then takes this long to relax
const RETURN_SECONDS = 0.15;    // and this long to rejoin tracking

const degrees = (value: number) => (value * Math.PI) / 180;

/** MediaPipe's landmark for each joint: the wrist is 0, then four per finger from the base. */
const landmarkOf = (joint: number) => 1 + Math.floor(joint / 3) * 4 + (joint % 3);

interface Limit {
    curl: [number, number]; // towards the palm is positive
    spread: number;         // either side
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

const RELAX_CURL = [10, 10, 10, 15, 25, 15, 18, 28, 15, 20, 30, 15, 22, 30, 15].map(degrees);   // curl angles for each joint, from the palm to the fingertip
const TPOSE_PALM = new Vector3(0, -1, 0);   //  The palm faces -Y in the T-pose for both hands.

export interface HandSolution {
    frame: HandFrame;
    palm: Quaternion | null;    // world rotation of the palm (in case it is visible)
}

/** Each bone's direction in its parent's frame: towards its child, or on to the fingertip for the last. */
function localDirs(side: Side): Vector3[] {
    const rest = side === 'left' ? LEFT_HAND_REST_DIRECTIONS : RIGHT_HAND_REST_DIRECTIONS;
    return Array.from({ length: HAND_JOINT_COUNT }, (_, joint) => {
        const child = joint % 3 === 2 ? joint : joint + 1;
        return new Vector3(...rest[child]!);
    });
}

/** How far `localAim` is curled and spread away from `localDir`, as in `Limit`. */
function measureBend(localDir: Vector3, localAim: Vector3): { curl: number; spread: number } {
    const spreadDir = localDir.clone().cross(TPOSE_PALM).normalize();
    const curlDir = spreadDir.clone().cross(localDir).normalize();
    return {
        curl: Math.atan2(localAim.dot(curlDir), localAim.dot(localDir)),
        spread: Math.asin(MathUtils.clamp(localAim.dot(spreadDir), -1, 1)),
    };
}

/** `localDir` curled and spread by these angles; the inverse of `measureBend`. */
function bend(localDir: Vector3, curl: number, spread: number): Vector3 {
    const spreadDir = localDir.clone().cross(TPOSE_PALM).normalize();
    const curlDir = spreadDir.clone().cross(localDir).normalize();
    return localDir.clone()
        .multiplyScalar(Math.cos(curl) * Math.cos(spread))
        .addScaledVector(curlDir, Math.sin(curl) * Math.cos(spread))
        .addScaledVector(spreadDir, Math.sin(spread));
}

/** The palm's world rotation: wrist to middle finger along ±X (left/right hand), pinky to index towards +Z. */
function palmRotation(points: Float32Array, side: Side): Quaternion | null {
    const wrist = readPoint(points, 0);
    const fwd = readPoint(points, 9).sub(wrist);                          // wrist to middle finger
    const thumbDir = readPoint(points, 5).sub(readPoint(points, 17));     // pinky to index
    if (fwd.lengthSq() < 1e-10) return null;
    fwd.normalize();
    thumbDir.addScaledVector(fwd, -thumbDir.dot(fwd));
    if (thumbDir.lengthSq() < 1e-10) return null;
    thumbDir.normalize();
    const x = side === 'left' ? fwd : fwd.clone().negate();
    const y = thumbDir.clone().cross(x);
    return new Quaternion().setFromRotationMatrix(new Matrix4().makeBasis(x, y, thumbDir));
}

/** Local rotations of the loose hand that hidden hands relax into. */
function relaxedHand(side: Side): Float32Array {
    const dirs = localDirs(side);
    const localRots = new Float32Array(HAND_JOINT_COUNT * 4);
    for (let joint = 0; joint < HAND_JOINT_COUNT; joint++) {
        const localDir = dirs[joint]!;
        new Quaternion().setFromUnitVectors(localDir, bend(localDir, RELAX_CURL[joint]!, 0)).toArray(localRots, joint * 4);
    }
    return localRots;
}

/** 21 hand points to 15 finger rotations relative to the palm, within finger limits. A lost hand holds, then relaxes. */
export class HandSolver {
    private readonly localDirs: Vector3[];
    private readonly relaxedRots: Float32Array;
    private readonly outRots = Array.from({ length: HAND_JOINT_COUNT }, () => new Quaternion());
    private readonly fadeFrom = Array.from({ length: HAND_JOINT_COUNT }, () => new Quaternion());
    private tracking = false;       // measured or held, rather than relaxing
    private fadeStart = -Infinity;
    private fadeSeconds = 0;
    private lastSeen = -Infinity;
    private lastScore = 0;
    private lastRots: Quaternion[] | null = null;
    private lastPalm: Quaternion | null = null;

    constructor(private readonly side: Side) {
        this.localDirs = localDirs(side);
        this.relaxedRots = relaxedHand(side);
        this.outRots.forEach((rot, joint) => rot.fromArray(this.relaxedRots, joint * 4));
    }

    /** Finger rotations relative to the palm, from tracked points. */
    measure(points: Float32Array): { localRots: Quaternion[]; palm: Quaternion } | null {
        const palm = palmRotation(points, this.side);
        if (!palm) return null;
        const toPalm = palm.clone().invert();
        const palmRots: Quaternion[] = [];     // each joint relative to the palm
        const localRots: Quaternion[] = [];    // each joint relative to its parent
        for (let joint = 0; joint < HAND_JOINT_COUNT; joint++) {
            const parent = HAND_JOINT_PARENTS[joint]!;
            const parentRot = parent < 0 ? new Quaternion() : palmRots[parent]!;
            const jointPos = readPoint(points, landmarkOf(joint));
            const childPos = readPoint(points, landmarkOf(joint) + 1);
            const palmAim = childPos.sub(jointPos).applyQuaternion(toPalm);
            if (palmAim.lengthSq() < 1e-12) return null;
            const localAim = palmAim.normalize().applyQuaternion(parentRot.clone().invert());
            const localDir = this.localDirs[joint]!;
            const { curl, spread } = measureBend(localDir, localAim);
            const limit = limitOf(joint);
            const clampedAim = bend(
                localDir,
                MathUtils.clamp(curl, limit.curl[0], limit.curl[1]),
                MathUtils.clamp(spread, -limit.spread, limit.spread),
            );
            const localRot = new Quaternion().setFromUnitVectors(localDir, clampedAim);
            localRots.push(localRot);
            palmRots.push(parentRot.clone().multiply(localRot));
        }
        return { localRots, palm };
    }

    /** A missing hand keeps its last measurement for `HOLD_SECONDS`, then relaxes. */
    update(t: number, hand: CaptureHand | undefined): HandSolution {
        const measured = hand ? this.measure(hand.landmarks.pos3d) : null;
        if (measured) {
            this.lastSeen = t;
            this.lastScore = hand!.landmarks.conf[0]!; // the whole hand's score
            this.lastRots = measured.localRots;
            this.lastPalm = measured.palm;
        }
        const held = !measured && this.lastRots !== null && t - this.lastSeen < HOLD_SECONDS;
        const state: JointState = measured ? 'observed' : held ? 'persisted' : 'inferred';

        // Fade only between tracking (measured or held) and relaxing, not across skipped frames.
        const tracking = state !== 'inferred';
        if (tracking !== this.tracking) {
            this.fadeFrom.forEach((rot, joint) => rot.copy(this.outRots[joint]!));
            this.fadeStart = t;
            this.fadeSeconds = tracking ? RETURN_SECONDS : RELAX_SECONDS;
            this.tracking = tracking;
        }

        const progress = MathUtils.smoothstep(t - this.fadeStart, 0, this.fadeSeconds);
        const localRots = new Float32Array(HAND_JOINT_COUNT * 4);
        for (let joint = 0; joint < HAND_JOINT_COUNT; joint++) {
            const target = tracking ? this.lastRots![joint]! : new Quaternion().fromArray(this.relaxedRots, joint * 4);
            const rot = this.fadeFrom[joint]!.clone().slerp(target, progress).normalize();
            if (rot.dot(this.outRots[joint]!) < 0) rot.set(-rot.x, -rot.y, -rot.z, -rot.w); // q and -q match; keep last frame's sign
            this.outRots[joint]!.copy(rot);
            rot.toArray(localRots, joint * 4);
        }

        const conf =
            state === 'observed'
                ? this.lastScore
                : state === 'persisted'
                    ? this.lastScore * (1 - (t - this.lastSeen) / HOLD_SECONDS)
                    : 0;
        return {
            frame: { localRots, srcs: state, conf: MathUtils.clamp(conf, 0, 1) },
            palm: tracking ? this.lastPalm : null,
        };
    }
}
