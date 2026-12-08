import {
    BLENDSHAPE_COUNT,
    forwardKinematics,
    JOINT_COUNT,
    JOINT_INDEX,
    JOINT_NAMES,
    JOINT_PARENTS,
    type CaptureBody,
    type CaptureFrame,
    type JointName,
    type JointState,
    type MotionFrame,
    type Skeletons,
    IDENTITY,
    vecAt,
} from '@/schema';
import { MathUtils, Quaternion, Vector3 } from 'three';
import { HandSolver, type HandSolution } from './hands';
import { IDLE_POSES } from './idle';
import { JointTracking } from './joints';
import { continueQuaternion, limitTwist, yawOf } from './aim';
import {
    AIMS,
    aimJoint,
    estimateChest,
    estimateHead,
    estimatePelvis,
    measureChest,
    measureFoot,
    measureHand,
    measurePelvis,
    restDirection,
} from './measure';
import { PostureDetector, type Posture } from './posture';
import { RootEstimator } from './root';

const HOLD_SECONDS = 0.5; // L1: how long a lost joint keeps its last rotation
const IDLE_FADE_SECONDS = 1; // L2: how long it then takes to reach the fallback
/** A joint rejoins its measurement over at least this long, at most RETURN_SPEED rad/s. Short, as the limb is wrong while fading. */
const RETURN_FADE_SECONDS = 0.1;
const RETURN_SPEED = 12;
/** Top pelvis turn speed (a quick spin); faster is a front/back mix-up, not motion. */
const PELVIS_SPEED = 4 * Math.PI;

const degrees = (value: number) => (value * Math.PI) / 180;

/** Bones whose twist is only weakly measured, so a noisy frame can't spin them too far. */
const TWIST_LIMITS: Partial<Record<JointName, { axis: Vector3; limit: number }>> = {
    left_shoulder: { axis: restDirection('left_elbow'), limit: degrees(100) },
    right_shoulder: { axis: restDirection('right_elbow'), limit: degrees(100) },
    left_hip: { axis: restDirection('left_knee'), limit: degrees(60) },
    right_hip: { axis: restDirection('right_knee'), limit: degrees(60) },
};

/** Which joints must be trusted before a joint's rotation can be measured. */
function requirements(joint: JointName): readonly JointName[] {
    if (joint === 'pelvis') return ['left_hip', 'right_hip', 'left_shoulder', 'right_shoulder'];
    // The neck needs only the ears, which its own flag covers.
    if (joint === 'neck') return ['neck'];
    const child = AIMS[joint];
    return child ? [joint, child] : [joint];
}
const REQUIREMENTS = JOINT_NAMES.map(requirements).map((names) => names.map((n) => JOINT_INDEX[n]));

/** These carry no rotation of their own, and share the state of the joint above. */
const ENDS: ReadonlySet<JointName> = new Set(['left_hand', 'right_hand', 'left_foot', 'right_foot']);

const SPINE_SHARE: Partial<Record<JointName, number>> = { spine1: 1 / 3, spine2: 2 / 3 };

interface Track {
    state: JointState | null;
    from: Quaternion; // the output when this state began, so a change can never pop
    since: number;
    fade: number;
    lastSeen: number;
    lastConfidence: number;
}

export interface BodySolverOptions {
    imageAspect?: number; // width / height of the camera image
    tracking?: JointTracking;
    posture?: PostureDetector;
}

/**
 * Capture frames to complete motion frames. Each joint is `observed`, `held` through a short gap,
 * then `inferred` (fading to a posture pose). Joints are solved apart, in world space; only rotations are output.
 */
export class BodySolver {
    private readonly tracking: JointTracking;
    private readonly postures: PostureDetector;
    private readonly root: RootEstimator;
    private readonly local = Array.from({ length: JOINT_COUNT }, () => new Quaternion());
    private readonly world = Array.from({ length: JOINT_COUNT }, () => new Quaternion());
    private readonly tracks: Track[] = Array.from({ length: JOINT_COUNT }, () => ({
        state: null,
        from: new Quaternion(),
        since: 0,
        fade: 0,
        lastSeen: -Infinity,
        lastConfidence: 0,
    }));
    private started = false;
    private lastT = 0;
    private lastMotion: MotionFrame | null = null;
    private lastPosture: Posture | null = null;
    private readonly hands = { left: new HandSolver('left'), right: new HandSolver('right') };
    private handSolutions: { left: HandSolution; right: HandSolution } | null = null;

    constructor(
        private readonly skeletons: Skeletons,
        options: BodySolverOptions = {},
    ) {
        this.tracking = options.tracking ?? new JointTracking();
        this.postures = options.posture ?? new PostureDetector();
        this.root = new RootEstimator(options.imageAspect ?? 16 / 9);
    }

    get posture(): Posture {
        return this.postures.current;
    }

    /** Pass null to go back to automatic detection. */
    setPosture(posture: Posture | null): void {
        this.postures.override = posture;
    }

    private updateTrust(frame: CaptureFrame): Uint8Array {
        const { body, face } = frame;
        const observed = body ? Uint8Array.from(body.joints.observed) : new Uint8Array(JOINT_COUNT);
        const visibility = body ? Float32Array.from(body.joints.conf) : new Float32Array(JOINT_COUNT);
        // The head is only measured by the face tracker. Pose landmarks are an estimate of it.
        observed[JOINT_INDEX.head] = face ? 1 : 0;
        visibility[JOINT_INDEX.head] = face ? 1 : 0;
        return this.tracking.update(frame.t, observed, visibility, body !== undefined);
    }

    private updatePosture(t: number, body: CaptureBody | undefined, trusted: Uint8Array): Posture {
        const thighs: Vector3[] = [];
        const point = (joint: JointName) =>
            new Vector3().fromArray(body!.joints.pos3d, JOINT_INDEX[joint] * 3);
        if (body) {
            for (const [hip, knee] of [['left_hip', 'left_knee'], ['right_hip', 'right_knee']] as const) {
                if (trusted[JOINT_INDEX[hip]] && trusted[JOINT_INDEX[knee]]) {
                    thighs.push(point(knee).sub(point(hip)).normalize());
                }
            }
        }
        const forward = new Vector3(0, 0, 1).applyQuaternion(this.world[0]!);
        return this.postures.update(t, thighs, forward);
    }

    /** The world rotation of a measured joint, or null if it can't be measured this frame. */
    private measure(
        name: JointName,
        joint: number,
        parentWorld: Quaternion,
        body: CaptureBody | undefined,
        faceRotation: Quaternion | null,
        chest: Quaternion | null,
        trusted: Uint8Array,
    ): { rotation: Quaternion; twistKnown: number } | null {
        // A tracked hand measures the wrist better than the body's few hand points.
        if (name === 'left_wrist' || name === 'right_wrist') {
            const palm = this.handSolutions?.[name === 'left_wrist' ? 'left' : 'right'].palm;
            if (palm && trusted[joint]) return { rotation: palm, twistKnown: 1 };
        }
        if (!REQUIREMENTS[joint]!.every((required) => trusted[required])) return null;
        if (name === 'head') return faceRotation && { rotation: faceRotation, twistKnown: 1 };
        if (!body) return null;

        const base = this.started ? this.world[joint]! : parentWorld;
        const known = (rotation: Quaternion) => ({ rotation, twistKnown: 1 });
        if (name === 'pelvis') return known(measurePelvis(body, base));
        if (name === 'spine3') return chest && known(chest);
        const share = SPINE_SHARE[name];
        if (share !== undefined) return chest && known(this.world[0]!.clone().slerp(chest, share));
        if (name === 'left_wrist') return known(measureHand(body, 'left', base));
        if (name === 'right_wrist') return known(measureHand(body, 'right', base));
        if (name === 'left_ankle') return known(measureFoot(body, 'left', base));
        if (name === 'right_ankle') return known(measureFoot(body, 'right', base));
        return aimJoint(name, base, parentWorld, body, (other) => trusted[JOINT_INDEX[other]] === 1);
    }

    /** What a joint does with nothing to measure, as a local rotation. */
    private fallback(
        name: JointName,
        joint: number,
        parentWorld: Quaternion,
        body: CaptureBody | undefined,
        chest: Quaternion | null,
        posture: Posture,
    ): Quaternion {
        const toLocal = (world: Quaternion) => parentWorld.clone().invert().multiply(world);
        const share = SPINE_SHARE[name];
        if (name === 'pelvis' && chest) return estimatePelvis(chest);
        if (name === 'spine3' && chest) return toLocal(chest);
        if (share !== undefined && chest) return toLocal(this.world[0]!.clone().slerp(chest, share));
        if (name === 'head' && body) return toLocal(estimateHead(body, this.world[joint]!));

        const idle = IDLE_POSES[posture][joint]!;
        // Hidden legs hang straight down whichever way the hips lean, and only follow their turn.
        if (name === 'left_hip' || name === 'right_hip') {
            return toLocal(yawOf(parentWorld).multiply(idle));
        }
        return idle;
    }

    private nextState(track: Track, measured: boolean, t: number): JointState {
        if (measured) return 'observed';
        return t - track.lastSeen < HOLD_SECONDS ? 'persisted' : 'inferred';
    }

    /** Metres per picture height where the person stands, or 0 before the first measurement. */
    get metresPerImage(): number {
        return this.root.metresPerImage;
    }

    solve(frame: CaptureFrame): MotionFrame {
        const { t, body, face } = frame;
        const trusted = this.updateTrust(frame);
        // The detector blinked: nothing new was measured, so the body stays exactly as it was.
        if (this.tracking.blinking && this.lastMotion) return { ...this.lastMotion, t };
        const posture = this.updatePosture(t, body, trusted);
        const postureChanged = posture !== this.lastPosture;
        this.lastPosture = posture;

        this.handSolutions = {
            left: this.hands.left.update(t, frame.leftHand),
            right: this.hands.right.update(t, frame.rightHand),
        };

        const faceRotation = face ? new Quaternion().fromArray(face.headRotation) : null;
        const chestJoint = JOINT_INDEX.spine3;
        const shouldersSeen =
            trusted[JOINT_INDEX.left_shoulder] === 1 && trusted[JOINT_INDEX.right_shoulder] === 1;
        const chestBase = this.started ? this.world[chestJoint]! : new Quaternion();
        const chest = !body || !shouldersSeen
            ? null
            : trusted[chestJoint]
                ? measureChest(body, chestBase)
                : estimateChest(body, chestBase);

        const state: JointState[] = [];
        const confidence = new Float32Array(JOINT_COUNT);
        const localRots = new Float32Array(JOINT_COUNT * 4);

        JOINT_NAMES.forEach((name, joint) => {
            const parent = JOINT_PARENTS[joint]!;
            const parentWorld = parent < 0 ? new Quaternion() : this.world[parent]!;

            if (ENDS.has(name)) {
                state.push(state[parent]!);
                confidence[joint] = confidence[parent]!;
                this.world[joint]!.copy(parentWorld);
                localRots[joint * 4 + 3] = 1;
                return;
            }

            const track = this.tracks[joint]!;
            const measured = this.measure(name, joint, parentWorld, body, faceRotation, chest, trusted);
            const next = this.nextState(track, measured !== null, t);
            const changed = next !== track.state || (next === 'inferred' && postureChanged);
            if (changed) {
                track.from.copy(this.local[joint]!);
                // The change began at the last frame, which `from` shows.
                track.since = this.started ? this.lastT : t;
                track.state = next;
            }

            let target: Quaternion;
            if (measured) {
                target = parentWorld.clone().invert().multiply(measured.rotation);
                const twist = TWIST_LIMITS[name];
                if (twist) target = limitTwist(target, twist.axis, twist.limit);
                track.lastSeen = t;
                const scores = REQUIREMENTS[joint]!.map((required) => body?.joints.conf[required] ?? 1);
                track.lastConfidence = Math.min(...scores) * (twist ? 0.5 + 0.5 * measured.twistKnown : 1);
                confidence[joint] = name === 'head' ? 1 : track.lastConfidence;
            } else if (next === 'persisted') {
                target = track.from;
                confidence[joint] = track.lastConfidence * (1 - (t - track.lastSeen) / HOLD_SECONDS);
            } else {
                target = this.fallback(name, joint, parentWorld, body, chest, posture);
            }

            if (changed) {
                const returning = Math.max(RETURN_FADE_SECONDS, track.from.angleTo(target) / RETURN_SPEED);
                track.fade = !this.started ? 0 : next === 'observed' ? returning : IDLE_FADE_SECONDS;
            }
            const progress = track.fade > 0 ? MathUtils.smoothstep(t - track.since, 0, track.fade) : 1;
            const output = track.from.clone().slerp(target, progress).normalize();
            if (name === 'pelvis' && this.started) {
                const most = PELVIS_SPEED * Math.max(t - this.lastT, 0);
                const angle = this.local[joint]!.angleTo(output);
                if (angle > most) output.copy(this.local[joint]!.clone().slerp(output, most / angle));
            }
            this.local[joint]!.copy(continueQuaternion(output, this.local[joint]!));
            this.world[joint]!.copy(parentWorld).multiply(this.local[joint]!);
            state.push(next);
            this.local[joint]!.toArray(localRots, joint * 4);
        });

        this.started = true;
        this.lastT = t;
        this.lastMotion = this.finish(frame, localRots, state, confidence, trusted, shouldersSeen);
        return this.lastMotion;
    }

    private finish(
        { t, body, face }: CaptureFrame,
        localRots: Float32Array,
        srcs: JointState[],
        conf: Float32Array,
        trusted: Uint8Array,
        shouldersSeen: boolean,
    ): MotionFrame {
        const motion: MotionFrame = { t, body: { rootPos: new Float32Array(3), localRots, srcs, conf } };
        const hipsSeen = trusted[JOINT_INDEX.left_hip] === 1 && trusted[JOINT_INDEX.right_hip] === 1;
        const chestOffset = () => {
            const { positions } = forwardKinematics(this.skeletons.body, localRots, { pos: [0, 0, 0], rot: IDENTITY });
            const left = new Vector3(...vecAt(positions, JOINT_INDEX.left_shoulder));
            const right = new Vector3(...vecAt(positions, JOINT_INDEX.right_shoulder));
            return left.add(right).multiplyScalar(0.5);
        };
        this.root.update(t, body, hipsSeen, shouldersSeen, chestOffset).toArray(motion.body.rootPos);

        if (face && face.blendshapes.length === BLENDSHAPE_COUNT) motion.face = face;
        // Hidden hands are still output, relaxed, so a character's fingers never stay flat.
        if (this.handSolutions) {
            motion.leftHand = this.handSolutions.left.frame;
            motion.rightHand = this.handSolutions.right.frame;
        }
        return motion;
    }
}
