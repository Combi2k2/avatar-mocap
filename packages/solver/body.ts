import {
    BLENDSHAPE_COUNT,
    forwardKinematics,
    IDENTITY,
    JOINT_COUNT,
    JOINT_INDEX,
    JOINT_NAMES,
    JOINT_PARENTS,
    vecAt,
    type CaptureBody,
    type CaptureFrame,
    type JointName,
    type JointState,
    type MotionFrame,
    type Skeletons,
} from '@/schema';
import { MathUtils, Quaternion, Vector3 } from 'three';
import { DEFAULT_FILTER, MotionFilter, type FilterOptions } from './filter';
import { HandSolver, type HandSolution } from './hands';
import { IDLE_POSE } from './idle';
import { JointTracker } from './joints';
import {
    AIMS,
    aimJoint,
    estimateChest,
    estimateHead,
    estimatePelvis,
    HINGES,
    measureChest,
    FlatFoot,
    measureFoot,
    measureHand,
    measurePelvis,
    placeMiddle,
    restDirection,
} from './measure';
import { RootEstimator } from './root';
import { limitTwist, readPoint, yawOf } from './rotation';

const HOLD_SECONDS = 0.5;          // a lost joint holds its last rotation
const RELAX_SECONDS = 1;           // then fades to its fallback
const RETURN_SECONDS = 0.1;        // a found joint fades back in at least this long
const RETURN_SPEED = 12;           // and at most this fast, rad/s
const PELVIS_SPEED = 4 * Math.PI;  // rad/s; faster is a front/back mix-up
const HEAD_REACH = Math.PI / 4;    // a head without a face turns at most this far from the neck
const HEAD_EASE = 0.3;             // and eases toward its estimate, as ears and nose are noisy

const degrees = (value: number) => (value * Math.PI) / 180;

/** Caps on weakly measured twists. */
const TWIST_LIMITS: Partial<Record<JointName, { localDir: Vector3; limit: number }>> = {
    left_shoulder:  { localDir: restDirection('left_elbow'),  limit: degrees(100) },
    right_shoulder: { localDir: restDirection('right_elbow'), limit: degrees(100) },
    left_hip:       { localDir: restDirection('left_knee'),   limit: degrees(60) },
    right_hip:      { localDir: restDirection('right_knee'),  limit: degrees(60) },
};

/** Joints that must be trusted to measure each joint: itself and its aim child (the neck: only its own flag, the ears). */
const REQUIREMENTS: readonly number[][] = JOINT_NAMES.map((name) => {
    const names: JointName[] =
        name === 'pelvis' ? ['left_hip', 'right_hip', 'left_shoulder', 'right_shoulder']
        : name === 'neck' || !AIMS[name] ? [name]
        : [name, AIMS[name]!];
    return names.map((other) => JOINT_INDEX[other]);
});

/** Nothing below them to turn: they copy the joint above. */
const ENDS: ReadonlySet<JointName> = new Set(['left_hand', 'right_hand', 'left_foot', 'right_foot']);

/** How a joint is known: seen, placed between seen neighbours, held through a gap, or relaxed to its fallback. */
type TrackState = 'observed' | 'guessed' | 'persisted' | 'relaxed';
const REPORTED: Record<TrackState, JointState> = { observed: 'observed', guessed: 'inferred', persisted: 'persisted', relaxed: 'inferred' };

interface JointTrack {
    state: TrackState | null;
    since: number;              // when it began
    from: Quaternion;           // output when the state changed, so changes never pop
    fade: number;               // seconds from `from` to the target
    lastSeen: number;
    lastConf: number;
}

interface BodySolverOptions {
    imageAspect?: number;       // camera image width / height
    head?: boolean;             // with no face, turn the head from the ears and nose; on unless false
    tracker?: JointTracker;
    filter?: FilterOptions;     // smoothing of the output
}

/** Capture frames to motion frames. Each joint is `observed`, then `persisted` through a short gap, then `inferred`. */
export class BodySolver {
    private readonly tracker: JointTracker;
    private readonly root: RootEstimator;
    private readonly filter: MotionFilter;
    private readonly head: boolean;
    private readonly flatFoot = new FlatFoot();   // how this person's flat foot reads
    private readonly local = Array.from({ length: JOINT_COUNT }, () => new Quaternion());
    private readonly world = Array.from({ length: JOINT_COUNT }, () => new Quaternion());
    private readonly tracks: JointTrack[] = Array.from({ length: JOINT_COUNT }, () => ({
        state: null, since: 0, from: new Quaternion(), fade: 0, lastSeen: -Infinity, lastConf: 0,
    }));
    private readonly hands = { left: new HandSolver('left'), right: new HandSolver('right') };
    private handSolutions: { left: HandSolution; right: HandSolution } | null = null;
    private started = false;
    private lastT = 0;
    private lastMotion: MotionFrame | null = null;

    constructor(private readonly skeletons: Skeletons, options: BodySolverOptions = {}) {
        this.tracker = options.tracker ?? new JointTracker();
        this.root = new RootEstimator(options.imageAspect ?? 16 / 9);
        this.head = options.head ?? true;
        this.filter = new MotionFilter(options.filter ?? DEFAULT_FILTER);
    }

    solve(frame: CaptureFrame): MotionFrame {
        const { t, face } = frame;
        const { trust, blink } = this.updateTrust(frame);
        // A detector blink: keep the last frame.
        if (blink && this.lastMotion) return { ...this.lastMotion, t };
        const { body, seen, inferred } = this.inferLimbs(frame.body, trust);

        this.handSolutions = {
            left: this.hands.left.update(t, frame.leftHand),
            right: this.hands.right.update(t, frame.rightHand),
        };
        const faceRot = face ? new Quaternion().fromArray(face.headRotation) : null;
        const shouldersSeen = trust[JOINT_INDEX.left_shoulder] === 1 && trust[JOINT_INDEX.right_shoulder] === 1;
        const chestBasis = this.started ? this.world[JOINT_INDEX.spine3]! : new Quaternion();
        const chest = !body || !shouldersSeen ? null
            : trust[JOINT_INDEX.spine3] ? measureChest(body, chestBasis)
            : estimateChest(body, chestBasis);

        const srcs: JointState[] = [];
        const conf = new Float32Array(JOINT_COUNT);
        const localRots = new Float32Array(JOINT_COUNT * 4);

        JOINT_NAMES.forEach((name, joint) => {
            const parent = JOINT_PARENTS[joint]!;
            const parentRot = parent < 0 ? new Quaternion() : this.world[parent]!;
            if (ENDS.has(name)) {
                srcs.push(srcs[parent]!);
                conf[joint] = conf[parent]!;
                this.world[joint]!.copy(parentRot);
                localRots[joint * 4 + 3] = 1;
                return;
            }

            const track = this.tracks[joint]!;
            const measured = this.measure(body, name, joint, parentRot, faceRot, chest, seen);
            const guessed = REQUIREMENTS[joint]!.some((required) => inferred[required]);
            const next: TrackState = measured ? (guessed ? 'guessed' : 'observed') : t - track.lastSeen < HOLD_SECONDS ? 'persisted' : 'relaxed';
            const changed = next !== track.state;
            if (changed) {
                track.from.copy(this.local[joint]!);
                track.since = this.started ? this.lastT : t; // `from` is the last frame's output
                track.state = next;
            }

            let target: Quaternion;
            if (measured) {
                const cap = TWIST_LIMITS[name];
                target = parentRot.clone().invert().multiply(measured.rotation);
                if (cap) target = limitTwist(target, cap.localDir, cap.limit);
                const scores = REQUIREMENTS[joint]!.map((required) => body?.joints.conf[required] ?? 1); // a guess scores as low as the detector does
                track.lastSeen = t;
                track.lastConf = Math.min(...scores) * (cap ? 0.5 + 0.5 * measured.twistKnown : 1);
                conf[joint] = name === 'head' ? 1 : track.lastConf;
            } else if (next === 'persisted') {
                target = track.from;
                conf[joint] = track.lastConf * (1 - (t - track.lastSeen) / HOLD_SECONDS);
            } else {
                target = this.fallback(body, name, joint, parentRot, chest);
            }

            if (changed) {
                const returning = Math.max(RETURN_SECONDS, track.from.angleTo(target) / RETURN_SPEED);
                track.fade = !this.started ? 0 : measured ? returning : RELAX_SECONDS;
            }
            const progress = track.fade > 0 ? MathUtils.smoothstep(t - track.since, 0, track.fade) : 1;
            const last = this.local[joint]!;
            const output = track.from.clone().slerp(target, progress).normalize();
            if (name === 'pelvis' && this.started) {
                const most = PELVIS_SPEED * Math.max(t - this.lastT, 0);
                const angle = last.angleTo(output);
                if (angle > most) output.copy(last.clone().slerp(output, most / angle));
            }
            if (output.dot(last) < 0) output.set(-output.x, -output.y, -output.z, -output.w); // keep last frame's sign
            last.copy(output).toArray(localRots, joint * 4);
            this.world[joint]!.copy(parentRot).multiply(last);
            srcs.push(REPORTED[next]);
        });

        this.started = true;
        this.lastT = t;
        this.lastMotion = this.filter.apply(this.finish(frame, localRots, srcs, conf, trust, shouldersSeen));
        return this.lastMotion;
    }

    private updateTrust({ t, body, face }: CaptureFrame): { trust: Uint8Array; blink: boolean } {
        const observed = body ? Uint8Array.from(body.joints.observed) : new Uint8Array(JOINT_COUNT);
        const visibility = body ? Float32Array.from(body.joints.conf) : new Float32Array(JOINT_COUNT);
        // Only the face tracker measures the head.
        observed[JOINT_INDEX.head] = face ? 1 : 0;
        visibility[JOINT_INDEX.head] = face ? 1 : 0;
        return this.tracker.update(t, observed, visibility, body !== undefined);
    }

    /** Fills in the hidden rest of each limb below a seen shoulder or hip: an elbow or knee between seen ends is
     *  placed, bent as last frame; anything else keeps the detector's own guess. `seen` is `trust` with those added. */
    private inferLimbs(body: CaptureBody | undefined, trust: Uint8Array): { body: CaptureBody | undefined; seen: Uint8Array; inferred: Uint8Array } {
        const inferred = new Uint8Array(JOINT_COUNT);
        if (!body) return { body, seen: trust, inferred };
        const pos3d = Float32Array.from(body.joints.pos3d);
        const length = (joint: number) => readPoint(this.skeletons.body.offsets, joint).length();
        for (const [upper, { mid, end }] of Object.entries(HINGES)) {
            const [from, middle, to] = [upper as JointName, mid, end].map((name) => JOINT_INDEX[name]!);
            if (!trust[from]) continue;
            if (!trust[middle] && trust[to]) {
                const bend = restDirection(mid).applyQuaternion(this.world[from]!);
                placeMiddle(readPoint(pos3d, from), readPoint(pos3d, to), length(middle), length(to), bend).toArray(pos3d, middle * 3);
            }
            for (const joint of [middle, to]) inferred[joint] = trust[joint] ? 0 : 1;
        }
        return { body: { ...body, joints: { ...body.joints, pos3d } }, seen: trust.map((value, joint) => value | inferred[joint]!), inferred };
    }

    /** A joint's measured world rotation, or null. */
    private measure(
        body: CaptureBody | undefined,
        name: JointName,
        joint: number,
        parentRot: Quaternion,
        faceRot: Quaternion | null,
        chest: Quaternion | null,
        trust: Uint8Array,
    ): { rotation: Quaternion; twistKnown: number } | null {
        const known = (rotation: Quaternion) => ({ rotation, twistKnown: 1 });
        // The hand tracker's palm beats the body's few hand points.
        if (name === 'left_wrist' || name === 'right_wrist') {
            const palm = this.handSolutions?.[name === 'left_wrist' ? 'left' : 'right'].palm;
            if (palm && trust[joint]) return known(palm);
        }
        if (!REQUIREMENTS[joint]!.every((required) => trust[required])) return null;
        if (name === 'head') return faceRot && known(faceRot);
        if (!body) return null;

        const basis = this.started ? this.world[joint]! : parentRot;
        switch (name) {
            case 'pelvis':      return known(measurePelvis(body, basis));
            case 'spine1':      return chest && known(this.world[0]!.clone().slerp(chest, 1 / 3)); // spread the pelvis-to-chest turn
            case 'spine2':      return chest && known(this.world[0]!.clone().slerp(chest, 2 / 3));
            case 'spine3':      return chest && known(chest);
            case 'left_wrist':  return known(measureHand(body, 'left', basis));
            case 'right_wrist': return known(measureHand(body, 'right', basis));
            case 'left_ankle':  return known(measureFoot(body, 'left', basis, this.flatFoot));
            case 'right_ankle': return known(measureFoot(body, 'right', basis, this.flatFoot));
        }
        return aimJoint(name, basis, parentRot, body, (other) => trust[JOINT_INDEX[other]] === 1);
    }

    /** A local rotation for a joint with nothing to measure. */
    private fallback(
        body: CaptureBody | undefined,
        name: JointName,
        joint: number,
        parentRot: Quaternion,
        chest: Quaternion | null,
    ): Quaternion {
        const toLocal = (world: Quaternion) => parentRot.clone().invert().multiply(world);
        if (name === 'pelvis') return chest ? estimatePelvis(chest) : yawOf(this.local[joint]!); // a lost body stands up where it faces
        if (name === 'spine3' && chest) return toLocal(chest);
        if (name === 'spine1' && chest) return toLocal(this.world[0]!.clone().slerp(chest, 1 / 3));
        if (name === 'spine2' && chest) return toLocal(this.world[0]!.clone().slerp(chest, 2 / 3));
        if (name === 'head' && body && this.head) {
            const last = this.world[joint]!;
            const local = toLocal(last.clone().slerp(estimateHead(body, last), HEAD_EASE));
            const angle = 2 * Math.acos(Math.min(1, Math.abs(local.w)));
            return angle > HEAD_REACH ? new Quaternion().slerp(local, HEAD_REACH / angle) : local;
        }
        // Hidden legs hang straight down, following only the hips' turn.
        if (name === 'left_hip' || name === 'right_hip') return toLocal(yawOf(parentRot).multiply(IDLE_POSE[joint]!));
        return IDLE_POSE[joint]!;
    }

    /** Adds the root position, face and hands. */
    private finish(
        { t, body, face }: CaptureFrame,
        localRots: Float32Array,
        srcs: JointState[],
        conf: Float32Array,
        trust: Uint8Array,
        shouldersSeen: boolean,
    ): MotionFrame {
        const motion: MotionFrame = { t, body: { rootPos: new Float32Array(3), localRots, srcs, conf } };
        const hipsSeen = trust[JOINT_INDEX.left_hip] === 1 && trust[JOINT_INDEX.right_hip] === 1;
        // Chest from pelvis, to place the body by its shoulders when the hips are hidden.
        const chestOffset = () => {
            const { positions } = forwardKinematics(this.skeletons.body, localRots, { pos: [0, 0, 0], rot: IDENTITY });
            const left = new Vector3(...vecAt(positions, JOINT_INDEX.left_shoulder));
            const right = new Vector3(...vecAt(positions, JOINT_INDEX.right_shoulder));
            return left.add(right).multiplyScalar(0.5);
        };
        this.root.update(t, body, hipsSeen, shouldersSeen, chestOffset).toArray(motion.body.rootPos);

        if (face && face.blendshapes.length === BLENDSHAPE_COUNT) motion.face = face;
        // Hidden hands are output relaxed, so fingers never stay flat.
        if (this.handSolutions) {
            motion.leftHand = this.handSolutions.left.frame;
            motion.rightHand = this.handSolutions.right.frame;
        }
        return motion;
    }
}
