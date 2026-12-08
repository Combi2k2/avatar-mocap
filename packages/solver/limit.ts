// Keeps joints from turning faster than a body can. Swing (where a bone points) gets a generous
// limit, twist (about its length, poorly measured) a tight one. Only speeding up is limited, so a
// joint can always stop dead. Limits apply to world rotations, so parent and child wobbles still cancel.
import { JOINT_COUNT, JOINT_NAMES, JOINT_PARENTS, JOINT_REST_DIRECTIONS, type JointName, type MotionFrame } from '@/schema';
import { Quaternion, Vector3 } from 'three';

export interface LimitOptions {
    /** Swing speed, rad/s: trunk, limbs, ends. */
    swing: readonly [number, number, number];
    /** How fast a bone may turn about its own length, radians per second. */
    twist: number;
    /** Acceleration, in limits per second (10: still to top speed in 0.1 s). */
    accel: number;
}

const DEG = Math.PI / 180;
/** From two dancers' motion: faster than this is mostly the solve flipping. */
export const DEFAULT_LIMIT: LimitOptions = { swing: [540 * DEG, 1440 * DEG, 2160 * DEG], twist: 360 * DEG, accel: 10 };

const TRUNK: ReadonlySet<JointName> = new Set(['pelvis', 'spine1', 'spine2', 'spine3', 'neck', 'head', 'left_collar', 'right_collar']);
const LIMBS: ReadonlySet<JointName> = new Set(['left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow']);
/** 0 trunk, 1 limbs, 2 ends, for each joint. */
export const LIMIT_CLASS: readonly number[] = JOINT_NAMES.map((name) => (TRUNK.has(name) ? 0 : LIMBS.has(name) ? 1 : 2));

/** Each joint's bone direction, towards its only child, in its own axes; null otherwise. */
const BONE_AXIS: readonly (Vector3 | null)[] = JOINT_NAMES.map((_, joint) => {
    const children = JOINT_PARENTS.flatMap((parent, child) => (parent === joint ? [child] : []));
    return children.length === 1 ? new Vector3(...JOINT_REST_DIRECTIONS[children[0]!]!).normalize() : null;
});

const angleOf = (q: Quaternion) => 2 * Math.acos(Math.min(1, Math.abs(q.w)));

/** The angle between two rotations stored at `i` in two arrays, radians. */
export function turnBetween(from: ArrayLike<number>, to: ArrayLike<number>, i: number): number {
    const dot = Math.abs(from[i]! * to[i]! + from[i + 1]! * to[i + 1]! + from[i + 2]! * to[i + 2]! + from[i + 3]! * to[i + 3]!);
    return 2 * Math.acos(Math.min(1, dot));
}

/** Every joint's rotation in the world, 24 x 4, from rotations relative to the parent. */
export function worldRotations(local: ArrayLike<number>): Float32Array {
    const world = new Float32Array(JOINT_COUNT * 4);
    const parent = new Quaternion();
    const own = new Quaternion();
    for (let joint = 0; joint < JOINT_COUNT; joint++) {
        own.fromArray(local, joint * 4);
        if (JOINT_PARENTS[joint]! >= 0) own.premultiply(parent.fromArray(world, JOINT_PARENTS[joint]! * 4));
        own.normalize().toArray(world, joint * 4);
    }
    return world;
}

const IDENTITY = new Quaternion();

export class MotionLimiter {
    private world: Float32Array | null = null; // last frame's, as limited
    private readonly swingSpeed = new Float32Array(JOINT_COUNT); // radians per second, last frame
    private readonly twistSpeed = new Float32Array(JOINT_COUNT);
    private lastT = 0;

    constructor(private readonly options: LimitOptions = DEFAULT_LIMIT) {}

    /** A copy of `frame`, each joint held within the limits of the last. */
    apply(frame: MotionFrame): MotionFrame {
        const dt = frame.t - this.lastT;
        this.lastT = frame.t;
        const target = worldRotations(frame.body.localRots);
        if (!this.world || dt <= 0) {
            this.world = target;
            this.swingSpeed.fill(0);
            this.twistSpeed.fill(0);
            return frame;
        }
        const { swing, twist, accel } = this.options;
        const was = new Quaternion();
        const delta = new Quaternion();
        const about = new Quaternion();
        const across = new Quaternion();
        const axis = new Vector3();
        const world = new Float32Array(JOINT_COUNT * 4);
        /** Shortens a turn to what's allowed this frame, and notes the speed it ends up with. */
        const limit = (turn: Quaternion, top: number, speeds: Float32Array, joint: number) => {
            const angle = angleOf(turn);
            const allowed = Math.min(top, speeds[joint]! + top * accel * dt) * dt;
            if (angle > allowed) turn.copy(IDENTITY.clone().slerp(turn, allowed / angle));
            speeds[joint] = Math.min(angle, allowed) / dt;
        };
        for (let joint = 0; joint < JOINT_COUNT; joint++) {
            const i = joint * 4;
            was.fromArray(this.world, i);
            // The turn from where the joint was to where it's wanted, in the world.
            delta.fromArray(target, i).multiply(was.clone().invert());
            if (delta.w < 0) delta.set(-delta.x, -delta.y, -delta.z, -delta.w);
            const top = swing[LIMIT_CLASS[joint]!]!;
            const bone = BONE_AXIS[joint];
            if (!bone) {
                limit(delta, top, this.swingSpeed, joint);
            } else {
                // Split into a turn about the bone, then one that moves the bone.
                axis.copy(bone).applyQuaternion(was);
                const along = delta.x * axis.x + delta.y * axis.y + delta.z * axis.z;
                about.set(axis.x * along, axis.y * along, axis.z * along, delta.w);
                if (about.lengthSq() < 1e-12) about.identity();
                else about.normalize();
                across.copy(delta).multiply(about.clone().invert());
                if (across.w < 0) across.set(-across.x, -across.y, -across.z, -across.w);
                limit(about, twist, this.twistSpeed, joint);
                limit(across, top, this.swingSpeed, joint);
                delta.copy(across).multiply(about);
            }
            delta.multiply(was).normalize().toArray(world, i);
        }
        this.world = world;
        // Back to rotations relative to the parent.
        const local = new Float32Array(JOINT_COUNT * 4);
        for (let joint = 0; joint < JOINT_COUNT; joint++) {
            const own = new Quaternion().fromArray(world, joint * 4);
            const parent = JOINT_PARENTS[joint]!;
            if (parent >= 0) own.premultiply(was.fromArray(world, parent * 4).invert());
            // The same side of the sphere as the solver's, so nothing downstream sees a sign flip.
            const dot = own.x * frame.body.localRots[joint * 4]! + own.y * frame.body.localRots[joint * 4 + 1]! + own.z * frame.body.localRots[joint * 4 + 2]! + own.w * frame.body.localRots[joint * 4 + 3]!;
            if (dot < 0) own.set(-own.x, -own.y, -own.z, -own.w);
            own.toArray(local, joint * 4);
        }
        return { ...frame, body: { ...frame.body, localRots: local } };
    }

    reset(): void {
        this.world = null;
    }
}
