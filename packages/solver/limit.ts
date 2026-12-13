// Caps how fast joints turn, in world space.
// Swing gets a loose cap, twist (poorly measured) a tight one.
// Only speeding up is capped, so a joint can always stop dead.
import {
    JOINT_COUNT,
    JOINT_NAMES,
    JOINT_PARENTS,
    JOINT_REST_DIRECTIONS,
    type JointName,
    type MotionFrame
} from '@/schema';
import { Quaternion, Vector3 } from 'three';

interface LimitOptions {
    swing: readonly [number, number, number];   // top swing speed, rad/s: trunk, limbs, ends
    twist: number;                              // top twist speed, rad/s
    accel: number;                              // 1/seconds from still to top speed
}

const DEG = Math.PI / 180;
/** Loose enough for sudden dance moves; faster is mostly the solve flipping. */
const DEFAULT_LIMIT: LimitOptions = {
    swing: [540 * DEG, 2880 * DEG, 4320 * DEG],  // the trunk kept slow
    twist: 720 * DEG,
    accel: 30
};

const TRUNK: ReadonlySet<JointName> = new Set(['pelvis', 'spine1', 'spine2', 'spine3', 'neck', 'head', 'left_collar', 'right_collar']);
const LIMBS: ReadonlySet<JointName> = new Set(['left_hip', 'right_hip', 'left_knee', 'right_knee', 'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow']);
/** Each joint's `swing` index: 0 trunk, 1 limbs, 2 ends. */
const LIMIT_CLASS: readonly number[] = JOINT_NAMES.map((name) => (TRUNK.has(name) ? 0 : LIMBS.has(name) ? 1 : 2));

/** The local bone direction, towards the only child; null with several or none. */
const LOCAL_DIRS: readonly (Vector3 | null)[] = JOINT_NAMES.map((_, joint) => {
    const children = JOINT_PARENTS.flatMap((parent, child) => (parent === joint ? [child] : []));
    return children.length === 1 ? new Vector3(...JOINT_REST_DIRECTIONS[children[0]!]!).normalize() : null;
});

const IDENTITY = new Quaternion();

export class MotionLimiter {
    private world: Float32Array | null = null; // last output, world
    private readonly swingSpeed = new Float32Array(JOINT_COUNT); // last frame's, rad/s
    private readonly twistSpeed = new Float32Array(JOINT_COUNT);
    private lastT = 0;

    constructor(private readonly options: LimitOptions = DEFAULT_LIMIT) {}

    /** `frame` with each joint's turn capped. */
    apply(frame: MotionFrame): MotionFrame {
        const dt = frame.t - this.lastT;
        this.lastT = frame.t;
        // World rotations: the root's is its local one; parents come before children.
        const target = frame.body.localRots.slice();
        for (let joint = 1; joint < JOINT_COUNT; joint++) {
            const rotP = new Quaternion().fromArray(target, JOINT_PARENTS[joint]! * 4);
            const rot  = new Quaternion().fromArray(target, joint * 4);
            rot.premultiply(rotP).normalize().toArray(target, joint * 4);
        }
        if (!this.world || dt <= 0) {
            this.world = target;
            this.swingSpeed.fill(0);
            this.twistSpeed.fill(0);
            return frame;
        }
        const { accel } = this.options;
        const prev = new Quaternion();
        const move = new Quaternion();
        const twist = new Quaternion();
        const swing = new Quaternion();
        const world = new Float32Array(JOINT_COUNT * 4);
        /** Shortens `turn` to the allowed angle and records the speed. */
        const limit = (turn: Quaternion, top: number, speeds: Float32Array, joint: number) => {
            const angle = 2 * Math.acos(Math.min(1, Math.abs(turn.w)));
            const allow = Math.min(top, speeds[joint]! + top * accel * dt) * dt;
            if (angle > allow) turn.copy(IDENTITY.clone().slerp(turn, allow / angle));
            speeds[joint] = Math.min(angle, allow) / dt;
        };
        for (let joint = 0; joint < JOINT_COUNT; joint++) {
            const i = joint * 4;
            prev.fromArray(this.world, i);
            move.fromArray(target, i).multiply(prev.clone().invert());  // World turn from last output to target.
            if (move.w < 0)
                move.set(-move.x, -move.y, -move.z, -move.w);

            const swingLimit = this.options.swing[LIMIT_CLASS[joint]!]!;
            const twistLimit = this.options.twist;
            const bone = LOCAL_DIRS[joint];

            if (!bone) {
                limit(move, swingLimit, this.swingSpeed, joint);
            } else {
                // Split into twist (about the bone) and swing.
                const axis = bone.clone().applyQuaternion(prev);
                const proj = move.x * axis.x + move.y * axis.y + move.z * axis.z;
                twist.set(axis.x * proj, axis.y * proj, axis.z * proj, move.w);
                if (twist.lengthSq() < 1e-12) twist.identity();
                else twist.normalize();
                swing.copy(move).multiply(twist.clone().invert());
                if (swing.w < 0) swing.set(-swing.x, -swing.y, -swing.z, -swing.w);
                limit(twist, twistLimit, this.twistSpeed, joint);
                limit(swing, swingLimit, this.swingSpeed, joint);
                move.copy(swing).multiply(twist);
            }
            move.multiply(prev).normalize().toArray(world, i);
        }
        this.world = world;
        // Back to local, keeping the solver's sign so nothing downstream sees a flip.
        const local = new Float32Array(JOINT_COUNT * 4);
        for (let joint = 0; joint < JOINT_COUNT; joint++) {
            const parent = JOINT_PARENTS[joint]!;
            const wRot  = new Quaternion().fromArray(world, joint * 4);
            const wRotP = parent < 0 ? new Quaternion() : new Quaternion().fromArray(world, parent * 4);
            const rot = wRotP.invert().multiply(wRot);
            const was = new Quaternion().fromArray(frame.body.localRots, joint * 4);
            if (rot.dot(was) < 0)
                rot.set(-rot.x, -rot.y, -rot.z, -rot.w);
            rot.toArray(local, joint * 4);
        }
        return { ...frame, body: { ...frame.body, localRots: local } };
    }

    reset(): void {
        this.world = null;
    }
}
