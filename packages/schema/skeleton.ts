import type { Skeleton, Skeletons } from './types';

import type { Vec3 } from './math';

function unit(x: number, y: number, z: number): Vec3 {
    const length = Math.hypot(x, y, z);
    return [x / length, y / length, z / length];
}

const UP = unit(0, 1, 0);
const DOWN = unit(0, -1, 0);
const LEFT = unit(1, 0, 0);
const RIGHT = unit(-1, 0, 0);

/** Each joint's name, parent and direction from its parent. A parent always comes first. */
const BODY = [
    ['pelvis',         -1, [0, 0, 0]],
    ['left_hip',        0, unit(0.6, -0.8, 0)],
    ['right_hip',       0, unit(-0.6, -0.8, 0)],
    ['spine1',          0, UP],
    ['left_knee',       1, DOWN],
    ['right_knee',      2, DOWN],
    ['spine2',          3, UP],
    ['left_ankle',      4, DOWN],
    ['right_ankle',     5, DOWN],
    ['spine3',          6, UP],
    ['left_foot',       7, unit(0, -0.6, 0.8)],
    ['right_foot',      8, unit(0, -0.6, 0.8)],
    ['neck',            9, UP],
    ['left_collar',     9, unit(0.6, 0.8, 0)],
    ['right_collar',    9, unit(-0.6, 0.8, 0)],
    ['head',           12, UP],
    ['left_shoulder',  13, LEFT],
    ['right_shoulder', 14, RIGHT],
    ['left_elbow',     16, LEFT],
    ['right_elbow',    17, RIGHT],
    ['left_wrist',     18, LEFT],
    ['right_wrist',    19, RIGHT],
    ['left_hand',      20, LEFT],
    ['right_hand',     21, RIGHT],
] as const;

export type JointName = (typeof BODY)[number][0];

export const JOINT_COUNT = BODY.length;
export const JOINT_NAMES: readonly JointName[] = BODY.map(([name]) => name);
export const JOINT_PARENTS: readonly number[] = BODY.map(([, parent]) => parent);
export const JOINT_INDEX = Object.fromEntries(JOINT_NAMES.map((name, i) => [name, i])) as Record<JointName, number>;

/** Unit direction from each joint's parent in the T-pose. The pelvis has none. */
export const JOINT_REST_DIRECTIONS: readonly Vec3[] = BODY.map(([, , direction]) => direction);

/** The left hand, palm down: fingers along +X, thumb side towards +Z. */
const LEFT_HAND = [
    ['thumb1',  -1, unit(0.8, 0, 0.6)],
    ['thumb2',   0, unit(0.7, 0, 0.7)],
    ['thumb3',   1, unit(0.7, 0, 0.7)],
    ['index1',  -1, unit(0.96, 0, 0.28)],
    ['index2',   3, LEFT],
    ['index3',   4, LEFT],
    ['middle1', -1, LEFT],
    ['middle2',  6, LEFT],
    ['middle3',  7, LEFT],
    ['ring1',   -1, unit(0.98, 0, -0.2)],
    ['ring2',    9, LEFT],
    ['ring3',   10, LEFT],
    ['pinky1',  -1, unit(0.92, 0, -0.4)],
    ['pinky2',  12, LEFT],
    ['pinky3',  13, LEFT],
] as const;

export type HandJointName = (typeof LEFT_HAND)[number][0];

export const HAND_JOINT_COUNT = LEFT_HAND.length;
export const HAND_JOINT_NAMES: readonly HandJointName[] = LEFT_HAND.map(([name]) => name);
export const HAND_JOINT_PARENTS: readonly number[] = LEFT_HAND.map(([, parent]) => parent);
export const HAND_JOINT_INDEX = Object.fromEntries(HAND_JOINT_NAMES.map((name, i) => [name, i])) as Record<HandJointName, number>;

export const LEFT_HAND_REST_DIRECTIONS: readonly Vec3[] = LEFT_HAND.map(([, , d]) => d);
export const RIGHT_HAND_REST_DIRECTIONS: readonly Vec3[] = LEFT_HAND_REST_DIRECTIONS.map(([x, y, z]) => [-x, y, z]);

/** Typical finger bone lengths in metres for an adult, in hand joint order. */
export const DEFAULT_HAND_BONE_LENGTHS: readonly number[] = [
    0.045, 0.035, 0.03, 0.095, 0.04, 0.025, 0.095, 0.045, 0.028, 0.09, 0.042, 0.026, 0.085, 0.032, 0.022,
];

function toOffsets(dirs: readonly Vec3[], lengths: ArrayLike<number>): Float32Array {
    if (lengths.length !== dirs.length) {
        throw new RangeError(`Expected ${dirs.length} bone lengths, got ${lengths.length}`);
    }
    const offsets = new Float32Array(dirs.length * 3);
    dirs.forEach((dir, i) => offsets.set(dir.map((axis) => axis * lengths[i]!), i * 3));
    return offsets;
}

/** Rotations that leave every joint as it is: [0, 0, 0, 1] each. */
function identityRots(count: number): Float32Array {
    const rots = new Float32Array(count * 4);
    for (let i = 0; i < count; i++) rots[i * 4 + 3] = 1;
    return rots;
}

/** One part's skeleton: the body or a hand. */
function createPartSkeleton(
    joints: readonly string[],
    parents: readonly number[],
    dirs: readonly Vec3[],
    lengths: ArrayLike<number>,
): Skeleton {
    return {
        joints: [...joints],
        parents: Int16Array.from(parents),
        offsets: toOffsets(dirs, lengths),
        restRots: identityRots(joints.length),
    };
}

/** T-pose skeletons from bone lengths in metres (joint to parent, in joint order; the pelvis's is ignored). Hands default to typical. */
export function createSkeletons(
    bodyBoneLengths: ArrayLike<number>,
    handBoneLengths: ArrayLike<number> = DEFAULT_HAND_BONE_LENGTHS,
): Skeletons {
    return {
        body: createPartSkeleton(JOINT_NAMES, JOINT_PARENTS, JOINT_REST_DIRECTIONS, bodyBoneLengths),
        leftHand: createPartSkeleton(HAND_JOINT_NAMES, HAND_JOINT_PARENTS, LEFT_HAND_REST_DIRECTIONS, handBoneLengths),
        rightHand: createPartSkeleton(HAND_JOINT_NAMES, HAND_JOINT_PARENTS, RIGHT_HAND_REST_DIRECTIONS, handBoneLengths),
    };
}
