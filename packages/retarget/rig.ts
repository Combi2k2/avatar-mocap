import {
    HAND_JOINT_NAMES,
    JOINT_INDEX,
    LEFT_HAND_REST_DIRECTIONS,
    RIGHT_HAND_REST_DIRECTIONS,
    type HandJointName,
    JOINT_NAMES,
    JOINT_PARENTS,
    type JointName,
    type Skeleton,
} from '@/schema';
import { Quaternion, Vector3 } from 'three';

export type FingerMap = Partial<Record<HandJointName, number>>;

export interface FingerBone {
    bone: number;
    side: 'left' | 'right';
    joint: number; // hand joint index
}

export interface RigBone {
    name: string;
    parent: number; // index into bones, -1 at the top
    position: readonly number[]; // 3, in the model's space, in its rest pose
    rotation: readonly number[]; // 4, in the model's space, in its rest pose
}

/** A character's skeleton as plain numbers, so this runs in Node as well as the browser. */
export interface RigModel {
    bones: readonly RigBone[];
    joints: Partial<Record<JointName, number>>;         // which bone each user joint drives
    fingers?: { left?: FingerMap; right?: FingerMap };  // which bone each finger joint drives
}

export const REQUIRED_JOINTS: readonly JointName[] = [
    'pelvis', 'head',
    'left_shoulder', 'left_elbow', 'left_wrist',
    'right_shoulder', 'right_elbow', 'right_wrist',
    'left_hip', 'left_knee', 'left_ankle',
    'right_hip', 'right_knee', 'right_ankle',
];

export class MissingBonesError extends Error {
    constructor(readonly missing: readonly JointName[]) {
        super(`This character has no bone for: ${missing.join(', ')}`);
        this.name = 'MissingBonesError';
    }
}

const toVector = (values: readonly number[]) => new Vector3().fromArray(values);
const toQuaternion = (values: readonly number[]) => new Quaternion().fromArray(values);

/** The mapped joint below this one that its bone points at. Collars and hips branch off first. */
const CHAINS: Partial<Record<JointName, readonly JointName[]>> = {
    spine1:         ['spine2', 'spine3', 'neck', 'head'],
    spine2:         ['spine3', 'neck', 'head'],
    spine3:         ['neck', 'head'],
    neck:           ['head'],
    left_hip:       ['left_knee'],
    right_hip:      ['right_knee'],
    left_knee:      ['left_ankle'],
    right_knee:     ['right_ankle'],
    left_ankle:     ['left_foot'],
    right_ankle:    ['right_foot'],
    left_collar:    ['left_shoulder', 'left_elbow'],
    right_collar:   ['right_shoulder', 'right_elbow'],
    left_shoulder:  ['left_elbow'],
    right_shoulder: ['right_elbow'],
    left_elbow:     ['left_wrist'],
    right_elbow:    ['right_wrist'],
    left_wrist:     ['left_hand'],
    right_wrist:    ['right_hand'],
};

/** The T-pose direction from one joint to a joint somewhere below it. */
function restDir(skeleton: Skeleton, from: number, to: number): Vector3 {
    const direction = new Vector3();
    for (let joint = to; joint !== from; joint = JOINT_PARENTS[joint]!) {
        direction.add(new Vector3().fromArray(skeleton.offsets, joint * 3));
    }
    return direction.normalize();
}

/** The turn that makes a character face +Z, worked out from which way its left side lies. */
function faceDir(rig: RigModel): Quaternion {
    const point = (joint: JointName) => toVector(rig.bones[rig.joints[joint]!]!.position);
    const left = point('left_shoulder').sub(point('right_shoulder'));
    return new Quaternion().setFromAxisAngle(new Vector3(0, 1, 0), Math.atan2(left.z, left.x));
}

export interface PreparedRig {
    bones: readonly RigBone[];
    order: readonly number[]; // solve order, so everything a bone depends on comes first
    restPositions: readonly Vector3[];
    restRotations: readonly Quaternion[];
    restLocalRotations: readonly Quaternion[];
    restLocalOffsets: readonly Vector3[];
    facing: Quaternion; // model space to canonical space
    joints: RigModel['joints']; // with the pelvis moved above both legs
    pelvis: number;
    /** World rotation of the bone in a virtual T-pose, in canonical space. */
    tPose: readonly (Quaternion | null)[];
    /** Bones that a joint above doesn't carry, with the bone they should follow. */
    followers: ReadonlyMap<number, number>;
    legLength: number; // model units
    userLegLength: number; // metres
    sides: readonly { hip: number; knee: number; ankle: number; joint: number }[];
    floor: number; // rest height of the ankles
    fingers: readonly FingerBone[];
}

const isAncestor = (bones: readonly RigBone[], ancestor: number, bone: number): boolean => {
    for (let parent = bones[bone]!.parent; parent >= 0; parent = bones[parent]!.parent) {
        if (parent === ancestor) return true;
    }
    return false;
};

/** The lowest bone that carries all of these, or the first of them if nothing does. */
function commonAncestor(bones: readonly RigBone[], [first, ...others]: readonly number[]): number {
    for (let bone = first!; bone >= 0; bone = bones[bone]!.parent) {
        if (others.every((other) => other === bone || isAncestor(bones, bone, other))) return bone;
    }
    return first!;
}

/** The nearest mapped joint above this one, if any. */
function mappedAncestor(rig: RigModel, joint: number): number | null {
    for (let parent = JOINT_PARENTS[joint]!; parent >= 0; parent = JOINT_PARENTS[parent]!) {
        if (rig.joints[JOINT_NAMES[parent]!] !== undefined) return parent;
    }
    return null;
}

/** Works out everything that doesn't change from frame to frame. */
export function prepareRig(rig: RigModel, skeleton: Skeleton): PreparedRig {
    const missing = REQUIRED_JOINTS.filter((joint) => rig.joints[joint] === undefined);
    if (missing.length > 0) throw new MissingBonesError(missing);

    const { bones } = rig;
    // Some rigs hang the legs beside the bone called hips. What moves the body is the bone above both.
    rig = {
        bones,
        ...(rig.fingers && { fingers: rig.fingers }),
        joints: {
            ...rig.joints,
            pelvis: commonAncestor(bones, [rig.joints.pelvis!, rig.joints.left_hip!, rig.joints.right_hip!]),
        },
    };
    const restPositions = bones.map(({ position }) => toVector(position));
    const restRotations = bones.map(({ rotation }) => toQuaternion(rotation));
    const restLocalRotations = bones.map(({ parent }, bone) =>
        parent < 0
            ? restRotations[bone]!.clone()
            : restRotations[parent]!.clone().invert().multiply(restRotations[bone]!),
    );
    const restLocalOffsets = bones.map(({ parent }, bone) =>
        parent < 0
            ? restPositions[bone]!.clone()
            : restPositions[bone]!
                    .clone()
                    .sub(restPositions[parent]!)
                    .applyQuaternion(restRotations[parent]!.clone().invert()),
    );

    const facing = faceDir(rig);
    const swings: (Quaternion | undefined)[] = JOINT_NAMES.map(() => undefined);
    const tPose: (Quaternion | null)[] = bones.map(() => null);
    const followers = new Map<number, number>();

    JOINT_NAMES.forEach((name, joint) => {
        const bone = rig.joints[name];
        if (bone === undefined) return;

        const ancestor = mappedAncestor(rig, joint);
        const child = CHAINS[name]?.find((next) => rig.joints[next] !== undefined);
        if (name === 'left_ankle' || name === 'right_ankle') {
            // Rig feet rest flat, as do the user's at identity, so no swing: aiming at the toe would tip them.
            swings[joint] = new Quaternion();
        } else if (child !== undefined) {
            const from = restPositions[rig.joints[child]!]!
                .clone()
                .sub(restPositions[bone]!)
                .applyQuaternion(facing)
                .normalize();
            const to = restDir(skeleton, joint, JOINT_INDEX[child]);
            swings[joint] = new Quaternion().setFromUnitVectors(from, to);
        } else {
            // Nothing below to aim at, so it keeps the same correction as the bone above.
            swings[joint] = ancestor === null ? new Quaternion() : swings[ancestor]!.clone();
        }
        tPose[bone] = swings[joint]!.clone().multiply(facing).multiply(restRotations[bone]!);

        if (ancestor !== null) {
            const carrier = rig.joints[JOINT_NAMES[ancestor]!]!;
            if (!isAncestor(bones, carrier, bone)) followers.set(bone, carrier);
        }
    });

    const fingers = prepareFingers(rig, bones, restPositions, restRotations, facing, swings, tPose);

    const order: number[] = [];
    const seen = new Set<number>();
    const visit = (bone: number) => {
        if (seen.has(bone)) return;
        seen.add(bone);
        const { parent } = bones[bone]!;
        if (parent >= 0) visit(parent);
        const carrier = followers.get(bone);
        if (carrier !== undefined) visit(carrier);
        order.push(bone);
    };
    bones.forEach((_, bone) => visit(bone));

    const sides = (['left', 'right'] as const).map((side) => ({
        hip: rig.joints[`${side}_hip`]!,
        knee: rig.joints[`${side}_knee`]!,
        ankle: rig.joints[`${side}_ankle`]!,
        joint: JOINT_INDEX[`${side}_ankle`],
    }));
    const [left] = sides;
    const distance = (a: number, b: number) => restPositions[a]!.distanceTo(restPositions[b]!);
    const legLength = distance(left!.hip, left!.knee) + distance(left!.knee, left!.ankle);
    const offset = (joint: JointName) =>
        new Vector3().fromArray(skeleton.offsets, JOINT_INDEX[joint] * 3).length();

    return {
        bones,
        order,
        restPositions,
        restRotations,
        restLocalRotations,
        restLocalOffsets,
        facing,
        joints: rig.joints,
        tPose,
        followers,
        pelvis: rig.joints.pelvis!,
        legLength,
        userLegLength: offset('left_knee') + offset('left_ankle'),
        sides,
        floor: Math.min(...sides.map(({ ankle }) => restPositions[ankle]!.y)),
        fingers,
    };
}

/** Finger swings, as for body bones: each bone aimed at the next mapped bone of its finger (or its own child). */
function prepareFingers(
    rig: RigModel,
    bones: readonly RigBone[],
    restPositions: readonly Vector3[],
    restRotations: readonly Quaternion[],
    facing: Quaternion,
    swings: readonly (Quaternion | undefined)[],
    tPose: (Quaternion | null)[],
): FingerBone[] {
    const result: FingerBone[] = [];
    const childOf = (bone: number) => bones.findIndex(({ parent }) => parent === bone);
    for (const side of ['left', 'right'] as const) {
        const map = rig.fingers?.[side];
        if (!map) continue;
        const rest = side === 'left' ? LEFT_HAND_REST_DIRECTIONS : RIGHT_HAND_REST_DIRECTIONS;
        const wristSwing = swings[JOINT_INDEX[`${side}_wrist`]] ?? new Quaternion();
        for (let finger = 0; finger < 5; finger++) {
            let previous = wristSwing;
            for (let k = 0; k < 3; k++) {
                const joint = finger * 3 + k;
                const bone = map[HAND_JOINT_NAMES[joint]!];
                if (bone === undefined) continue;
                const nextJoint = [joint + 1, joint + 2].find((next) => next < finger * 3 + 3 && map[HAND_JOINT_NAMES[next]!] !== undefined);
                const target = nextJoint !== undefined ? map[HAND_JOINT_NAMES[nextJoint]!]! : childOf(bone);
                let swing = previous.clone();
                if (target >= 0) {
                    const from = restPositions[target]!.clone().sub(restPositions[bone]!).applyQuaternion(facing);
                    if (from.lengthSq() > 1e-12) {
                        // Sum of rest directions up to the target; the last joint carries on its own way.
                        const last = nextJoint ?? Math.min(joint + 1, finger * 3 + 2);
                        const to = new Vector3();
                        for (let j = joint + 1; j <= last; j++) to.add(new Vector3(...rest[j]!));
                        if (last === joint) to.set(...rest[joint]!);
                        swing = new Quaternion().setFromUnitVectors(from.normalize(), to.normalize());
                    }
                }
                tPose[bone] = swing.clone().multiply(facing).multiply(restRotations[bone]!);
                previous = swing;
                result.push({ bone, side, joint });
            }
        }
    }
    return result;
}

