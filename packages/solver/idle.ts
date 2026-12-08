import { JOINT_INDEX, JOINT_COUNT, type JointName } from '@/schema';
import { Quaternion, Vector3 } from 'three';
import type { Posture } from './posture';

const X = new Vector3(1, 0, 0);
const Y = new Vector3(0, 1, 0);
const Z = new Vector3(0, 0, 1);
const degrees = (value: number) => (value * Math.PI) / 180;
const turn = (axis: Vector3, angle: number) =>
    new Quaternion().setFromAxisAngle(axis, degrees(angle));

type Pose = Partial<Record<JointName, Quaternion>>;

const ARMS: Pose = {
    left_shoulder: turn(Z, -75),
    right_shoulder: turn(Z, 75),
    left_elbow: turn(Y, -15),
    right_elbow: turn(Y, 15),
};

const STANDING: Pose = { ...ARMS, left_hip: turn(Z, 3), right_hip: turn(Z, -3) };

const SEATED: Pose = {
    ...ARMS,
    left_hip: turn(X, -85),
    right_hip: turn(X, -85),
    left_knee: turn(X, 85),
    right_knee: turn(X, 85),
};

function toTable(pose: Pose): readonly Quaternion[] {
    const table = Array.from({ length: JOINT_COUNT }, () => new Quaternion());
    for (const [name, rotation] of Object.entries(pose)) {
        table[JOINT_INDEX[name as JointName]] = rotation;
    }
    return table;
}

const STANDING_TABLE = toTable(STANDING);

/** The local rotations a hidden joint settles into. */
export const IDLE_POSES: Record<Posture, readonly Quaternion[]> = {
    standing: STANDING_TABLE,
    'upper-body': STANDING_TABLE,
    seated: toTable(SEATED),
};
