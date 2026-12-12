import { JOINT_NAMES, type JointName } from '@/schema';
import { Quaternion, Vector3 } from 'three';

const Y = new Vector3(0, 1, 0);
const Z = new Vector3(0, 0, 1);
const turn = (axis: Vector3, angle: number) =>
    new Quaternion().setFromAxisAngle(axis, (angle * Math.PI) / 180);

const STANDING: Partial<Record<JointName, Quaternion>> = {
    left_shoulder: turn(Z, -75),
    right_shoulder: turn(Z, 75),
    left_elbow: turn(Y, -15),
    right_elbow: turn(Y, 15),
    left_hip: turn(Z, 3),
    right_hip: turn(Z, -3)
};

/** The local rotations a hidden joint settles into, by joint index. */
export const IDLE_POSE: readonly Quaternion[] = JOINT_NAMES.map((name) => STANDING[name] ?? new Quaternion());
