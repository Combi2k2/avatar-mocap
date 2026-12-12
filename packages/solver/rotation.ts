import { MathUtils, Quaternion, Vector3 } from 'three';

/** The nth point of a flat x, y, z array. */
export function readPoint(points: ArrayLike<number>, index: number): Vector3 {
    return new Vector3(points[index * 3], points[index * 3 + 1], points[index * 3 + 2]);
}

/** Smallest change to `basis` that points `localDir` along `worldAim`. */
export function aim(basis: Quaternion, localDir: Vector3, worldAim: Vector3): Quaternion {
    const from = localDir.clone().applyQuaternion(basis);
    return new Quaternion().setFromUnitVectors(from, worldAim).multiply(basis);
}

/**
 * Turns `basis` around `axis` (world, unit) to bring `localDir` towards `worldAim`.
 * No turn below 0.15 `strength`, the full turn from 0.4.
 */
export function twist(
    basis: Quaternion,
    axis: Vector3,
    localDir: Vector3,
    worldAim: Vector3,
    strength: number,
): Quaternion {
    const weight = MathUtils.smoothstep(strength, 0.15, 0.4);
    const current = localDir.clone().applyQuaternion(basis).projectOnPlane(axis);
    const wanted  = worldAim.clone().projectOnPlane(axis);
    if (weight === 0 || current.lengthSq() < 1e-12 || wanted.lengthSq() < 1e-12)
        return basis;
    const angle = Math.atan2(current.clone().cross(wanted).dot(axis), current.dot(wanted));
    return new Quaternion().setFromAxisAngle(axis, angle * weight).multiply(basis);
}

/** `aim`, then `twist` `localPole` towards `worldPole`, trusted by how far `worldPole` lies across the aim. */
export function orient(
    basis: Quaternion,
    localDir: Vector3,
    worldAim: Vector3,
    localPole: Vector3,
    worldPole: Vector3,
): Quaternion {
    const rot = aim(basis, localDir, worldAim);
    const len = worldPole.length();
    if (len < 1e-9) return rot;
    const strength = worldPole.clone().projectOnPlane(worldAim).length() / len;
    return twist(rot, worldAim, localPole, worldPole, strength);
}

/** The twist part of `rotation` around `localDir` (unit), from -PI to PI. */
function twistAngle(rotation: Quaternion, localDir: Vector3): number {
    const along = rotation.x * localDir.x + rotation.y * localDir.y + rotation.z * localDir.z;
    const angle = 2 * Math.atan2(along, rotation.w);
    return angle > Math.PI ? angle - 2 * Math.PI : angle < -Math.PI ? angle + 2 * Math.PI : angle;
}

/** Caps the twist around `localDir`; where `localDir` points is unchanged. */
export function limitTwist(rotation: Quaternion, localDir: Vector3, limit: number): Quaternion {
    const angle = twistAngle(rotation, localDir);
    if (Math.abs(angle) <= limit) return rotation;
    const excess = MathUtils.clamp(angle, -limit, limit) - angle;
    return rotation.clone().multiply(new Quaternion().setFromAxisAngle(localDir, excess));
}

/** The turn around vertical only. */
export function yawOf(rotation: Quaternion): Quaternion {
    const forward = new Vector3(0, 0, 1).applyQuaternion(rotation);
    return new Quaternion().setFromAxisAngle(new Vector3(0, 1, 0), Math.atan2(forward.x, forward.z));
}
