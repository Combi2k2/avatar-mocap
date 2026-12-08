import { MathUtils, Quaternion, Vector3 } from 'three';

/** Reads the nth point from a flat x, y, z array. */
export function readPoint(points: ArrayLike<number>, index: number): Vector3 {
    return new Vector3(points[index * 3], points[index * 3 + 1], points[index * 3 + 2]);
}

/** The smallest turn that takes `base` to where `rest` points along `target`. */
export function aim(base: Quaternion, rest: Vector3, target: Vector3): Quaternion {
    const from = rest.clone().applyQuaternion(base);
    return new Quaternion().setFromUnitVectors(from, target).multiply(base);
}

/**
 * Spins a rotation around `axis` until `restSide` lines up with `side`. A weak source gets
 * less say, so the spin fades out as the source degrades, and the rotation keeps its last twist.
 */
export function spinTowards(
    rotation: Quaternion,
    axis: Vector3,
    restSide: Vector3,
    side: Vector3,
    strength: number,
): Quaternion {
    const weight = MathUtils.smoothstep(strength, 0.15, 0.4);
    const current = restSide.clone().applyQuaternion(rotation).projectOnPlane(axis);
    const wanted = side.clone().projectOnPlane(axis);
    if (weight === 0 || current.lengthSq() < 1e-12 || wanted.lengthSq() < 1e-12) return rotation;
    const angle = Math.atan2(current.clone().cross(wanted).dot(axis), current.dot(wanted));
    return new Quaternion().setFromAxisAngle(axis, angle * weight).multiply(rotation);
}

/** Aims `rest` along `target`, then uses `side` for the twist around it. */
export function aimWithSide(
    base: Quaternion,
    rest: Vector3,
    target: Vector3,
    restSide: Vector3,
    side: Vector3,
): Quaternion {
    const length = side.length();
    if (length < 1e-9) return aim(base, rest, target);
    const strength = side.clone().projectOnPlane(target).length() / length;
    return spinTowards(aim(base, rest, target), target, restSide, side, strength);
}

/** How far a rotation turns around `axis`, in radians from -PI to PI. */
export function twistAngle(rotation: Quaternion, axis: Vector3): number {
    const along = rotation.x * axis.x + rotation.y * axis.y + rotation.z * axis.z;
    const angle = 2 * Math.atan2(along, rotation.w);
    return angle > Math.PI ? angle - 2 * Math.PI : angle < -Math.PI ? angle + 2 * Math.PI : angle;
}

/** Caps the twist around `axis`, leaving where the axis itself points unchanged. */
export function limitTwist(rotation: Quaternion, axis: Vector3, limit: number): Quaternion {
    const angle = twistAngle(rotation, axis);
    if (Math.abs(angle) <= limit) return rotation;
    const excess = MathUtils.clamp(angle, -limit, limit) - angle;
    return rotation.clone().multiply(new Quaternion().setFromAxisAngle(axis, excess));
}

/** q and -q are the same rotation. Picking the one nearest the last frame keeps tracks smooth. */
export function continueQuaternion(rotation: Quaternion, previous: Quaternion): Quaternion {
    return rotation.dot(previous) < 0
        ? new Quaternion(-rotation.x, -rotation.y, -rotation.z, -rotation.w)
        : rotation;
}

/** Just the turn around the vertical axis. */
export function yawOf(rotation: Quaternion): Quaternion {
    const forward = new Vector3(0, 0, 1).applyQuaternion(rotation);
    return new Quaternion().setFromAxisAngle(new Vector3(0, 1, 0), Math.atan2(forward.x, forward.z));
}
