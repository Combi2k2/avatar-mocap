/** Small vector and quaternion maths on plain tuples. Quaternions are [x, y, z, w]. */

export type Vec3 = readonly [number, number, number];
export type Quat = readonly [number, number, number, number];

/** A position and a rotation in world space. */
export interface Transform {
    pos: Vec3;
    rot: Quat;
}

export const IDENTITY: Quat = [0, 0, 0, 1];

export const add = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
export const scale = (v: Vec3, s: number): Vec3 => [v[0] * s, v[1] * s, v[2] * s];
export const cross = (a: Vec3, b: Vec3): Vec3 => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
];

/** a x b: turn by b, then by a. */
export function multiply([ax, ay, az, aw]: Quat, [bx, by, bz, bw]: Quat): Quat {
    return [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ];
}

/** v turned by q. */
export function rotate([x, y, z, w]: Quat, v: Vec3): Vec3 {
    const t = scale(cross([x, y, z], v), 2);
    return add(add(v, scale(t, w)), cross([x, y, z], t));
}

/** Element i of a flat array of 3-vectors or quaternions. */
export const vecAt = (a: ArrayLike<number>, i: number): Vec3 => [a[i * 3]!, a[i * 3 + 1]!, a[i * 3 + 2]!];
export const quatAt = (a: ArrayLike<number>, i: number): Quat => [a[i * 4]!, a[i * 4 + 1]!, a[i * 4 + 2]!, a[i * 4 + 3]!];
