// MediaPipe Face Mesh indices. Left and right are the person's own, so left shows on the image's
// right when the camera isn't mirrored. Curves run outer to inner.

export const LANDMARK_COUNT = 478;

export const NOSE_TIP = 4;
export const CHIN     = 152;

export const OUTER_LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185];
export const INNER_LIPS = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191];

export const R_BROW = [70, 63, 105, 66, 107];
export const L_BROW = [300, 293, 334, 296, 336];

export const R_EYE_CORNERS = [33, 133];  // outer, inner
export const L_EYE_CORNERS = [263, 362];

export const R_UPPER_LID = [33, 246, 161, 160, 159, 158, 157, 173, 133];
export const L_UPPER_LID = [263, 466, 388, 387, 386, 385, 384, 398, 362];
export const R_LOWER_LID = [33, 7, 163, 144, 145, 153, 154, 155, 133];  // not stored
export const L_LOWER_LID = [263, 249, 390, 373, 374, 380, 381, 382, 362];

export const R_CHEEK = [50, 205, 234, 127];
export const L_CHEEK = [280, 425, 454, 356];

export const NOSE     = [1, 4, 98, 327];
export const JAW      = [152, 148, 377, 176, 400, 172, 397, 136, 365];
export const FOREHEAD = [10, 109, 338];

/** A face's size: the distance between the outer eye corners. `at` gives a landmark's position. */
export function eyeSpan(at: (landmark: number) => ArrayLike<number>): number {
    const a = at(R_EYE_CORNERS[0]);
    const b = at(L_EYE_CORNERS[0]);
    return Math.hypot(...Array.from(a, (value, axis) => value - b[axis]!));
}

/** Barely move with expression: the centre of face space. */
export const STEADY = [33, 263, 168, 6];

/** Moved by the warp. Inner lips and lids are left to the patches (plan/06). */
export const FACE_ANCHORS = [
    ...FOREHEAD,
    ...OUTER_LIPS,
    ...NOSE,
    ...JAW,
    ...R_CHEEK, ...R_BROW, ...R_EYE_CORNERS,
    ...L_CHEEK, ...L_BROW, ...L_EYE_CORNERS,
];

/** Stored in a face model, in this order. */
export const FACE_POINTS = [...new Set([...FACE_ANCHORS, ...INNER_LIPS, ...R_UPPER_LID, ...L_UPPER_LID])];

function rotateBack(x: number, y: number, z: number, q: ArrayLike<number>) {
    // Rotates by the inverse of quaternion q.
    const ux = -q[0]!, uy = -q[1]!, uz = -q[2]!, qw = q[3]!;
    const tx = 2 * (uy * z - uz * y);
    const ty = 2 * (uz * x - ux * z);
    const tz = 2 * (ux * y - uy * x);
    return [x + qw * tx + uy * tz - uz * ty, y + qw * ty + uz * tx - ux * tz, z + qw * tz + ux * ty - uy * tx] as const;
}

/**
 * Image landmarks (478 x 3, x and y 0 to 1) to face space, where only expression changes:
 * +X image right, +Y up, +Z out of the face, head straight, outer eye corners 1 apart.
 * Returns FACE_POINTS only.
 */
export function toFaceSpace(
    landmarks: ArrayLike<number>,
    imageAspect: number,
    headRotation: ArrayLike<number>,
): Float32Array {
    const point = (i: number) => [
        landmarks[i * 3]! * imageAspect,
        -landmarks[i * 3 + 1]!,
        -landmarks[i * 3 + 2]! * imageAspect,
    ] as const;

    const centre = [0, 0, 0];
    const size = eyeSpan(point);

    for (const i of STEADY)
        point(i).forEach((value, axis) => (centre[axis]! += value / STEADY.length));

    const shape = new Float32Array(FACE_POINTS.length * 3);
    FACE_POINTS.forEach((landmark, i) => {
        const [x, y, z] = point(landmark);
        shape.set(rotateBack(
            (x - centre[0]!) / size,
            (y - centre[1]!) / size,
            (z - centre[2]!) / size,
            headRotation
        ), i * 3);
    });
    return shape;
}
