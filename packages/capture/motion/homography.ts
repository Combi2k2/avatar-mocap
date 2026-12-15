// 3x3 homographies between pictures, row by row, in 0-1 image units.

export type Homography = readonly number[];

export const IDENTITY: Homography = [1, 0, 0, 0, 1, 0, 0, 0, 1];

/** Scaled so the last entry is 1. */
const normalized = (h: readonly number[]): Homography => h.map((value) => value / h[8]!);

/** `a` after `b`. */
export function compose(a: Homography, b: Homography): Homography {
    return normalized(Array.from({ length: 9 }, (_, i) => {
        const [row, col] = [Math.floor(i / 3) * 3, i % 3];
        return a[row]! * b[col]! + a[row + 1]! * b[col + 3]! + a[row + 2]! * b[col + 6]!;
    }));
}

export function invert(h: Homography): Homography {
    const [a, b, c, d, e, f, g, i, j] = h as [number, number, number, number, number, number, number, number, number];
    return normalized([
        e * j - f * i, c * i - b * j, b * f - c * e,
        f * g - d * j, a * j - c * g, c * d - a * f,
        d * i - e * g, b * g - a * i, a * e - b * d,
    ]);
}

export function apply(h: Homography, x: number, y: number): [number, number] {
    const w = h[6]! * x + h[7]! * y + h[8]!;
    return [(h[0]! * x + h[1]! * y + h[2]!) / w, (h[3]! * x + h[4]! * y + h[5]!) / w];
}

/** The shift, turn and even zoom closest to `h` over the middle of the picture. `aspect`: width over height. */
export function similarityOf(h: Homography, aspect: number): Homography {
    // A grid of points, in picture heights from the middle, and where each one goes.
    const pairs = [-1, -0.5, 0, 0.5, 1].flatMap((i) => [-1, 0, 1].map((j) => {
        const [x, y] = [0.35 * i, 0.35 * j];
        const [u, v] = apply(h, x + 0.5, y + 0.5);
        return [x * aspect, y, (u - 0.5) * aspect, v - 0.5] as const;
    }));
    // Least squares. The grid is centred, so the shift is the mean.
    let [shiftX, shiftY, along, across, size] = [0, 0, 0, 0, 0];
    for (const [x, y, u, v] of pairs) {
        shiftX += u / pairs.length;
        shiftY += v / pairs.length;
        along += x * u + y * v;
        across += x * v - y * u;
        size += x * x + y * y;
    }
    return similarity(along / size, across / size, shiftX, shiftY, aspect);
}

/** Zoom and turn about the middle (`along`, `across` are zoom times cosine and sine), then a shift in picture heights. */
export function similarity(along: number, across: number, shiftX: number, shiftY: number, aspect: number): Homography {
    const toUnits = (x: number, y: number) => [x / aspect, y] as const;
    const [b, d] = [-across / aspect, across * aspect];
    const [c, f] = toUnits(shiftX, shiftY);
    return [along, b, c + 0.5 - 0.5 * (along + b), d, along, f + 0.5 - 0.5 * (d + along), 0, 0, 1];
}
