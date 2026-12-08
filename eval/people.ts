// Shared maths for scoring the people tracker on logged candidates (eval/test/people.test.ts).

/** Limb segments, then shoulder width, hip width and the two torso sides, as landmark pairs. */
export const SHAPE_SEGMENTS: readonly (readonly [number, number])[] = [
    [11, 13], [13, 15], [12, 14], [14, 16], [23, 25], [25, 27], [24, 26], [26, 28],
    [11, 12], [23, 24], [11, 23], [12, 24],
];

const MIN_VISIBILITY = 0.5;
const MIN_WORLD_LENGTH = 0.05; // metres; shorter than this, the ratio is mostly noise

const visible = (image: ArrayLike<number>, i: number) => image[i * 4 + 3]! >= MIN_VISIBILITY;

/** Shoulders-to-hips length in image height units (x corrected by `aspect` = width / height), or null unless all four are seen. */
export function torsoLength(image: ArrayLike<number>, aspect: number): number | null {
    const center = torsoCenter(image, aspect);
    return center ? center.length : null;
}

/** Torso midpoint and length, in image height units. Null unless the four torso points are seen. */
export function torsoCenter(image: ArrayLike<number>, aspect: number): { x: number; y: number; length: number } | null {
    if (![11, 12, 23, 24].every((i) => visible(image, i))) return null;
    const mid = (a: number, b: number, k: number) => (image[a * 4 + k]! + image[b * 4 + k]!) / 2;
    const sx = mid(11, 12, 0) * aspect, sy = mid(11, 12, 1);
    const hx = mid(23, 24, 0) * aspect, hy = mid(23, 24, 1);
    return { x: (sx + hx) / 2, y: (sy + hy) / 2, length: Math.hypot(sx - hx, sy - hy) };
}

/**
 * How much a body's 2D shape disagrees with its own 3D shape: max over median of image length
 * divided by world length on x and y, across the segments both seen and long enough. A body seen
 * by one camera has about one ratio; a skeleton drawn across two people doesn't. Null when fewer
 * than four segments qualify.
 */
export function shapeSpread(image: ArrayLike<number>, world: ArrayLike<number>, aspect: number): number | null {
    const ratios: number[] = [];
    for (const [a, b] of SHAPE_SEGMENTS) {
        if (!visible(image, a) || !visible(image, b)) continue;
        const w = Math.hypot(world[a * 3]! - world[b * 3]!, world[a * 3 + 1]! - world[b * 3 + 1]!);
        if (w <= MIN_WORLD_LENGTH) continue;
        const d = Math.hypot((image[a * 4]! - image[b * 4]!) * aspect, image[a * 4 + 1]! - image[b * 4 + 1]!);
        ratios.push(d / w);
    }
    if (ratios.length < 4) return null;
    ratios.sort((x, y) => x - y);
    const mid = ratios.length >> 1;
    const median = ratios.length % 2 ? ratios[mid]! : (ratios[mid - 1]! + ratios[mid]!) / 2;
    return median > 0 ? ratios[ratios.length - 1]! / median : null;
}

/** Value at quantile q (0-1) of the values, nearest rank. NaN if empty. */
export function quantile(values: readonly number[], q: number): number {
    if (!values.length) return NaN;
    const sorted = [...values].sort((a, b) => a - b);
    return sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))]!;
}
