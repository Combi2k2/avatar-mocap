import { NOSE } from '@/schema';
import { assign } from '../hungarian';

// Each detected face matched to the body it belongs to.

/**
 * Whose face each detected face is: one assignment over every person's nose, nearest first. A
 * face can only go to a body whose nose lies within its outline, give or take half its size.
 * `faces` are 478 x 3 landmark lists; returns each person's face index, by slot, or -1.
 */
export function matchFace2Body(
    faces: readonly ArrayLike<number>[],
    poses: readonly (ArrayLike<number> | undefined)[],     // each person's pose image, by slot
): number[] {
    const outlines = faces.map((face) => {
        let [left, right, top, bottom] = [Infinity, -Infinity, Infinity, -Infinity];
        for (let p = 0; p < face.length; p += 3) {
            left = Math.min(left, face[p]!);
            right = Math.max(right, face[p]!);
            top = Math.min(top, face[p + 1]!);
            bottom = Math.max(bottom, face[p + 1]!);
        }
        return { left, right, top, bottom, margin: Math.max(right - left, bottom - top) * 0.5 };
    });
    const cost = poses.map((image) => outlines.map(({ left, right, top, bottom, margin }) => {
        if (!image) return Infinity;
        const [x, y] = [image[NOSE * 4]!, image[NOSE * 4 + 1]!];
        if (x < left - margin || x > right + margin || y < top - margin || y > bottom + margin) return Infinity;
        return Math.hypot(x - (left + right) / 2, y - (top + bottom) / 2);
    }));
    return assign(cost);
}
