import { isLandmarkObserved } from '../frame/tracks';
import { apply, type Homography } from './homography';

/** A stretch of the first picture's plane, in its 0-1 units; the picture itself is 0 to 1 both ways. */
export interface Area {
    left: number;
    right: number;
    top: number;
    bottom: number;
}

const MARGIN         = 0.05;    // left clear on each side
const SHRINK_SECONDS = 15;      // how slowly unused room is given back
const GROW_SECONDS   = 0.3;
const MAX_SIZE       = 4;       // pictures across, at most

/** A body's truly seen landmarks (33 x (x, y, z, visibility)), in the first picture. */
export function inFirst(toFirst: Homography, image: readonly number[]): [number, number][] {
    const points: [number, number][] = [];
    for (let i = 0; i < image.length; i += 4) {
        const [x, y, visibility] = [image[i]!, image[i + 1]!, image[i + 3]!];
        if (isLandmarkObserved(x, y, visibility)) points.push(apply(toFirst, x, y));
    }
    return points;
}

/** The area holding all these points, but for the outermost 1% each way: one bad pose can't set it. */
export function areaOf(points: readonly (readonly [number, number])[]): Area | null {
    if (!points.length) return null;
    const along = (axis: 0 | 1) => {
        const sorted = points.map((point) => point[axis]).sort((a, b) => a - b);
        const cut = Math.floor(sorted.length * 0.01);
        return [sorted[cut]!, sorted[sorted.length - 1 - cut]!] as const;
    };
    const [[left, right], [top, bottom]] = [along(0), along(1)];
    return { left, right, top, bottom };
}

/** The view with the camera's motion taken out: it stays put, wide enough for everyone to walk about in. */
export class StillView {
    private area: Area = { left: 0, right: 1, top: 0, bottom: 1 };
    private last: number | null = null;

    /** `fixed`: the whole clip's area, when it is known in advance; else the view widens as people need it. */
    constructor(private readonly fixed: Area | null = null) {
        if (fixed) this.area = fixed;
    }

    /** Takes in where people are now, as `areaOf` gives it. */
    update(t: number, people: Area | null): void {
        const dt = this.last === null ? 0 : Math.max(0, t - this.last);
        this.last = t;
        if (this.fixed || !people) return;
        // Never less than one picture round the people.
        const [x, y] = [(people.left + people.right) / 2, (people.top + people.bottom) / 2];
        const need: Area = {
            left: Math.min(people.left, x - 0.5), right: Math.max(people.right, x + 0.5),
            top: Math.min(people.top, y - 0.5), bottom: Math.max(people.bottom, y + 0.5),
        };
        const ease = (from: number, to: number, outward: boolean) =>
            from + (to - from) * (1 - Math.exp(-dt / (outward ? GROW_SECONDS : SHRINK_SECONDS)));
        const { left, right, top, bottom } = this.area;
        this.area = {
            left: ease(left, need.left, people.left < left), right: ease(right, need.right, people.right > right),
            top: ease(top, need.top, people.top < top), bottom: ease(bottom, need.bottom, people.bottom > bottom),
        };
    }

    /** Where a point of the current picture is shown, 0-1. */
    show(toFirst: Homography): (x: number, y: number) => [number, number] {
        const { left, right, top, bottom } = this.area;
        const size = Math.min(MAX_SIZE, Math.max(right - left, bottom - top) * (1 + 2 * MARGIN));
        return (x, y) => {
            const [u, v] = apply(toFirst, x, y);
            return [(u - (left + right) / 2) / size + 0.5, (v - (top + bottom) / 2) / size + 0.5];
        };
    }
}
