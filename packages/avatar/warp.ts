import { solve } from '@/schema';

/** Wendland's function: 1 at the centre, smooth, and exactly 0 from `radius` on. */
export function wendland(distance: number, radius: number): number {
    const r = distance / radius;
    return r >= 1 ? 0 : (1 - r) ** 4 * (4 * r + 1);
}

const dist = (a: ArrayLike<number>, i: number, b: ArrayLike<number>, j: number) =>
    Math.hypot(a[i]! - b[j]!, a[i + 1]! - b[j + 1]!, a[i + 2]! - b[j + 2]!);

/**
 * A smooth movement of space that takes each anchor exactly where it should go. `moves` has one
 * row per anchor, with any number of columns, so all shapes can be solved at once.
 */
export class Warp {
    private readonly weights: Float64Array;

    constructor(
        private readonly anchors: ArrayLike<number>,    // anchors x 3
        moves: ArrayLike<number>,                       // anchors x columns
        private readonly columns: number,
        private readonly radius: number,
    ) {
        const count = anchors.length / 3;
        const k = new Float64Array(count * count);
        for (let i = 0; i < count; i++)
        for (let j = 0; j < count; j++) k[i * count + j] = wendland(dist(anchors, i * 3, anchors, j * 3), radius)

        // Two anchors in almost the same place would otherwise pull the answer apart.
        for (let i = 0; i < count; i++) k[i * count + i]! += 1e-6;
        
        this.weights = solve(k, Float64Array.from(moves), count, columns);
    }

    /** Adds up every anchor's influence on one point. */
    at(point: ArrayLike<number>, offset: number, out: Float64Array): Float64Array {
        out.fill(0);
        const count = this.anchors.length / 3;
        for (let i = 0; i < count; i++) {
            const influence = wendland(dist(point, offset, this.anchors, i * 3), this.radius);
            if (influence === 0) continue;
            for (let c = 0; c < this.columns; c++)
                out[c]! += influence * this.weights[i * this.columns + c]!;
        }
        return out;
    }
}
