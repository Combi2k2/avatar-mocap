// Snaps: a point jumps somewhere and comes straight back. Real bodies have mass, so they can't
// do that; a detector that briefly locks onto the wrong place does. The size of a jump is in torso
// lengths, so close-ups and wide shots compare.

/** A jump at least this big, in torso lengths, counts. */
export const SNAP_SIZE = 0.25;
/** It must come back within this many frames: a third of a second at 24 FPS. */
export const SNAP_FRAMES = 8;
/** A one-frame move this big, in torso lengths, is a jump whether or not it comes back. */
export const JUMP_SIZE = 0.5;

export interface SnapStats {
    /** Point-frames scored. */
    samples: number;
    /** Jumps of SNAP_SIZE or more that come back to where they started within SNAP_FRAMES. */
    snaps: number;
    /** Moves of JUMP_SIZE or more in one frame. */
    jumps: number;
    /** Median and 95th percentile of the second difference, in torso lengths per frame squared. */
    roughness: { p50: number; p95: number };
    /** Seconds holding the most snaps. */
    worst: { second: number; snaps: number }[];
}

/** `frames[i]` is every point's position that frame (dims numbers each), or null when unseen. */
export function snapStats(
    times: readonly number[],
    frames: readonly (ArrayLike<number> | null)[],
    dims: number,
    torso: number,
): SnapStats {
    const points = frames.find(Boolean)!.length / dims;
    const at = (i: number, p: number) => {
        const frame = frames[i];
        return frame ? Array.from({ length: dims }, (_, k) => frame[p * dims + k]! / torso) : null;
    };
    const distance = (a: number[], b: number[]) => Math.hypot(...a.map((v, k) => v - b[k]!));
    const rough: number[] = [];
    let snaps = 0;
    let jumps = 0;
    let samples = 0;
    const bySecond = new Map<number, number>();
    for (let i = 1; i < frames.length - 1; i++) {
        for (let p = 0; p < points; p++) {
            const before = at(i - 1, p);
            const now = at(i, p);
            const after = at(i + 1, p);
            if (!before || !now || !after) continue;
            samples++;
            rough.push(distance(now.map((v, k) => 2 * v - before[k]! - after[k]!), before.map(() => 0)));
            if (distance(now, before) >= JUMP_SIZE) jumps++;
            if (distance(now, before) < SNAP_SIZE) continue;
            // Away from `before`, then back near it soon after.
            for (let j = i + 1; j <= Math.min(i + SNAP_FRAMES, frames.length - 1); j++) {
                const back = at(j, p);
                if (!back) break;
                if (distance(back, before) < SNAP_SIZE / 2) {
                    snaps++;
                    const second = Math.floor(times[i]!);
                    bySecond.set(second, (bySecond.get(second) ?? 0) + 1);
                    break;
                }
            }
        }
    }
    rough.sort((a, b) => a - b);
    const quantile = (q: number) => rough[Math.floor(q * (rough.length - 1))] ?? 0;
    return {
        samples,
        snaps,
        jumps,
        roughness: { p50: quantile(0.5), p95: quantile(0.95) },
        worst: [...bySecond.entries()].sort((a, b) => b[1] - a[1]).slice(0, 5).map(([second, n]) => ({ second, snaps: n })),
    };
}

export function formatSnaps(label: string, stats: SnapStats): string {
    const rate = stats.samples ? (100 * stats.snaps) / stats.samples : 0;
    return (
        `${label.padEnd(34)} snaps ${rate.toFixed(2).padStart(5)}% (${String(stats.snaps).padStart(4)})` +
        ` · jumps ${((100 * stats.jumps) / Math.max(stats.samples, 1)).toFixed(2).padStart(5)}%` +
        ` · roughness p50 ${stats.roughness.p50.toFixed(3)} p95 ${stats.roughness.p95.toFixed(3)}` +
        (stats.worst.length ? ` · worst ${stats.worst.map((w) => `${w.second}s×${w.snaps}`).join(' ')}` : '')
    );
}
