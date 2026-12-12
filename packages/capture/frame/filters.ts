import { OneEuroFilter } from '1eurofilter';

export interface VelocityGateOptions {
    maxSpeed: number;   // metres per second
    timeout: number;    // seconds, after which a point accepts any jump
}

export const DEFAULT_GATE: VelocityGateOptions = { maxSpeed: 12, timeout: 0.25 };

/**
 * Rejects impossible jumps by holding the last good point. The allowed distance grows the longer
 * a point is held, and the timeout lets a real jump through.
 */
export class VelocityGate {
    private readonly last: Float32Array;
    private readonly lastTime: Float64Array;
    private ready = false;

    constructor(
        count: number,
        private readonly options: VelocityGateOptions = DEFAULT_GATE,
    ) {
        this.last = new Float32Array(count * 3);
        this.lastTime = new Float64Array(count);
    }

    reset(): void {
        this.ready = false;
    }

    /** Overwrites rejected points in `positions`; returns 1 for each one held. */
    apply(t: number, positions: Float32Array): Uint8Array {
        const count = this.lastTime.length;
        const held = new Uint8Array(count);
        if (!this.ready) {
            this.last.set(positions);
            this.lastTime.fill(t);
            this.ready = true;
            return held;
        }
        const { maxSpeed, timeout } = this.options;
        for (let point = 0; point < count; point++) {
            const i = point * 3;
            const elapsed = t - this.lastTime[point]!;
            const distance = Math.hypot(
                positions[i]! - this.last[i]!,
                positions[i + 1]! - this.last[i + 1]!,
                positions[i + 2]! - this.last[i + 2]!,
            );
            if (distance > maxSpeed * elapsed && elapsed < timeout) {
                positions.set(this.last.subarray(i, i + 3), i);
                held[point] = 1;
            } else {
                this.last.set(positions.subarray(i, i + 3), i);
                this.lastTime[point] = t;
            }
        }
        return held;
    }
}

export interface SmoothingOptions {
    minCutoff: number;  // Hz, lower is smoother when still
    beta: number;       // higher follows fast motion more closely
}

/** Tuned on a webcam log: strong when still, while fast moves lag about one frame. */
export const DEFAULT_SMOOTHING: SmoothingOptions = { minCutoff: 0.5, beta: 5 };


/** One Euro filters over a flat array of coordinates. */
export class PositionFilter {
    private readonly filters: OneEuroFilter[];

    constructor(length: number, { minCutoff, beta }: SmoothingOptions = DEFAULT_SMOOTHING) {
        this.filters = Array.from({ length }, () => new OneEuroFilter(30, minCutoff, beta));
    }

    reset(): void {
        for (const filter of this.filters) filter.reset();
    }

    /** Smooths `values` in place. */
    apply(t: number, values: Float32Array): void {
        this.filters.forEach((filter, i) => {
            values[i] = filter.filter(values[i]!, t);
        });
    }
}
