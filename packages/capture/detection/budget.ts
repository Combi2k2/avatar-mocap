// Falls back from GPU to CPU when the GPU runs slow.
export type BudgetDecision = 'tryCPU' | 'keepCPU' | 'restoreGPU' | null;

const WARMUP_FRAMES = 5;
const WINDOW_SAMPLES = 16;
const WINDOW_MS = 1000;
const COOLDOWN_MS = 30_000;
const BAD_WINDOWS = 2;
const MAX_MEAN_MS = 1000 / 30;
const MIN_FPS = 15;

interface WindowStats {
    mean: number;
    fps: number;
}

/**
 * Two slow windows on GPU start one CPU trial; CPU stays only if clearly better, so it can't flap.
 * Adapted from Mesh Avatar Studio's `tracking-budget.js` (THIRD_PARTY.md).
 */
export class DelegateBudget {
    private mode: 'GPU' | 'trial' | 'CPU' = 'GPU';
    private frames = 0;
    private bad = 0;
    private samples: number[] = [];
    private windowStart: number | null = null;
    private cooldownUntil = -Infinity;
    private gpu: WindowStats = { mean: 0, fps: 0 };

    /** One frame's inference time and the clock, in ms. */
    sample(elapsed: number, now: number): BudgetDecision {
        if (now < this.cooldownUntil || ++this.frames <= WARMUP_FRAMES) return null;
        this.windowStart ??= now;
        this.samples.push(elapsed);
        if (this.samples.length < WINDOW_SAMPLES || now - this.windowStart < WINDOW_MS) return null;

        const stats: WindowStats = {
            mean: this.samples.reduce((sum, value) => sum + value, 0) / this.samples.length,
            fps: ((this.samples.length - 1) * 1000) / (now - this.windowStart),
        };
        this.samples = [];
        this.windowStart = null;

        if (this.mode === 'trial') {
            const better = stats.mean < this.gpu.mean * 0.85 && stats.fps > this.gpu.fps * 1.1;
            this.mode = better ? 'CPU' : 'GPU';
            this.cooldownUntil = now + COOLDOWN_MS;
            this.frames = 0;
            this.bad = 0;
            return better ? 'keepCPU' : 'restoreGPU';
        }
        if (this.mode === 'CPU') return null;

        this.bad = stats.mean > MAX_MEAN_MS || stats.fps < MIN_FPS ? this.bad + 1 : 0;
        if (this.bad < BAD_WINDOWS) return null;
        this.gpu = stats;
        this.mode = 'trial';
        this.frames = 0;
        return 'tryCPU';
    }

    /** The switch failed. */
    failed(now: number): void {
        this.mode = 'GPU';
        this.cooldownUntil = now + COOLDOWN_MS;
        this.frames = 0;
        this.bad = 0;
        this.samples = [];
        this.windowStart = null;
    }
}
