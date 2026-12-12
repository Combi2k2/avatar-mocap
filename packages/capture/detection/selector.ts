// The page's choice of pose model: a guess from the device, then a step down while it runs slow.
import type { Model } from './protocol';

interface DeviceHints {
    cores?: number;     // navigator.hardwareConcurrency
    memGB?: number;     // navigator.deviceMemory, Chrome only
    mobile?: boolean;
}

/** The next lighter model, or null. */
export const LIGHTER: Record<Model, Model | null> = { heavy: 'full', full: 'lite', lite: null };

/** A starting model from device hints. */
export function initialModel({ cores, memGB, mobile }: DeviceHints): Model {
    if (mobile) return 'lite';
    if (cores !== undefined && cores <= 4) return 'lite';
    if (memGB !== undefined && memGB <= 4) return 'lite';
    return 'full';
}

interface ModelSelectorOptions {
    minFps: number;
    demoteSeconds: number;  // below `minFps` this long, step down
    warmupSeconds: number;  // after a model starts, fps is ignored this long
}

const DEFAULT_MODEL_SELECTOR: ModelSelectorOptions = { minFps: 22, demoteSeconds: 4, warmupSeconds: 3 };

/** Steps down to a lighter model while fps stays low; never back up, so it can't flap. */
export class ModelSelector {
    private slowSince: number | null = null;
    private warmedAt: number;

    constructor(
        private current: Model,
        now: number,
        private readonly options: ModelSelectorOptions = DEFAULT_MODEL_SELECTOR,
    ) {
        this.warmedAt = now + options.warmupSeconds;
    }

    get model(): Model {
        return this.current;
    }

    /** `now` in seconds. Returns the model to switch to, or null. */
    sample(now: number, fps: number): Model | null {
        if (now < this.warmedAt) return null;
        if (fps >= this.options.minFps) {
            this.slowSince = null;
            return null;
        }
        this.slowSince ??= now;
        if (now - this.slowSince < this.options.demoteSeconds) return null;
        const next = LIGHTER[this.current];
        this.slowSince = null;
        if (!next) return null;
        this.current = next;
        this.warmedAt = now + this.options.warmupSeconds;
        return next;
    }
}
