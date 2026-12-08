// The page's choice of pose model: a guess from the device, then a step down while it runs slow.
import type { Model } from './protocol';

export interface DeviceHints {
    cores?: number;     // navigator.hardwareConcurrency
    memoryGB?: number;  // navigator.deviceMemory, Chrome only
    mobile?: boolean;
}

/** The next lighter model, or null. */
export const LIGHTER: Record<Model, Model | null> = { heavy: 'full', full: 'lite', lite: null };

/** A starting model from device hints. */
export function initialModel({ cores, memoryGB, mobile }: DeviceHints): Model {
    if (mobile) return 'lite';
    if ((cores !== undefined && cores <= 4) || (memoryGB !== undefined && memoryGB <= 4)) return 'lite';
    return 'full';
}

export interface ModelSelectorOptions {
    minFps: number;         // below this for `seconds`, step down
    seconds: number;
    settleSeconds: number;  // ignored while a new model warms up
}

export const DEFAULT_MODEL_SELECTOR: ModelSelectorOptions = { minFps: 22, seconds: 4, settleSeconds: 3 };

/** Steps down to a lighter model while fps stays low; never back up, so it can't flap. */
export class ModelSelector {
    private slowSince: number | null = null;
    private settledAt: number;

    constructor(
        private current: Model,
        now: number,
        private readonly options: ModelSelectorOptions = DEFAULT_MODEL_SELECTOR,
    ) {
        this.settledAt = now + options.settleSeconds;
    }

    get model(): Model {
        return this.current;
    }

    /** `now` in seconds. Returns the model to switch to, or null. */
    sample(now: number, fps: number): Model | null {
        if (now < this.settledAt) return null;
        if (fps >= this.options.minFps) {
            this.slowSince = null;
            return null;
        }
        this.slowSince ??= now;
        if (now - this.slowSince < this.options.seconds) return null;
        const next = LIGHTER[this.current];
        this.slowSince = null;
        if (!next) return null;
        this.current = next;
        this.settledAt = now + this.options.settleSeconds;
        return next;
    }
}
