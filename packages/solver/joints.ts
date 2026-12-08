import { JOINT_COUNT } from '@/schema';

export interface JointTrackingOptions {
    enterVisibility: number;
    exitVisibility: number;
    enterSeconds: number; // how long a joint must stay good before it's trusted again
    blinkSeconds: number; // how long the whole body may vanish without losing trust
}

/** Trust thresholds, low so limbs don't freeze; the gap between them stops flicker. Tuned on dance videos. */
export const DEFAULT_JOINT_TRACKING: JointTrackingOptions = {
    enterVisibility: 0.45,
    exitVisibility: 0.3,
    enterSeconds: 0,
    blinkSeconds: 0.2,
};

/**
 * Which joints to trust: lost at once, regained only at a higher score. A whole body missing for a
 * frame or two is a detector blink, so trust is kept.
 */
export class JointTracking {
    readonly trusted = new Uint8Array(JOINT_COUNT);
    private readonly goodSince = new Float64Array(JOINT_COUNT).fill(NaN);
    private lastPresent = -Infinity;
    /** Whether the body is missing this frame, but only for a blink, so trust is kept. */
    blinking = false;

    constructor(private readonly options = DEFAULT_JOINT_TRACKING) {}

    /** `present` is whether there was a body at all this frame. */
    update(t: number, observed: ArrayLike<number>, visibility: ArrayLike<number>, present = true): Uint8Array {
        const { enterVisibility, exitVisibility, enterSeconds, blinkSeconds } = this.options;
        this.blinking = !present && t - this.lastPresent <= blinkSeconds;
        if (present) this.lastPresent = t;
        else if (this.blinking) return this.trusted;
        for (let joint = 0; joint < JOINT_COUNT; joint++) {
            const score = visibility[joint]!;
            if (this.trusted[joint]) {
                if (!observed[joint] || score < exitVisibility) {
                    this.trusted[joint] = 0;
                    this.goodSince[joint] = NaN;
                }
            } else if (!observed[joint] || score < enterVisibility) {
                this.goodSince[joint] = NaN;
            } else {
                if (Number.isNaN(this.goodSince[joint]!)) this.goodSince[joint] = t;
                if (t - this.goodSince[joint]! >= enterSeconds) this.trusted[joint] = 1;
            }
        }
        return this.trusted;
    }
}
