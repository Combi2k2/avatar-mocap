import { JOINT_COUNT } from '@/schema';

interface JointTrackerOptions {
    enterVisibility: number;
    exitVisibility: number;
    enterSeconds: number; // how long a joint must stay good before it's trusted again
    blinkSeconds: number; // how long the whole body may vanish without losing trust
}

/** Trust thresholds, low so limbs don't freeze; the gap between them stops flicker. Tuned on dance videos. */
const DEFAULT_JOINT_TRACKER: JointTrackerOptions = {
    enterVisibility: 0.45,
    exitVisibility: 0.3,
    enterSeconds: 0,
    blinkSeconds: 0.2,
};

/**
 * Which joints to trust: lost at once, regained only at a higher score. A whole body missing for a
 * frame or two is a detector blink, so trust is kept.
 */
export class JointTracker {
    private readonly trust = new Uint8Array(JOINT_COUNT);
    private readonly goodSince = new Float64Array(JOINT_COUNT).fill(NaN);
    private lastPresent = -Infinity;

    constructor(private readonly options = DEFAULT_JOINT_TRACKER) {}

    /**
     * `present` is whether there was a body at all this frame. Returns which joints to trust, and
     * `blink` when the body is missing only for a blink: trust is then kept as it was.
     */
    update(t: number, observed: ArrayLike<number>, visibility: ArrayLike<number>, present = true): { trust: Uint8Array; blink: boolean } {
        const { enterVisibility, exitVisibility, enterSeconds, blinkSeconds } = this.options;
        const blinking = !present && t - this.lastPresent <= blinkSeconds;
        if (present)    this.lastPresent = t;
        if (blinking)   return { trust: this.trust, blink: true };

        for (let joint = 0; joint < JOINT_COUNT; joint++) {
            const score = visibility[joint]!;
            if (this.trust[joint]) {
                if (!observed[joint] || score < exitVisibility) {
                    this.trust[joint] = 0;
                    this.goodSince[joint] = NaN;
                }
            } else if (!observed[joint] || score < enterVisibility) {
                this.goodSince[joint] = NaN;
            } else {
                if (Number.isNaN(this.goodSince[joint]!)) this.goodSince[joint] = t;
                if (t - this.goodSince[joint]! >= enterSeconds) this.trust[joint] = 1;
            }
        }
        return { trust: this.trust, blink: false };
    }
}
