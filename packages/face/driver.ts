import {
    BLENDSHAPE_COUNT,
    BLENDSHAPE_NAMES,
    type FaceFrame
} from '@/schema';

const SMOOTH_SECONDS = 0.04;
const FADE_SECONDS = 0.3;
const BLINK_CLOSED = 0.6;   // tracked blinks rarely reach 1, so treat this as shut
const BLINKS = [
    'eyeBlinkLeft',
    'eyeBlinkRight'
].map((name) => BLENDSHAPE_NAMES.indexOf(name as never));

/** A score measured from neutral: 0 at neutral, 1 at full. */
export const relativeScore = (score: number, neutral: number) =>
    Math.min(1, Math.max(0, (score - neutral) / Math.max(1 - neutral, 0.2)));

const BINS = 100;    // histogram bins per blendshape, over scores 0 to 1
const WARM_UP = 30;  // frames seen before the median is trusted

/**
 * Turns raw scores into clean ones: measured from neutral, lightly smoothed, fading when lost.
 * Neutral is each blendshape's median score so far, kept as a histogram so memory stays fixed.
 */
export class FaceDriver {
    private readonly scores = new Float32Array(BLENDSHAPE_COUNT);
    private lastT: number | null = null;
    private readonly neutral = new Float32Array(BLENDSHAPE_COUNT);
    private readonly counts = new Uint32Array(BLENDSHAPE_COUNT * BINS);
    private seen = 0;

    private observe(blendshapes: ArrayLike<number>): void {
        this.seen++;
        for (let i = 0; i < BLENDSHAPE_COUNT; i++) {
            const bin = Math.min(BINS - 1, Math.max(0, Math.floor(blendshapes[i]! * BINS)));
            this.counts[i * BINS + bin]!++;
            if (this.seen < WARM_UP) continue;
            let below = 0, b = 0;
            while ((below += this.counts[i * BINS + b]!) * 2 < this.seen) b++;
            this.neutral[i] = (b + 0.5) / BINS;
        }
    }

    update(t: number, face: FaceFrame | undefined): Float32Array {
        if (face) this.observe(face.blendshapes);
        const dt = this.lastT === null ? Infinity : Math.max(t - this.lastT, 0);
        const ease = 1 - Math.exp(-dt / (face ? SMOOTH_SECONDS : FADE_SECONDS));
        this.lastT = t;

        for (let i = 0; i < BLENDSHAPE_COUNT; i++) {
            let target = face ? relativeScore(face.blendshapes[i]!, this.neutral[i]!) : 0;
            if (BLINKS.includes(i)) {
                target = Math.min(1, target / BLINK_CLOSED);
                // Blinks are too quick to smooth, or they'd never reach closed.
                if (face) {
                    this.scores[i] = target;
                    continue;
                }
            }
            this.scores[i]! += (target - this.scores[i]!) * ease;
        }
        return this.scores;
    }
}
