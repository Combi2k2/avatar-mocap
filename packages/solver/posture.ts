import type { Vector3 } from 'three';

export type Posture = 'standing' | 'seated' | 'upper-body';

export interface PostureOptions {
    seatedThighForward: number; // how much of a thigh must point forward, from 0 to 1, to be sitting
    legsGoneSeconds: number; // how long legs stay out of view before it's upper-body only
    settleSeconds: number; // how long a new posture must last before it's accepted
}

/** Starting values. Check them against real footage. */
export const DEFAULT_POSTURE: PostureOptions = {
    seatedThighForward: 0.6,
    legsGoneSeconds: 2,
    settleSeconds: 0.5,
};

/**
 * Works out the posture from the thighs. Sitting points them forward from the pelvis, unlike a
 * lunge, which also lifts them but out to the sides. A manual setting always wins.
 */
export class PostureDetector {
    override: Posture | null = null;
    private detected: Posture = 'upper-body';
    private candidate: Posture = 'upper-body';
    private candidateSince = -Infinity;
    private legsSeenAt = -Infinity;

    constructor(private readonly options = DEFAULT_POSTURE) {}

    get current(): Posture {
        return this.override ?? this.detected;
    }

    /** `thighs` holds a unit direction for each thigh in view, and `forward` is the pelvis's. */
    update(t: number, thighs: readonly Vector3[], forward: Vector3): Posture {
        const { seatedThighForward, legsGoneSeconds, settleSeconds } = this.options;
        let next = this.detected;
        if (thighs.length > 0) {
            const share = thighs.reduce((sum, thigh) => sum + thigh.dot(forward), 0) / thighs.length;
            next = share > seatedThighForward ? 'seated' : 'standing';
            this.legsSeenAt = t;
        } else if (t - this.legsSeenAt >= legsGoneSeconds) {
            next = 'upper-body';
        }

        if (next === this.detected) {
            this.candidate = next;
        } else if (next !== this.candidate) {
            this.candidate = next;
            this.candidateSince = t;
        } else if (t - this.candidateSince >= settleSeconds) {
            this.detected = next;
        }
        return this.current;
    }
}
