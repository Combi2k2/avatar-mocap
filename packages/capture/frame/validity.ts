// Is a detected pose a body at all, and is it this body? Now and then, in glare, blur or half hidden,
// the detector returns a body squeezed into a line, with limbs of impossible length, or turned upside
// down for a frame. Such a pose is dropped whole, and the frame is treated as one the detector missed.
//
// Lengths: the 3D points are in metres whatever the view, so a person's bones keep their lengths,
// standing, upside down or on the floor. Lengths alone are not enough (a small, backlit person has
// sound poses well off), so it takes lengths off and the person detector unsure of the crop, unless
// half the bones are off.
//
// Direction: the torso is compared with the last few kept poses, not only the last one, which may
// itself be wrong. A torso turned far from all of them is dropped, unless it stays turned: then the
// person really turned, and the history starts again from there. With no history yet, a pose must
// agree with the one before it. Only past poses are used, so it runs live.

/** Detector landmarks: across the shoulders and hips, the trunk's sides, upper arms, thighs, shins. */
const BONES: readonly (readonly [number, number])[] = [
    [11, 12], [23, 24], [11, 23], [12, 24], [11, 13], [12, 14], [23, 25], [24, 26], [25, 27], [26, 28],
];
const RATIO = 1.5;              // a bone this many times longer or shorter than typical is off
const WEAK_OFF = 3;             // this many off, from a crop scored under WEAK_SCORE, is no body
const WEAK_SCORE = 0.5;         // no score counts as sure
const ALWAYS_OFF = 5;           // this many off is no body however sure the detector was
const MIN_POSES = 24;           // fewer kept poses and no length is typical yet
const MAX_POSES = 240;          // typical lengths from the last this many kept poses
const RECENT = 8;               // torsos to compare with
const TURN = (75 * Math.PI) / 180; // a torso further than this from the recent ones is suspect
const STAYS = 0.15;             // s: a suspect torso kept this long is a real turn

type Vec = [number, number, number];

export class PoseCheck {
    private readonly lengths: number[][] = BONES.map(() => []);
    private recent: Vec[] = [];     // torso directions of the last kept poses
    private turnedSince: number | null = null;
    private lastTorso: Vec | null = null;   // the last pose's, kept or not

    /** Whether `world` (33 x 3) is a body in line with the recent ones; a kept one joins the history. */
    accept(t: number, world: readonly number[], score = 1): boolean {
        const point = (i: number): Vec => [world[i * 3]!, world[i * 3 + 1]!, world[i * 3 + 2]!];
        const lengths = BONES.map(([a, b]) => distance(point(a), point(b)));
        if (this.lengths[0]!.length >= MIN_POSES) {
            const off = lengths.filter((length, bone) => {
                const usual = median(this.lengths[bone]!);
                return !Number.isFinite(length) || length > usual * RATIO || length < usual / RATIO;
            }).length;
            if (off >= ALWAYS_OFF || (off >= WEAK_OFF && score < WEAK_SCORE)) return false;
        }

        const torso = unit(sub(mid(point(11), point(12)), mid(point(23), point(24))));
        const previous = this.lastTorso;
        this.lastTorso = torso;
        if (!this.recent.length) {
            if (!previous || angle(torso, previous) > TURN) return false;
        } else if (angle(torso, unit(this.recent.reduce(add))) > TURN) {
            this.turnedSince ??= t;
            if (t - this.turnedSince < STAYS) return false;
            this.recent = [];
        }
        this.turnedSince = null;
        this.recent = [...this.recent.slice(1 - RECENT), torso];
        lengths.forEach((length, bone) => {
            const kept = this.lengths[bone]!;
            kept.push(length);
            if (kept.length > MAX_POSES) kept.shift();
        });
        return true;
    }
}

const sub = (a: Vec, b: Vec): Vec => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a: Vec, b: Vec): Vec => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const mid = (a: Vec, b: Vec): Vec => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, (a[2] + b[2]) / 2];
const distance = (a: Vec, b: Vec) => Math.hypot(...sub(a, b));
const unit = (a: Vec): Vec => { const n = Math.hypot(...a) || 1; return [a[0] / n, a[1] / n, a[2] / n]; };
const angle = (a: Vec, b: Vec) => Math.acos(Math.max(-1, Math.min(1, a[0] * b[0] + a[1] * b[1] + a[2] * b[2])));

function median(values: readonly number[]): number {
    const sorted = [...values].sort((a, b) => a - b);
    return sorted[Math.floor(sorted.length / 2)]!;
}
