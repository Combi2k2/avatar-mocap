// Which way does a person face? From one camera, a body seen from behind and its mirror image seen
// from the front, left and right swapped and depth reversed, draw the same picture. The detector leans
// towards the front, so a dancer turning their back can snap round to face us halfway through the turn.
// Each pose is read both ways, and the reading that carries on the recent turn is kept; the
// detector's own reading wins unless the other is clearly nearer. The detector errs only briefly, in
// a turn: if it keeps to its reading, it is right (a full spin), so the mirror bridges short spells
// only. Only past poses are used.

/** MediaPipe pose landmarks, left with right. */
const PAIRS: readonly (readonly [number, number])[] = [
    [1, 4], [2, 5], [3, 6], [7, 8], [9, 10], [11, 12], [13, 14], [15, 16], [17, 18], [19, 20], [21, 22],
    [23, 24], [25, 26], [27, 28], [29, 30], [31, 32],
];
const SWAP: readonly number[] = (() => {
    const swap = Array.from({ length: 33 }, (_, i) => i);
    for (const [a, b] of PAIRS) [swap[a], swap[b]] = [b, a];
    return swap;
})();
const MARGIN = Math.PI / 6;     // the mirror must be this much nearer the expected facing to be taken
const GAP = 0.5;                // s: after a longer gap, trust the detector again
const MOST_SPEED = 4 * Math.PI; // rad/s: a faster expected turn is noise
const MOST_MIRRORED = 0.3;      // s: the mirror is kept at most this long in a row

interface Pose {
    image: number[];    // 33 x 4
    world: number[];    // 33 x 3
}

export class FacingCheck {
    private yaw = 0;
    private speed = 0;  // rad/s
    private lastT = -Infinity;
    private mirroredSince: number | null = null;

    /** `pose`, or its mirror image if that carries on the turn. */
    read<P extends Pose>(t: number, pose: P): P {
        const dt = t - this.lastT;
        const own = yawOf(pose.world);
        if (!(dt > 0) || dt > GAP) {
            this.mirroredSince = null;
            return this.keep(t, own, 0, pose);
        }
        const expected = this.yaw + Math.max(-MOST_SPEED, Math.min(MOST_SPEED, this.speed)) * dt;
        const mirrored = Math.PI - own;
        const away = (yaw: number) => Math.abs(wrap(yaw - expected));
        let flip = away(mirrored) + MARGIN < away(own);
        this.mirroredSince = flip ? (this.mirroredSince ?? t) : null;
        if (flip && t - this.mirroredSince! > MOST_MIRRORED) {
            this.mirroredSince = null;
            this.speed = 0;
            return this.keep(t, own, 0, pose);
        }
        const yaw = flip ? mirrored : own;
        const turned = wrap(yaw - this.yaw);
        return this.keep(t, this.yaw + turned, turned / dt, flip ? mirror(pose) : pose);
    }

    private keep<P>(t: number, yaw: number, speed: number, pose: P): P {
        this.speed = 0.5 * this.speed + 0.5 * speed;
        this.yaw = yaw;
        this.lastT = t;
        return pose;
    }
}

/** Facing about the vertical, from the hip and shoulder lines (left minus right) seen from above. */
function yawOf(world: readonly number[]): number {
    const x = world[23 * 3]! - world[24 * 3]! + world[11 * 3]! - world[12 * 3]!;
    const z = world[23 * 3 + 2]! - world[24 * 3 + 2]! + world[11 * 3 + 2]! - world[12 * 3 + 2]!;
    return Math.atan2(-z, x);
}

/** The same picture as a body facing the other way: left and right swapped, depth reversed. */
function mirror<P extends Pose>(pose: P): P {
    const image = SWAP.flatMap((from) => [pose.image[from * 4]!, pose.image[from * 4 + 1]!, -pose.image[from * 4 + 2]!, pose.image[from * 4 + 3]!]);
    const world = SWAP.flatMap((from) => [pose.world[from * 3]!, pose.world[from * 3 + 1]!, -pose.world[from * 3 + 2]!]);
    return { ...pose, image, world };
}

const wrap = (angle: number) => Math.atan2(Math.sin(angle), Math.cos(angle));
