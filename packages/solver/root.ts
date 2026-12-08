import { L_HIP, L_SHOULDER, R_HIP, R_SHOULDER, type CaptureBody } from '@/schema';
import { Vector3 } from 'three';


const POSITION_SECONDS = 0.08;
const SCALE_SECONDS = 0.5;
const MIN_POINTS = 4;
const MIN_IMAGE_SPREAD = 0.02;
const MIN_VISIBILITY = 0.5;
const MIN_BONES = 4;
/** Shoulders, hips, the sides of the torso, arms and legs, as pairs of MediaPipe landmarks. */
const BONES: readonly (readonly [number, number])[] = [
    [11, 12], [23, 24], [11, 23], [12, 24],
    [11, 13], [13, 15], [12, 14], [14, 16],
    [23, 25], [25, 27], [24, 26], [26, 28],
];
/** After the body has been out of view this long, the next sighting is taken as is. */
const SNAP_AFTER_SECONDS = 0.5;
/** Top travel speed, m/s (a running dancer); detector jumps are glided at this speed. */
const MAX_SPEED = 3;

/** Moves `current` towards `target`, at the same speed whatever the frame rate. */
const easing = (dt: number, seconds: number) => 1 - Math.exp(-dt / seconds);

/** Metres per picture height: bone lengths in the world over in the picture, or the points' spread in a close-up. */
export function measureImageScale(body: CaptureBody, aspect: number): number {
    const seen = (i: number) => {
        const x = body.landmarks.pos2d[i * 2]!;
        const y = body.landmarks.pos2d[i * 2 + 1]!;
        return body.landmarks.conf[i]! >= MIN_VISIBILITY && x >= 0 && x <= 1 && y >= 0 && y <= 1;
    };
    let bones = 0;
    let imageLength = 0;
    let worldLength = 0;
    for (const [a, b] of BONES) {
        if (!seen(a) || !seen(b)) continue;
        bones++;
        imageLength += Math.hypot(
            (body.landmarks.pos2d[a * 2]! - body.landmarks.pos2d[b * 2]!) * aspect,
            body.landmarks.pos2d[a * 2 + 1]! - body.landmarks.pos2d[b * 2 + 1]!,
        );
        worldLength += Math.hypot(
            body.landmarks.pos3d[a * 3]! - body.landmarks.pos3d[b * 3]!,
            body.landmarks.pos3d[a * 3 + 1]! - body.landmarks.pos3d[b * 3 + 1]!,
        );
    }
    if (bones >= MIN_BONES && imageLength >= MIN_IMAGE_SPREAD * bones) return worldLength / imageLength;
    return measureSpread(body, aspect);
}

function measureSpread(body: CaptureBody, aspect: number): number {
    let count = 0;
    const image = [0, 0];
    const world = [0, 0];
    const used: number[] = [];
    body.landmarks.conf.forEach((visibility, i) => {
        const x = body.landmarks.pos2d[i * 2]!;
        const y = body.landmarks.pos2d[i * 2 + 1]!;
        if (visibility < MIN_VISIBILITY || x < 0 || x > 1 || y < 0 || y > 1) return;
        used.push(i);
        count++;
        image[0]! += x * aspect;
        image[1]! += y;
        world[0]! += body.landmarks.pos3d[i * 3]!;
        world[1]! += body.landmarks.pos3d[i * 3 + 1]!;
    });
    if (count < MIN_POINTS) return 0;

    let imageSpread = 0;
    let worldSpread = 0;
    for (const i of used) {
        imageSpread += Math.hypot(
            body.landmarks.pos2d[i * 2]! * aspect - image[0]! / count,
            body.landmarks.pos2d[i * 2 + 1]! - image[1]! / count,
        );
        worldSpread += Math.hypot(
            body.landmarks.pos3d[i * 3]! - world[0]! / count,
            body.landmarks.pos3d[i * 3 + 1]! - world[1]! / count,
        );
    }
    return imageSpread / count < MIN_IMAGE_SPREAD ? 0 : worldSpread / imageSpread;
}

/**
 * Where the body is in the picture, in metres from its centre (world landmarks are hip-centred, so
 * this comes from the image). Depth stays 0.
 */
export class RootEstimator {
    readonly position = new Vector3();
    /** Metres per picture height where the person stands, or 0 before the first measurement. */
    get metresPerImage(): number {
        return this.scale;
    }

    private scale = 0;
    private lastT = -Infinity;
    private placedAt = -Infinity;

    constructor(private readonly aspect: number) {}

    /** `chestOffset` is the chest relative to the pelvis, used when the hips are out of view. */
    update(
        t: number,
        body: CaptureBody | undefined,
        hipsSeen: boolean,
        shouldersSeen: boolean,
        chestOffset: () => Vector3,
    ): Vector3 {
        const dt = Math.max(t - this.lastT, 0);
        this.lastT = t;
        // With no place yet, any sighting beats making one up, so untrusted hips will do.
        const unplaced = t - this.placedAt > SNAP_AFTER_SECONDS;
        if (!body || !(hipsSeen || shouldersSeen || unplaced)) return this.position;
        const useHips = hipsSeen || !shouldersSeen;

        const measured = measureImageScale(body, this.aspect);
        if (measured > 0) {
            this.scale = this.scale === 0 ? measured : this.scale + (measured - this.scale) * easing(dt, SCALE_SECONDS);
        }
        if (this.scale === 0) return this.position;

        const [a, b] = useHips ? [L_HIP, R_HIP] : [L_SHOULDER, R_SHOULDER];
        const imageX = (body.landmarks.pos2d[a * 2]! + body.landmarks.pos2d[b * 2]!) / 2;
        const imageY = (body.landmarks.pos2d[a * 2 + 1]! + body.landmarks.pos2d[b * 2 + 1]!) / 2;
        const target = new Vector3((imageX - 0.5) * this.aspect * this.scale, (0.5 - imageY) * this.scale, 0);
        if (!useHips) target.sub(chestOffset()).setZ(0);

        // Snap on the first sighting, and after a gap, rather than gliding in from wherever it was.
        if (unplaced) this.position.copy(target);
        else {
            const step = target.sub(this.position).multiplyScalar(easing(dt, POSITION_SECONDS));
            this.position.add(step.clampLength(0, MAX_SPEED * dt));
        }
        this.placedAt = t;
        return this.position;
    }
}
