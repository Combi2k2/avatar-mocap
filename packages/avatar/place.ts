// Camera-view placement: the person's size and support, the character placed to match, eased over time.
import { Quaternion, Vector3 } from 'three';
import {
    L_ANKLE, L_ELBOW, L_HIP, L_KNEE, L_WRIST,
    R_ANKLE, R_ELBOW, R_HIP, R_KNEE, R_WRIST,
    type CaptureBody,
    type JointName,
    type MotionFrame,
} from '@/schema';

/** Where the video's camera saw a person, for the `camera` view. */
export interface CameraPlace {
    root: ArrayLike<number>; // metres across and up from the picture's centre
    metresPerImage: number;
    height: number; // standing height, same units as `root`
    hipHeight: number; // standing hip height, same units
    t?: number; // seconds, for easing
    /** What they rest on: its height (like `root`) and how far the character's same joints hang below its hips. Without it, they stand. */
    feet?: { y: number; drop: number };
}

/** Assumed vertical field of view of the video's camera; it only sets how far away people look. */
export const CAMERA_FOV = 40;
/** The way the video's camera looks. */
const AXIS = new Vector3(0, 0, -1);

/** The turn from the camera's axis to its line of sight to (x, y, -depth). */
export function sightTurn(x: number, y: number, depth: number): Quaternion {
    return new Quaternion().setFromUnitVectors(AXIS, new Vector3(x, y, -depth).normalize());
}

/** A character's size standing at rest and at scale 1, in the same units as its bones. */
export interface CharacterSize {
    height: number;
    hipHeight: number;
}

/**
 * One character's camera-view place (camera at the origin looking down -Z): where its hips go, its
 * scale (as tall as the person) and its line-of-sight turn. Null until the person's size is known.
 */
export function placeForCamera(
    place: CameraPlace,
    size: CharacterSize,
    fovDegrees = CAMERA_FOV,
): { hips: Vector3; scale: number; turn: Quaternion } | null {
    if (!(place.metresPerImage > 0)) return null;
    // The depth at which one picture height spans `metresPerImage`.
    const depth = place.metresPerImage / (2 * Math.tan((fovDegrees * Math.PI) / 360));
    const scale = place.height / size.height;
    const rootY = place.root[1]!;
    // Put the character's support joint on theirs; else stand it.
    const hipsY = place.feet
        ? Math.min(rootY + place.height, Math.max(rootY - place.height, place.feet.y + scale * place.feet.drop))
        : rootY + scale * size.hipHeight - place.hipHeight;
    return {
        hips: new Vector3(place.root[0]!, hipsY, -depth),
        scale,
        turn: sightTurn(place.root[0]!, place.root[1]!, depth),
    };
}

/** Easing time of the hips' height, seconds. */
export const ANCHOR_SECONDS = 0.15;
/** After a longer gap, snap. */
const GAP_SECONDS = 0.5;

/** Eases a value over time, whatever the frame rate; snaps on the first value and after a gap. */
export class Eased {
    private value = 0;
    private last: number | null = null;

    constructor(private readonly seconds = ANCHOR_SECONDS) {}

    update(t: number, target: number): number {
        const dt = this.last === null ? Infinity : t - this.last;
        this.last = t;
        this.value = dt > GAP_SECONDS || dt < 0 ? target : this.value + (target - this.value) * (1 - Math.exp(-dt / this.seconds));
        return this.value;
    }

    reset(): void {
        this.last = null;
    }
}

/** `placeForCamera` over time, with the hips' height eased so the character doesn't jump. */
export class CameraPlacer {
    private readonly lift = new Eased();

    place(
        place: CameraPlace | null,
        size: CharacterSize,
        fovDegrees?: number,
    ): { hips: Vector3; scale: number; turn: Quaternion } | null {
        const placed = place && placeForCamera(place, size, fovDegrees);
        if (!place || !placed) {
            this.lift.reset();
            return null;
        }
        if (place.t !== undefined) placed.hips.y = place.root[1]! + this.lift.update(place.t, placed.hips.y - place.root[1]!);
        return placed;
    }
}

/** Typical body: legs 0.49 of height, hips a little above the leg. */
const HEIGHT_PER_LEG = 1 / 0.49;
const HIPS_PER_LEG = 1.1;

const length = (body: CaptureBody, a: number, b: number) =>
    Math.hypot(
        body.landmarks.pos3d[a * 3]! - body.landmarks.pos3d[b * 3]!,
        body.landmarks.pos3d[a * 3 + 1]! - body.landmarks.pos3d[b * 3 + 1]!,
        body.landmarks.pos3d[a * 3 + 2]! - body.landmarks.pos3d[b * 3 + 2]!,
    );

/** The person's leg length (hip-knee-ankle, world units), averaged over frames that show one; 0 until then. */
export function measureLeg(previous: number, body: CaptureBody | undefined): number {
    if (!body) return previous;
    const legs = [
        [L_HIP, L_KNEE, L_ANKLE],
        [R_HIP, R_KNEE, R_ANKLE],
    ]
        .filter((leg) => leg.every((i) => body.landmarks.conf[i]! > 0.6))
        .map(([hip, knee, ankle]) => length(body, hip!, knee!) + length(body, knee!, ankle!));
    if (legs.length === 0) return previous;
    const leg = Math.max(...legs);
    return previous === 0 ? leg : previous + (leg - previous) * 0.05;
}

/** Joints a body can rest on, with the detector's landmark for each. */
const SUPPORTS: readonly (readonly [JointName, number])[] = [
    ['left_ankle', L_ANKLE], ['right_ankle', R_ANKLE], ['left_knee', L_KNEE], ['right_knee', R_KNEE], ['left_hip', L_HIP], ['right_hip', R_HIP],
    ['left_wrist', L_WRIST], ['right_wrist', R_WRIST], ['left_elbow', L_ELBOW], ['right_elbow', R_ELBOW],
];
/** Confidence at which a joint starts to count, and counts fully. */
const SEEN = [0.35, 0.65] as const;
/** Joints this close to the lowest (share of height) share the support. */
const NEAR_LOWEST = 0.05;

/**
 * What the person rests on: their lowest sure, in-picture joints of any kind (not just ankles).
 * Returns their height (like `rootPos`) and the character's same joints' drop below its hips, weighted to the lowest.
 */
export function support(
    body: CaptureBody | undefined,
    metresPerImage: number,
    height: number,
    dropOf: (joint: JointName) => number | null,
): { y: number; drop: number } | null {
    if (!body) return null;
    const seen: { y: number; drop: number; sure: number }[] = [];
    for (const [joint, i] of SUPPORTS) {
        const sure = Math.min(1, Math.max(0, (body.landmarks.conf[i]! - SEEN[0]) / (SEEN[1] - SEEN[0])));
        const x = body.landmarks.pos2d[i * 2]!;
        const y = body.landmarks.pos2d[i * 2 + 1]!;
        const drop = dropOf(joint);
        if (sure <= 0 || drop === null || x < 0 || x > 1 || y < 0 || y > 1) continue;
        seen.push({ y: (0.5 - y) * metresPerImage, drop, sure });
    }
    if (seen.length === 0) return null;
    const lowest = Math.min(...seen.map(({ y }) => y));
    let total = 0, y = 0, drop = 0;
    for (const joint of seen) {
        const weight = joint.sure * Math.exp(-(joint.y - lowest) / (NEAR_LOWEST * height));
        total += weight;
        y += weight * joint.y;
        drop += weight * joint.drop;
    }
    return total > 1e-6 ? { y: y / total, drop: drop / total } : null;
}

/** A person's `CameraPlace`, or null until their size is known. `dropOf` is `Character.jointDrop`. */
export function cameraPlace(
    leg: number,
    motion: MotionFrame,
    solver: { readonly metresPerImage: number },
    body?: CaptureBody,
    dropOf?: ((joint: JointName) => number | null) | null,
): CameraPlace | null {
    if (leg <= 0 || solver.metresPerImage <= 0) return null;
    const height = leg * HEIGHT_PER_LEG;
    const feet = dropOf ? support(body, solver.metresPerImage, height, dropOf) : null;
    return {
        root: motion.body.rootPos,
        metresPerImage: solver.metresPerImage,
        height,
        hipHeight: leg * HIPS_PER_LEG,
        t: motion.t,
        ...(feet && { feet }),
    };
}
