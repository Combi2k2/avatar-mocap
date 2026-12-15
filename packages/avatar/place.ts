// Places each character so its hips land on its person's hips, at the depth where its polygon area
// matches theirs. Lengths are in picture heights.
import { Quaternion, ShapeUtils, Vector2, Vector3 } from 'three';
import type { CaptureBody, JointName } from '@/schema';

export type PlacePart = JointName | 'leftEye' | 'rightEye';

/** One visible part. */
interface PlacePoint {
    part: PlacePart;
    pos: Vector2;   // in the image, 0-1
}

/** One person's visible parts at one time. */
export interface PlaceFrame {
    pts: PlacePoint[];
    t: number;      // seconds
}

/** Assumed vertical field of view, degrees. */
export const CAMERA_FOV = 40;
/** Depth at which one unit fills the picture's height. */
const UNIT_DEPTH = 1 / (2 * Math.tan((CAMERA_FOV * Math.PI) / 360));
const LOOK_DIR   = new Vector3(0, 0, -1);

/** Turn from the camera's axis to the points' centroid: poses are solved relative to that line. */
export function sightTurn(pts: readonly Vector2[]): Quaternion {
    const { x, y } = centroid(pts);
    return new Quaternion().setFromUnitVectors(LOOK_DIR, new Vector3(x, y, -UNIT_DEPTH).normalize());
}

/** Each part's pose landmark. */
const LANDMARKS: readonly [PlacePart, number][] = [
    ['leftEye', 2],         ['rightEye', 5],
    ['left_shoulder', 11],  ['right_shoulder', 12],
    ['left_elbow', 13],     ['right_elbow', 14],
    ['left_wrist', 15],     ['right_wrist', 16],
    ['left_hip', 23],       ['right_hip', 24],
    ['left_knee', 25],      ['right_knee', 26],
    ['left_ankle', 27],     ['right_ankle', 28],
];

/** The parts the detector sees, not guesses. `show`: where a point of the picture goes in the view, when not where it is. */
export function makePlaceFrame(body: CaptureBody | undefined, t: number, show: (x: number, y: number) => readonly [number, number] = (x, y) => [x, y]): PlaceFrame | null {
    if (!body) return null;
    const { pos2d, observed } = body.landmarks;
    const pts = LANDMARKS.flatMap(([part, i]): PlacePoint[] => observed[i] ? [{
        part,
        pos: new Vector2(...show(pos2d[i * 2]!, pos2d[i * 2 + 1]!)),
    }] : []);
    return { pts, t };
}

function centroid(pts: readonly Vector2[]): Vector2 {
    return pts.reduce((sum, pt) => sum.add(pt), new Vector2()).divideScalar(pts.length || 1);
}

/** Area of the points' convex hull. */
function polyArea(pts: readonly Vector2[]): number {
    const sorted = [...pts].sort((a, b) => a.x - b.x || a.y - b.y);
    const halfHull = (ordered: readonly Vector2[]) => {
        const hull: Vector2[] = [];
        for (const pt of ordered) {
            while (hull.length >= 2) {
                const [a, b] = hull.slice(-2) as [Vector2, Vector2];
                if ((b.x - a.x) * (pt.y - a.y) - (b.y - a.y) * (pt.x - a.x) > 0) break;
                hull.pop();
            }
            hull.push(pt);
        }
        return hull.slice(0, -1); // its end starts the other half
    };
    return Math.abs(ShapeUtils.area([...halfHull(sorted), ...halfHull(sorted.reverse())]));
}

const SCALE_SECONDS = 0.5;      // easing of the scale
const MOVE_SECONDS  = 0.1;      // easing of the position
const GAP_SECONDS   = 0.5;      // after a longer gap, snap
const MIN_AREA      = 0.001;    // a smaller polygon can't set the scale

/** Moving average over time; snaps on the first value and after a gap. */
class Eased {
    private value = 0;
    private last: number | null = null;

    constructor(private readonly seconds: number) {}

    get current(): number | null {
        return this.last === null ? null : this.value;
    }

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

/** A person's scale from their parts' area against their character's, posed at the origin. */
function measureScale(seen: readonly Vector2[], own: readonly Vector3[]): number | null {
    const seenArea = polyArea(seen);
    const ownArea = polyArea(own.map((pt) => new Vector2(pt.x, pt.y)));
    return seenArea > MIN_AREA && ownArea > 0 ? Math.sqrt(seenArea / ownArea) : null;
}

/** Places one character over time. */
export class CameraPlacer {
    private readonly scale = new Eased(SCALE_SECONDS); // picture heights per character unit
    private readonly position = [new Eased(MOVE_SECONDS), new Eased(MOVE_SECONDS), new Eased(MOVE_SECONDS)] as const;

    /** Where to stand, null until known. `seen`: the person's parts; `own`: the character's, posed at the origin;
     *  `hips`: indices of both hips in them, matched in place of the centroid when both are seen. */
    place(t: number, seen: readonly Vector2[], own: readonly Vector3[], hips: readonly number[]): Vector3 | null {
        const [x, y, z] = this.position;
        const measured = measureScale(seen, own);
        const scale = measured === null ? this.scale.current : this.scale.update(t, measured);
        if (scale === null) return null;
        if (seen.length) {
            const anchor = hips.length === 2 ? hips : seen.map((_, i) => i);
            const to = centroid(anchor.map((i) => seen[i]!.clone()));
            const from = anchor.reduce((sum, i) => sum.add(own[i]!), new Vector3()).divideScalar(anchor.length);
            x.update(t, to.x - scale * from.x);
            y.update(t, to.y - scale * from.y);
            z.update(t, -UNIT_DEPTH - scale * from.z);
        }
        // Scaling by s looks the same as standing 1/s times as far.
        return x.current === null ? null : new Vector3(x.current, y.current!, z.current!).divideScalar(scale);
    }

    reset(): void {
        [this.scale, ...this.position].forEach((eased) => eased.reset());
    }
}
