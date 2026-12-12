import {
    JOINT_COUNT,
    JOINT_NAMES,
    L_ANKLE, L_EAR, L_ELBOW, L_FOOT, L_HIP, L_INDEX, L_KNEE, L_PINKY, L_SHOULDER, L_WRIST,
    R_ANKLE, R_EAR, R_ELBOW, R_FOOT, R_HIP, R_INDEX, R_KNEE, R_PINKY, R_SHOULDER, R_WRIST,
    type CaptureBody,
    type CaptureHand,
    type JointName,
    type Landmarks,
} from '@/schema';
import {
    DEFAULT_GATE,
    DEFAULT_SMOOTHING,
    PositionFilter,
    VelocityGate,
    type SmoothingOptions,
    type VelocityGateOptions,
} from './filters';

export const HAND_LANDMARK_COUNT = 21;
export const POSE_LANDMARK_COUNT = 33;

// Follows one identified set of landmarks, body or hand, frame to frame, and builds it into a
// CaptureBody or CaptureHand. Who is who is decided before, in track/.

/** Whether a pose wrist is in the picture, so the hand tracker is worth running. */
export function wristInView(poseImage: ArrayLike<number> | undefined): boolean {
    if (!poseImage) return true; // no body, so let the hand tracker look
    return [L_WRIST, R_WRIST].some((wrist) => {
        const i = wrist * 4;
        const x = poseImage[i]!;
        const y = poseImage[i + 1]!;
        return poseImage[i + 3]! >= OBSERVED_MIN_VISIBILITY && x > -0.05 && x < 1.05 && y > -0.05 && y < 1.05;
    });
}

// ---- landmark tracks ----

interface TrackingOptions<Out> {
    count: number;                          // landmarks
    gate: VelocityGateOptions;
    smoothing: SmoothingOptions;
    maxGap: number;                         // seconds; after a longer gap, old positions say nothing about new ones
    build: (landmarks: Landmarks) => Out;   // what the filtered landmarks become
}

export const BODY_TRACKING: TrackingOptions<CaptureBody> = {
    count: POSE_LANDMARK_COUNT,
    gate: DEFAULT_GATE,
    smoothing: DEFAULT_SMOOTHING,
    maxGap: 0.5,
    // Our 24 joints, each a weighted sum of its source landmarks; as confident as the weakest one.
    build: (landmarks) => {
        const { pos3d, conf, observed } = landmarks;
        const joints = {
            pos3d: new Float32Array(JOINT_COUNT * 3),
            conf: new Float32Array(JOINT_COUNT),
            observed: new Uint8Array(JOINT_COUNT),
        };
        JOINT_NAMES.forEach((name, joint) => {
            let x = 0;
            let y = 0;
            let z = 0;
            let weakest = 1;
            let allObserved = 1;
            for (const [landmark, weight] of SOURCES[name]) {
                x += pos3d[landmark * 3]! * weight;
                y += pos3d[landmark * 3 + 1]! * weight;
                z += pos3d[landmark * 3 + 2]! * weight;
                weakest = Math.min(weakest, conf[landmark]!);
                allObserved &= observed[landmark]!;
            }
            joints.pos3d.set([x, y, z], joint * 3);
            joints.conf[joint] = weakest;
            joints.observed[joint] = allObserved;
        });
        return { landmarks, joints };
    },
};

/** Less smoothing than the body: fingers move fast and small errors barely show. */
export const HAND_TRACKING: TrackingOptions<CaptureHand> = {
    count: HAND_LANDMARK_COUNT,
    gate: DEFAULT_GATE,
    smoothing: { minCutoff: 2, beta: 8 },
    maxGap: 0.3,
    build: (landmarks) => ({ landmarks }),
};

/**
 * MediaPipe world axes (+X image right, +Y down, +Z away) to ours: flip Y and Z.
 * Never mirror frames sent to tracking, or left and right swap.
 */
function toWorldFrame(mediaPipeWorld: ArrayLike<number>): Float32Array {
    const world = new Float32Array(mediaPipeWorld.length);
    for (let i = 0; i < world.length; i += 3) {
        world[i] = mediaPipeWorld[i]!;
        world[i + 1] = -mediaPipeWorld[i + 1]!;
        world[i + 2] = -mediaPipeWorld[i + 2]!;
    }
    return world;
}

/** Below this a point is a guess; the same as the solver's exit score. */
const OBSERVED_MIN_VISIBILITY = 0.3;
const OBSERVED_IMAGE_MARGIN = 0.02;

export function isLandmarkObserved(x: number, y: number, visibility: number): boolean {
    const low = OBSERVED_IMAGE_MARGIN;
    const high = 1 - OBSERVED_IMAGE_MARGIN;
    return visibility >= OBSERVED_MIN_VISIBILITY && x >= low && x <= high && y >= low && y <= high;
}

/** One set of landmarks frame to frame: axes flipped, jumps held back, jitter smoothed (world and image), then built into Out. */
export class LandmarkTracker<Out> {
    private readonly gate: VelocityGate;
    private readonly filter: PositionFilter;
    private readonly imageFilter: PositionFilter;
    private lastTime = -Infinity;

    constructor(private readonly options: TrackingOptions<Out>) {
        this.gate = new VelocityGate(options.count, options.gate);
        this.filter = new PositionFilter(options.count * 3, options.smoothing);
        this.imageFilter = new PositionFilter(options.count * 2, options.smoothing);
    }

    /** `image` has x and y first in every `stride` numbers; `conf` is one per point. */
    process(
        t: number,
        world: ArrayLike<number>,
        image: ArrayLike<number>,
        stride: number,
        conf: Float32Array,
    ): Out {
        if (t - this.lastTime > this.options.maxGap) {
            this.gate.reset();
            this.filter.reset();
            this.imageFilter.reset();
        }
        this.lastTime = t;

        const pos3d = toWorldFrame(world);
        const held = this.gate.apply(t, pos3d);
        this.filter.apply(t, pos3d);

        const { count, build } = this.options;
        const pos2d = new Float32Array(count * 2);
        for (let i = 0; i < count; i++) pos2d.set([image[i * stride]!, image[i * stride + 1]!], i * 2);
        this.imageFilter.apply(t, pos2d);
        const observed = new Uint8Array(count);
        for (let i = 0; i < count; i++) {
            observed[i] = !held[i] && isLandmarkObserved(pos2d[i * 2]!, pos2d[i * 2 + 1]!, conf[i]!) ? 1 : 0;
        }
        return build({ pos3d, pos2d, conf, observed });
    }
}

// ---- body joints: read by BODY_TRACKING.build ----

/** A weighted sum of landmarks. */
type Source = ReadonlyMap<number, number>;

const point = (landmark: number): Source => new Map([[landmark, 1]]);

function lerp(a: Source, b: Source, amount: number): Source {
    const mixed = new Map<number, number>();
    for (const [landmark, weight] of a) mixed.set(landmark, weight * (1 - amount));
    for (const [landmark, weight] of b) {
        mixed.set(landmark, (mixed.get(landmark) ?? 0) + weight * amount);
    }
    return mixed;
}

const midpoint = (a: number, b: number): Source => lerp(point(a), point(b), 0.5);

const pelvis = midpoint(L_HIP, R_HIP);
const chest = midpoint(L_SHOULDER, R_SHOULDER);
const head = midpoint(L_EAR, R_EAR);

/** Each joint's landmarks. The spine has none, so it sits on the pelvis-chest line. */
const SOURCES: Record<JointName, Source> = {
    pelvis,
    left_hip: point(L_HIP),
    right_hip: point(R_HIP),
    spine1: lerp(pelvis, chest, 0.25),
    left_knee: point(L_KNEE),
    right_knee: point(R_KNEE),
    spine2: lerp(pelvis, chest, 0.5),
    left_ankle: point(L_ANKLE),
    right_ankle: point(R_ANKLE),
    spine3: lerp(pelvis, chest, 0.75),
    left_foot: point(L_FOOT),
    right_foot: point(R_FOOT),
    neck: lerp(chest, head, 0.2),
    left_collar: lerp(chest, point(L_SHOULDER), 0.4),
    right_collar: lerp(chest, point(R_SHOULDER), 0.4),
    head,
    left_shoulder: point(L_SHOULDER),
    right_shoulder: point(R_SHOULDER),
    left_elbow: point(L_ELBOW),
    right_elbow: point(R_ELBOW),
    left_wrist: point(L_WRIST),
    right_wrist: point(R_WRIST),
    left_hand: midpoint(L_INDEX, L_PINKY),
    right_hand: midpoint(R_INDEX, R_PINKY),
};
