import {
    BLENDSHAPE_COUNT,
    BLENDSHAPE_NAMES,
    type CaptureBody,
    type CaptureFrame,
    type CaptureHand,
    type FaceFrame,
} from '@/schema';
import { Matrix4, Quaternion } from 'three';
import { FacingCheck } from './facing';
import { PoseCheck } from './validity';
import {
    POSE_LANDMARK_COUNT,
    HAND_LANDMARK_COUNT,
    BODY_TRACKING,
    HAND_TRACKING,
    LandmarkTracker,
} from './tracks';

interface RawPose {
    image: number[];    // 33 x 4: x, y, z, visibility; x and y 0-1 in the image
    world: number[];    // 33 x 3, MediaPipe axes
    score?: number;     // person detector score for the crop, 0-1
}

/** MediaPipe Hand Landmarker output for one hand. */
export interface RawHand {
    handedness: string;     // MediaPipe's label, which assumes a mirrored image
    score: number;
    image: number[];        // 21 x 3, x and y 0-1 in the image
    world?: number[];       // 21 x 3, metres, hand-centred, MediaPipe axes
}

/** MediaPipe's face output as it comes. */
interface RawFace {
    blendshapes: readonly { categoryName: string; score: number }[];  // any order
    matrix: number[];                                                 // 16, column-major
}

/** MediaPipe's output for one frame, as plain numbers. */
export interface RawFrame {
    t: number;  // seconds
    pose?: RawPose;
    face?: RawFace;
    leftHand?: RawHand;
    rightHand?: RawHand;
}

const HAND_KEY = { left: 'leftHand', right: 'rightHand' } as const;

/** Raw MediaPipe output to a CaptureFrame. Body and hands go through the same landmark tracking. */
export class CapturePipeline {
    private readonly body = new LandmarkTracker<CaptureBody>(BODY_TRACKING);
    private readonly check = new PoseCheck();
    private readonly facing = new FacingCheck();
    private readonly hands = {
        left: new LandmarkTracker<CaptureHand>(HAND_TRACKING),
        right: new LandmarkTracker<CaptureHand>(HAND_TRACKING),
    };

    process(raw: RawFrame): CaptureFrame {
        const frame: CaptureFrame = { t: raw.t };
        if (raw.pose && this.check.accept(raw.t, raw.pose.world, raw.pose.score)) {
            const { image, world } = this.facing.read(raw.t, raw.pose);
            const visibility = Float32Array.from({ length: POSE_LANDMARK_COUNT }, (_, i) => image[i * 4 + 3]!);
            frame.body = this.body.process(raw.t, world, image, 4, visibility);
        }
        const face = raw.face && readFace(raw.face);
        if (face) frame.face = face;
        for (const side of ['left', 'right'] as const) {
            const hand = raw[HAND_KEY[side]];
            if (!hand?.world || hand.world.length !== HAND_LANDMARK_COUNT * 3) continue;
            const conf = new Float32Array(HAND_LANDMARK_COUNT).fill(hand.score);
            frame[HAND_KEY[side]] = this.hands[side].process(raw.t, hand.world, hand.image, 3, conf);
        }
        return frame;
    }
}

const BLENDSHAPE_INDEX = new Map<string, number>(BLENDSHAPE_NAMES.map((name, i) => [name, i]));

/** MediaPipe's face space already matches our world frame: facing the camera gives identity. */
function readFace({ blendshapes, matrix }: RawFace): FaceFrame | null {
    if (matrix.length !== 16 || !matrix.every(Number.isFinite)) return null;
    // A zero-length axis has no rotation to extract.
    for (const column of [0, 4, 8]) {
        if (Math.hypot(matrix[column]!, matrix[column + 1]!, matrix[column + 2]!) < 1e-6) return null;
    }
    const r = new Matrix4().extractRotation(new Matrix4().fromArray(matrix));
    const q = new Quaternion().setFromRotationMatrix(r).normalize();

    const scores = new Float32Array(BLENDSHAPE_COUNT);
    for (const { categoryName, score } of blendshapes) {
        const index = BLENDSHAPE_INDEX.get(categoryName);
        if (index !== undefined) scores[index] = Math.min(1, Math.max(0, score));
    }
    return {
        blendshapes: scores,
        headRotation: Float32Array.of(q.x, q.y, q.z, q.w),
    };
}
