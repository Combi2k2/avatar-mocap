// Every body MediaPipe finds in a frame: from the whole picture, or one crop per person.
// Crops find dancers the whole picture loses in backlight or merges into one body.
import type { PoseLandmarkerResult } from '@mediapipe/tasks-vision';
import { LOOK_FOR, slotsOf, type ModelSet } from './models';
import type { Candidate, TrackingConfig } from './protocol';

type Point = { x: number; y: number; z: number; visibility?: number };
type Frame = VideoFrame | ImageBitmap;

export const xyz = (points: readonly Point[]) => points.flatMap((p) => [p.x, p.y, p.z]);

/** Per person, for a log: enough to include bystanders. */
const LOG_LOOK_FOR = 5;
/** Margin round a person's box, as a share of it. */
const GROW = 0.12;
/** A crop's longer side, px: above the model's input size. */
const CROP_SIZE = 512;
/** Thinner crops are edge slivers; the model divides by zero on some. */
const MIN_CROP_SIDE = 64;

/** A rectangle in 0-1 image units, with the detector's score. */
interface Crop {
    x: number;
    y: number;
    w: number;
    h: number;
    score: number;
}

/** Each body in a pose result, in whole-picture coordinates. */
function bodiesOf(result: PoseLandmarkerResult, crop?: Crop): Candidate[] {
    return result.landmarks.flatMap((points, i) => {
        const world = result.worldLandmarks[i];
        if (!world) return [];
        const { x, y, w, h } = crop ?? { x: 0, y: 0, w: 1, h: 1 };
        // z is scaled like x.
        const image = points.flatMap((p) => [x + p.x * w, y + p.y * h, p.z * w, p.visibility ?? 0]);
        return [{ image, world: xyz(world), ...(crop && { boxes: [x, y, w, h], score: crop.score }) }];
    });
}

/** Every body the pose model finds in the whole picture. */
export function wholeFrame(models: ModelSet, frame: Frame, timestamp: number): Candidate[] {
    const result = models.pose?.detectForVideo(frame, timestamp);
    return result ? bodiesOf(result) : [];
}

/**
 * Each person from their own crop. If the detector finds nobody, one body from the whole picture,
 * with the image-mode model: the video-mode one divides by zero when called only now and then.
 */
export function posePeople(models: ModelSet, frame: Frame, config: TrackingConfig): Candidate[] {
    try {
        const most = Math.max(config.logCandidates ? LOG_LOOK_FOR : LOOK_FOR, slotsOf(config));
        const crops = models.persons ? personCrops(models, frame, most) : [];
        if (crops.length > 0) return crops.flatMap((crop) => poseCrop(models, frame, crop));
        const result = models.onePose?.detect(frame);
        return result ? bodiesOf(result) : [];
    } catch {
        return []; // costs this frame, not the run
    }
}

/** The biggest `most` people, boxes grown by GROW and clipped to the picture. */
function personCrops(models: ModelSet, frame: Frame, most: number): Crop[] {
    const [width, height] = size(frame);
    return models.persons!.detect(frame).detections
        .flatMap(({ boundingBox: box, categories }) => (box && box.height >= 0.05 * height && box.width > 0 ? [{ ...box, score: categories[0]?.score ?? 0 }] : []))
        .sort((a, b) => b.width * b.height - a.width * a.height)
        .slice(0, most)
        .map((box) => {
            const l = Math.max(0, box.originX - box.width * GROW);
            const t = Math.max(0, box.originY - box.height * GROW);
            const r = Math.min(width, box.originX + box.width * (1 + GROW));
            const b = Math.min(height, box.originY + box.height * (1 + GROW));
            return { x: l / width, y: t / height, w: (r - l) / width, h: (b - t) / height, score: box.score };
        });
}

/** One crop scaled to CROP_SIZE and posed alone. */
function poseCrop(models: ModelSet, frame: Frame, crop: Crop): Candidate[] {
    const [width, height] = size(frame);
    const scale = CROP_SIZE / Math.max(crop.w * width, crop.h * height);
    const canvas = new OffscreenCanvas(Math.max(8, Math.round(crop.w * width * scale)), Math.max(8, Math.round(crop.h * height * scale)));
    if (Math.min(canvas.width, canvas.height) < MIN_CROP_SIDE) return [];
    canvas.getContext('2d')!.drawImage(frame, crop.x * width, crop.y * height, crop.w * width, crop.h * height, 0, 0, canvas.width, canvas.height);
    try {
        return bodiesOf(models.onePose!.detect(canvas), crop);
    } catch {
        return []; // costs this person this frame
    }
}

const size = (frame: Frame) => ('displayWidth' in frame ? [frame.displayWidth, frame.displayHeight] : [frame.width, frame.height]);
