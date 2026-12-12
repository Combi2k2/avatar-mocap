// Bodies in a frame, from the whole picture or one crop per person.
// Crops catch dancers lost in backlight or merged into one body.
import type { PoseLandmarkerResult } from '@mediapipe/tasks-vision';
import type { Candidate, TrackingConfig } from './protocol';
import { detectCount, type ModelSet } from './models';

type Point = { x: number; y: number; z: number; visibility?: number };
type Frame = VideoFrame | ImageBitmap;

/** Person box in 0-1 image units, with the detector's score. */
interface Crop {
    x: number; y: number;
    w: number; h: number;
    score: number
}

const CROP_MARGIN   = 0.12;     // grows each box by this share
const CROP_SIZE     = 512;      // crop's longer side, px; above the model's input
const MIN_PERSON    = 0.05;     // skip boxes shorter than this share of the height
const MIN_CROP_SIDE = 64;       // skip thinner crops: the model divides by zero on slivers

export const xyz = (points: readonly Point[]) => points.flatMap((p) => [p.x, p.y, p.z]);

/** Every body in the frame. With `crop`, finds people first and poses each box alone. */
export function pose(models: ModelSet, frame: Frame, timestamp: number, config: TrackingConfig, crop: boolean): Candidate[] {
    // Pose result to whole-picture coordinates.
    const bodiesOf = (result: PoseLandmarkerResult, box?: Crop): Candidate[] => {
        const { x, y, w, h } = box ?? { x: 0, y: 0, w: 1, h: 1 };
        return result.landmarks.flatMap((points, i) => {
            const world = result.worldLandmarks[i];
            if (!world) return [];
            const image = points.flatMap((p) => [x + p.x * w, y + p.y * h, p.z * w, p.visibility ?? 0]); // z scales like x
            return [{ image, world: xyz(world), ...(box && { boxes: [x, y, w, h], score: box.score }) }];
        });
    };

    if (!crop) {
        const result = models.pose?.detectForVideo(frame, timestamp);
        return result ? bodiesOf(result) : [];
    }
    try {
        const [width, height] = 'displayWidth' in frame ? [frame.displayWidth, frame.displayHeight] : [frame.width, frame.height];
        const boxes: Crop[] = (models.persons?.detect(frame).detections ?? [])
            .flatMap(({ boundingBox: box, categories }) =>
                box && box.width > 0 && box.height >= MIN_PERSON * height ? [{ ...box, score: categories[0]?.score ?? 0 }] : [])
            .sort((a, b) => b.width * b.height - a.width * a.height)
            .slice(0, detectCount(config))
            .map(({ originX, originY, width: boxW, height: boxH, score }) => {
                const left   = Math.max(0, originX - boxW * CROP_MARGIN);
                const top    = Math.max(0, originY - boxH * CROP_MARGIN);
                const right  = Math.min(width, originX + boxW * (1 + CROP_MARGIN));
                const bottom = Math.min(height, originY + boxH * (1 + CROP_MARGIN));
                return { x: left / width, y: top / height, w: (right - left) / width, h: (bottom - top) / height, score };
            });
        if (!boxes.length) {
            // Nobody found: the whole picture, in image mode (video mode divides by zero when called now and then).
            const result = models.onePose?.detect(frame);
            return result ? bodiesOf(result) : [];
        }
        return boxes.flatMap((box) => {
            const [srcX, srcY, srcW, srcH] = [box.x * width, box.y * height, box.w * width, box.h * height];
            const scale = CROP_SIZE / Math.max(srcW, srcH);
            const [cropW, cropH] = [Math.round(srcW * scale), Math.round(srcH * scale)];
            if (Math.min(cropW, cropH) < MIN_CROP_SIDE) return [];
            const canvas = new OffscreenCanvas(cropW, cropH);
            canvas.getContext('2d')!.drawImage(frame, srcX, srcY, srcW, srcH, 0, 0, cropW, cropH);
            try {
                return bodiesOf(models.onePose!.detect(canvas), box);
            } catch {
                return []; // loses this person, this frame
            }
        });
    } catch {
        return []; // loses this frame, not the run
    }
}
