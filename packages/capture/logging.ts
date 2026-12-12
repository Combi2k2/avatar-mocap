// Capture logs: what the worker found, frame by frame, and a summary.
import type { Candidate, Device, Model, Timings } from './detection/protocol';
import type { RawFrame, RawHand } from './frame/pipeline';
import { isLandmarkObserved, POSE_LANDMARK_COUNT } from './frame/tracks';

export interface LogFrame extends RawFrame {
    perf:   Timings;
    hands?: RawHand[];          // logs before 2026-12-05: unsided hands
    cands?: Candidate[];        // every body, with `logCandidates` on
}

/** A recording: numbers only, no images. */
export interface CaptureLog {
    kind:    'capture-log';
    version: 1;
    meta: {
        model:      Model;
        delegate:   Device;
        framing:    string;     // the framing chosen in the app, or 'video'
        face:       boolean;    // face detection was on
        hands:      boolean;    // hand detection was on
        width:      number;     // picture size, pixels
        height:     number;
    };
    frames: LogFrame[];
}

/** 5 decimals: 0.01 mm, below tracker precision. */
const round = (_key: string, value: unknown): unknown =>
    typeof value === 'number' ? Math.round(value * 1e5) / 1e5 : value;

/** JSON with one frame per line. */
export function encodeCaptureLog({ frames, ...header }: CaptureLog): string {
    const head = JSON.stringify(header, round).slice(0, -1);
    const body = frames.map((frame) => JSON.stringify(frame, round)).join(',\n');
    return `${head},"frames":[\n${body}\n]}\n`;
}

export function decodeCaptureLog(text: string): CaptureLog {
    const log = JSON.parse(text) as Partial<CaptureLog>;
    if (log.kind !== 'capture-log' || log.version !== 1 || !Array.isArray(log.frames)) {
        throw new Error('Not a version 1 capture log');
    }
    return log as CaptureLog;
}

/** Pose points by body part. */
const REGIONS = {
    head:  [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    torso: [11, 12, 23, 24],
    arms:  [13, 14, 15, 16, 17, 18, 19, 20, 21, 22],
    legs:  [25, 26, 27, 28, 29, 30, 31, 32],
} as const;

export type Region = keyof typeof REGIONS;

export interface LogSummary {
    frames:     number;
    fps:        number;
    poseFound:  number;         // share of frames
    faceFound:  number;
    handsFound: number;
    poseMs:     { mean: number; p95: number };
    faceMs:     { mean: number; p95: number };
    handsMs:    { mean: number; p95: number };
    totalMs:    { mean: number; p95: number };
    latencyMs:  { mean: number; p95: number };
    regions:    Record<Region, { visibility: number; observed: number }>;   // observed: share of points truly seen
    offFrame:   { share: number; visibility: number };                      // points placed outside the image
}

const mean = (values: readonly number[]): number =>
    values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : 0;

function spread(values: readonly number[]): { mean: number; p95: number } {
    const sorted = [...values].sort((a, b) => a - b);
    return { mean: mean(values), p95: sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))] ?? 0 };
}

/** Detection rates, per-step cost and visibility by body part. */
export function summarizeLog({ frames }: CaptureLog): LogSummary {
    const share = (test: (frame: LogFrame) => unknown) => mean(frames.map((frame) => (test(frame) ? 1 : 0)));
    const point = (image: number[], i: number) => ({ x: image[i * 4]!, y: image[i * 4 + 1]!, visibility: image[i * 4 + 3]! });
    const ran = (step: 'pose' | 'face' | 'hands') => frames.map(({ perf }) => perf[step]).filter((ms) => ms > 0);
    
    const poses = frames.flatMap(({ pose }) => (pose ? [pose.image] : []));
    const regions = Object.fromEntries(
        Object.entries(REGIONS).map(([region, landmarks]) => {
            const points = poses.flatMap((image) => landmarks.map((i) => point(image, i)));
            return [region, {
                visibility: mean(points.map((p) => p.visibility)),
                observed:   mean(points.map((p) => (isLandmarkObserved(p.x, p.y, p.visibility) ? 1 : 0))),
            }];
        }),
    ) as LogSummary['regions'];

    const points = poses.flatMap((image) => Array.from({ length: POSE_LANDMARK_COUNT }, (_, i) => point(image, i)));
    const outside = points.filter(({ x, y }) => x < 0 || x > 1 || y < 0 || y > 1);
    const duration = frames.length > 1 ? frames.at(-1)!.t - frames[0]!.t : 0;

    return {
        frames:     frames.length,
        fps:        duration > 0 ? (frames.length - 1) / duration : 0,
        poseFound:  share((frame) => frame.pose),
        faceFound:  share((frame) => frame.face),
        handsFound: share((frame) => frame.leftHand || frame.rightHand || frame.hands?.length),
        poseMs:     spread(ran('pose')),
        faceMs:     spread(ran('face')),
        handsMs:    spread(ran('hands')),
        totalMs:    spread(frames.map(({ perf }) => perf.total)),
        latencyMs:  spread(frames.map(({ perf }) => perf.latency)),
        regions,
        offFrame: {
            share:      points.length ? outside.length / points.length : 0,
            visibility: mean(outside.map((p) => p.visibility)),
        },
    };
}
