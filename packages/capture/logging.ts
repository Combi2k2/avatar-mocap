// Capture logs: recordings of what the worker found, with replay and a summary.
import { isLandmarkObserved, POSE_LANDMARK_COUNT } from './frame/tracks';
import { CapturePipeline, type RawFrame, type RawHand } from './frame/pipeline';
import { matchHand2Wrist } from './track/hand';
import type { CaptureFrame } from '@/schema';
import type { Device, Candidate, Model, Timings } from './detection/protocol';

export interface LogFrame extends RawFrame {
    timings: Timings;
    hands?: RawHand[];              // logs before 2026-12-05: unsided hands
    candidates?: Candidate[];    // every body, with `logCandidates` on
}

/** A recording: numbers only, no images. */
export interface CaptureLog {
    kind: 'capture-log';
    version: 1;
    meta: {
        model: Model;
        delegate: Device;
        framing: string;
        face: boolean;
        hands: boolean;
        width: number;
        height: number;
    };
    frames: LogFrame[];
}

/** 5 decimals: 0.01 mm, below tracker precision. */
const round = (_key: string, value: unknown): unknown =>
    typeof value === 'number' ? Math.round(value * 1e5) / 1e5 : value;

export function encodeCaptureLog(log: CaptureLog): string {
    const { frames, ...header } = log;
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

/** Replays a recording through the pipeline. */
export function replayCaptureLog(log: CaptureLog, pipeline = new CapturePipeline()): CaptureFrame[] {
    return log.frames.map(({ hands, ...frame }) => {
        const sides = hands ? matchHand2Wrist(hands, [frame.pose?.image])[0]! : {};
        return pipeline.process({ ...frame, ...(sides.left && { leftHand: sides.left }), ...(sides.right && { rightHand: sides.right }) });
    });
}

const REGIONS = {
    head: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    torso: [11, 12, 23, 24],
    arms: [13, 14, 15, 16, 17, 18, 19, 20, 21, 22],
    legs: [25, 26, 27, 28, 29, 30, 31, 32],
} as const;

export type Region = keyof typeof REGIONS;

export interface LogSummary {
    frames: number;
    fps: number;
    poseFound: number;  // share of frames
    faceFound: number;
    handsFound: number;
    poseMs: { mean: number; p95: number };
    faceMs: { mean: number; p95: number };
    handsMs: { mean: number; p95: number };
    totalMs: { mean: number; p95: number };
    latencyMs: { mean: number; p95: number };
    regions: Record<Region, { visibility: number; observed: number }>;
    offFrame: { share: number; visibility: number };   // points placed outside the image
}

const mean = (values: readonly number[]): number =>
    values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : 0;

function spread(values: readonly number[]): { mean: number; p95: number } {
    const sorted = [...values].sort((a, b) => a - b);
    return {
        mean: mean(values),
        p95: sorted[Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95))] ?? 0,
    };
}

/** Detection rates, timings and visibility per region. */
export function summarizeLog({ frames }: CaptureLog): LogSummary {
    const poses = frames.flatMap((frame) => (frame.pose ? [frame.pose.image] : []));
    const ran = (key: 'pose' | 'face' | 'hands') =>
        frames.map((frame) => frame.timings[key]).filter((value) => value > 0);

    const point = (image: number[], landmark: number) => ({
        x: image[landmark * 4]!,
        y: image[landmark * 4 + 1]!,
        visibility: image[landmark * 4 + 3]!,
    });

    const regions = Object.fromEntries(
        Object.entries(REGIONS).map(([region, landmarks]) => {
            const points = poses.flatMap((image) => landmarks.map((i) => point(image, i)));
            return [
                region,
                {
                    visibility: mean(points.map((p) => p.visibility)),
                    observed: mean(points.map((p) => (isLandmarkObserved(p.x, p.y, p.visibility) ? 1 : 0))),
                },
            ];
        }),
    ) as LogSummary['regions'];

    const all = poses.flatMap((image) =>
        Array.from({ length: POSE_LANDMARK_COUNT }, (_, i) => point(image, i)),
    );
    const outside = all.filter((p) => p.x < 0 || p.x > 1 || p.y < 0 || p.y > 1);
    const duration = frames.length > 1 ? frames.at(-1)!.t - frames[0]!.t : 0;

    return {
        frames: frames.length,
        fps: duration > 0 ? (frames.length - 1) / duration : 0,
        poseFound: mean(frames.map((frame) => (frame.pose ? 1 : 0))),
        faceFound: mean(frames.map((frame) => (frame.face ? 1 : 0))),
        handsFound: mean(frames.map((frame) => (frame.leftHand || frame.rightHand || frame.hands?.length ? 1 : 0))),
        poseMs: spread(ran('pose')),
        faceMs: spread(ran('face')),
        handsMs: spread(ran('hands')),
        totalMs: spread(frames.map((frame) => frame.timings.total)),
        latencyMs: spread(frames.map((frame) => frame.timings.latency)),
        regions,
        offFrame: {
            share: all.length ? outside.length / all.length : 0,
            visibility: mean(outside.map((p) => p.visibility)),
        },
    };
}
