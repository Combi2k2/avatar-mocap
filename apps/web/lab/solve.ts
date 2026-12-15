import { CapturePipeline, type RawFrame } from '@/capture';
import type { CaptureFrame, MotionFrame, Skeletons } from '@/schema';
import { BodySolver, MotionLimiter } from '@/solver';
import { makePlaceFrame } from '@/avatar';

/** One person's detections to a character's motion and camera-view place: filters, solver, limiter, size. */
export class TrackSolver {
    readonly pipeline: CapturePipeline;
    readonly solver: BodySolver;
    readonly limiter = new MotionLimiter();

    constructor(skeletons: Skeletons, aspect: number, head = true) {
        this.pipeline = new CapturePipeline();
        this.solver = new BodySolver(skeletons, { imageAspect: aspect, head });
    }

    /** One frame: filtered capture, solved motion, and that motion limited (unless `limit` is false). */
    step(raw: RawFrame, limit = true): { capture: CaptureFrame; solved: MotionFrame; motion: MotionFrame } {
        const capture = this.pipeline.process(raw);
        const solved = this.solver.solve(capture);
        return { capture, solved, motion: limit ? this.limiter.apply(solved) : solved };
    }

    /** Their camera-view place. */
    place({ body, t }: CaptureFrame, show?: (x: number, y: number) => readonly [number, number]) {
        return makePlaceFrame(body, t, show);
    }
}

