import { CapturePipeline, type RawFrame } from '@/capture';
import type { CaptureFrame, JointName, MotionFrame, Skeletons } from '@/schema';
import { BodySolver, MotionLimiter } from '@/solver';
import { cameraPlace, measureLeg } from '@/avatar';

/** One person's detections to a character's motion and camera-view place: filters, solver, limiter, leg. */
export class TrackSolver {
    readonly pipeline: CapturePipeline;
    readonly solver: BodySolver;
    readonly limiter = new MotionLimiter();
    /** The person's leg, see `measureLeg`; 0 until a whole leg is seen. */
    leg = 0;

    constructor(skeletons: Skeletons, aspect: number) {
        this.pipeline = new CapturePipeline();
        this.solver = new BodySolver(skeletons, { imageAspect: aspect });
    }

    /** One frame: filtered capture, solved motion, and that motion limited (unless `limit` is false). */
    step(raw: RawFrame, limit = true): { capture: CaptureFrame; solved: MotionFrame; motion: MotionFrame } {
        const capture = this.pipeline.process(raw);
        const solved = this.solver.solve(capture);
        return { capture, solved, motion: limit ? this.limiter.apply(solved) : solved };
    }

    /** Their camera-view place; `dropOf` is how far a character joint hangs below its hips. */
    place({ body }: CaptureFrame, motion: MotionFrame, dropOf: (joint: JointName) => number | null) {
        this.leg = measureLeg(this.leg, body);
        return cameraPlace(this.leg, motion, this.solver, body, dropOf);
    }
}

