import { replayCaptureLog, type CaptureLog } from '@/capture';
import { BoneLengthEstimator } from '@/solver';
import type { Skeletons } from '@/schema';

/** Measures the person in a recorded log, as calibration does live. */
export function skeletonOf(log: CaptureLog): Skeletons {
    const estimator = new BoneLengthEstimator();
    for (const frame of replayCaptureLog(log)) if (frame.body) estimator.add(frame.body.joints.pos3d, frame.body.joints.observed);
    return estimator.skeletons();
}
