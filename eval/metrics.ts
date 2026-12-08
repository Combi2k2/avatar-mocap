import { replayCaptureLog, summarizeLog, type CaptureLog } from '@/capture';
import {
    forwardKinematics,
    IDENTITY,
    JOINT_COUNT,
    JOINT_INDEX,
    JOINT_PARENTS,
    type CaptureFrame,
    type JointName,
    type MotionFrame,
    type Skeleton,
    type Skeletons,
    vecAt,
} from '@/schema';
import { BodySolver } from '@/solver';
import { Quaternion, Vector3 } from 'three';

/** Limb bones whose two ends are both MediaPipe landmarks, so the answer is known. */
export const LIMBS: readonly (readonly [JointName, JointName])[] = [
    ['left_shoulder', 'left_elbow'], ['left_elbow', 'left_wrist'],
    ['right_shoulder', 'right_elbow'], ['right_elbow', 'right_wrist'],
    ['left_hip', 'left_knee'], ['left_knee', 'left_ankle'],
    ['right_hip', 'right_knee'], ['right_knee', 'right_ankle'],
];

/** Above this turn in one frame, a joint has popped. 20 degrees at 30 FPS is 600 degrees a second. */
export const POP_DEGREES = 20;

export interface Metrics {
    frames: number;
    /** Mean joint acceleration while the person holds still, in mm per frame squared. */
    jitter: number | null;
    /** Share of joint updates that turn more than POP_DEGREES in one frame. */
    popRate: number;
    /** Largest change in any bone length, in mm. Should be zero. */
    boneLengthError: number;
    /** Mean direction error of limbs the camera saw, in degrees, against the known motion. */
    visibleError: number | null;
    /** The same for limbs it didn't see, so completion had to guess. */
    hiddenError: number | null;
    /** How many hidden limb samples went into hiddenError. */
    hiddenSamples: number;
    /** From the log's timings, when it has them. */
    latencyP95: number | null;
    fps: number | null;
}

export interface Run {
    capture: CaptureFrame[];
    motion: MotionFrame[];
}

/** Replays a log through the real pipeline and solver, as the app does live. */
export function solveLog(log: CaptureLog, skeletons: Skeletons): Run {
    const capture = replayCaptureLog(log);
    const solver = new BodySolver(skeletons, { imageAspect: log.meta.width / log.meta.height });
    return { capture, motion: capture.map((frame) => solver.solve(frame)) };
}

const mean = (values: number[]) => (values.length ? values.reduce((a, b) => a + b, 0) / values.length : null);

function positionsOf(skeleton: Skeleton, frame: MotionFrame) {
    const { body } = frame;
    const { positions, rotations } = forwardKinematics(skeleton, body.localRots, { pos: vecAt(body.rootPos, 0), rot: IDENTITY });
    return {
        at: (joint: JointName) => new Vector3().fromArray(positions, JOINT_INDEX[joint] * 3),
        positions,
        rotations,
    };
}

/** Scores a solved run. With the known motion, it also scores accuracy. */
export function measure(run: Run, { body: skeleton }: Skeletons, options: { truth?: MotionFrame[]; stillUntil?: number; log?: CaptureLog } = {}): Metrics {
    const { truth, stillUntil = 0, log } = options;
    const solved = run.motion.map((frame) => positionsOf(skeleton, frame));

    // Jitter: second differences of every joint while still.
    const still = run.motion.map((frame, i) => (frame.t < stillUntil ? i : -1)).filter((i) => i >= 2);
    const jitter = mean(
        still.flatMap((i) =>
            Array.from({ length: JOINT_COUNT }, (_, j) => {
                const a = new Vector3().fromArray(solved[i - 2]!.positions, j * 3);
                const b = new Vector3().fromArray(solved[i - 1]!.positions, j * 3);
                const c = new Vector3().fromArray(solved[i]!.positions, j * 3);
                return c.sub(b.multiplyScalar(2)).add(a).length() * 1000;
            }),
        ),
    );

    // Pops: world rotation turns between frames.
    let pops = 0;
    let updates = 0;
    const limit = (POP_DEGREES * Math.PI) / 180;
    for (let i = 1; i < solved.length; i++) {
        for (let j = 0; j < JOINT_COUNT; j++) {
            const a = new Quaternion().fromArray(solved[i - 1]!.rotations, j * 4);
            const b = new Quaternion().fromArray(solved[i]!.rotations, j * 4);
            if (a.angleTo(b) > limit) pops++;
            updates++;
        }
    }

    // Bone lengths: the solver only outputs rotations, so this guards the format.
    let boneLengthError = 0;
    for (const frame of solved) {
        for (let j = 1; j < JOINT_COUNT; j++) {
            const parent = JOINT_PARENTS[j]!;
            const length = new Vector3().fromArray(frame.positions, j * 3).distanceTo(new Vector3().fromArray(frame.positions, parent * 3));
            const rest = Math.hypot(...skeleton.offsets.subarray(j * 3, j * 3 + 3));
            boneLengthError = Math.max(boneLengthError, Math.abs(length - rest) * 1000);
        }
    }

    // Accuracy against the known motion, split by whether the camera saw the limb.
    const visible: number[] = [];
    const hidden: number[] = [];
    if (truth) {
        run.motion.forEach((_, i) => {
            const real = positionsOf(skeleton, truth[i]!);
            const observed = run.capture[i]?.body?.joints.observed;
            for (const [from, to] of LIMBS) {
                const want = real.at(to).sub(real.at(from)).normalize();
                const got = solved[i]!.at(to).sub(solved[i]!.at(from)).normalize();
                const degrees = (want.angleTo(got) * 180) / Math.PI;
                const seen = observed && observed[JOINT_INDEX[from]] && observed[JOINT_INDEX[to]];
                (seen ? visible : hidden).push(degrees);
            }
        });
    }

    const summary = log && log.frames.some(({ timings }) => timings.latency > 0) ? summarizeLog(log) : null;
    return {
        frames: run.motion.length,
        jitter,
        popRate: updates ? pops / updates : 0,
        boneLengthError,
        visibleError: mean(visible),
        hiddenError: mean(hidden),
        hiddenSamples: hidden.length,
        latencyP95: summary?.latencyMs.p95 ?? null,
        fps: summary?.fps ?? null,
    };
}
