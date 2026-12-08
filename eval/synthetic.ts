import type { CaptureLog, LogFrame } from '@/capture';
import {
    createSkeletons,
    forwardKinematics,
    IDENTITY,
    JOINT_COUNT,
    JOINT_INDEX,
    type JointName,
    type MotionFrame,
    type Skeletons,
    vecAt,
    L_ANKLE, L_EAR, L_ELBOW, L_FOOT, L_HEEL, L_HIP, L_INDEX, L_KNEE, L_PINKY, L_SHOULDER, L_WRIST, NOSE, R_ANKLE, R_EAR, R_ELBOW, R_FOOT, R_HEEL, R_HIP, R_INDEX, R_KNEE, R_PINKY, R_SHOULDER, R_WRIST,
} from '@/schema';
import { Quaternion, Vector3 } from 'three';

/** Bone lengths of a 1.75 m adult, in metres, by child joint. */
const LENGTHS: Partial<Record<JointName, number>> = {
    left_hip: 0.09, right_hip: 0.09, spine1: 0.1, left_knee: 0.43, right_knee: 0.43,
    spine2: 0.12, left_ankle: 0.42, right_ankle: 0.42, spine3: 0.12, left_foot: 0.14, right_foot: 0.14,
    neck: 0.12, left_collar: 0.08, right_collar: 0.08, head: 0.12, left_shoulder: 0.12, right_shoulder: 0.12,
    left_elbow: 0.29, right_elbow: 0.29, left_wrist: 0.25, right_wrist: 0.25, left_hand: 0.09, right_hand: 0.09,
};

export const SYNTHETIC_SKELETON: Skeletons = createSkeletons(
    Object.keys(JOINT_INDEX).map((name) => LENGTHS[name as JointName] ?? 0),
);

const X = new Vector3(1, 0, 0);
const Y = new Vector3(0, 1, 0);
const Z = new Vector3(0, 0, 1);
const turn = (axis: Vector3, radians: number) => new Quaternion().setFromAxisAngle(axis, radians);

/** Repeatable random numbers: uniform from 0 to 1. */
function uniformOf(seed: number): () => number {
    let state = seed;
    return () => {
        state = (state * 16807) % 2147483647;
        return state / 2147483647;
    };
}

/** Repeatable noise, roughly normal, with unit spread. */
function gaussian(seed: number): () => number {
    const uniform = uniformOf(seed);
    return () => Math.sqrt(-2 * Math.log(uniform() + 1e-12)) * Math.cos(2 * Math.PI * uniform());
}

export interface SyntheticOptions {
    seconds?: number;
    fps?: number;
    /** The person stands still for this long first, to measure jitter. */
    stillSeconds?: number;
    /** Tracker noise, in metres for world points and image widths for image points. */
    worldNoise?: number;
    imageNoise?: number;
    /** Share of frames where one wrist jumps far away, as tracker glitches do. */
    glitchRate?: number;
    seed?: number;
}

export interface SyntheticTake {
    log: CaptureLog;
    /** The motion that made each frame, in the same order. */
    truth: MotionFrame[];
    skeleton: Skeletons;
    stillUntil: number;
}

/** The pose at time t: still, then arms, knees and turns that keep moving. */
export function syntheticPose(t: number, stillSeconds: number): MotionFrame {
    const m = Math.max(0, t - stillSeconds);
    const pose: Partial<Record<JointName, Quaternion>> = {
        // A relaxed A-pose to start.
        left_shoulder: turn(Z, -1.1 + 0.9 * Math.sin(m * 1.3) * Math.min(1, m)),
        right_shoulder: turn(Z, 1.1 - 0.6 * Math.sin(m * 0.9) * Math.min(1, m)).multiply(turn(Y, 0.4 * Math.sin(m * 0.7))),
        // Elbows bend forward only: about -Y for the left arm and +Y for the right.
        left_elbow: turn(Y, -0.2 - 0.9 * (1 - Math.cos(m * 1.7)) * 0.5),
        right_elbow: turn(Y, 0.2 + 1.2 * (1 - Math.cos(m * 1.1)) * 0.5),
        left_hip: turn(X, -0.4 * Math.max(0, Math.sin(m * 0.8))),
        left_knee: turn(X, 0.8 * Math.max(0, Math.sin(m * 0.8))),
        right_hip: turn(X, -0.25 * Math.max(0, Math.sin(m * 0.6 + 2))),
        right_knee: turn(X, 0.5 * Math.max(0, Math.sin(m * 0.6 + 2))),
        pelvis: turn(Y, 0.35 * Math.sin(m * 0.4)),
    };
    const localRots = new Float32Array(JOINT_COUNT * 4);
    for (let joint = 0; joint < JOINT_COUNT; joint++) localRots[joint * 4 + 3] = 1;
    for (const [name, rotation] of Object.entries(pose)) rotation.toArray(localRots, JOINT_INDEX[name as JointName] * 4);
    return {
        t,
        body: {
            rootPos: new Float32Array([0.15 * Math.sin(m * 0.3), 0.95, 0]),
            localRots,
            srcs: Array(JOINT_COUNT).fill('observed'),
            conf: new Float32Array(JOINT_COUNT).fill(1),
        },
    };
}

/** The 33 MediaPipe points of a body, in our world frame, from its 24 joints. */
function landmarksOf(joints: (name: JointName) => Vector3, rotation: (name: JointName) => Quaternion): Vector3[] {
    const head = joints('head');
    const headTurn = rotation('head');
    const onHead = (x: number, y: number, z: number) => new Vector3(x, y, z).applyQuaternion(headTurn).add(head);
    const hand = (side: 'left' | 'right', across: number) => {
        const wrist = joints(`${side}_wrist`);
        const tip = joints(`${side}_hand`);
        const sideways = new Vector3(0, 0, across).applyQuaternion(rotation(`${side}_wrist`));
        return tip.clone().sub(wrist).multiplyScalar(0.9).add(wrist).add(sideways);
    };
    const points: Vector3[] = [];
    points[NOSE] = onHead(0, -0.02, 0.1); // nose
    [1, 2, 3].forEach((i) => (points[i] = onHead(0.03, 0.01, 0.08))); // left eye
    [4, 5, 6].forEach((i) => (points[i] = onHead(-0.03, 0.01, 0.08)));
    points[L_EAR] = onHead(0.075, 0, 0); // left ear
    points[R_EAR] = onHead(-0.075, 0, 0);
    points[9] = onHead(0.025, -0.06, 0.08); // mouth
    points[10] = onHead(-0.025, -0.06, 0.08);
    points[L_SHOULDER] = joints('left_shoulder');
    points[R_SHOULDER] = joints('right_shoulder');
    points[L_ELBOW] = joints('left_elbow');
    points[R_ELBOW] = joints('right_elbow');
    points[L_WRIST] = joints('left_wrist');
    points[R_WRIST] = joints('right_wrist');
    points[L_PINKY] = hand('left', -0.035); // pinky
    points[R_PINKY] = hand('right', -0.035);
    points[L_INDEX] = hand('left', 0.035); // index
    points[R_INDEX] = hand('right', 0.035);
    points[21] = hand('left', 0.05).lerp(joints('left_wrist'), 0.6); // thumb
    points[22] = hand('right', 0.05).lerp(joints('right_wrist'), 0.6);
    points[L_HIP] = joints('left_hip');
    points[R_HIP] = joints('right_hip');
    points[L_KNEE] = joints('left_knee');
    points[R_KNEE] = joints('right_knee');
    points[L_ANKLE] = joints('left_ankle');
    points[R_ANKLE] = joints('right_ankle');
    points[L_HEEL] = joints('left_ankle').add(new Vector3(0, -0.06, -0.04)); // heel
    points[R_HEEL] = joints('right_ankle').add(new Vector3(0, -0.06, -0.04));
    points[L_FOOT] = joints('left_foot');
    points[R_FOOT] = joints('right_foot');
    return points;
}

/** The camera: fixed, 2.8 m away, framing a standing person top to bottom. */
const IMAGE = { width: 1280, height: 720, scale: 0.42 /* image heights per metre */, centreY: 0.95 };

export function project(point: Vector3): [number, number] {
    const y = 0.5 - (point.y - IMAGE.centreY) * IMAGE.scale;
    const x = 0.5 + point.x * IMAGE.scale * (IMAGE.height / IMAGE.width);
    return [x, y];
}

/** A take of a person whose motion we know exactly, as the tracker would log it. */
export function syntheticTake(options: SyntheticOptions = {}): SyntheticTake {
    const { seconds = 10, fps = 30, stillSeconds = 2, worldNoise = 0.008, imageNoise = 0.002, glitchRate = 0.01, seed = 7 } = options;
    const noise = gaussian(seed);
    const chance = uniformOf(seed + 1);
    const frames: LogFrame[] = [];
    const truth: MotionFrame[] = [];
    const count = Math.round(seconds * fps);
    for (let i = 0; i < count; i++) {
        const t = i / fps;
        const motion = syntheticPose(t, stillSeconds);
        truth.push(motion);
        const { body } = motion;
        const fk = forwardKinematics(SYNTHETIC_SKELETON.body, body.localRots, { pos: vecAt(body.rootPos, 0), rot: IDENTITY });
        const joint = (name: JointName) => new Vector3().fromArray(fk.positions, JOINT_INDEX[name] * 3);
        const rotation = (name: JointName) => new Quaternion().fromArray(fk.rotations, JOINT_INDEX[name] * 4);
        const points = landmarksOf(joint, rotation);
        const hips = points[L_HIP]!.clone().add(points[R_HIP]!).multiplyScalar(0.5);
        const glitch = t >= stillSeconds && chance() < glitchRate ? (chance() < 0.5 ? L_WRIST : R_WRIST) : -1; // a wrist
        const image: number[] = [];
        const world: number[] = [];
        points.forEach((point, landmark) => {
            const [x, y] = project(point);
            const jump = landmark === glitch ? 0.3 : 0;
            image.push(x + noise() * imageNoise + jump, y + noise() * imageNoise, 0, 0.95);
            // MediaPipe world: hip-centred, +Y down, +Z away from the camera.
            const local = point.clone().sub(hips);
            world.push(local.x + noise() * worldNoise + jump, -local.y + noise() * worldNoise, -local.z + noise() * worldNoise);
        });
        frames.push({ t, pose: { image, world }, timings: { pose: 0, face: 0, hands: 0, total: 0, latency: 0 } });
    }
    return {
        log: {
            kind: 'capture-log',
            version: 1,
            meta: { model: 'full', delegate: 'CPU', framing: 'synthetic full body', face: false, hands: false, width: IMAGE.width, height: IMAGE.height },
            frames,
        },
        truth,
        skeleton: SYNTHETIC_SKELETON,
        stillUntil: stillSeconds,
    };
}

export type Cut = 'knees' | 'waist' | 'chest';

/**
 * Crops a log as if the camera only saw down to the knees, waist or chest. Image points are
 * rescaled into the new frame, so points below the cut fall outside it. World points stay,
 * as MediaPipe keeps guessing them, but with more noise.
 */
export function truncateLog(log: CaptureLog, cut: Cut, seed = 11): CaptureLog {
    const landmark = { knees: [25, 26], waist: [23, 24], chest: [11, 12] }[cut];
    const first = log.frames.find((frame) => frame.pose)?.pose;
    if (!first) return log;
    const lineY = (first.image[landmark[0]! * 4 + 1]! + first.image[landmark[1]! * 4 + 1]!) / 2 + (cut === 'chest' ? 0.08 : 0.02);
    const noise = gaussian(seed);
    return {
        ...log,
        meta: { ...log.meta, framing: `${log.meta.framing}, cut at the ${cut}` },
        frames: log.frames.map((frame) => {
            if (!frame.pose) return frame;
            const image = [...frame.pose.image];
            const world = [...frame.pose.world];
            for (let i = 0; i < 33; i++) {
                image[i * 4 + 1] = image[i * 4 + 1]! / lineY;
                if (image[i * 4 + 1]! > 1) {
                    image[i * 4 + 3] = 0.8; // off-frame points still score high, as measured
                    for (let k = 0; k < 3; k++) world[i * 3 + k] = world[i * 3 + k]! + noise() * 0.05;
                }
            }
            return { ...frame, pose: { image, world } };
        }),
    };
}
