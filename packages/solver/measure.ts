import {
    JOINT_INDEX,
    JOINT_REST_DIRECTIONS,
    L_EAR, L_HEEL, L_INDEX, L_PINKY, L_SHOULDER, NOSE,
    R_EAR, R_HEEL, R_INDEX, R_PINKY, R_SHOULDER,
    type CaptureBody,
    type JointName,
} from '@/schema';
import { MathUtils, Quaternion, Vector3 } from 'three';
import { aim, aimWithSide, readPoint, spinTowards, yawOf } from './aim';

const X = new Vector3(1, 0, 0);
const Y = new Vector3(0, 1, 0);
const Z = new Vector3(0, 0, 1);

export const restDirection = (joint: JointName): Vector3 =>
    new Vector3(...JOINT_REST_DIRECTIONS[JOINT_INDEX[joint]]!);

const at = (body: CaptureBody, joint: JointName) => readPoint(body.joints.pos3d, JOINT_INDEX[joint]);
const landmark = (body: CaptureBody, index: number) => readPoint(body.landmarks.pos3d, index);
const between = (from: Vector3, to: Vector3) => to.clone().sub(from).normalize();
const midpoint = (a: Vector3, b: Vector3) => a.clone().add(b).multiplyScalar(0.5);

/** Joints turned to point at one child. */
export const AIMS: Partial<Record<JointName, JointName>> = {
    left_hip: 'left_knee',
    right_hip: 'right_knee',
    left_knee: 'left_ankle',
    right_knee: 'right_ankle',
    left_ankle: 'left_foot',
    right_ankle: 'right_foot',
    neck: 'head',
    left_collar: 'left_shoulder',
    right_collar: 'right_shoulder',
    left_shoulder: 'left_elbow',
    right_shoulder: 'right_elbow',
    left_elbow: 'left_wrist',
    right_elbow: 'right_wrist',
    left_wrist: 'left_hand',
    right_wrist: 'right_hand',
};

interface Hinge {
    middle: JointName;
    end: JointName;
    axis: Vector3; // the hinge axis in the joint's rest frame
}

/**
 * Elbows and knees only bend one way, so a bent limb shows how far the upper bone is twisted.
 * With palms down, arms bend towards +Z, and legs bend towards -Z.
 */
const HINGES: Partial<Record<JointName, Hinge>> = {
    left_shoulder: { middle: 'left_elbow', end: 'left_wrist', axis: Y.clone().negate() },
    right_shoulder: { middle: 'right_elbow', end: 'right_wrist', axis: Y },
    left_hip: { middle: 'left_knee', end: 'left_ankle', axis: X },
    right_hip: { middle: 'right_knee', end: 'right_ankle', axis: X },
};

/**
 * Turns a joint to point at its child. Upper arms and thighs start from their last rotation and take
 * twist from the bent hinge, so a straight limb keeps its twist; other joints start from their parent.
 */
export function aimJoint(
    joint: JointName,
    previous: Quaternion,
    parent: Quaternion,
    body: CaptureBody,
    trusted: (joint: JointName) => boolean,
): { rotation: Quaternion; twistKnown: number } {
    const child = AIMS[joint]!;
    const direction = between(at(body, joint), at(body, child));
    const hinge = HINGES[joint];
    if (!hinge) return { rotation: aim(parent, restDirection(child), direction), twistKnown: 1 };

    const rotation = aim(previous, restDirection(child), direction);
    if (!trusted(hinge.end)) return { rotation, twistKnown: 0 };

    const lower = between(at(body, hinge.middle), at(body, hinge.end));
    const bend = direction.clone().cross(lower);
    const strength = bend.length();
    return {
        rotation: spinTowards(rotation, direction, hinge.axis, bend, strength),
        twistKnown: Math.min(strength / 0.4, 1),
    };
}

export function measurePelvis(body: CaptureBody, base: Quaternion): Quaternion {
    const chest = midpoint(landmark(body, L_SHOULDER), landmark(body, R_SHOULDER));
    const up = between(at(body, 'pelvis'), chest);
    const side = at(body, 'left_hip').sub(at(body, 'right_hip'));
    return aimWithSide(base, Y, up, X, side);
}

const shoulderLine = (body: CaptureBody) =>
    landmark(body, L_SHOULDER).sub(landmark(body, R_SHOULDER));

export function measureChest(body: CaptureBody, base: Quaternion): Quaternion {
    const up = between(at(body, 'spine3'), at(body, 'neck'));
    return aimWithSide(base, Y, up, X, shoulderLine(body));
}

/** With no hips to measure from, the head line is the best hint, pulled towards upright. */
export function estimateChest(body: CaptureBody, base: Quaternion): Quaternion {
    const shoulders = midpoint(landmark(body, L_SHOULDER), landmark(body, R_SHOULDER));
    const ears = midpoint(landmark(body, L_EAR), landmark(body, R_EAR));
    const up = between(shoulders, ears).add(Y).normalize();
    return aimWithSide(base, Y, up, X, shoulderLine(body));
}

const HIDDEN_PELVIS_YAW = 0.7;

/** Hips hidden: stay upright, and follow most of the chest's turn. */
export function estimatePelvis(chest: Quaternion): Quaternion {
    return new Quaternion().slerp(yawOf(chest), HIDDEN_PELVIS_YAW);
}

/** The head from pose landmarks, for when the face tracker has nothing. */
export function estimateHead(body: CaptureBody, base: Quaternion): Quaternion {
    const left = landmark(body, L_EAR);
    const right = landmark(body, R_EAR);
    const forward = between(midpoint(left, right), landmark(body, NOSE));
    return aimWithSide(base, Z, forward, X, left.sub(right));
}

export function measureHand(body: CaptureBody, side: 'left' | 'right', base: Quaternion): Quaternion {
    const [index, pinky] = side === 'left' ? [L_INDEX, L_PINKY] : [R_INDEX, R_PINKY];
    const direction = between(at(body, `${side}_wrist`), at(body, `${side}_hand`));
    const across = landmark(body, index).sub(landmark(body, pinky));
    return aimWithSide(base, restDirection(`${side}_hand`), direction, Z, across);
}

/** The detector's ankle-to-toe pitch on a flat foot (the ankle sits above the sole). Measured on the lab clips. */
const FLAT_FOOT_DROP = (14 * Math.PI) / 180;
/** The triangle's spread at which the roll starts to count, and the one at which it counts fully. */
const SPREAD_FADE_START = 0.3;
const SPREAD_FADE_END = 0.8;
/** `spinTowards` gives a source no say at 0.15 and full say from 0.4. */
const SPIN_NONE = 0.15;
const SPIN_FULL = 0.4;
const FLAT_FOOT = new Vector3(0, -Math.sin(FLAT_FOOT_DROP), Math.cos(FLAT_FOOT_DROP));

/** The ankle's world rotation: none for a flat foot along +Z (the flat direction is aimed, not the skeleton's steep toe). */
export function measureFoot(body: CaptureBody, side: 'left' | 'right', base: Quaternion): Quaternion {
    const ankle = at(body, `${side}_ankle`);
    const toe = at(body, `${side}_foot`);
    const heel = landmark(body, side === 'left' ? L_HEEL : R_HEEL);
    const behind = ankle.clone().sub(heel);
    const ahead = toe.clone().sub(heel);
    const across = behind.clone().cross(ahead);
    const aimed = aim(base, FLAT_FOOT, between(ankle, toe));
    const area = across.length();
    if (area < 1e-9) return aimed;
    // Roll comes from the heel-ankle-toe plane; a thin triangle is noise, so its roll fades out.
    const spread = area / (behind.length() * ahead.length());
    const trust = MathUtils.smoothstep(spread, SPREAD_FADE_START, SPREAD_FADE_END);
    return spinTowards(aimed, between(ankle, toe), X, across, SPIN_NONE + (SPIN_FULL - SPIN_NONE) * trust);
}
