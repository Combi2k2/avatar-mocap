// Each joint's world rotation from one frame's points: `aim` the bone, then `twist` it towards a point off its line.
import {
    JOINT_INDEX,
    JOINT_REST_DIRECTIONS,
    L_EAR, L_HEEL, L_INDEX, L_PINKY, L_SHOULDER, NOSE,
    R_EAR, R_HEEL, R_INDEX, R_PINKY, R_SHOULDER,
    type CaptureBody,
    type JointName,
} from '@/schema';
import { MathUtils, Quaternion, Vector3 } from 'three';
import { aim, orient, readPoint, twist, yawOf } from './rotation';

const X = new Vector3(1, 0, 0);
const Y = new Vector3(0, 1, 0);
const Z = new Vector3(0, 0, 1);

const TWIST_NONE = 0.15;        // `twist` ignores the pole below this strength
const TWIST_FULL = 0.4;         // and trusts it fully from this
const HIDDEN_PELVIS_YAW = 0.7;  // share of the chest's turn a hidden pelvis follows
const FLAT_DROP = MathUtils.degToRad(14);   // ankle to toe dips this much on a flat foot (the ankle sits above the sole), until measured
const FLAT_RANGE = [0, MathUtils.degToRad(40)] as const;
const FLAT_SAMPLES = 300;       // a person's flat foot from their last this many foot readings
const FLAT_MIN_SAMPLES = 30;
const SPREAD_FADE_START = 0.3;  // heel triangle spread where its roll starts to count
const SPREAD_FADE_END = 0.8;    // and counts fully

/** The bone from `joint`'s parent to `joint`, in the T-pose. */
export const restDirection = (joint: JointName): Vector3 => new Vector3(...JOINT_REST_DIRECTIONS[JOINT_INDEX[joint]]!);

const at = (body: CaptureBody, joint: JointName) => readPoint(body.joints.pos3d, JOINT_INDEX[joint]);
const landmark = (body: CaptureBody, index: number) => readPoint(body.landmarks.pos3d, index);
const between = (from: Vector3, to: Vector3) => to.clone().sub(from).normalize();
const midpoint = (a: Vector3, b: Vector3) => a.clone().add(b).multiplyScalar(0.5);
const shoulderLine = (body: CaptureBody) => landmark(body, L_SHOULDER).sub(landmark(body, R_SHOULDER));

/** The child each joint points at. */
export const AIMS: Partial<Record<JointName, JointName>> = {
    neck: 'head',
    left_collar:    'left_shoulder',    right_collar:   'right_shoulder',
    left_shoulder:  'left_elbow',       right_shoulder: 'right_elbow',
    left_elbow:     'left_wrist',       right_elbow:    'right_wrist',
    left_wrist:     'left_hand',        right_wrist:    'right_hand',
    left_hip:       'left_knee',        right_hip:      'right_knee',
    left_knee:      'left_ankle',       right_knee:     'right_ankle',
    left_ankle:     'left_foot',        right_ankle:    'right_foot',
};

interface Hinge {
    mid: JointName;     // elbow or knee
    end: JointName;     // wrist or ankle
    localAxis: Vector3; // the hinge axis, in the upper bone's frame
}

/** Elbows and knees bend one way, so the bend shows the upper bone's twist. Palms down, arms bend to +Z, legs to -Z. */
export const HINGES: Partial<Record<JointName, Hinge>> = {
    left_shoulder:  { mid: 'left_elbow',  end: 'left_wrist',  localAxis: Y.clone().negate() },
    right_shoulder: { mid: 'right_elbow', end: 'right_wrist', localAxis: Y },
    left_hip:       { mid: 'left_knee',   end: 'left_ankle',  localAxis: X },
    right_hip:      { mid: 'right_knee',  end: 'right_ankle', localAxis: X },
};

/** Where a hidden elbow or knee sits: `upper` from `from`, `lower` from `to`, bent towards `bend`. */
export function placeMiddle(from: Vector3, to: Vector3, upper: number, lower: number, bend: Vector3): Vector3 {
    const along = to.clone().sub(from);
    const reach = MathUtils.clamp(along.length(), 1e-6, upper + lower);
    along.normalize();
    const out = bend.clone().addScaledVector(along, -bend.dot(along));
    if (out.lengthSq() < 1e-6) out.set(0, -1, 0).addScaledVector(along, along.y); // straight last frame: bend down
    const ahead = (upper * upper - lower * lower + reach * reach) / (2 * reach);
    return from.clone().addScaledVector(along, ahead).addScaledVector(out.normalize(), Math.sqrt(Math.max(0, upper * upper - ahead * ahead)));
}

/**
 * Points a joint at its child. Hinged joints start from `basis` and twist to the bend, so a straight
 * limb keeps its twist; the rest start from `parentRot`, inheriting its twist.
 */
export function aimJoint(
    joint: JointName,
    basis: Quaternion,
    parentRot: Quaternion,
    body: CaptureBody,
    trust: (joint: JointName) => boolean,
): { rotation: Quaternion; twistKnown: number } {
    const child = AIMS[joint]!;
    const localDir = restDirection(child);
    const worldAim = between(at(body, joint), at(body, child));
    const hinge = HINGES[joint];
    if (!hinge) return { rotation: aim(parentRot, localDir, worldAim), twistKnown: 1 };

    const rotation = aim(basis, localDir, worldAim);
    if (!trust(hinge.end)) return { rotation, twistKnown: 0 };

    const lowerDir = between(at(body, hinge.mid), at(body, hinge.end));
    const worldAxis = worldAim.clone().cross(lowerDir); // the hinge axis as seen; short when the limb is straight
    const strength = worldAxis.length();
    return {
        rotation: twist(rotation, worldAim, hinge.localAxis, worldAxis, strength),
        twistKnown: Math.min(strength / TWIST_FULL, 1),
    };
}

export function measurePelvis(body: CaptureBody, basis: Quaternion): Quaternion {
    const chest = midpoint(landmark(body, L_SHOULDER), landmark(body, R_SHOULDER));
    const hipLine = at(body, 'left_hip').sub(at(body, 'right_hip'));
    return orient(basis, Y, between(at(body, 'pelvis'), chest), X, hipLine);
}

export function measureChest(body: CaptureBody, basis: Quaternion): Quaternion {
    return orient(basis, Y, between(at(body, 'spine3'), at(body, 'neck')), X, shoulderLine(body));
}

/** No hips: shoulders to ears, pulled upright. */
export function estimateChest(body: CaptureBody, basis: Quaternion): Quaternion {
    const shoulders = midpoint(landmark(body, L_SHOULDER), landmark(body, R_SHOULDER));
    const ears = midpoint(landmark(body, L_EAR), landmark(body, R_EAR));
    return orient(basis, Y, between(shoulders, ears).add(Y).normalize(), X, shoulderLine(body));
}

/** Hips hidden: upright, following most of the chest's turn. */
export function estimatePelvis(chest: Quaternion): Quaternion {
    return new Quaternion().slerp(yawOf(chest), HIDDEN_PELVIS_YAW);
}

/** No face tracker: ears and nose. */
export function estimateHead(body: CaptureBody, basis: Quaternion): Quaternion {
    const left = landmark(body, L_EAR);
    const right = landmark(body, R_EAR);
    return orient(basis, Z, between(midpoint(left, right), landmark(body, NOSE)), X, left.sub(right));
}

export function measureHand(body: CaptureBody, side: 'left' | 'right', basis: Quaternion): Quaternion {
    const [index, pinky] = side === 'left' ? [L_INDEX, L_PINKY] : [R_INDEX, R_PINKY];
    const worldAim = between(at(body, `${side}_wrist`), at(body, `${side}_hand`));
    const knuckleLine = landmark(body, index).sub(landmark(body, pinky));
    return orient(basis, restDirection(`${side}_hand`), worldAim, Z, knuckleLine);
}

/**
 * How far a person's ankle-to-toe line dips on a flat foot. Detectors differ, and differ by person,
 * so it is learnt: feet are mostly flat, and the median of recent readings is taken as flat.
 */
export class FlatFoot {
    private readonly drops: number[] = [];

    /** The flat foot's ankle-to-toe direction, at rest. */
    get direction(): Vector3 {
        const drop = this.drops.length < FLAT_MIN_SAMPLES ? FLAT_DROP
            : MathUtils.clamp([...this.drops].sort((a, b) => a - b)[this.drops.length >> 1]!, ...FLAT_RANGE);
        return new Vector3(0, -Math.sin(drop), Math.cos(drop));
    }

    add(worldAim: Vector3): void {
        this.drops.push(-Math.asin(MathUtils.clamp(worldAim.y / worldAim.length(), -1, 1)));
        if (this.drops.length > FLAT_SAMPLES) this.drops.shift();
    }
}

/** Aims the flat foot at the toe, and rolls it by the heel-ankle-toe triangle; a thin triangle is noise, so its roll fades. */
export function measureFoot(body: CaptureBody, side: 'left' | 'right', basis: Quaternion, flat: FlatFoot): Quaternion {
    const ankle = at(body, `${side}_ankle`);
    const toe = at(body, `${side}_foot`);
    const heel = landmark(body, side === 'left' ? L_HEEL : R_HEEL);
    const worldAim = between(ankle, toe);
    const rotation = aim(basis, flat.direction, worldAim);
    flat.add(worldAim);

    const back = ankle.clone().sub(heel);
    const ahead = toe.clone().sub(heel);
    const worldSide = back.clone().cross(ahead);
    const area = worldSide.length();
    if (area < 1e-9) return rotation;
    const spread = area / (back.length() * ahead.length());
    const strength = MathUtils.lerp(TWIST_NONE, TWIST_FULL, MathUtils.smoothstep(spread, SPREAD_FADE_START, SPREAD_FADE_END));
    return twist(rotation, worldAim, X, worldSide, strength);
}
