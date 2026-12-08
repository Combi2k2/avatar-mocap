import {
    createSkeletons,
    DEFAULT_HAND_BONE_LENGTHS,
    JOINT_COUNT,
    JOINT_INDEX,
    JOINT_NAMES,
    JOINT_PARENTS,
    type JointName,
    type Skeletons,
} from '@/schema';

/** Typical bone lengths for someone 1.70 m tall, used until a bone is seen. */
const SEED_HEIGHT = 1.7;
const SEED_LENGTHS: Record<JointName, number> = {
    pelvis: 0,
    left_hip: 0.1,
    right_hip: 0.1,
    spine1: 0.13,
    left_knee: 0.42,
    right_knee: 0.42,
    spine2: 0.13,
    left_ankle: 0.41,
    right_ankle: 0.41,
    spine3: 0.13,
    left_foot: 0.15,
    right_foot: 0.15,
    neck: 0.15,
    left_collar: 0.16,
    right_collar: 0.16,
    head: 0.13,
    left_shoulder: 0.11,
    right_shoulder: 0.11,
    left_elbow: 0.29,
    right_elbow: 0.29,
    left_wrist: 0.25,
    right_wrist: 0.25,
    left_hand: 0.09,
    right_hand: 0.09,
};

const MIN_SAMPLES = 15;
const MAX_SAMPLES = 300;

function median(values: readonly number[]): number {
    const sorted = [...values].sort((a, b) => a - b);
    const middle = sorted.length >> 1;
    return sorted.length % 2 ? sorted[middle]! : (sorted[middle - 1]! + sorted[middle]!) / 2;
}

function oppositeJoint(joint: number): number | undefined {
    const name = JOINT_NAMES[joint]!;
    const opposite = name.startsWith('left_')
        ? name.replace('left_', 'right_')
        : name.replace('right_', 'left_');
    return opposite === name ? undefined : JOINT_INDEX[opposite as JointName];
}

/**
 * Measures the user's bones from observed joints, in any pose, improving over time.
 * An unmeasured bone falls back to its mirror, then a typical length scaled to the body.
 */
export class BoneLengthEstimator {
    private readonly samples: number[][] = Array.from({ length: JOINT_COUNT }, () => []);

    constructor(private readonly height = SEED_HEIGHT) {}

    /** Adds one frame; unobserved joints are skipped. */
    add(pos3d: Float32Array, observed: ArrayLike<number>): void {
        for (let joint = 1; joint < JOINT_COUNT; joint++) {
            const parent = JOINT_PARENTS[joint]!;
            if (!observed[joint] || !observed[parent]) continue;
            const a = joint * 3;
            const b = parent * 3;
            const bone = this.samples[joint]!;
            bone.push(
                Math.hypot(
                    pos3d[a]! - pos3d[b]!,
                    pos3d[a + 1]! - pos3d[b + 1]!,
                    pos3d[a + 2]! - pos3d[b + 2]!,
                ),
            );
            if (bone.length > MAX_SAMPLES) bone.shift();
        }
    }

    /** Which joints have enough samples. */
    measured(): boolean[] {
        return this.samples.map((bone) => bone.length >= MIN_SAMPLES);
    }

    private known(): (number | undefined)[] {
        const measured = this.measured();
        return this.samples.map((bone, joint) => (measured[joint] ? median(bone) : undefined));
    }

    /** This body's size relative to the typical one. */
    private scale(known: readonly (number | undefined)[]): number {
        const ratios = known.flatMap((length, joint) =>
            length === undefined ? [] : [length / SEED_LENGTHS[JOINT_NAMES[joint]!]],
        );
        return ratios.length > 0 ? median(ratios) : this.height / SEED_HEIGHT;
    }

    /** Bone lengths in metres, in joint order. */
    lengths(): number[] {
        const known = this.known();
        const scale = this.scale(known);
        return known.map((length, joint) => {
            if (joint === 0) return 0;
            const opposite = oppositeJoint(joint);
            const mirrored = opposite === undefined ? undefined : known[opposite];
            return length ?? mirrored ?? SEED_LENGTHS[JOINT_NAMES[joint]!] * scale;
        });
    }

    /** The body, with typical hands scaled to it. */
    skeletons(): Skeletons {
        const scale = this.scale(this.known());
        return createSkeletons(this.lengths(), DEFAULT_HAND_BONE_LENGTHS.map((length) => length * scale));
    }
}
