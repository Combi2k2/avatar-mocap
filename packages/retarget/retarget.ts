import {
    forwardKinematics,
    HAND_JOINT_COUNT,
    HAND_JOINT_PARENTS,
    IDENTITY,
    JOINT_INDEX,
    JOINT_NAMES,
    vecAt,
    type MotionFrame,
    type Skeleton,
} from '@/schema';
import { Quaternion, Vector3 } from 'three';
import { FootPose } from './foot';
import {
    prepareRig,
    REQUIRED_JOINTS,
    type RigModel,
    type PreparedRig
} from './rig';

export interface RetargetPose {
    rotations: Float32Array;            // bones x 4, relative to the parent bone
    positions: Map<number, Vector3>;    // model space: the hips, and followers
}

export interface RetargetOptions {
    footPose?: boolean; // lay feet that are down flat; on unless false
}

const DROP_SECONDS = 0.15; // how fast the body settles down onto a lower joint

/**
 * Applies a user's motion to a character. Each bone gets the same world turn from a T-pose as
 * the user's joint, so the character keeps its own proportions and only rotations change.
 * Rest poses and bone axes need no setup, because they're measured from the rig.
 */
export class Retargeter {
    private readonly rig: PreparedRig;
    private readonly toModel: Quaternion;   // canonical space to the model's
    private readonly world: Quaternion[];   // each bone's world rotation this frame
    private readonly places: Vector3[];     // each bone's position this frame
    private readonly footPoses: FootPose[]; // left, right
    private origin: Vector3 | null = null;  // the user's root at the start, or after recentre
    private lift = 0;                       // how far the hips are raised to keep feet above the floor
    private lastT = -Infinity;

    constructor(
        rig: RigModel,
        private readonly skeleton: Skeleton, // the user's body
        private readonly options: RetargetOptions = {},
    ) {
        this.rig = prepareRig(rig, skeleton);
        this.toModel = this.rig.facing.clone().invert();
        this.world = rig.bones.map(() => new Quaternion());
        this.places = rig.bones.map(() => new Vector3());
        this.footPoses = this.rig.sides.map(() => new FootPose());
    }

    /** The turn that makes the model face +Z, for placing it in a scene. */
    get facing(): Quaternion {
        return this.rig.facing.clone();
    }

    /** Makes the user's current position the character's starting spot. */
    recentre(): void {
        this.origin = null;
    }

    private rootMotion(frame: MotionFrame): Vector3 {
        const root = new Vector3().fromArray(frame.body.rootPos);
        this.origin ??= root.clone();
        return root
            .sub(this.origin)
            .multiplyScalar(this.rig.legLength / this.rig.userLegLength)
            .applyQuaternion(this.toModel);
    }

    /** Walks the bones, turning any with a target and carrying the rest along. */
    private pose(targets: readonly (Quaternion | null)[], rootPos: Vector3): void {
        const { order, bones, restLocalRotations, restLocalOffsets, restPositions, restRotations, followers, pelvis } =
            this.rig;
        for (const bone of order) {
            const { parent } = bones[bone]!;
            const parentRotation = parent < 0 ? new Quaternion() : this.world[parent]!;
            const parentPlace = parent < 0 ? new Vector3() : this.places[parent]!;
            this.world[bone]!.copy(targets[bone] ?? parentRotation.clone().multiply(restLocalRotations[bone]!));

            const carrier = followers.get(bone);
            if (bone === pelvis) {
                this.places[bone]!.copy(rootPos);
            } else if (carrier !== undefined) {
                const offset = restPositions[bone]!
                    .clone()
                    .sub(restPositions[carrier]!)
                    .applyQuaternion(restRotations[carrier]!.clone().invert())
                    .applyQuaternion(this.world[carrier]!);
                this.places[bone]!.copy(this.places[carrier]!).add(offset);
            } else {
                this.places[bone]!.copy(restLocalOffsets[bone]!).applyQuaternion(parentRotation).add(parentPlace);
            }
        }
    }

    /**
     * With the whole body seen, stands the character on its lowest joint (a foot, the hips, a hand).
     * Otherwise the lowest point is only a guess, so the height correction is held and the body stays
     * where the camera sees it. Then lays feet that are down flat.
     */
    private poseFeet(frame: MotionFrame, dt: number, user: ArrayLike<number>, targets: (Quaternion | null)[], rootPos: Vector3): void {
        const { joints, sides, floor, legLength, tPose } = this.rig;
        const wholeBody = REQUIRED_JOINTS.every((joint) => joint === 'head' || frame.body.srcs[JOINT_INDEX[joint]] === 'observed');
        if (wholeBody) {
            const bodyBones = Object.values(joints).filter((bone): bone is number => bone !== undefined);
            const wanted = floor - Math.min(...bodyBones.map((bone) => this.places[bone]!.y));
            if (wanted >= this.lift || dt <= 0) this.lift = wanted;
            else this.lift += (wanted - this.lift) * (1 - Math.exp(-dt / DROP_SECONDS));
        }
        rootPos.y += this.lift;
        const seen = sides.map(({ joint }) => frame.body.srcs[joint] === 'observed');
        if (this.options.footPose !== false) {
            sides.forEach(({ ankle, joint }, side) => {
                const height = seen[side] ? (this.places[ankle]!.y + this.lift - floor) / legLength : null;
                const turned = this.footPoses[side]!.update(frame.t, new Quaternion().fromArray(user, joint * 4), height);
                targets[ankle] = this.toModel.clone().multiply(turned).multiply(tPose[ankle]!);
            });
        }
        this.pose(targets, rootPos);
    }

    /** Fingers turn like body bones, from the user's wrist down each finger. */
    private poseHands(frame: MotionFrame, user: ArrayLike<number>, targets: (Quaternion | null)[]): void {
        const { fingers, tPose } = this.rig;
        if (fingers.length === 0) return;
        const world: Record<'left' | 'right', Quaternion[] | null> = { left: null, right: null };
        for (const side of ['left', 'right'] as const) {
            const hand = side === 'left' ? frame.leftHand : frame.rightHand;
            if (!hand) continue;
            const wrist = new Quaternion().fromArray(user, JOINT_INDEX[`${side}_wrist`] * 4);
            const chain: Quaternion[] = [];
            for (let joint = 0; joint < HAND_JOINT_COUNT; joint++) {
                const parent = HAND_JOINT_PARENTS[joint]!;
                chain.push((parent < 0 ? wrist : chain[parent]!).clone().multiply(new Quaternion().fromArray(hand.localRots, joint * 4)));
            }
            world[side] = chain;
        }
        for (const { bone, side, joint } of fingers) {
            const chain = world[side];
            if (!chain) continue;
            targets[bone] = this.toModel.clone().multiply(chain[joint]!).multiply(tPose[bone]!);
        }
    }

    apply(frame: MotionFrame): RetargetPose {
        const { bones, joints, tPose, restPositions, pelvis, followers } = this.rig;
        const dt = this.lastT === -Infinity ? 0 : frame.t - this.lastT;
        this.lastT = frame.t;

        const { body } = frame;
        const user = forwardKinematics(this.skeleton, body.localRots, { pos: vecAt(body.rootPos, 0), rot: IDENTITY }).rotations;
        const targets: (Quaternion | null)[] = bones.map(() => null);
        JOINT_NAMES.forEach((name, joint) => {
            const bone = joints[name];
            if (bone !== undefined) targets[bone] = this.toModel.clone().multiply(new Quaternion().fromArray(user, joint * 4)).multiply(tPose[bone]!);
        });

        const rootPos = restPositions[pelvis]!.clone().add(this.rootMotion(frame));
        this.pose(targets, rootPos);
        this.poseHands(frame, user, targets);
        this.poseFeet(frame, dt, user, targets, rootPos);

        const rotations = new Float32Array(bones.length * 4);
        bones.forEach(({ parent }, bone) => {
            const parentRotation = parent < 0 ? new Quaternion() : this.world[parent]!;
            parentRotation.clone().invert().multiply(this.world[bone]!).toArray(rotations, bone * 4);
        });
        const positions = new Map([[pelvis, rootPos]]);
        for (const bone of followers.keys()) positions.set(bone, this.places[bone]!.clone());
        return { rotations, positions };
    }
}
