// A loaded model: its bones, matched to our joints, and its face.
import { mapBones, mapFaceBones, mapFingers } from './bones';
import { FaceCards } from './cards';
import { linkMorphs, morphWeight, type MorphLink } from './morphs';
import { guessJoints } from './structure';
import { REQUIRED_JOINTS, type RetargetPose, type RigModel } from '@/retarget';
import { BLENDSHAPE_NAMES, type BlendshapeName, type JointName } from '@/schema';
import { Quaternion, Vector3, type Bone, type Mesh, type Object3D, type SkinnedMesh } from 'three';

/** A named face that moves several morphs at once. */
export interface Expression {
    name: string;
    binds: { mesh: Mesh; index: number; weight: number }[];
}

/** Which bone each joint and finger drives. */
export type BoneMapping = Pick<RigModel, 'joints' | 'fingers'>;

const DEG = Math.PI / 180;
const JAW_OPEN  = 24 * DEG; // how far face bones turn at a score of 1
const EYE_YAW   = 25 * DEG;
const EYE_PITCH = 20 * DEG;
const X = new Vector3(1, 0, 0);
const Y = new Vector3(0, 1, 0);

const shapeOf = (name: BlendshapeName) => BLENDSHAPE_NAMES.indexOf(name);

/** Some rigs hang face and hair bones beside the head; those above it turn with it. */
function attachBesideHead(model: Object3D): void {
    const bones: Bone[] = [];
    model.traverse((object) => (object as Bone).isBone && bones.push(object as Bone));
    const head = bones[mapBones(bones.map(({ name }) => name)).head ?? -1];
    if (!head) return;
    const y = (object: Object3D) => object.getWorldPosition(new Vector3()).y;
    for (const bone of [...head.parent!.children]) {
        if (bone !== head && (bone as Bone).isBone && y(bone) > y(head)) head.attach(bone);
    }
}

export class Character {
    readonly bones: Bone[] = [];        // in rig order
    rig: RigModel;
    guessed: JointName[] = [];          // joints found by shape, not name
    manual = false;                     // the user set the mapping
    facing = new Quaternion();          // model space to ours, from the retargeter

    private readonly bridges: Quaternion[]; // from the bone above's frame to the parent object's
    private readonly restLocal: Quaternion[];
    private readonly restModel: Quaternion[];

    private readonly faceBones: ReturnType<typeof mapFaceBones>;
    private readonly links: { link: MorphLink; binds: Expression['binds'] }[];   // morphs and expressions, each moved by its mood
    private readonly cards: FaceCards;
    private readonly turnsJaw: boolean;                                         // no morph opens the mouth
    private readonly turnsEyes: boolean;                                        // nor turns the eyes
    private props: Object3D[] = [];     // hidden meshes

    constructor(readonly model: Object3D, expressions: readonly Expression[] = []) {
        model.updateWorldMatrix(true, true);
        attachBesideHead(model);
        const morphMeshes: Mesh[] = [];
        model.traverse((object) => {
            if ((object as Bone).isBone) this.bones.push(object as Bone);
            if ((object as Mesh).isMesh && (object as Mesh).morphTargetDictionary) morphMeshes.push(object as Mesh);
        });

        // Rest pose, in model space.
        const toModel = model.matrixWorld.clone().invert();
        const restOf = (object: Object3D) => {
            const pos = new Vector3();
            const rot = new Quaternion();
            toModel.clone().multiply(object.matrixWorld).decompose(pos, rot, new Vector3());
            return { pos, rot };
        };
        const rests = this.bones.map(restOf);
        this.restModel = rests.map(({ rot }) => rot);
        this.restLocal = this.bones.map(({ quaternion }) => quaternion.clone());

        // Rig.
        const index = new Map<Object3D, number>(this.bones.map((bone, i) => [bone, i]));
        const parents = this.bones.map((bone) => {
            let above = bone.parent;
            while (above && !index.has(above)) above = above.parent;
            return above ? index.get(above)! : -1;
        });
        this.bridges = this.bones.map((bone, i) =>
            restOf(bone.parent ?? model).rot.invert().multiply(this.restModel[parents[i]!] ?? new Quaternion()));
        const bones = this.bones.map(({ name }, i) => ({
            name,
            parent: parents[i]!,
            position: rests[i]!.pos.toArray(),
            rotation: rests[i]!.rot.toArray(),
        }));
        const names = this.boneNames;
        const joints = mapBones(names);
        if (REQUIRED_JOINTS.some((joint) => joints[joint] === undefined)) {
            const used = new Set(Object.values(joints));
            for (const [joint, bone] of Object.entries(guessJoints(bones)) as [JointName, number][]) {
                if (joints[joint] !== undefined || used.has(bone)) continue;
                joints[joint] = bone;
                used.add(bone);
                this.guessed.push(joint);
            }
        }
        this.rig = { bones, joints, fingers: mapFingers(names) };

        // Face: morphs named for a mood, and expressions, which move several morphs.
        const morphs = linkMorphs([...new Set(morphMeshes.flatMap((mesh) => Object.keys(mesh.morphTargetDictionary!)))]).map((link) => ({
            link,
            binds: morphMeshes.flatMap((mesh) => {
                const index = mesh.morphTargetDictionary![link.morph];
                return index === undefined ? [] : [{ mesh, index, weight: 1 }];
            }),
        }));
        const named = expressions.flatMap(({ name, binds }) => {
            const [link] = linkMorphs([name]);
            const valid = binds.filter(({ mesh, index }) => index < (mesh.morphTargetInfluences?.length ?? 0));
            return link && valid.length ? [{ link, binds: valid }] : [];
        });
        this.links = [...morphs, ...named];
        this.cards = new FaceCards(model);
        this.faceBones = mapFaceBones(names);
        const moved = (name: BlendshapeName) => this.links.some(({ link }) => link.recipe.some(([shape]) => shape === shapeOf(name)));
        this.turnsJaw = !moved('jawOpen');
        this.turnsEyes = !moved('eyeLookOutLeft') && !this.cards.paintsEyes;
        this.hideProps();
    }

    // ---- What it is

    get boneNames(): string[] {
        return this.bones.map(({ name }) => name);
    }

    get hasHead(): boolean {
        return this.rig.joints.head !== undefined;
    }

    get eyes(): { left: Bone | undefined; right: Bone | undefined } {
        const { leftEye, rightEye } = this.faceBones;
        return { left: this.bones[leftEye ?? -1], right: this.bones[rightEye ?? -1] };
    }

    /** Identifies the skeleton, for saving its mapping. */
    get skeletonKey(): string {
        let hash = 5381;
        for (const char of this.boneNames.join('|')) hash = ((hash * 33) ^ char.charCodeAt(0)) >>> 0;
        return `${this.bones.length}-${hash.toString(36)}`;
    }

    get summary(): string {
        const { joints, fingers } = this.rig;
        const matched = Object.keys(joints).length;
        const how = this.manual ? ' (set by hand)' : this.guessed.length ? ` (${this.guessed.length} guessed from shape)` : '';
        const digits = Object.keys({ ...fingers?.left }).length + Object.keys({ ...fingers?.right }).length;
        const morphs = this.links.length;
        const { moods } = this.cards;
        const faceBones = Object.keys(this.faceBones);
        const face = [
            (morphs || !moods) && `${morphs} face morphs`,
            moods && `${moods} painted moods`,
            faceBones.length && `${faceBones.join('/')} bones`,
        ];
        return [
            `${this.bones.length} bones`,
            `${matched} of 24 joints matched${how}`,
            digits ? `${digits} finger bones` : 'no fingers',
            face.filter(Boolean).join(' + '),
            this.props.length && `${this.props.length} props hidden`,
        ].filter(Boolean).join(', ');
    }

    // ---- Setting it up

    /** Replaces the bone mapping. */
    remap({ joints, fingers = this.rig.fingers }: BoneMapping): void {
        const valid = Object.entries(joints).filter(([, bone]) => this.bones[bone]);
        this.rig = { bones: this.rig.bones, joints: Object.fromEntries(valid), ...(fingers && { fingers }) };
        this.guessed = [];
        this.manual = true;
        this.hideProps();
    }

    /** Hides meshes that mostly follow bones outside the body: weapons, pets. */
    private hideProps(): void {
        for (const prop of this.props) prop.visible = true;
        this.props = [];

        // The body is everything below the lowest object above every joint.
        const joints = Object.values(this.rig.joints).map((bone) => this.bones[bone]!);
        if (joints.length < 2) return;
        const isUnder = (object: Object3D | null, root: Object3D): boolean => !!object && (object === root || isUnder(object.parent, root));
        let root: Object3D | null = joints[0]!;
        while (root && !joints.every((joint) => isUnder(joint, root!))) root = root.parent;
        if (!root) return;
        const body = new Set<Object3D>();
        root.traverse((object) => body.add(object));

        this.model.traverse((object) => {
            const mesh = object as SkinnedMesh;
            if (!mesh.isSkinnedMesh) return;
            const { index, attributes: { skinIndex, skinWeight } } = mesh.geometry;
            const vertices = index ? new Set(index.array) : Array.from({ length: skinIndex!.count }).keys(); // meshes may share vertices
            let inside = 0;
            let total = 0;
            for (const vertex of vertices) {
                for (let i = 0; i < 4; i++) {
                    const weight = skinWeight!.getComponent(vertex, i);
                    total += weight;
                    if (body.has(mesh.skeleton.bones[skinIndex!.getComponent(vertex, i)]!)) inside += weight;
                }
            }
            if (inside < total / 2) {
                mesh.visible = false;
                this.props.push(mesh);
            }
        });
    }

    // ---- Moving it

    /** Poses the body. */
    apply({ rotations, positions }: RetargetPose): void {
        this.bones.forEach((bone, i) => bone.quaternion.fromArray(rotations, i * 4).premultiply(this.bridges[i]!));
        this.model.updateWorldMatrix(true, false);
        for (const [i, position] of positions) {
            const bone = this.bones[i]!;
            const parent = bone.parent ?? this.model;
            parent.updateWorldMatrix(true, false);
            bone.position.copy(parent.worldToLocal(this.model.localToWorld(position.clone())));
        }
    }

    /** Turns only the head, for a model whose body can't be driven. */
    applyHead(rotation: Quaternion): void {
        const { head } = this.rig.joints;
        if (head === undefined) return;
        this.turnBone(head, rotation);
        this.model.updateWorldMatrix(true, true);
    }

    /** Sets the face from blendshape scores. Call after `apply`. */
    applyFace(scores: ArrayLike<number>): void {
        // Moods add up where they share a morph.
        for (const { binds } of this.links) {
            for (const { mesh, index } of binds) mesh.morphTargetInfluences![index] = 0;
        }
        for (const { link, binds } of this.links) {
            const strength = morphWeight(link, scores);
            for (const { mesh, index, weight } of binds) {
                const influences = mesh.morphTargetInfluences!;
                influences[index] = Math.min(1, influences[index]! + strength * weight);
            }
        }

        this.cards.apply(scores);
        this.applyFaceBones(scores);
    }

    /** Jaw and eye bones, where no morph does their job. */
    private applyFaceBones(scores: ArrayLike<number>): void {
        const { jaw, leftEye, rightEye } = this.faceBones;
        const score = (name: BlendshapeName) => scores[shapeOf(name)] ?? 0;
        if (jaw !== undefined && this.turnsJaw) {
            this.turnBone(jaw, new Quaternion().setFromAxisAngle(X, score('jawOpen') * JAW_OPEN));
        }
        if (this.turnsEyes) {
            for (const [bone, side, sign] of [[leftEye, 'Left', 1], [rightEye, 'Right', -1]] as const) {
                if (bone === undefined) continue;
                const out = score(`eyeLookOut${side}`) - score(`eyeLookIn${side}`);
                const up  = score(`eyeLookUp${side}`) - score(`eyeLookDown${side}`);
                const yaw   = new Quaternion().setFromAxisAngle(Y, sign * out * EYE_YAW);
                const pitch = new Quaternion().setFromAxisAngle(X, -up * EYE_PITCH);
                this.turnBone(bone, yaw.multiply(pitch));
            }
        }
        this.model.updateWorldMatrix(true, true);
    }

    /** Turns a bone from its rest pose by a rotation in our space. */
    private turnBone(bone: number, turn: Quaternion): void {
        const toOurs = this.facing.clone().multiply(this.restModel[bone]!);
        const local = toOurs.clone().invert().multiply(turn).multiply(toOurs);
        this.bones[bone]!.quaternion.copy(this.restLocal[bone]!).multiply(local);
    }
}
