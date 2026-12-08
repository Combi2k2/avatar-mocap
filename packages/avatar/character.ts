import { BLENDSHAPE_NAMES, type JointName } from '@/schema';
import { REQUIRED_JOINTS, type RigModel, type FingerMap, type RetargetPose } from '@/retarget';
import type { FaceModel } from '@/face';
import { linkMorphs, morphWeight, type MorphLink } from './morphs';
import { type Box3, Matrix4, Mesh, Object3D, Quaternion, Vector3, type Bone, type SkinnedMesh } from 'three';
import { mapBones, mapFingers, parseBoneName } from './bones';
import { guessJoints } from './structure';
import { FaceCards } from './cards';
import { buildFace, headBox } from './face';

const isBone = (object: Object3D): object is Bone => (object as Bone).isBone === true;

function nearestBone(bone: Bone, index: ReadonlyMap<Object3D, number>): number {
    for (let parent = bone.parent; parent; parent = parent.parent) {
        const found = index.get(parent);
        if (found !== undefined) return found;
    }
    return -1;
}

export type Joints = Partial<Record<JointName, number>>;

/** A named expression that moves several morphs at once, as VRM files define them. */
export interface Expression {
    name: string;
    binds: { mesh: Mesh; index: number; weight: number }[];
}

const JAW_BONE = /^(jaw|jawroot|lowerjaw|jaw01)$/;
const EYE_BONE = /^(eye|eyeball|faceeye|facialeye)$/; // the side is read separately
const JAW_OPEN = (24 * Math.PI) / 180;
const EYE_YAW = (25 * Math.PI) / 180;
const EYE_PITCH = (20 * Math.PI) / 180;
const shape = (name: string) => BLENDSHAPE_NAMES.indexOf(name as never);

/** A bone mapping to save and restore for one character. */
export interface BoneMapping {
    joints: Joints;
    fingers?: { left?: FingerMap; right?: FingerMap };
}

/** Name matches win. The shape guess only fills what names left out, with bones not yet used. */
export function mergeGuess(byName: Joints, guessed: Joints): { joints: Joints; guessed: JointName[] } {
    const joints: Joints = { ...byName };
    const used = new Set(Object.values(byName));
    const filled: JointName[] = [];
    for (const [joint, bone] of Object.entries(guessed) as [JointName, number][]) {
        if (joints[joint] !== undefined || used.has(bone)) continue;
        joints[joint] = bone;
        used.add(bone);
        filled.push(joint);
    }
    return { joints, guessed: filled };
}

/** A loaded model and the bones that drive it. */
export class Character {
    private currentRig: RigModel;
    /** Joints found from the skeleton's shape rather than bone names. */
    guessed: JointName[] = [];
    /** True once the user has set the mapping by hand. */
    manual = false;
    private readonly bones: Bone[] = [];
    /** Any fixed turn between a bone's parent object and the bone above it, such as an armature. */
    private readonly bridges: Quaternion[];
    private readonly headRest: Matrix4 | null;
    private readonly rest: { quaternion: Quaternion; position: Vector3 }[];
    private morphMeshes: Mesh[] = [];
    private faceLinks: MorphLink[] = [];
    private expressions: { expression: Expression; link: MorphLink }[] = [];
    private readonly cards: FaceCards;
    private props: Object3D[] = [];
    /** Each bone's rest rotation in model space, to turn face bones about the model's own axes. */
    private readonly restWorld: Quaternion[];
    private readonly faceBones: { jaw?: number; leftEye?: number; rightEye?: number } = {};
    /** Model space to canonical space, from the retargeter. It turns the jaw and eyes the right way. */
    facing = new Quaternion();
    /** True once this model's face morphs came from a taught face, not from its file. */
    generatedFace = false;

    constructor(readonly model: Object3D) {
        model.updateWorldMatrix(true, true);
        model.traverse((object) => {
            if (isBone(object)) this.bones.push(object);
        });

        const toModel = new Matrix4().copy(model.matrixWorld).invert();
        const pose = (object: Object3D) => {
            const position = new Vector3();
            const rotation = new Quaternion();
            new Matrix4().multiplyMatrices(toModel, object.matrixWorld).decompose(position, rotation, new Vector3());
            return { position, rotation };
        };

        const index = new Map<Object3D, number>(this.bones.map((bone, i) => [bone, i]));
        const parents = this.bones.map((bone) => nearestBone(bone, index));
        const poses = this.bones.map(pose);
        this.bridges = this.bones.map((bone, i) => {
            const above = parents[i]! < 0 ? new Quaternion() : poses[parents[i]!]!.rotation.clone();
            return above.invert().multiply(pose(bone.parent ?? model).rotation);
        });

        const names = this.bones.map(({ name }) => name);
        const bones = this.bones.map(({ name }, i) => ({
            name,
            parent: parents[i]!,
            position: poses[i]!.position.toArray(),
            rotation: poses[i]!.rotation.toArray(),
        }));
        let joints = mapBones(names);
        if (REQUIRED_JOINTS.some((joint) => joints[joint] === undefined)) {
            const merged = mergeGuess(joints, guessJoints(bones));
            joints = merged.joints;
            this.guessed = merged.guessed;
        }
        const fingers = mapFingers(names);
        this.currentRig = { bones, joints, fingers };
        this.rest = this.bones.map(({ quaternion, position }) => ({ quaternion: quaternion.clone(), position: position.clone() }));
        const head = this.rig.joints.head;
        this.headRest = head === undefined ? null : toModel.clone().multiply(this.bones[head]!.matrixWorld);
        this.restWorld = this.bones.map((bone) => {
            const world = new Matrix4().copy(toModel).multiply(bone.matrixWorld);
            return new Quaternion().setFromRotationMatrix(new Matrix4().extractRotation(world));
        });
        this.bones.forEach((bone, i) => {
            const { side, word } = parseBoneName(bone.name);
            if (this.faceBones.jaw === undefined && JAW_BONE.test(word)) this.faceBones.jaw = i;
            if (side && EYE_BONE.test(word)) this.faceBones[`${side}Eye`] ??= i;
        });
        this.cards = new FaceCards(model);
        this.findMorphs();
        this.hideProps();
    }

    get rig(): RigModel {
        return this.currentRig;
    }

    /** The model's bones, in rig order. */
    get boneObjects(): readonly Bone[] {
        return this.bones;
    }

    /** Every mesh with morph targets, generated face included. */
    get morphObjects(): readonly Mesh[] {
        return this.morphMeshes;
    }

    /** Bone names in rig order, for a mapping screen. */
    get boneNames(): string[] {
        return this.bones.map(({ name }) => name);
    }

    /** Identifies this skeleton, so a saved mapping is only reused on the same one. */
    get skeletonKey(): string {
        let hash = 5381;
        for (const char of this.boneNames.join('|')) hash = ((hash * 33) ^ char.charCodeAt(0)) >>> 0;
        return `${this.bones.length}-${hash.toString(36)}`;
    }

    get mapping(): BoneMapping {
        return { joints: { ...this.rig.joints }, ...(this.rig.fingers && { fingers: this.rig.fingers }) };
    }

    /** Replaces the bone mapping, for example from the mapping screen or a saved one. */
    remap(mapping: BoneMapping): void {
        const valid = (bone: unknown): bone is number => Number.isInteger(bone) && (bone as number) >= 0 && (bone as number) < this.bones.length;
        const joints = Object.fromEntries(Object.entries(mapping.joints).filter(([, bone]) => valid(bone))) as Joints;
        const fingers = mapping.fingers ?? this.rig.fingers;
        this.currentRig = { bones: this.rig.bones, joints, ...(fingers && { fingers }) };
        this.guessed = [];
        this.manual = true;
        this.hideProps();
    }

    /** Hides meshes rigged mostly to bones outside the body's skeleton, such as weapons and pets. */
    private hideProps(): void {
        this.props.forEach((prop) => (prop.visible = true));
        this.props = [];
        const joints = Object.values(this.rig.joints).map((bone) => this.bones[bone]!);
        if (joints.length < 2) return;
        // The body's root: the lowest bone above every matched joint.
        const contains = (above: Object3D, bone: Object3D | null): boolean => !!bone && (bone === above || contains(above, bone.parent));
        let root: Object3D | null = joints[0]!;
        while (root && !joints.every((bone) => contains(root!, bone))) root = root.parent;
        if (!root) return;
        const body = new Set<Object3D>();
        root.traverse((object) => body.add(object));

        this.model.traverse((object) => {
            const mesh = object as SkinnedMesh;
            if (!mesh.isSkinnedMesh) return;
            const { geometry, skeleton } = mesh;
            const indices = geometry.getAttribute('skinIndex');
            const weights = geometry.getAttribute('skinWeight');
            // Meshes can share one vertex buffer, so only count the vertices this one draws.
            const used = geometry.index ? new Set(geometry.index.array) : Array.from({ length: indices.count }, (_, i) => i);
            let inside = 0, total = 0;
            for (const vertex of used) {
                for (let i = 0; i < 4; i++) {
                    const weight = weights.getComponent(vertex, i);
                    total += weight;
                    if (body.has(skeleton.bones[indices.getComponent(vertex, i)]!)) inside += weight;
                }
            }
            if (total > 0 && inside < total / 2) {
                mesh.visible = false;
                this.props.push(mesh);
            }
        });
    }

    private findMorphs(): void {
        this.morphMeshes = [];
        const names = new Set<string>();
        this.model.traverse((object) => {
            const mesh = object as Mesh;
            if (!mesh.isMesh || !mesh.morphTargetDictionary) return;
            this.morphMeshes.push(mesh);
            Object.keys(mesh.morphTargetDictionary).forEach((name) => names.add(name));
        });
        this.faceLinks = linkMorphs([...names]);
    }

    /** How many of the model's morphs, expressions and painted moods we can drive. */
    get faceMorphs(): number {
        return this.faceLinks.length + this.expressions.length + this.cards.moods;
    }

    /** Face bones found, used where morphs don't cover the jaw or eyes. */
    get faceBoneNames(): string[] {
        return Object.entries(this.faceBones).map(([part, bone]) => `${part}: ${this.bones[bone!]!.name}`);
    }

    /** Adds expressions, such as a VRM's, to drive alongside plain morphs. */
    setExpressions(expressions: Expression[]): void {
        this.expressions = [];
        for (const expression of expressions) {
            const [link] = linkMorphs([expression.name]);
            if (link && expression.binds.length) this.expressions.push({ expression, link });
        }
    }

    /** True if any morph or expression we drive uses this blendshape. */
    private drives(blendshape: number): boolean {
        const uses = ({ recipe }: MorphLink) => recipe.some(([s]) => s === blendshape);
        return this.faceLinks.some(uses) || this.expressions.some(({ link }) => uses(link));
    }

    /** Turns a bone by a rotation given in canonical space, on top of its rest pose. */
    private turnBone(bone: number, canonical: Quaternion): void {
        const model = this.facing.clone().invert().multiply(canonical).multiply(this.facing);
        const W = this.restWorld[bone]!;
        const local = W.clone().invert().multiply(model).multiply(W);
        this.bones[bone]!.quaternion.copy(this.rest[bone]!.quaternion).multiply(local);
    }

    /**
     * How far a joint hangs below the hips in the current pose, in model units and in the frame the
     * character faces (negative when it is above them), or null if the model has no such bone.
     */
    jointDrop(joint: JointName): number | null {
        const { pelvis, [joint]: bone } = this.rig.joints;
        if (pelvis === undefined || bone === undefined) return null;
        this.model.updateWorldMatrix(true, true);
        const toHolder = new Matrix4().copy(this.model.parent?.matrixWorld ?? new Matrix4()).invert();
        const up = (index: number) => this.bones[index]!.getWorldPosition(new Vector3()).applyMatrix4(toHolder).applyQuaternion(this.facing).y;
        return up(pelvis) - up(bone);
    }

    /** True when there's a head to turn, even if the body can't be driven. */
    get hasHead(): boolean {
        return this.rig.joints.head !== undefined;
    }

    /** For a head-only model: turns the head to a canonical world rotation. */
    applyHead(rotation: Quaternion): void {
        const head = this.rig.joints.head;
        if (head === undefined) return;
        this.turnBone(head, rotation);
        this.model.updateWorldMatrix(true, true);
    }

    private faceFromHead(facing: Quaternion): Matrix4 | null {
        return this.headRest && new Matrix4().makeRotationFromQuaternion(facing).multiply(this.headRest);
    }

    /** Puts every bone back as it was loaded, ready to photograph the face. */
    restPose(): void {
        this.bones.forEach((bone, i) => {
            bone.quaternion.copy(this.rest[i]!.quaternion);
            bone.position.copy(this.rest[i]!.position);
        });
        this.model.updateWorldMatrix(true, true);
    }

    /** The head's box in face space, or null if nothing follows the head. */
    headBox(facing: Quaternion): Box3 | null {
        const head = this.rig.joints.head;
        const faceFromHead = this.faceFromHead(facing);
        return head === undefined || !faceFromHead ? null : headBox(this.model, this.bones[head]!, faceFromHead);
    }

    /** Makes morphs from a taught face. Returns false if nothing follows the head. */
    buildFace(model: FaceModel, facing: Quaternion, found?: ArrayLike<number>): boolean {
        const head = this.rig.joints.head;
        const faceFromHead = this.faceFromHead(facing);
        if (head === undefined || !faceFromHead) return false;
        if (!buildFace(this.model, this.bones[head]!, faceFromHead, model, found)) return false;
        this.generatedFace = true;
        this.findMorphs();
        return true;
    }

    /** Sets the face from 52 blendshape scores: morphs, painted cards, then jaw and eye bones. Call after `apply`. */
    applyFace(scores: ArrayLike<number>): void {
        for (const link of this.faceLinks) {
            const weight = morphWeight(link, scores);
            for (const mesh of this.morphMeshes) {
                const target = mesh.morphTargetDictionary![link.morph];
                if (target !== undefined) mesh.morphTargetInfluences![target] = weight;
            }
        }
        if (this.expressions.length) {
            const reset = new Set<string>();
            for (const { expression, link } of this.expressions) {
                const weight = morphWeight(link, scores);
                for (const { mesh, index, weight: bind } of expression.binds) {
                    const influences = mesh.morphTargetInfluences;
                    if (!influences || index >= influences.length) continue;
                    const key = `${mesh.uuid}:${index}`;
                    if (!reset.has(key)) {
                        influences[index] = 0;
                        reset.add(key);
                    }
                    influences[index] = Math.min(1, influences[index]! + weight * bind);
                }
            }
        }
        this.cards.apply(scores);
        this.applyFaceBones(scores);
    }

    private applyFaceBones(scores: ArrayLike<number>): void {
        const { jaw, leftEye, rightEye } = this.faceBones;
        const at = (name: string) => scores[shape(name)] ?? 0;
        if (jaw !== undefined && !this.drives(shape('jawOpen'))) {
            this.turnBone(jaw, new Quaternion().setFromAxisAngle(new Vector3(1, 0, 0), at('jawOpen') * JAW_OPEN));
        }
        const eyes = [[leftEye, 'Left', 1], [rightEye, 'Right', -1]] as const;
        if (eyes.some(([bone]) => bone !== undefined) && !this.drives(shape('eyeLookOutLeft'))) {
            for (const [bone, side, outward] of eyes) {
                if (bone === undefined) continue;
                // +X is the character's left, so looking left turns about +Y.
                const out = at(`eyeLookOut${side}`) - at(`eyeLookIn${side}`);
                const up = at(`eyeLookUp${side}`) - at(`eyeLookDown${side}`);
                const yaw = new Quaternion().setFromAxisAngle(new Vector3(0, 1, 0), out * outward * EYE_YAW);
                const pitch = new Quaternion().setFromAxisAngle(new Vector3(1, 0, 0), -up * EYE_PITCH);
                this.turnBone(bone, yaw.multiply(pitch));
            }
        }
        this.model.updateWorldMatrix(true, true);
    }

    /** How many finger bones are mapped, over both hands. */
    get fingerBones(): number {
        const { fingers } = this.rig;
        return Object.keys(fingers?.left ?? {}).length + Object.keys(fingers?.right ?? {}).length;
    }

    get summary(): string {
        const mapped = Object.keys(this.rig.joints).length;
        const how = this.manual ? ' (set by hand)' : this.guessed.length ? ` (${this.guessed.length} guessed from shape)` : '';
        const bones = Object.keys(this.faceBones);
        const morphs = this.faceMorphs - this.cards.moods;
        const painted = this.cards.moods ? `${morphs ? `${morphs} face morphs + ` : ''}${this.cards.moods} painted moods` : `${morphs} face morphs`;
        const face = (this.generatedFace ? 'generated face' : painted) + (bones.length ? ` + ${bones.join('/')} bones` : '');
        const fingers = this.fingerBones ? `, ${this.fingerBones} finger bones` : ', no fingers';
        const props = this.props.length ? `, ${this.props.length} props hidden` : '';
        return `${this.bones.length} bones, ${mapped} of 24 joints matched${how}${fingers}, ${face}${props}`;
    }

    apply({ rotations, positions }: RetargetPose): void {
        this.bones.forEach((bone, i) => {
            const local = new Quaternion().fromArray(rotations, i * 4);
            bone.quaternion.copy(this.bridges[i]!.clone().invert().multiply(local));
        });
        this.model.updateWorldMatrix(true, false);
        for (const [i, position] of positions) {
            const bone = this.bones[i]!;
            const parent = bone.parent ?? this.model;
            parent.updateWorldMatrix(true, false);
            bone.position.copy(parent.worldToLocal(this.model.localToWorld(position.clone())));
        }
    }
}
