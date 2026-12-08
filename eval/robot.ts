// The app's robot, built in Node from its file without a GLTF loader: only its bones matter here.
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { Bone, Box3, Group, Matrix4, Object3D, type Quaternion, Vector3 } from 'three';
import { Character, type CharacterSize } from '@/avatar';

interface Node {
    name?: string;
    children?: number[];
    translation?: number[];
    rotation?: number[];
    scale?: number[];
    mesh?: number;
}

interface Gltf {
    nodes: Node[];
    skins: { joints: number[] }[];
    scenes: { nodes: number[] }[];
    meshes: { primitives: { attributes: { POSITION: number } }[] }[];
    accessors: { min?: number[]; max?: number[] }[];
}

function build() {
    const file = readFileSync(join(import.meta.dirname, '../apps/web/public/characters/robot.glb'));
    const json = JSON.parse(file.subarray(20, 20 + file.readUInt32LE(12)).toString()) as Gltf;
    const joints = new Set(json.skins.flatMap((skin) => skin.joints));
    const objects = json.nodes.map((node, i) => {
        const object = joints.has(i) ? new Bone() : new Object3D();
        object.name = node.name ?? '';
        if (node.translation) object.position.fromArray(node.translation);
        if (node.rotation) object.quaternion.fromArray(node.rotation);
        if (node.scale) object.scale.fromArray(node.scale);
        return object;
    });
    json.nodes.forEach((node, i) => node.children?.forEach((child) => objects[i]!.add(objects[child]!)));
    const root = new Group();
    for (const node of json.scenes[0]!.nodes) root.add(objects[node]!);
    return { json, objects, root };
}

export function loadRobot(): Character {
    return new Character(build().root);
}

/**
 * The robot's height and hip height at rest, as `AvatarView.showAll` measures them: the box of the
 * model turned by `facing`, and the hips bone's height above the box's floor. Node has no meshes,
 * so the box comes from each mesh primitive's POSITION accessor bounds (min and max, which glTF
 * requires), carried by its node's world matrix. A rotated node's box is the box of the corners of
 * its bounds, which is never smaller than the exact one; the robot's parts are almost all turned
 * by quarter turns, where it is the same.
 */
export function robotSize(facing: Quaternion): CharacterSize {
    const { json, objects, root } = build();
    root.updateWorldMatrix(true, true);
    const turn = new Matrix4().makeRotationFromQuaternion(facing);
    const box = new Box3();
    json.nodes.forEach((node, i) => {
        if (node.mesh === undefined) return;
        const world = new Matrix4().multiplyMatrices(turn, objects[i]!.matrixWorld);
        for (const { attributes } of json.meshes[node.mesh]!.primitives) {
            const { min, max } = json.accessors[attributes.POSITION]!;
            box.union(new Box3(new Vector3().fromArray(min!), new Vector3().fromArray(max!)).applyMatrix4(world));
        }
    });
    const character = new Character(root);
    const hips = character.boneObjects[character.rig.joints.pelvis!]!.getWorldPosition(new Vector3()).applyQuaternion(facing);
    return { height: box.max.y - box.min.y, hipHeight: hips.y - box.min.y };
}
