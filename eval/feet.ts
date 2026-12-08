// Foot measurements shared by the feet scorer: the detector's foot frame, the solved skeleton's,
// and the robot's, all in the canonical frame (+Y up, +Z the way the person faces), so angles
// between stages mean something.
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { Box3, Matrix4, Object3D, Quaternion, Vector3 } from 'three';
import type { Character } from '@/avatar';
import { L_ANKLE, L_FOOT, L_HEEL, R_ANKLE, R_FOOT, R_HEEL, type CaptureBody } from '@/schema';

export type Side = 'left' | 'right';

export const degrees = (radians: number) => (radians * 180) / Math.PI;

export function summarize(values: number[]): { n: number; mean: number; p50: number; p95: number; max: number } {
    if (!values.length) return { n: 0, mean: NaN, p50: NaN, p95: NaN, max: NaN };
    const sorted = [...values].sort((a, b) => a - b);
    const at = (q: number) => sorted[Math.floor(q * (sorted.length - 1))]!;
    return { n: values.length, mean: values.reduce((a, b) => a + b, 0) / values.length, p50: at(0.5), p95: at(0.95), max: sorted[sorted.length - 1]! };
}

const BINS = [15, 30, 60, 120, 165, 180.01];
/** Share of values in 0-15, 15-30, 30-60, 60-120, 120-165, 165-180 degrees, as percentages. */
export function histogram(values: number[]): string {
    if (!values.length) return '-';
    const counts = BINS.map(() => 0);
    for (const v of values) counts[BINS.findIndex((edge) => v < edge)]!++;
    return counts.map((c) => `${((100 * c) / values.length).toFixed(0)}`.padStart(3)).join(' ');
}
export const HISTOGRAM_HEADER = '  <15 <30 <60 <120 <165 <=180 (% of frames)';

/** The detector's foot frame: forward is heel to toe, up is across the heel-ankle-toe triangle. */
export interface Frame {
    forward: Vector3;
    up: Vector3;
    /** 0 when heel, ankle and toe are in a line, 1 when the triangle is a right angle. */
    spread: number;
}

const point = (array: ArrayLike<number>, i: number) => new Vector3(array[i * 3], array[i * 3 + 1], array[i * 3 + 2]);

export function detectorFoot(body: CaptureBody, side: Side): Frame | null {
    const [heelIndex, toeIndex, ankleIndex] = side === 'left' ? [L_HEEL, L_FOOT, L_ANKLE] : [R_HEEL, R_FOOT, R_ANKLE];
    const heel = point(body.landmarks.pos3d, heelIndex);
    const toe = point(body.landmarks.pos3d, toeIndex);
    const ankle = point(body.landmarks.pos3d, ankleIndex);
    const forward = toe.clone().sub(heel);
    const toAnkle = ankle.clone().sub(heel);
    const across = toAnkle.clone().cross(forward);
    const lengths = forward.length() * toAnkle.length();
    if (forward.length() < 1e-6 || across.length() < 1e-9) return null;
    forward.normalize();
    const up = forward.clone().cross(across).normalize();
    return { forward, up, spread: across.length() / lengths };
}

/** Ankle, heel and foot landmarks all seen at least this clearly. */
export function clearlySeen(body: CaptureBody, side: Side, threshold: number): boolean {
    const indices = side === 'left' ? [L_ANKLE, L_HEEL, L_FOOT] : [R_ANKLE, R_HEEL, R_FOOT];
    return indices.every((i) => body.landmarks.conf[i]! >= threshold);
}

/** A joint's world rotation turns the skeleton's flat rest foot: forward along +Z, up along +Y. */
export function skeletonFoot(rotation: Quaternion): Frame {
    return { forward: new Vector3(0, 0, 1).applyQuaternion(rotation), up: new Vector3(0, 1, 0).applyQuaternion(rotation), spread: 1 };
}

export interface RobotFoot {
    /** The ankle bone's rest axes along the foot and out of its sole, found from the rest pose. */
    localForward: Vector3;
    localUp: Vector3;
    /** The foot's mesh, as the node under the bone and its bounds in that node's space. */
    mesh: Object3D;
    bounds: Box3;
    /** How the rest foot mesh is laid out in the canonical frame, for the report. */
    restLongAxis: Vector3;
    restToeIsForward: boolean;
}

interface Gltf {
    nodes: { name?: string; mesh?: number }[];
    meshes: { primitives: { attributes: { POSITION: number } }[] }[];
    accessors: { min?: number[]; max?: number[] }[];
}

function readGltf(): Gltf {
    const file = readFileSync(join(import.meta.dirname, '../apps/web/public/characters/robot.glb'));
    return JSON.parse(file.subarray(20, 20 + file.readUInt32LE(12)).toString()) as Gltf;
}

/**
 * Finds the robot's foot axes from its rest pose, without assuming which bone axis is which: the
 * canonical forward and up, carried into the ankle bone's own frame. Also checks them against the
 * foot mesh, whose long horizontal side should lie along forward.
 */
export function robotFeet(robot: Character, facing: Quaternion): Record<Side, RobotFoot> {
    const gltf = readGltf();
    robot.model.updateWorldMatrix(true, true);
    const result = {} as Record<Side, RobotFoot>;
    for (const side of ['left', 'right'] as const) {
        const bone = robot.boneObjects[robot.rig.joints[`${side}_ankle`]!]!;
        const rest = bone.getWorldQuaternion(new Quaternion());
        const toModel = facing.clone().invert();
        const localForward = new Vector3(0, 0, 1).applyQuaternion(toModel).applyQuaternion(rest.clone().invert());
        const localUp = new Vector3(0, 1, 0).applyQuaternion(toModel).applyQuaternion(rest.clone().invert());
        // The mesh node under the bone: the child with a mesh index in the file, by name and order.
        const meshChild = bone.children.find((child) => gltf.nodes.some((n) => n.name === child.name && n.mesh !== undefined))!;
        const node = gltf.nodes.find((n) => n.name === meshChild.name && n.mesh !== undefined)!;
        const { min, max } = gltf.accessors[gltf.meshes[node.mesh!]!.primitives[0]!.attributes.POSITION]!;
        const bounds = new Box3(new Vector3().fromArray(min!), new Vector3().fromArray(max!));
        const world = new Box3().copy(bounds).applyMatrix4(meshChild.matrixWorld);
        const size = world.getSize(new Vector3());
        // Long side of the foot box in the canonical frame.
        const turned = new Box3().copy(bounds).applyMatrix4(new Matrix4().makeRotationFromQuaternion(facing).multiply(meshChild.matrixWorld));
        const canonicalSize = turned.getSize(new Vector3());
        const restLongAxis = canonicalSize.x > canonicalSize.z ? new Vector3(1, 0, 0) : new Vector3(0, 0, 1);
        const ankle = bone.getWorldPosition(new Vector3()).applyQuaternion(facing);
        const centre = turned.getCenter(new Vector3());
        result[side] = { localForward, localUp, mesh: meshChild, bounds, restLongAxis, restToeIsForward: centre.z > ankle.z && size.length() > 0 };
    }
    return result;
}

/** The robot's foot axes in the canonical frame, from the current pose. Needs updated matrices. */
export function robotFoot(feet: RobotFoot, bone: Object3D, facing: Quaternion): Frame {
    const world = bone.getWorldQuaternion(new Quaternion());
    return {
        forward: feet.localForward.clone().applyQuaternion(world).applyQuaternion(facing),
        up: feet.localUp.clone().applyQuaternion(world).applyQuaternion(facing),
        spread: 1,
    };
}

/** The lowest point of the robot's foot mesh in the canonical frame, from its box's corners. */
export function lowestFootPoint(feet: RobotFoot, facing: Quaternion): number {
    feet.mesh.updateWorldMatrix(true, false);
    let lowest = Infinity;
    const { min, max } = feet.bounds;
    for (let i = 0; i < 8; i++) {
        const corner = new Vector3(i & 1 ? max.x : min.x, i & 2 ? max.y : min.y, i & 4 ? max.z : min.z);
        lowest = Math.min(lowest, corner.applyMatrix4(feet.mesh.matrixWorld).applyQuaternion(facing).y);
    }
    return lowest;
}

/** The angle between two frames' rotations about their shared origin, in degrees. */
export function turnBetween(a: Frame, b: Frame): number {
    return degrees(basis(a).angleTo(basis(b)));
}

export function basis(frame: Frame): Quaternion {
    const side = frame.up.clone().cross(frame.forward).normalize();
    const up = frame.forward.clone().cross(side).normalize();
    return new Quaternion().setFromRotationMatrix(new Matrix4().makeBasis(side, up, frame.forward));
}

export const angle = (a: Vector3, b: Vector3) => degrees(a.angleTo(b));
