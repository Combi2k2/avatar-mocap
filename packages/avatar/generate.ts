import {
    eyeSpan,
    FACE_ANCHORS,
    FACE_POINTS,
    L_UPPER_LID,
    R_UPPER_LID,
    NOSE_TIP,
    INNER_LIPS,
    CHIN,
    TAUGHT_SHAPES,
    type FaceModel,
} from '@/face';
import { Warp } from './warp';

/** A head's mesh in face space: +X the character's left, +Y up, +Z out of the face. */
export interface FaceSurface {
    vertices: ArrayLike<number>; // V x 3
    triangles: ArrayLike<number>; // T x 3
}

export interface FacePatch {
    kind: 'mouth' | 'lid';
    positions: Float32Array; // P x 3
    triangles: number[];
    shade: Float32Array; // P, 1 at the rim and 0 in the darkest part
    moves: Float32Array[]; // one per TAUGHT_SHAPES, P x 3
}

export interface GeneratedFace {
    moves: Float32Array[]; // one per TAUGHT_SHAPES, V x 3
    patches: FacePatch[];
    anchors: Float32Array; // FACE_POINTS x 3
}

/** How far the warp reaches, and how far patches float, in eye-corner distances. */
const WARP_RADIUS = 0.9;
const PATCH_LIFT = 0.03;

const pointIndex = new Map(FACE_POINTS.map((landmark, i) => [landmark, i]));

/** The highest z of the surface above a point, or null if nothing is there. */
function surfaceHeight({ vertices, triangles }: FaceSurface, x: number, y: number): number | null {
    let best: number | null = null;
    for (let t = 0; t < triangles.length; t += 3) {
        const a = triangles[t]! * 3, b = triangles[t + 1]! * 3, c = triangles[t + 2]! * 3;
        const ax = vertices[a]!, ay = vertices[a + 1]!, bx = vertices[b]!, by = vertices[b + 1]!, cx = vertices[c]!, cy = vertices[c + 1]!;
        const area = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
        if (Math.abs(area) < 1e-12) continue;
        // Barycentric coordinates: all three are positive inside the triangle.
        const u = ((by - cy) * (x - cx) + (cx - bx) * (y - cy)) / area;
        const v = ((cy - ay) * (x - cx) + (ax - cx) * (y - cy)) / area;
        const w = 1 - u - v;
        if (u < 0 || v < 0 || w < 0) continue;
        const z = u * vertices[a + 2]! + v * vertices[b + 2]! + w * vertices[c + 2]!;
        if (best === null || z > best) best = z;
    }
    return best;
}

/**
 * Drops landmarks onto the mesh, from `found` (MediaPipe on a render) or else by nose (frontmost)
 * and chin (lowest). Returns the anchors and model units per eye-corner distance.
 */
export function placeAnchors(
    model: FaceModel,
    surface: FaceSurface,
    found?: ArrayLike<number>,
): { anchors: Float32Array; scale: number } {
    const { vertices } = surface;
    let minY = Infinity, minZ = Infinity, nose = 0;
    for (let i = 0; i < vertices.length; i += 3) {
        minY = Math.min(minY, vertices[i + 1]!);
        minZ = Math.min(minZ, vertices[i + 2]!);
        if (vertices[i + 2]! > vertices[nose + 2]!) nose = i;
    }
    const at = (landmark: number, axis: number) => model.neutralShape[pointIndex.get(landmark)! * 3 + axis]!;

    const flat = new Float64Array(FACE_POINTS.length * 2);
    let scale: number;
    if (found) {
        flat.set(Array.from(found));
        scale = eyeSpan((landmark) => flat.subarray(pointIndex.get(landmark)! * 2, pointIndex.get(landmark)! * 2 + 2));
    } else {
        scale = (vertices[nose + 1]! - minY) / (at(NOSE_TIP, 1) - at(CHIN, 1));
        const shiftX = vertices[nose]! - scale * at(NOSE_TIP, 0);
        const shiftY = vertices[nose + 1]! - scale * at(NOSE_TIP, 1);
        FACE_POINTS.forEach((_, i) => {
            flat[i * 2] = shiftX + scale * model.neutralShape[i * 3]!;
            flat[i * 2 + 1] = shiftY + scale * model.neutralShape[i * 3 + 1]!;
        });
    }

    const anchors = new Float32Array(FACE_POINTS.length * 3);
    FACE_POINTS.forEach((_, i) => {
        const x = flat[i * 2]!, y = flat[i * 2 + 1]!;
        // Off the mesh, fall back to halfway back along the head.
        anchors.set([x, y, surfaceHeight(surface, x, y) ?? (minZ + vertices[nose + 2]!) / 2], i * 3);
    });
    return { anchors, scale };
}

const movementOf = (model: FaceModel, shape: number, landmark: number, scale: number) => {
    const start = (shape * FACE_POINTS.length + pointIndex.get(landmark)!) * 3;
    return model.movements.slice(start, start + 3).map((value) => value * scale);
};

/** Patches lie flat in front of what they cover, or lips and eyeballs would poke through. */
function frontOf(anchors: Float32Array, landmarks: readonly number[], scale: number): number {
    const front = Math.max(...landmarks.map((landmark) => anchors[pointIndex.get(landmark)! * 3 + 2]!));
    return front + PATCH_LIFT * scale;
}

function mouthPatch(model: FaceModel, anchors: Float32Array, scale: number): FacePatch {
    const count = INNER_LIPS.length;
    const positions = new Float32Array((count + 1) * 3);
    const z = frontOf(anchors, INNER_LIPS, scale);
    // The ring runs around the lips, so i and count - i face each other across the mouth. Starting
    // them on one line means the patch has no area at rest, even if the person's neutral was parted.
    const at = (i: number) => pointIndex.get(INNER_LIPS[(count - i) % count]!)! * 3;
    INNER_LIPS.forEach((landmark, i) => {
        const point = pointIndex.get(landmark)! * 3;
        positions.set([anchors[point]!, (anchors[point + 1]! + anchors[at(i) + 1]!) / 2, z], i * 3);
    });
    const centre = (values: Float32Array | number[], axis: number) => {
        let sum = 0;
        for (let i = 0; i < count; i++) sum += values[i * 3 + axis]!;
        return sum / count;
    };
    positions.set([0, 1, 2].map((axis) => centre(positions, axis)), count * 3);

    const triangles: number[] = [];
    for (let i = 0; i < count; i++) triangles.push(count, i, (i + 1) % count);
    const shade = new Float32Array(count + 1).fill(1);
    shade[count] = 0;

    const moves = TAUGHT_SHAPES.map((_, shape) => {
        const ring = INNER_LIPS.flatMap((landmark) => movementOf(model, shape, landmark, scale));
        return Float32Array.from([...ring, ...[0, 1, 2].map((axis) => centre(ring, axis))]);
    });
    return { kind: 'mouth', positions, triangles, shade, moves };
}

/** Two rows along the lid. The top row stays, and the bottom row is the lid's moving edge. */
function lidPatch(model: FaceModel, anchors: Float32Array, scale: number, lid: readonly number[]): FacePatch {
    const count = lid.length;
    const positions = new Float32Array(count * 2 * 3);
    const z = frontOf(anchors, lid, scale);
    lid.forEach((landmark, i) => {
        const at = pointIndex.get(landmark)! * 3;
        const point = [anchors[at]!, anchors[at + 1]!, z];
        positions.set(point, i * 3);
        positions.set(point, (count + i) * 3);
    });
    const triangles: number[] = [];
    for (let i = 0; i + 1 < count; i++) triangles.push(i, count + i, i + 1, i + 1, count + i, count + i + 1);
    const moves = TAUGHT_SHAPES.map((_, shape) => {
        const move = new Float32Array(count * 2 * 3);
        // The corners don't open, so the strip closes to a point at each end.
        lid.slice(1, -1).forEach((landmark, i) => move.set(movementOf(model, shape, landmark, scale), (count + i + 1) * 3));
        return move;
    });
    return { kind: 'lid', positions, triangles, shade: new Float32Array(count * 2).fill(1), moves };
}

/** Builds every generated morph for one head. See plan/06-face-animation.md. */
export function generateFace(model: FaceModel, surface: FaceSurface, found?: ArrayLike<number>): GeneratedFace {
    const { anchors, scale } = placeAnchors(model, surface, found);
    const shapes = TAUGHT_SHAPES.length;
    const columns = shapes * 3;

    const surfacePoints = new Float32Array(FACE_ANCHORS.length * 3);
    const anchorMoves = new Float32Array(FACE_ANCHORS.length * columns);
    FACE_ANCHORS.forEach((landmark, i) => {
        const at = pointIndex.get(landmark)! * 3;
        surfacePoints.set(anchors.subarray(at, at + 3), i * 3);
        for (let shape = 0; shape < shapes; shape++)
            anchorMoves.set(movementOf(model, shape, landmark, scale), i * columns + shape * 3);
    });

    const warp = new Warp(surfacePoints, anchorMoves, columns, WARP_RADIUS * scale);
    const count = surface.vertices.length / 3;
    const moves = TAUGHT_SHAPES.map(() => new Float32Array(count * 3));
    const out = new Float64Array(columns);
    for (let vertex = 0; vertex < count; vertex++) {
        warp.at(surface.vertices, vertex * 3, out);
        moves.forEach((move, shape) => move.set(out.subarray(shape * 3, shape * 3 + 3), vertex * 3));
    }

    return {
        moves,
        anchors,
        patches: [mouthPatch(model, anchors, scale), ...[R_UPPER_LID, L_UPPER_LID].map((lid) => lidPatch(model, anchors, scale, lid))],
    };
}
