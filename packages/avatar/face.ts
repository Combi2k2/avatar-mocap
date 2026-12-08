import { TAUGHT_SHAPES, type FaceModel } from '@/face';
import { generateFace, type FacePatch, type GeneratedFace } from './generate';
import {
    Box3,
    BufferAttribute,
    BufferGeometry,
    Color,
    DoubleSide,
    Matrix3,
    Matrix4,
    Mesh,
    MeshBasicMaterial,
    Vector3,
    type Bone,
    type Material,
    type Object3D,
    type SkinnedMesh,
} from 'three';

const MOUTH_RIM = new Color('#5a1a1e');
const MOUTH_DEEP = new Color('#120304');
const PATCH_TAG = 'generated-face-patch';

/** One mesh's share of the head: which vertices, and how to reach face space from its geometry. */
interface HeadPart {
    mesh: Mesh;
    vertices: number[];
    faceFromGeometry: Matrix4;
}

const isSkinned = (mesh: Mesh): mesh is SkinnedMesh => (mesh as SkinnedMesh).isSkinnedMesh === true;

function headBones(head: Bone): Set<Object3D> {
    const bones = new Set<Object3D>();
    head.traverse((object) => bones.add(object));
    return bones;
}

/** The head's bounding box in face space, for pointing a camera at it. */
export function headBox(root: Object3D, head: Bone, faceFromHead: Matrix4): Box3 | null {
    root.updateWorldMatrix(true, true);
    const heads = headBones(head);
    const box = new Box3();
    const point = new Vector3();
    root.traverse((object) => {
        if (!(object as Mesh).isMesh || object.name === PATCH_TAG) return;
        const part = readPart(object as Mesh, head, heads, faceFromHead);
        if (!part) return;
        const position = part.mesh.geometry.getAttribute('position');
        for (const vertex of part.vertices) box.expandByPoint(point.fromBufferAttribute(position, vertex).applyMatrix4(part.faceFromGeometry));
    });
    return box.isEmpty() ? null : box;
}

/** Finds a mesh's head vertices. Skinned ones mostly follow the head, others sit under it. */
function readPart(mesh: Mesh, head: Bone, heads: Set<Object3D>, faceFromHead: Matrix4): HeadPart | null {
    const count = mesh.geometry.getAttribute('position').count;
    if (isSkinned(mesh)) {
        const { skeleton, bindMatrix, geometry } = mesh;
        const at = skeleton.bones.indexOf(head);
        if (at < 0) return null;
        const followsHead = skeleton.bones.map((bone) => heads.has(bone));
        const indices = geometry.getAttribute('skinIndex');
        const weights = geometry.getAttribute('skinWeight');
        const vertices: number[] = [];
        for (let vertex = 0; vertex < count; vertex++) {
            let weight = 0;
            for (let i = 0; i < 4; i++) {
                if (followsHead[indices.getComponent(vertex, i)]) weight += weights.getComponent(vertex, i);
            }
            if (weight >= 0.5) vertices.push(vertex);
        }
        // The bind data doesn't depend on the current pose, so this works mid-performance.
        const faceFromGeometry = faceFromHead.clone().multiply(skeleton.boneInverses[at]!).multiply(bindMatrix);
        return vertices.length > 0 ? { mesh, vertices, faceFromGeometry } : null;
    }
    for (let parent: Object3D | null = mesh.parent; parent; parent = parent.parent) {
        if (heads.has(parent)) {
            const headFromMesh = head.matrixWorld.clone().invert().multiply(mesh.matrixWorld);
            return { mesh, vertices: Array.from({ length: count }, (_, i) => i), faceFromGeometry: faceFromHead.clone().multiply(headFromMesh) };
        }
    }
    return null;
}

function readSurface(parts: readonly HeadPart[]) {
    const vertices: number[] = [];
    const triangles: number[] = [];
    const point = new Vector3();
    for (const { mesh, vertices: ids, faceFromGeometry } of parts) {
        const { geometry } = mesh;
        const position = geometry.getAttribute('position');
        const first = vertices.length / 3;
        const local = new Map(ids.map((vertex, i) => [vertex, first + i]));
        for (const vertex of ids) {
            vertices.push(...point.fromBufferAttribute(position, vertex).applyMatrix4(faceFromGeometry).toArray());
        }
        const index = geometry.getIndex();
        const total = index ? index.count : position.count;
        for (let i = 0; i < total; i += 3) {
            const corners = [0, 1, 2].map((corner) => local.get(index ? index.getX(i + corner) : i + corner));
            if (corners.every((corner) => corner !== undefined)) triangles.push(...(corners as number[]));
        }
    }
    return { vertices, triangles };
}

function removeGenerated(mesh: Mesh): void {
    const taught = new Set<string>(TAUGHT_SHAPES);
    const { morphAttributes } = mesh.geometry;
    const kept = (morphAttributes.position ?? []).filter(({ name }) => !taught.has(name));
    if (kept.length > 0) morphAttributes.position = kept;
    else delete morphAttributes.position;
}

/** Stores each vertex's movement as a morph target, turned back into the geometry's own axes. */
function addMorphs(parts: readonly HeadPart[], { moves }: GeneratedFace): void {
    let first = 0;
    const move = new Vector3();
    for (const { mesh, vertices, faceFromGeometry } of parts) {
        const { geometry } = mesh;
        const count = geometry.getAttribute('position').count;
        const toGeometry = new Matrix3().setFromMatrix4(faceFromGeometry).invert();
        removeGenerated(mesh);
        // Normal and colour targets must match position targets one for one, and ours have none.
        delete geometry.morphAttributes.normal;
        delete geometry.morphAttributes.color;
        const targets = moves.map((values, shape) => {
            const target = new Float32Array(count * 3);
            vertices.forEach((vertex, i) => {
                move.fromArray(values, (first + i) * 3).applyMatrix3(toGeometry).toArray(target, vertex * 3);
            });
            const attribute = new BufferAttribute(target, 3);
            attribute.name = TAUGHT_SHAPES[shape]!;
            return attribute;
        });
        geometry.morphAttributes.position = [...(geometry.morphAttributes.position ?? []), ...targets];
        geometry.morphTargetsRelative = true;
        mesh.updateMorphTargets();
        for (const material of [mesh.material].flat()) material.needsUpdate = true;
        first += vertices.length;
    }
}

/** The vertex nearest to a point, on the mesh with the most head vertices, which is the skin. */
function nearestSkin(parts: readonly HeadPart[], vertices: readonly number[], x: number, y: number, z: number) {
    let first = 0;
    let skin = { part: parts[0]!, first };
    for (const part of parts) {
        if (part.vertices.length > skin.part.vertices.length) skin = { part, first };
        first += part.vertices.length;
    }
    let best = 0;
    let distance = Infinity;
    skin.part.vertices.forEach((vertex, i) => {
        const at = (skin.first + i) * 3;
        const d = Math.hypot(vertices[at]! - x, vertices[at + 1]! - y, vertices[at + 2]! - z);
        if (d < distance) [best, distance] = [vertex, d];
    });
    return { mesh: skin.part.mesh, vertex: best };
}

/**
 * Lids reuse the head's own material, with every corner reading the texture at one spot of skin.
 * That way they're lit like the face, and there's no colour to work out.
 */
function lidLook(patch: FacePatch, parts: readonly HeadPart[], vertices: readonly number[]) {
    const row = patch.positions.length / 6;
    const middle = (row >> 1) * 3;
    const width = Math.abs(patch.positions[0]! - patch.positions[(row - 1) * 3]!);
    const { mesh, vertex } = nearestSkin(
        parts,
        vertices,
        patch.positions[middle]!,
        patch.positions[middle + 1]! + width * 0.4, // above the eye, which is skin even if it's painted
        patch.positions[middle + 2]!,
    );
    const uv = mesh.geometry.getAttribute('uv');
    return { material: [mesh.material].flat()[0]!, uv: uv ? [uv.getX(vertex), uv.getY(vertex)] : [0, 0] };
}

function patchMesh(patch: FacePatch, look: { material: Material; uv: number[] } | null): Mesh {
    const geometry = new BufferGeometry();
    const count = patch.positions.length / 3;
    geometry.setAttribute('position', new BufferAttribute(patch.positions, 3));
    geometry.setIndex(patch.triangles);
    // Shut patches have no area, so normals can't come from the triangles.
    const normals = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) normals[i * 3 + 2] = 1;
    geometry.setAttribute('normal', new BufferAttribute(normals, 3));

    geometry.morphAttributes.position = patch.moves.map((move, shape) => {
        const attribute = new BufferAttribute(move, 3);
        attribute.name = TAUGHT_SHAPES[shape]!;
        return attribute;
    });
    geometry.morphTargetsRelative = true;

    let material: Material;
    if (look) {
        const uvs = new Float32Array(count * 2);
        for (let i = 0; i < count; i++) uvs.set(look.uv, i * 2);
        geometry.setAttribute('uv', new BufferAttribute(uvs, 2));
        material = look.material;
    } else {
        const colours = new Float32Array(count * 3);
        for (let i = 0; i < count; i++) MOUTH_DEEP.clone().lerp(MOUTH_RIM, patch.shade[i]!).toArray(colours, i * 3);
        geometry.setAttribute('color', new BufferAttribute(colours, 3));
        material = new MeshBasicMaterial({ vertexColors: true, side: DoubleSide });
    }
    const mesh = new Mesh(geometry, material);
    mesh.name = PATCH_TAG;
    mesh.frustumCulled = false; // morphs move it outside the box three.js measured
    mesh.updateMorphTargets();
    return mesh;
}

/**
 * Gives a model with no face controls a set of morphs built from a taught face.
 * `faceFromHead` takes the head bone's space to face space, in the model's rest pose.
 * `found` is where MediaPipe saw the face on a render of the model, if it did.
 */
export function buildFace(
    root: Object3D,
    head: Bone,
    faceFromHead: Matrix4,
    model: FaceModel,
    found?: ArrayLike<number>,
): boolean {
    root.updateWorldMatrix(true, true);
    const heads = headBones(head);
    for (const object of [...head.children]) if (object.name === PATCH_TAG) head.remove(object);

    const parts: HeadPart[] = [];
    root.traverse((object) => {
        if (!(object as Mesh).isMesh || object.name === PATCH_TAG) return;
        const part = readPart(object as Mesh, head, heads, faceFromHead);
        if (part) parts.push(part);
    });
    const surface = readSurface(parts);
    if (surface.triangles.length === 0) return false;

    const face = generateFace(model, surface, found);
    addMorphs(parts, face);

    const headFromFace = faceFromHead.clone().invert();
    for (const patch of face.patches) {
        const mesh = patchMesh(patch, patch.kind === 'lid' ? lidLook(patch, parts, surface.vertices) : null);
        mesh.matrixAutoUpdate = false;
        mesh.matrix.copy(headFromFace);
        head.add(mesh);
    }
    return true;
}
