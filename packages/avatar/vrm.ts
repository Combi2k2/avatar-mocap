import type { Mesh, Object3D } from 'three';
import type { Expression } from './character';

interface Bind {
    node?: number; // VRM 1
    mesh?: number; // VRM 0
    index: number;
    weight: number; // 0 to 1 in VRM 1, 0 to 100 in VRM 0
}

interface Source {
    name: string;
    binds: Bind[];
}

/** The parts of a loaded glTF that expressions need. */
export interface GltfLike {
    scene: Object3D;
    parser: {
        json: { extensions?: Record<string, unknown> };
        associations: Map<unknown, { nodes?: number; meshes?: number; primitives?: number } | undefined>;
    };
}

/** VRM 1 expressions, with preset names first, then custom ones. */
function vrm1(extension: any): Source[] {
    const groups = extension?.expressions ?? {};
    return [...Object.entries(groups.preset ?? {}), ...Object.entries(groups.custom ?? {})].map(([name, value]: [string, any]) => ({
        name,
        binds: (value?.morphTargetBinds ?? []).map((b: any) => ({ node: b.node, index: b.index, weight: b.weight ?? 1 })),
    }));
}

/** VRM 0 blend shape groups. Unknown presets fall back to the group's own name. */
function vrm0(extension: any): Source[] {
    return (extension?.blendShapeMaster?.blendShapeGroups ?? []).map((group: any) => ({
        name: group.presetName && group.presetName !== 'unknown' ? group.presetName : group.name,
        binds: (group.binds ?? []).map((b: any) => ({ mesh: b.mesh, index: b.index, weight: (b.weight ?? 100) / 100 })),
    }));
}

/** Reads a VRM file's expressions, if it has any, as morphs on the loaded meshes. */
export function readExpressions(gltf: GltfLike): Expression[] {
    const extensions = gltf.parser.json.extensions ?? {};
    const sources = extensions.VRMC_vrm ? vrm1(extensions.VRMC_vrm) : extensions.VRM ? vrm0(extensions.VRM) : [];
    if (sources.length === 0) return [];

    // Meshes by the glTF node or mesh they came from. A node with several primitives loads as
    // a group of meshes, and each one carries the morphs.
    const byNode = new Map<number, Mesh[]>();
    const byMesh = new Map<number, Mesh[]>();
    const add = (map: Map<number, Mesh[]>, key: number | undefined, mesh: Mesh) =>
        key !== undefined && map.set(key, [...(map.get(key) ?? []), mesh]);
    gltf.scene.traverse((object) => {
        const mesh = object as Mesh;
        if (!mesh.isMesh) return;
        for (let o: Object3D | null = mesh; o; o = o.parent) {
            const association = gltf.parser.associations.get(o);
            if (association?.nodes !== undefined) {
                add(byNode, association.nodes, mesh);
                break;
            }
        }
        add(byMesh, gltf.parser.associations.get(mesh)?.meshes, mesh);
    });

    return sources.map(({ name, binds }) => ({
        name,
        binds: binds.flatMap(({ node, mesh, index, weight }) =>
            (node !== undefined ? byNode.get(node) : mesh !== undefined ? byMesh.get(mesh) : undefined)?.map((m) => ({ mesh: m, index, weight })) ?? [],
        ),
    }));
}
