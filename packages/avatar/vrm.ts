// Reads a VRM file's expressions: named faces, each a mix of morphs.
import type { Mesh, Object3D } from 'three';
import type { GLTF } from 'three/examples/jsm/loaders/GLTFLoader.js';
import type { Expression } from './character';

interface Group {
    name: string;
    binds: {
        node?: number;  // VRM 1
        mesh?: number;  // VRM 0
        index: number;
        weight: number;
    }[];
}

/** Presets first, then custom ones. */
function readVrm1(vrm: any): Group[] {
    const { preset, custom } = vrm.expressions ?? {};
    return [preset, custom].flatMap((groups) => Object.entries<any>(groups ?? {})).map(([name, group]) => ({
        name,
        binds: (group?.morphTargetBinds ?? []).map(({ node, index, weight = 1 }: any) => ({ node, index, weight })),
    }));
}

/** An unknown preset goes by the group's own name. */
function readVrm0(vrm: any): Group[] {
    return (vrm.blendShapeMaster?.blendShapeGroups ?? []).map(({ name, presetName, binds }: any) => ({
        name: presetName && presetName !== 'unknown' ? presetName : name,
        binds: (binds ?? []).map(({ mesh, index, weight = 100 }: any) => ({ mesh, index, weight: weight / 100 })),
    }));
}

/** A model's expressions, none if it isn't a VRM. */
export function readExpressions({ scene, parser }: GLTF): Expression[] {
    const { VRMC_vrm, VRM } = parser.json.extensions ?? {};
    const groups = VRMC_vrm ? readVrm1(VRMC_vrm) : VRM ? readVrm0(VRM) : [];
    if (!groups.length) return [];

    // The file's node and mesh behind each loaded mesh; one with several primitives loads as several.
    const { associations } = parser;
    const loaded: { mesh: Mesh; nodeId: number | undefined; meshId: number | undefined }[] = [];
    scene.traverse((object) => {
        const mesh = object as Mesh;
        if (!mesh.isMesh) return;
        let owner: Object3D | null = mesh;
        while (owner && associations.get(owner)?.nodes === undefined) owner = owner.parent;
        loaded.push({ mesh, nodeId: owner ? associations.get(owner)?.nodes : undefined, meshId: associations.get(mesh)?.meshes });
    });

    return groups.map(({ name, binds }) => ({
        name,
        binds: binds.flatMap(({ node, mesh: source, index, weight }) => loaded
            .filter(({ nodeId, meshId }) => (node !== undefined ? nodeId === node : source !== undefined && meshId === source))
            .map(({ mesh }) => ({ mesh, index, weight }))),
    }));
}
