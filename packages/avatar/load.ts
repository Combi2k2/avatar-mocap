// Loads a character from a glTF or VRM file.
import { Character } from './character';
import { readExpressions } from './vrm';
import type { Mesh, Texture } from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';

/** Whether a texture has no see-through pixel. */
function isSolid({ image }: Texture): boolean {
    const { width, height } = image as { width: number; height: number };
    const context = new OffscreenCanvas(width, height).getContext('2d')!;
    context.drawImage(image as CanvasImageSource, 0, 0);
    const { data } = context.getImageData(0, 0, width, height);
    for (let i = 3; i < data.length; i += 4) if (data[i]! < 248) return false;
    return true;
}

export async function loadCharacter(url: string): Promise<Character> {
    const gltf = await new GLTFLoader().loadAsync(url);
    // Models often mark solid parts see-through; drawn so, they cover each other in any order.
    const solid = new Map<Texture, boolean>();
    gltf.scene.traverse((object) => {
        for (const material of [(object as Mesh).material ?? []].flat()) {
            const { map } = material as { map?: Texture | null };
            if (!material.transparent || material.opacity < 1 || !map) continue;
            if (!solid.has(map)) solid.set(map, isSolid(map));
            if (solid.get(map)) Object.assign(material, { transparent: false, depthWrite: true });
        }
    });
    return new Character(gltf.scene, readExpressions(gltf));
}
