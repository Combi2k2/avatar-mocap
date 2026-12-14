// Loads a character from a glTF or VRM file.
import { Character } from './character';
import { readExpressions } from './vrm';
import type { Mesh, Texture } from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';

export async function loadCharacter(url: string): Promise<Character> {
    const gltf = await new GLTFLoader().loadAsync(url);
    // Models often mark solid parts see-through; drawn so, they cover each other in any order, like
    // eyeballs and teeth over the face. Cut out instead: each pixel is drawn or not, and hides what's behind.
    gltf.scene.traverse((object) => {
        for (const material of [(object as Mesh).material ?? []].flat()) {
            const { map } = material as { map?: Texture | null };
            if (material.transparent && material.opacity === 1 && map) {
                Object.assign(material, { transparent: false, depthWrite: true, alphaTest: 0.5 });
            }
        }
    });
    return new Character(gltf.scene, readExpressions(gltf));
}
