import { linkMorphs, morphWeight, type MorphLink } from './morphs';
import { BLENDSHAPE_NAMES } from '@/schema';
import type { Mesh, Object3D } from 'three';

const ON = 0.5;   // a mood shows once its weight reaches this
const OFF = 0.3;  // and stays until it drops below this, so it doesn't flicker
const SIDES = new Set(['l', 'r', 'left', 'right']);
const isEye = (shape: number) => BLENDSHAPE_NAMES[shape]!.startsWith('eye');

type Part = 'brow' | 'eye' | 'mouth' | 'face';

/** One mood of one part: the meshes painted with it. No link means the part's neutral. */
interface Look {
    meshes: Mesh[];
    link?: MorphLink;
    neutral: boolean;
}

const words = (name: string) => name.replace(/([a-z])([A-Z])/g, '$1 $2').toLowerCase().split(/[^a-z]+/).filter(Boolean);

function partOf(word: string): Part | null {
    if (word.includes('brow')) return 'brow';
    if (word.startsWith('eye')) return 'eye';
    if (word.startsWith('lip') || word.startsWith('mouth')) return 'mouth';
    if (word === 'face') return 'face';
    return null;
}

/** Reads a mesh's name, or its material's, as a part and a mood, e.g. Brow_Anger or Closure. */
function readCard(mesh: Mesh): { part: Part; mood: string; link?: MorphLink } | null {
    const material = Array.isArray(mesh.material) ? null : mesh.material;
    for (const name of [material?.name, mesh.name]) {
        if (!name) continue;
        const all = words(name).filter((word) => !SIDES.has(word));
        const part = all.map(partOf).find((found) => found) ?? null;
        const mood = all.filter((word) => !partOf(word)).join('');
        const [link] = mood ? linkMorphs([mood]) : [];
        if (part) return { part, mood, ...(link && { link }) };
        // A mood alone covers the whole face, unless all it uses is the eyes, as a blink does.
        if (link) return { part: link.recipe.every(([shape]) => isEye(shape)) ? 'eye' : 'face', mood, link };
    }
    return null;
}

/**
 * Painted faces: each part (brows, eyes, mouth) comes as several meshes, one per mood, and one is
 * shown at a time. Each frame a part shows its strongest mood, or its neutral when none is strong.
 */
export class FaceCards {
    private readonly parts: { looks: Look[]; shown: Look | null }[] = [];

    constructor(model: Object3D) {
        const byPart = new Map<Part, Map<string, Look>>();
        model.traverse((object) => {
            const mesh = object as Mesh;
            if (!mesh.isMesh) return;
            const card = readCard(mesh);
            if (!card) return;
            const looks = byPart.get(card.part) ?? new Map<string, Look>();
            byPart.set(card.part, looks);
            const look = looks.get(card.mood) ?? { meshes: [], neutral: !card.mood, ...(card.link && { link: card.link }) };
            looks.set(card.mood, look);
            look.meshes.push(mesh);
        });
        // A part counts only if some mood is one we can drive; plain Eye_L or EyeIris meshes are left alone.
        for (const looks of byPart.values()) {
            const all = [...looks.values()];
            if (all.some((look) => look.link)) this.parts.push({ looks: all, shown: null });
        }
        this.apply(new Float32Array(BLENDSHAPE_NAMES.length));  // start neutral, not with every mood showing at once
    }

    /** How many moods we can drive. */
    get moods(): number {
        return this.parts.reduce((total, { looks }) => total + looks.filter((look) => look.link).length, 0);
    }

    apply(scores: ArrayLike<number>): void {
        for (const part of this.parts) {
            let best: Look | null = null, bestWeight = 0;
            for (const look of part.looks) {
                if (!look.link) continue;
                const weight = morphWeight(look.link, scores);
                if (weight >= (look === part.shown ? OFF : ON) && weight > bestWeight) [best, bestWeight] = [look, weight];
            }
            part.shown = best;
            for (const look of part.looks) {
                const visible = best ? look === best : look.neutral;
                look.meshes.forEach((mesh) => (mesh.visible = visible));
            }
        }
    }
}
