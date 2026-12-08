import { BLENDSHAPE_NAMES, type BlendshapeName } from '@/schema';

type Recipe = readonly (readonly [BlendshapeName, number])[];

/** Common morph names, each built from the blendshapes that mean the same thing. */
const ALIASES: Record<string, Recipe> = {
    angry:      [['browDownLeft', 0.7], ['browDownRight', 0.7]],
    surprised:  [['jawOpen', 0.7], ['browInnerUp', 0.6]],
    sad:        [['mouthFrownLeft', 0.8], ['mouthFrownRight', 0.8]],
    happy:      [['mouthSmileLeft', 0.7], ['mouthSmileRight', 0.7]],
    joy:        [['mouthSmileLeft', 0.7], ['mouthSmileRight', 0.7]],
    smile:      [['mouthSmileLeft', 0.7], ['mouthSmileRight', 0.7]],
    blink:      [['eyeBlinkLeft', 1], ['eyeBlinkRight', 1]],
    blinkleft:  [['eyeBlinkLeft', 1]],
    blinkright: [['eyeBlinkRight', 1]],
    mouthopen:  [['jawOpen', 1]],
    aa:         [['jawOpen', 1]],
    ou:         [['mouthPucker', 1]],
    // Visemes and moods as VRM names them, in both versions.
    a:          [['jawOpen', 1]],
    ih:         [['jawOpen', 0.3], ['mouthStretchLeft', 0.5], ['mouthStretchRight', 0.5]],
    i:          [['jawOpen', 0.3], ['mouthStretchLeft', 0.5], ['mouthStretchRight', 0.5]],
    u:          [['mouthPucker', 1]],
    ee:         [['jawOpen', 0.4], ['mouthSmileLeft', 0.3], ['mouthSmileRight', 0.3]],
    e:          [['jawOpen', 0.4], ['mouthSmileLeft', 0.3], ['mouthSmileRight', 0.3]],
    oh:         [['jawOpen', 0.5], ['mouthFunnel', 1]],
    o:          [['jawOpen', 0.5], ['mouthFunnel', 1]],
    relaxed:    [['mouthSmileLeft', 0.4], ['mouthSmileRight', 0.4]],
    fun:        [['mouthSmileLeft', 0.4], ['mouthSmileRight', 0.4]],
    sorrow:     [['mouthFrownLeft', 0.8], ['mouthFrownRight', 0.8]],
    blinkl:     [['eyeBlinkLeft', 1]],
    blinkr:     [['eyeBlinkRight', 1]],
    // Moods painted-face models name their cards by.
    anger:      [['browDownLeft', 0.7], ['browDownRight', 0.7]],
    euphoria:   [['jawOpen', 0.6], ['mouthSmileLeft', 0.3], ['mouthSmileRight', 0.3]],
    closure:    [['eyeBlinkLeft', 0.45], ['eyeBlinkRight', 0.45]],  // both eyes; a wink alone stays under ON
    closed:     [['eyeBlinkLeft', 0.45], ['eyeBlinkRight', 0.45]],
};

const clean = (name: string) => name.toLowerCase().replace(/[^a-z0-9]/g, '');
const ARKIT = new Map<string, number>(BLENDSHAPE_NAMES.map((name, i) => [clean(name), i]));

export interface MorphLink {
    morph: string;
    recipe: readonly (readonly [number, number])[]; // blendshape index and weight
}

/** Finds which of a model's morphs have a meaning we can drive. Unknown ones are left alone. */
export function linkMorphs(morphs: readonly string[]): MorphLink[] {
    const links: MorphLink[] = [];
    for (const morph of morphs) {
        const name = clean(morph);
        const direct = ARKIT.get(name);
        if (direct !== undefined && name !== 'neutral') links.push({ morph, recipe: [[direct, 1]] });
        else if (ALIASES[name]) {
            links.push({ morph, recipe: ALIASES[name].map(([shape, weight]) => [BLENDSHAPE_NAMES.indexOf(shape), weight]) });
        }
    }
    return links;
}

export function morphWeight({ recipe }: MorphLink, scores: ArrayLike<number>): number {
    let total = 0;
    for (const [shape, weight] of recipe) total += scores[shape]! * weight;
    return Math.min(1, total);
}
