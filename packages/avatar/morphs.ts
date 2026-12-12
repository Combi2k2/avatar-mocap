import { BLENDSHAPE_NAMES, type BlendshapeName } from '@/schema';

type Recipe = readonly (readonly [BlendshapeName, number])[];

const clean = (name: string) => name.toLowerCase().replace(/[^a-z0-9]/g, '');

/** Base drivers and the words that name them; a word ending in * is a prefix: clos* = close, closed, closure. */
const DRIVERS: readonly (readonly [readonly string[], Recipe])[] = [
    [['angry', 'anger', 'mad', 'serious', 'rage'],        [['browDownLeft', 0.7], ['browDownRight', 0.7]]],
    [['surpris*', 'shock*', 'explod*', 'wow'],            [['jawOpen', 0.7], ['browInnerUp', 0.6]]],
    [['sad', 'sorrow', 'cry', 'crying', 'worr*'],         [['mouthFrownLeft', 0.8], ['mouthFrownRight', 0.8]]],
    [['happy', 'joy', 'euphoria', 'smil*'],               [['mouthSmileLeft', 0.7], ['mouthSmileRight', 0.7]]],
    [['relax*', 'fun', 'funny'],                          [['mouthSmileLeft', 0.4], ['mouthSmileRight', 0.4]]],
    [['laugh*', 'excite*', 'sing', 'singing'],            [['jawOpen', 0.6], ['mouthSmileLeft', 0.3], ['mouthSmileRight', 0.3]]],
    [['blink', 'clos*', 'wink', 'sleep*'],                [['eyeBlinkLeft', 1], ['eyeBlinkRight', 1]]],
    // Visemes, as VRM names them in both versions.
    [['aa', 'a', 'mouthopen'],                            [['jawOpen', 1]]],
    [['ih', 'i'],                                         [['jawOpen', 0.3], ['mouthStretchLeft', 0.5], ['mouthStretchRight', 0.5]]],
    [['ou', 'u'],                                         [['mouthPucker', 1]]],
    [['ee', 'e'],                                         [['jawOpen', 0.4], ['mouthSmileLeft', 0.3], ['mouthSmileRight', 0.3]]],
    [['oh', 'o'],                                         [['jawOpen', 0.5], ['mouthFunnel', 1]]],
];
const NEUTRAL = ['base', 'default', 'neutral', 'normal', 'idle'];

const matches = (name: string, words: readonly string[]) =>
    words.some((word) => (word.endsWith('*') ? name.startsWith(word.slice(0, -1)) : name === word));

/** A neutral name: Base, Default. */
export const isNeutral = (name: string) => matches(clean(name), NEUTRAL);

/** The recipe a name means; a side at its end (blinkLeft, blinkR) keeps that side only. */
function recipeOf(name: string): Recipe | undefined {
    const recipe = DRIVERS.find(([words]) => matches(name, words))?.[1];
    if (recipe) return recipe;
    const [, base, side] = name.match(/^(.+?)(left|right|l|r)$/) ?? [];
    const other = side?.startsWith('l') ? 'Right' : 'Left';
    return base ? recipeOf(base)?.filter(([shape]) => !shape.endsWith(other)) : undefined;
}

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
        else {
            const recipe = recipeOf(name);
            if (recipe?.length) links.push({ morph, recipe: recipe.map(([shape, weight]) => [BLENDSHAPE_NAMES.indexOf(shape), weight]) });
        }
    }
    return links;
}

export function morphWeight({ recipe }: MorphLink, scores: ArrayLike<number>): number {
    let total = 0;
    for (const [shape, weight] of recipe) total += scores[shape]! * weight;
    return Math.min(1, total);
}
