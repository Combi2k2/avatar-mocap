// Painted faces: each part is drawn as several meshes, one per mood, shown one at a time.
// Each part shows the drawing closest to the person's own brow, eye or mouth: an angry mouth
// drawn wide open is simply an open mouth.
import { isNeutral, linkMorphs, type MorphLink } from './morphs';
import { BLENDSHAPE_NAMES, type BlendshapeName } from '@/schema';
import { BufferGeometry, Vector3, type Mesh, type Object3D } from 'three';

const GRAY  = 0.25;     // gray zone between two looks, as a share of their distance; the shown one stays there
const NOISE = 0.04;     // a difference under this share of the drawing's width is none

const SIDES = ['Left', 'Right'] as const;
const SIDE_WORDS = new Set(['l', 'r', 'left', 'right']);
const PARTS = [
    ['brow',  /brow/],
    ['eye',   /^eye/],
    ['mouth', /^(lip|mouth)/],
    ['face',  /^face$/],
    ['blush', /^blush/],
] as const;

type Side = (typeof SIDES)[number];
type Part = (typeof PARTS)[number][0];
type FacePart = Exclude<Part, 'face' | 'blush'>;   // the parts we measure
type Score = (name: BlendshapeName) => number;
/** The drawing's height over a stretch of the part, 0 nearest the centre and 1 furthest. */
type Stretch = (from: number, to: number) => { top: number; mean: number; size: number };

/** One way a part's drawings differ: read off a drawing, and off the person from -1 to 1. */
interface Feature {
    measure: (over: Stretch) => number;
    want: (score: Score, side: Side) => number;
    weight: number;                                                 // how much it counts in choosing
    own: boolean;                                                   // the part does it itself, each side apart; the rest follows other parts
    drawn?: (value: number, shape: readonly number[]) => number;    // what a drawing's value counts for
}

const inner = (over: Stretch) => over(0, 1 / 3);
const outer = (over: Stretch) => over(2 / 3, Infinity);
const smile = (score: Score) => 0.7 * (score('mouthSmileLeft') + score('mouthSmileRight'));
const frown = (score: Score) => 0.7 * (score('mouthFrownLeft') + score('mouthFrownRight'));
const down  = (score: Score, side: Side) => 1.4 * score(`browDown${side}`);

const FEATURES: Record<FacePart, readonly Feature[]> = {
    brow: [
        { weight: 1,    own: true,  measure: (over) => inner(over).mean, want: (score, side) => score('browInnerUp') - down(score, side) },
        { weight: 0.25, own: true,  measure: (over) => outer(over).mean, want: (score, side) => score(`browOuterUp${side}`) - 0.5 * down(score, side) },
    ],
    eye: [
        { weight: 1,    own: true,  measure: (over) => over(0, 1).size, want: (score, side) => 1.5 * score(`eyeWide${side}`) - score(`eyeBlink${side}`) },
        { weight: 0.5,  own: false, measure: (over) => over(1 / 3, 2 / 3).mean - (inner(over).mean + outer(over).mean) / 2, want: smile },
        // A slant only counts when it's an angry one, on an open eye.
        { weight: 1,    own: false, measure: (over) => inner(over).top - outer(over).top, want: (score, side) => -down(score, side),
          drawn: (value, [open]) => Math.min(0, value) * (1 + Math.min(0, open!)) },
    ],
    mouth: [
        { weight: 1,    own: true,  measure: (over) => over(0, Infinity).size, want: (score) => score('jawOpen') },
        { weight: 1,    own: true,  measure: (over) => outer(over).mean - inner(over).mean, want: (score) => smile(score) - frown(score) },
    ],
};

/** One part's mesh for one mood. */
interface Look {
    mood: string;                   // empty for neutral
    link: MorphLink | undefined;    // none if we don't know the mood
    mesh: Mesh;
}

/** One part, or one side of it, and what each of its looks is drawn like. */
interface Slot {
    part: FacePart;
    side: Side;
    looks: { mesh: Mesh; link: MorphLink | undefined; shape: number[] }[];   // neutral first
    shown: number;
}

const partOf = (word: string) => PARTS.find(([, pattern]) => pattern.test(word))?.[0];

/** A mesh's part and mood, from its material's name or its own: Brow_Anger, Closure. */
function readCard({ name, material }: Mesh): { part: Part; mood: string; link: MorphLink | undefined } | null {
    for (const text of [Array.isArray(material) ? '' : material?.name ?? '', name]) {
        const words = text.replace(/([a-z])([A-Z])/g, '$1 $2').toLowerCase().split(/[^a-z]+/)
            .filter((word) => word && !SIDE_WORDS.has(word));
        const named = words.filter((word) => !partOf(word)).join('');
        const mood = isNeutral(named) ? '' : named;
        const [link] = mood ? linkMorphs([mood]) : [];
        const part = words.map(partOf).find(Boolean);
        if (part) return { part, mood, link };
        // No part named: the eyes if that's all the mood moves, else the whole face.
        if (link) return { part: link.recipe.every(([shape]) => BLENDSHAPE_NAMES[shape]!.startsWith('eye')) ? 'eye' : 'face', mood, link };
    }
    return null;
}

/** Where a mesh's triangle corners are, in the rest pose. */
function cornersOf(mesh: Mesh): Vector3[] {
    const { index, attributes } = mesh.geometry;
    const ids = index ? Array.from(index.array) : [...Array(attributes.position!.count).keys()];
    return ids.map((id) => mesh.localToWorld(mesh.getVertexPosition(id, new Vector3())));
}

/** Copies the triangles on one side of `x` into a mesh of their own. */
function cutSide(mesh: Mesh, x: number, side: Side): Mesh {
    const { geometry } = mesh;
    const corners = cornersOf(mesh);
    const ids = geometry.index ? Array.from(geometry.index.array) : [...corners.keys()];
    const kept = ids.filter((_, i) => {
        const first = i - (i % 3);
        const middle = (corners[first]!.x + corners[first + 1]!.x + corners[first + 2]!.x) / 3;
        return (middle > x) === (side === 'Left');
    });
    const half = mesh.clone();
    half.geometry = new BufferGeometry();
    for (const [name, attribute] of Object.entries(geometry.attributes)) half.geometry.setAttribute(name, attribute);
    half.geometry.setIndex(kept);
    mesh.parent!.add(half);
    return half;
}

/** Where a part's neutral drawing lies, across the face. */
interface Extent {
    centre: number;
    near: number;   // from the centre
    far: number;
}

function extentOf(corners: readonly Vector3[]): Extent {
    const xs = corners.map(({ x }) => x);
    const centre = (Math.min(...xs) + Math.max(...xs)) / 2;
    const reach = xs.map((x) => Math.abs(x - centre));
    return { centre, near: Math.min(...reach), far: Math.max(...reach) };
}

/** How a part is drawn, one number per feature. */
function measure(part: FacePart, corners: readonly Vector3[], { centre, near, far }: Extent): number[] {
    const over: Stretch = (from, to) => {
        const ys = corners.filter(({ x }) => {
            const at = (Math.abs(x - centre) - near) / (far - near || 1);
            return at >= from && at <= to;
        }).map(({ y }) => y);
        return ys.length ? { top: Math.max(...ys), mean: ys.reduce((sum, y) => sum + y) / ys.length, size: Math.max(...ys) - Math.min(...ys) } : { top: 0, mean: 0, size: 0 };
    };
    return FEATURES[part].map(({ measure }) => measure(over));
}

/** The person's part in the same terms. */
const wanted = (part: FacePart, side: Side, score: Score) => FEATURES[part].map(({ want }) => want(score, side));

export class FaceCards {
    private readonly slots: Slot[] = [];

    constructor(model: Object3D) {
        const byPart = new Map<Part, Look[]>();
        model.traverse((object) => {
            const mesh = object as Mesh;
            const card = mesh.isMesh ? readCard(mesh) : null;
            if (!card) return;
            const { part, mood, link } = card;
            const looks = byPart.get(part) ?? [];
            byPart.set(part, looks);
            if (!looks.some((look) => look.mood === mood)) looks.push({ mood, link, mesh }); // the first mesh of a look only
        });

        // Parts with no mood we know are ordinary meshes; whole faces, blushes and parts with no neutral stay neutral.
        for (const [part, looks] of byPart) {
            if (!looks.some(({ link }) => link)) continue;
            for (const { mesh, mood } of looks) mesh.visible = !mood;
            const neutral = looks.find(({ mood }) => !mood);
            if (part === 'face' || part === 'blush' || !neutral) continue;
            neutral.mesh.visible = false;
            this.addSlots(part, [neutral, ...looks.filter(({ link }) => link)]);
        }
        this.apply(new Float32Array(BLENDSHAPE_NAMES.length));
    }

    /** Adds a part's slots; its first look is the neutral. */
    private addSlots(part: FacePart, looks: readonly Look[]): void {
        const extent = extentOf(cornersOf(looks[0]!.mesh));
        const features = FEATURES[part];
        const wholes = looks.map(({ mesh }) => measure(part, cornersOf(mesh), extent));
        // The mouth is one slot; brows and eyes come in pairs, a slot each.
        if (part === 'mouth') return this.addSlot(part, 'Left', looks.map(({ mesh, link }, i) => ({ mesh, link, shape: wholes[i]! })), extent.far);

        // What a part does itself, each side does on its own, so a wink closes one eye.
        const sides = SIDES.map((side) => looks.map(({ mesh, link }, i) => {
            const half = cutSide(mesh, extent.centre, side);
            const own = measure(part, cornersOf(half), extent);
            return { mesh: half, link, shape: features.map((feature, k) => (feature.own ? own : wholes[i]!)[k]!) };
        }));
        const changed = sides.map((halves) => halves.map(({ shape }) =>
            features.some(({ own }, k) => own && Math.abs(shape[k]! - halves[0]!.shape[k]!) > NOISE * extent.far)));
        // A drawing that changes only the other side isn't one for this side.
        sides.forEach((halves, s) => this.addSlot(part, SIDES[s]!, halves.filter((_, i) => i === 0 || changed[s]![i] || !changed[1 - s]![i]), extent.far));
    }

    /** Scales the looks' shapes against the neutral, 1 being the most any look differs. */
    private addSlot(part: FacePart, side: Side, looks: Slot['looks'], far: number): void {
        const features = FEATURES[part];
        const neutral = looks[0]!.shape;
        const most = neutral.map((value, k) => Math.max(...looks.map(({ shape }) => Math.abs(shape[k]! - value))));
        for (const look of looks) {
            const scaled = look.shape.map((value, k) => (most[k]! < NOISE * far ? 0 : (value - neutral[k]!) / most[k]!));
            const drawn = features.map(({ drawn }, k) => (drawn ? drawn(scaled[k]!, scaled) : scaled[k]!));
            // A look named for a mood that moves this part is that mood: Eye_Close is a blink, however it's drawn.
            // What the name leaves still of the part's own, the drawing tells: Lip_Happy is drawn open.
            const recipe = look.link?.recipe ?? [];
            const named = wanted(part, side, (name) => recipe.find(([shape]) => BLENDSHAPE_NAMES[shape] === name)?.[1] ?? 0);
            const byName = features.some(({ own }, k) => own && named[k]);
            look.shape = byName ? named.map((value, k) => (value || !features[k]!.own ? value : drawn[k]!)) : drawn;
        }
        this.slots.push({ part, side, looks, shown: 0 });
    }

    /** How many drawings we can choose, besides the neutral ones. */
    get moods(): number {
        return this.slots.reduce((sum, { looks }) => sum + looks.length - 1, 0);
    }

    /** The eyes are drawings, so turning their bones tips them into the face. */
    get paintsEyes(): boolean {
        return this.slots.some(({ part }) => part === 'eye');
    }

    apply(scores: ArrayLike<number>): void {
        for (const slot of this.slots) {
            const features = FEATURES[slot.part];
            const want = wanted(slot.part, slot.side, (name) => scores[BLENDSHAPE_NAMES.indexOf(name)] ?? 0);
            const apart = (a: readonly number[], b: readonly number[]) => Math.hypot(...a.map((value, k) => features[k]!.weight * (value - b[k]!)));
            const far = slot.looks.map(({ shape }) => apart(shape, want));
            const best = far.indexOf(Math.min(...far));
            const shown = slot.looks[slot.shown]!.shape;
            if (far[slot.shown]! - far[best]! > GRAY * apart(shown, slot.looks[best]!.shape)) slot.shown = best;
            slot.looks.forEach(({ mesh }, i) => (mesh.visible = i === slot.shown));
        }
    }
}
