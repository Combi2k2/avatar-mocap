// Matches a character's bones to our joints by name.
import type { FingerMap } from '@/retarget';
import {
    HAND_JOINT_INDEX,
    type HandJointName,
    type JointName
} from '@/schema';

type Side = 'left' | 'right';

const LIMBS = wordMap({
    collar:   'shoulder clavicle',
    shoulder: 'arm upperarm',
    elbow:    'elbow forearm lowerarm',
    wrist:    'hand palm2',                             // palm2: rigs with a palm bone per two fingers
    hip:      'hip upleg upperleg thigh',
    knee:     'knee leg lowerleg calf shin kneeupper',  // kneeupper: League of Legends
    ankle:    'foot',
    foot:     'toe toebase ball',
});
const CENTRES = wordMap({
    pelvis: 'hips pelvis',
    neck:   'neck neck01 necktwist01',                  // necktwist01: Character Creator
    head:   'head',
});
const SPINE  = /^(spine\d*|chest|upperchest|abdomen|torso|waist)$/;
const JAW    = /^(jaw|jawroot|lowerjaw|jaw01)$/;
const EYE    = /^(eye|eyeball|faceeye|facialeye)$/;
const FINGER = /^(?:hand|f)?(thumb|index|middle|ring|pinky|pinkie|little)(?:finger)?(?:0?([1-4])|(metacarpal|proximal|intermediate|distal))$/;

const PREFIX = /^(.*:|mixamorig\d*_?|j_bip_c_|j_bip_|j_adj_|def-|bip0?1_?|cc_base_)/i;
const SIDES: readonly [Side, RegExp][] = [
    ['left',  /^left[_.\- ]?|^l[_.\-]|[_.\- ](l|left)$/],
    ['right', /^right[_.\- ]?|^r[_.\-]|[_.\- ](r|right)$/],
];

/** Word to joint, from each joint's words. */
function wordMap<Joint extends string>(words: Record<Joint, string>): ReadonlyMap<string, Joint> {
    return new Map((Object.keys(words) as Joint[]).flatMap((joint) =>
        words[joint].split(' ').map((word): [string, Joint] => [word, joint])));
}

/** A bone name's side and bare word: `mixamorig:LeftForeArm` is left, forearm. */
function parseBoneName(name: string): { side: Side | null; word: string } {
    const bare = (text: string) => text.toLowerCase().replace(/[^a-z0-9]/g, '');
    const base = name.replace(PREFIX, '').replace(/_\d+$/, '');     // GLTFLoader adds _1 to a repeated name

    const joined = /^(.*[a-z0-9])([LR])$/.exec(base);               // and turns Foot.L into FootL
    if (joined) return { side: joined[2] === 'L' ? 'left' : 'right', word: bare(joined[1]!) };

    const lower = base.toLowerCase();
    for (const [side, mark] of SIDES) {
        if (mark.test(lower)) return { side, word: bare(lower.replace(mark, '')) };
    }
    return { side: null, word: bare(lower) };
}

/** Each body joint's bone. The first match wins, so list parents first. */
export function mapBones(names: readonly string[]): Partial<Record<JointName, number>> {
    const joints: Partial<Record<JointName, number>> = {};
    const spine: number[] = [];

    names.forEach((name, bone) => {
        const { side, word } = parseBoneName(name);
        if (!side) {
            const centre = CENTRES.get(word);
            if (centre) joints[centre] ??= bone;
            else if (SPINE.test(word)) spine.push(bone);
            return;
        }
        let limb = LIMBS.get(word);
        if (word === 'shoulder' && joints[`${side}_collar`] !== undefined) limb = 'shoulder'; // after a clavicle, the upper arm
        if (limb) joints[`${side}_${limb}`] ??= bone;
    });

    // Rigify's pelvis, neck and head are spine bones too.
    if (joints.head === undefined && spine.length >= 4) {
        joints.head = spine.pop()!;
        const neck = spine.splice(spine.length >= 6 ? -2 : -1);
        joints.neck ??= neck[0]!;
        if (spine.length >= 3) joints.pelvis ??= spine.shift()!;
    }

    const count = spine.length;
    if (count > 0) joints.spine3 = spine[count - 1]!;
    if (count > 1) joints.spine1 = spine[0]!;
    if (count > 2) joints.spine2 = spine[(count - 1) >> 1]!;
    return joints;
}

/** Each finger joint's bone. */
export function mapFingers(names: readonly string[]): Record<Side, FingerMap> {
    const maps: Record<Side, FingerMap> = { left: {}, right: {} };
    names.forEach((name, bone) => {
        const { side, word } = parseBoneName(name);
        const [, finger, digit, part] = FINGER.exec(word) ?? [];
        if (!side || !finger) return;
        const parts = finger === 'thumb' ? ['metacarpal', 'proximal', 'distal'] : ['proximal', 'intermediate', 'distal'];
        const joint = finger.replace(/pinkie|little/, 'pinky') + (digit ?? parts.indexOf(part!) + 1);
        if (joint in HAND_JOINT_INDEX) maps[side][joint as HandJointName] ??= bone;
    });
    return maps;
}

/** Finds the jaw and eye bones, for faces they move. */
export function mapFaceBones(names: readonly string[]): { jaw?: number; leftEye?: number; rightEye?: number } {
    const bones: { jaw?: number; leftEye?: number; rightEye?: number } = {};
    names.forEach((name, bone) => {
        const { side, word } = parseBoneName(name);
        if (JAW.test(word)) bones.jaw ??= bone;
        if (side && EYE.test(word)) bones[`${side}Eye`] ??= bone;
    });
    return bones;
}
