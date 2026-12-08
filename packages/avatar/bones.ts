import { HAND_JOINT_NAMES, type HandJointName, type JointName } from '@/schema';

/** Words that name the same limb bone across Mixamo, VRM, Unreal, Rigify, CC and plain rigs. */
const LIMB_WORDS: Record<string, string> = {
    shoulder: 'collar',
    clavicle: 'collar',
    arm: 'shoulder',
    upperarm: 'shoulder',
    elbow: 'elbow',
    forearm: 'elbow',
    lowerarm: 'elbow',
    hand: 'wrist',
    palm2: 'wrist', // a rig with one palm bone per pair of fingers
    hip: 'hip',
    upleg: 'hip',
    upperleg: 'hip',
    thigh: 'hip',
    leg: 'knee',
    knee: 'knee',
    kneeupper: 'knee', // League of Legends: KneeUpper, then a second KneeLower bone
    lowerleg: 'knee',
    calf: 'knee',
    shin: 'knee',
    foot: 'ankle',
    toebase: 'foot',
    toe: 'foot',
    ball: 'foot',
};

const CENTRE_WORDS: Record<string, JointName> = {
    hips: 'pelvis',
    pelvis: 'pelvis',
    neck: 'neck',
    neck01: 'neck',
    necktwist01: 'neck', // Character Creator
    head: 'head',
};

/** Rigs number their spines differently, so these are put in order by the hierarchy instead. */
const SPINE_WORD = /^(spine\d*|chest|upperchest|abdomen|torso|waist)$/;

const PREFIXES = /^(.*:|mixamorig\d*_?|j_bip_c_|j_bip_|j_adj_|def-|bip0?1_?|cc_base_)/i;

interface ParsedName {
    side: 'left' | 'right' | null;
    word: string;
}

export function parseBoneName(name: string): ParsedName {
    // GLTFLoader adds _1 when a bone shares its name with a mesh.
    const stripped = name.replace(PREFIXES, '').replace(/_\d+$/, '');
    // GLTFLoader removes dots, so Foot.L arrives as FootL. Only a capital after a lowercase letter
    // or digit counts as a side, so words like Tail and Ball are left alone.
    const joined = /^(.*[a-z0-9])([LR])$/.exec(stripped);
    if (joined) {
        return { side: joined[2] === 'L' ? 'left' : 'right', word: joined[1]!.toLowerCase().replace(/[^a-z0-9]/g, '') };
    }
    const clean = stripped.toLowerCase();
    const patterns: ['left' | 'right', RegExp][] = [
        ['left', /^left[_.\- ]?|^l[_.\-]|[_.\- ]l$|[_.\- ]left$/],
        ['right', /^right[_.\- ]?|^r[_.\-]|[_.\- ]r$|[_.\- ]right$/],
    ];
    for (const [side, pattern] of patterns) {
        if (pattern.test(clean)) return { side, word: clean.replace(pattern, '').replace(/[^a-z0-9]/g, '') };
    }
    return { side: null, word: clean.replace(/[^a-z0-9]/g, '') };
}

/** Matches bones to joints by name. The first bone for a joint wins, so list parents first. */
export function mapBones(names: readonly string[]): Partial<Record<JointName, number>> {
    const joints: Partial<Record<JointName, number>> = {};
    const spine: number[] = [];

    names.forEach((name, bone) => {
        const { side, word } = parseBoneName(name);
        let joint: JointName | undefined;
        if (side && LIMB_WORDS[word]) joint = `${side}_${LIMB_WORDS[word]}` as JointName;
        else if (!side && CENTRE_WORDS[word]) joint = CENTRE_WORDS[word];
        else if (!side && SPINE_WORD.test(word)) spine.push(bone);
        // A rig with both a clavicle and a shoulder bone means the upper arm by shoulder.
        if (side && word === 'shoulder' && joints[`${side}_collar`] !== undefined) joint = `${side}_shoulder`;
        if (joint && joints[joint] === undefined) joints[joint] = bone;
    });

    // Rigify numbers its neck and head as more spine bones: spine.004 to spine.006.
    if (joints.head === undefined && spine.length >= 4) {
        joints.head = spine.pop()!;
        // With seven, two are neck bones, and the lower one is the neck joint.
        const neckBones = spine.length >= 6 ? spine.splice(-2) : spine.splice(-1);
        if (joints.neck === undefined) joints.neck = neckBones[0]!;
        if (joints.pelvis === undefined && spine.length >= 3) joints.pelvis = spine.shift()!;
    }

    if (spine.length === 1) {
        joints.spine3 = spine[0]!;
    } else if (spine.length === 2) {
        [joints.spine1, joints.spine3] = spine;
    } else if (spine.length > 2) {
        joints.spine1 = spine[0]!;
        joints.spine2 = spine[Math.floor((spine.length - 1) / 2)]!;
        joints.spine3 = spine.at(-1)!;
    }
    return joints;
}

/**
 * Finger names across rigs, as `parseBoneName` leaves them: Mixamo's HandIndex1, VRM's Index1
 * and IndexProximal, Unreal's index_01, Rigify's f_index.01, CC's Index1, and plain ones.
 */
const FINGER_WORD =
    /^(?:hand|f)?(thumb|index|middle|ring|pinky|pinkie|little)(?:finger)?(?:0?([1-4])|(metacarpal|proximal|intermediate|distal))$/;

const FINGER_NAMES: Record<string, string> = { pinkie: 'pinky', little: 'pinky' };

/** Which of the three canonical joints a named finger bone is, or null for tips and extras. */
function fingerJoint(word: string): HandJointName | null {
    const match = FINGER_WORD.exec(word);
    if (!match) return null;
    const finger = FINGER_NAMES[match[1]!] ?? match[1]!;
    let number: number;
    if (match[2]) number = Number(match[2]);
    else if (finger === 'thumb') number = { metacarpal: 1, proximal: 2, distal: 3 }[match[3] as 'metacarpal'] ?? 0;
    else number = { proximal: 1, intermediate: 2, distal: 3 }[match[3] as 'proximal'] ?? 0;
    if (number < 1 || number > 3) return null;
    const name = `${finger}${number}`;
    return (HAND_JOINT_NAMES as readonly string[]).includes(name) ? (name as HandJointName) : null;
}

export type FingerMaps = { left: Partial<Record<HandJointName, number>>; right: Partial<Record<HandJointName, number>> };

/** Matches finger bones by name. Rigs without fingers get two empty maps. */
export function mapFingers(names: readonly string[]): FingerMaps {
    const maps: FingerMaps = { left: {}, right: {} };
    names.forEach((name, bone) => {
        const { side, word } = parseBoneName(name);
        const joint = side && fingerJoint(word);
        if (side && joint && maps[side][joint] === undefined) maps[side][joint] = bone;
    });
    return maps;
}
