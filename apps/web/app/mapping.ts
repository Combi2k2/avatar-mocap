import type { BoneMapping, Character } from '@/avatar';
import { JOINT_NAMES, type JointName } from '@/schema';
import { REQUIRED_JOINTS } from '@/retarget';

const STORE = 'avatar-mocap-mapping:';

/** A mapping saved for this exact skeleton, if the user made one. */
export function savedMapping(character: Character): BoneMapping | null {
    try {
        const saved = localStorage.getItem(STORE + character.skeletonKey);
        return saved ? (JSON.parse(saved) as BoneMapping) : null;
    } catch {
        return null;
    }
}

export function saveMapping(character: Character, mapping: BoneMapping | null): void {
    try {
        if (mapping) localStorage.setItem(STORE + character.skeletonKey, JSON.stringify(mapping));
        else localStorage.removeItem(STORE + character.skeletonKey);
    } catch {
        // Still used for this visit.
    }
}

const label = (joint: JointName) => joint.replaceAll('_', ' ');

/** One drop-down per joint, listing every bone. Required joints are marked. */
export function renderMapping(rows: HTMLElement, note: HTMLElement, character: Character): void {
    const { joints } = character.rig;
    const names = character.boneNames;
    rows.replaceChildren(
        ...JOINT_NAMES.map((joint) => {
            const row = document.createElement('label');
            const required = REQUIRED_JOINTS.includes(joint);
            row.textContent = `${label(joint)}${required ? ' *' : ''}`;
            if (character.guessed.includes(joint)) row.classList.add('guessed');
            const select = document.createElement('select');
            select.dataset.joint = joint;
            select.append(new Option('(none)', ''));
            names.forEach((name, bone) => select.append(new Option(name || `bone ${bone}`, String(bone))));
            select.value = joints[joint] === undefined ? '' : String(joints[joint]);
            row.append(select);
            return row;
        }),
    );
    const missing = REQUIRED_JOINTS.filter((joint) => joints[joint] === undefined);
    note.textContent =
        (missing.length ? `Missing required joints: ${missing.map(label).join(', ')}. ` : 'Every required joint (*) is mapped. ') +
        (character.guessed.length ? `Highlighted joints were guessed from the skeleton's shape; check them. ` : '') +
        (character.manual ? 'This mapping was set by hand and is saved for this model.' : 'Change any joint, then press Use this mapping.');
}

export function readMapping(rows: HTMLElement, character: Character): BoneMapping {
    const joints: BoneMapping['joints'] = {};
    rows.querySelectorAll<HTMLSelectElement>('select[data-joint]').forEach((select) => {
        if (select.value !== '') joints[select.dataset.joint as JointName] = Number(select.value);
    });
    return { joints, ...(character.rig.fingers && { fingers: character.rig.fingers }) };
}
