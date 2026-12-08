import { JOINT_INDEX, type CaptureFrame, type JointName } from '@/schema';

export type Framing = 'full-body' | 'waist-up' | 'head-shoulders';

const NEEDED: Record<Framing, JointName[]> = {
    'full-body': ['head', 'left_shoulder', 'right_shoulder', 'left_wrist', 'right_wrist', 'left_ankle', 'right_ankle'],
    'waist-up': ['head', 'left_shoulder', 'right_shoulder', 'left_hip', 'right_hip'],
    'head-shoulders': ['left_shoulder', 'right_shoulder'],
};

const WORDS: Partial<Record<JointName, string>> = {
    head: 'head', left_wrist: 'hands', right_wrist: 'hands', left_ankle: 'feet', right_ankle: 'feet',
    left_hip: 'hips', right_hip: 'hips', left_shoulder: 'shoulders', right_shoulder: 'shoulders',
};

/**
 * One short instruction that helps the user frame themselves for the chosen framing, or an
 * empty string when all is well. Directions are as the user sees a mirrored preview.
 */
export function framingAdvice(frame: CaptureFrame, framing: Framing, mirrored: boolean): string {
    const { body } = frame;
    if (!body) return 'Step into the picture, facing the camera';
    const missing = NEEDED[framing].filter((joint) => !body.joints.observed[JOINT_INDEX[joint]]);
    if (missing.length) {
        const parts = [...new Set(missing.map((joint) => WORDS[joint] ?? 'body'))];
        const far = parts.includes('feet') || parts.includes('head');
        return `Your ${parts.join(' and ')} ${parts.length > 1 || parts[0]!.endsWith('s') ? 'are' : 'is'} out of view.${far ? ' Step back or tilt the camera.' : ''}`;
    }
    const pelvis = JOINT_INDEX.pelvis;
    const x = body.landmarks.pos2d[pelvis * 2]!;
    if (x < 0.25 || x > 0.75) {
        const towardImageRight = x < 0.5;
        // In a mirrored preview the user's own right is image left.
        const right = mirrored ? !towardImageRight : towardImageRight;
        return `Move a little to your ${right ? 'left' : 'right'}, to the middle of the picture`;
    }
    if (!frame.face) return 'Face the camera so your expressions can be tracked';
    return '';
}
