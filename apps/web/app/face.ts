// The user's face: the face model learned from them, kept between visits, and the character's face
// built from it.
import type { TrackerResult } from '@/capture';
import type { Character } from '@/avatar';
import { FACE_POINTS, FaceTeacher, toFaceSpace, type FaceModel } from '@/face';
import type { Quaternion } from 'three';
import { app, aspect, element, view } from './state';

const FACE_STORE = 'avatar-mocap-face-2'; // -2: FACE_POINTS order changed
const TEACH_SECONDS = 3;
const TEACH_STEPS = [
    'Relax your face and look at the camera',
    'Open your mouth wide, then close it, a few times',
    'Big smile',
    'Turn your mouth corners down',
    'Raise your eyebrows',
    'Frown with your eyebrows',
    'Pucker your lips, as if blowing a kiss',
    'Move your mouth to the left, then the right',
    'Blink slowly, a few times',
];

const teach = element<HTMLButtonElement>('teach');
let teaching: { teacher: FaceTeacher; startedAt: number } | null = null;

export function loadFaceModel(): void {
    try {
        const saved = localStorage.getItem(FACE_STORE);
        if (saved) app.faceModel = JSON.parse(saved) as FaceModel;
    } catch {
        app.faceModel = null;
    }
}

function saveFaceModel(model: FaceModel): void {
    try {
        localStorage.setItem(FACE_STORE, JSON.stringify(model));
    } catch {
        // It still works for this visit.
    }
}

/** Runs MediaPipe on a picture of the model, to find its face the same way we find the user's. */
async function findModelFace(model: Character, facing: Quaternion): Promise<Float32Array | undefined> {
    const box = model.headBox(facing);
    if (!box || !app.tracker) return undefined;
    model.restPose();
    const { image, left, top, span } = await view.shootFace(box);
    const landmarks = await app.tracker.findFace(image);
    if (!landmarks) return undefined;
    const found = new Float32Array(FACE_POINTS.length * 2);
    FACE_POINTS.forEach((landmark, i) => {
        found[i * 2] = left + landmarks[landmark * 3]! * span;
        found[i * 2 + 1] = top - landmarks[landmark * 3 + 1]! * span;
    });
    return found;
}

/** Models with their own face controls keep them. Only the rest get generated morphs. */
export async function prepareFace(): Promise<void> {
    const model = app.character;
    if (!model || !app.faceModel || !app.tracker) return;
    if (model.faceMorphs > 0 && !model.generatedFace) return;
    const facing = model.facing;
    const found = await findModelFace(model, facing);
    if (model !== app.character) return;
    if (model.buildFace(app.faceModel, facing, found)) {
        element('character').textContent = `${app.characterName}: ${model.summary}, ${found ? 'face found on the model' : 'face placed by nose and chin'}`;
    }
}

/** One camera frame of teaching: each step shows a prompt and collects a few seconds of that expression. */
export function teachFace(frame: TrackerResult['people'][number]['capFrame'], landmarks: number[] | undefined): void {
    if (!teaching) return;
    const { teacher, startedAt } = teaching;
    const step = Math.floor((performance.now() - startedAt) / (TEACH_SECONDS * 1000));
    const prompt = element('teach-prompt');
    if (step < TEACH_STEPS.length) {
        prompt.textContent = `${step + 1} of ${TEACH_STEPS.length}: ${TEACH_STEPS[step]}`;
        if (!frame.face || !landmarks) return;
        const shape = toFaceSpace(landmarks, aspect(), frame.face.headRotation);
        if (step === 0) teacher.addNeutral(frame.face.blendshapes, shape);
        else teacher.addExpression(frame.face.blendshapes, shape);
        return;
    }
    teaching = null;
    teach.disabled = false;
    try {
        app.faceModel = teacher.fit();
        saveFaceModel(app.faceModel);
        void prepareFace();
        prompt.textContent = `Learned your face from ${teacher.frames} frames`;
    } catch {
        prompt.textContent = "Your face wasn't found for long enough. Try again, facing the camera";
    }
}

teach.addEventListener('click', () => {
    teach.disabled = true;
    teaching = { teacher: new FaceTeacher(), startedAt: performance.now() };
});
