// The source, a camera or a video file played as if it were one: starting and stopping it, the
// tracking options, and what happens with each tracked frame (the characters, the overlay,
// calibration, recording and the status line).
import {
    DEFAULT_TRACKING,
    encodeCaptureLog,
    initialModel,
    ModelSelector,
    Tracker,
    type Device,
    type LogFrame,
    type Model,
    type RawHand,
    type TrackerResult,
    type TrackingConfig,
} from '@/capture';
import { JOINT_NAMES } from '@/schema';
import { BodySolver, BoneLengthEstimator, type Posture } from '@/solver';
import { Quaternion } from 'three';
import { cameraView, driveCrowd, loadExtras, renderPeople, resetRetargeter } from './character';
import { drawOverlay, drawSkeleton } from './draw';
import { prepareFace, teachFace } from './face';
import { saveFile } from './files';
import { framingAdvice, type Framing } from './guide';
import { app, aspect, driver, element, say, video, view } from './state';

const CALIBRATION_SECONDS = 3;

const overlay = element<HTMLCanvasElement>('overlay');
const front = element<HTMLCanvasElement>('front');
const side = element<HTMLCanvasElement>('side');
const start = element<HTMLButtonElement>('start');
const record = element<HTMLButtonElement>('record');
const calibrate = element<HTMLButtonElement>('calibrate');
const camera = element<HTMLSelectElement>('camera');
const half = element<HTMLSelectElement>('half');
const model = element<HTMLSelectElement>('model');
const face = element<HTMLInputElement>('face');
const hands = element<HTMLInputElement>('hands');
const mirror = element<HTMLInputElement>('mirror');
const peopleCount = element<HTMLSelectElement>('people');
const framing = element<HTMLSelectElement>('framing');
const posture = element<HTMLSelectElement>('posture');
const guide = element('guide');
const empty = element('empty');
const videoFile = element<HTMLInputElement>('video-file');
const viewMode = element<HTMLSelectElement>('view-mode');
const sourceInputs = [...document.querySelectorAll<HTMLInputElement>('input[name="source"]')];
const source = () => (sourceInputs.find((input) => input.checked)?.value ?? 'camera') as 'camera' | 'file';
const calibration = element('calibration');
/** Buttons that only work while tracking. */
const cameraButtons = ['record', 'calibrate', 'recentre', 'teach'].map((id) => element<HTMLButtonElement>(id));

let lastHands: readonly (RawHand | undefined)[] = [];
let lastHandsAt = -Infinity;
let delegate: Device = 'GPU';
let poseModel: Model = 'full';
let selector: ModelSelector | null = null;
let recording: LogFrame[] | null = null;
let estimator = new BoneLengthEstimator();
let calibrateUntil = -Infinity;
let shown = 0;
let windowStart = performance.now();
let fps = 0;

function chosenModel(): Model {
    if (model.value !== 'auto') return model.value as Model;
    const nav = navigator as Navigator & { deviceMemory?: number; userAgentData?: { mobile?: boolean } };
    return initialModel({
        cores: nav.hardwareConcurrency,
        ...(nav.deviceMemory !== undefined && { memoryGB: nav.deviceMemory }),
        mobile: nav.userAgentData?.mobile ?? /Mobi|Android/i.test(nav.userAgent),
    });
}

function currentConfig(): TrackingConfig {
    return { ...DEFAULT_TRACKING, model: poseModel, face: face.checked, hands: hands.checked, people: Number(peopleCount.value) };
}

function showCalibration(): void {
    const measured = estimator.measured();
    const count = measured.filter(Boolean).length - (measured[0] ? 1 : 0);
    const lengths = estimator.lengths();
    const arm = lengths[JOINT_NAMES.indexOf('left_elbow')]! + lengths[JOINT_NAMES.indexOf('left_wrist')]!;
    calibration.textContent = `Measured ${count} of ${JOINT_NAMES.length - 1} bones. Left arm ${arm.toFixed(2)} m.`;
}

function resetSolver(): void {
    app.solver = new BodySolver(app.skeletons, { imageAspect: aspect() });
    app.solver.setPosture((posture.value || null) as Posture | null);
    resetRetargeter();
}

function updateFps(): void {
    shown++;
    const now = performance.now();
    if (now - windowStart < 1000) return;
    fps = (shown * 1000) / (now - windowStart);
    shown = 0;
    windowStart = now;
    const next = selector?.sample(now / 1000, fps);
    if (next) {
        poseModel = next;
        app.tracker?.configure(currentConfig());
    }
}

/** Calibration: a few seconds of the user holding still, arms out, measures their bones. */
function calibrateStep(body: TrackerResult['people'][number]['capFrame']['body']): void {
    if (calibrateUntil === -Infinity) return;
    if (body && performance.now() < calibrateUntil) {
        estimator.add(body.joints.pos3d, body.joints.observed);
        showCalibration();
    } else if (performance.now() >= calibrateUntil) {
        calibrateUntil = -Infinity;
        app.skeletons = estimator.skeletons();
        resetSolver();
    }
}

function onResult({ timings, people }: TrackerResult): void {
    const { rawFrame: raw, capFrame: frame, faceLandmarks } = people[0]!;
    const { character, retargeter, solver } = app;
    const motion = solver.solve(frame);
    // Hands only run on some frames, so keep showing the last ones for a moment.
    if (raw.leftHand || raw.rightHand) [lastHands, lastHandsAt] = [[raw.leftHand, raw.rightHand], raw.t];
    else if (raw.t - lastHandsAt > 0.2) lastHands = [];
    if (!hands.checked) lastHands = [];
    drawOverlay(overlay, frame.body, faceLandmarks, lastHands);
    drawSkeleton(front, app.skeletons.body, motion, 0);
    drawSkeleton(side, app.skeletons.body, motion, 2);
    if (character && retargeter) {
        character.apply(retargeter.apply(motion));
        character.applyFace(driver.update(frame.t, frame.face));
        if (cameraView()) driveCrowd(people, motion, frame);
        view.render();
    } else if (character && app.headOnly) {
        if (frame.face) character.applyHead(new Quaternion().fromArray(frame.face.headRotation));
        character.applyFace(driver.update(frame.t, frame.face));
        view.render();
    }
    guide.textContent = calibrateUntil !== -Infinity ? 'Hold still, arms out' : framingAdvice(frame, framing.value as Framing, mirror.checked);

    teachFace(frame, faceLandmarks);
    recording?.push({ ...raw, timings });
    calibrateStep(frame.body);

    updateFps();
    const count = (state: string) => motion.body.srcs.filter((value) => value === state).length;
    say(
        `${delegate} · ${poseModel}${model.value === 'auto' ? ' (auto)' : ''} · ${fps.toFixed(1)} FPS · ` +
            `pose ${timings.pose.toFixed(1)} ms · face ${timings.face.toFixed(1)} ms · hands ${timings.hands.toFixed(1)} ms · ` +
            `latency ${timings.latency.toFixed(0)} ms · ${app.solver.posture} · ` +
            `body ${frame.body ? 'found' : 'none'} · face ${frame.face ? 'found' : 'none'} · ` +
            `hands found ${lastHands.filter(Boolean).length} · ` +
            `${count('observed')} observed, ${count('persisted')} persisted, ${count('inferred')} inferred` +
            (recording ? ` · recording ${recording.length}` : ''),
    );
}

/** Lists cameras. Labels only appear once the user has allowed camera access. */
export async function listCameras(): Promise<void> {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    const devices = (await navigator.mediaDevices.enumerateDevices()).filter(({ kind }) => kind === 'videoinput');
    const chosen = camera.value;
    camera.replaceChildren(new Option('Default camera', ''));
    devices.forEach(({ deviceId, label }, i) => camera.append(new Option(label || `Camera ${i + 1}`, deviceId)));
    camera.value = devices.some(({ deviceId }) => deviceId === chosen) ? chosen : '';
}

let fileUrl: string | null = null;

function stopTracking(message: string): void {
    app.tracker?.stop();
    app.tracker = null;
    start.disabled = false;
    start.textContent = 'Start';
    start.classList.remove('running');
    for (const button of cameraButtons) button.disabled = true;
    guide.textContent = '';
    if (!fileUrl) empty.hidden = false; // a stopped camera shows black; a video keeps its last frame
    say(message);
}

async function startTracking(): Promise<void> {
    const file = source() === 'file' ? videoFile.files?.[0] : undefined;
    if (source() === 'file' && !file) {
        say('Choose a video file first');
        videoFile.focus();
        return;
    }
    if (fileUrl) URL.revokeObjectURL(fileUrl);
    fileUrl = file ? URL.createObjectURL(file) : null;
    start.disabled = true;
    say('Loading models');
    poseModel = chosenModel();
    const worker = new Worker(new URL('./tracking.worker.ts', import.meta.url));
    const chosenHalf = (half.value || null) as 'left' | 'right' | null;
    const tracker = new Tracker({
        video,
        worker,
        assetBase: new URL('mediapipe', document.baseURI).href,
        config: currentConfig(),
        onResult,
        onDelegate: (value) => (delegate = value),
        onModel: (value) => (poseModel = value),
        onCameraLost: () => stopTracking('The camera stopped. Check it is plugged in, then press Start'),
        onEnded: () => stopTracking('The video ended. Press Start to play it again'),
        ...(camera.value && { deviceId: camera.value }),
        ...(fileUrl && { file: fileUrl }),
        half: fileUrl ? null : chosenHalf,
        onError: (message) => say(`Error: ${message}`),
    });
    app.tracker = tracker;
    try {
        await tracker.start();
        overlay.width = chosenHalf ? Math.floor(video.videoWidth / 2) : video.videoWidth;
        overlay.height = video.videoHeight;
        // The overlay only lines up if the stage has the same shape as the tracked picture.
        const stage = video.parentElement!;
        stage.style.aspectRatio = `${overlay.width} / ${overlay.height}`;
        stage.dataset.half = fileUrl ? '' : chosenHalf ?? '';
        empty.hidden = true;
        selector = model.value === 'auto' ? new ModelSelector(poseModel, performance.now() / 1000) : null;
        resetSolver();
        for (const button of cameraButtons) button.disabled = false;
        start.disabled = false;
        start.textContent = 'Stop';
        start.classList.add('running');
        if (!fileUrl) await listCameras();
        await prepareFace();
    } catch (error) {
        stopTracking(`Error: ${error instanceof Error ? error.message : String(error)}`);
    }
}

start.addEventListener('click', () => (app.tracker ? stopTracking('Stopped') : void startTracking()));

// Switching source stops the old one. A video file is shown as filmed, a camera as a mirror.
for (const input of sourceInputs) {
    input.addEventListener('change', () => {
        if (app.tracker) stopTracking('Stopped');
        element('camera-fields').hidden = source() !== 'camera';
        element('file-fields').hidden = source() !== 'file';
        mirror.checked = source() === 'camera';
        applyMirror();
    });
}
videoFile.addEventListener('change', () => {
    if (app.tracker) stopTracking('Stopped');
});

for (const control of [face, hands]) control.addEventListener('change', () => app.tracker?.configure(currentConfig()));
model.addEventListener('change', () => {
    poseModel = chosenModel();
    selector = model.value === 'auto' && app.tracker ? new ModelSelector(poseModel, performance.now() / 1000) : null;
    app.tracker?.configure(currentConfig());
});
for (const control of [camera, half]) {
    control.addEventListener('change', () => {
        if (app.tracker && source() === 'camera') {
            stopTracking('Switching camera');
            void startTracking();
        }
    });
}
posture.addEventListener('change', () => app.solver.setPosture((posture.value || null) as Posture | null));
// Everyone else only shows in the camera view, so following more people switches to it.
peopleCount.addEventListener('change', () => {
    app.tracker?.configure(currentConfig());
    renderPeople();
    if (Number(peopleCount.value) > 1) viewMode.value = 'camera';
    void loadExtras();
});
element<HTMLButtonElement>('recentre').addEventListener('click', () => app.retargeter?.recentre());

const applyMirror = () => {
    video.parentElement!.classList.toggle('mirrored', mirror.checked);
    element('avatar').classList.toggle('mirrored', mirror.checked);
};
mirror.addEventListener('change', applyMirror);
applyMirror();

const debug = element<HTMLInputElement>('debug');
const applyDebug = () => {
    element('debug-view').hidden = !debug.checked;
    overlay.hidden = !debug.checked;
};
debug.addEventListener('change', applyDebug);
applyDebug();

calibrate.addEventListener('click', () => {
    estimator = new BoneLengthEstimator();
    calibrateUntil = performance.now() + CALIBRATION_SECONDS * 1000;
    calibration.textContent = 'Hold still, with your arms out';
});

// Record: the raw tracking of every frame, downloaded as a capture log to replay or score.
record.addEventListener('click', () => {
    if (!recording) {
        recording = [];
        record.textContent = 'Stop and download JSON';
        return;
    }
    const config = currentConfig();
    const meta = { model: config.model, delegate, framing: framing.value, face: config.face, hands: config.hands, width: overlay.width || video.videoWidth, height: video.videoHeight };
    saveFile(encodeCaptureLog({ kind: 'capture-log', version: 1, meta, frames: recording }), `capture-${meta.model}-${meta.framing}.json`, 'application/json');
    recording = null;
    record.textContent = 'Record';
});
