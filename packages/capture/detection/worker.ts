// Frames stay in this worker; only numbers go back to the page. Classic worker: tasks-vision
// 0.10.21 loads its WASM with importScripts.
import { CapturePipeline, type RawFrame } from '../frame/pipeline';
import { wristInView } from '../frame/tracks';
import { matchFace2Body } from '../track/face';
import { matchHand2Wrist } from '../track/hand';
import { PeopleTracker } from '../track/whole';
import { posePeople, wholeFrame, xyz } from './bodies';
import { DelegateBudget } from './budget';
import { ModelSet, slotsOf } from './models';
import type { Device, FromWorker, PersonResult, ToWorker, TrackingConfig } from './protocol';

const scope = self as unknown as {
    postMessage(message: FromWorker): void;
    onmessage: ((event: { data: ToWorker }) => void) | null;
};

let models: ModelSet;
let config: TrackingConfig;
let budget = new DelegateBudget();
let tracker = new PeopleTracker(1);
let pipelines = [new CapturePipeline()];    // one per slot
let frameCount = 0;
let lastTimestamp = -1;

async function configure(next: TrackingConfig): Promise<void> {
    const { config: used, rebuilt } = await models.apply(config, next);
    if (used.model !== next.model) scope.postMessage({ type: 'model', model: used.model });
    config = used;
    if (rebuilt) {
        tracker = new PeopleTracker(slotsOf(config));
        pipelines = Array.from({ length: slotsOf(config) }, () => new CapturePipeline());
        budget = new DelegateBudget();
    }
}

async function setDelegate(next: Device): Promise<void> {
    await models.setDelegate(next);
    scope.postMessage({ type: 'delegate', delegate: next });
}

/** Adds each person's face in place. Returns face landmarks by slot and the time taken. */
function addFaces(frame: VideoFrame | ImageBitmap, timestamp: number, raws: (RawFrame | null)[], bodies: number) {
    const start = performance.now();
    const result = models.face!.detectForVideo(frame, timestamp);
    const faces = result.faceLandmarks.map(xyz);
    const landmarks: (number[] | undefined)[] = [];
    const give = (slot: number, which: number) => {
        const matrix = result.facialTransformationMatrixes[which]?.data;
        const categories = result.faceBlendshapes[which]?.categories;
        if (!matrix || !categories) return;
        landmarks[slot] = faces[which];
        raws[slot]!.face = { blendshapes: categories, matrix: [...matrix] };
    };
    matchFace2Body(faces, raws.map((raw) => raw?.pose?.image)).forEach((which, slot) => {
        if (raws[slot] && which >= 0) give(slot, which);
    });
    // No body in view (a close-up): the face is the main person's.
    if (bodies === 0 && faces.length > 0) give(0, 0);
    return { landmarks, ms: performance.now() - start };
}

/** Adds each person's hands in place. Returns the time taken. */
function addHands(frame: VideoFrame | ImageBitmap, timestamp: number, raws: (RawFrame | null)[]): number {
    const start = performance.now();
    const result = models.hands!.detectForVideo(frame, timestamp);
    const hands = result.landmarks.map((points, i) => {
        const world = result.worldLandmarks[i];
        return {
            handedness: result.handedness[i]?.[0]?.categoryName ?? '',
            score: result.handedness[i]?.[0]?.score ?? 0,
            image: xyz(points),
            ...(world && { world: xyz(world) }),
        };
    });
    matchHand2Wrist(hands, raws.map((raw) => raw?.pose?.image)).forEach(({ left, right }, slot) => {
        const raw = raws[slot];
        if (raw && left) raw.leftHand = left;
        if (raw && right) raw.rightHand = right;
    });
    return performance.now() - start;
}

async function track(frame: VideoFrame | ImageBitmap, t: number, id: number): Promise<void> {
    const timestamp = Math.max(lastTimestamp + 1, Math.round(t * 1000)); // MediaPipe needs them strictly increasing
    lastTimestamp = timestamp;
    const index = frameCount++;
    const start = performance.now();

    // 1. Bodies, and who is who.
    const found = config.perPerson ? posePeople(models, frame, config) : wholeFrame(models, frame, timestamp);
    const poseMs = performance.now() - start;
    const assignments = tracker.assign(t, found.map((body) => body.image));
    const bySlot = pipelines.map((_, slot) => assignments.find((a) => a.slotId === slot));
    // A raw frame per seen person; slot 0 always has one.
    const raws = bySlot.map((a, slot): RawFrame | null => {
        const body = a && a.bodyId >= 0 ? found[a.bodyId] : undefined;
        return body ? { t, pose: { image: body.image, world: body.world } } : slot === 0 ? { t } : null;
    });

    // 2. Faces to bodies, hands to wrists.
    const faces = models.face && index % config.faceEvery === 0 ? addFaces(frame, timestamp, raws, found.length) : { landmarks: [], ms: 0 };
    const anyWrist = found.length === 0 || raws.some((raw) => wristInView(raw?.pose?.image));
    const handsMs = models.hands && index % config.handsEvery === 0 && anyWrist ? addHands(frame, timestamp, raws) : 0;
    const inference = performance.now() - start;

    // 3. Smooth each slot. A hidden person gets an empty frame, so their character holds its pose.
    const people: PersonResult[] = [];
    bySlot.forEach((a, slot) => {
        if (a?.fresh) pipelines[slot] = new CapturePipeline();
        const rawFrame = raws[slot] ?? (a ? { t } : null);
        if (!rawFrame) return;
        const capFrame = pipelines[slot]!.process(rawFrame);
        const landmarks = faces.landmarks[slot];
        people.push({ slot, fresh: !!a?.fresh, rawFrame, capFrame, ...(landmarks && { faceLandmarks: landmarks }) });
    });

    // 4. Send it.
    const taken = new Set(assignments.map((a) => a.bodyId));
    const others = found.filter((_, i) => !taken.has(i)).map((body) => body.image);
    scope.postMessage({
        type: 'result',
        id,
        people,
        ...(config.logCandidates && { candidates: found }),
        ...(others.length > 0 && { others }),
        timings: { pose: poseMs, face: faces.ms, hands: handsMs, total: performance.now() - start },
    });

    // 5. GPU or CPU; per-person posing is slow by choice, so it's exempt.
    const decision = config.perPerson ? null : budget.sample(inference, performance.now());
    try {
        if (decision === 'tryCPU') await setDelegate('CPU');
        if (decision === 'restoreGPU') await setDelegate('GPU');
    } catch {
        await setDelegate('GPU');
        budget.failed(performance.now());
    }
}

async function handle(message: ToWorker): Promise<void> {
    if (message.type === 'init') {
        models = await ModelSet.load(message.assetBase);
        try {
            await configure(message.config);
        } catch {
            models.delegate = 'CPU';
            await configure(message.config);
        }
        scope.postMessage({ type: 'ready', delegate: models.delegate });
    } else if (message.type === 'configure') {
        await configure(message.config);
    } else if (message.type === 'findFace') {
        const landmarks = await models.findFace(message.image);
        message.image.close();
        scope.postMessage({ type: 'faceFound', landmarks });
    } else {
        try {
            await track(message.frame, message.t, message.id);
        } finally {
            message.frame.close();
            scope.postMessage({ type: 'consumed', id: message.id });
        }
    }
}

// One at a time, so a frame can't run while a model is being rebuilt.
let queue = Promise.resolve();
scope.onmessage = ({ data }) => {
    queue = queue
        .then(() => handle(data))
        .catch((error: unknown) => scope.postMessage({ type: 'error', message: String(error) }));
};
