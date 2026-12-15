// Video lab: tracks a video frame by frame, runs the live pipeline over it, and draws two panels per
// frame: tracking, and the characters seen from the video's camera, stacked for a wide video and side by side
// for a tall one. Driven through `window.lab`.
import {
    areaOf,
    CameraMotion,
    decodeCaptureLog,
    encodeCaptureLog,
    inFirst,
    MOTION_WIDTH,
    openCvReady,
    PeopleTracker,
    PictureReader,
    StillView,
    type CameraPose,
    type CaptureLog,
    type Device,
    type PersonResult,
    type LogFrame,
    type Model,
    type RawHand,
} from '@/capture';
import { BoneLengthEstimator } from '@/solver';
import type { CaptureFrame } from '@/schema';
import { AvatarView, loadCharacter } from '@/avatar';
import { FaceDriver } from '@/face';
import { Retargeter } from '@/retarget';
import { detectVideo, once, seek as seekVideo, type DetectOptions, type Tracked } from './detect';
import { drawOverlay, drawPeople } from '../app/draw';
import { TrackSolver } from './solve';

interface LabOptions {
    start: number;
    length: number;
    fps: number;
    model: Model;
    hands: boolean;
    face: boolean;
    /** With no face, turn the head from the ears and nose. On unless false. */
    head?: boolean;
    /** Most people to follow, each with their own character. */
    people?: number;
    /** Each person's character file, by slot, repeating; the robot if none. */
    characters?: string[];
    /** Find each person first, then pose them one at a time from a crop. */
    perPerson?: boolean;
    /** The steadier people tracker (see `PeopleTracker`). On unless false. */
    steady?: boolean;
    /** Take the camera's own motion out of where the characters stand. Off unless true. */
    still?: boolean;
    /** A `trackOnly` log of the same section, to redo everything after detection (no hands or face). */
    log?: string;
    /** Draw only this part, seconds into the section; the rest is still solved. */
    drawFrom?: number;
    drawLength?: number;
    /** Keep joints from turning faster than a body can (see `MotionLimiter`). On unless false. */
    limit?: boolean;
    /** Stop after tracking and return the log of every detected body, with no pictures: the slow half, done once. */
    trackOnly?: boolean;
    /** Called with each finished picture. Awaited, so a slow consumer slows the run. */
    onFrame?: (index: number, jpeg: string) => Promise<void> | void;
}

interface LabResult {
    log: string; // a capture log, for the eval tools
    frames: number;
    delegate: Device;
    seconds: number;
}

const element = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const video = element<HTMLVideoElement>('video');
const overlay = element<HTMLCanvasElement>('overlay');
const matchedCanvas = element<HTMLCanvasElement>('matched');
const out = element<HTMLCanvasElement>('out');
const status = element('status');
const say = (text: string) => (status.textContent = text);

const matched = new AvatarView(matchedCanvas, { transparent: true });
const ROBOT = new URL('characters/robot.glb', document.baseURI).href;
const MAX_PEOPLE = 3;

/** Slot 0 with nobody in it, for a frame rebuilt from a log. */
const emptyMain = (t: number): PersonResult => ({ slot: 0, fresh: false, rawFrame: { t }, capFrame: undefined as never });

/** One followed person: their own solver, retargeter and face, rebuilt when someone new takes the slot. */
interface Person {
    retargeter: Retargeter;
    driver: FaceDriver;
    solver: TrackSolver; // their filters, solver, joint limiter and leg
}

function label(context: CanvasRenderingContext2D, text: string, x: number, y: number): void {
    context.font = '15px system-ui, sans-serif';
    const width = context.measureText(text).width;
    context.fillStyle = 'rgba(0, 0, 0, 0.6)';
    context.fillRect(x, y, width + 16, 24);
    context.fillStyle = '#fff';
    context.fillText(text, x + 8, y + 17);
}

/** Loads OpenCV the first time it is needed. */
async function loadOpenCv() {
    if (!('cv' in globalThis)) {
        const script = document.createElement('script');
        script.src = new URL('opencv/opencv.js', document.baseURI).href;
        const loaded = once(script, 'load');
        document.head.append(script);
        await loaded;
    }
    return openCvReady();
}

/** The edge of the video's picture, where it lies in the still view. */
function drawPicture(context: CanvasRenderingContext2D, { width, height, x, y }: Layout, show: (x: number, y: number) => [number, number]): void {
    context.save();
    context.beginPath();
    context.rect(x, y, width, height);
    context.clip();
    context.beginPath();
    for (const [u, v] of [[0, 0], [1, 0], [1, 1], [0, 1]] as const) {
        const [px, py] = show(u, v);
        context.lineTo(x + px * width, y + py * height);
    }
    context.closePath();
    context.fillStyle = '#ffffff';
    context.fill();
    context.strokeStyle = '#9aa39d';
    context.lineWidth = 2;
    context.stroke();
    context.restore();
}

/** Each panel's size, and where the second one goes. */
interface Layout {
    width: number;
    height: number;
    x: number;
    y: number;
}

function layOut(videoWidth: number, videoHeight: number): Layout {
    const even = (value: number) => 2 * Math.round(value / 2);
    if (videoHeight > videoWidth) {
        const width = even((1080 * videoWidth) / videoHeight);
        return { width, height: 1080, x: width, y: 0 };
    }
    const height = even((960 * videoHeight) / videoWidth);
    return { width: 960, height, x: 0, y: height };
}

function compose(layout: Layout, show: ((x: number, y: number) => [number, number]) | null): void {
    const { width, height, x, y } = layout;
    const context = out.getContext('2d')!;
    context.drawImage(video, 0, 0, width, height);
    context.drawImage(overlay, 0, 0, width, height);
    context.fillStyle = '#eef0ee';
    context.fillRect(x, y, width, height);
    if (show) drawPicture(context, layout, show);
    context.drawImage(matchedCanvas, x, y, width, height);
    label(context, 'Tracking · grey: people seen, not followed', 0, height - 24);
    label(context, show ? "Camera motion removed · white: the video's picture" : "Every followed person, seen from the video's camera", x, y + height - 24);
}

async function run(options: LabOptions): Promise<LabResult> {
    const began = performance.now();
    if (!video.src) throw new Error('Choose a video first');
    if (video.readyState < 1) await once(video, 'loadedmetadata');
    const { videoWidth: width, videoHeight: height } = video;
    const layout = layOut(width, height);
    overlay.width = layout.width;
    overlay.height = layout.height;
    matchedCanvas.style.width = `${layout.width}px`;
    matchedCanvas.style.height = `${layout.height}px`;
    out.width = layout.x + layout.width;
    out.height = layout.y + layout.height;

    // One character per person.
    const urls = options.characters?.length ? options.characters : [ROBOT];
    const crowd = await Promise.all(Array.from({ length: MAX_PEOPLE }, (_, slot) => loadCharacter(urls[slot % urls.length]!)));
    const skeletons = new BoneLengthEstimator().skeletons();
    const aspect = width / height;
    for (const one of crowd) one.facing = new Retargeter(one.rig, skeletons.body).facing;
    const newPerson = (slot: number): Person => {
        const retargeter = new Retargeter(crowd[slot]!.rig, skeletons.body);
        return { retargeter, driver: new FaceDriver(), solver: new TrackSolver(skeletons, aspect, options.head) };
    };
    matched.show(crowd);
    matched.setMode('camera', aspect);
    const frames: LogFrame[] = [];
    const count = Math.floor(options.length * options.fps);
    const seekTo = (i: number) =>
        // Half a frame in, so rounding never lands on the previous picture.
        seekVideo(video, options.start + i / options.fps + 0.5 / options.fps);

    // First pass: detect every frame. Each frame is then handled with only the frames before it.
    const results: Tracked[] = [];
    let delegate: Device = 'GPU';
    if (options.log) {
        const logged = decodeCaptureLog(options.log);
        delegate = logged.meta.delegate;
        if (logged.frames.length < count) throw new Error(`The log holds ${logged.frames.length} frames, and this section is ${count}`);
        for (const { t, perf, cands } of logged.frames.slice(0, count)) {
            results.push({ type: 'result', id: 0, people: [emptyMain(t)], timings: perf, candidates: cands ?? [] });
        }
    } else {
        const detected = await detectVideo(video, { start: options.start, length: options.length, fps: options.fps }, { model: options.model, hands: options.hands, face: options.face, people: options.people ?? MAX_PEOPLE, ...(options.perPerson && { perPerson: true }), steady: options.steady !== false } satisfies DetectOptions, (done, total, used) => say(`Tracking frame ${done} of ${total} · ${used} · ${options.model}`));
        results.push(...detected.results);
        delegate = detected.delegate;
    }

    const logOf = (logged: LogFrame[]): LabResult => {
        const log: CaptureLog = {
            kind: 'capture-log',
            version: 1,
            meta: { model: options.model, delegate, framing: 'video', face: options.face, hands: options.hands, width, height },
            frames: logged,
        };
        return { log: encodeCaptureLog(log), frames: count, delegate, seconds: (performance.now() - began) / 1000 };
    };
    if (options.trackOnly) {
        return logOf(
            results.map((result) => ({
                ...result.people[0]!.rawFrame,
                perf: { ...result.timings, latency: result.timings.total },
                ...(result.candidates && { cands: result.candidates }),
            })),
        );
    }

    // A log holds only the detections: follow people frame by frame, as the worker does live.
    const slots = Math.min(options.people ?? MAX_PEOPLE, MAX_PEOPLE);
    if (options.log) {
        const tracker = new PeopleTracker(slots);
        tracker.setSteady(options.steady !== false);
        for (const result of results) {
            const bodies = result.candidates ?? [];
            const { t } = result.people[0]!.rawFrame;
            const mine = tracker.assign(t, bodies.map((body) => body.image));
            // A followed person with no body this frame gets an empty frame, so their character holds, as the worker does.
            const seen = mine.map(({ slotId: slot, bodyId, fresh }) => {
                const body = bodies[bodyId];
                return { slot, fresh, rawFrame: body ? { t, pose: body } : { t }, capFrame: undefined as never };
            });
            result.people = seen[0]?.slot === 0 ? seen : [emptyMain(t), ...seen];
            const followed = new Set(mine.map((a) => a.bodyId));
            result.others = bodies.filter((_, index) => !followed.has(index)).map((body) => body.image);
        }
    }
    const drawFrom = Math.round((options.drawFrom ?? 0) * options.fps);
    const drawTo = options.drawLength === undefined ? count : Math.min(count, drawFrom + Math.round(options.drawLength * options.fps));

    // The camera's motion over the whole clip, and the one view that holds everyone's walk in it.
    const cameras: CameraPose[] = [];
    let still: StillView | null = null;
    if (options.still) {
        const motion = new CameraMotion((await loadOpenCv()).cv);
        const reader = new PictureReader();
        const points: [number, number][] = [];
        for (let i = drawFrom; i < drawTo; i++) {
            await seekTo(i);
            const result = results[i]!;
            const bodies = result.candidates ?? result.people.flatMap(({ rawFrame }) => rawFrame.pose ?? []);
            const camera = cameras[i] = motion.update(reader.read(video, MOTION_WIDTH, aspect), bodies.map((body) => body.image));
            for (const { rawFrame: { pose } } of result.people) {
                if (pose) points.push(...inFirst(camera.toFirst, pose.image));
            }
            say(`Camera motion, frame ${i + 1} of ${drawTo}`);
        }
        motion.reset();
        still = new StillView(areaOf(points));
    }

    // Second pass: solve and draw.
    const people: (Person | null)[] = crowd.map(() => null);
    let hands: readonly (RawHand | undefined)[] = [];
    let centred = false;
    for (let i = 0; i < drawTo; i++) {
        const t = i / options.fps;
        const drawn = i >= drawFrom;
        if (drawn) await seekTo(i);
        const result = results[i]!;
        const show = still && cameras[i] ? still.show(cameras[i]!.toFirst) : null;
        const bodies: { slot: number; frame: CaptureFrame; image?: number[] }[] = [];
        people.forEach((_, slot) => {
            const found = result.people.find((p) => p.slot === slot);
            if (!found) {
                people[slot] = null;
                matched.place(slot, null);
                return;
            }
            let person = people[slot];
            if (!person || found.fresh) person = people[slot] = newPerson(slot);
            const { rawFrame: raw } = found;
            const { capture: frame, motion } = person.solver.step(raw, options.limit);
            bodies.push({ slot, frame, ...(raw.pose && { image: raw.pose.image }) });
            if (slot === 0) {
                frames.push({
                    ...raw,
                    perf: { ...result.timings, latency: result.timings.total },
                    ...(result.candidates && { cands: result.candidates }),
                });
            }
            const retargeted = person.retargeter.apply(motion);
            const expression = person.driver.update(t, frame.face);
            crowd[slot]!.apply(retargeted);
            crowd[slot]!.applyFace(expression);
            if (frame.body) matched.place(slot, person.solver.place(frame, show ?? undefined)); // a detector blink keeps the last place
            // What a user does with the Recentre button once they're in place.
            if (slot === 0 && !centred && motion.body.rootPos.some((value) => value !== 0)) {
                person.retargeter.recentre();
                centred = true;
            }
        });
        if (!people[0]) {
            frames.push({
                ...result.people[0]!.rawFrame,
                perf: { ...result.timings, latency: result.timings.total },
                ...(result.candidates && { cands: result.candidates }),
            });
        }

        if (!drawn) continue;
        const mainRaw = result.people[0]!.rawFrame;
        if (mainRaw.leftHand || mainRaw.rightHand) hands = [mainRaw.leftHand, mainRaw.rightHand];
        const allHands = result.people.flatMap((p) => [p.rawFrame.leftHand, p.rawFrame.rightHand]).filter((hand) => hand !== undefined);
        const main = bodies.find(({ slot }) => slot === 0);
        drawOverlay(overlay, main?.frame.body, result.people[0]?.faceLandmarks, options.hands ? (allHands.length ? allHands : hands) : []);
        drawPeople(overlay, bodies, result.others);
        matched.render();
        compose(layout, show);
        if (options.onFrame) await options.onFrame(i - drawFrom, out.toDataURL('image/jpeg', 0.88));
        say(`Frame ${i + 1} of ${count} · ${delegate} · ${options.model}`);
    }

    return logOf(frames);
}

element<HTMLInputElement>('file').addEventListener('change', (event) => {
    const file = (event.target as HTMLInputElement).files?.[0];
    if (!file) return;
    video.src = URL.createObjectURL(file);
    say(`Loaded ${file.name}`);
});

element('run').addEventListener('click', () => {
    const number = (id: string) => Number(element<HTMLInputElement>(id).value);
    void run({
        start: number('start'),
        length: number('length'),
        fps: number('fps'),
        model: element<HTMLSelectElement>('model').value as Model,
        hands: element<HTMLInputElement>('hands').checked,
        face: element<HTMLInputElement>('face').checked,
        still: element<HTMLInputElement>('still').checked,
    })
        .then(({ frames, seconds }) => say(`Done: ${frames} frames in ${seconds.toFixed(0)} s`))
        .catch((error: unknown) => say(String(error)));
});

(window as unknown as { lab: { run: typeof run } }).lab = { run };
