// Video lab: tracks a video frame by frame, runs the live pipeline over it, and draws four panels per
// frame (tracking, camera view, characters over the video, stage). Driven through `window.lab`.
import {
    decodeCaptureLog,
    encodeCaptureLog,
    PeopleTracker,
    type CaptureLog,
    type Device,
    type PersonResult,
    type LogFrame,
    type Model,
    type RawHand,
} from '@/capture';
import { BoneLengthEstimator } from '@/solver';
import type { CaptureFrame } from '@/schema';
import { AvatarView, loadCharacter, type Character } from '@/avatar';
import { FaceDriver } from '@/face';
import { Retargeter } from '@/retarget';
import { detectVideo, once, seek as seekVideo, type DetectOptions, type Tracked } from './detect';
import { drawOthers, drawOverlay, drawPerson, drawSkeleton } from '../app/draw';
import { TrackSolver } from './solve';

export interface LabOptions {
    start: number;
    length: number;
    fps: number;
    model: Model;
    hands: boolean;
    face: boolean;
    /** Most people to follow, each with their own character. */
    people?: number;
    /** Find each person first, then pose them one at a time from a crop. */
    perPerson?: boolean;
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

export interface LabResult {
    log: string; // a capture log, for the eval tools
    frames: number;
    delegate: Device;
    seconds: number;
}

const element = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const video = element<HTMLVideoElement>('video');
const overlay = element<HTMLCanvasElement>('overlay');
const avatarCanvas = element<HTMLCanvasElement>('avatar');
const matchedCanvas = element<HTMLCanvasElement>('matched');
const front = element<HTMLCanvasElement>('front');
const side = element<HTMLCanvasElement>('side');
const out = element<HTMLCanvasElement>('out');
const status = element('status');
const say = (text: string) => (status.textContent = text);

const view = new AvatarView(avatarCanvas);
const matched = new AvatarView(matchedCanvas, { transparent: true });
const robot = () => loadCharacter(new URL('characters/robot.glb', document.baseURI).href);
const MAX_PEOPLE = 3;

/** Slot 0 with nobody in it, for a frame rebuilt from a log. */
const emptyMain = (t: number): PersonResult => ({ slot: 0, fresh: false, rawFrame: { t }, capFrame: undefined as never });
const characterReady = robot();
// One more robot per person for the camera view, since a model can only be in one scene.
const crowdReady = Promise.all(Array.from({ length: MAX_PEOPLE }, robot));

/** One followed person: their own solver, retargeter and face, rebuilt when someone new takes the slot. */
interface Person {
    retargeter: Retargeter;
    driver: FaceDriver;
    solver: TrackSolver; // their filters, solver, joint limiter and leg
}

const PEOPLE_COLOURS = ['#2f9e6e', '#d9822b', '#3a6fb0'];

function label(context: CanvasRenderingContext2D, text: string, x: number, y: number): void {
    context.font = '15px system-ui, sans-serif';
    const width = context.measureText(text).width;
    context.fillStyle = 'rgba(0, 0, 0, 0.6)';
    context.fillRect(x, y, width + 16, 24);
    context.fillStyle = '#fff';
    context.fillText(text, x + 8, y + 17);
}

function compose(): void {
    const context = out.getContext('2d')!;
    context.fillStyle = '#000';
    context.fillRect(0, 0, out.width, out.height);
    // Top left: the video with tracking. Top right: the characters seen from the video's camera.
    context.drawImage(video, 0, 0, 960, 540);
    context.drawImage(overlay, 0, 0, 960, 540);
    context.fillStyle = '#eef0ee';
    context.fillRect(960, 0, 960, 540);
    context.drawImage(matchedCanvas, 960, 0, 960, 540);
    // Bottom left: the same characters over the dimmed video, to check they land on the people.
    context.globalAlpha = 0.45;
    context.drawImage(video, 0, 540, 960, 540);
    context.globalAlpha = 1;
    context.drawImage(matchedCanvas, 0, 540, 960, 540);
    // Bottom right: the main person on the stage, and their solved skeleton.
    context.drawImage(avatarCanvas, 960, 540, 480, 540);
    context.fillStyle = '#fff';
    context.fillRect(1440, 540, 480, 540);
    context.drawImage(front, 1440, 540);
    context.drawImage(side, 1440, 810);
    context.fillStyle = '#18201d';
    context.font = '14px system-ui, sans-serif';
    context.fillText('Main person, solved skeleton: front', 1450, 560);
    context.fillText('Side', 1450, 830);
    context.fillText('green observed · blue held · orange inferred', 1450, 1068);
    label(context, 'Tracking · grey: people seen, not followed', 0, 516);
    label(context, "Every followed person, seen from the video's camera", 960, 516);
    label(context, 'The same, over the video', 0, 1056);
    label(context, 'Main person on the stage', 960, 1056);
}

async function run(options: LabOptions): Promise<LabResult> {
    const began = performance.now();
    if (!video.src) throw new Error('Choose a video first');
    if (video.readyState < 1) await once(video, 'loadedmetadata');
    const { videoWidth: width, videoHeight: height } = video;
    overlay.width = 960;
    overlay.height = Math.round((960 * height) / width);

    const character = await characterReady;
    const crowd: Character[] = await crowdReady;
    const skeletons = new BoneLengthEstimator().skeletons();
    const aspect = width / height;
    const newPerson = (): Person => {
        const retargeter = new Retargeter(character.rig, skeletons.body);
        return { retargeter, driver: new FaceDriver(), solver: new TrackSolver(skeletons, aspect) };
    };
    const facing = new Retargeter(character.rig, skeletons.body).facing;
    character.facing = facing;
    for (const one of crowd) one.facing = facing;
    view.show(character, facing);
    matched.showAll(crowd, facing);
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
        for (const { t, timings, candidates } of logged.frames.slice(0, count)) {
            results.push({ type: 'result', id: 0, people: [emptyMain(t)], timings, candidates: candidates ?? [] });
        }
    } else {
        const detected = await detectVideo(video, { start: options.start, length: options.length, fps: options.fps }, { model: options.model, hands: options.hands, face: options.face, people: options.people ?? MAX_PEOPLE, ...(options.perPerson && { perPerson: true }) } satisfies DetectOptions, (done, total, used) => say(`Tracking frame ${done} of ${total} · ${used} · ${options.model}`));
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
                timings: { ...result.timings, latency: result.timings.total },
                ...(result.candidates && { candidates: result.candidates }),
            })),
        );
    }

    // A log holds only the detections: follow people frame by frame, as the worker does live.
    const slots = Math.min(options.people ?? MAX_PEOPLE, MAX_PEOPLE);
    if (options.log) {
        const tracker = new PeopleTracker(slots);
        for (const result of results) {
            const bodies = result.candidates ?? [];
            const { t } = result.people[0]!.rawFrame;
            const mine = tracker.assign(t, bodies.map((body) => body.image));
            const seen = mine.flatMap(({ slotId: slot, bodyId, fresh }) => {
                const body = bodies[bodyId];
                return body ? [{ slot, fresh, rawFrame: { t, pose: { image: body.image, world: body.world } }, capFrame: undefined as never }] : [];
            });
            result.people = seen[0]?.slot === 0 ? seen : [emptyMain(t), ...seen];
            const followed = new Set(mine.map((a) => a.bodyId));
            result.others = bodies.filter((_, index) => !followed.has(index)).map((body) => body.image);
        }
    }
    const drawFrom = Math.round((options.drawFrom ?? 0) * options.fps);
    const drawTo = options.drawLength === undefined ? count : Math.min(count, drawFrom + Math.round(options.drawLength * options.fps));

    // Second pass: solve and draw.
    const people: (Person | null)[] = crowd.map(() => null);
    let hands: readonly (RawHand | undefined)[] = [];
    let centred = false;
    for (let i = 0; i < drawTo; i++) {
        const t = i / options.fps;
        const drawn = i >= drawFrom;
        if (drawn) await seekTo(i);
        const result = results[i]!;
        const bodies: { slot: number; frame: CaptureFrame; image?: number[] }[] = [];
        people.forEach((_, slot) => {
            const found = result.people.find((p) => p.slot === slot);
            if (!found) {
                people[slot] = null;
                matched.place(slot, null);
                return;
            }
            let person = people[slot];
            if (!person || found.fresh) person = people[slot] = newPerson();
            const { rawFrame: raw } = found;
            const { capture: frame, motion } = person.solver.step(raw, options.limit);
            bodies.push({ slot, frame, ...(raw.pose && { image: raw.pose.image }) });
            if (slot === 0) {
                frames.push({
                    ...raw,
                    timings: { ...result.timings, latency: result.timings.total },
                    ...(result.candidates && { candidates: result.candidates }),
                });
            }
            const retargeted = person.retargeter.apply(motion);
            const expression = person.driver.update(t, frame.face);
            crowd[slot]!.apply(retargeted);
            crowd[slot]!.applyFace(expression);
            matched.place(slot, person.solver.place(frame, motion, (joint) => crowd[slot]!.jointDrop(joint)));
            if (slot !== 0) return;
            // What a user does with the Recentre button once they're in place.
            if (!centred && motion.body.rootPos.some((value) => value !== 0)) {
                person.retargeter.recentre();
                centred = true;
            }
            character.apply(retargeted);
            character.applyFace(expression);
            drawSkeleton(front, skeletons.body, motion, 0);
            drawSkeleton(side, skeletons.body, motion, 2);
        });
        // Nobody to show: hide the character rather than freeze it.
        character.model.visible = !!people[0];
        if (!people[0]) {
            frames.push({
                ...result.people[0]!.rawFrame,
                timings: { ...result.timings, latency: result.timings.total },
                ...(result.candidates && { candidates: result.candidates }),
            });
            front.getContext('2d')!.clearRect(0, 0, front.width, front.height);
            side.getContext('2d')!.clearRect(0, 0, side.width, side.height);
        }

        if (!drawn) continue;
        const mainRaw = result.people[0]!.rawFrame;
        if (mainRaw.leftHand || mainRaw.rightHand) hands = [mainRaw.leftHand, mainRaw.rightHand];
        const allHands = result.people.flatMap((p) => [p.rawFrame.leftHand, p.rawFrame.rightHand]).filter((hand) => hand !== undefined);
        const main = bodies.find(({ slot }) => slot === 0);
        drawOverlay(overlay, main?.frame.body, result.people[0]?.faceLandmarks, options.hands ? (allHands.length ? allHands : hands) : []);
        for (const { slot, image } of bodies) if (image && slot !== 0) drawPerson(overlay, image, PEOPLE_COLOURS[slot % PEOPLE_COLOURS.length]!);
        drawOthers(overlay, result.others ?? []);
        view.render();
        matched.render();
        compose();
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
    })
        .then(({ frames, seconds }) => say(`Done: ${frames} frames in ${seconds.toFixed(0)} s`))
        .catch((error: unknown) => say(String(error)));
});

(window as unknown as { lab: { run: typeof run } }).lab = { run };
