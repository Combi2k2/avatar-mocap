// Detection of every frame of a video file, one picture at a time: the slow half of any whole-clip
// analysis, for the lab.
import {
    DEFAULT_TRACKING,
    type Device,
    type FromWorker,
    type Model,
    type ToWorker,
} from '@/capture';

export interface DetectOptions {
    model: Model;
    /** Most people to follow. */
    people: number;
    hands: boolean;
    face: boolean;
    /** Find each person first, then pose them one at a time from a crop. */
    perPerson?: boolean;
    /** The steadier people tracker (see `PeopleTracker`). On unless false. */
    steady?: boolean;
}

export type Tracked = Extract<FromWorker, { type: 'result' }>;

export function once<T extends Event>(target: EventTarget, type: string): Promise<T> {
    return new Promise((resolve) => target.addEventListener(type, (event) => resolve(event as T), { once: true }));
}

export async function seek(video: HTMLVideoElement, time: number): Promise<void> {
    if (Math.abs(video.currentTime - time) < 1e-4) return;
    const seeked = once(video, 'seeked');
    video.currentTime = time;
    await seeked;
}

/** Starts a tracking worker and returns a function that tracks one picture. */
export async function startTracking(options: DetectOptions): Promise<{
    track: (frame: VideoFrame, t: number) => Promise<Extract<FromWorker, { type: 'result' }>>;
    delegate: () => Device;
    stop: () => void;
}> {
    const worker = new Worker(new URL('../app/tracking.worker.ts', import.meta.url));
    let delegate: Device = 'GPU';
    let waiting: ((message: Extract<FromWorker, { type: 'result' }>) => void) | null = null;
    let failed: (error: Error) => void = () => {};
    const ready = new Promise<void>((resolve, reject) => {
        worker.onmessage = ({ data }: MessageEvent<FromWorker>) => {
            if (data.type === 'ready') {
                delegate = data.delegate;
                resolve();
            } else if (data.type === 'delegate') delegate = data.delegate;
            else if (data.type === 'error') {
                // Before it's ready this fails the start; after, the frame being tracked. Never a silent hang.
                reject(new Error(data.message));
                failed(new Error(data.message));
            }
            else if (data.type === 'result') waiting?.(data);
        };
    });
    const post = (message: ToWorker, transfer: Transferable[] = []) => worker.postMessage(message, transfer);
    post({
        type: 'init',
        assetBase: new URL('mediapipe', document.baseURI).href,
        config: {
            ...DEFAULT_TRACKING,
            model: options.model,
            face: options.face,
            hands: options.hands,
            handsEvery: 1,
            people: options.people,
            ...(options.perPerson && { perPerson: true }),
            steady: options.steady !== false,
            logCandidates: true,
        },
    });
    await ready;
    let id = 0;
    return {
        track: (frame, t) =>
            new Promise((resolve, reject) => {
                waiting = resolve;
                failed = reject;
                post({ type: 'frame', frame, t, id: id++ }, [frame]);
            }),
        delegate: () => delegate,
        stop: () => worker.terminate(),
    };
}


interface DetectSection {
    start: number;
    length: number;
    fps: number;
}

/**
 * Tracks `length` seconds of a loaded video from `start`, at `fps`, and returns every frame's
 * result, each with every body found. `onProgress` is told each frame done; `signal` stops it.
 */
export async function detectVideo(
    video: HTMLVideoElement,
    section: DetectSection,
    options: DetectOptions,
    onProgress: (done: number, count: number, delegate: Device) => void = () => {},
    signal?: AbortSignal,
): Promise<{ results: Tracked[]; delegate: Device }> {
    const count = Math.floor(section.length * section.fps);
    const tracker = await startTracking(options);
    const results: Tracked[] = [];
    try {
        for (let i = 0; i < count; i++) {
            signal?.throwIfAborted();
            const t = i / section.fps;
            // Half a frame in, so rounding never lands on the previous picture.
            await seek(video, section.start + t + 0.5 / section.fps);
            results.push(await tracker.track(new VideoFrame(video, { timestamp: Math.round(t * 1e6) }), t));
            onProgress(i + 1, count, tracker.delegate());
        }
        return { results, delegate: tracker.delegate() };
    } finally {
        tracker.stop();
    }
}
