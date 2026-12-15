// The page side of detection: sends camera or video frames to the worker and hands back results.
import type { CameraPose } from '../motion/camera';
import {
    DEFAULT_TRACKING,
    type Device,
    type FromWorker,
    type Model,
    type PersonResult,
    type Timings,
    type ToWorker,
    type TrackingConfig,
} from './protocol';

export interface TrackerResult {
    people: PersonResult[];             // people[0] is the main person
    camera?: CameraPose;                // how the camera moved, with `still`
    others?: number[][];                // bodies seen but not followed, 33 x 4
    timings: Timings;
}

interface TrackerOptions {
    video: HTMLVideoElement;
    worker: Worker;
    assetBase: string;                  // URL of the folder holding `wasm/` and `models/`
    config?: TrackingConfig;
    deviceId?: string;
    file?: string;                      // a video URL to track instead of the camera
    half?: 'left' | 'right' | null;     // stereo camera: track this half only
    onResult:       (result: TrackerResult) => void;
    onDelegate?:    (delegate: Device) => void;
    onModel?:       (model: Model) => void;     // the requested model failed; this one is used
    onCameraLost?:  () => void;                 // e.g. unplugged
    onEnded?:       () => void;                 // the file played to its end
    onError?:       (message: string) => void;
}

/** Sends frames to the worker, dropping them while it's busy. */
export class Tracker {
    private stream: MediaStream | null = null;
    private callback = 0;                                   // the pending video frame callback
    private busy = false;                                   // the worker hasn't taken the last frame yet
    private nextId = 0;
    private firstShown: number | null = null;               // ms; `t` counts from here
    private readonly shownAt = new Map<number, number>();   // frame id to when it was shown, for latency

    constructor(private readonly options: TrackerOptions) {}

    /** Width / height of the tracked picture (half the frame for stereo). */
    get aspect(): number {
        const { videoWidth, videoHeight } = this.options.video;
        return (this.options.half ? videoWidth / 2 : videoWidth) / videoHeight;
    }

    async start(): Promise<void> {
        const { video, worker, assetBase, config = DEFAULT_TRACKING, deviceId, half, file } = this.options;
        const ready = new Promise<void>((resolve, reject) => {
            worker.onmessage = ({ data }: MessageEvent<FromWorker>) => {
                if (data.type === 'ready') {
                    this.options.onDelegate?.(data.delegate);
                    resolve();
                } else if (data.type === 'error') {
                    this.options.onError?.(data.message);
                    reject(new Error(data.message));
                } else {
                    this.receive(data);
                }
            };
        });
        this.post({ type: 'init', assetBase, config });

        if (file) {
            video.srcObject = null;
            video.src = file;
            video.onended = () => this.options.onEnded?.();
            await ready; // so none of the file plays untracked
        } else {
            this.stream = await navigator.mediaDevices.getUserMedia({
                audio: false,
                video: {
                    width: { ideal: half ? 1280 : 640 }, // stereo sends both eyes in one wide frame
                    height: { ideal: 480 },
                    frameRate: { ideal: 30, max: 30 },
                    ...(deviceId && { deviceId: { exact: deviceId } }),
                },
            });
            for (const track of this.stream.getVideoTracks()) {
                track.addEventListener('ended', () => this.options.onCameraLost?.());
            }
            video.srcObject = this.stream;
        }
        await video.play();
        await ready;
        this.callback = video.requestVideoFrameCallback((_, metadata) => this.onVideoFrame(metadata));
    }

    configure(config: TrackingConfig): void {
        this.post({ type: 'config', config });
    }

    stop(): void {
        const { video, file, worker } = this.options;
        video.cancelVideoFrameCallback(this.callback);
        this.stream?.getTracks().forEach((track) => track.stop());
        this.stream = null;
        if (file) {
            video.onended = null;
            video.pause();
        }
        worker.terminate();
    }

    private post(message: ToWorker, transfer: Transferable[] = []): void {
        this.options.worker.postMessage(message, transfer);
    }

    private receive(message: Exclude<FromWorker, { type: 'ready' | 'error' }>): void {
        switch (message.type) {
            case 'delegate':
                this.options.onDelegate?.(message.delegate);
                break;
            case 'model':
                this.options.onModel?.(message.model);
                break;
            case 'consumed':
                this.busy = false;
                this.shownAt.delete(message.id);
                break;
            case 'result': {
                const shown = this.shownAt.get(message.id) ?? performance.now();
                this.options.onResult({
                    people: message.people,
                    ...(message.camera && { camera: message.camera }),
                    ...(message.others && { others: message.others }),
                    timings: { ...message.timings, latency: performance.now() - shown },
                });
                break;
            }
        }
    }

    private onVideoFrame(metadata: VideoFrameCallbackMetadata): void {
        const { video, half } = this.options;
        this.callback = video.requestVideoFrameCallback((_, next) => this.onVideoFrame(next));
        if (this.busy) return;

        const shown = metadata.presentationTime;
        this.firstShown ??= shown;
        const t = (shown - this.firstShown) / 1000;
        const id = this.nextId++;
        const timestamp = Math.round(t * 1e6);
        let frame: VideoFrame;
        if (half) {
            const { videoWidth, videoHeight } = video;
            const width = Math.floor(videoWidth / 4) * 2; // 4:2:0 frames need even rectangle edges
            const x = half === 'left' ? 0 : videoWidth - width;
            frame = new VideoFrame(video, { timestamp, visibleRect: { x, y: 0, width, height: videoHeight - (videoHeight % 2) } });
        } else {
            frame = new VideoFrame(video, { timestamp });
        }
        this.busy = true;
        this.shownAt.set(id, shown);
        this.post({ type: 'frame', frame, t, id }, [frame]);
    }
}
