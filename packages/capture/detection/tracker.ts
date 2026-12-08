// The page side of detection: sends camera or video frames to the worker and hands back results.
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
    people: PersonResult[];     // people[0] is the main person
    timings: Timings;
}

export interface TrackerOptions {
    video: HTMLVideoElement;
    worker: Worker;
    assetBase: string;  // URL of the folder holding `wasm/` and `models/`
    config?: TrackingConfig;
    onResult: (result: TrackerResult) => void;
    onDelegate?: (delegate: Device) => void;
    onModel?: (model: Model) => void;
    onCameraLost?: () => void;          // e.g. unplugged
    deviceId?: string;
    file?: string;                      // a video URL to track instead of the camera
    onEnded?: () => void;               // the file played to its end
    half?: 'left' | 'right' | null;     // stereo camera: track this half only
    onError?: (message: string) => void;
}

/** Sends frames to the worker, dropping them while it's busy. */
export class Tracker {
    private config: TrackingConfig;
    private stream: MediaStream | null = null;
    private callback = 0;
    private busy = false;
    private nextId = 0;
    private readonly faceSearches: ((landmarks: number[] | null) => void)[] = [];
    private startTime: number | null = null;
    private readonly shownAt = new Map<number, number>();

    constructor(private readonly options: TrackerOptions) {
        this.config = options.config ?? DEFAULT_TRACKING;
    }

    async start(): Promise<void> {
        const { video, worker, assetBase } = this.options;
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
        this.post({ type: 'init', assetBase, config: this.config });

        const { deviceId, half, file } = this.options;
        if (file) {
            video.srcObject = null;
            video.src = file;
            video.onended = () => this.options.onEnded?.();
        } else {
            // Stereo sends both eyes in one wide frame.
            const width = half ? 1280 : 640;
            this.stream = await navigator.mediaDevices.getUserMedia({
                audio: false,
                video: {
                    width: { ideal: width },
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
        // A file waits for the models so none of it plays untracked.
        if (file) await ready;
        await video.play();
        await ready;
        this.callback = video.requestVideoFrameCallback((now, metadata) => this.onVideoFrame(now, metadata));
    }

    /** A face in one picture; answers come back in request order. */
    findFace(image: ImageBitmap): Promise<number[] | null> {
        return new Promise((resolve) => {
            this.faceSearches.push(resolve);
            this.post({ type: 'findFace', image }, [image]);
        });
    }

    configure(config: TrackingConfig): void {
        this.config = config;
        this.post({ type: 'configure', config });
    }

    stop(): void {
        const { video } = this.options;
        video.cancelVideoFrameCallback(this.callback);
        this.stream?.getTracks().forEach((track) => track.stop());
        this.stream = null;
        if (this.options.file) {
            video.onended = null;
            video.pause();
        }
        this.options.worker.terminate();
    }

    /** The camera stream, for recording. */
    get mediaStream(): MediaStream | null {
        return this.stream;
    }

    /** Width / height of the tracked picture (half the frame for stereo). */
    get aspect(): number {
        const { videoWidth, videoHeight } = this.options.video;
        return (this.options.half ? videoWidth / 2 : videoWidth) / videoHeight;
    }

    private halfRect(half: 'left' | 'right'): DOMRectInit {
        const { videoWidth, videoHeight } = this.options.video;
        // 4:2:0 frames need even rectangle edges.
        const width = Math.floor(videoWidth / 4) * 2;
        return { x: half === 'left' ? 0 : videoWidth - width, y: 0, width, height: videoHeight - (videoHeight % 2) };
    }

    private post(message: ToWorker, transfer: Transferable[] = []): void {
        this.options.worker.postMessage(message, transfer);
    }

    private receive(message: Exclude<FromWorker, { type: 'ready' | 'error' }>): void {
        if (message.type === 'faceFound') {
            this.faceSearches.shift()?.(message.landmarks);
        } else if (message.type === 'delegate') {
            this.options.onDelegate?.(message.delegate);
        } else if (message.type === 'model') {
            this.config = { ...this.config, model: message.model };
            this.options.onModel?.(message.model);
        } else if (message.type === 'consumed') {
            this.busy = false;
            this.shownAt.delete(message.id);
        } else {
            const shown = this.shownAt.get(message.id) ?? performance.now();
            this.options.onResult({
                people: message.people,
                timings: { ...message.timings, latency: performance.now() - shown },
            });
        }
    }

    private onVideoFrame(_now: number, metadata: VideoFrameCallbackMetadata): void {
        const { video } = this.options;
        this.callback = video.requestVideoFrameCallback((now, next) => this.onVideoFrame(now, next));
        if (this.busy) return;

        const shown = metadata.presentationTime;
        this.startTime ??= shown;
        const t = (shown - this.startTime) / 1000;
        const id = this.nextId++;
        const timestamp = Math.round(t * 1e6);
        const { half } = this.options;
        const frame = half
            ? new VideoFrame(video, { timestamp, visibleRect: this.halfRect(half) })
            : new VideoFrame(video, { timestamp });
        this.busy = true;
        this.shownAt.set(id, shown);
        this.post({ type: 'frame', frame, t, id }, [frame]);
    }
}
