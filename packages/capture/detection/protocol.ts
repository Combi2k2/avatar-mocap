// Messages between the page and the detection worker.
import type { CaptureFrame } from '@/schema';
import type { RawFrame } from '../frame/pipeline';
import type { CameraPose } from '../motion/camera';

export type Model = 'lite' | 'full' | 'heavy';
export type Device = 'GPU' | 'CPU';

/** Per-frame cost in ms; a step that didn't run is 0. */
export interface Timings {
    pose: number;
    face: number;
    hands: number;
    total: number;              // all worker time, smoothing included
    latency: number;            // frame shown to result back on the page
}

/** A body MediaPipe found, before tracking. */
export interface Candidate {
    image: number[];            // 33 x (x, y, z, visibility)
    world: number[];            // 33 x (x, y, z)
    boxes?: number[];           // per-person crop: [x, y, w, h], 0-1 image units
    score?: number;             // person detector's score, 0-1
}

export interface TrackingConfig {
    model: Model;
    face: boolean;
    hands: boolean;
    faceEvery: number;          // run face detection every Nth frame
    handsEvery: number;         // likewise for hands
    people?: number;            // most people followed; slot 0 is the main, recorded one
    perPerson?: boolean;        // pose each person from a crop: better in crowds and hard light, slower
    steady?: boolean;           // the steadier people tracker (motion prediction, ghost and bystander filters); on unless false
    still?: boolean;            // follow the camera's own motion, to take it out; off unless true
    logCandidates?: boolean;    // send every detected body, for the lab's log
}

export const DEFAULT_TRACKING: TrackingConfig = {
    model:      'full',
    face:       true,
    hands:      false,
    faceEvery:  1,
    handsEvery: 2,
    people:     1,
};

/** A slot in a `result`: every followed slot, and slot 0 always. */
export interface PersonResult {
    slot: number;               // 0 is the main person
    fresh: boolean;             // a new person took the slot: reset their motion
    rawFrame: RawFrame;         // detections, before smoothing
    capFrame: CaptureFrame;     // smoothed
    faceLandmarks?: number[];   // 478 x 3; not logged
}

export type ToWorker =
    | { type: 'init';   assetBase: string; config: TrackingConfig }
    | { type: 'config'; config: TrackingConfig }
    | { type: 'frame';  frame: VideoFrame | ImageBitmap; t: number; id: number };

export type FromWorker =
    | { type: 'model';    model: Model }        // the requested model failed to load; this one is used
    | { type: 'error';    message: string }
    | { type: 'ready';    delegate: Device }
    | { type: 'delegate'; delegate: Device }
    | { type: 'consumed'; id: number }
    | {
        type: 'result';
        id: number;
        people: PersonResult[];                 // in slot order; people[0] is slot 0
        camera?: CameraPose;                    // with `still`
        others?: number[][];                    // bodies seen but not followed, 33 x 4; not logged
        candidates?: Candidate[];               // with `logCandidates`
        timings: Omit<Timings, 'latency'>;      // the page adds latency
    };
