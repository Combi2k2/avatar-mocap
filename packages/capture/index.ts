// Capture: camera or video pictures to one CaptureFrame per person per frame.
//   detection/  running MediaPipe in a worker, and the logs of what it found
//   frame/      one person's MediaPipe output to a CaptureFrame: landmark tracking, joints, face, filters
//   motion/     the camera's own motion, to take it out
//   track/      who is who: whole people across frames, hands to wrists, faces to bodies
//   hungarian   the matching they all use

// ---- detection ----
export {
    decodeCaptureLog,
    encodeCaptureLog,
    summarizeLog,
    type CaptureLog,
    type LogFrame,
    type LogSummary,
    type Region,
} from './logging';
export { initialModel, ModelSelector } from './detection/selector';
export {
    DEFAULT_TRACKING,
    type Device,
    type FromWorker,
    type Model,
    type PersonResult,
    type ToWorker,
    type TrackingConfig,
} from './detection/protocol';
export { Tracker, type TrackerResult } from './detection/tracker';

// ---- frame ----
export { CapturePipeline, type RawFrame, type RawHand } from './frame/pipeline';
export { isLandmarkObserved } from './frame/tracks';

// ---- the camera's own motion ----
export { CameraMotion, MOTION_WIDTH, type CameraPose } from './motion/camera';
export { openCvReady, PictureReader } from './motion/load';
export { areaOf, inFirst, StillView } from './motion/still';

// ---- tracking who is who ----
export { PeopleTracker } from './track/whole';
