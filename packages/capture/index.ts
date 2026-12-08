// Capture: camera or video pictures to one CaptureFrame per person per frame.
//   detection/  running MediaPipe in a worker, and the logs of what it found
//   frame/      one person's MediaPipe output to a CaptureFrame: landmark tracking, joints, face, filters
//   track/      who is who: whole people across frames, hands to wrists, faces to bodies
//   hungarian   the matching they all use

// ---- detection ----
export { DelegateBudget, type BudgetDecision } from './detection/budget';
export {
    decodeCaptureLog,
    encodeCaptureLog,
    replayCaptureLog,
    summarizeLog,
    type CaptureLog,
    type LogFrame,
    type LogSummary,
    type Region,
} from './logging';
export {
    DEFAULT_MODEL_SELECTOR,
    initialModel,
    LIGHTER,
    ModelSelector,
    type DeviceHints,
    type ModelSelectorOptions,
} from './detection/selector';
export {
    DEFAULT_TRACKING,
    type Device,
    type FromWorker,
    type Candidate,
    type PersonResult,
    type Model,
    type Timings,
    type ToWorker,
    type TrackingConfig,
} from './detection/protocol';
export { Tracker, type TrackerOptions, type TrackerResult } from './detection/tracker';

// ---- frame ----
export {
    DEFAULT_GATE,
    DEFAULT_SMOOTHING,
    PositionFilter,
    VelocityGate,
    type SmoothingOptions,
    type VelocityGateOptions,
} from './frame/filters';
export { CapturePipeline, type RawFace, type RawFrame, type RawHand, type RawPose } from './frame/pipeline';
export {
    BODY_TRACKING,
    HAND_LANDMARK_COUNT,
    HAND_TRACKING,
    isLandmarkObserved,
    LandmarkTracker,
    POSE_LANDMARK_COUNT,
    toWorldFrame,
    wristInView,
    type TrackingOptions,
} from './frame/tracks';

// ---- tracking who is who ----
export { assign } from './hungarian';
export { matchHand2Wrist } from './track/hand';
export { matchFace2Body } from './track/face';
export {
    DEFAULT_TRACK_OPTIONS,
    PeopleTracker,
    type TrackOptions,
    type SlotAssignment,
} from './track/whole';
