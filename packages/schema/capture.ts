import type { FaceFrame } from './types';

/** One camera frame as measured: positions, not rotations. 3D is pelvis-centred, in the world frame. */

/** MediaPipe points: 33 for the body, 21 for a hand. */
export interface Landmarks {
    pos3d: Float32Array;    // n x 3, metres
    pos2d: Float32Array;    // n x 2, 0-1 in the image
    conf: Float32Array;     // n, 0-1
    observed: Uint8Array;   // n, 1 if confident, in the picture, and not held back as a jump
}

export interface CaptureBody {
    landmarks: Landmarks;       // 33
    joints: {                   // our 24, derived from landmarks
        pos3d: Float32Array;    // 24 x 3
        conf: Float32Array;     // 24, weakest source landmark
        observed: Uint8Array;   // 24, 1 if every source is seen
    };
}

export interface CaptureHand {
    landmarks: Landmarks;   // 21, hand-centred; conf is the whole hand's score
}

export interface CaptureFrame {
    t: number;                  // seconds
    body?: CaptureBody;
    face?: FaceFrame;
    leftHand?: CaptureHand;     // hands may skip frames
    rightHand?: CaptureHand;
}

/** MediaPipe Pose landmark indices: 33 in all, these are the ones we read. */
export const NOSE       = 0;
export const L_EAR      = 7;
export const R_EAR      = 8;
export const L_SHOULDER = 11;
export const R_SHOULDER = 12;
export const L_ELBOW    = 13;
export const R_ELBOW    = 14;
export const L_WRIST    = 15;
export const R_WRIST    = 16;
export const L_PINKY    = 17;
export const R_PINKY    = 18;
export const L_INDEX    = 19;
export const R_INDEX    = 20;
export const L_HIP      = 23;
export const R_HIP      = 24;
export const L_KNEE     = 25;
export const R_KNEE     = 26;
export const L_ANKLE    = 27;
export const R_ANKLE    = 28;
export const L_HEEL     = 29;
export const R_HEEL     = 30;
export const L_FOOT     = 31;
export const R_FOOT     = 32;
