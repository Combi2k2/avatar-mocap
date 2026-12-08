/**
 * The user's motion, one frame at a time. A person is a body, two hands and a face; each part with
 * bones has a skeleton (its shape, set once) and a frame (its pose now).
 * - World: metres, +Y up, +Z the way the subject faces, +X the subject's left.
 * - Quaternions: [x, y, z, w], as in glTF and three.js.
 * - Rest pose: T-pose, palms down; identity rotations give it.
 * - A joint's rotation turns everything below it.
 */

export type JointState =
    'observed' |    // the joint was measured this frame
    'inferred' |    // the joint was not measured this frame, but is estimated from its parent and children
    'persisted';    // the joint was measured recently, but not this frame; it is assumed to be unchanged

/** A joint tree in its rest pose: the person's body or hand (identity rotations), or a character's rig. */
export interface Skeleton {
    joints: readonly string[];
    parents: Int16Array;      // parent index; -1 for a root: the pelvis, or for a hand the body's wrist
    offsets: Float32Array;    // joints x 3, rest position relative to the parent; zero for a root
    restRots: Float32Array;   // joints x 4, rest rotation relative to the parent
}

export interface Skeletons {
    body: Skeleton;         // 24 joints, including the pelvis and the wrists
    leftHand: Skeleton;     // 15 finger joints; their roots hang off the body's wrist
    rightHand: Skeleton;    // 15 finger joints; measured, or typical lengths if hands weren't tracked
}

// ---- poses, one per frame ----

export interface BodyFrame {
    rootPos: Float32Array;      // 3, pelvis in world space
    localRots: Float32Array;    // 24 x 4, relative to parent, joint 0 is the root rotation
    srcs: JointState[];         // 24
    conf: Float32Array;         // 24, 0-1
}

export interface HandFrame {
    localRots: Float32Array;    // 15 x 4, relative to parent
    srcs: JointState;           // one state for the whole hand
    conf: number;               // 0-1
}

/** The face has no bones: only expression scores and the way the head faces. */
export interface FaceFrame {
    blendshapes: Float32Array;   // 52, in BLENDSHAPE_NAMES order, 0-1
    headRotation: Float32Array;  // 4, in world space, unlike joint rotations
}

/** One moment: every part seen at time t. */
export interface MotionFrame {
    t: number;  // seconds since capture started, strictly increasing
    body: BodyFrame;
    face?: FaceFrame;
    leftHand?: HandFrame;
    rightHand?: HandFrame;
}
