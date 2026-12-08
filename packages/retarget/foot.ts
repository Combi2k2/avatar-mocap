import { MathUtils, Quaternion, Vector3 } from 'three';

export interface FootPoseOptions {
    downHeight: number;    // leg lengths above the floor: lower than this, the foot is down
    upHeight: number;      // higher than this, it's up again (the gap stops flicker)
    flatTolerance: number; // radians: a foot down but tilted more than this is left as measured
    flatSeconds: number;   // easing time, in and out of flat
    gapSeconds: number;    // after a longer gap between frames, no easing
}

export const DEFAULT_FOOT_POSE: FootPoseOptions = {
    downHeight: 0.05,
    upHeight: 0.1,
    flatTolerance: (75 * Math.PI) / 180,
    flatSeconds: 0.08,
    gapSeconds: 0.5,
};

const UP = new Vector3(0, 1, 0);

/** The foot lying flat, pointing the same way: its turn about the vertical only. */
function flatten(rotation: Quaternion): Quaternion {
    const forward = new Vector3(0, 0, 1).applyQuaternion(rotation);
    return new Quaternion().setFromAxisAngle(UP, Math.atan2(forward.x, forward.z));
}

/** How far a foot is tilted from flat, in radians. */
function tilt(rotation: Quaternion): number {
    return UP.angleTo(UP.clone().applyQuaternion(rotation));
}

/** Lays a foot that is down on the floor flat, since the detector reports it toe down. It may still slide or turn. */
export class FootPose {
    private lastT = -Infinity;
    private down = false;
    private flat = 0; // 0 as measured, 1 flat; eases towards `down`

    constructor(private readonly options = DEFAULT_FOOT_POSE) {}

    /** The foot's rotation to show, from its measured world rotation and its height in leg lengths (null if unseen). */
    update(t: number, measured: Quaternion, height: number | null): Quaternion {
        const { downHeight, upHeight, flatTolerance, flatSeconds, gapSeconds } = this.options;
        const dt = t - this.lastT;
        this.lastT = t;
        this.down = height !== null && height < (this.down ? upHeight : downHeight);
        const ease = dt > 0 && dt <= gapSeconds ? 1 - Math.exp(-dt / flatSeconds) : 1;
        this.flat += ((this.down ? 1 : 0) - this.flat) * ease;
        // Fade out over the last fifth of the tolerance, so a foot on tiptoe stays on tiptoe.
        const amount = this.flat * (1 - MathUtils.smoothstep(tilt(measured), flatTolerance * 0.8, flatTolerance));
        return amount > 0 ? measured.clone().slerp(flatten(measured), amount) : measured.clone();
    }
}
