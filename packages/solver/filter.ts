// One adaptive filter for everything the solver outputs: joint rotations, the root and the fingers.
// A sample far from where the motion was heading is held back unless it persists (like the
// landmarks' velocity gate); then still means smooth, fast means follow (One Euro), and a less
// confident sample moves it less. Speed is a smoothed velocity vector, so flip-flopping reads as still.
import { JOINT_COUNT, type HandFrame, type MotionFrame } from '@/schema';
import { Quaternion, Vector3 } from 'three';

export interface FilterOptions {
    minCutoff:   number;    // Hz when still: lower is smoother
    beta:        number;    // Hz of cutoff per unit of speed (rad/s, or m/s for the root)
    speedCutoff: number;    // Hz, smoothing of the speed itself
    minWeight:   number;    // a zero-confidence sample still moves it this much, so guesses arrive slowly
    gapSeconds:  number;    // after a longer gap, snap
    gateAngle:   number;    // rad: a sample further than this from the predicted rotation is an outlier
    gateSeconds: number;    // an outlier lasting this long is real motion, and is let through
}

export const DEFAULT_FILTER: FilterOptions = {
    minCutoff:   1,
    beta:        1,
    speedCutoff: 1,
    minWeight:   0.1,
    gapSeconds:  0.5,
    gateAngle:   (30 * Math.PI) / 180,
    gateSeconds: 0.25,
};

/** Share of the way to a sample for a low-pass at `cutoff` Hz. */
const alpha = (cutoff: number, dt: number) => 1 / (1 + 1 / (2 * Math.PI * cutoff * dt));

class RotationChannel {
    private readonly rot = new Quaternion();
    private readonly speed = new Vector3();     // smoothed angular velocity, rad/s, in the joint's frame
    private outlierFor = 0;                     // seconds the samples have been outliers
    private started = false;

    update(sample: Quaternion, weight: number, dt: number, options: FilterOptions, snap: boolean): Quaternion {
        if (snap || !this.started) {
            this.started = true;
            this.rot.copy(sample);
            this.speed.set(0, 0, 0);
            this.outlierFor = 0;
            return this.rot;
        }
        const target = sample.dot(this.rot) < 0 ? new Quaternion(-sample.x, -sample.y, -sample.z, -sample.w) : sample.clone();
        const step = this.speed.length() * dt;
        const predicted = step < 1e-9 ? this.rot.clone()
            : this.rot.clone().multiply(new Quaternion().setFromAxisAngle(this.speed.clone().normalize(), step));
        if (predicted.angleTo(target) > options.gateAngle && this.outlierFor + dt < options.gateSeconds) {
            this.outlierFor += dt;
            return this.rot;
        }
        this.outlierFor = 0;
        const turn = this.rot.clone().invert().multiply(target);
        const sin = Math.hypot(turn.x, turn.y, turn.z);
        const angle = 2 * Math.atan2(sin, turn.w);
        const velocity = sin < 1e-9 ? new Vector3() : new Vector3(turn.x, turn.y, turn.z).multiplyScalar(angle / sin / dt);
        this.speed.lerp(velocity, alpha(options.speedCutoff, dt));
        const cutoff = options.minCutoff + options.beta * this.speed.length();
        this.rot.slerp(target, alpha(cutoff, dt) * Math.max(options.minWeight, weight)).normalize();
        return this.rot;
    }
}

class PositionChannel {
    private readonly pos = new Vector3();
    private readonly speed = new Vector3();     // smoothed velocity, m/s
    private started = false;

    update(sample: Vector3, dt: number, options: FilterOptions, snap: boolean): Vector3 {
        if (snap || !this.started) {
            this.started = true;
            this.pos.copy(sample);
            this.speed.set(0, 0, 0);
            return this.pos;
        }
        this.speed.lerp(sample.clone().sub(this.pos).divideScalar(dt), alpha(options.speedCutoff, dt));
        const cutoff = options.minCutoff + options.beta * this.speed.length();
        return this.pos.lerp(sample, alpha(cutoff, dt));
    }
}

/** Filters a motion frame channel by channel; the frame's confidences weigh each sample. */
export class MotionFilter {
    private readonly joints = Array.from({ length: JOINT_COUNT }, () => new RotationChannel());
    private readonly root = new PositionChannel();
    private readonly hands = { left: [] as RotationChannel[], right: [] as RotationChannel[] };
    private lastT = -Infinity;

    constructor(private readonly options: FilterOptions = DEFAULT_FILTER) {}

    apply(frame: MotionFrame): MotionFrame {
        const dt = frame.t - this.lastT;
        const snap = !(dt > 0) || dt > this.options.gapSeconds;
        this.lastT = frame.t;

        const { localRots, conf, rootPos } = frame.body;
        const rots = new Float32Array(localRots.length);
        const sample = new Quaternion();
        this.joints.forEach((channel, joint) => {
            const rot = channel.update(sample.fromArray(localRots, joint * 4), conf[joint]!, dt, this.options, snap).clone();
            if (rot.dot(sample) < 0) rot.set(-rot.x, -rot.y, -rot.z, -rot.w); // keep the solver's sign
            rot.toArray(rots, joint * 4);
        });
        const root = this.root.update(new Vector3().fromArray(rootPos), dt, this.options, snap);

        const filterHand = (hand: HandFrame | undefined, channels: RotationChannel[]): HandFrame | undefined => {
            if (!hand) return hand;
            const out = new Float32Array(hand.localRots.length);
            for (let i = 0; i * 4 < out.length; i++) {
                channels[i] ??= new RotationChannel();
                const rot = channels[i]!.update(sample.fromArray(hand.localRots, i * 4), hand.conf, dt, this.options, snap).clone();
                if (rot.dot(sample) < 0) rot.set(-rot.x, -rot.y, -rot.z, -rot.w);
                rot.toArray(out, i * 4);
            }
            return { ...hand, localRots: out };
        };
        const leftHand = filterHand(frame.leftHand, this.hands.left);
        const rightHand = filterHand(frame.rightHand, this.hands.right);

        return {
            ...frame,
            body: { ...frame.body, localRots: rots, rootPos: Float32Array.from(root.toArray()) },
            ...(leftHand && { leftHand }),
            ...(rightHand && { rightHand }),
        };
    }
}
