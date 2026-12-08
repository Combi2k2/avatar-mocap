import {
    L_ANKLE, L_ELBOW, L_HIP, L_KNEE, L_SHOULDER, L_WRIST,
    R_ANKLE, R_ELBOW, R_HIP, R_KNEE, R_SHOULDER, R_WRIST,
} from '@/schema';
import { assign } from '../hungarian';

// Keeps each person in their own slot across frames by matching landmark boxes on overlap.

/** Limb landmarks. */
const MAIN_POINTS = [
    L_SHOULDER, L_ELBOW, L_WRIST, L_HIP, L_KNEE, L_ANKLE,
    R_SHOULDER, R_ELBOW, R_WRIST, R_HIP, R_KNEE, R_ANKLE,
] as const;

export interface TrackOptions {
    lostSeconds: number;    // unmatched this long, a slot is freed
    minVisibility: number;  // landmarks below this stay out of the box
    minOverlap: number;     // least IoU to match a slot's box
}

export const DEFAULT_TRACK_OPTIONS: TrackOptions = {
    lostSeconds: 1,
    minVisibility: 0.5,
    minOverlap: 0.1,
};

/** Box round a person's seen landmarks, in 0-1 image units. */
interface Box {
    left: number;
    top: number;
    right: number;
    bottom: number;
    main: number;           // limb landmarks seen
}

/** `landmarks` is 33 x (x, y, z, visibility); null below 3 seen. */
function boxOf(landmarks: ArrayLike<number>, minVisibility: number): Box | null {
    const seen = (i: number) => landmarks[i * 4 + 3]! >= minVisibility;
    const box = { left: Infinity, top: Infinity, right: -Infinity, bottom: -Infinity, main: MAIN_POINTS.filter(seen).length };
    let count = 0;
    for (let i = 0; i < landmarks.length / 4; i++) {
        if (!seen(i)) continue;
        const [x, y] = [landmarks[i * 4]!, landmarks[i * 4 + 1]!];
        box.left = Math.min(box.left, x);
        box.right = Math.max(box.right, x);
        box.top = Math.min(box.top, y);
        box.bottom = Math.max(box.bottom, y);
        count++;
    }
    if (count < 3) return null;
    return box;
}

const area = (a: Box) => (a.right - a.left) * (a.bottom - a.top);
const height = (a: Box) => Math.max(a.bottom - a.top, 0.05);
const centre = (a: Box) => [(a.left + a.right) / 2, (a.top + a.bottom) / 2] as const;
const distance = (a: Box, b: Box) => Math.hypot(centre(a)[0] - centre(b)[0], centre(a)[1] - centre(b)[1]);

/** Intersection over union. */
function overlap(a: Box, b: Box): number {
    const w = Math.min(a.right, b.right) - Math.max(a.left, b.left);
    const h = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
    if (w <= 0 || h <= 0) return 0;
    return (w * h) / (area(a) + area(b) - w * h);
}

/** Large and central scores high. */
const prominence = (a: Box) => height(a) * (1 - Math.abs(centre(a)[0] - 0.5));

interface Track {
    box: Box;
    lastSeen: number;
}

/** An occupied slot this frame. */
export interface SlotAssignment {
    slotId: number;     // 0 is the main person
    bodyId: number;     // index into this frame's bodies; -1 if hidden
    fresh: boolean;     // a new person took the slot: reset their motion
}

/** Follows up to `slots` people. Slot 0 is filled whenever anyone is followed. */
export class PeopleTracker {
    private tracks: (Track | null)[];

    constructor(
        readonly slots: number,
        private readonly options: TrackOptions = DEFAULT_TRACK_OPTIONS,
    ) {
        this.tracks = Array.from({ length: slots }, () => null);
    }

    assign(t: number, people: readonly ArrayLike<number>[]): SlotAssignment[] {
        const { lostSeconds, minOverlap, minVisibility } = this.options;
        const found = people.map((landmarks) => boxOf(landmarks, minVisibility));
        // A body drawn twice (IoU >= 0.7) keeps the copy with more limbs seen.
        const boxes = found.map((box, i) => box && found.some((other, j) =>
            j !== i && other && overlap(other, box) >= 0.7 && (other.main > box.main || (other.main === box.main && j < i))) ? null : box);

        this.tracks = this.tracks.map((track) => (track && t - track.lastSeen <= lostSeconds ? track : null));

        const cost = this.tracks.map((track) => boxes.map((box) => {
            if (!track || !box) return Infinity;
            const iou = overlap(track.box, box);
            return iou >= minOverlap ? 1 - iou : Infinity;
        }));
        const slotOf = assign(cost); // body per slot, or -1

        // Free slots take the most prominent newcomers, skipping any sitting on a followed person.
        const fresh = new Set<number>();
        const taken = new Set(slotOf.filter((index) => index >= 0));
        const followed = this.tracks.flatMap((track) => (track ? [track.box] : []));
        const free = boxes
            .flatMap((box, index) => (box && !taken.has(index) ? [{ box, index }] : []))
            .filter(({ box }) => !followed.some((other) => distance(box, other) < 0.5 * height(other)))
            .sort((a, b) => prominence(b.box) - prominence(a.box));
        for (const { box, index } of free) {
            const slot = this.tracks.indexOf(null);
            if (slot < 0) break;
            this.tracks[slot] = { box, lastSeen: t };
            slotOf[slot] = index;
            fresh.add(slot);
        }

        // Empty slot 0: the most prominent follower moves up.
        if (!this.tracks[0]) {
            const others = this.tracks.flatMap((track, slot) => (track ? [slot] : []));
            const from = others.sort((a, b) => prominence(this.tracks[b]!.box) - prominence(this.tracks[a]!.box))[0];
            if (from !== undefined) {
                [this.tracks[0], this.tracks[from]] = [this.tracks[from]!, null];
                [slotOf[0], slotOf[from]] = [slotOf[from]!, -1];
                fresh.delete(from);
                fresh.add(0);
            }
        }

        return this.tracks.flatMap((track, slotId) => {
            if (!track) return [];
            const bodyId = slotOf[slotId]!;
            if (bodyId >= 0) {
                track.box = boxes[bodyId]!;
                track.lastSeen = t;
            }
            return [{ slotId, bodyId, fresh: fresh.has(slotId) }];
        });
    }

    reset(): void {
        this.tracks = this.tracks.map(() => null);
    }
}
