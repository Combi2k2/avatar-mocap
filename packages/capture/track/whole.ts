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

interface TrackOptions {
    lostSeconds: number;    // unmatched this long, a slot is freed
    staleSeconds: number;   // unmatched this long, a newcomer may take the slot
    minVisibility: number;  // landmarks below this stay out of the box
    minOverlap: number;     // least IoU to match a slot's box
    near: number;           // or, after any overlap match, a centre this many of the box's heights away
}

const DEFAULT_TRACK_OPTIONS: TrackOptions = {
    lostSeconds: 1,
    staleSeconds: 0.25,
    minVisibility: 0.5,
    minOverlap: 0.1,
    near: 0.75,
};

/** Box round a person's seen landmarks, in 0-1 image units. */
interface Box {
    left: number;
    top: number;
    right: number;
    bottom: number;
    main: number;           // limb landmarks seen
    span: number;           // height of every landmark, seen or not: the person's size
    middle: readonly [number, number];  // centre of every landmark: where the person is, whichever parts are seen
}

/** `landmarks` is 33 x (x, y, z, visibility); null below 3 seen. */
function boxOf(landmarks: ArrayLike<number>, minVisibility: number): Box | null {
    const seen = (i: number) => landmarks[i * 4 + 3]! >= minVisibility;
    const box: Box = { left: Infinity, top: Infinity, right: -Infinity, bottom: -Infinity, main: MAIN_POINTS.filter(seen).length, span: 0, middle: [0, 0] };
    let [left, right, top, bottom, count] = [Infinity, -Infinity, Infinity, -Infinity, 0];
    for (let i = 0; i < landmarks.length / 4; i++) {
        left = Math.min(left, landmarks[i * 4]!);
        right = Math.max(right, landmarks[i * 4]!);
        top = Math.min(top, landmarks[i * 4 + 1]!);
        bottom = Math.max(bottom, landmarks[i * 4 + 1]!);
        if (!seen(i)) continue;
        const [x, y] = [landmarks[i * 4]!, landmarks[i * 4 + 1]!];
        box.left = Math.min(box.left, x);
        box.right = Math.max(box.right, x);
        box.top = Math.min(box.top, y);
        box.bottom = Math.max(box.bottom, y);
        count++;
    }
    if (count < 3) return null;
    box.span = bottom - top;
    box.middle = [(left + right) / 2, (top + bottom) / 2];
    return box;
}

const area = (a: Box) => (a.right - a.left) * (a.bottom - a.top);
const height = (a: Box) => Math.max(a.span, 0.05);
const centre = (a: Box) => a.middle;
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
interface SlotAssignment {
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
        const { lostSeconds, staleSeconds, minOverlap, minVisibility, near } = this.options;
        const found = people.map((landmarks) => boxOf(landmarks, minVisibility));
        // A body drawn twice (IoU >= 0.7) keeps the copy with more limbs seen.
        const boxes = found.map((box, i) => box && found.some((other, j) =>
            j !== i && other && overlap(other, box) >= 0.7 && (other.main > box.main || (other.main === box.main && j < i))) ? null : box);

        this.tracks = this.tracks.map((track) => (track && t - track.lastSeen <= lostSeconds ? track : null));

        const cost = this.tracks.map((track) => boxes.map((box) => {
            if (!track || !box) return Infinity;
            const iou = overlap(track.box, box);
            if (iou >= minOverlap) return 1 - iou;
            // A fast move can leave no overlap; the person is still where the slot was.
            const away = distance(track.box, box) / Math.max(height(track.box), height(box)); // one collapsed pose shrinks neither
            return away < near ? 1 + away : Infinity;
        }));
        const slotOf = assign(cost); // body per slot, or -1

        // Free slots take the most prominent newcomers, skipping any sitting on a followed person.
        const fresh = new Set<number>();
        const taken = new Set(slotOf.filter((index) => index >= 0));
        const followed = this.tracks.flatMap((track) => (track ? [track.box] : []));
        const free = boxes
            .flatMap((box, index) => (box && !taken.has(index) ? [{ box, index }] : []))
            .filter(({ box }) => !followed.some((other) => distance(box, other) < near * height(other)))
            .sort((a, b) => prominence(b.box) - prominence(a.box));
        for (const { box, index } of free) {
            // An empty slot, or else the one longest unseen, if it has been a while.
            const stale = this.tracks
                .flatMap((track, slot) => (track && slotOf[slot]! < 0 && t - track.lastSeen >= staleSeconds ? [{ slot, seen: track.lastSeen }] : []))
                .sort((a, b) => a.seen - b.seen)[0];
            const slot = this.tracks.includes(null) ? this.tracks.indexOf(null) : (stale?.slot ?? -1);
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
                const box = boxes[bodyId]!;
                track.box = { ...box, span: 0.7 * track.box.span + 0.3 * box.span }; // one collapsed pose can't shrink them
                track.lastSeen = t;
            }
            return [{ slotId, bodyId, fresh: fresh.has(slotId) }];
        });
    }

    reset(): void {
        this.tracks = this.tracks.map(() => null);
    }
}
