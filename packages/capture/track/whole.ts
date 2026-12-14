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
    staleSeconds: number;   // unmatched this long, a newcomer may take the slot
    minVisibility: number;  // landmarks below this stay out of the box
    minOverlap: number;     // least IoU to match a slot's box
    near: number;           // or, after any overlap match, a centre this many of the box's heights away
    // The steadier tracker; each part off at false or 0, as in the first version.
    predict: boolean;       // match against where each person should be by now, not where they were
    pull: number;           // how much distance from the predicted box counts, against overlap
    reach: number;          // with predict: a slot reaches `near` only after a gap; per frame, this many heights per second
    contain: number;        // a body this much inside a fuller one is a ghost copy of it (share of its box)
    minSize: number;        // a newcomer this much smaller than the people followed is a bystander
}

/** The first tracker: overlap with where people were. */
export const BASIC_TRACK_OPTIONS: TrackOptions = {
    lostSeconds: 1,
    staleSeconds: 0.25,
    minVisibility: 0.5,
    minOverlap: 0.1,
    near: 0.75,
    predict: false,
    pull: 0,
    reach: 0,
    contain: 0,
    minSize: 0,
};

/** The steadier tracker: motion prediction, ghost copies dropped, bystanders kept out. */
export const DEFAULT_TRACK_OPTIONS: TrackOptions = {
    ...BASIC_TRACK_OPTIONS,
    predict: true,
    pull: 0.5,
    reach: 2.5,
    contain: 0.8,
    minSize: 0.6,
};

/** Least reach with predict, in heights: one frame's honest move. */
const MIN_REACH = 0.25;

/** Longest stretch a person's motion is carried forward: after a longer gap their speed is stale. */
const MAX_PREDICT_SECONDS = 0.3;
/** How much of a new speed reading replaces the old one. */
const SPEED_BLEND = 0.4;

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

/** Share of `a`'s box inside `b`'s. */
function inside(a: Box, b: Box): number {
    const w = Math.min(a.right, b.right) - Math.max(a.left, b.left);
    const h = Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top);
    return w <= 0 || h <= 0 ? 0 : (w * h) / Math.max(area(a), 1e-6);
}

/** Large and central scores high. */
const prominence = (a: Box) => height(a) * (1 - Math.abs(centre(a)[0] - 0.5));

interface Track {
    box: Box;
    lastSeen: number;
    vx: number;     // box centre speed, image units per second
    vy: number;
}

/** The box moved on by the person's recent speed, `seconds` later. */
function moved(box: Box, vx: number, vy: number, seconds: number): Box {
    const [dx, dy] = [vx * seconds, vy * seconds];
    return {
        ...box,
        left: box.left + dx, right: box.right + dx, top: box.top + dy, bottom: box.bottom + dy,
        middle: [box.middle[0] + dx, box.middle[1] + dy],
    };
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
    private options: TrackOptions;

    constructor(
        readonly slots: number,
        options: Partial<TrackOptions> = {},
    ) {
        this.options = { ...DEFAULT_TRACK_OPTIONS, ...options };
        this.tracks = Array.from({ length: slots }, () => null);
    }

    /** Switches between the steadier tracker and the first one without losing who is where. */
    setSteady(steady: boolean): void {
        const { predict, pull, reach, contain, minSize } = steady ? DEFAULT_TRACK_OPTIONS : BASIC_TRACK_OPTIONS;
        this.options = { ...this.options, predict, pull, reach, contain, minSize };
    }

    assign(t: number, people: readonly ArrayLike<number>[]): SlotAssignment[] {
        const { lostSeconds, staleSeconds, minOverlap, minVisibility, near, predict, pull, reach, contain, minSize } = this.options;
        const found = people.map((landmarks) => boxOf(landmarks, minVisibility));
        // A body drawn twice (IoU >= 0.7) keeps the copy with more limbs seen. A partial ghost copy
        // lying inside a fuller body overlaps it little, so it is caught by how much of it is inside.
        const fuller = (other: Box, box: Box, i: number, j: number) => other.main > box.main || (other.main === box.main && j < i);
        const boxes = found.map((box, i) => box && found.some((other, j) =>
            j !== i && other && fuller(other, box, i, j) && (overlap(other, box) >= 0.7 || (contain > 0 && inside(box, other) >= contain))) ? null : box);

        this.tracks = this.tracks.map((track) => (track && t - track.lastSeen <= lostSeconds ? track : null));

        const cost = this.tracks.map((track) => boxes.map((box) => {
            if (!track || !box) return Infinity;
            if (!predict) {
                const iou = overlap(track.box, box);
                if (iou >= minOverlap) return 1 - iou;
                // A fast move can leave no overlap; the person is still where the slot was.
                const away = distance(track.box, box) / Math.max(height(track.box), height(box)); // one collapsed pose shrinks neither
                return away < near ? 1 + away : Infinity;
            }
            // Much smaller than the person and not on them: someone else, further back.
            if (minSize > 0 && height(box) < minSize * height(track.box) && overlap(track.box, box) < minOverlap) return Infinity;
            // Two people crossing overlap each other's last box alike; where each was heading tells them apart.
            const ahead = moved(track.box, track.vx, track.vy, Math.min(t - track.lastSeen, MAX_PREDICT_SECONDS));
            const away = distance(ahead, box) / Math.max(height(track.box), height(box));
            const next = overlap(ahead, box);
            if (Math.max(next, overlap(track.box, box)) >= minOverlap) return 1 - next + pull * away;
            // Lost for a moment, a person can't be far from where they were heading: the slot only reaches
            // a body `near` away after a gap, so it doesn't jump to whoever stands closest.
            const gap = t - track.lastSeen;
            const limit = reach > 0 ? Math.min(near, MIN_REACH + reach * gap) : near;
            return away < limit ? 1 + away : Infinity;
        }));
        const slotOf = assign(cost); // body per slot, or -1

        // Free slots take the most prominent newcomers, skipping any sitting on a followed person.
        const fresh = new Set<number>();
        const taken = new Set(slotOf.filter((index) => index >= 0));
        const followed = this.tracks.flatMap((track) => (track ? [track.box] : []));
        const free = boxes
            .flatMap((box, index) => (box && !taken.has(index) ? [{ box, index }] : []))
            // Too close to a followed person: a copy of them. With the ghost filter on, only a body inside
            // them or on top of them is; a second person standing beside them gets a slot.
            .filter(({ box }) => !followed.some((other) => contain > 0
                ? inside(box, other) >= contain || distance(box, other) < MIN_REACH * height(other)
                : distance(box, other) < near * height(other)))
            // Much smaller than everyone followed: someone in the background.
            .filter(({ box }) => !(minSize > 0 && followed.length && height(box) < minSize * Math.max(...followed.map(height))))
            .sort((a, b) => prominence(b.box) - prominence(a.box));
        for (const { box, index } of free) {
            // An empty slot, or else the one longest unseen, if it has been a while.
            const stale = this.tracks
                .flatMap((track, slot) => (track && slotOf[slot]! < 0 && t - track.lastSeen >= staleSeconds ? [{ slot, seen: track.lastSeen }] : []))
                .sort((a, b) => a.seen - b.seen)[0];
            const slot = this.tracks.includes(null) ? this.tracks.indexOf(null) : (stale?.slot ?? -1);
            if (slot < 0) break;
            this.tracks[slot] = { box, lastSeen: t, vx: 0, vy: 0 };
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
                const dt = t - track.lastSeen;
                if (dt > 0 && dt <= MAX_PREDICT_SECONDS) {
                    const [from, to] = [centre(track.box), centre(box)];
                    track.vx += SPEED_BLEND * ((to[0] - from[0]) / dt - track.vx);
                    track.vy += SPEED_BLEND * ((to[1] - from[1]) / dt - track.vy);
                }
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
