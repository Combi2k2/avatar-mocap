import { describe, expect, it } from 'vitest';
import { BASIC_TRACK_OPTIONS, PeopleTracker } from './whole';

/** 33 landmarks (x, y, z, visibility) spread over a 0.2 x 0.6 box centred on (cx, cy). */
function person(cx: number, cy: number): number[] {
    const points: number[] = [];
    for (let i = 0; i < 33; i++) points.push(cx + ((i % 3) - 1) * 0.1, cy + ((i % 5) - 2) * 0.15, 0, 1);
    return points;
}

/**
 * Two people walk towards each other, pass through the same spot, and carry on: A left to right, B
 * right to left. The detector returns them ordered left to right, so who comes first flips when
 * they cross, as it does in real footage. Returns how many frames a slot is on the wrong person.
 */
function crossing(options: ConstructorParameters<typeof PeopleTracker>[1]): number {
    const tracker = new PeopleTracker(2, options);
    const frames = 60;
    let wrong = 0;
    for (let f = 0; f < frames; f++) {
        const t = f / 30;
        const a = 0.2 + (0.6 * f) / (frames - 1);
        const b = 0.8 - (0.6 * f) / (frames - 1);
        const people = [person(a, 0.5), person(b, 0.5)].sort((p, q) => p[0]! - q[0]!);
        const found = tracker.assign(t, people);
        if (f < 3) continue; // slots are given out in the first frames
        const owner = (slot: number) => found.find((x) => x.slotId === slot);
        // Landmark 0 sits 0.1 left of the person's centre. A hidden slot (the detection of two
        // overlapping bodies is cut to one) has no body to judge that frame.
        const xOf = (slot: number) => {
            const id = owner(slot)?.bodyId ?? -1;
            return id >= 0 ? people[id]![0]! + 0.1 : null;
        };
        // slot 0 started on A, who walks right; slot 1 on B, who walks left.
        const [x0, x1] = [xOf(0), xOf(1)];
        if (x0 !== null && Math.abs(x0 - a) > 0.12) wrong++;
        if (x1 !== null && Math.abs(x1 - b) > 0.12) wrong++;
    }
    return wrong;
}

describe('PeopleTracker', () => {
    it('keeps two people in their slots while they cross', () => {
        expect(crossing({})).toBe(0);
    });

    it('swaps them with the basic tracker', () => {
        // The old behaviour, kept switchable so the gain can be measured.
        const old = crossing(BASIC_TRACK_OPTIONS);
        const now = crossing({});
        console.log(`wrong-slot frames while crossing: basic ${old}, steady ${now}`);
        expect(now).toBeLessThan(old);
    });

    it('gives a lone person slot 0', () => {
        const tracker = new PeopleTracker(2);
        const found = tracker.assign(0, [person(0.5, 0.5)]);
        expect(found).toEqual([{ slotId: 0, bodyId: 0, fresh: true }]);
    });

    it('frees a slot after the person has been gone a second', () => {
        const tracker = new PeopleTracker(2);
        tracker.assign(0, [person(0.5, 0.5)]);
        expect(tracker.assign(2, [])).toEqual([]);
    });
});
