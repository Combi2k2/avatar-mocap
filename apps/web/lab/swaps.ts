// Replays a --track-only log through the people tracker and counts signs of identity swaps, so two
// tracker settings can be compared on exactly the same detections. Without ground truth, a swap shows
// as a jump: a slot's person moving further between two close frames than a body can.
import { decodeCaptureLog, PeopleTracker } from '@/capture';
import type { TrackOptions } from '@/capture/track/whole';

export interface SwapCount {
    frames: number;
    /** Times a slot's person moved more than `jump` body heights between frames under 0.3 s apart. */
    jumps: number;
    /** Times a new person took a slot. */
    restarts: number;
    /** Share of frames each slot had a body. */
    coverage: number[];
    /** When each jump happened, seconds into the section, and in which slot. */
    events: { t: number; slot: number }[];
}

const HIPS = [23, 24];

/** Hip centre if seen, else the centre of the seen landmarks; and the body's height. */
function where(image: ArrayLike<number>): { x: number; y: number; height: number } {
    const seen = (i: number) => image[i * 4 + 3]! >= 0.5;
    const points = HIPS.every(seen) ? HIPS : Array.from({ length: 33 }, (_, i) => i).filter(seen);
    const used = points.length ? points : Array.from({ length: 33 }, (_, i) => i);
    const x = used.reduce((sum, i) => sum + image[i * 4]!, 0) / used.length;
    const y = used.reduce((sum, i) => sum + image[i * 4 + 1]!, 0) / used.length;
    let [top, bottom] = [Infinity, -Infinity];
    for (let i = 0; i < 33; i++) {
        top = Math.min(top, image[i * 4 + 1]!);
        bottom = Math.max(bottom, image[i * 4 + 1]!);
    }
    return { x, y, height: Math.max(bottom - top, 0.05) };
}

export function countSwaps(text: string, slots: number, options: Partial<TrackOptions>, jump = 0.5): SwapCount {
    const { frames } = decodeCaptureLog(text);
    const tracker = new PeopleTracker(slots, options);
    const last: ({ t: number; x: number; y: number; height: number } | null)[] = Array.from({ length: slots }, () => null);
    const seen = Array.from({ length: slots }, () => 0);
    const count: SwapCount = { frames: frames.length, jumps: 0, restarts: 0, coverage: [], events: [] };
    const t0 = frames[0]?.t ?? 0;
    for (const frame of frames) {
        const bodies = frame.cands ?? [];
        for (const { slotId, bodyId, fresh } of tracker.assign(frame.t, bodies.map((body) => body.image))) {
            if (fresh) {
                count.restarts++;
                last[slotId] = null;
            }
            if (bodyId < 0) continue;
            seen[slotId]!++;
            const now = { t: frame.t, ...where(bodies[bodyId]!.image) };
            const before = last[slotId];
            if (before && now.t - before.t < 0.3 && Math.hypot(now.x - before.x, now.y - before.y) > jump * Math.max(before.height, now.height)) {
                count.jumps++;
                count.events.push({ t: Math.round((frame.t - t0) * 10) / 10, slot: slotId });
            }
            last[slotId] = now;
        }
    }
    count.coverage = seen.map((n) => Math.round((100 * n) / Math.max(frames.length, 1)));
    return count;
}

/** The first tracker, the steadier one, and the first plus each part of the steadier one alone. */
export async function trackerSettings(): Promise<{ name: string; options: Partial<TrackOptions> }[]> {
    const { BASIC_TRACK_OPTIONS: basic, DEFAULT_TRACK_OPTIONS: steady } = await import('@/capture/track/whole');
    return [
        { name: 'basic', options: basic },
        { name: '+ prediction', options: { ...basic, predict: true, pull: steady.pull } },
        { name: '+ prediction, reach', options: { ...basic, predict: true, pull: steady.pull, reach: steady.reach } },
        { name: '+ ghost filter', options: { ...basic, contain: steady.contain } },
        { name: '+ bystander filter', options: { ...basic, minSize: steady.minSize } },
        { name: 'steady (all)', options: steady },
    ];
}
