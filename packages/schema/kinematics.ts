import { add, multiply, quatAt, rotate, vecAt, type Transform } from './math';
import type { Skeleton } from './types';

/** World position (joints x 3) and rotation (joints x 4) of every joint of one skeleton. */
export interface WorldPose {
    positions: Float64Array;
    rotations: Float64Array;
}

/**
 * World transforms from local rotations: world = parent world x rest x local. Roots hang off `root`
 * (the origin for a body, the wrist for a hand); parents come first. With `from`, only that subtree is updated.
 */
export function forwardKinematics(
    { parents, offsets, restRots }: Skeleton,
    localRots: ArrayLike<number>,
    root: Transform,
    pose: WorldPose = { positions: new Float64Array(parents.length * 3), rotations: new Float64Array(parents.length * 4) },
    from?: number,
): WorldPose {
    const changed = new Uint8Array(parents.length);
    for (let i = from ?? 0; i < parents.length; i++) {
        const p = parents[i]!;
        if (from !== undefined && i !== from && !(p >= 0 && changed[p])) continue;
        changed[i] = 1;
        const parentPos = p < 0 ? root.pos : vecAt(pose.positions, p);
        const parentRot = p < 0 ? root.rot : quatAt(pose.rotations, p);
        pose.positions.set(add(parentPos, rotate(parentRot, vecAt(offsets, i))), i * 3);
        pose.rotations.set(multiply(multiply(parentRot, quatAt(restRots, i)), quatAt(localRots, i)), i * 4);
    }
    return pose;
}
