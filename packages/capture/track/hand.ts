import { L_WRIST, R_WRIST } from '@/schema';
import { isLandmarkObserved } from '../frame/tracks';
import { assign } from '../hungarian';

// Each detected hand matched to a person's wrist, which also says which side it is.

const SIDES = ['left', 'right'] as const;
const WRIST = { left: L_WRIST, right: R_WRIST } as const;

const MATCH_SIDE: Record<string, 'left' | 'right'> = { Left: 'right', Right: 'left' };
const MATCH_DISTANCE = 0.12;                    // A hand nearer than this to a wrist is matched by position.
const FOREIGN_DISTANCE = MATCH_DISTANCE * 3;    // A hand this far from its visible labelled wrist is someone else's.

/**
 * Whose hand each detected hand is, and which side, by one assignment to every wrist. The detector's
 * side label only breaks ties (it flips); an unseen wrist takes a hand by label only for slot 0.
 */
export function matchHand2Wrist<Hand extends { handedness: string; image: ArrayLike<number> }>(
    hands: readonly Hand[],
    poses: readonly (ArrayLike<number> | undefined)[],     // each person's pose image, by slot
): { left?: Hand; right?: Hand }[] {
    const wrists = poses.flatMap((_, slot) => SIDES.map((side) => ({ slot, side })));
    const cost = hands.map((hand) => wrists.map(({ slot, side }) => {
        const image = poses[slot];
        const i = WRIST[side] * 4;
        const seen = image !== undefined && isLandmarkObserved(image[i]!, image[i + 1]!, image[i + 3]!);
        const distance = seen ? Math.hypot(hand.image[0]! - image[i]!, hand.image[1]! - image[i + 1]!) : Infinity;
        if (distance < MATCH_DISTANCE) return distance;
        // The label is trusted a little way out, since the pose wrist lags a fast hand.
        const labelled = MATCH_SIDE[hand.handedness] === side;
        return labelled && (seen ? distance <= FOREIGN_DISTANCE : slot === 0) ? FOREIGN_DISTANCE : Infinity;
    }));
    const result = poses.map((): { left?: Hand; right?: Hand } => ({}));
    assign(cost).forEach((wrist, hand) => {
        if (wrist < 0) return;
        const { slot, side } = wrists[wrist]!;
        result[slot]![side] = hands[hand]!;
    });
    return result;
}
