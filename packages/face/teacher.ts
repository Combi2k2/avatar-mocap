import {
    BLENDSHAPE_COUNT,
    BLENDSHAPE_NAMES,
    type BlendshapeName
} from '@/schema';
import { relativeScore } from './driver';
import { FACE_POINTS } from './landmarks';
import { ridgeFit } from '@/schema';

/** The expressions that show most on a face. Each one becomes a generated morph. */
export const TAUGHT_SHAPES: readonly BlendshapeName[] = [
    'jawOpen',
    'mouthSmileLeft',
    'mouthSmileRight',
    'mouthFrownLeft',
    'mouthFrownRight',
    'mouthPucker',
    'mouthFunnel',
    'mouthLeft',
    'mouthRight',
    'browDownLeft',
    'browDownRight',
    'browInnerUp',
    'browOuterUpLeft',
    'browOuterUpRight',
    'eyeBlinkLeft',
    'eyeBlinkRight',
];

/** How one person's face moves. Plain arrays, so it can be saved as JSON. */
export interface FaceModel {
    neutralScores: number[];    // 52, the blendshape scores of a relaxed face
    neutralShape: number[];     // FACE_POINTS x 3, in face space
    movements: number[];        // TAUGHT_SHAPES x FACE_POINTS x 3, per unit of each shape
}

const RIDGE = 0.01;
const shapeIndex = TAUGHT_SHAPES.map((name) => BLENDSHAPE_NAMES.indexOf(name));


/** Collects frames from a guided session, then fits how blendshapes move the landmarks. */
export class FaceTeacher {
    private readonly neutral: { scores: ArrayLike<number>; shape: Float32Array }[] = [];
    private readonly expressive: { scores: ArrayLike<number>; shape: Float32Array }[] = [];

    addNeutral(scores: ArrayLike<number>, shape: Float32Array): void {
        this.neutral.push({ scores, shape });
    }

    addExpression(scores: ArrayLike<number>, shape: Float32Array): void {
        this.expressive.push({ scores, shape });
    }

    get frames(): number {
        return this.neutral.length + this.expressive.length;
    }

    fit(): FaceModel {
        if (this.neutral.length === 0 || this.expressive.length === 0) {
            throw new RangeError('Need frames of both a relaxed face and expressions');
        }
        const mean = (pick: (frame: (typeof this.neutral)[number]) => ArrayLike<number>, length: number) => {
            const total = new Array<number>(length).fill(0);

            for (const frame of this.neutral) {
                const values = pick(frame);
                for (let i = 0; i < length; i++)
                    total[i]! += values[i]! / this.neutral.length;
            }
            return total;
        };
        const neutralScores = mean(({ scores }) => scores, BLENDSHAPE_COUNT);
        const neutralShape = mean(({ shape }) => shape, FACE_POINTS.length * 3);

        // One row per frame. Neutral frames would be rows of zeros, which add nothing to the fit.
        const frames = this.expressive;
        const p = TAUGHT_SHAPES.length;
        const q = neutralShape.length;
        const x = new Float64Array(frames.length * p);
        const y = new Float64Array(frames.length * q);
        frames.forEach(({ scores, shape }, row) => {
            shapeIndex.forEach((shapeAt, i) => {
                x[row * p + i] = relativeScore(scores[shapeAt]!, neutralScores[shapeAt]!);
            });
            for (let i = 0; i < q; i++)
                y[row * q + i] = shape[i]! - neutralShape[i]!;
        });
        return { neutralScores, neutralShape, movements: Array.from(ridgeFit(x, y, frames.length, p, q, RIDGE)) };
    }
}
