import { isLandmarkObserved, type RawHand } from '@/capture';
import {
    forwardKinematics,
    IDENTITY,
    JOINT_COUNT,
    JOINT_PARENTS,
    type CaptureBody,
    type JointState,
    type MotionFrame,
    type Skeleton,
} from '@/schema';

const SEEN = '#2f9e6e';
const UNSEEN = '#d9822b';
const STATE_COLORS: Record<JointState, string> = { observed: SEEN, persisted: '#3b7dd8', inferred: UNSEEN };

const POSE_LINES = [
    [11, 12], [11, 13], [13, 15], [15, 17], [15, 19], [12, 14], [14, 16], [16, 18], [16, 20],
    [11, 23], [12, 24], [23, 24], [23, 25], [25, 27], [27, 29], [27, 31], [24, 26], [26, 28],
    [28, 30], [28, 32],
] as const;

const PERSON_COLOURS = ['#8e5bd8', '#d8467a'];  // each followed person after the main one, by slot
const OTHER = 'rgba(160, 160, 160, 0.8)';       // people seen but not followed

const FACE = '#35c7e0';
const HAND = '#e04fb0';

const HAND_LINES = [
    [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11],
    [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
] as const;

function drawFace(canvas: HTMLCanvasElement, points: readonly number[]): void {
    const context = canvas.getContext('2d')!;
    context.fillStyle = FACE;
    for (let i = 0; i < points.length; i += 3) {
        context.fillRect(points[i]! * canvas.width - 1, points[i + 1]! * canvas.height - 1, 2, 2);
    }
}

function drawHand(canvas: HTMLCanvasElement, { image }: RawHand): void {
    const context = canvas.getContext('2d')!;
    const x = (i: number) => image[i * 3]! * canvas.width;
    const y = (i: number) => image[i * 3 + 1]! * canvas.height;
    context.strokeStyle = HAND;
    context.fillStyle = HAND;
    context.lineWidth = 2;
    for (const [a, b] of HAND_LINES) {
        context.beginPath();
        context.moveTo(x(a), y(a));
        context.lineTo(x(b), y(b));
        context.stroke();
    }
    for (let i = 0; i < 21; i++) context.fillRect(x(i) - 2, y(i) - 2, 4, 4);
}

/** Strokes a pose's lines between points in 0..1; a line given no colour is skipped. */
function drawPose(canvas: HTMLCanvasElement, at: (i: number) => [number, number], colour: (a: number, b: number) => string | null, width: number): void {
    const context = canvas.getContext('2d')!;
    context.lineWidth = width;
    for (const [a, b] of POSE_LINES) {
        const stroke = colour(a, b);
        if (!stroke) continue;
        context.strokeStyle = stroke;
        context.beginPath();
        context.moveTo(at(a)[0] * canvas.width, at(a)[1] * canvas.height);
        context.lineTo(at(b)[0] * canvas.width, at(b)[1] * canvas.height);
        context.stroke();
    }
}

/** The main person: their face, hands, and body coloured by what was seen. */
export function drawOverlay(
    canvas: HTMLCanvasElement,
    body: CaptureBody | undefined,
    face: readonly number[] | undefined,
    hands: readonly (RawHand | undefined)[],
): void {
    canvas.getContext('2d')!.clearRect(0, 0, canvas.width, canvas.height);
    if (face) drawFace(canvas, face);
    for (const hand of hands) if (hand) drawHand(canvas, hand);
    if (!body) return;
    const { pos2d: points, conf: visibility } = body.landmarks;
    const seen = (i: number) => isLandmarkObserved(points[i * 2]!, points[i * 2 + 1]!, visibility[i]!);
    drawPose(canvas, (i) => [points[i * 2]!, points[i * 2 + 1]!], (a, b) => (seen(a) && seen(b) ? SEEN : UNSEEN), 3);
}

/** Everyone else: the other followed people in their colours, then those not followed, thin and grey. Images are 33 x 4 landmarks. */
export function drawPeople(canvas: HTMLCanvasElement, people: readonly { slot: number; image?: ArrayLike<number> | undefined }[], others: readonly number[][] = []): void {
    const draw = (image: ArrayLike<number>, colour: string, width: number) =>
        drawPose(canvas, (i) => [image[i * 4]!, image[i * 4 + 1]!], (a, b) => (image[a * 4 + 3]! < 0.5 || image[b * 4 + 3]! < 0.5 ? null : colour), width);
    for (const { slot, image } of people) if (image && slot !== 0) draw(image, PERSON_COLOURS[(slot - 1) % PERSON_COLOURS.length]!, 3);
    for (const image of others) draw(image, OTHER, 2);
}

/** Draws the solved skeleton, with the viewer looking along -Z for front, and along -X for side. */
export function drawSkeleton(
    canvas: HTMLCanvasElement,
    skeleton: Skeleton,
    motion: MotionFrame,
    axis: 0 | 2,
): void {
    const context = canvas.getContext('2d')!;
    context.clearRect(0, 0, canvas.width, canvas.height);
    const { positions } = forwardKinematics(skeleton, motion.body.localRots, { pos: [0, 0, 0], rot: IDENTITY });
    const scale = canvas.height / 2.2;
    const x = (joint: number) => canvas.width / 2 + positions[joint * 3 + axis]! * scale;
    const y = (joint: number) => canvas.height * 0.5 - positions[joint * 3 + 1]! * scale;

    context.lineWidth = 3;
    for (let joint = 1; joint < JOINT_COUNT; joint++) {
        const parent = JOINT_PARENTS[joint]!;
        context.strokeStyle = STATE_COLORS[motion.body.srcs[parent]!];
        context.beginPath();
        context.moveTo(x(parent), y(parent));
        context.lineTo(x(joint), y(joint));
        context.stroke();
    }
}
