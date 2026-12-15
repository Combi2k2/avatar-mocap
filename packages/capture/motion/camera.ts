// The camera's own motion, from the background. Corners outside every person are followed from one
// picture to the next (Lucas-Kanade), and a homography is fitted to them with RANSAC.
//
// Chaining the homographies would give each picture's place in the first one, but on a hand-held clip
// that falls apart within a minute: once the camera has turned far enough, the first picture's plane no
// longer holds what it sees. So the chain keeps only each step's shift, turn and zoom. It drifts slowly
// instead, and only looks back, so it runs live as well as on a file.
import { apply, compose, IDENTITY, invert, similarityOf, type Homography } from './homography';

/** OpenCV.js, which ships no types precise enough to use. */
// eslint-disable-next-line @typescript-eslint/no-explicit-any
export type OpenCv = any;

/** How the camera moved, up to one picture. */
export interface CameraPose {
    step: Homography;       // the previous picture to this one
    toFirst: Homography;    // this picture to the first one: shift, turn and zoom only
    tracked: boolean;       // false when the background couldn't be followed; the step is then the identity
}

/** Pictures are shrunk to this width. */
export const MOTION_WIDTH = 640;

const CORNERS       = 400;
const MIN_POINTS    = 12;
const MAX_ERROR     = 2;        // pixels, for RANSAC
const MAX_SHIFT     = 0.2;      // a picture corner moving further than this in one step is a bad fit
const BODY_MARGIN   = [0.2, 0.1] as const;  // added round each person, as a share of their width and height
const EDGE_MARGIN   = 0.02;

const CORNER_POINTS = [[0, 0], [1, 0], [0, 1], [1, 1]] as const;

/** Furthest a picture corner moves. */
const reach = (h: Homography) => Math.max(...CORNER_POINTS.map(([x, y]) => {
    const [u, v] = apply(h, x, y);
    return Math.hypot(u - x, v - y);
}));

export class CameraMotion {
    private previous: { gray: OpenCv; mask: OpenCv } | null = null;
    private toFirst: Homography = IDENTITY;

    constructor(private readonly cv: OpenCv) {}

    /** `picture`: RGBA pixels. `bodies`: everyone in it, 33 x (x, y, z, visibility), whose pixels are ignored. */
    update(picture: { data: ArrayLike<number>; width: number; height: number }, bodies: readonly ArrayLike<number>[]): CameraPose {
        const { cv } = this;
        const { width, height } = picture;
        if (this.previous && (this.previous.gray.cols !== width || this.previous.gray.rows !== height)) this.reset();
        const rgba = cv.matFromArray(height, width, cv.CV_8UC4, picture.data);
        const gray = new cv.Mat();
        cv.cvtColor(rgba, gray, cv.COLOR_RGBA2GRAY);
        rgba.delete();
        const mask = this.backgroundOf(bodies, width, height);

        const step = this.previous && this.follow(this.previous, { gray, mask });
        if (step) this.toFirst = compose(this.toFirst, similarityOf(invert(step), width / height));
        this.previous?.gray.delete();
        this.previous?.mask.delete();
        this.previous = { gray, mask };
        return { step: step ?? IDENTITY, toFirst: this.toFirst, tracked: !!step };
    }

    /** Starts again: the next picture is the first. */
    reset(): void {
        this.previous?.gray.delete();
        this.previous?.mask.delete();
        this.previous = null;
        this.toFirst = IDENTITY;
    }

    /** White where nobody is. */
    private backgroundOf(bodies: readonly ArrayLike<number>[], width: number, height: number): OpenCv {
        const { cv } = this;
        const mask = new cv.Mat(height, width, cv.CV_8UC1, new cv.Scalar(255));
        for (const body of bodies) {
            let [left, right, top, bottom] = [Infinity, -Infinity, Infinity, -Infinity];
            for (let i = 0; i < body.length; i += 4) {
                left = Math.min(left, body[i]!);
                right = Math.max(right, body[i]!);
                top = Math.min(top, body[i + 1]!);
                bottom = Math.max(bottom, body[i + 1]!);
            }
            const dx = (right - left) * BODY_MARGIN[0] + EDGE_MARGIN;
            const dy = (bottom - top) * BODY_MARGIN[1] + EDGE_MARGIN;
            cv.rectangle(mask, new cv.Point((left - dx) * width, (top - dy) * height), new cv.Point((right + dx) * width, (bottom + dy) * height), new cv.Scalar(0), -1);
        }
        return mask;
    }

    /** The previous picture to this one, from corners followed between them. */
    private follow(from: { gray: OpenCv; mask: OpenCv }, to: { gray: OpenCv; mask: OpenCv }): Homography | null {
        const { cv } = this;
        const { cols: width, rows: height } = to.gray;
        const [start, end, status, error] = [new cv.Mat(), new cv.Mat(), new cv.Mat(), new cv.Mat()];
        try {
            cv.goodFeaturesToTrack(from.gray, start, CORNERS, 0.005, 8, from.mask);
            if (start.rows < MIN_POINTS) return null;
            cv.calcOpticalFlowPyrLK(from.gray, to.gray, start, end, status, error, new cv.Size(21, 21), 3);
            const [a, b]: [number[], number[]] = [[], []];
            for (let i = 0; i < start.rows; i++) {
                const [x, y] = [end.data32F[i * 2], end.data32F[i * 2 + 1]];
                if (!status.data[i] || x < 0 || y < 0 || x >= width || y >= height) continue;
                if (!to.mask.data[Math.floor(y) * width + Math.floor(x)]) continue; // ended up on someone
                a.push(start.data32F[i * 2], start.data32F[i * 2 + 1]);
                b.push(x, y);
            }
            const fit = this.fit(a, b, width, height);
            return fit && reach(fit) < MAX_SHIFT ? fit : null;
        } finally {
            for (const mat of [start, end, status, error]) mat.delete();
        }
    }

    /** The homography taking points `a` to `b`, given in pixels. */
    private fit(a: readonly number[], b: readonly number[], width: number, height: number): Homography | null {
        const { cv } = this;
        const count = a.length / 2;
        if (count < MIN_POINTS) return null;
        const from = cv.matFromArray(count, 1, cv.CV_32FC2, a);
        const to = cv.matFromArray(count, 1, cv.CV_32FC2, b);
        const inlierMask = new cv.Mat();
        const found = cv.findHomography(from, to, cv.RANSAC, MAX_ERROR, inlierMask);
        try {
            if (found.empty()) return null;
            if (cv.countNonZero(inlierMask) < MIN_POINTS) return null;
            const h = found.data64F;
            // From pixels to 0-1 units.
            const homography = [
                h[0], (h[1] * height) / width, h[2] / width,
                (h[3] * width) / height, h[4], h[5] / height,
                h[6] * width, h[7] * height, h[8],
            ];
            return homography.every(Number.isFinite) ? homography : null;
        } finally {
            for (const mat of [from, to, inlierMask, found]) mat.delete();
        }
    }
}
