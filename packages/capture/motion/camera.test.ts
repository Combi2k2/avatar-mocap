import { createRequire } from 'node:module';
import { describe, expect, it } from 'vitest';
import { CameraMotion, type OpenCv } from './camera';
import { apply, compose, IDENTITY, invert, similarity, similarityOf } from './homography';
import { openCvReady } from './load';
import { StillView } from './still';

const ASPECT = 16 / 9;
const [WIDTH, HEIGHT] = [640, 360];

describe('homographies', () => {
    it('undoes itself', () => {
        const h = [1.1, 0.05, 0.1, -0.02, 0.95, -0.08, 0.06, 0.03, 1];
        compose(h, invert(h)).forEach((value, i) => expect(value).toBeCloseTo(IDENTITY[i]!, 9));
    });

    it('keeps a shift, turn and zoom as they are', () => {
        const h = similarity(1.1 * Math.cos(0.1), 1.1 * Math.sin(0.1), 0.2, -0.1, ASPECT);
        similarityOf(h, ASPECT).forEach((value, i) => expect(value).toBeCloseTo(h[i]!, 9));
    });
});

describe('CameraMotion', () => {
    /** A wall of grey blocks, seen `pan` pixels along, with a "person" who walks with the camera. */
    const picture = (pan: number) => {
        const data = new Uint8ClampedArray(WIDTH * HEIGHT * 4).fill(255);
        for (let y = 0; y < HEIGHT; y++) for (let x = 0; x < WIDTH; x++) {
            const person = Math.abs(x - 320) < 60 && Math.abs(y - 180) < 120;
            const [col, row] = [Math.floor((person ? x : x + pan) / 24), Math.floor(y / 24)];
            const shade = Math.abs(Math.sin(col * 12.9898 + row * 78.233) * 43758.5453) % 1 * 255;
            data.fill(shade, (y * WIDTH + x) * 4, (y * WIDTH + x) * 4 + 3);
        }
        return { data, width: WIDTH, height: HEIGHT };
    };
    const body = [[260, 60], [380, 60], [260, 300], [380, 300]].flatMap(([x, y]) => [x! / WIDTH, y! / HEIGHT, 0, 1]);

    it('follows the background and not the person', async () => {
        const module = createRequire(import.meta.url)('@techstark/opencv-js') as OpenCv;
        (globalThis as { cv?: OpenCv }).cv = module;
        const motion = new CameraMotion((await openCvReady()).cv);
        let pose = motion.update(picture(0), [body]);
        expect(pose.tracked).toBe(false);
        for (let i = 1; i <= 20; i++) pose = motion.update(picture(i * 5), [body]);
        expect(pose.tracked).toBe(true);
        // The camera went 100 px right, so the middle of this picture was 100 px right of the first one's.
        const [x, y] = apply(pose.toFirst, 0.5, 0.5);
        expect(x * WIDTH).toBeCloseTo(420, -0.5);
        expect(y * HEIGHT).toBeCloseTo(180, -0.5);
    }, 30_000);
});

describe('StillView', () => {
    it('shows the first picture as filmed, then widens to keep people in view', () => {
        const view = new StillView();
        const body = { left: 0.4, right: 0.6, top: 0.2, bottom: 0.8 };
        view.update(0, body);
        expect(view.show(IDENTITY)(0.5, 0.5)).toEqual([0.5, 0.5]);
        for (let t = 0; t < 3; t += 0.03) view.update(t, { ...body, left: 1.4, right: 1.6 });
        const [x] = view.show(IDENTITY)(1.6, 0.5);
        expect(x).toBeGreaterThan(0.5);
        expect(x).toBeLessThan(1);
    });
});
