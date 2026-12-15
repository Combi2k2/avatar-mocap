import type { OpenCv } from './camera';

/** OpenCV.js once its script has run: depending on the build, the global is ready, a promise, or still starting.
 *  Wrapped, since the module has a `then` of its own in some builds and awaiting it would never end. */
export async function openCvReady(): Promise<{ cv: OpenCv }> {
    const cv = (globalThis as { cv?: OpenCv }).cv;
    if (!cv) throw new Error('OpenCV did not load');
    if (cv instanceof Promise) return { cv: await cv };
    if (!cv.Mat) await new Promise<void>((resolve) => (cv.onRuntimeInitialized = () => resolve()));
    return { cv };
}

/** A picture's pixels, shrunk to `width`. */
export class PictureReader {
    private readonly canvas = new OffscreenCanvas(1, 1);
    private readonly context = this.canvas.getContext('2d', { willReadFrequently: true })!;

    read(picture: CanvasImageSource, width: number, aspect: number): ImageData {
        const height = Math.round(width / aspect);
        if (this.canvas.width !== width || this.canvas.height !== height) Object.assign(this.canvas, { width, height });
        this.context.drawImage(picture, 0, 0, width, height);
        return this.context.getImageData(0, 0, width, height);
    }
}
