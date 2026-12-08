// Research page, not part of the app: runs pose detection several ways on chosen frames of a
// video and draws them side by side, to judge a detection method before building it in.
//   A: the whole frame, up to three bodies (what the app does)
//   B: a person detector finds each person, then one body per crop
//   C: as B, with the crop's exposure evened out first (CLAHE)
import { FilesetResolver, ObjectDetector, PoseLandmarker } from '@mediapipe/tasks-vision';

const video = document.getElementById('video') as HTMLVideoElement;
const say = (text: string) => (document.getElementById('status')!.textContent = text);
const LINES = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24], [23, 25], [25, 27], [24, 26], [26, 28], [27, 31], [28, 32]];
const MAIN = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28];
const COLOURS = ['#2fd27e', '#ff9a2b', '#4a90ff', '#e04adf'];

type Body = { x: number; y: number; v: number }[];
interface Box { x: number; y: number; w: number; h: number; score: number }

/** Contrast-limited adaptive histogram equalisation on brightness, keeping colour. */
function clahe(image: ImageData, tiles = 8, clip = 3): ImageData {
    const { width, height, data } = image;
    const luma = new Uint8Array(width * height);
    for (let i = 0; i < luma.length; i++) luma[i] = Math.round(0.299 * data[i * 4]! + 0.587 * data[i * 4 + 1]! + 0.114 * data[i * 4 + 2]!);
    const tw = Math.ceil(width / tiles), th = Math.ceil(height / tiles);
    const maps: Uint8Array[] = [];
    for (let ty = 0; ty < tiles; ty++) {
        for (let tx = 0; tx < tiles; tx++) {
            const hist = new Float64Array(256);
            let n = 0;
            for (let y = ty * th; y < Math.min((ty + 1) * th, height); y++) for (let x = tx * tw; x < Math.min((tx + 1) * tw, width); x++) { hist[luma[y * width + x]!]!++; n++; }
            const limit = Math.max(1, (clip * n) / 256);
            let excess = 0;
            for (let k = 0; k < 256; k++) if (hist[k]! > limit) { excess += hist[k]! - limit; hist[k] = limit; }
            for (let k = 0; k < 256; k++) hist[k]! += excess / 256;
            const map = new Uint8Array(256);
            let sum = 0;
            for (let k = 0; k < 256; k++) { sum += hist[k]!; map[k] = Math.round((255 * sum) / Math.max(n, 1)); }
            maps.push(map);
        }
    }
    const out = new ImageData(width, height);
    for (let y = 0; y < height; y++) {
        const fy = Math.min(Math.max(y / th - 0.5, 0), tiles - 1), y0 = Math.floor(fy), y1 = Math.min(y0 + 1, tiles - 1), wy = fy - y0;
        for (let x = 0; x < width; x++) {
            const fx = Math.min(Math.max(x / tw - 0.5, 0), tiles - 1), x0 = Math.floor(fx), x1 = Math.min(x0 + 1, tiles - 1), wx = fx - x0;
            const i = y * width + x, l = luma[i]!;
            const value = (1 - wy) * ((1 - wx) * maps[y0 * tiles + x0]![l]! + wx * maps[y0 * tiles + x1]![l]!) + wy * ((1 - wx) * maps[y1 * tiles + x0]![l]! + wx * maps[y1 * tiles + x1]![l]!);
            const gain = value / Math.max(l, 1);
            for (let k = 0; k < 3; k++) out.data[i * 4 + k] = Math.min(255, data[i * 4 + k]! * gain);
            out.data[i * 4 + 3] = 255;
        }
    }
    return out;
}

function draw(context: CanvasRenderingContext2D, bodies: Body[], boxes: Box[], label: string, ox: number, w: number, h: number): void {
    context.drawImage(video, ox, 0, w, h);
    context.lineWidth = 2;
    boxes.forEach((box, i) => {
        context.strokeStyle = COLOURS[i % COLOURS.length]!;
        context.setLineDash([4, 4]);
        context.strokeRect(ox + box.x * w, box.y * h, box.w * w, box.h * h);
    });
    context.setLineDash([]);
    bodies.forEach((body, i) => {
        context.strokeStyle = COLOURS[i % COLOURS.length]!;
        context.lineWidth = 3;
        for (const [a, b] of LINES) {
            const p = body[a!]!, q = body[b!]!;
            if (p.v < 0.5 || q.v < 0.5) continue;
            context.beginPath();
            context.moveTo(ox + p.x * w, p.y * h);
            context.lineTo(ox + q.x * w, q.y * h);
            context.stroke();
        }
    });
    context.fillStyle = 'rgba(0,0,0,0.65)';
    context.fillRect(ox, 0, 300, 22);
    context.fillStyle = '#fff';
    context.font = '14px system-ui';
    context.fillText(label, ox + 6, 16);
}

const score = (bodies: Body[]) => bodies.map((body) => MAIN.filter((i) => body[i]!.v >= 0.5).length);

async function run(options: { times: number[]; model?: string; detector?: string; grow?: number; size?: number; turns?: boolean }) {
    const files = await FilesetResolver.forVisionTasks('/mediapipe/wasm');
    const base = (name: string) => ({ modelAssetPath: `/mediapipe/models/${name}`, delegate: 'GPU' as const });
    const model = `pose_landmarker_${options.model ?? 'heavy'}.task`;
    const many = await PoseLandmarker.createFromOptions(files, { runningMode: 'IMAGE', numPoses: 3, baseOptions: base(model) });
    const one = await PoseLandmarker.createFromOptions(files, { runningMode: 'IMAGE', numPoses: 1, baseOptions: base(model) });
    const people = await ObjectDetector.createFromOptions(files, { runningMode: 'IMAGE', scoreThreshold: 0.25, categoryAllowlist: ['person'], baseOptions: base(`${options.detector ?? 'efficientdet_lite2'}.tflite`) });
    const { videoWidth: W, videoHeight: H } = video;
    const frame = new OffscreenCanvas(W, H);
    const fc = frame.getContext('2d', { willReadFrequently: true })!;
    const pw = 640, ph = Math.round((640 * H) / W);
    const sheet = document.createElement('canvas');
    sheet.width = pw * 3;
    sheet.height = ph;
    const sc = sheet.getContext('2d')!;
    const results: { t: number; jpeg: string; main: Record<string, number[]>; boxes: number }[] = [];
    const toBodies = (result: ReturnType<PoseLandmarker['detect']>, box?: Box): Body[] =>
        result.landmarks.map((points) => points.map((p) => ({ x: box ? box.x + p.x * box.w : p.x, y: box ? box.y + p.y * box.h : p.y, v: p.visibility ?? 0 })));

    for (const t of options.times) {
        const seeked = new Promise((resolve) => video.addEventListener('seeked', resolve, { once: true }));
        video.currentTime = t;
        await seeked;
        fc.drawImage(video, 0, 0, W, H);
        const a = toBodies(many.detect(frame));
        const grow = options.grow ?? 0.12;
        const boxes: Box[] = people.detect(frame).detections
            .map((d) => ({ box: d.boundingBox!, score: d.categories[0]?.score ?? 0 }))
            // Nothing smaller than a twentieth of the picture's height: that's a far bystander or a shadow.
            .filter(({ box }) => box.height > H / 20)
            .map(({ box, score: s }) => {
                const x = Math.max(0, box.originX - box.width * grow), y = Math.max(0, box.originY - box.height * grow);
                const r = Math.min(W, box.originX + box.width * (1 + grow)), b = Math.min(H, box.originY + box.height * (1 + grow));
                return { x: x / W, y: y / H, w: (r - x) / W, h: (b - y) / H, score: s };
            });
        const b: Body[] = [], c: Body[] = [];
        const turns: number[] = [];
        for (const box of boxes) {
            const cw = Math.round(box.w * W), ch = Math.round(box.h * H);
            const scale = (options.size ?? 512) / Math.max(cw, ch);
            const crop = new OffscreenCanvas(Math.max(8, Math.round(cw * scale)), Math.max(8, Math.round(ch * scale)));
            const cc = crop.getContext('2d', { willReadFrequently: true })!;
            cc.drawImage(frame, box.x * W, box.y * H, cw, ch, 0, 0, crop.width, crop.height);
            b.push(...toBodies(one.detect(crop), box));
            if (options.turns) {
                // C: the crop turned a quarter, a half and three quarters round as well; the turn that shows most of the body wins.
                let best: Body | null = null, bestScore = -1;
                for (let turn = 0; turn < 4; turn++) {
                    const turned = new OffscreenCanvas(turn % 2 ? crop.height : crop.width, turn % 2 ? crop.width : crop.height);
                    const tc = turned.getContext('2d', { willReadFrequently: true })!;
                    tc.translate(turned.width / 2, turned.height / 2);
                    tc.rotate((turn * Math.PI) / 2);
                    tc.drawImage(crop, -crop.width / 2, -crop.height / 2);
                    const found = one.detect(turned).landmarks[0];
                    if (!found) continue;
                    // Back from the turned crop to the crop as it was.
                    const back = (u: number, v: number) => [[u, v], [v, 1 - u], [1 - u, 1 - v], [1 - v, u]][turn]!;
                    const body = found.map((p) => { const [x, y] = back(p.x, p.y); return { x: box.x + x! * box.w, y: box.y + y! * box.h, v: p.visibility ?? 0 }; });
                    const points = MAIN.filter((i) => body[i]!.v >= 0.5).length + body.reduce((sum, p) => sum + p.v, 0) / 100;
                    if (points > bestScore) { bestScore = points; best = body; turns.push(turn); }
                }
                if (best) c.push(best);
                continue;
            }
            cc.putImageData(clahe(cc.getImageData(0, 0, crop.width, crop.height)), 0, 0);
            c.push(...toBodies(one.detect(crop), box));
        }
        draw(sc, a, [], `A whole frame · t=${t.toFixed(2)}s`, 0, pw, ph);
        draw(sc, b, boxes, 'B one person per crop', pw, pw, ph);
        draw(sc, c, boxes, options.turns ? `C best of four turns (${turns.join(',')})` : 'C crop + exposure evened', pw * 2, pw, ph);
        results.push({ t, jpeg: sheet.toDataURL('image/jpeg', 0.85), main: { a: score(a), b: score(b), c: score(c) }, boxes: boxes.length });
        say(`t=${t}`);
    }
    return results;
}

document.getElementById('file')!.addEventListener('change', (event) => {
    const file = (event.target as HTMLInputElement).files?.[0];
    if (file) video.src = URL.createObjectURL(file);
});
(window as unknown as { probe: { run: typeof run } }).probe = { run };
