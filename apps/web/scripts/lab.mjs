// Runs a section of a video file through the video lab page and writes a side-by-side MP4 and
// a capture log. Needs ffmpeg.
//
//   node scripts/lab.mjs <video> --start 165 --length 30 --out <folder> [--name clip]
//        [--fps 24] [--model heavy] [--people 3] [--character a.glb --character b.vrm]
//        [--per-person] [--no-hands] [--no-face] [--no-head] [--headed]
// --character: each person's character, in order, repeating; the robot if none.
// --per-person: a person detector finds each person and the pose model looks at one at a time.
// Better with several people or hard light, and slower.
// --basic-tracker: follow people by overlap with where they were only (the first tracker), not the steadier one.
// --still: take the camera's own motion out of where the characters stand.
// --track-only: stop after tracking and write only the log, which holds every detected body.
// --from-log <log>: skip tracking and redo everything after it from a --track-only log of the same
// section. --draw-from and --draw-length (seconds into the section) draw only part of it.
import { execFileSync } from 'node:child_process';
import { mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { basename, extname, join, resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { chromium } from '@playwright/test';
import { build, preview } from 'vite';

const { values, positionals } = parseArgs({
    allowPositionals: true,
    options: {
        start: { type: 'string', default: '0' },
        length: { type: 'string', default: '10' },
        fps: { type: 'string', default: '24' },
        model: { type: 'string', default: 'heavy' },
        people: { type: 'string', default: '3' },
        character: { type: 'string', multiple: true, default: [] },
        out: { type: 'string', default: 'lab-output' },
        name: { type: 'string' },
        'no-hands': { type: 'boolean', default: false },
        'no-face': { type: 'boolean', default: false },
        'no-head': { type: 'boolean', default: false },
        headed: { type: 'boolean', default: false },
        'skip-build': { type: 'boolean', default: false },
        'per-person': { type: 'boolean', default: false },
        'track-only': { type: 'boolean', default: false },
        'no-limit': { type: 'boolean', default: false },
        'basic-tracker': { type: 'boolean', default: false },
        still: { type: 'boolean', default: false },
        'from-log': { type: 'string' },
        'draw-from': { type: 'string' },
        'draw-length': { type: 'string' },
    },
});
const source = positionals[0];
if (!source) throw new Error('Give a video file');
const video = resolve(source);
const name = values.name ?? basename(video, extname(video));
const out = resolve(values.out);
const frameDir = join(out, `${name}-frames`);
rmSync(frameDir, { recursive: true, force: true });
mkdirSync(frameDir, { recursive: true });
const options = {
    start: Number(values.start),
    length: Number(values.length),
    fps: Number(values.fps),
    model: values.model,
    hands: !values['no-hands'],
    face: !values['no-face'],
    head: !values['no-head'],
    people: Number(values.people),
    perPerson: values['per-person'],
    trackOnly: values['track-only'],
    limit: !values['no-limit'],
    still: values.still,
    steady: !values['basic-tracker'],
    ...(values['from-log'] && { log: readFileSync(resolve(values['from-log']), 'utf8') }),
    ...(values['draw-from'] && { drawFrom: Number(values['draw-from']) }),
    ...(values['draw-length'] && { drawLength: Number(values['draw-length']) }),
};
const characters = values.character.map((file) => resolve(file));
options.characters = characters.map((_, i) => `/lab-character/${i}`);
const drawFrom = options.drawFrom ?? 0;
const drawLength = options.drawLength ?? options.length - drawFrom;

if (!values['skip-build']) await build({ logLevel: 'warn' });
const server = await preview({ preview: { port: 4180, strictPort: true }, logLevel: 'warn' });
const browser = await chromium.launch({
    headless: !values.headed,
    // Without these, headless Chrome draws with the CPU and tracking crawls.
    args: ['--enable-gpu', '--use-angle=metal', '--ignore-gpu-blocklist'],
});
try {
    const page = await browser.newPage({ viewport: { width: 1980, height: 900 } });
    page.on('pageerror', (error) => console.error('page error:', error.message));
    await page.exposeFunction('labFrame', (index, jpeg) => {
        const file = join(frameDir, `${String(index).padStart(5, '0')}.jpg`);
        writeFileSync(file, Buffer.from(jpeg.slice(jpeg.indexOf(',') + 1), 'base64'));
        if (index % 48 === 0) console.log(`${name}: frame ${index}`);
    });
    await page.route('**/lab-character/*', (route) => route.fulfill({ path: characters[Number(route.request().url().split('/').pop())] }));
    await page.goto('http://localhost:4180/lab.html');
    await page.locator('#file').setInputFiles(video);
    const result = await page.evaluate(
        (options) => window.lab.run({ ...options, onFrame: (i, jpeg) => window.labFrame(i, jpeg) }),
        options,
    );
    writeFileSync(join(out, `${name}.log.json`), result.log);
    console.log(`${name}: ${result.frames} frames in ${result.seconds.toFixed(0)} s on ${result.delegate}`);
} finally {
    await browser.close();
    await new Promise((done) => server.httpServer.close(done));
}

if (options.trackOnly) process.exit(0);
execFileSync('ffmpeg', [
    '-loglevel', 'error', '-y',
    '-framerate', String(options.fps), '-i', join(frameDir, '%05d.jpg'),
    '-ss', String(options.start + drawFrom), '-t', String(drawLength), '-i', video,
    '-map', '0:v', '-map', '1:a?', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20',
    '-c:a', 'aac', '-shortest', join(out, `${name}.mp4`),
]);
console.log(`Wrote ${join(out, `${name}.mp4`)}`);
