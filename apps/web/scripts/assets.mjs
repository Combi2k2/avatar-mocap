// Puts MediaPipe's WASM and models, OpenCV, and a test character, in public/, so nothing loads remotely at runtime.
// Models are checked against pinned hashes. Before changing a version, read plan/reference.md.
import { createHash } from 'node:crypto';
import { copyFile, mkdir, readFile, writeFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const target = join(here, '../public/mediapipe');
const host = 'https://storage.googleapis.com/mediapipe-models';

const MODELS = {
    pose_landmarker_lite: ['pose_landmarker/pose_landmarker_lite/float16/1', '59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a'],
    pose_landmarker_full: ['pose_landmarker/pose_landmarker_full/float16/1', '5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1'],
    pose_landmarker_heavy: ['pose_landmarker/pose_landmarker_heavy/float16/1', '64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b'],
    face_landmarker: ['face_landmarker/face_landmarker/float16/1', '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff'],
    hand_landmarker: ['hand_landmarker/hand_landmarker/float16/1', 'fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1'],
    // Finds people, for posing them one at a time (`perPerson`).
    efficientdet_lite2: ['object_detector/efficientdet_lite2/float16/1', '5d4ebec1029bc9907aeadb9e7b4ac9cb1da6a19d01ad375210a9ae18ba173302', 'tflite'],
};

const sha256 = (bytes) => createHash('sha256').update(bytes).digest('hex');

async function fetchModel(name, [path, expected, extension = 'task']) {
    const file = join(target, 'models', `${name}.${extension}`);
    const existing = await readFile(file).catch(() => null);
    if (existing && sha256(existing) === expected) return;

    console.log(`Downloading ${name}`);
    const response = await fetch(`${host}/${path}/${name}.${extension}`);
    if (!response.ok) throw new Error(`${name}: HTTP ${response.status}`);
    const bytes = Buffer.from(await response.arrayBuffer());
    const actual = sha256(bytes);
    if (actual !== expected) throw new Error(`${name}: expected hash ${expected}, got ${actual}`);
    await writeFile(file, bytes);
}

/** The default test character. CC0, see THIRD_PARTY.md. */
async function fetchCharacter() {
    const expected = '047f5e5fb3bb6d378bd1df16ca6137f2a596c99b3a1b5690b4020c05aaf6f319';
    const folder = join(here, '../public/characters');
    const file = join(folder, 'robot.glb');
    const existing = await readFile(file).catch(() => null);
    if (existing && sha256(existing) === expected) return;

    console.log('Downloading the test character');
    await mkdir(folder, { recursive: true });
    const url = 'https://raw.githubusercontent.com/mrdoob/three.js/r180/examples/models/gltf/RobotExpressive/RobotExpressive.glb';
    const response = await fetch(url);
    if (!response.ok) throw new Error(`robot.glb: HTTP ${response.status}`);
    const bytes = Buffer.from(await response.arrayBuffer());
    const actual = sha256(bytes);
    if (actual !== expected) throw new Error(`robot.glb: expected hash ${expected}, got ${actual}`);
    await writeFile(file, bytes);
}

await mkdir(join(target, 'wasm'), { recursive: true });
await mkdir(join(target, 'models'), { recursive: true });

const require = createRequire(join(here, '../../../package.json'));
const wasm = join(dirname(require.resolve('@mediapipe/tasks-vision')), 'wasm');
for (const name of ['vision_wasm_internal', 'vision_wasm_nosimd_internal']) {
    for (const extension of ['js', 'wasm']) {
        await copyFile(join(wasm, `${name}.${extension}`), join(target, 'wasm', `${name}.${extension}`));
    }
}
// OpenCV, for following the camera's own motion.
const opencv = join(here, '../public/opencv');
await mkdir(opencv, { recursive: true });
await copyFile(join(dirname(require.resolve('@techstark/opencv-js')), 'opencv.js'), join(opencv, 'opencv.js'));
for (const [name, model] of Object.entries(MODELS)) await fetchModel(name, model);
await fetchCharacter();
console.log('Assets are ready');
