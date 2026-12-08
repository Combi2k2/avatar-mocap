import {
    Box3,
    Color,
    DirectionalLight,
    Group,
    HemisphereLight,
    Mesh,
    type Object3D,
    OrthographicCamera,
    PerspectiveCamera,
    Quaternion,
    Scene,
    Vector3,
    WebGLRenderer,
    GridHelper,
} from 'three';
import { GLTFLoader, type GLTF } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { Character } from './character';
import { CAMERA_FOV, CameraPlacer, type CameraPlace } from './place';
import { readExpressions } from './vrm';

const SHOT_SIZE = 768;

export async function loadCharacter(url: string): Promise<Character> {
    const gltf: GLTF = await new GLTFLoader().loadAsync(url);
    const character = new Character(gltf.scene);
    character.setExpressions(readExpressions(gltf));
    return character;
}

function dispose(group: Group): void {
    group.traverse((object) => {
        if (!(object instanceof Mesh)) return;
        object.geometry.dispose();
        for (const material of [object.material].flat()) material.dispose();
    });
}

const STAGE_FOV = 30;

/** `stage`: the main character, the camera panning to follow. `camera`: everyone as the video's camera saw them. */
export class AvatarView {
    private readonly renderer: WebGLRenderer;
    private readonly scene = new Scene();
    private readonly camera = new PerspectiveCamera(STAGE_FOV, 1, 0.01, 1000);
    private holders: Group[] = [];
    private facing = new Quaternion(); // the turn that makes the characters face +Z
    private places: (CameraPlace | null)[] = [];
    private hips: (Object3D | null)[] = []; // each character's hips bone, which the camera view places
    private placers: CameraPlacer[] = []; // each character's placement over time
    private sizes: { height: number; hipHeight: number }[] = []; // each character standing, at scale 1
    private mode: 'stage' | 'camera' = 'stage';
    private videoAspect = 16 / 9;
    private stageClip = { near: 0.01, far: 1000 };
    private grid: GridHelper | null = null;
    /** The bone the camera keeps in view, with the camera's place and aim when it's centred. */
    private follow: { hips: Object3D; home: Vector3; aim: Vector3; band: number } | null = null;
    private readonly pan = new Vector3();

    /** `transparent` leaves the background clear, for drawing the characters over a video. */
    constructor(
        private readonly canvas: HTMLCanvasElement,
        { transparent = false }: { transparent?: boolean } = {},
    ) {
        this.renderer = new WebGLRenderer({ canvas, antialias: true, alpha: transparent, preserveDrawingBuffer: transparent });
        if (!transparent) this.scene.background = new Color('#eef0ee');
        this.scene.add(new HemisphereLight('#ffffff', '#8a8f8a', 2));
        const sun = new DirectionalLight('#ffffff', 2);
        sun.position.set(1, 2, 3);
        this.scene.add(sun);
    }

    /** The character the stage view shows, and the one recorded. */
    private get holder(): Group {
        return this.holders[0]!;
    }

    show(character: Character, facing: Quaternion): void {
        this.showAll([character], facing);
    }

    /** Shows several characters, one per person, the main one first. Each must be its own copy. */
    showAll(characters: readonly Character[], facing: Quaternion): void {
        for (const holder of this.holders) {
            dispose(holder);
            this.scene.remove(holder);
        }
        this.facing = facing.clone();
        this.holders = characters.map((one) => {
            const holder = new Group();
            holder.quaternion.copy(facing);
            holder.add(one.model);
            this.scene.add(holder);
            return holder;
        });
        this.places = characters.map(() => null);
        this.placers = characters.map(() => new CameraPlacer());
        this.hips = characters.map((one) => {
            const pelvis = one.rig.joints.pelvis;
            return pelvis === undefined ? null : (one.boneObjects[pelvis] ?? null);
        });
        this.sizes = this.holders.map((holder, i) => {
            holder.updateWorldMatrix(true, true);
            const box = new Box3().setFromObject(holder, true);
            const hips = this.hips[i]?.getWorldPosition(new Vector3()).y ?? box.getCenter(new Vector3()).y;
            return { height: box.max.y - box.min.y, hipHeight: hips - box.min.y };
        });
        const character = characters[0]!;
        this.holder.updateWorldMatrix(true, true);

        const box = new Box3().setFromObject(character.model, true);
        const size = box.getSize(new Vector3());
        const centre = box.getCenter(new Vector3());
        // Room for arms out and a step to either side.
        const span = Math.max(size.y, size.x) * 1.5;
        const distance = span / (2 * Math.tan((this.camera.fov * Math.PI) / 360));
        this.camera.position.set(centre.x, centre.y, box.max.z + distance);
        this.camera.lookAt(centre);
        const hips = this.hips[0];
        this.pan.set(0, 0, 0);
        // The character may walk anywhere in the middle 40% of the view before the camera pans.
        this.follow = hips ? { hips, home: this.camera.position.clone(), aim: centre.clone(), band: span * 0.2 } : null;
        this.camera.near = distance / 100;
        this.camera.far = distance * 100;
        this.stageClip = { near: this.camera.near, far: this.camera.far };

        if (this.grid) this.scene.remove(this.grid);
        this.grid = new GridHelper(span * 2, 10, '#b4bab4', '#d3d7d3');
        this.grid.position.y = box.min.y;
        this.scene.add(this.grid);
        this.render();
    }

    /** Photographs a box of scene space from the front, for finding the face; returns the square it covers. */
    async shootFace(box: Box3): Promise<{ image: ImageBitmap; left: number; top: number; span: number }> {
        const centre = box.getCenter(new Vector3());
        const size = box.getSize(new Vector3());
        const span = Math.max(size.x, size.y);
        const left = centre.x - span / 2;
        const top = centre.y + span / 2;
        const camera = new OrthographicCamera(left, left + span, top, top - span, span * 0.01, span * 10);
        camera.position.set(0, 0, box.max.z + span);
        this.arrangeForStage(); // face space is the main character's, unmoved

        if (this.grid) this.grid.visible = false;
        this.renderer.setPixelRatio(1);
        this.renderer.setSize(SHOT_SIZE, SHOT_SIZE, false);
        this.renderer.render(this.scene, camera);
        // A WebGL canvas is only readable straight after drawing, so this comes before any await.
        const image = createImageBitmap(this.canvas);
        if (this.grid) this.grid.visible = true;
        const shot = { image: await image, left, top, span };
        this.render();
        return shot;
    }

    /** Pans sideways just enough to keep the character's hips in the middle of the view. */
    private keepInView(): void {
        if (!this.follow) return;
        const { hips, home, aim, band } = this.follow;
        const x = hips.getWorldPosition(new Vector3()).x - aim.x;
        if (x > this.pan.x + band) this.pan.x = x - band;
        else if (x < this.pan.x - band) this.pan.x = x + band;
        this.camera.position.copy(home).add(this.pan);
        this.camera.lookAt(aim.clone().add(this.pan));
    }

    /** `camera` needs the video's width over height, to frame it the same way. */
    setMode(mode: 'stage' | 'camera', videoAspect = this.videoAspect): void {
        this.mode = mode;
        this.videoAspect = videoAspect;
    }

    /** Where the video's camera saw character `index`'s person, or null to hide it in the camera view. */
    place(index: number, place: CameraPlace | null): void {
        if (index < this.places.length) this.places[index] = place;
    }

    /** The vertical field of view that fits the whole video frame in the canvas. */
    private cameraFov(): number {
        const fit = Math.max(1, this.videoAspect / this.camera.aspect);
        return (2 * Math.atan(Math.tan((CAMERA_FOV * Math.PI) / 360) * fit) * 180) / Math.PI;
    }

    /**
     * The camera at the origin looking down -Z; each character where its person was in the picture, as
     * far as their size says, turned by their line of sight (the tracker's turn is relative to it).
     */
    private arrangeForCamera(): void {
        this.camera.position.set(0, 0, 0);
        this.camera.lookAt(0, 0, -1);
        this.camera.near = 0.05;
        this.camera.far = 500;
        if (this.grid) this.grid.visible = false;
        this.holders.forEach((holder, i) => {
            const place = this.places[i];
            holder.visible = !!place && place.metresPerImage > 0;
            const placed = this.placers[i]!.place(holder.visible ? place : null, this.sizes[i]!);
            if (!placed) return;
            holder.quaternion.copy(placed.turn).multiply(this.facing);
            holder.scale.setScalar(placed.scale);
            holder.position.set(0, 0, 0);
            holder.updateMatrixWorld(true);
            const hips = this.hips[i];
            if (hips) holder.position.copy(placed.hips.clone().sub(hips.getWorldPosition(new Vector3())));
        });
    }

    private arrangeForStage(): void {
        this.camera.fov = STAGE_FOV;
        this.camera.near = this.stageClip.near;
        this.camera.far = this.stageClip.far;
        if (this.grid) this.grid.visible = true;
        this.holders.forEach((holder, i) => {
            holder.visible = i === 0;
            holder.scale.setScalar(1);
            holder.position.set(0, 0, 0);
            holder.quaternion.copy(this.facing);
        });
        this.keepInView();
    }

    render(): void {
        if (this.mode === 'camera') this.arrangeForCamera();
        else this.arrangeForStage();
        const { clientWidth: width, clientHeight: height } = this.canvas;
        if (width === 0 || height === 0) return;
        const ratio = Math.min(window.devicePixelRatio, 2);
        if (this.canvas.width !== Math.round(width * ratio) || this.canvas.height !== Math.round(height * ratio)) {
            this.renderer.setPixelRatio(ratio);
            this.renderer.setSize(width, height, false);
            this.camera.aspect = width / height;
        }
        if (this.mode === 'camera') this.camera.fov = this.cameraFov();
        this.camera.updateProjectionMatrix();
        this.renderer.render(this.scene, this.camera);
    }
}
