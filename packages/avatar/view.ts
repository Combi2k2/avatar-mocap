// Draws the characters on a canvas.
import type { Character } from './character';
import { CAMERA_FOV, CameraPlacer, sightTurn, type PlaceFrame, type PlacePart } from './place';
import {
    Box3,
    Color,
    DirectionalLight,
    GridHelper,
    Group,
    HemisphereLight,
    Mesh,
    PerspectiveCamera,
    Quaternion,
    Scene,
    Vector2,
    Vector3,
    WebGLRenderer,
    type Object3D,
} from 'three';

/** One character on show. */
interface Actor {
    holder: Group;                              // turns and moves the model
    facing: Quaternion;                         // turns it to face +Z
    parts: ReadonlyMap<PlacePart, Object3D>;
    placer: CameraPlacer;
    place: PlaceFrame | null;
}

/** The stage view's camera. */
interface Stage {
    home: Vector3;  // where it stands and aims, before panning
    aim: Vector3;
    band: number;   // how far the hips stray before it pans
    span: number;   // the height it frames
    width: number;  // one place in a row of characters
    near: number;
    far: number;
}

const DEG = Math.PI / 180;
const STAGE_FOV = 30;

/** `stage` shows everyone seen in a row; `camera` shows them as the video's camera saw them. */
export class AvatarView {
    private readonly renderer: WebGLRenderer;
    private readonly scene = new Scene();
    private readonly camera = new PerspectiveCamera(STAGE_FOV);
    private readonly pan = new Vector3();
    private actors: Actor[] = [];
    private stage: Stage | null = null;
    private grid: GridHelper | null = null;
    private mode: 'stage' | 'camera' = 'stage';
    private videoAspect = 16 / 9;

    /** `transparent`: for drawing over a video. */
    constructor(private readonly canvas: HTMLCanvasElement, { transparent = false } = {}) {
        this.renderer = new WebGLRenderer({ canvas, antialias: true, alpha: transparent, preserveDrawingBuffer: transparent });
        if (!transparent) this.scene.background = new Color('#eef0ee');
        const sun = new DirectionalLight('#ffffff', 2);
        sun.position.set(1, 2, 3);
        this.scene.add(sun, new HemisphereLight('#ffffff', '#8a8f8a', 2));
    }

    /** Shows these characters, the main one first, each turned by its own `facing`. */
    show(characters: readonly Character[]): void {
        for (const { holder } of this.actors) {
            this.scene.remove(holder);
            holder.traverse((object) => {
                if (!(object instanceof Mesh)) return;
                object.geometry.dispose();
                for (const material of [object.material].flat()) material.dispose();
            });
        }
        this.actors = characters.map(({ model, rig, bones, eyes, facing }) => {
            const holder = new Group();
            holder.quaternion.copy(facing);
            holder.add(model);
            this.scene.add(holder);
            const parts = new Map(Object.entries(rig.joints).map(([joint, bone]): [PlacePart, Object3D] => [joint as PlacePart, bones[bone]!]));
            if (eyes.left) parts.set('leftEye', eyes.left);
            if (eyes.right) parts.set('rightEye', eyes.right);
            return { holder, facing: facing.clone(), parts, placer: new CameraPlacer(), place: null };
        });
        this.setStage(this.actors[0]!.holder);
        this.render();
    }

    /** Fits the stage around the main character. */
    private setStage(holder: Group): void {
        holder.updateWorldMatrix(true, true);
        const box = new Box3().setFromObject(holder, true);
        const size = box.getSize(new Vector3());
        const aim = box.getCenter(new Vector3());
        const span = Math.max(size.x, size.y) * 1.5; // room to move
        const distance = span / (2 * Math.tan((STAGE_FOV / 2) * DEG));
        this.stage = {
            home: aim.clone().setZ(box.max.z + distance),
            aim,
            band: span * 0.2,
            span,
            width: Math.max(size.x, size.y / 2) * 1.2,
            near: distance / 100,
            far: distance * 100,
        };
        this.pan.set(0, 0, 0);

        if (this.grid) this.scene.remove(this.grid);
        this.grid = new GridHelper(span * 2, 10, '#b4bab4', '#d3d7d3');
        this.grid.position.y = box.min.y;
        this.scene.add(this.grid);
    }

    /** `videoAspect`: width over height, for the camera view. */
    setMode(mode: 'stage' | 'camera', videoAspect = this.videoAspect): void {
        this.mode = mode;
        this.videoAspect = videoAspect;
    }

    /** Where a character's person was seen; null hides it in the camera view. */
    place(index: number, place: PlaceFrame | null): void {
        const actor = this.actors[index];
        if (actor) actor.place = place;
    }

    render(): void {
        const { clientWidth: width, clientHeight: height } = this.canvas;
        if (width && height) {
            const ratio = Math.min(window.devicePixelRatio, 2);
            if (this.canvas.width !== Math.round(width * ratio) || this.canvas.height !== Math.round(height * ratio)) {
                this.renderer.setPixelRatio(ratio);
                this.renderer.setSize(width, height, false);
            }
            this.camera.aspect = width / height;
        }
        if (this.mode === 'camera') this.arrangeForCamera();
        else this.arrangeForStage();
        if (this.grid) this.grid.visible = this.mode === 'stage';
        this.camera.updateProjectionMatrix();
        if (width && height) this.renderer.render(this.scene, this.camera);
    }

    /** Everyone seen in a row, ordered as in the picture; a lone main character is followed by panning. */
    private arrangeForStage(): void {
        if (!this.stage) return;
        const { home, aim, band, span, width, near, far } = this.stage;
        const across = ({ place }: Actor) => (place?.pts.length ? place.pts.reduce((sum, { pos }) => sum + pos.x, 0) / place.pts.length : 0.5);
        const row = this.actors.filter((actor, i) => i === 0 || actor.place).sort((a, b) => across(a) - across(b));
        for (const { holder } of this.actors) holder.visible = false;
        row.forEach(({ holder, facing }, k) => {
            holder.visible = true;
            holder.position.set((k - (row.length - 1) / 2) * width, 0, 0);
            holder.quaternion.copy(facing);
        });
        const hips = this.actors[0]?.parts.get('pelvis');
        if (row.length > 1) this.pan.set(0, 0, 0);
        else if (hips) {
            const x = hips.getWorldPosition(new Vector3()).x - aim.x;
            this.pan.x = Math.min(Math.max(this.pan.x, x - band), x + band);
        }
        // Back away until a row fits across, with a place to spare for walking about.
        const back = row.length > 1 ? Math.max(1, ((row.length + 1) * width) / (span * this.camera.aspect)) : 1;
        Object.assign(this.camera, { fov: STAGE_FOV, near, far: far * back });
        this.camera.position.copy(home).sub(aim).multiplyScalar(back).add(aim).add(this.pan);
        this.camera.lookAt(aim.clone().add(this.pan));
    }

    /** The camera at the origin, each character placed as its person looks. */
    private arrangeForCamera(): void {
        // Wide enough to fit the whole video frame.
        const fit = Math.max(1, this.videoAspect / this.camera.aspect);
        const fov = (2 * Math.atan(Math.tan((CAMERA_FOV / 2) * DEG) * fit)) / DEG;
        Object.assign(this.camera, { fov, near: 0.05, far: 500 });
        this.camera.position.set(0, 0, 0);
        this.camera.lookAt(0, 0, -1);

        // Each person's parts against their character's, turned to face as seen and posed at the origin.
        for (const { holder, facing, parts, placer, place } of this.actors) {
            holder.visible = false;
            if (!place) {
                placer.reset();
                continue;
            }
            const shared = place.pts.filter(({ part }) => parts.has(part));
            const seen = shared.map(({ pos }) => new Vector2((pos.x - 0.5) * this.videoAspect, 0.5 - pos.y));
            if (seen.length) holder.quaternion.copy(sightTurn(seen)).multiply(facing);
            holder.position.set(0, 0, 0);
            holder.updateMatrixWorld(true);
            const own = shared.map(({ part }) => parts.get(part)!.getWorldPosition(new Vector3()));
            const hips = ['left_hip', 'right_hip'].map((hip) => shared.findIndex(({ part }) => part === hip)).filter((i) => i >= 0);
            const placed = placer.place(place.t, seen, own, hips);
            if (!placed) continue;
            holder.position.copy(placed);
            holder.visible = true;
        }
    }
}
