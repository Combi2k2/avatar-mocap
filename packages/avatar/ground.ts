// A floor for the camera view, to show depth: a grid at the lowest sole or toe, and a soft round shadow
// under each character's hips that shrinks and fades as they leave the floor. The grid's lines are fixed
// in the camera's frame, so characters move over it rather than carrying it with them.
import { CanvasTexture, CircleGeometry, GridHelper, Group, Mesh, MeshBasicMaterial, type Vector3 } from 'three';

const GRID_SPAN = 24;   // leg lengths across
const GRID_LINES = 48;  // so a cell is half a leg
const EASE = 0.15;      // share of the way to a new floor height per frame
const SOLE = 0.1;       // the sole below the ankle, in leg lengths
const RADIUS = 0.45;    // a shadow's radius on the floor, in leg lengths
const FADE = 1;         // a shadow is gone this many leg lengths above the floor
const DARKNESS = 0.45;

/** One character, in world space. */
export interface Standing {
    hips: Vector3;
    ankles: readonly Vector3[];
    toes: readonly Vector3[];
    leg: number;        // hip to ankle, through the knee
}

export class Ground {
    readonly group = new Group();
    private readonly grid = new GridHelper(1, GRID_LINES, '#9aa29a', '#c9cec9');
    private readonly texture = blob();
    private readonly shadows: Mesh<CircleGeometry, MeshBasicMaterial>[] = [];
    private floor: number | null = null;
    private cell: number | null = null;   // set by the first people seen, so lines don't shift

    constructor() {
        this.group.add(this.grid);
    }

    update(people: readonly Standing[]): void {
        this.group.visible = people.length > 0;
        if (!people.length) {
            this.floor = this.cell = null;
            return;
        }
        const lowest = Math.min(...people.map(bottom));
        const floor = (this.floor = this.floor === null ? lowest : this.floor + (lowest - this.floor) * EASE);
        const mean = (pick: (one: Standing) => number) => people.reduce((sum, one) => sum + pick(one), 0) / people.length;
        const cell = (this.cell ??= (mean((one) => one.leg) * GRID_SPAN) / GRID_LINES);
        // Centred on the camera's axis, at the people's depth rounded to whole cells.
        this.grid.position.set(0, floor, 2 * cell * Math.round(mean((one) => one.hips.z) / (2 * cell)));
        this.grid.scale.setScalar(cell * GRID_LINES);

        while (this.shadows.length < people.length) {
            const shadow = new Mesh(new CircleGeometry(1, 32), new MeshBasicMaterial({ map: this.texture, transparent: true, depthWrite: false }));
            shadow.rotation.x = -Math.PI / 2;
            shadow.renderOrder = 1;
            this.shadows.push(shadow);
            this.group.add(shadow);
        }
        this.shadows.forEach((shadow, i) => {
            const one = people[i];
            shadow.visible = !!one;
            if (!one) return;
            const up = Math.min(Math.max((bottom(one) - floor) / (FADE * one.leg), 0), 1);
            shadow.position.set(one.hips.x, floor + 0.002 * one.leg, one.hips.z);
            shadow.scale.setScalar(RADIUS * one.leg * (1 - 0.4 * up));
            shadow.material.opacity = DARKNESS * (1 - up);
        });
    }
}

/** A character's lowest point: a sole below an ankle, or a toe. */
function bottom({ ankles, toes, leg }: Standing): number {
    return Math.min(...ankles.map(({ y }) => y - SOLE * leg), ...toes.map(({ y }) => y));
}

/** A dark disc fading out to its edge. */
function blob(): CanvasTexture {
    const canvas = document.createElement('canvas');
    canvas.width = canvas.height = 64;
    const context = canvas.getContext('2d')!;
    const gradient = context.createRadialGradient(32, 32, 0, 32, 32, 32);
    gradient.addColorStop(0, 'rgba(0, 0, 0, 1)');
    gradient.addColorStop(1, 'rgba(0, 0, 0, 0)');
    context.fillStyle = gradient;
    context.fillRect(0, 0, 64, 64);
    return new CanvasTexture(canvas);
}
