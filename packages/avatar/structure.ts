// Guesses a skeleton's joints from its shape, for when its bone names mean nothing.
// Assumes +Y up and a T- or A-pose. The user can correct it.
import type { RigBone } from '@/retarget';
import type { JointName } from '@/schema';
import { Vector3 } from 'three';

interface Node {
    pos: Vector3;
    children: number[];
    depth: number;  // bones above it
    size: number;   // bones in its subtree
    minY: number;   // over its subtree
    maxY: number;
}

/** The item with the highest score, the first of equals. */
function maxBy<T>(items: readonly T[], score: (item: T) => number): T | undefined {
    return items.length ? items.reduce((best, item) => (score(item) > score(best) ? item : best)) : undefined;
}

export function guessJoints(bones: readonly RigBone[]): Partial<Record<JointName, number>> {
    // The bones as a tree.
    const nodes = bones.map(({ position }): Node => {
        const pos = new Vector3().fromArray(position);
        return { pos, children: [], depth: 0, size: 1, minY: pos.y, maxY: pos.y };
    });
    const measure = (bone: number, depth: number) => {
        const node = nodes[bone]!;
        node.depth = depth;
        for (const child of node.children) {
            measure(child, depth + 1);
            const { size, minY, maxY } = nodes[child]!;
            node.size += size;
            node.minY = Math.min(node.minY, minY);
            node.maxY = Math.max(node.maxY, maxY);
        }
    };
    bones.forEach(({ parent }, bone) => nodes[parent]?.children.push(bone));
    bones.forEach(({ parent }, bone) => parent < 0 && measure(bone, 0));

    const height = Math.max(...nodes.map(({ maxY }) => maxY)) - Math.min(...nodes.map(({ minY }) => minY));
    if (!(height > 0)) return {};

    const y    = (bone: number) => nodes[bone]!.pos.y;
    const minY = (bone: number) => nodes[bone]!.minY;
    const maxY = (bone: number) => nodes[bone]!.maxY;
    const size = (bone: number) => nodes[bone]!.size;
    const near = (a: number, b: number) => nodes[a]!.pos.distanceTo(nodes[b]!.pos) < height * 0.01;

    /** From a bone to its tip through the biggest children, one bone per place. */
    const chain = (start: number, allow: (child: number) => boolean = () => true): number[] => {
        const path = [start];
        for (let bone: number | undefined = start; bone !== undefined; ) {
            bone = maxBy(nodes[bone]!.children.filter(allow), size);
            if (bone === undefined) break;
            if (near(bone, path.at(-1)!)) path.pop();
            path.push(bone);
        }
        return path;
    };
    /** A limb's upper and lower bone: the lower starts nearest the middle. */
    const splitLimb = (limb: number[], end: number, along: (bone: number) => number): [number, number] => {
        const middle = (along(limb[0]!) + along(end)) / 2;
        const lower = maxBy(limb.slice(1), (bone) => -Math.abs(along(bone) - middle))!;
        return [limb[limb.indexOf(lower) - 1]!, lower];
    };

    // Hips: the deepest bone with two branches down to the floor and one up.
    const legsOf = (bone: number) => nodes[bone]!.children.filter((child) => minY(child) < y(bone) - height * 0.25);
    const upsOf  = (bone: number) => nodes[bone]!.children.filter((child) => maxY(child) > y(bone) + height * 0.2);
    const hips = maxBy([...nodes.keys()].filter((bone) => legsOf(bone).length >= 2 && upsOf(bone).length >= 1), (bone) => nodes[bone]!.depth);
    if (hips === undefined) return {};
    const legRoots = legsOf(hips).sort((a, b) => minY(a) - minY(b)).slice(0, 2);
    const spineRoot = maxBy(upsOf(hips).filter((bone) => !legRoots.includes(bone)), maxY);
    if (spineRoot === undefined) return {};
    const joints: Partial<Record<JointName, number>> = { pelvis: hips };

    // Legs: the ankle is the first bone near the floor.
    const legs = legRoots.flatMap((root) => {
        const leg = chain(root);
        const floor = Math.min(...leg.map(y));
        const at = leg.findIndex((bone) => y(bone) < floor + height * 0.12);
        if (at < 2) return [];
        const ankle = leg[at]!;
        const [hip, knee] = splitLimb(leg.slice(0, at), ankle, y);
        return [{ hip, knee, ankle, foot: leg[at + 1] }];
    });

    // The toes point forward, which tells left from right.
    const forward = new Vector3();
    for (const { ankle, foot } of legs) {
        if (foot !== undefined) forward.add(nodes[foot]!.pos.clone().sub(nodes[ankle]!.pos).setY(0));
    }
    if (forward.lengthSq() < 1e-12) forward.set(0, 0, 1);
    forward.normalize();
    const left = new Vector3(forward.z, 0, -forward.x);
    const leftOf = (bone: number, from: number) => nodes[bone]!.pos.clone().sub(nodes[from]!.pos).dot(left);
    const sideOf = (bone: number) => (leftOf(bone, hips) >= 0 ? 'left' : 'right');

    for (const { hip, knee, ankle, foot } of legs) {
        const side = sideOf(knee);
        joints[`${side}_hip`] = hip;
        joints[`${side}_knee`] = knee;
        joints[`${side}_ankle`] = ankle;
        if (foot !== undefined) joints[`${side}_foot`] = foot;
    }

    // Chest: the first bone up the spine with arms, branches reaching sideways but not up, on both sides.
    const reach = (bone: number, from: number): number =>
        Math.max(Math.abs(leftOf(bone, from)), ...nodes[bone]!.children.map((child) => reach(child, from)));
    const spine: number[] = [];
    let chest: number | undefined = spineRoot;
    let arms: number[] = [];
    for (;;) {
        const bone: number = chest;
        const children: number[] = nodes[bone]!.children;
        arms = children.filter((child) => reach(child, bone) > height * 0.15 && maxY(child) < y(bone) + height * 0.15);
        if (new Set(arms.map((arm) => sideOf(chain(arm).at(-1)!))).size === 2) break;
        spine.push(bone);
        chest = maxBy(children.filter((child) => !arms.includes(child) && maxY(child) > y(bone)), size);
        if (chest === undefined) return joints;
    }
    const top = chest;
    const between = spine.filter((bone) => !near(bone, hips) && !near(bone, top));
    joints.spine3 = top;
    if (between.length >= 1) joints.spine1 = between[0]!;
    if (between.length >= 2) joints.spine2 = between[between.length >> 1]!;

    // Neck and head: the branch that keeps going up.
    const neckRoot = maxBy(nodes[top]!.children.filter((child) => !arms.includes(child) && maxY(child) > y(top) + height * 0.05), maxY);
    if (neckRoot !== undefined) {
        const [neck, head] = chain(neckRoot, (child) => y(child) >= y(neckRoot));
        if (head !== undefined) joints.neck = neck!;
        joints.head = head ?? neck!;
    }

    // Arms: the wrist is where the fingers branch, else near the end.
    const out = (bone: number) => Math.abs(leftOf(bone, top));
    for (const root of arms) {
        let arm = chain(root);
        const palm = arm.findIndex((bone) => nodes[bone]!.children.length >= 3);
        if (palm >= 0) arm = arm.slice(0, palm + 1);
        else if (arm.length >= 5) arm.pop();
        const wrist = arm.pop()!;
        const side = sideOf(wrist);
        if (arm.length >= 3 && out(arm[0]!) < height * 0.1) joints[`${side}_collar`] = arm.shift()!;
        if (arm.length < 2) continue;
        const [shoulder, elbow] = splitLimb(arm, wrist, out);
        joints[`${side}_shoulder`] = shoulder;
        joints[`${side}_elbow`] = elbow;
        joints[`${side}_wrist`] = wrist;
    }
    return joints;
}
