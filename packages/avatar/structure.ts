import type { JointName } from '@/schema';
import type { RigBone } from '@/retarget';
import { Vector3 } from 'three';

type Joints = Partial<Record<JointName, number>>;

interface Node {
    position: Vector3;
    children: number[];
    minY: number; // over the whole subtree
    maxY: number;
    size: number;
}

/**
 * Finds a humanoid in a skeleton from its shape alone, for rigs whose bone names mean nothing to
 * us. It assumes +Y is up, as glTF requires, and a T-pose or A-pose:
 * - the hips are the lowest bone with two branches reaching the floor and one reaching up
 * - the feet say which way is forward, so left and right don't depend on the model's facing
 * - the chest is the first bone up the spine with branches reaching out to both sides
 * - each limb is a chain, split at the bone nearest its middle
 * It can be wrong, so the app shows the result for the user to confirm.
 */
export function guessJoints(bones: readonly RigBone[]): Joints {
    if (bones.length === 0) return {};
    const nodes: Node[] = bones.map(({ position }) => ({
        position: new Vector3().fromArray(position),
        children: [],
        minY: Infinity,
        maxY: -Infinity,
        size: 0,
    }));
    bones.forEach(({ parent }, bone) => {
        if (parent >= 0) nodes[parent]!.children.push(bone);
    });
    const measure = (bone: number): void => {
        const node = nodes[bone]!;
        node.minY = node.maxY = node.position.y;
        node.size = 1;
        for (const child of node.children) {
            measure(child);
            const c = nodes[child]!;
            node.minY = Math.min(node.minY, c.minY);
            node.maxY = Math.max(node.maxY, c.maxY);
            node.size += c.size;
        }
    };
    bones.forEach(({ parent }, bone) => parent < 0 && measure(bone));
    const ys = nodes.map(({ position }) => position.y);
    const height = Math.max(...ys) - Math.min(...ys);
    if (!(height > 0)) return {};
    const near = (a: number, b: number) => nodes[a]!.position.distanceTo(nodes[b]!.position) < height * 0.01;

    /** Follows the biggest child to the end, skipping bones that sit on their parent. */
    const chain = (start: number, allow: (child: number) => boolean = () => true): number[] => {
        const result = [start];
        for (let bone = start; ; ) {
            const options = nodes[bone]!.children.filter(allow);
            if (options.length === 0) break;
            bone = options.reduce((best, child) => (nodes[child]!.size > nodes[best]!.size ? child : best));
            if (!near(bone, result.at(-1)!)) result.push(bone);
            else result[result.length - 1] = bone;
        }
        return result;
    };

    // Hips: two branches down to the floor and one up.
    let hips = -1;
    let legRoots: number[] = [];
    let spineRoot = -1;
    let depthBest = -1;
    const depth = (bone: number) => {
        let d = 0;
        for (let p = bones[bone]!.parent; p >= 0; p = bones[p]!.parent) d++;
        return d;
    };
    nodes.forEach((node, bone) => {
        const down = node.children.filter((c) => nodes[c]!.minY < node.position.y - height * 0.25);
        const up = node.children.filter((c) => nodes[c]!.maxY > node.position.y + height * 0.2);
        if (down.length >= 2 && up.length >= 1 && depth(bone) > depthBest) {
            hips = bone;
            depthBest = depth(bone);
            legRoots = down.sort((a, b) => nodes[a]!.minY - nodes[b]!.minY).slice(0, 2);
            spineRoot = up.filter((c) => !legRoots.includes(c)).sort((a, b) => nodes[b]!.maxY - nodes[a]!.maxY)[0] ?? -1;
        }
    });
    if (hips < 0 || spineRoot < 0) return {};
    const joints: Joints = { pelvis: hips };

    // Legs, and which way the toes point.
    const legs = legRoots.map((root) => {
        const bonesOfLeg = chain(root);
        const lowest = Math.min(...bonesOfLeg.map((b) => nodes[b]!.position.y));
        const ankleAt = bonesOfLeg.findIndex((b) => nodes[b]!.position.y < lowest + height * 0.12);
        const above = bonesOfLeg.slice(0, ankleAt);
        if (ankleAt < 2) return null;
        const mid = (nodes[above[0]!]!.position.y + nodes[bonesOfLeg[ankleAt]!]!.position.y) / 2;
        let kneeAt = 1;
        above.forEach((b, i) => {
            if (i >= 1 && Math.abs(nodes[b]!.position.y - mid) < Math.abs(nodes[above[kneeAt]!]!.position.y - mid)) kneeAt = i;
        });
        return {
            hip: above[kneeAt - 1]!,
            knee: above[kneeAt]!,
            ankle: bonesOfLeg[ankleAt]!,
            foot: bonesOfLeg[ankleAt + 1],
        };
    });
    const forward = new Vector3();
    for (const leg of legs) {
        if (leg?.foot !== undefined) forward.add(nodes[leg.foot]!.position.clone().sub(nodes[leg.ankle]!.position).setY(0));
    }
    if (forward.lengthSq() < 1e-12) forward.set(0, 0, 1);
    forward.normalize();
    const left = new Vector3(forward.z, 0, -forward.x); // up x forward
    const centre = nodes[hips]!.position;
    const sideOf = (bone: number) => (nodes[bone]!.position.clone().sub(centre).dot(left) >= 0 ? 'left' : 'right');

    for (const leg of legs) {
        if (!leg) continue;
        const side = sideOf(leg.knee);
        joints[`${side}_hip`] = leg.hip;
        joints[`${side}_knee`] = leg.knee;
        joints[`${side}_ankle`] = leg.ankle;
        if (leg.foot !== undefined) joints[`${side}_foot`] = leg.foot;
    }

    // Up the spine to the chest, where the arms branch off.
    const lateral = (from: number, bone: number) => {
        let reach = 0;
        const visit = (b: number) => {
            reach = Math.max(reach, Math.abs(nodes[b]!.position.clone().sub(nodes[from]!.position).dot(left)));
            nodes[b]!.children.forEach(visit);
        };
        visit(bone);
        return reach;
    };
    const spine = [hips];
    let chest = -1;
    let arms: number[] = [];
    for (let bone = spineRoot; bone >= 0; ) {
        spine.push(bone);
        const { children } = nodes[bone]!;
        // An arm reaches out sideways and stays low. The spine also carries the arms, but it
        // reaches up to the head, so it doesn't count.
        const out = children.filter(
            (c) => lateral(bone, c) > height * 0.15 && nodes[c]!.maxY < nodes[bone]!.position.y + height * 0.15,
        );
        const sides = new Set(out.map((c) => sideOf(chain(c).at(-1)!)));
        if (out.length >= 2 && sides.size === 2) {
            chest = bone;
            arms = out;
            break;
        }
        const up = children.filter((c) => !out.includes(c) && nodes[c]!.maxY > nodes[bone]!.position.y);
        bone = up.sort((a, b) => nodes[b]!.size - nodes[a]!.size)[0] ?? -1;
    }
    if (chest < 0) return joints;

    const between = spine.slice(1, -1).filter((b) => !near(b, hips) && !near(b, chest));
    joints.spine3 = chest;
    if (between.length >= 1) joints.spine1 = between[0]!;
    if (between.length >= 2) joints.spine2 = between[Math.floor(between.length / 2)]!;

    // Neck and head: the branch that keeps going up.
    const headRoot = nodes[chest]!.children
        .filter((c) => !arms.includes(c) && nodes[c]!.maxY > nodes[chest]!.position.y + height * 0.05)
        .sort((a, b) => nodes[b]!.maxY - nodes[a]!.maxY)[0];
    if (headRoot !== undefined) {
        const up = chain(headRoot, (c) => nodes[c]!.position.y >= nodes[headRoot]!.position.y);
        if (up.length >= 2) {
            joints.neck = up[0]!;
            joints.head = up[1]!;
        } else joints.head = up[0]!;
    }

    // Arms: the wrist is where the fingers branch, or the end of the chain.
    const reach = (bone: number) => Math.abs(nodes[bone]!.position.clone().sub(nodes[chest]!.position).dot(left));
    for (const root of arms) {
        let arm = chain(root);
        const fingersAt = arm.findIndex((b) => nodes[b]!.children.length >= 3);
        if (fingersAt >= 0) arm = arm.slice(0, fingersAt + 1);
        else if (arm.length >= 5 && nodes[arm.at(-1)!]!.children.length === 0) arm = arm.slice(0, -1);
        const wrist = arm.at(-1)!;
        let before = arm.slice(0, -1);
        const side = sideOf(wrist);
        if (before.length >= 3 && reach(before[0]!) < height * 0.1) {
            joints[`${side}_collar`] = before[0]!;
            before = before.slice(1);
        }
        if (before.length < 2) continue;
        const mid = (reach(before[0]!) + reach(wrist)) / 2;
        let elbowAt = 1;
        before.forEach((b, i) => {
            if (i >= 1 && Math.abs(reach(b) - mid) < Math.abs(reach(before[elbowAt]!) - mid)) elbowAt = i;
        });
        joints[`${side}_shoulder`] = before[elbowAt - 1]!;
        joints[`${side}_elbow`] = before[elbowAt]!;
        joints[`${side}_wrist`] = wrist;
    }
    return joints;
}
