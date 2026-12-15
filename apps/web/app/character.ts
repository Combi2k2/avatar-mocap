// The characters: one per person followed, each moved by its own solver and face. Person 1's is the
// main character: the stage fits it, and the calibration and bone mapping are its.
import { areaOf, inFirst, StillView, type CameraPose, type PersonResult } from '@/capture';
import type { MotionFrame } from '@/schema';
import { loadCharacter, makePlaceFrame, type Character } from '@/avatar';
import { FaceDriver } from '@/face';
import { MissingBonesError, Retargeter } from '@/retarget';
import { BodySolver, BoneLengthEstimator } from '@/solver';
import { Quaternion } from 'three';
import { readMapping, renderMapping, saveMapping, savedMapping } from './mapping';
import { app, aspect, element, robotUrl, view } from './state';

const characterLabel = element('character');
const viewMode = element<HTMLSelectElement>('view-mode');
const peopleCount = element<HTMLSelectElement>('people');
const peopleList = element('people-list');
const mappingRows = element('mapping-rows');
const mappingNote = element('mapping-note');

/** Every character on offer: the robot, then whatever was uploaded this visit. */
const catalogue: { name: string; url: string }[] = [];
/** Each person's character, as an index into `catalogue`. */
const chosen: number[] = [];

/** One person followed, and their character. */
interface Person {
    url: string;                    // the one chosen
    name: string;                   // the one shown
    character: Character;
    retargeter: Retargeter | null;  // null when the model can't take a body; its head may still turn
    missing: string[];              // the joints it has no bone for, then
    solver: BodySolver;             // their tracking to motion, anew when someone new takes the slot
    driver: FaceDriver;
}
let people: Person[] = [];
let loading = 0;

/** Everyone but the user, who may calibrate, has typical bones. */
const TYPICAL = new BoneLengthEstimator().skeletons();
const skeletonsFor = (slot: number) => (slot === 0 ? app.skeletons : TYPICAL);
const tracking = (slot: number) => ({ solver: new BodySolver(skeletonsFor(slot), { imageAspect: aspect() }), driver: new FaceDriver() });

/** Fits a character to a person's skeleton, turning it to face us, and starts their tracking afresh. */
function fit(character: Character, slot: number): Pick<Person, 'retargeter' | 'missing' | 'solver' | 'driver'> {
    let retargeter: Retargeter | null = null;
    let missing: string[] = [];
    try {
        retargeter = new Retargeter(character.rig, skeletonsFor(slot).body);
    } catch (error) {
        if (!(error instanceof MissingBonesError)) throw error;
        missing = error.missing.map((joint) => joint.replaceAll('_', ' '));
    }
    character.facing = retargeter?.facing ?? new Quaternion();
    return { retargeter, missing, ...tracking(slot) };
}

/** Fits everyone again: after calibrating, remapping, or starting the source. */
export function refitPeople(): void {
    people.forEach((person, slot) => Object.assign(person, fit(person.character, slot)));
    showCharacters();
    describeMain();
}

/** Recentres everyone where they stand. */
export function recentre(): void {
    for (const { retargeter } of people) retargeter?.recentre();
}

/** Shows everyone followed, in a row on the stage or as the camera saw them. */
function showCharacters(): void {
    const main = people[0];
    if (!main) return;
    view.show(people.map(({ character }) => character));
    if (viewMode.value === 'camera' && main.retargeter) view.setMode('camera', aspect());
    else view.setMode('stage');
}

/** What the main character is and can do, and its bone mapping. */
function describeMain(): void {
    const main = people[0];
    if (!main) return;
    const { name, character, retargeter, missing } = main;
    characterLabel.textContent = retargeter ? `${name}: ${character.summary}`
        : character.hasHead ? `${name}: ${character.summary}. Only the head moves: this model lacks bones for ${missing.join(', ')}. Map them under Bone mapping to drive the body.`
        : `${name} can't be used yet: ${missing.join(', ')} have no bone, and there's no head. Map them under Bone mapping.`;
    if (!retargeter && !character.hasHead) element<HTMLDetailsElement>('mapping').open = true;
    renderMapping(mappingRows, mappingNote, character);
}

/** Loads each person's character, keeping the ones that haven't changed, except `reload`'s. */
export async function loadCharacters(reload?: number): Promise<void> {
    const load = ++loading;
    const next = await Promise.all(Array.from({ length: Number(peopleCount.value) }, async (_, slot): Promise<Person> => {
        const { name, url } = catalogue[chosen[slot] ?? 0]!;
        const kept = people[slot];
        if (kept?.url === url && slot !== reload) return kept;
        // A model that won't load leaves the robot in its place, so every slot keeps a character.
        let note = '';
        const character = await loadCharacter(url).catch((error: unknown) => {
            note = `Can't be used, showing the robot: ${error instanceof Error ? error.message : String(error)}`;
            return loadCharacter(robotUrl());
        });
        const saved = savedMapping(character);
        if (saved) character.remap(saved);
        const person: Person = { url, name: note ? 'Robot' : name, character, ...fit(character, slot) };
        if (slot && !person.retargeter) note ||= character.hasHead ? 'Only the head moves: this model has no humanoid body.' : 'This model has no humanoid body to drive.';
        noteFor(slot, note);
        return person;
    }));
    if (load !== loading) return; // a newer choice is loading
    people = next;
    showCharacters();
    describeMain();
}

/** With the camera's motion taken out: the still view, anew each time it is switched on. */
let still: StillView | null = null;

/** Where the still view shows a point of this picture; undefined when the camera's motion is left in. */
function stillView(found: readonly PersonResult[], camera: CameraPose | undefined) {
    if (!camera) {
        still = null;
        return undefined;
    }
    still ??= new StillView();
    const seen = found.flatMap(({ rawFrame: { pose } }) => (pose ? inFirst(camera.toFirst, pose.image) : []));
    still.update(found[0]!.rawFrame.t, areaOf(seen));
    return still.show(camera.toFirst);
}

/** Moves each person's character to their tracking and places them as the camera saw them; returns the main person's motion. */
export function drivePeople(found: readonly PersonResult[], camera?: CameraPose): MotionFrame | undefined {
    const show = stillView(found, camera);
    let main: MotionFrame | undefined;
    people.forEach((person, slot) => {
        const one = found.find((candidate) => candidate.slot === slot);
        if (!one) {
            view.place(slot, null);
            return;
        }
        if (one.fresh) Object.assign(person, tracking(slot));
        const { capFrame: frame } = one;
        const { character, retargeter, solver, driver } = person;
        const motion = solver.solve(frame);
        if (retargeter) character.apply(retargeter.apply(motion));
        else if (frame.face && character.hasHead) character.applyHead(new Quaternion().fromArray(frame.face.headRotation));
        character.applyFace(driver.update(frame.t, frame.face));
        if (frame.body) view.place(slot, makePlaceFrame(frame.body, frame.t, show)); // a detector blink keeps the last place
        if (slot === 0) main = motion;
    });
    if (people.length) view.render();
    return main;
}

/** A short message under one person's row. */
function noteFor(slot: number, text: string): void {
    const note = peopleList.querySelector<HTMLElement>(`[data-slot="${slot}"] .note`);
    if (note) note.textContent = text;
}

/** One row per person: who they are, and a character to pick or upload. */
export function renderPeople(): void {
    const count = Number(peopleCount.value);
    peopleList.replaceChildren(
        ...Array.from({ length: count }, (_, slot) => {
            const row = document.createElement('li');
            row.dataset.slot = String(slot);
            const who = document.createElement('span');
            who.className = 'who';
            who.textContent = slot === 0 ? 'Person 1 · main' : `Person ${slot + 1}`;
            const select = document.createElement('select');
            select.setAttribute('aria-label', `Person ${slot + 1}'s character`);
            catalogue.forEach(({ name }, i) => select.append(new Option(name, String(i), false, i === (chosen[slot] ?? 0))));
            select.addEventListener('change', () => choose(slot, Number(select.value)));
            const upload = document.createElement('label');
            upload.className = 'upload';
            const file = document.createElement('input');
            file.type = 'file';
            file.accept = '.glb,.vrm';
            file.setAttribute('aria-label', `Upload a character for person ${slot + 1}`);
            file.addEventListener('change', () => {
                const picked = file.files?.[0];
                if (!picked) return;
                catalogue.push({ name: picked.name, url: URL.createObjectURL(picked) });
                renderPeople();
                choose(slot, catalogue.length - 1);
            });
            upload.append('Upload…', file);
            const line = document.createElement('div');
            line.className = 'row';
            line.append(select, upload);
            const note = document.createElement('span');
            note.className = 'note';
            row.append(who, line, note);
            return row;
        }),
    );
}

function choose(slot: number, index: number): void {
    chosen[slot] = index;
    const select = peopleList.querySelector<HTMLSelectElement>(`[data-slot="${slot}"] select`);
    if (select) select.value = String(index);
    if (slot === 0) characterLabel.textContent = `Loading ${catalogue[index]!.name}`;
    void loadCharacters();
}

/** Offers the robot to everyone, and loads it. */
export function startCharacters(): void {
    catalogue.push({ name: 'Robot', url: robotUrl() });
    renderPeople();
    void loadCharacters();
}

viewMode.addEventListener('change', showCharacters);

// Bone mapping, for the main character.
element('mapping-apply').addEventListener('click', () => {
    const character = people[0]?.character;
    if (!character) return;
    const mapping = readMapping(mappingRows, character);
    character.remap(mapping);
    saveMapping(character, mapping);
    refitPeople();
});
element('mapping-reset').addEventListener('click', () => {
    const main = people[0];
    if (!main) return;
    saveMapping(main.character, null);
    void loadCharacters(0); // again, with the automatic mapping
});
