// The characters: one per person followed. Person 1's is the main character (the stage, its bone
// mapping, the face); everyone else's only shows in the camera view.
import type { PersonResult } from '@/capture';
import type { Skeleton } from '@/schema';
import { cameraPlace, loadCharacter, measureLeg, type Character } from '@/avatar';
import { FaceDriver } from '@/face';
import { MissingBonesError, Retargeter } from '@/retarget';
import { BodySolver, BoneLengthEstimator } from '@/solver';
import { Quaternion } from 'three';
import { prepareFace } from './face';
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
const chosen = [0, 0, 0];

/** Another person followed (slot 1 and up), shown only in the camera view. */
interface Extra {
    url: string;
    character: Character;
    person: { solver: BodySolver; retargeter: Retargeter | null; driver: FaceDriver } | null;
    leg: number;
}
let extras: Extra[] = [];
let extrasLoad = 0;
let mainLeg = 0;

/** Builds a retargeter from a skeleton to a character, or null if the model can't take a body. */
function retargeterOf(character: Character, user: Skeleton): Retargeter | null {
    try {
        return new Retargeter(character.rig, user);
    } catch (error) {
        if (error instanceof MissingBonesError) return null;
        throw error;
    }
}

/** The main character's retargeter for a skeleton. */
export function retargeterFor(user: Skeleton): Retargeter | null {
    return app.character && retargeterOf(app.character, user);
}

function missingJoints(): string[] {
    try {
        if (app.character) new Retargeter(app.character.rig, app.skeletons.body);
        return [];
    } catch (error) {
        return error instanceof MissingBonesError ? error.missing.map((joint) => joint.replaceAll('_', ' ')) : [];
    }
}

function describeCharacter(): void {
    const { character, characterName } = app;
    if (!character) return;
    if (app.headOnly) {
        characterLabel.textContent =
            `${characterName}: ${character.summary}. Only the head moves: this model lacks bones for ` +
            `${missingJoints().join(', ')}. Map them under Bone mapping to drive the body.`;
    } else characterLabel.textContent = `${characterName}: ${character.summary}`;
}

export function resetRetargeter(): void {
    const { character } = app;
    if (!character) return;
    app.retargeter = retargeterFor(app.skeletons.body);
    app.headOnly = !app.retargeter && character.hasHead;
    character.facing = app.retargeter?.facing ?? new Quaternion();
    if (app.retargeter || app.headOnly) showCharacters();
    describeCharacter();
    renderMapping(mappingRows, mappingNote, character);
}

export const cameraView = () => viewMode.value === 'camera' && !!app.retargeter;

/** Shows the main character alone on the stage, or everyone followed as the camera saw them. */
export function showCharacters(): void {
    const { character } = app;
    if (!character) return;
    if (cameraView()) {
        for (const extra of extras) extra.character.facing = character.facing;
        view.showAll([character, ...extras.map((extra) => extra.character)], character.facing);
        view.setMode('camera', aspect());
    } else {
        view.show(character, character.facing);
        view.setMode('stage');
    }
}

/** Loads each extra person's character, keeping the ones that haven't changed. */
export async function loadExtras(): Promise<void> {
    const wanted = cameraView() ? Number(peopleCount.value) - 1 : 0;
    const urls = Array.from({ length: wanted }, (_, i) => catalogue[chosen[i + 1]!]!.url);
    const load = ++extrasLoad;
    const next = await Promise.all(
        urls.map(async (url, i): Promise<Extra> => {
            const kept = extras[i];
            if (kept?.url === url) return kept;
            const robot = catalogue[0]!.url;
            // A model that won't load leaves the robot in its place, so every slot keeps a character.
            const copy = await loadCharacter(url).catch(async (error: unknown) => {
                noteFor(i + 1, `Can't be used, showing the robot: ${error instanceof Error ? error.message : String(error)}`);
                return loadCharacter(robot);
            });
            const saved = savedMapping(copy);
            if (saved) copy.remap(saved);
            return { url, character: copy, person: null, leg: 0 };
        }),
    );
    if (load !== extrasLoad) return; // a newer choice is loading
    extras = next;
    showCharacters();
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
            catalogue.forEach(({ name }, i) => select.append(new Option(name, String(i), false, i === chosen[slot])));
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
    const { name, url } = catalogue[index]!;
    if (slot === 0) void useCharacter(url, name);
    else void loadExtras();
}

/** Drives the extra people's characters, and places everyone in the camera view. */
export function driveCrowd(people: readonly PersonResult[], motion: ReturnType<BodySolver['solve']>, frame: PersonResult['capFrame']): void {
    const { character } = app;
    mainLeg = measureLeg(mainLeg, frame.body);
    view.place(0, frame.body || motion.body.rootPos.some((value) => value !== 0) ? cameraPlace(mainLeg, motion, app.solver, frame.body, character ? (joint) => character.jointDrop(joint) : null) : null);
    const bySlot = new Map(people.map((found) => [found.slot, found]));
    extras.forEach((extra, i) => {
        const slot = i + 1;
        const found = bySlot.get(slot);
        if (!found) {
            extra.person = null;
            extra.leg = 0;
            view.place(slot, null);
            return;
        }
        if (!extra.person || found.fresh) {
            const typical = new BoneLengthEstimator().skeletons();
            extra.person = {
                solver: new BodySolver(typical, { imageAspect: aspect() }),
                retargeter: retargeterOf(extra.character, typical.body),
                driver: new FaceDriver(),
            };
            extra.leg = 0;
            noteFor(slot, extra.person.retargeter ? '' : 'This model has no humanoid body to drive.');
        }
        const { solver: theirs, retargeter: theirRetargeter, driver: theirDriver } = extra.person;
        const theirMotion = theirs.solve(found.capFrame);
        if (theirRetargeter) extra.character.apply(theirRetargeter.apply(theirMotion));
        extra.character.applyFace(theirDriver.update(found.capFrame.t, found.capFrame.face));
        extra.leg = measureLeg(extra.leg, found.capFrame.body);
        view.place(slot, cameraPlace(extra.leg, theirMotion, theirs, found.capFrame.body, (joint) => extra.character.jointDrop(joint)));
    });
}

export async function useCharacter(url: string, name: string): Promise<void> {
    app.characterName = name;
    app.characterUrl = url;
    characterLabel.textContent = `Loading ${name}`;
    try {
        const loaded = await loadCharacter(url);
        const saved = savedMapping(loaded);
        if (saved) loaded.remap(saved);
        app.character = loaded;
        resetRetargeter();
        if (!app.retargeter && !app.headOnly) {
            characterLabel.textContent = `${name} can't be used yet: ${missingJoints().join(', ')} have no bone, and there's no head. Map them under Bone mapping.`;
            element<HTMLDetailsElement>('mapping').open = true;
            return;
        }
        await loadExtras();
        await prepareFace();
    } catch (error) {
        app.character = null;
        app.retargeter = null;
        characterLabel.textContent = `${name} can't be used. ${error instanceof Error ? error.message : String(error)}`;
    }
}

/** Offers the robot to everyone, and loads it for person 1. */
export function startCharacters(): void {
    catalogue.push({ name: 'Robot', url: robotUrl() });
    renderPeople();
    void useCharacter(robotUrl(), 'Robot');
}

viewMode.addEventListener('change', () => void loadExtras());

// Bone mapping.
element('mapping-apply').addEventListener('click', () => {
    const { character } = app;
    if (!character) return;
    const mapping = readMapping(mappingRows, character);
    character.remap(mapping);
    saveMapping(character, mapping);
    resetRetargeter();
    void prepareFace();
});
element('mapping-reset').addEventListener('click', () => {
    if (!app.character) return;
    saveMapping(app.character, null);
    const url = app.characterName === 'Robot' ? robotUrl() : null;
    mappingNote.textContent = url ? '' : 'Saved mapping forgotten. Load the model again to start from the automatic one.';
    if (url) choose(0, 0);
});
