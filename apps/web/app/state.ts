// What the capture page's parts share: its elements, the character view, and the current state.
import type { Tracker } from '@/capture';
import { AvatarView, type Character } from '@/avatar';
import { FaceDriver, type FaceModel } from '@/face';
import type { Retargeter } from '@/retarget';
import { BodySolver, BoneLengthEstimator } from '@/solver';

export const element = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
export const video = element<HTMLVideoElement>('video');
export const view = new AvatarView(element<HTMLCanvasElement>('avatar'));
/** Drives the main character's face from the camera. */
export const driver = new FaceDriver();

const skeletons = new BoneLengthEstimator().skeletons();

export const app = {
    tracker: null as Tracker | null,
    /** The user's skeletons: typical until they calibrate. */
    skeletons,
    solver: new BodySolver(skeletons),
    character: null as Character | null,
    characterName: '',
    characterUrl: '',
    /** Null when the character can't take a body; then `headOnly` says if its head can still move. */
    retargeter: null as Retargeter | null,
    headOnly: false,
    faceModel: null as FaceModel | null,
};

/** The tracked picture's width over its height. */
export const aspect = () => app.tracker?.aspect ?? (video.videoWidth / video.videoHeight || 16 / 9);

export const say = (text: string) => (element('status').textContent = text);

export const robotUrl = () => new URL('characters/robot.glb', document.baseURI).href;
