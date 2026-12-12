// What the capture page's parts share: its elements, the character view, and the current state.
import type { Tracker } from '@/capture';
import { AvatarView } from '@/avatar';
import { BoneLengthEstimator } from '@/solver';

export const element = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
export const video = element<HTMLVideoElement>('video');
export const view = new AvatarView(element<HTMLCanvasElement>('avatar'));
export const app = {
    tracker: null as Tracker | null,
    /** The user's skeletons: typical until they calibrate. */
    skeletons: new BoneLengthEstimator().skeletons(),
};

/** The tracked picture's width over its height. */
export const aspect = () => app.tracker?.aspect ?? (video.videoWidth / video.videoHeight || 16 / 9);

export const say = (text: string) => (element('status').textContent = text);

export const robotUrl = () => new URL('characters/robot.glb', document.baseURI).href;
