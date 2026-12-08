// The MediaPipe models the worker runs, created and closed to match the tracking config.
import { FaceLandmarker, FilesetResolver, HandLandmarker, ObjectDetector, PoseLandmarker } from '@mediapipe/tasks-vision';
import { LIGHTER } from './selector';
import type { Device, TrackingConfig } from './protocol';

type Fileset = Awaited<ReturnType<typeof FilesetResolver.forVisionTasks>>;

/** Least bodies to look for, so the tracker can tell its people from the rest. */
export const LOOK_FOR = 3;

export const slotsOf = (config: TrackingConfig) => Math.max(1, config.people ?? 1);

/** Closes the model if it isn't wanted; creates it if it is and is missing. */
async function keep<T extends { close(): void }>(model: T | null, wanted: boolean, create: () => Promise<T>): Promise<T | null> {
    if (wanted) return model ?? create();
    model?.close();
    return null;
}

export class ModelSet {
    delegate: Device = 'GPU';
    pose: PoseLandmarker | null = null;         // whole picture, video mode
    face: FaceLandmarker | null = null;
    hands: HandLandmarker | null = null;
    persons: ObjectDetector | null = null;      // per person: where each one is
    onePose: PoseLandmarker | null = null;      // per person: one body from a crop
    private stillFace: FaceLandmarker | null = null; // single pictures, apart from live tracking

    private constructor(private readonly files: Fileset, private readonly assetBase: string) {}

    static async load(assetBase: string): Promise<ModelSet> {
        return new ModelSet(await FilesetResolver.forVisionTasks(`${assetBase}/wasm`), assetBase);
    }

    /** Matches the models to `next`. Returns the config used (after any lighter fallback) and whether pose was rebuilt. */
    async apply(previous: TrackingConfig | undefined, next: TrackingConfig): Promise<{ config: TrackingConfig; rebuilt: boolean }> {
        let config = next;
        const modelChanged = previous?.model !== next.model;
        const peopleChanged = (previous?.people ?? 1) !== (next.people ?? 1);
        const rebuilt = modelChanged || peopleChanged || !this.pose;
        if (peopleChanged) {
            // Sized by the people count, so rebuilt below.
            this.face?.close();
            this.hands?.close();
            this.face = this.hands = null;
        }
        if (rebuilt) {
            this.pose?.close();
            this.pose = null;
            for (;;) {
                try {
                    this.pose = await this.createPose(config);
                    break;
                } catch (error) {
                    const lighter = LIGHTER[config.model];
                    if (!lighter) throw error;
                    config = { ...config, model: lighter };
                }
            }
        }
        if (modelChanged) {
            this.onePose?.close();
            this.onePose = null;
        }
        this.persons = await keep(this.persons, !!config.perPerson, () => this.createPersons());
        this.onePose = await keep(this.onePose, !!config.perPerson, () => this.createOnePose(config));
        this.face = await keep(this.face, config.face, () => this.createFace(config));
        this.hands = await keep(this.hands, config.hands, () => this.createHands(config));
        return { config, rebuilt };
    }

    async setDelegate(next: Device): Promise<void> {
        for (const model of [this.pose, this.face, this.hands, this.persons, this.onePose]) {
            await model?.setOptions({ baseOptions: { delegate: next } });
        }
        this.delegate = next;
    }

    /** One face in a single picture: 478 x 3, or null. */
    async findFace(image: ImageBitmap): Promise<number[] | null> {
        this.stillFace ??= await FaceLandmarker.createFromOptions(this.files, {
            runningMode: 'IMAGE',
            numFaces: 1,
            baseOptions: this.asset('face_landmarker.task'),
        });
        return this.stillFace.detect(image).faceLandmarks[0]?.flatMap((p) => [p.x, p.y, p.z]) ?? null;
    }

    private asset(file: string) {
        return { modelAssetPath: `${this.assetBase}/models/${file}`, delegate: this.delegate };
    }

    private createPose(config: TrackingConfig) {
        return PoseLandmarker.createFromOptions(this.files, {
            runningMode: 'VIDEO',
            numPoses: Math.max(LOOK_FOR, slotsOf(config)),
            outputSegmentationMasks: false,
            baseOptions: this.asset(`pose_landmarker_${config.model}.task`),
        });
    }

    /** Image mode: crops differ from frame to frame, so nothing is carried over. */
    private createOnePose(config: TrackingConfig) {
        return PoseLandmarker.createFromOptions(this.files, {
            runningMode: 'IMAGE',
            numPoses: 1,
            baseOptions: this.asset(`pose_landmarker_${config.model}.task`),
        });
    }

    private createPersons() {
        return ObjectDetector.createFromOptions(this.files, {
            runningMode: 'IMAGE',
            scoreThreshold: 0.25,
            categoryAllowlist: ['person'],
            baseOptions: this.asset('efficientdet_lite2.tflite'),
        });
    }

    private createFace(config: TrackingConfig) {
        return FaceLandmarker.createFromOptions(this.files, {
            runningMode: 'VIDEO',
            numFaces: slotsOf(config),
            outputFaceBlendshapes: true,
            outputFacialTransformationMatrixes: true,
            baseOptions: this.asset('face_landmarker.task'),
        });
    }

    private createHands(config: TrackingConfig) {
        return HandLandmarker.createFromOptions(this.files, {
            runningMode: 'VIDEO',
            numHands: 2 * slotsOf(config),
            baseOptions: this.asset('hand_landmarker.task'),
        });
    }
}
