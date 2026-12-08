import { decodeCaptureLog, summarizeLog, type CaptureLog, type LogSummary, type Region } from '@/capture';

const REGIONS: Region[] = ['head', 'torso', 'arms', 'legs'];
const ms = (value: { mean: number; p95: number }) => `${value.mean.toFixed(1)} / ${value.p95.toFixed(1)}`;
const percent = (value: number) => `${(value * 100).toFixed(0)}%`;

const COLUMNS: [string, (log: CaptureLog, summary: LogSummary) => string][] = [
    ['Log', (log) => `${log.meta.model}, ${log.meta.framing}`],
    ['Delegate', (log) => log.meta.delegate],
    ['Frames', (_, s) => String(s.frames)],
    ['FPS', (_, s) => s.fps.toFixed(1)],
    ['Pose ms', (_, s) => ms(s.poseMs)],
    ['Face ms', (_, s) => ms(s.faceMs)],
    ['Hands ms', (_, s) => ms(s.handsMs)],
    ['Latency ms', (_, s) => ms(s.latencyMs)],
    ['Pose found', (_, s) => percent(s.poseFound)],
    ...REGIONS.map((region): (typeof COLUMNS)[number] => [
        `${region} seen`,
        (_, s) => percent(s.regions[region].observed),
    ]),
    ['Off-frame points', (_, s) => percent(s.offFrame.share)],
    ['Off-frame visibility', (_, s) => s.offFrame.visibility.toFixed(2)],
];

export function renderSummary(container: HTMLElement, logs: CaptureLog[]): void {
    const table = document.createElement('table');
    const head = table.createTHead().insertRow();
    for (const [title] of COLUMNS) head.append(Object.assign(document.createElement('th'), { textContent: title }));
    const body = table.createTBody();
    for (const log of logs) {
        const summary = summarizeLog(log);
        const row = body.insertRow();
        for (const [, read] of COLUMNS) row.insertCell().textContent = read(log, summary);
    }
    container.replaceChildren(table);
}

export async function readLogs(files: FileList): Promise<CaptureLog[]> {
    return Promise.all([...files].map(async (file) => decodeCaptureLog(await file.text())));
}
