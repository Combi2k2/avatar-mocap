import { decodeCaptureLog, type CaptureLog } from '@/capture';
import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { skeletonOf } from './skeleton';
import { measure, POP_DEGREES, solveLog, type Metrics } from './metrics';
import { syntheticTake, truncateLog, type Cut } from './synthetic';

export interface ReportRow {
    name: string;
    metrics: Metrics;
}

/** The synthetic take, full and cut at each framing. */
export function syntheticRows(): ReportRow[] {
    const take = syntheticTake();
    const rows: ReportRow[] = [];
    for (const cut of [null, 'knees', 'waist', 'chest'] as (Cut | null)[]) {
        const log = cut ? truncateLog(take.log, cut) : take.log;
        rows.push({
            name: cut ? `synthetic, cut at the ${cut}` : 'synthetic, full body',
            metrics: measure(solveLog(log, take.skeleton), take.skeleton, { truth: take.truth, stillUntil: take.stillUntil, log }),
        });
    }
    return rows;
}

/** Saved capture logs: the regression set. They have no known answer, so only stability is scored. */
export function recordedRows(folder: string): ReportRow[] {
    let files: string[];
    try {
        files = readdirSync(folder).filter((file) => file.endsWith('.json')).sort();
    } catch {
        return [];
    }
    return files.flatMap((file) => {
        let log: CaptureLog;
        try {
            log = decodeCaptureLog(readFileSync(join(folder, file), 'utf8'));
        } catch {
            return [];
        }
        const skeleton = skeletonOf(log);
        return [{ name: file, metrics: measure(solveLog(log, skeleton), skeleton, { log, stillUntil: 1 }) }];
    });
}

const show = (value: number | null, digits = 1) => (value === null ? 'n/a' : value.toFixed(digits));

export function formatReport(rows: ReportRow[], date = new Date()): string {
    const lines = [
        `# Evaluation report`,
        '',
        `Run on ${date.toISOString().slice(0, 10)}. Jitter is mean joint acceleration while still, in mm/frame². A pop is a joint turning more than ${POP_DEGREES}° in one frame. Errors are limb direction errors in degrees, against the known motion.`,
        '',
        '| Take | Frames | Jitter | Pop rate | Bone length error (mm) | Visible error (°) | Hidden error (°) | Latency p95 (ms) | FPS |',
        '|---|---|---|---|---|---|---|---|---|',
    ];
    for (const { name, metrics: m } of rows) {
        lines.push(
            `| ${name} | ${m.frames} | ${show(m.jitter)} | ${(m.popRate * 100).toFixed(2)}% | ${show(m.boneLengthError, 2)} | ${show(m.visibleError)} | ${show(m.hiddenError)} | ${show(m.latencyP95, 0)} | ${show(m.fps, 0)} |`,
        );
    }
    return lines.join('\n') + '\n';
}
