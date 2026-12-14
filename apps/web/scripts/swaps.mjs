// Compares the first people tracker with the steadier one, part by part, on one --track-only log.
//
//   node scripts/swaps.mjs <log.json> [--people 2] [--jump 0.5]
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { parseArgs } from 'node:util';
import { createServer } from 'vite';

const { values, positionals } = parseArgs({
    allowPositionals: true,
    options: {
        people: { type: 'string', default: '2' },
        jump: { type: 'string', default: '0.5' },
    },
});
if (!positionals[0]) throw new Error('Give a --track-only log');
const text = readFileSync(resolve(positionals[0]), 'utf8');

const server = await createServer({ server: { middlewareMode: true }, appType: 'custom', logLevel: 'warn' });
try {
    const { countSwaps, trackerSettings } = await server.ssrLoadModule('/lab/swaps.ts');
    const rows = (await trackerSettings()).map(({ name, options }) => ({ name, ...countSwaps(text, Number(values.people), options, Number(values.jump)) }));
    console.log(`${rows[0].frames} frames, ${values.people} slots, jump above ${values.jump} body heights`);
    console.log('tracker              | jumps | restarts | coverage per slot');
    for (const { name, jumps, restarts, coverage } of rows) {
        console.log(`${name.padEnd(20)} | ${String(jumps).padStart(5)} | ${String(restarts).padStart(8)} | ${coverage.map((c) => `${c}%`).join(' / ')}`);
    }
    for (const { name, events } of [rows[0], rows.at(-1)]) {
        console.log(`jumps, ${name} (s:slot): ${events.map(({ t, slot }) => `${t}:${slot}`).join(' ') || 'none'}`);
    }
} finally {
    await server.close();
}
