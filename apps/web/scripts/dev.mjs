// Vite's dev server can't serve the tracking worker: it leaves imports in place, and the
// worker must be classic for tasks-vision's importScripts. So this serves a watched build.
// Reload the page after saving a file.
import { build, preview } from 'vite';

const watcher = await build({ mode: 'development', build: { watch: {}, sourcemap: true } });

await new Promise((resolve, reject) => {
    watcher.on('event', (event) => {
        if (event.code === 'END') resolve();
        if (event.code === 'ERROR') {
            event.result?.close();
            reject(event.error);
        }
    });
});

const port = Number(process.env.PORT ?? 5173);
const server = await preview({ preview: { port, strictPort: true } });
server.printUrls();
