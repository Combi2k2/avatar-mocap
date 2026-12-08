import { resolve } from 'node:path';
import { defineConfig } from 'vite';

export default defineConfig({
        resolve: {
                alias: { '@': resolve(import.meta.dirname, '../../packages') },
        },
    // tasks-vision 0.10.21 needs importScripts, so the worker must be classic.
    worker: { format: 'iife' },
    build: {
        rollupOptions: {
            // The video lab is a developer page beside the app.
            input: { main: resolve(import.meta.dirname, 'index.html'), lab: resolve(import.meta.dirname, 'lab.html') },
        },
    },
});
