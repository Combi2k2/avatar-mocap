# avatar-mocap

Drive a 3D character with your body, live from a webcam or from a video file, in the browser.
Tracking (MediaPipe) runs on your machine; nothing is uploaded.

## Run it

Needs Node 24 or newer.

```sh
npm install
npm run assets   # downloads the MediaPipe models and a test robot into apps/web/public
npm run dev      # then open http://localhost:5173
```

## Use it

1. Pick **Camera** or **Video file** under Source and press **Start** (allow camera access).
2. Step back so your whole body is in view. A robot follows you.
3. To use your own character, upload a `.glb` or `.vrm` with a humanoid skeleton under People.
   If a joint is mapped wrong, fix it under **Bone mapping**.
4. **Camera** view shows everyone as filmed (up to 3 people); **Stage** view shows the main person alone.

Uploaded characters and videos stay in your browser tab.

## For developers

- `npm run typecheck` checks the types.
- `npm run lab -- /full/path/to/video.mp4 --start 10 --length 5 --out /full/path/to/folder` renders a section of a video
  side by side with the tracking (needs ffmpeg).
- Code is in `packages/` (capture, solver, retarget, avatar, face, schema) and the page in `apps/web/`.
