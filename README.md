# avatar-mocap

Drive a 3D character with your body, live from a webcam or from a video file, in the browser.
Tracking (MediaPipe) runs on your machine; nothing is uploaded.

<video src="https://github.com/Combi2k2/avatar-mocap/raw/main/assets/dance.mp4" poster="https://github.com/Combi2k2/avatar-mocap/raw/main/assets/dance.jpg" controls width="100%"><a href="assets/dance.mp4">Dance demo</a></video>

**Dance (26 s).** A dance duet, with the poses from RTMW3D lifted to 3D by MotionBERT, on a
floor grid with shadows to show depth.

<video src="https://github.com/Combi2k2/avatar-mocap/raw/main/assets/webcam.mp4" poster="https://github.com/Combi2k2/avatar-mocap/raw/main/assets/webcam.jpg" controls muted width="100%"><a href="assets/webcam.mp4">Webcam demo</a></video>

**Webcam (26 s).** A webcam recording through the live pipeline, with its body, hand and
face tracking, driving two characters.

`apps/web/lab/demo.sh` makes both.

Credits: dance video by [@berti_lle](https://www.tiktok.com/@berti_lle/video/7715779677972991265) on TikTok, used
with credit for this non-commercial demo. Rakan, Xayah and Tristana are from League of Legends: these demos were
created under Riot Games' "Legal Jibber Jabber" policy using assets owned by Riot Games; Riot Games does not
endorse or sponsor this project. Their models are not included here. `assets/basemale.vrm` is VRoid Project's
Base_Male, CC0.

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
4. Under People, choose how many to follow (up to 3) and a character for each.
   **Camera** view shows everyone as filmed; **Stage** view shows them in a row.

Uploaded characters and videos stay in your browser tab.

## For developers

- `npm run typecheck` checks the types.
- `npm run lab` renders a video through the same pipeline as the page, into an MP4 with two panels: the tracking
  over the video, and the characters as the camera saw them, on a floor grid (needs ffmpeg):

  ```sh
  npm run lab -- /full/path/to/video.mp4 --start 8 --length 73 --people 2 \
      --character /full/path/to/first.glb --character /full/path/to/second.vrm \
      --out /full/path/to/folder --name my-clip
  ```

  `--character` gives each person a model, in order, repeating; without it everyone is the robot.
  Other options: `--fps 24`, `--model lite|full|heavy`, `--no-hands`, `--no-face`, `--no-limit` (skip the joint speed limit).
  The MP4 and a capture log of the section land in `--out`.
- `apps/web/lab/demo.sh` makes the two demos above from two videos and four characters; see its header for the
  Python setup that `extract.py` (RTMW3D) and `lift.py` (MotionBERT) need.
- Code is in `packages/` (capture, solver, retarget, avatar, face, schema) and the page in `apps/web/`.
