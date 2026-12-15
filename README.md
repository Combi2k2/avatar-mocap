# avatar-mocap

Drive a 3D character with your body, live from a webcam or from a video file, in the browser.
Tracking (MediaPipe) runs on your machine; nothing is uploaded.

https://github.com/user-attachments/assets/3c036227-ce36-4036-98b5-ee9bdd41af99

**Dance (26 s).** A dance duet, with the poses from RTMW3D lifted to 3D by MotionBERT, on a
floor grid with shadows to show depth.

https://github.com/user-attachments/assets/c30102b7-c349-4d12-b11e-3572f115e98f

**Webcam (26 s).** A webcam recording through the live pipeline, with its body, hand and
face tracking, driving two characters.

`apps/web/lab/demo.sh` makes both.

Credits: dance video by [@berti_lle](https://www.tiktok.com/@berti_lle/video/7715779677972991265) on TikTok, used
with credit for this non-commercial demo. Rakan, Xayah and Tristana are from League of Legends: these demos were
created under Riot Games' "Legal Jibber Jabber" policy using assets owned by Riot Games; Riot Games does not
endorse or sponsor this project. Their models are not included here. `assets/basemale.vrm` is VRoid Project's
Base_Male, CC0.

There are two ways to use it:

| | Web app | Offline tools |
|---|---|---|
| For | Live webcam, or a quick try on a video | The best quality on a recorded video |
| Runs in | The browser | The terminal |
| Result | Characters moving on screen | An MP4 file |
| Tracking | MediaPipe | MediaPipe, or RTMW3D + MotionBERT |

## Install

Needs [Node](https://nodejs.org) 24 or newer.

```sh
npm install
npm run assets   # downloads the MediaPipe models and a test robot
```

## Web app

```sh
npm run dev
```

Open http://localhost:5173, then:

1. Pick **Camera** or **Video file** and press **Start**. Allow camera access if asked.
2. Step back until your whole body is in view. A robot follows you.

**Change the character.** Under **People**, upload a `.glb` or `.vrm` file with a humanoid skeleton. You can follow up
to 3 people, each with their own character. `assets/basemale.vrm` is there to try. If an arm or leg moves wrongly, fix it
under **Bone mapping**.

**Change the tracking model.** Under **Tracking options**, choose the **Pose model**:

| Model | Use it when |
|---|---|
| Lite | The computer is slow |
| Full (default) | Most cases |
| Heavy | You want the best accuracy and have a good GPU |
| Auto | You want the app to pick |

**Other options**, in the same place: turn **Face** or **Hands** off to go faster, and turn on **Remove camera motion** if
the camera moves.

Videos and characters stay in your browser tab.

## Offline tools

These turn a video file into an MP4 with the tracking and the characters. They also need
[ffmpeg](https://ffmpeg.org) and a browser for the rendering:

```sh
npx playwright install chromium
```

They were made and tested on a Mac. Always give **full paths** to files.

### With MediaPipe (simple)

```sh
npm run lab -- /full/path/video.mp4 --start 0 --length 10 --people 2 \
    --character /full/path/first.glb --character /full/path/second.vrm \
    --out /full/path/results --name my-clip
```

This writes `my-clip.mp4` in the `--out` folder. `--start` and `--length` are in seconds.

| Option | What it does |
|---|---|
| `--character FILE` | Character for each person, in order. Without it, everyone is the robot |
| `--model lite`, `full` or `heavy` | Pose model (default `heavy`) |
| `--people 1`, `2` or `3` | How many people to follow (default 3) |
| `--still` | Removes the camera's own motion |
| `--no-hands`, `--no-face` | Skips hands or face |

### With RTMW3D + MotionBERT (smoother 3D)

Slower, and for the body only (no face or fingers). It needs Python 3.10 or newer.

Set it up once, from this folder:

```sh
python3 -m venv .venv
.venv/bin/pip install rtmlib torch scipy easydict pyyaml
git clone https://github.com/Walter0807/MotionBERT motionbert
curl -L --create-dirs \
    -o motionbert/checkpoint/pose3d/FT_MB_lite_MB_ft_h36m_global_lite/best_epoch.bin \
    https://huggingface.co/walterzhu/MotionBERT/resolve/main/checkpoint/pose3d/FT_MB_lite_MB_ft_h36m_global_lite/best_epoch.bin
```

The RTMW3D model downloads itself on the first run. Then, for each video:

```sh
export MOTIONBERT="$PWD/motionbert"

# 1. Find the people: video, start, length, frames per second, output
.venv/bin/python apps/web/lab/extract.py /full/path/video.mp4 0 10 30 poses.json

# 2. Lift them to 3D
.venv/bin/python apps/web/lab/lift.py poses.json poses3d.json

# 3. Draw the characters
npm run lab -- /full/path/video.mp4 --start 0 --length 10 --fps 30 --people 2 \
    --no-face --no-hands --from-log "$PWD/poses3d.json" \
    --character /full/path/first.glb --out /full/path/results --name my-clip
```

Use the same start, length and frames per second in steps 1 and 3.

**Use another pose model.** Step 3 only reads the JSON file, so any model can replace steps 1 and 2 if it writes the same
format: for each frame, the people found, each with MediaPipe's 33 landmarks in the image and in 3D. See the end of
`apps/web/lab/extract.py`.

`apps/web/lab/demo.sh` runs all of this to make the two demos above.

## Code

- `apps/web/`: the page, and the offline tools in `lab/`.
- `packages/`: the pipeline (capture, solver, retarget, avatar, face, schema).
- `npm run check` checks the types and runs the tests.
