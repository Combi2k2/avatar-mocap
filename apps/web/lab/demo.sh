#!/usr/bin/env bash
# Makes the README demos, 26 s each: dance.mp4, a dance duet retargeted to two characters, and
# webcam.mp4, a webcam recording (with its body, hand and face overlay) retargeted to two more.
#
# Usage: apps/web/lab/demo.sh DUET_VIDEO SELF_VIDEO DUET_A DUET_B SELF_A SELF_B OUT_DIR
#   DUET_VIDEO   a tall (9:16) video of two dancers
#   SELF_VIDEO   a wide upper-body recording
#   DUET_A/B     characters for the left and right dancer; SELF_A/B for the recording (.glb or .vrm)
# The duet's poses come from RTMW3D lifted by MotionBERT (extract.py, lift.py): set PYTHON to a
# Python with rtmlib, onnxruntime, torch, scipy, easydict and pyyaml, and MOTIONBERT to a clone of
# MotionBERT with its lite checkpoint. The recording goes through the live pipeline.
set -euo pipefail
[ $# -eq 7 ] || { sed -n 5,8p "$0"; exit 1; }
duet=$(realpath "$1"); self=$(realpath "$2"); out=$(mkdir -p "$7" && realpath "$7")
here=$(cd "$(dirname "$0")" && pwd)
python=${PYTHON:-python3}
length=26

# The duet: detect, lift to 3D over time, then solve and draw from the log.
"$python" -I "$here/extract.py" "$duet" 0 $length 30 "$out/duet-rtmw.json"
"$python" -I "$here/lift.py" "$out/duet-rtmw.json" "$out/duet-mb.json"
cd "$here/../../.."
npm run lab -- "$duet" --start 0 --length $length --fps 30 --people 2 --no-face --no-hands \
    --from-log "$out/duet-mb.json" --character "$3" --character "$4" --out "$out" --name duet

# The recording, once per character.
npm run lab -- "$self" --start 0 --length $length --fps 30 --people 1 --character "$5" --out "$out" --name selfa
npm run lab -- "$self" --start 0 --length $length --fps 30 --people 1 --character "$6" --out "$out" --name selfb

# The duet: its band around the dancers, video and characters side by side.
ffmpeg -loglevel error -y -i "$out/duet.mp4" -filter_complex "\
[0:v]crop=608:480:0:356[v];[0:v]crop=608:480:608:356[c];[v][c]hstack,scale=1824:720,setsar=1" \
    -map "0:a?" -t $length -c:v libx264 -crf 22 -preset slow -pix_fmt yuv420p -c:a aac -movflags +faststart "$out/dance.mp4"

# The recording with its overlay, then each character. The crops fit the lab's layout for these videos.
ffmpeg -loglevel error -y -i "$out/selfa.mp4" -i "$out/selfb.mp4" -filter_complex "\
[0:v]crop=960:656:0:0,scale=608:416,setsar=1[me];\
[0:v]crop=960:656:0:656,scale=608:416,setsar=1[a];\
[1:v]crop=960:656:0:656,scale=608:416,setsar=1[b];\
[me][a][b]hstack=3" \
    -an -t $length -c:v libx264 -crf 22 -preset slow -pix_fmt yuv420p -movflags +faststart "$out/webcam.mp4"
echo "$out/dance.mp4" "$out/webcam.mp4"
