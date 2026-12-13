# Tracks every body in a video section with RTMW3D and writes a capture log the lab can replay (--from-log).
# Usage: extract.py VIDEO START LENGTH FPS OUT.json
import json, sys, time
import cv2
import numpy as np
from rtmlib import YOLOX, RTMPose3d
from rtmlib.tools.solution.wholebody3d import Wholebody3d as W

video, start, length, fps, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
DETECT_EVERY = 3        # frames between person detections; boxes follow the keypoints in between
MIN_SCORE = 0.3         # mean body score to keep a body
DEPTH_PER_PX = 2.1744869 / 192   # the model's depth units against its crop pixels

# MediaPipe's 33 landmarks from COCO-WholeBody's 133 (face: 23 + 68-point index, hands: 91 left, 112 right).
TO_MP = [0, 65, 1, 68, 62, 2, 59, 3, 4, 77, 71, 5, 6, 7, 8, 9, 10,
         108, 129, 96, 117, 93, 114, 11, 12, 13, 14, 15, 16, 19, 22, 17, 20]

meta = W.MODE['balanced']
detector = YOLOX(meta['det'], model_input_size=meta['det_input_size'], device='cpu')   # CoreML can't run its NMS
pose = RTMPose3d(meta['pose'], model_input_size=meta['pose_input_size'], device='mps')

def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0])); h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / union if union > 0 else 0

def box_of(k2, score, width, height):
    seen = k2[:23][score[:23] > 0.3]
    if len(seen) < 4: return None
    (x0, y0), (x1, y1) = seen.min(0), seen.max(0)
    pad = 0.1 * max(x1 - x0, y1 - y0)
    return [max(0, x0 - pad), max(0, y0 - pad), min(width, x1 + pad), min(height, y1 + pad)]

cap = cv2.VideoCapture(video)
width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
count = int(length * fps)
frames, boxes, began = [], [], time.time()
cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
image, at = None, -1.0
for i in range(count):
    want = start + (i + 0.5) / fps   # half a frame in, as the lab seeks
    while at < want - 0.5 / 60:
        ok, image = cap.read()
        if not ok: break
        at = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
    tick = time.time()
    if i % DETECT_EVERY == 0 or not boxes:
        boxes = [list(b) for b in detector(image)]
    kept = []
    for b in sorted(boxes, key=lambda b: -(b[2] - b[0]) * (b[3] - b[1])):
        if all(iou(b, k) < 0.7 for k in kept): kept.append(b)
    cands, boxes = [], []
    if kept:
        k3, score, _, k2 = pose(image, bboxes=kept)
        for p in range(len(k3)):
            if score[p][:17].mean() < MIN_SCORE: continue
            box = box_of(k2[p], score[p], width, height)
            if box is None or any(iou(box, b) > 0.7 for b in boxes): continue
            boxes.append(box)
            pts, s = k3[p][TO_MP], score[p][TO_MP]
            hip = (pts[23] + pts[24]) / 2
            world = np.stack([(pts[:, 0] - hip[0]) * DEPTH_PER_PX, (pts[:, 1] - hip[1]) * DEPTH_PER_PX, pts[:, 2] - hip[2]], 1)
            visibility = np.clip((s - 0.2) / 0.5, 0, 1)   # score 0.45 -> 0.5 (trusted), 0.35 -> 0.3 (dropped)
            flat = k2[p][TO_MP] / [width, height]
            img = np.concatenate([flat, np.zeros((33, 1)), visibility[:, None]], 1)
            cands.append({'image': img.round(5).ravel().tolist(), 'world': world.round(5).ravel().tolist()})
    ms = (time.time() - tick) * 1000
    frames.append({'t': i / fps, 'perf': {'pose': ms, 'face': 0, 'hands': 0, 'total': ms, 'latency': ms}, 'cands': cands})
    if i % 48 == 0: print(f'frame {i} of {count}: {len(cands)} bodies, {ms:.0f} ms', flush=True)

log = {'kind': 'capture-log', 'version': 1,
       'meta': {'model': 'rtmw3d-x', 'delegate': 'GPU', 'framing': 'video', 'face': False, 'hands': False, 'width': width, 'height': height},
       'frames': frames}
with open(out, 'w') as f: json.dump(log, f)
print(f'{count} frames in {time.time() - began:.0f} s')
