# Replaces a capture log's world landmarks with MotionBERT's 3D, lifted from each tracklet's 2D over time.
# Usage: lift.py IN.json OUT.json
import json, os, sys
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

MB = os.environ.get('MOTIONBERT', 'motionbert')   # a clone of github.com/Walter0807/MotionBERT with its lite checkpoint
sys.path.insert(0, MB)
from lib.utils.tools import get_config
from lib.utils.learning import load_backbone
from lib.utils.utils_data import flip_data

src, out = sys.argv[1], sys.argv[2]
log = json.load(open(src))
frames, W, H = log['frames'], log['meta']['width'], log['meta']['height']
GAP = 6            # frames a tracklet may miss and still continue
CLIP, STEP = 243, 121
THIGH_M = 0.45     # metres, to put each tracklet's 3D in metres

# H36M joint from MediaPipe landmarks; -1 marks the ones built from others.
H36M_FROM_MP = {1: 24, 2: 26, 3: 28, 4: 23, 5: 25, 6: 27, 9: 0, 11: 11, 12: 13, 13: 15, 14: 12, 15: 14, 16: 16}
MP_FROM_H36M = {v: k for k, v in H36M_FROM_MP.items()}
PARENT = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0, 8: 0, 9: 0, 10: 0,
          17: 15, 19: 15, 21: 15, 18: 16, 20: 16, 22: 16, 29: 27, 31: 27, 30: 28, 32: 28}

def to_h36m(img):
    """33 x 4 MediaPipe image landmarks (0-1, visibility) -> 17 x 3 (x, y in half-heights from the centre, confidence)."""
    xy = (img[:, :2] * [W, H] - [W / 2, H / 2]) / (min(W, H) / 2)
    c = img[:, 3]
    y = np.zeros((17, 3))
    for h, m in H36M_FROM_MP.items(): y[h] = [*xy[m], c[m]]
    y[0] = [*(xy[23] + xy[24]) / 2, min(c[23], c[24])]
    y[8] = [*(xy[11] + xy[12]) / 2, min(c[11], c[12])]
    y[7] = [*(y[0, :2] + y[8, :2]) / 2, min(y[0, 2], y[8, 2])]
    ears = (xy[7] + xy[8]) / 2
    y[10] = [*(ears + 0.35 * (ears - y[8, :2])), min(c[7], c[8])]   # head top, roughly
    return y

# 1. Tracklets by hip-centre distance and Hungarian matching.
bodies = [[np.array(c['image']).reshape(33, 4) for c in f['cands']] for f in frames]
worlds = [[np.array(c['world']).reshape(33, 3) for c in f['cands']] for f in frames]
tracks, live = [], []   # track: {frames: {i: body index}}, live: indices of open tracks
for i, found in enumerate(bodies):
    live = [k for k in live if i - max(tracks[k]['frames']) <= GAP]
    centre = lambda b: b[[23, 24], :2].mean(0)
    cost = np.full((len(live), len(found)), 1e6)
    for a, k in enumerate(live):
        last = bodies[max(tracks[k]['frames'])][tracks[k]['frames'][max(tracks[k]['frames'])]]
        size = np.ptp(last[:, 1]) + 1e-3
        for b, body in enumerate(found):
            d = np.linalg.norm(centre(body) - centre(last)) / size
            if d < 0.5: cost[a, b] = d
    rows, cols = linear_sum_assignment(cost) if len(live) and len(found) else ([], [])
    used = set()
    for a, b in zip(rows, cols):
        if cost[a, b] < 1e6: tracks[live[a]]['frames'][i] = b; used.add(b)
    for b in range(len(found)):
        if b not in used: tracks.append({'frames': {i: b}}); live.append(len(tracks) - 1)

# 2. Lift each tracklet.
args = get_config(f'{MB}/configs/pose3d/MB_ft_h36m_global_lite.yaml')
model = load_backbone(args)
state = torch.load(f'{MB}/checkpoint/pose3d/FT_MB_lite_MB_ft_h36m_global_lite/best_epoch.bin', map_location='cpu')['model_pos']
model.load_state_dict({k.replace('module.', ''): v for k, v in state.items()}, strict=True)
model.eval()

def lift(seq):
    """T x 17 x 3 -> T x 17 x 3, windows blended with triangular weights."""
    T = len(seq)
    total, weight = np.zeros((T, 17, 3)), np.zeros((T, 1, 1))
    starts = list(range(0, max(T - CLIP, 0) + 1, STEP))
    if starts[-1] + CLIP < T: starts.append(T - CLIP)
    for s in starts:
        part = torch.tensor(seq[s:s + CLIP][None], dtype=torch.float32)
        with torch.no_grad():
            pred = (model(part) + flip_data(model(flip_data(part)))) / 2
        n = part.shape[1]
        w = np.minimum(np.arange(1, n + 1), np.arange(n, 0, -1))[:, None, None].astype(float)
        total[s:s + n] += pred[0].numpy() * w; weight[s:s + n] += w
    return total / weight

lifted = 0
for track in tracks:
    idx = sorted(track['frames'])
    if len(idx) < 8: continue
    first, last = idx[0], idx[-1]
    seq = np.zeros((last - first + 1, 17, 3))
    have = np.zeros(last - first + 1, bool)
    for i in idx: seq[i - first] = to_h36m(bodies[i][track['frames'][i]]); have[i - first] = True
    for j in range(len(seq)):       # bridge gaps for the model: straight line, no confidence
        if have[j]: continue
        a = max(k for k in range(j) if have[k]); b = min(k for k in range(j, len(seq)) if have[k])
        seq[j, :, :2] = seq[a, :, :2] + (seq[b, :, :2] - seq[a, :, :2]) * (j - a) / (b - a); seq[j, :, 2] = 0
    pose = lift(seq)
    thigh = np.median(np.linalg.norm(pose[:, 5] - pose[:, 4], axis=1) + np.linalg.norm(pose[:, 2] - pose[:, 1], axis=1)) / 2
    pose *= THIGH_M / thigh
    for i in idx:
        p, b = pose[i - first], track['frames'][i]
        old = worlds[i][b]
        world = np.zeros((33, 3))
        for h, m in H36M_FROM_MP.items(): world[m] = p[h]
        for m, parent in PARENT.items(): world[m] = world[parent] + old[m] - old[parent]   # small parts keep RTMW3D's offsets
        world -= (world[23] + world[24]) / 2
        frames[i]['cands'][b]['world'] = world.round(5).ravel().tolist()
        lifted += 1

log['meta']['model'] = 'rtmw3d-x+motionbert'
json.dump(log, open(out, 'w'))
print(f'{len(tracks)} tracklets, {lifted} bodies lifted of {sum(len(b) for b in bodies)}')
