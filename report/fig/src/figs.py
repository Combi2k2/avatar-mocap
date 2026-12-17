# Figures for the report, from MediaPipe's output on one recording (rec.pkl from extract.py).
# Usage: figs.py REC.pkl FRAME.jpg OUT_DIR
import sys, pickle
import numpy as np
import matplotlib
matplotlib.use('pdf')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle, FancyArrowPatch
from mpl_toolkits.mplot3d import proj3d

LM = '/Library/TeX/Root/texmf-dist/fonts/opentype/public/lm/'
for f in ('lmroman10-regular.otf', 'lmroman10-bold.otf', 'lmsans10-regular.otf', 'lmsans10-bold.otf'):
    font_manager.fontManager.addfont(LM + f)
plt.rcParams.update({'font.family': 'Latin Modern Roman', 'mathtext.fontset': 'cm', 'font.size': 9,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'legend.frameon': False,
                     'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02})
NAVY, RED, GREY, GREEN, ORANGE, BLUE = '#01426A', '#CE0037', '#5B6670', '#2E9E6A', '#E08A1E', '#3A7BD5'

rec, frame_jpg, out = sys.argv[1], sys.argv[2], sys.argv[3]
data = pickle.load(open(rec, 'rb'))
frames, (W, H) = data['frames'], data['size']
T = np.array([f['t'] for f in frames])
FRAME = 318

POSE_EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24), (23, 25), (24, 26),
              (25, 27), (26, 28), (15, 17), (15, 19), (15, 21), (16, 18), (16, 20), (16, 22), (0, 2), (0, 5), (2, 7), (5, 8)]
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


def save(fig, name):
    fig.savefig(f'{out}/{name}.pdf')
    plt.close(fig)


# ---------------------------------------------------------------- detector output on one frame
def detection():
    f = frames[FRAME]
    img = plt.imread(frame_jpg)
    fig = plt.figure(figsize=(6.3, 2.2))
    P = np.array(f['image']); F = np.array(f['face'])
    hands = [np.array(h['image'])[:, :2] * [W, H] for h in f['hands']]

    def overlay(a, lw=1.0):
        for i, j in POSE_EDGES:
            if i < 11: continue
            seen = min(P[i, 3], P[j, 3]) > 0.5
            a.plot([P[i, 0] * W, P[j, 0] * W], [P[i, 1] * H, P[j, 1] * H], color=GREEN if seen else ORANGE, lw=1.4 * lw,
                   ls='-' if seen else (0, (2, 1.5)))
        for h in hands:
            for i, j in HAND_EDGES: a.plot(h[[i, j], 0], h[[i, j], 1], color='#D6409F', lw=0.9 * lw)

    a = fig.add_axes([0, 0, 0.42, 1]); a.imshow(img); overlay(a)
    a.scatter(F[:, 0] * W, F[:, 1] * H, s=0.12, color='#18B6C9', lw=0)
    a.set_xlim(0, W); a.set_ylim(H, 0); a.axis('off')
    a.text(14, 40, '(a) body, hands, face', color='white', fontsize=8.5)

    # (b) a hand, zoomed, its 21 points numbered
    h = max(hands, key=lambda h: np.ptp(h[:, 0]))
    lo, hi = h.min(0) - 25, h.max(0) + 25
    b = fig.add_axes([0.43, 0.0, 0.2, 1]); b.imshow(img); b.axis('off')
    for i, j in HAND_EDGES: b.plot(h[[i, j], 0], h[[i, j], 1], color='#D6409F', lw=1.3)
    b.scatter(h[:, 0], h[:, 1], s=11, color='white', edgecolor='#D6409F', lw=0.8, zorder=3)
    for k in (0, 4, 8, 12, 16, 20):
        b.annotate(str(k), h[k], xytext=(3, 3), textcoords='offset points', fontsize=7, color='white', weight='bold')
    b.set_xlim(lo[0], hi[0]); b.set_ylim(hi[1], lo[1])
    b.text(0.04, 0.97, '(b) hand: 21 points', transform=b.transAxes, color='white', fontsize=8.5, va='top')

    # (c) the face, zoomed, with its mesh
    lo, hi = F[:, :2].min(0) * [W, H] - 12, F[:, :2].max(0) * [W, H] + 12
    c = fig.add_axes([0.64, 0.0, 0.17, 1]); c.imshow(img); c.axis('off')
    c.scatter(F[:, 0] * W, F[:, 1] * H, s=0.5, color='#18B6C9', lw=0)
    c.set_xlim(lo[0], hi[0]); c.set_ylim(hi[1], lo[1])
    c.text(0.04, 0.97, '(c) face: 478 pts', transform=c.transAxes, color='white', fontsize=8.5, va='top')

    # (d) its strongest blendshape scores
    g = fig.add_axes([0.83, 0.12, 0.08, 0.78])
    shapes = sorted(f['shapes'].items(), key=lambda kv: -kv[1])[:7]
    g.barh(range(len(shapes)), [v for _, v in shapes], color=RED, height=0.6)
    g.set_yticks(range(len(shapes)), [k for k, _ in shapes], fontsize=6.5); g.invert_yaxis()
    g.set_xlim(0, 1); g.set_xticks([0, 1]); g.tick_params(labelsize=6.5)
    g.yaxis.tick_right(); g.spines['left'].set_visible(False); g.spines['right'].set_visible(True)
    g.text(0, 1.03, '(d) 7 of 52 scores', transform=g.transAxes, fontsize=8.5, va='bottom')
    save(fig, 'detection')


# ---------------------------------------------------------------- the motion frame: skeleton, frames, gimbal
L = dict(hip=0.1, thigh=0.42, shin=0.42, foot=0.14, spine1=0.12, spine2=0.13, spine3=0.13, neck=0.17, head=0.12,
         collar=0.12, shoulder=0.05, upper=0.28, fore=0.26, hand=0.08)
BODY = [('pelvis', -1, (0, 0, 0), 0), ('left_hip', 0, (0.6, -0.8, 0), L['hip']), ('right_hip', 0, (-0.6, -0.8, 0), L['hip']),
        ('spine1', 0, (0, 1, 0), L['spine1']), ('left_knee', 1, (0, -1, 0), L['thigh']), ('right_knee', 2, (0, -1, 0), L['thigh']),
        ('spine2', 3, (0, 1, 0), L['spine2']), ('left_ankle', 4, (0, -1, 0), L['shin']), ('right_ankle', 5, (0, -1, 0), L['shin']),
        ('spine3', 6, (0, 1, 0), L['spine3']), ('left_foot', 7, (0, -0.6, 0.8), L['foot']), ('right_foot', 8, (0, -0.6, 0.8), L['foot']),
        ('neck', 9, (0, 1, 0), L['neck']), ('left_collar', 9, (0.6, 0.8, 0), L['collar']), ('right_collar', 9, (-0.6, 0.8, 0), L['collar']),
        ('head', 12, (0, 1, 0), L['head']), ('left_shoulder', 13, (1, 0, 0), L['shoulder']), ('right_shoulder', 14, (-1, 0, 0), L['shoulder']),
        ('left_elbow', 16, (1, 0, 0), L['upper']), ('right_elbow', 17, (-1, 0, 0), L['upper']),
        ('left_wrist', 18, (1, 0, 0), L['fore']), ('right_wrist', 19, (-1, 0, 0), L['fore']),
        ('left_hand', 20, (1, 0, 0), L['hand']), ('right_hand', 21, (-1, 0, 0), L['hand'])]
NAMES = [b[0] for b in BODY]; IDX = {n: i for i, n in enumerate(NAMES)}


def rest_positions(scale=None, dirs=None):
    """Joint positions from directions and lengths; `dirs` overrides rest directions, `scale` the lengths."""
    pos = np.zeros((len(BODY), 3))
    for i, (name, parent, d, length) in enumerate(BODY):
        if parent < 0: continue
        d = np.array(dirs.get(name, d) if dirs else d, float); d /= np.linalg.norm(d)
        pos[i] = pos[parent] + d * length * (scale(name) if scale else 1)
    return pos


def arrow3d(ax, p, v, color, lw=1.2, ms=6):
    a, b = np.array(p), np.array(p) + np.array(v)
    ax.plot(*zip(a, b), color=color, lw=lw)
    ax.scatter(*b, color=color, s=ms, marker='o', depthshade=False)


def motion():
    fig = plt.figure(figsize=(6.3, 3.0))
    ax = fig.add_axes([0.08, -0.14, 0.46, 1.24], projection='3d')
    pos = rest_positions()
    states = {n: 'observed' for n in NAMES}
    for n in ('left_knee', 'left_ankle', 'left_foot', 'right_knee', 'right_ankle', 'right_foot'): states[n] = 'inferred'
    states['right_wrist'] = states['right_hand'] = 'persisted'
    colors = dict(observed=GREEN, persisted=BLUE, inferred=ORANGE)
    P = lambda p: (p[0], p[2], p[1])     # Y up drawn as the plot's vertical
    for i, (name, parent, _, _) in enumerate(BODY):
        if parent >= 0:
            ax.plot(*zip(P(pos[parent]), P(pos[i])), color=colors[states[name]], lw=2.4, solid_capstyle='round')
    ax.scatter(*np.array([P(p) for p in pos]).T, s=9, color='white', edgecolor=NAVY, lw=0.8, depthshade=False, zorder=5)
    # world axes beside the feet
    o = P(np.array([0.45, -0.98, -0.1]))
    for v, col, lab in (((0.25, 0, 0), RED, '$+X$'), ((0, 0.25, 0), GREEN, '$+Y$ up'), ((0, 0, 0.25), BLUE, '$+Z$ facing')):
        q = P(v)
        ax.quiver(*o, *q, color=col, lw=1.3, arrow_length_ratio=0.2)
        ax.text(*(np.array(o) + np.array(q) * 1.15), lab, color=col, fontsize=7.5)
    # a local frame at the left elbow
    e = pos[IDX['left_elbow']]
    for v, col in (((0.12, 0, 0), RED), ((0, 0.12, 0), GREEN), ((0, 0, 0.12), BLUE)):
        ax.quiver(*P(e), *P(v), color=col, lw=1.0, arrow_length_ratio=0.25)
    ax.text(*P(e + np.array([0.03, -0.1, 0])), '$L_j$', fontsize=9, color=NAVY)
    # gimbal around the head
    h = pos[IDX['head']] + np.array([0, 0.06, 0]); r = 0.15; th = np.linspace(0, 2 * np.pi, 120)
    for ring, col in ((np.c_[r * np.cos(th), 0 * th, r * np.sin(th)], RED), (np.c_[0 * th, r * np.cos(th), r * np.sin(th)], GREEN),
                      (np.c_[r * np.cos(th), r * np.sin(th), 0 * th], BLUE)):
        ax.plot(*np.array([P(h + p) for p in ring]).T, color=col, lw=1.2)
    ax.set_xlim(-0.58, 0.58); ax.set_ylim(-0.58, 0.58); ax.set_zlim(-1.0, 0.6)
    ax.set_box_aspect((1, 1, 1.2)); ax.view_init(elev=14, azim=-60); ax.axis('off')
    fig.text(0.0, 0.99, '(a) body: 24 joints, each a rotation and a state', fontsize=8.5, va='top')
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color=c, lw=1.2, marker='o', mfc='none', ms=7, ls='none') for c in (RED, GREEN, BLUE)],
               ['yaw', 'pitch', 'roll'], title='head gimbal', title_fontsize=7.5, fontsize=7.5, loc='upper left',
               bbox_to_anchor=(0.0, 0.9), handletextpad=0.3, labelspacing=0.3, alignment='left')
    fig.legend([Line2D([], [], color=c, lw=2.4) for c in (GREEN, BLUE, ORANGE)], ['observed', 'persisted', 'inferred'],
               title='joint state', title_fontsize=7.5, fontsize=7.5, loc='lower left', bbox_to_anchor=(0.0, 0.02),
               handlelength=1.4, labelspacing=0.3, alignment='left')

    # (b) one motion frame as data
    t = fig.add_axes([0.53, 0.02, 0.47, 0.9]); t.axis('off')
    fig.text(0.53, 0.99, '(b) one motion frame, per person', fontsize=8.5, va='top')
    rows = [('t', 'time (s)'), ('body[24]', 'local rotation $L_j$ (quaternion),\nconfidence $c_j\\in[0,1]$, state'),
            ('hands[2][15]', 'finger joint rotations'), ('root', 'position (m), heading'), ('head', 'rotation $R_{\\mathrm{head}}$'),
            ('face[52]', 'blendshape weights $r_i\\in[0,1]$')]
    y = 1.0
    for k, v in rows:
        t.add_patch(Rectangle((0, y - 0.125), 1, 0.115, transform=t.transAxes, color=NAVY, alpha=0.06, lw=0))
        t.text(0.03, y - 0.067, k, family='monospace', fontsize=7.5, color=NAVY, va='center')
        t.text(0.34, y - 0.067, v, fontsize=7.8, va='center')
        y -= 0.135
    t.text(0, 0.0, 'Rotations are relative to the canonical T-pose ($+Y$ up,\nfacing $+Z$), so the format fits any character.',
           fontsize=7.8, color=GREY)
    save(fig, 'motion')



# ---------------------------------------------------------------- One Euro filter on a real wrist trace
def one_euro(x, t, fmin, beta, dcut=1.0):
    alpha = lambda f, dt: 1 / (1 + 1 / (2 * np.pi * f * dt))
    out, dx = [x[0]], 0.0
    for k in range(1, len(x)):
        dt = t[k] - t[k - 1]
        dx = dx + alpha(dcut, dt) * ((x[k] - out[-1]) / dt - dx)
        f = fmin + beta * abs(dx) / H       # speed in picture heights per second
        out.append(out[-1] + alpha(f, dt) * (x[k] - out[-1]))
    return np.array(out)


def oneeuro():
    k0, k1 = int(7.2 * 30), int(13.6 * 30)
    t = T[k0:k1]; x = np.array([f['image'][16][0] * W for f in frames[k0:k1]])
    fig, ax = plt.subplots(figsize=(6.3, 1.9))
    ax.plot(t, x, color=GREY, lw=0.7, alpha=0.8, label='raw detection')
    ax.plot(t, one_euro(x, t, 0.5, 0), color=ORANGE, lw=1.2, label='fixed low-pass, 0.5 Hz')
    ax.plot(t, one_euro(x, t, 0.5, 5), color=NAVY, lw=1.4, label='One Euro, $f_{\\min}=0.5$ Hz, $\\beta=5$')
    ax.set_xlabel('time (s)'); ax.set_ylabel('wrist $x$ (px)')
    ax.legend(fontsize=7.5, loc='upper left', bbox_to_anchor=(0, 1.08))
    save(fig, 'oneeuro')


# ---------------------------------------------------------------- trust hysteresis on a real elbow
def trust():
    v = np.array([f['image'][14][3] for f in frames])
    on = np.zeros(len(v), bool); state = False
    for k, x in enumerate(v):
        state = x >= 0.45 if not state else x >= 0.3
        on[k] = state
    single = v >= 0.45
    switches = lambda s: int(np.sum(s[1:] != s[:-1]))
    # Top: the score and both thresholds; bottom: when each rule trusts the joint.
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(6.3, 2.2), sharex=True, gridspec_kw=dict(height_ratios=[3, 1], hspace=0.08))
    ax.plot(T, v, color=NAVY, lw=0.9)
    ax.axhline(0.45, color=RED, lw=0.8, ls='--'); ax.axhline(0.3, color=ORANGE, lw=0.8, ls='--')
    ax.text(26.3, 0.45, 'enter 0.45', color=RED, fontsize=7.5, va='center'); ax.text(26.3, 0.3, 'exit 0.30', color=ORANGE, fontsize=7.5, va='center')
    ax.set_xlim(0, 26); ax.set_ylim(0, 0.6); ax.set_ylabel('visibility')
    for row, (s, color, name) in enumerate([(single, RED, 'one threshold'), (on, GREEN, 'two thresholds')]):
        y = 1 - row
        bx.fill_between(T, y - 0.4, y + 0.4, color='#EEF2F5', lw=0)
        bx.fill_between(T, y - 0.4, y + 0.4, where=s, color=color, lw=0, step='mid')
        bx.text(26.3, y, f'{switches(s)} switches', color=color, fontsize=7.5, va='center')
    bx.set_yticks([1, 0], ['one threshold', 'two thresholds'], fontsize=7.5); bx.tick_params(axis='y', length=0)
    bx.spines['left'].set_visible(False); bx.set_ylim(-0.5, 1.5); bx.set_xlabel('time (s)')
    save(fig, 'trust')
    print('trust switches: one threshold', switches(single), 'hysteresis', switches(on))


# ---------------------------------------------------------------- completing a hidden elbow
def elbow():
    s = np.array([0.0, 0.0, 0.0]); w = np.array([0.36, -0.22, 0.18]); l1, l2 = 0.28, 0.26
    d = np.linalg.norm(w - s); e = (w - s) / d
    x = (d * d + l1 * l1 - l2 * l2) / (2 * d); r = np.sqrt(l1 * l1 - x * x); c = s + x * e
    b = np.array([0.0, 0.0, 1.0]); bp = b - b.dot(e) * e; bp /= np.linalg.norm(bp)
    m = c + r * bp
    u = np.cross(e, bp)
    th = np.linspace(0, 2 * np.pi, 200)
    circle = c + r * (np.outer(np.cos(th), bp) + np.outer(np.sin(th), u))
    fig = plt.figure(figsize=(3.0, 2.6))
    ax = fig.add_axes([-0.12, -0.1, 1.24, 1.2], projection='3d')
    P = lambda p: (p[0], p[2], p[1])
    # sphere outlines, lightly
    for centre, rad, col in ((s, l1, NAVY), (w, l2, RED)):
        uu, vv = np.mgrid[0:2 * np.pi:28j, 0:np.pi:14j]
        X = centre[0] + rad * np.cos(uu) * np.sin(vv); Y = centre[1] + rad * np.sin(uu) * np.sin(vv); Z = centre[2] + rad * np.cos(vv)
        ax.plot_wireframe(X, Z, Y, color=col, lw=0.2, alpha=0.18)
    ax.plot(*np.array([P(p) for p in circle]).T, color=GREY, lw=1.4)
    ax.plot(*zip(P(s), P(w)), color=GREY, lw=0.8, ls='--')
    ax.plot(*zip(P(s), P(m), P(w)), color=GREEN, lw=2.4)
    for p, lab, col in ((s, '$\\mathbf{s}$', NAVY), (w, '$\\mathbf{w}$', RED), (m, '$\\mathbf{m}$', GREEN)):
        ax.scatter(*P(p), color=col, s=22, depthshade=False); ax.text(*P(p + np.array([0.02, 0.03, 0])), lab, fontsize=10, color=col)
    ax.quiver(*P(c), *P(0.16 * bp), color=ORANGE, lw=1.4, arrow_length_ratio=0.25)
    ax.text(*P(c + 0.19 * bp), '$\\mathbf{b}$', color=ORANGE, fontsize=10)
    ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=18, azim=-70); ax.axis('off')
    lim = 0.32; ax.set_xlim(-0.1, 0.5); ax.set_ylim(-0.25, 0.4); ax.set_zlim(-0.45, 0.2)
    save(fig, 'elbow')


# ---------------------------------------------------------------- the same rotations on two bodies
def world(f, i):
    x, y, z = f['world'][i]
    return np.array([x, -y, -z])


def retarget():
    # One pose, given as world bone directions (what the solver's rotations amount to), put on three rest skeletons.
    dirs = {'left_elbow': (0.75, 0.66, 0), 'left_wrist': (0.15, 1, 0), 'left_hand': (0.1, 1, 0),
            'right_elbow': (-0.95, -0.3, 0), 'right_wrist': (-0.35, 0.9, 0), 'right_hand': (-0.3, 1, 0),
            'left_knee': (0.35, -0.94, 0), 'left_ankle': (0.05, -1, 0), 'right_knee': (-0.1, -1, 0), 'right_ankle': (-0.1, -1, 0),
            'head': (0.25, 1, 0)}
    chibi = lambda n: 2.4 if n == 'head' else 1.3 if n == 'neck' else 0.5 if any(k in n for k in ('knee', 'ankle')) \
        else 0.55 if any(k in n for k in ('elbow', 'wrist')) else 0.7
    robot = lambda n: 1.35 if any(k in n for k in ('elbow', 'wrist')) else 0.75 if 'spine' in n else 1.1 if any(k in n for k in ('knee', 'ankle')) else 1.0
    fig, axes = plt.subplots(1, 3, figsize=(4.6, 2.2), gridspec_kw=dict(wspace=0.0))
    for ax, (title, scale, col) in zip(axes, (('human', None, NAVY), ('chibi', chibi, RED), ('long-limbed robot', robot, GREY))):
        rest = rest_positions(scale); pos = rest_positions(scale, dirs)
        for i, (name, parent, _, _) in enumerate(BODY):
            if parent >= 0:
                ax.plot([rest[parent][0], rest[i][0]], [rest[parent][1], rest[i][1]], color=col, lw=1, alpha=0.18)
                ax.plot([pos[parent][0], pos[i][0]], [pos[parent][1], pos[i][1]], color=col, lw=2.4, solid_capstyle='round')
        ax.scatter(pos[:, 0], pos[:, 1], s=6, color='white', edgecolor=col, lw=0.6, zorder=3)
        if title == 'chibi':
            hd = pos[IDX['head']]; ax.add_patch(plt.Circle((hd[0] + 0.05, hd[1] + 0.12), 0.21, fill=False, color=col, lw=1.6))
        else:
            hd = pos[IDX['head']]; ax.add_patch(plt.Circle((hd[0] + 0.02, hd[1] + 0.06), 0.08, fill=False, color=col, lw=1.6))
        ax.set_aspect('equal'); ax.axis('off'); ax.set_title(title, fontsize=8.5, color=col)
        ax.set_xlim(-0.75, 0.75); ax.set_ylim(-1.2, 1.15)
    save(fig, 'retarget')



# ---------------------------------------------------------------- face: neutral by running median
def neutral():
    name = 'eyeSquintLeft'
    s = np.array([f['shapes'][name] for f in frames])
    m = np.array([np.median(s[:k + 1]) for k in range(len(s))])
    r = np.clip((s - m) / np.maximum(1 - m, 0.2), 0, 1)
    fig, ax = plt.subplots(figsize=(6.3, 1.75))
    ax.plot(T, s, color=GREY, lw=0.8, label=f'raw score $s$ ({name})')
    ax.plot(T, m, color=ORANGE, lw=1.2, ls='--', label='running median $m$ (neutral)')
    ax.plot(T, r, color=RED, lw=1.3, label='relative $r$ driving the character')
    ax.set_xlim(0, 26); ax.set_ylim(0, 1); ax.set_xlabel('time (s)'); ax.set_ylabel('score')
    ax.legend(fontsize=7.5, loc='upper left', ncol=3, bbox_to_anchor=(0, 1.2))
    save(fig, 'neutral')
    print('neutral at end', round(m[-1], 3), 'raw at rest median', round(np.median(s), 3))


for fn in (detection, motion, oneeuro, trust, elbow, retarget, neutral):
    fn()
print('ok')
