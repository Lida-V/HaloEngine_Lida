# Copyright (c) 2027 Lida
"""長い手袋を脱ぐ・はめる。左で計算し、右は記録（record.py）で鏡に写す。
脱ぐ：右手で袖口をつまみ、左腕を引きながら指先の方へ抜く。はめる：右手で口を持ち、下へ向けた左手を通し、腕に沿って二の腕まで引き上げる"""
from types import SimpleNamespace
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from ..core.geom import Tree
from ..move.tools import slerp, ss5, unit
from .act import FPS, solve
from .mesh import crossing, edges
from .skin import WELD, used, weld
from .solver import Body, Cloth, Grip, Scene, say

LIMB = ("UpperArm", "UpperArmTwist", "Forearm", "ForearmTwist", "ElbowBend", "Hand", "Index", "Middle", "Ring", "Little", "Thumb")


def front(p):
    """布の部品 → 表の面だけ（点, 面）。表・裏・縁は点を共有しない別の塊で、表から順に並んでいる。裏と縁は、表のすぐ近くにあるので外す"""
    V = np.asarray(p.V, float); T = p.T; n = len(V); c = connected_components(coo_matrix((np.ones(len(T) * 2), (np.r_[T[:, 0], T[:, 1]], np.r_[T[:, 1], T[:, 2]])), (n, n)), False)[1][T[:, 0]]; u, a = np.unique(c, return_index=True); L = [np.flatnonzero(c == u[k]) for k in np.argsort(a)]; area = [np.linalg.norm(np.cross(V[T[f, 1]] - V[T[f, 0]], V[T[f, 2]] - V[T[f, 0]]), axis=1).sum() for f in L]; seen = np.zeros(len(L), bool); P, F, at = [], [], 0
    for a in range(len(L)):
        if seen[a] or area[a] < .02 * max(area): continue
        seen[a] = True; k, t = np.unique(T[L[a]], return_inverse=True); tr = cKDTree(V[k])
        for b in range(len(L)):
            if not seen[b] and np.quantile(tr.query(V[np.unique(T[L[b]])])[0], .9) < .0035: seen[b] = True
        P.append(V[k]); F.append(t.reshape(-1, 3) + at); at += len(k)
    return np.vstack(P), np.vstack(F)


def _trim(V, T, y, y2):
    """手袋の上の縁は細い面が折り重なっているので、y で切りそろえる。境目に近い点を線へ寄せてから切る"""
    V = V.copy(); V[abs(V[:, 1] - y) < .0035, 1] = y; V[abs(V[:, 1] - y2) < .0035, 1] = y2; keep = (V[T][..., 1] >= y - 1e-9).all(1) & (V[T][..., 1] <= y2 + 1e-9).all(1); V, T = used(V, T[keep])[:2]; l = connected_components(coo_matrix((np.ones(3 * len(T)), (T.ravel(), np.roll(T, 1, 1).ravel())), (len(V),) * 2), False)[1]; return used(V, T[l[T[:, 0]] == np.bincount(l).argmax()])[:2]      # 切れ端は捨てる


def sheet(parts, c):
    """左の手袋と袖口を1着に。袖口は手袋の端へ縫い付ける → V, T, 縫い目, 手袋の点の数"""
    out = []
    for n in (c["part"], c["cuff"]): V, T = front(parts[n]); out.append(used(V, T[(V[T][..., 1] > 0).all(1)])[:2])
    out[0] = _trim(*out[0], *c["ends"]); (A, a), (B, b) = out; p, q = Tree(A, a).near(B)[:2]; q = np.asarray(q).reshape(len(B), -1)[:, 0]; d = np.linalg.norm(B - p, axis=1); k = np.flatnonzero((B[:, 1] < c["ends"][1] + .005) & (d < .006)); t = A[a[q[k]]]; e1, e2, w = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0], p[k] - t[:, 0]; g = np.stack([np.stack([(e1 * e1).sum(1), (e1 * e2).sum(1)], 1), np.stack([(e1 * e2).sum(1), (e2 * e2).sum(1)], 1)], 1); uv = np.linalg.solve(g, np.stack([(w * e1).sum(1), (w * e2).sum(1)], 1)[..., None])[..., 0]
    return np.vstack([A, B]), np.vstack([a, b + len(A)]), (np.c_[k + len(A), a[q[k]]], np.c_[np.ones(len(k)), 1 - uv.sum(1), uv], d[k]), len(A)


class Arm:
    """左腕の肌（肩から指先）。当たりと表示の両方に使う"""
    def __init__(s, who):
        p = who.skin; w = sum(np.asarray(v, "f8") for k, v in p.W.items() if k.endswith(".L") and k.split(".")[0].rstrip("123") in LIMB); s.T = p.T[(w[p.T] > .3).all(1)]; s.V = np.asarray(p.V, float); s.first, s.weld = weld_all(s.V); s.BT = s.weld[s.T]


def weld_all(V): _, f, w = np.unique(np.round(V / WELD).astype(np.int64), axis=0, return_index=True, return_inverse=True); return f, w.ravel()


# ---- 脱ぐ ----
PRE, GRAB, PULL, END = 1.0, 1.35, (1.55, 4.1), 4.8      # 秒（PRE は T字から構えへ。見せない）


def lane(t, K): T = [k for k, _ in K]; P = np.array([p for _, p in K], float); i = np.clip(np.searchsorted(T, t, side="right") - 1, 0, len(T) - 2); return np.stack([P[j] + (P[j + 1] - P[j]) * ss5(T[j], T[j + 1], np.array([x]))[0] for j, x in zip(i, t)])


def _plan_off(t, wrist=None):
    """wrist：コマごとの、つまむ所の位置（1回目に解いた左手から求める）"""
    st = lambda v: np.tile(np.asarray(v, float), (len(t), 1)); a, b = PULL; L = lane(t, [(0, (.40, .00, 1.06)), (a + .9, (.40, .00, 1.06)), (b, (.17, .19, 1.05)), (END + 1, (.17, .19, 1.05))]); far = np.array([.34, -.60, 1.08])
    if wrist is None: wrist = st((.30, .13, 1.12))
    g = int(np.searchsorted(t, a)); near = wrist + np.array([.0, -.10, .02]) * (1 - ss5(PRE, GRAB, t))[:, None]; w = ss5(a, b, t)[:, None]; r = np.where(t[:, None] < a, near, wrist[g] * (1 - w) + far * w); u = ss5(.2, PRE, t)[:, None]; r = np.array([.05, -.40, .95]) * (1 - u) + r * u
    return dict(path={"L": L, "R": r}, grip={"L": 0 * t, "R": ss5(GRAB - .15, GRAB + .1, t)}, aim={"L": unit(st((.45, -.9, .0)) * (1 - w) + st((.15, -1, .03)) * w), "R": unit(st((.55, .75, .05)))}, palm={"L": unit(st((-.2, -.1, -1))), "R": unit(st((-.45, .35, -.55)))}, pole={"L": st((-.3, .8, -.6)), "R": st((-.3, -.8, -.6))}, hold={k: 0 * t for k in "LR"}, look=20 * ss5(.2, PRE, t), lean=0 * t)


def _off(who, c, t, real=None):
    """体の動き。real：つまんだ布の実際の位置（コマ, 3）。渡すと、つまんでいる間の右手をそこへ合わせる"""
    r = who.rig; p = _plan_off(t); i = r.i["Hand.L"]; pin = np.asarray(c["pinch"], float) - r.H[i]
    for _ in range(3): G, pel, D, P, info = solve(r, t, who.skin, who.high, plan=p); p = _plan_off(t, np.einsum("nij,j->ni", D[i], pin) + P[i])
    if real is not None: p["hold"]["R"] = ss5(GRAB, PULL[0], t); G, pel, D, P, info = solve(r, t, who.skin, who.high, plan=p, real={"R": real, "L": real})
    w = ss5(0, PRE * .8, t); D, P = r.fk({k: slerp(np.broadcast_to(np.eye(3), g.shape), g, w) for k, g in G.items()}, pel * w[:, None]); return D, P, info      # 始めは T字（布を着せた形から始めるため。見せない）


def off(who, parts, c, run):
    """→ 場面・布の点（コマ, 点, 3）・体の動き"""
    t = np.arange(0, END + 1e-6, 1 / FPS); D, P, info = _off(who, c, t); arm = Arm(who); at = who.pose(D, P); X = np.stack([at(f, ("体の肌",))["体の肌"] for f in range(len(t))])[:, arm.first]; V, T, st, n = sheet(parts, c); r = who.rig; h = r.i["Hand.L"]; i = np.flatnonzero(np.linalg.norm(V - c["pinch"], axis=1) < .020); g = int(round(PULL[0] * FPS)); K = np.einsum("nij,vj->nvi", D[h], V[i] - r.H[h]) + P[h][:, None]; q = info["道R"]; K[g:] = K[g] + (q[g:] - q[g])[:, None]
    if not len(i): raise ValueError("手袋の pinch（つまむ所）の近くに、袖口の点がありません")
    s = Scene([Cloth(c["part"], V, T, "伸びる手袋", .2, .05, gap=.0008, stitch=st, grips=[Grip("右手", i, t, K, 1e9, 120.)])], [Body("左腕", arm.BT, t, X, .05, .0008)], float(t[-1]), fps=FPS, floor=None, settle=1 / 60, sub=2); Y = run(s, "glove_off"); D, P, info = _off(who, c, t, Y[0][:, i].mean(1).astype(float)); return SimpleNamespace(scene=s, X=Y[0].astype(float), D=D, P=P, info=info, body=X, V0=V, T=T, arm=arm, cut=int(PRE * FPS))


# ---- はめる ----
READY, HANG, SLIDE, LET, STOP = .8, 1.5, (1.75, 4.2), (4.45, 4.75), 5.6      # 秒：構える・手袋が垂れて落ち着く（ここまで見せない）・引き上げる・手を離す
FAR = .835      # 口の始めの位置（T字の腕に沿った y）：指先の外
K0 = int(round((READY + .1) * FPS))      # 計算と絵はここから（構え終えた形・静止で始める）


def _plan_on(t, path=None):
    n = len(t); st = lambda v: np.tile(np.asarray(v, float), (n, 1)); u = ss5(LET[0] + .1, STOP - .1, t)[:, None]; side = np.array([.06, -.40, .92]); r = st((.36, -.02, .86)) if path is None else path; r = r * (1 - u) + side * u; up = ss5(*SLIDE, t)[:, None]
    return dict(path={"L": st((.33, .05, .95)), "R": r}, grip={"L": 0 * t, "R": 1 - ss5(*LET, t)}, aim={"L": unit(st((.45, -.10, -.9))), "R": unit(st((.55, .60, -.35)) * (1 - up) + st((.25, 1., .10)) * up) * (1 - u) + unit(st((.1, 0, -1))) * u}, palm={"L": unit(st((-.6, -.5, -.3))), "R": unit(st((-.35, .45, -.6)) * (1 - u) + st((0, 1, 0)) * u)}, pole={"L": st((-.4, .8, -.3)), "R": st((-.3, -.8, -.5))}, hold={k: 0 * t for k in "LR"}, look=22 * ss5(.2, READY, t) * (1 - .6 * ss5(LET[1], STOP, t)), lean=0 * t)


def _ready(r, G, pel, t): w = ss5(0, READY * .9, t); return r.fk({k: slerp(np.broadcast_to(np.eye(3), g.shape), g, w) for k, g in G.items()}, pel * w[:, None])


class Slide:
    """T字の腕に沿った位置 y を、動いた腕の枠（回転と原点）と、その所の腕の太さへ直す"""
    def __init__(s, V, X, top):
        s.y = np.arange(top - .01, .80, .01); s.c, s.a = [], []; s.R = np.zeros((len(s.y), len(X), 3, 3)); s.o = np.zeros((len(s.y), len(X), 3))
        for i, y in enumerate(s.y):
            k = np.flatnonzero(abs(V[:, 1] - min(y, .775)) < .014); q = V[k]; c = (q.min(0) + q.max(0)) / 2; c[1] = y; s.c.append(c); s.a.append((q.max(0) - q.min(0))[[0, 2]] / 2); A = q - q.mean(0); B = X[:, k]; m = B.mean(1); U, _, Vt = np.linalg.svd(np.einsum("vi,nvj->nij", A, B - m[:, None])); g = np.sign(np.linalg.det(U @ Vt)); U = U.copy(); U[..., 2] *= g[:, None]; s.R[i] = np.swapaxes(U @ Vt, 1, 2); s.o[i] = m + np.einsum("nij,j->ni", s.R[i], c - q.mean(0))
        s.c, s.a = np.array(s.c), np.array(s.a); s.R = gaussian_filter1d(s.R, 2.5, 0); s.o = gaussian_filter1d(s.o, 1.5, 0); w, _, z = np.linalg.svd(s.R); s.R = w @ z

    def at(s, y, f):
        j = np.clip((y - s.y[0]) / .01, 0, len(s.y) - 1.001); i = int(j); u = j - i; R = s.R[i, f] * (1 - u) + s.R[i + 1, f] * u; w, _, z = np.linalg.svd(R); R = w @ z; o = s.o[i, f] * (1 - u) + s.o[i + 1, f] * u; return R, o + R @ np.array([0, max(y - s.y[-1], 0), 0]), s.a[i] * (1 - u) + s.a[i + 1] * u


def _on(who, parts, c, t, real=None):
    """体の動きと、手袋の口の輪の道"""
    r = who.rig; arm = Arm(who); use = np.unique(arm.BT); V, T, st, _ = sheet(parts, c); top = c["ends"][0]; ring = np.flatnonzero(V[:, 1] < top + .012); C = V[ring].mean(0); q = V[ring] - C; F = len(t); skin = lambda D, P: (lambda at: np.stack([at(f, ("体の肌",))["体の肌"] for f in range(F)])[:, arm.first])(who.pose(D, P))
    G, pel, *_ = solve(r, t, who.skin, who.high, plan=_plan_on(t)); D, P = _ready(r, G, pel, t); X = skin(D, P); S = Slide(arm.V[arm.first][use], X[:, use].astype(float), top)
    e = np.clip((t - SLIDE[0]) / (SLIDE[1] - SLIDE[0]), 0, 1); y = np.interp(e, [0, .12, .42, .88, 1], [FAR, .80, .62, top + .012, top]); y = gaussian_filter1d(y, 3.5); y[t < SLIDE[0] - .12] = FAR; R0 = abs(q[:, [0, 2]]).max(0); ringX, allX = np.zeros((F, len(ring), 3)), np.zeros((F, len(V), 3)); shift = FAR - top
    for f in range(F):
        R, o, a = S.at(y[f], f); k = np.maximum((a + .007) / R0, .8 if y[f] > .60 else 1.); ringX[f] = o + (q * [k[0], 1, k[1]]) @ R.T
        if t[f] <= READY + .1: Rh, oh, _ = S.at(FAR, f); m = S.c[-1]; allX[f] = oh + ((V + [0, shift, 0]) - [C[0], FAR, C[2]]) @ Rh.T
    allX[t > READY + .1] = allX[np.flatnonzero(t <= READY + .1)[-1]]; hold = np.argsort(ringX[int(SLIDE[0] * FPS) + 20:int(SLIDE[1] * FPS), :, 1].mean(0))[:max(5, len(ring) // 7)]; path = ringX[:, hold].mean(1)
    if real is not None: path[:len(real)] = real[:F]
    G, pel, _, _, info = solve(r, t, who.skin, who.high, plan=_plan_on(t, path)); D, P = _ready(r, G, pel, t); return SimpleNamespace(D=D, P=P, X=skin(D, P), arm=arm, V=V, T=T, stitch=st, ring=ring, hold=ring[hold], ringX=ringX, allX=allX, info=info)


def on(who, parts, c, run):
    """→ 場面・布の点・体の動き。コマは K0 から"""
    t = np.arange(0, STOP + 1e-6, 1 / FPS); o = _on(who, parts, c, t); t = t[K0:] - t[K0]; X = o.X[K0:]; V1 = o.allX[K0]; R1 = o.ringX[K0:].copy(); m = ss5(0, .45, t)[:, None, None]; R1 = V1[o.ring] * (1 - m) + R1 * m; C = R1.mean(1, keepdims=True); w = np.ones(len(t))
    near = lambda f, k: np.linalg.norm((q := C[f] + (R1[f] - C[f]) * k) - Tree(X[f].astype(float), o.arm.BT).near(q)[0], axis=1).min() * 1e3      # 腕に近い所だけ、輪を広げる
    for f in range(len(t)):
        while w[f] < 1.5 and near(f, w[f]) < 3.: w[f] += .04
    w = gaussian_filter1d(maximum_filter1d(w, 7), 2.); R1 = C + (R1 - C) * w[:, None, None]; R1[0] = V1[o.ring]; e = edges(o.T); n = crossing(X[0].astype(float), o.arm.BT, V1, e) + crossing(V1, o.T, X[0].astype(float), edges(o.arm.BT)); say("手袋の口を広げた最大", round(float(w.max()), 2), "始めの交差", n)
    s = Scene([Cloth(c["part"], V1, o.T, "伸びる手袋", .2, .05, gap=.0008, stitch=o.stitch, grips=[Grip("口", o.ring, t, R1, 1e9, 0.)])], [Body("左腕", o.arm.BT, t, X, .05, .0008)], float(t[-1]), fps=FPS, floor=None, settle=1 / 60, sub=2); Y = run(s, "glove_on")[0].astype(float); real = Y[:, o.hold].mean(1); k = len(t)
    o2 = _on(who, parts, c, np.arange(0, STOP + 1e-6, 1 / FPS), np.concatenate([np.repeat(real[:1], K0, 0), real])); return SimpleNamespace(scene=s, X=Y, D=o2.D[:, K0:K0 + k], P=o2.P[:, K0:K0 + k], info={a: x[K0:K0 + k] for a, x in o2.info.items()}, body=X, V0=o.V, T=o.T, arm=o.arm, cut=18)
