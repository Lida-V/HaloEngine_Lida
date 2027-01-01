# Copyright (c) 2027 Lida
"""背中を編み上げた胴着を外す・着る。前の中央は布、左右（背中も）は形の変わらない殻2枚。ひもを緩めると殻が扉のように開き、前を持って外す。
コマの番号は外す動きの物（秒 × FPS）。着る動きも同じ番号で残し、後ろから読む。ひもは lace.py"""
from types import SimpleNamespace
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from ..core.geom import Tree
from ..move.tools import ss5, unit
from .act import FPS, solve
from .mesh import biggest, crossing, edges
from .skin import bump, flat, grain, keys, part, used, weld
from .solver import Body, Cloth, Grip, Scene, say

OPEN, OUT, FREE, END = (2.2, 4.2), (4.2, 5.2), 6.1, 8.0      # 秒：ひもを緩める・抜く・前を持って縁を放す・終わり
F0 = 102; HAND, REST = (168, 204), (180, 206)      # 計算を始めるコマ・殻を「手に持たれた自然な形」へ移す間・殻を放すコマ（1回目, 2回目）
TORSO = ("Pelvis", "Spine", "Chest", "UpperChest", "UpperLeg", "UpperLegTwist", "HipBend", "Neck", "LowerLeg", "LowerLegTwist", "KneeBend"); AXIS = np.array([.02, 0.]); EDGE = .0007      # AXIS：体の縦の軸（前後, 左右）。EDGE：背中の縁を離す量


def angle(P): return np.degrees(np.arctan2(P[:, 1], P[:, 0] - AXIS[0]))


def face_normals(V, T): a = V[T]; n = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0]); return n / np.maximum(np.linalg.norm(n, axis=1), 1e-20)[:, None]


def width(c): q = np.array(c["cloth"], float); return lambda z: np.interp(z, q[:, 0], q[:, 1])      # 高さ → 布と殻の境の角度（前の真ん中から、度）


class Bodice:
    """計算用の1枚：表の面だけを取り出し、粒をそろえ、背中の真ん中で左右に分ける"""
    def __init__(s, p):
        V, T = np.asarray(p.V, float), p.T; n = face_normals(V, T); r = V[T].mean(1)[:, :2] - AXIS; r /= np.linalg.norm(r, axis=1)[:, None]; T = T[(n[:, :2] * r).sum(1) > .15]; f, T = weld(V, T); s.V, s.T = grain(*biggest(V[f], T)); s._split()

    def _split(s):
        """背中の真ん中（y = 0、後ろ）を平面で切り、左右の縁を離す"""
        V, T = s.V.copy(), s.T; back = V[:, 0] < .02; V[back & (abs(V[:, 1]) < .0024), 1] = 0; W, F, new = list(V), [], {}
        def cut(a, b):
            k = (min(a, b), max(a, b))
            if k not in new: t = V[a, 1] / (V[a, 1] - V[b, 1]); new[k] = len(W); W.append((V[a] * (1 - t) + V[b] * t) * [1, 0, 1])
            return new[k]
        for t in T:
            y = V[t, 1]
            if not back[t].all() or not (y.min() < 0 < y.max()): F.append(tuple(t)); continue
            F += _halve(t, V[:, 1], cut)
        W, F = np.array(W), np.array(F); on = (W[:, 1] == 0) & (W[:, 0] < .02); left = W[F][..., 1].mean(1) > 0; dup = np.full(len(W), -1); dup[on] = len(W) + np.arange(on.sum()); rb = (W[F][..., 0].max(1) < .02) & ~left; F[rb] = np.where(dup[F[rb]] >= 0, dup[F[rb]], F[rb]); W = np.vstack([W, W[on]]); W[np.flatnonzero(on), 1] = EDGE; W[dup[on], 1] = -EDGE
        s.V, s.T = used(W, F)[:2]; V = s.V; s.edge = {k: np.flatnonzero((abs(V[:, 1] - g * EDGE) < 1e-6) & (V[:, 0] < .02)) for k, g in (("L", 1), ("R", -1))}; s.edge = {k: v[np.argsort(V[v, 2])] for k, v in s.edge.items()}; s.tip = V[s.edge["L"][0]]


def _halve(t, s, cut):
    """値 s の符号が変わる三角を、0 の線で分ける"""
    for r in range(3):
        a, b, c = np.roll(t, -r)
        if s[a] == 0 and s[b] * s[c] < 0: m = cut(b, c); return [(a, b, m), (a, m, c)]
        if s[a] * s[b] < 0 and s[a] * s[c] < 0: m, k = cut(a, b), cut(a, c); return [(a, m, k), (m, b, c), (m, c, k)]
    return [tuple(t)]


def split(V, T, s, near=.0030):
    """値 s（点ごと、m）が 0 の線で面を切る。線に近い点は線へ寄せる → V, T, s"""
    V, s = V.copy(), s.copy(); e = edges(T); x = e[s[e[:, 0]] * s[e[:, 1]] < 0]; best = {}
    for a, b in np.vstack([x, x[:, ::-1]]):
        u = s[a] / (s[a] - s[b]); d = u * np.linalg.norm(V[b] - V[a])
        if d < near and (a not in best or d < best[a][0]): best[a] = (d, V[a] + (V[b] - V[a]) * u)
    for a, (_, q) in best.items(): V[a] = q; s[a] = 0.
    W, S, F, new = list(V), list(s), [], {}
    def cut(a, b):
        k = (min(a, b), max(a, b))
        if k not in new: u = s[a] / (s[a] - s[b]); new[k] = len(W); W.append(V[a] * (1 - u) + V[b] * u); S.append(0.)
        return new[k]
    for t in T: F += _halve(t, s, cut) if s[t].min() < 0 < s[t].max() else [tuple(t)]
    return np.array(W), np.array(F), np.array(S)


def squeeze(b, V, BT):
    """着ている間、肌が布の内側へ収まるように引っ込める量（点, 3）"""
    p, k = Tree(b.V, b.T).near(V)[:2]; m = face_normals(b.V, b.T)[np.asarray(k).ravel()]; h = ((V - p) * m).sum(1); near = (np.linalg.norm(V - p, axis=1) < .014) & (V[:, 2] > .88) & (V[:, 2] < 1.25); need = np.where(near, np.maximum(h + .0024, 0), 0); D = -m * need[:, None]; e = edges(BT); n = np.bincount(e.ravel(), minlength=len(V))
    for _ in range(40):
        z = np.zeros_like(D); [np.add.at(z, e[:, x], D[e[:, 1 - x]]) for x in (0, 1)]; D = .5 * D + .5 * z / np.maximum(n, 1)[:, None]; g = need + (D * m).sum(1); D -= m * np.where(near & (need > 0), np.maximum(g, 0), 0)[:, None]
    return D


def fit(A, B, w=None):
    """点 A を B へ重ねる回転と移動"""
    w = np.ones(len(A)) if w is None else w; w = w / w.sum(); a, c = w @ A, w @ B; U, _, Vt = np.linalg.svd(((A - a) * w[:, None]).T @ (B - c)); R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T; return R, c - R @ a


H_ = [FREE - .5, FREE - .1, FREE + .5, FREE + 1.0, FREE + 1.5, END]


def carry(t):
    """前を持って運ぶ道（左手。右は左右を入れ替える）"""
    c = np.clip(t, H_[0], END); return np.stack([PchipInterpolator(H_, [0, 0, .13, .20, .22, .22])(c), PchipInterpolator(H_, [0, 0, .012, .02, .02, .02])(c), PchipInterpolator(H_, [0, 0, -.005, -.09, -.20, -.21])(c)], 1)


def _outward(Q, X, BT, gap):
    """体へ gap より近い点を、外へ出す量"""
    p, i = Tree(X, BT).near(Q)[:2]; n = face_normals(X, BT)[np.asarray(i).ravel()]; return n * (np.maximum(gap - ((Q - p) * n).sum(1), 0) * (np.linalg.norm(Q - p, axis=1) < .035))[:, None]


def shape(who, parts, c):
    """布と殻に分けた胴着と、開く間の道（コマごと）"""
    b = Bodice(parts[c["part"]]); lim = width(c); V, T, s = split(b.V, b.T, (abs(angle(b.V)) - lim(b.V[:, 2])) * np.pi / 180 * np.linalg.norm(b.V[:, :2] - AXIS, axis=1)); m = np.array([s[t][np.abs(s[t]).argmax()] for t in T]); own = np.where(m < 0, 0, np.where(V[T][..., 1].mean(1) > 0, 1, 2)); P = []
    for k in range(3): X, F, u = used(V, T[own == k]); P.append(SimpleNamespace(V=X, T=F, u=u, rim=s[u] == 0))
    # 境：布の側の縁を 1.6 mm ひいて、殻の縁へ留める
    A = P[0].V; e = edges(P[0].T); nb = np.bincount(e.ravel(), minlength=len(A)); a = np.arctan2(A[:, 1], A[:, 0] - AXIS[0]); A[P[0].rim] += (np.stack([np.sin(a), -np.cos(a), 0 * a], 1) * np.sign(A[:, 1])[:, None])[P[0].rim] * .0016; tack = {}
    for k in (1, 2): i = np.flatnonzero(P[0].rim & (np.sign(A[:, 1]) == (1 if k == 1 else -1))); tack[k] = i, np.array([np.flatnonzero(P[k].u == P[0].u[x])[0] for x in i])
    t = np.arange(0, END + 1e-6, 1 / FPS); sk = who.skin; f, BT = weld(sk.V, sk.T); BV = np.asarray(sk.V, float)[f]; w = (part(sk.W, TORSO) + sum((np.asarray(v, "f8") for n, v in sk.W.items() if n.startswith(("Bust", "Breast"))), 0.))[f]; BT = BT[(w[BT] > .5).all(1)]; D = squeeze(b, BV, BT); X = BV[None] + D[None] * (1 - ss5(OUT[0] + .1, FREE - .45, t))[:, None, None]; lo, hi = b.V[b.edge["L"], 2].min(), b.V[b.edge["L"], 2].max()

    def want(Q, T_):
        """広がる形：背中のすき間の分だけ半径が増える。下から順に緩む"""
        a0 = np.arctan2(Q[:, 1], -(Q[:, 0] - AXIS[0])); R = np.linalg.norm(Q[:, :2] - AXIS, axis=1); u = np.clip((Q[:, 2] - lo) / (hi - lo), 0, 1); o = np.full(len(Q), T_); a = .020 * ss5(OPEN[0] + .8 * u, OPEN[0] + .8 * u + 1.2, o) + .022 * ss5(OUT[0] + .05, FREE - .6, o); g = a / .085; n = np.sign(a0) * (g + abs(a0) * (np.pi - g) / np.pi); R2 = R * np.pi / (np.pi - g) + .0015 * np.minimum(a / .01, 1); return np.c_[AXIS[0] - np.cos(n) * R2 + .25 * np.minimum(a, .054), np.sin(n) * R2, Q[:, 2]]
    K = [np.repeat(p.V[None], len(t), 0) for p in P]; RT = {}; first = int(OPEN[0] * FPS)
    for k in (1, 2):      # 殻：広がる形へいちばん合う回転と移動。体へ入るなら、板のまま外へ出す
        A, tf = P[k].V, np.zeros((len(t), 12))
        for j in range(len(t)):
            R, h = np.eye(3), np.zeros(3)
            if t[j] >= OPEN[0]:
                R, h = fit(A, want(A, t[j])); th = np.radians(24) * ss5(OUT[0] + .3, FREE - .1, t[j:j + 1])[0] * (-1 if k == 1 else 1); Z = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1.]]); m = A[P[k].rim].mean(0) @ R.T + h; R, h = Z @ R, Z @ (h - m) + m; x = float(np.clip((t[j] - OPEN[0]) / .5, 0, 1)); g = .0032 * x + .0012 * (1 - x)
                for _ in range(40):
                    Y = A @ R.T + h; d = _outward(Y, X[j].astype(float), BT, g); m = np.linalg.norm(d, axis=1)
                    if m.max() < 1e-4: break
                    R, h = fit(A, Y + d * 1.3, np.where(m > 1e-5, 1., .03))
            tf[j] = np.r_[R.ravel(), h]
        tf = gaussian_filter1d(tf, 2., 0, mode="nearest"); RT[k] = []
        for j in range(len(t)): u, _, v = np.linalg.svd(tf[j, :9].reshape(3, 3)); RT[k].append((u @ v, tf[j, 9:])); K[k][j] = A @ (u @ v).T + tf[j, 9:]
    # 前の布：殻の縁の動きをなめらかに内へ伝える
    A = P[0].V; n = len(A); hold = {g: np.argsort(np.linalg.norm(A - np.array(c["hold"]) * [1, g, 1], axis=1))[:14] for g in (1, -1)}; pin = np.zeros(n, bool)
    for i, _ in tack.values(): pin[i] = True
    L = (diags(np.bincount(e.ravel(), minlength=n).astype(float)) - coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n))).tocsr(); free, pi = np.flatnonzero(~pin), np.flatnonzero(pin); A2 = (L.T @ L).tocsr(); lu = splu(A2[free][:, free].tocsc()); A2p = A2[free][:, pi]
    for j in range(first, len(t)):
        dp = np.zeros((n, 3))
        for k in (1, 2): i = tack[k][0]; R, h = RT[k][j]; dp[i] = A[i] @ R.T + h - A[i]
        dp[free] = lu.solve(-(A2p @ dp[pi])); d = _outward(A + dp, X[j].astype(float), BT, .0032); m = np.linalg.norm(d, axis=1)
        if m.max() >= 2e-4:
            z = d.copy()
            for _ in range(12): y = np.zeros_like(z); [np.add.at(y, e[:, x], z[e[:, 1 - x]]) for x in (0, 1)]; z = np.where((m > 0)[:, None], d, .3 * z + .7 * y / nb[:, None])
            dp[~pin] += z[~pin] * 1.15
        K[0][j] = A + dp
    return SimpleNamespace(b=b, P=P, tack=tack, K=K, t=t, D=D, BT=BT, X=X, hold=hold, c=c)


NAMES = ("布", "殻左", "殻右")


def _scene(o, K, pull, release):
    tt = o.t[F0:] - o.t[F0]; gr = [Grip("前" + ("左" if g > 0 else "右"), i, tt, K[0][F0:, i] + (carry(o.t[F0:]) * [1, g, 1])[:, None], END, 0.) for g, i in o.hold.items()]
    C = [Cloth(NAMES[0], K[0][F0], o.P[0].T, "胴着の布", .30, .05, gap=.0006, rest=o.P[0].V, grips=gr)] + [Cloth(NAMES[k], K[k][F0], o.P[k].T, "硬い殻", .9, .05, gap=.0006, rest=o.P[k].V, grips=[Grip("開く" + NAMES[k], np.arange(len(o.P[k].V)), tt, K[k][F0:], release / FPS - o.t[F0], pull)]) for k in (1, 2)]
    tk = [(NAMES[0], NAMES[k], np.c_[i, i, i, j, j, j], np.tile([1., 0, 0, 1, 0, 0], (len(i), 1)), 40., np.full(len(i), .0016)) for k, (i, j) in o.tack.items()]; return Scene(C, [Body("体", o.BT, tt, o.X[F0:], .05, .0006)], float(tt[-1]), fps=FPS, floor=0., settle=1 / 60, sub=2, tacks=tk)


def _snap(o, Q):
    """殻を、完全な板へ戻す"""
    out = [Q[0]]
    for k in (1, 2): A = o.P[k].V; q = np.empty_like(Q[k]); [q.__setitem__(j, A @ R.T + h) for j in range(len(q)) for R, h in [fit(A, Q[k][j])]]; out.append(q)
    return out


def off(who, parts, c, run):
    """外す。1回目で、手に持たれた自然な形を求め、2回目はその形へゆっくり移してから放す（式で開いた形のまま放すと、布が 14 mm 跳ぶ）"""
    o = shape(who, parts, c); join = lambda K, Y: _snap(o, [np.concatenate([K[k][:F0], Y[k].astype(float)]) for k in range(3)]); first = join(o.K, run(_scene(o, o.K, 2., REST[0]), "bodice_try")); K = [k.copy() for k in o.K]; cr = carry(o.t) * [1, 0, 1]; al = ss5(HAND[0] / FPS, HAND[1] / FPS, o.t)
    for k in (1, 2):
        A = o.P[k].V
        for j in range(HAND[0], len(o.t)): R, h = fit(A, (K[k][j] + cr[j]) * (1 - al[j]) + first[k][j] * al[j]); K[k][j] = A @ R.T + h
    o.K, o.scene = K, _scene(o, K, 8., REST[1]); o.raw = [y.astype(float) for y in run(o.scene, "bodice_off")]; o.Q = join(K, o.raw); return o


def on(o, run):
    """着る：手に持った状態（外し終わり）から、前から当てて殻を閉じる。閉じ切る 16 コマで、着た形へ渡す"""
    S = o.scene; BX = np.asarray(S.bodies[0].track, float); n = min(len(o.raw[0]), len(BX)); tt = np.arange(n) / FPS; rv = np.arange(n - 1, -1, -1); C = []
    for k, c in enumerate(S.clothes): x = o.Q[k][F0:F0 + n][rv]; C.append(Cloth(c.name, o.raw[k][n - 1], c.T, c.fabric, c.density, c.friction, gap=c.gap, rest=c.rest, grips=[Grip(q.name, q.verts, tt, x[:, q.verts], 1e9, 0.) for q in c.grips] if k == 0 else [Grip("閉じる" + c.name, np.arange(len(c.V)), tt, x, 1e9, 12.)]))
    s = Scene(C, [Body("体", o.BT, tt, BX[:n][rv], .05, .0006)], float(tt[-1]), fps=FPS, floor=0., settle=1 / 60, sub=2, tacks=S.tacks); raw = [y.astype(float)[:n][::-1] for y in run(s, "bodice_on")]; w = 1 - ss5(0, 16 / FPS, np.arange(F0)[::-1] / FPS + 1 / FPS); return _snap(o, [np.concatenate([o.K[k][:F0] + (raw[k][0] - o.K[k][F0 - 1])[None] * w[:, None, None], raw[k]]) for k in range(3)])


def faults(o, Q, frames):
    """体・布どうしの交差 {コマ: 数}"""
    be = edges(o.BT); E = [edges(p.T) for p in o.P]; X = o.X; r = {}
    for f in frames:
        q = [k[f] for k in Q]; x = X[min(f, len(X) - 1)].astype(float); n = sum(crossing(x, o.BT, y, e) + crossing(y, p.T, x, be) for y, p, e in zip(q, o.P, E)) + sum(crossing(q[a], o.P[a].T, q[b], E[b]) for a in range(3) for b in range(3) if a != b) + crossing(q[0], o.P[0].T, q[0], E[0], True)
        if n: r[int(f)] = n
    return r


# ---- 体の動き：両手を背中へ回してひもを緩め、抜き、前へ回って上の縁を持つ ----
def _tables(c, pinch, aim, palm):
    """pinch：結び目をほどき終えた時の、左手のつまむ所。aim・palm：その時の指の向きと手のひら"""
    front = tuple(c["front"]); up = {0: pinch, 2.2: pinch, 2.6: (-.150, .070, .930), 3.4: (-.125, .055, 1.02), 4.0: (-.125, .060, 1.075)}; e = FREE - .1
    return dict(L={**up, 4.45: (-.08, .33, 1.0), 4.95: (.16, .25, 1.10), 5.35: front, e: front}, R={**up, 4.3: (-.165, .030, .905), 4.75: (-.20, .15, .765), 5.1: (-.15, .29, .765), 5.45: (.06, .36, .92), 5.8: front, e: front},
                pole={0: (-1, .35, -.15), .9: (-.8, 1, -.2), 4.1: (-.8, 1, -.3), 4.6: (-.6, 1, -.6), 5.3: (-.2, 1, -.9), END: (-.2, 1, -.9)}, aim={0: aim, 2.35: aim, 2.5: (.15, -1, .1), 4.1: (.15, -1, .1), 4.6: (.3, -.2, -.9), 5.3: (-.25, -1, .15), END: (0, -1, .1)}, palm={0: palm, 2.35: palm, 2.9: (1, .1, 0), 4.1: (1, .1, 0), 4.6: (.5, -.8, 0), 5.3: (-1, .2, -.2), END: (-1, .1, -.2)})


def motion(who, c, pinch, aim, palm):
    """→ D, P, info（FPS ごと、0〜END）"""
    t = np.arange(0, END + 1e-6, 1 / FPS); K = _tables(c, tuple(pinch), aim, palm); m = np.array([1, -1, 1.]); late = t - .45 * ss5(3.9, 4.4, t); both = lambda q: {"L": keys(q, t), "R": keys(q, late) * m}
    p = dict(path={"L": keys(K["L"], t) + carry(t), "R": keys(K["R"], t) * m + carry(t) * m}, grip={"L": np.maximum(bump(t, .9, 1.2, 4.0, 4.3), ss5(5.15, 5.4, t)), "R": np.maximum(bump(t, .9, 1.2, 4.95, 5.2), ss5(5.6, 5.85, t))}, aim={k: unit(v) for k, v in both(K["aim"]).items()}, palm={k: unit(v) for k, v in both(K["palm"]).items()}, pole=both(K["pole"]), hold={k: 0 * t for k in "LR"}, look=-6 * bump(t, .4, 1.2, 4.2, 5.2) + 16 * ss5(5.3, 6.6, t), lean=0 * t)
    G, pel, _, _, info = solve(who.rig, t, who.skin, who.high, plan=p); D, P = who.rig.fk(flat(who, G), pel); return D, P, info
