# Copyright (c) 2026 Lida
"""体の肌の曲げ崩れを直す操作。どちらも、崩れる姿勢で曲げた形の上で点を動かし、休止の形へ戻した差を、その姿勢の補正のキーへ足す。

slide  曲げた面の上だけで点を滑らせ、伸びを隣へ分ける。その姿勢では面が動かないので、輪郭も、上に着た服とのすき間も変わらない（途中の角度では mm 単位で動く）
relax  折れて重なった所を、曲げた形でなだらかにする。面が mm 単位で動くので、上の服も同じだけ動かす（mend.carry）
書き方：{"op": "slide", "part": 肌, "turn": {骨: [x, y, z]}, "key": "Pose.…", "at", "r", "soft", "times", "most"}。turn は親から見た回転（回転ベクトル、度）、most は残してよい伸びの倍率"""
import math

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

from ..core.geom import unit
from .cause import touch

MOST = 2.1       # slide で、これより伸びた辺だけを縮める（もとの長さの倍率）。小さくすると大きく滑り、途中の角度で輪郭が動く（1.7 で最大5.5 mm、2.1 で2.5 mm）【仮】


def turns(pose):
    """姿勢 → {骨: 回転ベクトル（度）}"""
    out = {}
    for k, R in pose.local.items():
        c = float(np.clip((np.trace(R) - 1) / 2, -1, 1)); a = math.acos(c); v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]); n = np.linalg.norm(v)
        if a > 1e-6: out[k] = np.round((v / n if n > 1e-9 else np.array([1., 0, 0])) * math.degrees(a), 4).tolist()
    return out


_nets = []


def _net(p, g):
    """立ち姿のつながり → (まとめごとの最初の点, 位置, 三角, 辺, 辺の長さ, 動かしてよい点)。形も面も同じ部品なら使い回す"""
    for V, T, x in _nets:
        if V is p.V and T is p.T: return x
    first = np.unique(g, return_index=True)[1]; P, T = p.V[first], g[p.T]; E = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1); E = np.unique(E, axis=0); E = E[E[:, 0] != E[:, 1]]; x = first, P, T, E, np.maximum(np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1), 1e-6), _free(T, len(P)); _nets.append((p.V, p.T, x)); del _nets[:-6]; return x


def _skin(p, rig, memo):
    """apply 中は重みの並びと配列が同じ間だけ表を共有する。"""
    from ..quality.pose import Skin
    if memo is None: return Skin({p.name: p}, rig)
    rows = tuple(p.W.items())
    e = memo.skins.get(id(p))
    if (e is None or e[0] is not p or e[1] is not rig or len(rows) != len(e[2])
            or any(k != j or a is not b for (k, a), (j, b) in zip(rows, e[2]))):
        e = memo.skins[id(p)] = (p, rig, rows, Skin({p.name: p}, rig))
    return e[3]


class Bent:
    """部品 p を、turn の姿勢で曲げた形。点は縫い目のまとめごと"""
    def __init__(s, b, p, turn, g, memo=None):
        from ..quality.pose import Pose, rot, world
        local = {k: rot(np.asarray(v) / max(np.linalg.norm(v), 1e-12), float(np.linalg.norm(v))) for k, v in turn.items() if k in b.rig.i}; s.p, s.g = p, g; pose = Pose("直し", 0, local)
        D, P = b.rig.fk(world(b.rig, local), np.zeros((1, 3)))
        pose.fix = keys_at(b, D)
        skin = _skin(p, b.rig, memo)
        D, P = D[:, 0], P[:, 0]
        s.keys = pose.all
        s.X = skin.move(p, D, P, s.keys)
        I, W = skin.A[p.name]
        s.A = np.einsum("bn,bij->nij", W, D[I])
        s.first, s.P, s.T, s.E, s.l0, s.free = _net(p, g) if memo is None else memo.once("net", (p.V, p.T, g), lambda: _net(p, g)); s.Y = s.X[s.first]

    def near(s, w):
        """効きのある所と、そのとなりだけの小さな網目 → (網目, 効き, 元の番号)"""
        u, T = np.unique(s.T[(w[s.T] > .02).any(1)], return_inverse=True); at = np.full(len(s.Y), -1); at[u] = np.arange(len(u)); k = (at[s.E] >= 0).all(1); o = object.__new__(Bent); o.Y, o.P, o.T, o.E, o.l0, o.free = s.Y[u], s.P[u], T.reshape(-1, 3), at[s.E[k]], s.l0[k], s.free[u]; return o, w[u], u

    def back(s, Y):
        """曲げた形での動き → 休止の形の差（点ごと）"""
        d = (Y - s.Y)[s.g]; out = np.zeros(d.shape); i = np.flatnonzero((d != 0).any(1))      # 動いていない点の差は 0
        if len(i): out[i] = np.linalg.solve(s.A[i], d[i][:, :, None])[:, :, 0]
        return out


def _free(T, n):
    """動かしてよい点。面の無い点と、面の縁（服の下を外した境目など）は動かさない"""
    E = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1); u, c = np.unique(E[:, 0].astype(np.int64) * n + E[:, 1], return_counts=True); free = np.zeros(n, bool); free[T.ravel()] = True; rim = u[c == 1]; free[np.r_[rim // n, rim % n]] = False; return free


def keys_at(b, D):
    from .. import move
    from .joint import amounts
    w = {k: float(np.ravel(v)[0]) for k, v in amounts(b, D).items()}
    for k, v in move.knee_keys(move.knee_angles(b.rig, D)).items():
        if k in b.face.keys: w.setdefault(k, float(np.ravel(v)[0]))
    return w


def _solve(s, on, c, hold):
    """範囲の中の点だけの連立方程式を用意する → 解く関数(引っぱり (辺,3), 行き先 (点,3))"""
    m = len(s.Y); at = np.full(m, -1); at[on] = np.arange(len(on)); k = (at[s.E] >= 0).any(1); E, c = s.E[k], c[k]; i, j = at[E[:, 0]], at[E[:, 1]]; n = len(on); both = (i >= 0) & (j >= 0); d = np.bincount(i[i >= 0], c[i >= 0], n) + np.bincount(j[j >= 0], c[j >= 0], n)
    M = splu((diags(d + hold) - coo_matrix((np.r_[c[both], c[both]], (np.r_[i[both], j[both]], np.r_[j[both], i[both]])), (n, n))).tocsc())
    def go(pull, Y, goal):
        b = goal * hold[:, None]; q = pull[k] * c[:, None]
        np.add.at(b, i[i >= 0], (q + np.where(j >= 0, 0, 1)[:, None] * Y[E[:, 1]] * c[:, None])[i >= 0]); np.add.at(b, j[j >= 0], (-q + np.where(i >= 0, 0, 1)[:, None] * Y[E[:, 0]] * c[:, None])[j >= 0]); return M.solve(b)
    return go


def closest(P, A, B, C):
    """点 P から三角 ABC へのいちばん近い点（どれも (…,3)）"""
    ab, ac = B - A, C - A; n = np.cross(ab, ac); q = np.maximum((n * n).sum(-1), 1e-24); ap = P - A; v = (np.cross(ap, ac) * n).sum(-1) / q; w = (np.cross(ab, ap) * n).sum(-1) / q; inside = (v >= 0) & (w >= 0) & (v + w <= 1); best = A + v[..., None] * ab + w[..., None] * ac; far = np.where(inside, ((P - best) ** 2).sum(-1), np.inf)
    for a, b in ((A, B), (B, C), (C, A)):
        d = b - a; t = np.clip(((P - a) * d).sum(-1) / np.maximum((d * d).sum(-1), 1e-24), 0, 1); y = a + t[..., None] * d; e = ((P - y) ** 2).sum(-1); k = ~inside & (e < far); best = np.where(k[..., None], y, best); far = np.where(k, e, far)
    return best, far


class Walk:
    """曲げた面の上を、となりの面づたいにだけ動く。もも同士のように面が向かい合っていても、反対側へ飛ばない"""
    def __init__(s, Y, T, on):
        near = np.zeros(len(Y), bool); near[on] = True; s.Y, s.F = Y, T[near[T].any(1)]; F = s.F; v, f = F.ravel(), np.repeat(np.arange(len(F)), 3); o = np.argsort(v, kind="stable"); v, f = v[o], f[o]; start = np.searchsorted(v, np.arange(len(Y) + 1)); n = np.diff(start); m = int(n.max()); at = np.full((len(Y), m), -1); k = np.arange(m)
        ok = k[None] < n[:, None]; at[ok] = f; s.home = at[on, 0]; w = at[F].reshape(len(F), -1); w = np.sort(np.where(w < 0, np.arange(len(F))[:, None], w), 1); w[:, 1:] = np.where(w[:, 1:] == w[:, :-1], -1, w[:, 1:]); width = int((w >= 0).sum(1).max()); s.ring = np.sort(-w, 1)[:, :width] * -1; s.ring = np.where(s.ring < 0, np.arange(len(F))[:, None], s.ring); s.at = s.home.copy()

    def to(s, who, Z, steps=3):
        """who 番目の点の行き先 Z を、今いる面のとなりへ steps 回まで移りながら、面の上へ下ろす"""
        out = np.array(Z); left = np.arange(len(who))
        for _ in range(steps):
            c = s.ring[s.at[who[left]]]; q = s.Y[s.F[c]]; y, d = closest(Z[left][:, None], q[:, :, 0], q[:, :, 1], q[:, :, 2]); k = d.argmin(1); i = np.arange(len(k)); new = c[i, k]; out[left] = y[i, k]; go = new != s.at[who[left]]; s.at[who[left]] = new; left = left[go]
            if not len(left): break
        return out


def creases(Y, T, deg=50.):
    """曲げた形で、面が deg 度より折れている辺の点。ここを点がまたぐと、折れ目の角が切れて重なる"""
    E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); f = np.tile(np.arange(len(T)), 3); E = np.sort(E, 1); c = E[:, 0].astype(np.int64) * len(Y) + E[:, 1]; o = np.argsort(c, kind="stable"); c, f, E = c[o], f[o], E[o]; k = np.flatnonzero(c[1:] == c[:-1]); n = _faces(Y, T); sharp = (n[f[k]] * n[f[k + 1]]).sum(1) < math.cos(math.radians(deg)); out = np.zeros(len(Y), bool); out[E[k[sharp]].ravel()] = True; return out


def slide(s, w, times=12, most=MOST):
    """曲げた面の上で点を滑らせ、most 倍より伸びた辺を縮める → 新しい点"""
    on = np.flatnonzero((w > .02) & s.free & ~creases(s.Y, s.T))
    if not len(on): return s.Y
    c = 1 / s.l0; mean = np.bincount(s.E.ravel(), np.repeat(c, 2), len(s.Y))[on]; hold = mean * (.02 + .5 * (1 / w[on] - 1)); go = _solve(s, on, c, hold); walk = Walk(s.Y, s.T, on); Y = s.Y.copy(); fn = _faces(s.Y, walk.F); up = np.zeros_like(Y); [np.add.at(up, walk.F[:, k], fn) for k in range(3)]
    size = np.bincount(s.E.ravel(), np.repeat(np.linalg.norm(s.Y[s.E[:, 0]] - s.Y[s.E[:, 1]], axis=1), 2), len(s.Y)) / np.maximum(np.bincount(s.E.ravel(), minlength=len(s.Y)), 1)
    was_bad = (fn * unit(up[walk.F].sum(1))).sum(1) < .1
    for _ in range(int(times)):
        d = Y[s.E[:, 0]] - Y[s.E[:, 1]]; l = np.maximum(np.linalg.norm(d, axis=1), 1e-9); goal = np.minimum(l, most * s.l0); m = go(d / l[:, None] * goal[:, None], Y, Y[on]) - Y[on]; m *= np.minimum(1, .6 * size[on] / np.maximum(np.linalg.norm(m, axis=1), 1e-9))[:, None]; keep, was = Y[on], walk.at.copy(); who = np.flatnonzero(np.linalg.norm(m, axis=1) > 2e-5)
        if not len(who): break
        Y[on[who]] = walk.to(who, Y[on[who]] + m[who])
        for _ in range(4):      # 滑った先の面から見て裏返る所だけ、この回の動きをやめる
            up[on] = fn[walk.at]; bad = (_faces(Y, walk.F) * unit(up[walk.F].sum(1))).sum(1) < .1; bad &= ~was_bad
            if not bad.any(): break
            v = np.zeros(len(Y), bool); v[walk.F[bad]] = True; k = v[on]; Y[on[k]] = keep[k]; walk.at[k] = was[k]
    return Y


def relax(s, w, times=10):
    """曲げた形で、折れて重なった所をならす → 新しい点"""
    on = np.flatnonzero((w > .02) & s.free)
    if not len(on): return s.Y
    c = 1 / s.l0; mean = np.bincount(s.E.ravel(), np.repeat(c, 2), len(s.Y))[on]; Y = s.Y.copy(); Y[on] = _solve(s, on, c, mean * 2 / (int(times) * w[on]))(np.zeros((len(s.E), 3)), Y, Y[on]); return Y


def _faces(Y, T): return unit(np.cross(Y[T[:, 1]] - Y[T[:, 0]], Y[T[:, 2]] - Y[T[:, 0]]))


def bend(b, p, q, w, g, memo=None):
    """操作 q を肌 p へ当てる。w は点ごとの効き、memo は mend.apply の間だけの控え"""
    s = Bent(b, p, q["turn"], g, memo); k = q["key"]; a = s.keys.get(k, 0.)
    if a < .2: return      # この体では、その姿勢でこの補正が効いていない
    u = w[s.first]; o, v, at = s.near(u)
    if not len(at): return
    Y = s.Y.copy(); Y[at] = slide(o, v, q.get("times", 12), q.get("most", MOST)) if q["op"] == "slide" else relax(o, v, q.get("times", 10)); D = s.back(Y) / a; i = np.flatnonzero(np.abs(D).max(1) > 1e-7)
    if not len(i): return
    x = np.array(p.keys.get(k, np.zeros((len(p.V), 3))), float); x[i] += D[i]; p.keys = {**p.keys, k: x}; t = (getattr(p, "nkeys", None) or {}).get(k)
    if t is None or q["op"] != "slide": return
    full = np.zeros((len(p.V), 3)); full[t[0]] = t[1]; v, m, _, _ = touch(s.Y, s.T, Y[g[i]]); full[i] = np.einsum("nkj,nk->nj", full[s.first][v], m); j = np.flatnonzero(np.abs(full).max(1) > 1e-6); p.nkeys = {**p.nkeys, k: (j, full[j])}      # 陰影の向きの直しも、滑った先の物を使う
