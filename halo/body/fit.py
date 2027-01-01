# Copyright (c) 2026 Lida
"""よその素体に、ひじ・肩・指の中の関節の姿勢の補正を作る。使うのは 骨・重み・形 だけ（点の並び・部位名・寸法表は要らない）。

    python -m halo.body elyse              # 作って assets/base/elyse/pose.npz に保存。素体の網目か重みを変えたら、もう一度

    keys = body.fit(Base("elyse"))         # {部品名: {"Pose.elbow90.L": 差 (点,3), …}}。保存はしない
    save_pose("elyse", keys)               # halo.core.base

条件：T字・手のひらが下・正面 +X。骨の名前は UpperArm / Forearm / Index1〜3 など（.L .R）。体型を変える前の素体で作る（変形はキーにも掛かる）"""
import copy
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import numpy as np
from scipy.sparse import coo_matrix, diags
from ..core.geom import *
from . import fix


MID = ("Index2", "Middle2", "Ring2", "Little2")
DIGIT = tuple(f"{f}{q}" for f in ("Thumb", "Index", "Middle", "Ring", "Little") for q in (2, 3))
GROUPS = {"elbow": ("elbow",), "finger": tuple(f"{b}_" for b in MID), "digit": tuple(f"{b}_" for b in DIGIT), "shoulder": ("arm_up", "arm_fwd", "arm_back")}   # 腕を下げる補正は入れない：重みだけで断面が9割残り、入れると脇に平らな棚が出る
SPAN = {"Forearm": (-.25, .25), "UpperArm": (.25, .45), **{b: (-.25, .25) for b in DIGIT}}   # 太さを測る範囲（関節から、骨の長さの何倍）


POWER = {f"{b}_": .9 for b in MID}   # 効かせる強さ。指は1.0だと90度の伸びが基準1.6を超える


class Solver(fix.Solver):
    """左だけ解く。網目は三角。太さ・胸の壁・辺の硬さを、寸法表でなく形から決める"""
    knuckle = .05

    def __init__(s, V, T, W, rig):
        s.rig, s.W, s.T, s.r = rig, W, T, {}; E = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0); s.E = E; s.s = SimpleNamespace(V=V, H=float(np.ptp(V[:, 2])), section=s.wall); s.X = s.struts()

    def struts(s):
        """各点から内側へ進んで当たる反対側の面の、いちばん近い点"""
        V, T = s.s.V, s.T; N = normals(V, T); d, t = Tree(V, T).ray(V - N * 2e-4, -N); i = np.flatnonzero(np.isfinite(d) & (t >= 0) & (d < .25)); q = V[i] - N[i] * (2e-4 + d[i])[:, None]; c = T[t[i]]; return np.stack([i, c[np.arange(len(i)), np.linalg.norm(V[c] - q[:, None], axis=2).argmin(1)]], 1)

    def edge(s, E):
        """短い辺ほど硬く。粗密のある網目で、細かい所だけ伸びるのを防ぐ。強さは解く範囲の中央の辺を1とする"""
        L = np.maximum(np.linalg.norm(s.s.V[E[:, 0]] - s.s.V[E[:, 1]], axis=1), 1e-5); return np.clip(np.median(L) / L, .3, 4.)

    def weight(s, bone):
        """骨の重み。ねじれ・半分曲がる補助の骨の分も足す"""
        return s.W[:, [k for k, n in enumerate(s.rig.names) if n == f"{bone}.L" or (n.endswith(".L") and n.startswith((bone + "Twist", bone + "Bend")))]].sum(1)

    def radius(s, bone):
        """関節の太さの半分（骨の軸からの距離の中央値）"""
        if bone not in s.r:
            r = s.rig; i = r.i[f"{bone}.L"]; J, a = r.H[i], r.T[i] - r.H[i]; L = np.linalg.norm(a); a = a / L; q = s.s.V - J; z = q @ a / L; lo, hi = SPAN[bone]; w = s.weight(bone)
            if lo < 0: w = w + s.weight(r.names[r.p[i]][:-2]) + (s.W[:, r.i["ElbowBend.L"]] if "ElbowBend.L" in r.i else 0)
            m = (w > .7) & (z > lo) & (z < hi) & (np.linalg.norm(q, axis=1) < L)
            if m.sum() < 6: raise ValueError(f"{bone} のまわりの点が足りず、太さを測れません（重みと骨の位置を確かめてください）")
            s.r[bone] = float(np.median(np.linalg.norm(q[m] - np.outer(q[m] @ a, a), axis=1)))
        return s.r[bone]

    def wall(s, t):
        """脇の下の、胸の横の壁の位置"""
        J, V, H = s.rig.H[s.rig.i["UpperArm.L"]], s.s.V, s.s.H; m = (s.W[:, [k for k, n in enumerate(s.rig.names) if n in ("UpperChest", "Chest", "Spine")]].sum(1) > .5) & (np.abs(V[:, 2] - J[2] + .05 * H) < .012 * H); return [float(np.quantile(V[m, 1], .97)) if m.any() else J[1] * .8]


def mirror(V, T, W, rig):
    """左右を入れ替えた同じ問題。右側は、これを左として解く"""
    m = np.array([1, -1, 1.]); sw = {".L": ".R", ".R": ".L"}; k = [rig.i[n[:-2] + sw[n[-2:]] if n[-2:] in sw else n] for n in rig.names]; r = copy.copy(rig); r.H, r.T = rig.H[k] * m, rig.T[k] * m; return V * m, T[:, ::-1], W[:, k], r


def merged(p, rig):
    """切れ目の点をまとめた 点・三角・重み と、元の点からの番号"""
    g = weld(p.V, 1e-5); n = np.bincount(g); av = lambda a: np.stack([np.bincount(g, x, len(n)) / n for x in a.T], 1); T = g[p.T]; T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 2] != T[:, 0])]; return av(p.V), T, av(np.stack([p.W.get(b, np.zeros(len(p.V))) for b in rig.names], 1)), g


def ready(rig, bones):
    for n in (f"{b}.{k}" for b in bones for k in "LR"):
        if n not in rig.i: raise ValueError(f"骨 {n} がありません")
    for n, d in ((f"{b}.{k}", y) for b in ("UpperArm", "Forearm") for k, y in (("L", 1), ("R", -1))):
        if n not in rig.i: raise ValueError(f"骨 {n} がありません")
        a = unit(rig.T[rig.i[n]] - rig.H[rig.i[n]])
        if a[1] * d < .94: raise ValueError(f"{n} が真横を向いていません（T字の休止の形が要ります）")


def fit(base, groups=("elbow", "shoulder"), reach=.006, power=None):
    """{部品名: {"Pose.…": 差 (点,3)}}。base は変えない。groups は GROUPS から選ぶ（"finger" は4本の指の中の関節、"digit" は親指も入れた中と先の関節。どちらも既定では入れない。骨と重みが整った手だけに使う：body/hand_repair.py）。power: 効かせる強さ（既定は POWER）。肌に重なる部品（reach 以内）にも、いちばん近い肌の動きを写す。
    爪のような3cm未満の小さい塊は、形が崩れないよう塊ごとに同じだけ動かす"""
    f = base.face; V, T, W, g = merged(f, base.rig); use = {a for k in groups for a in GROUPS[k]}; P = {n: p for n, p in fix.poses().items() if p["group"] in use}; K = {}; ready(base.rig, {p["bone"] for p in P.values()})
    for sd, q in (("L", (V, T, W, base.rig)), ("R", mirror(V, T, W, base.rig))):
        S = Solver(*q); [S.radius(p["bone"]) for p in P.values()]
        with ThreadPoolExecutor(8) as ex: R = list(ex.map(S, P.values()))
        for n, d in zip(P, R):
            if d is None or not np.isfinite(d).all(): raise ValueError(f"{n}.{sd} が解けません")
            K[f"{fix.PREFIX}{n}.{sd}"] = d * (POWER.get(P[n]["group"], 1) if power is None else power) * ([1, 1, 1] if sd == "L" else [1, -1, 1])
    out = {f.name: {k: d[g] for k, d in K.items()}}; tree = Tree(V, T)
    for n, p in base.parts.items():
        if n == f.name: continue
        X, t = tree.near(p.V); near = 1 - ss(reach * .5, reach, np.linalg.norm(X - p.V, axis=1))
        if not near.any(): continue
        h = weld(p.V, 1e-5); lb = components(h.max() + 1, h[p.T])[h]; c = np.bincount(lb); mean = lambda x: np.stack([np.bincount(lb, a) / np.maximum(c, 1) for a in x.T], 1)
        far = np.zeros(len(c)); np.maximum.at(far, lb, np.linalg.norm(p.V - mean(p.V)[lb], axis=1)); small = far[lb] < .015; best = np.zeros(len(c)); np.maximum.at(best, lb, near); near = np.where(small, best[lb], near)
        A, B, C = (V[T[t, i]] for i in range(3)); w = np.stack([np.linalg.norm(np.cross(b - X, c - X), axis=1) for b, c in ((B, C), (C, A), (A, B))], 1) + 1e-15; w /= w.sum(1, keepdims=True)
        o = {k: (d[T[t]] * w[..., None]).sum(1) for k, d in K.items()}; o = {k: np.where(small[:, None], mean(d)[lb], d) * near[:, None] for k, d in o.items()}; o = {k: d for k, d in o.items() if np.abs(d).max() > 1e-6}
        if o: out[n] = o
    return out


def main(names):
    from ..core.base import Base, save_pose
    for n in names:
        k = fit(Base(n)); f = save_pose(n, k); print(n, "→", f, {p: f"{len(v)}個 最大 {max(np.linalg.norm(d, axis=1).max() for d in v.values()) * 1e3:.0f}mm" for p, v in k.items()})
