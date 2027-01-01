# Copyright (c) 2026 Lida
"""脚を横へ開いた姿の、内ももの線。立ち姿の形は変えない。
標準の補正（Pose.hip_out45）は、内ももの肌を股の側へ引き戻しすぎて、下へ垂れてふくらむ。人では、恥骨から ももの内側へ走る筋が張って、股から ひざへほぼまっすぐになる。
体の比率まで済んだ人物へ、別の段で当てる。肌に沿う服（follow）も同じだけ動かす。outline.json の straddle に書く。試験は tests/crease_check.py

  {"straddle": {"hollow": 5, "reach": 0.8}}
    hollow  まっすぐな線から、へこませる量 mm（0〜20）
    reach   線を張る範囲。股から ひざまでの割合（0.3〜0.8）。短いと、ももの太い体では範囲の終わりで面がくしゃっと折れる"""
import copy
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from .groin import ss

SET = {"hollow": (5., 0., 20.), "reach": (.8, .3, .8)}      # 標準・下限・上限
KEY = "Pose.hip_out45."


def validate(q):
    if not isinstance(q, dict) or set(q) - set(SET): raise ValueError("outline の straddle に書けるのは hollow・reach です")
    for k, (_, a, b) in SET.items():
        v = q.get(k, a)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not a <= v <= b: raise ValueError(f"outline の straddle.{k} は {a:g}〜{b:g} です（今 {v}）")
    return q


def opened(b, parts, side):
    """片脚を真横へ 45 度開いた形。戻り値は {部品名: (点の位置, 休止からの 3x3)}"""
    from ..bends.skin import keys_at
    from ..quality.pose import Pose, Skin, rot, world
    g = 1 if side == "L" else -1; p = Pose("", 45, {f"UpperLeg.{side}": rot(np.array([1., 0, 0]), 45 * g)}); D, _ = b.rig.fk(world(b.rig, p.local), np.zeros((1, 3))); p.fix = keys_at(b, D); S = Skin(parts, b.rig); M, P = S.solve(p); out = {}
    for n, c in parts.items():
        m, t = np.zeros((len(c.V), 3, 3)), np.zeros(len(c.V))
        for k, w in c.W.items(): w = np.asarray(w, float); m += w[:, None, None] * D[b.rig.i[k], 0]; t += w
        out[n] = np.asarray(S.move(c, M, P, p.all), float), m / np.maximum(t, 1e-9)[:, None, None]
    return out


def solve(b, parts, side, q, s, ease=6):
    """補正へ足す量（休止の向き、m）。長さは、太ももの骨が 38cm の体に直した cm で考える"""
    g = np.array([1, 1. if side == "L" else -1., 1]); u_ = 100 / s; X = opened(b, parts, side); f = parts[b.face.name]; hz = [float(b.rig.H[b.rig.i[n]][2]) * u_ for n in ("UpperLeg.L", "LowerLeg.L")]; x0 = round((float(b.rig.H[b.rig.i["UpperLeg.L"]][0]) * u_ - 12) * 2) / 2; V, R = X[f.name][0] * u_ * g, np.asarray(f.V, float) * u_ * g
    # 股の底（c）と、ひざの内側（k）を結ぶ線。n は線から外（下）への向き
    low = R[(np.abs(R[:, 1]) < .3) & (R[:, 0] > x0 + 9) & (np.abs(R[:, 2] - hz[0] + 5.7) < 3), 2]
    if not len(low): return None
    i = (np.abs(R[:, 1]) < .3) & (np.abs(R[:, 2] - low.min() - .35) < .5) & (R[:, 0] > x0 + 9); K = (np.abs(R[:, 2] - hz[1] - .6) < 1) & (R[:, 1] > 0) & (R[:, 1] < 20)
    if not i.any() or not K.any(): return None
    c, k = V[i][:, 1:].mean(0), V[K][R[K][:, 1].argmin()][1:]; ln = np.linalg.norm(k - c); u = (k - c) / ln; n = np.array([u[1], -u[0]]); n = n if n[0] < 0 else -n
    m = (R[:, 1] > -.2) & (R[:, 1] < 20) & (R[:, 2] > hz[1] - 3.4) & (R[:, 2] < hz[0] + 4.5); T = f.T[m[f.T].all(1)]; P = np.concatenate([np.einsum("tij,i->tj", V[T], np.array(w)) for w in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (.5, .5, 0), (0, .5, .5), (.5, 0, .5), (1 / 3, 1 / 3, 1 / 3))])
    # 線に沿う位置 × 前後（股の関節から 後ろ12cm〜前9cm）の升目で、いちばん外の面を測り、張った線より外へ出ている量を求める
    ts, xs = np.arange(0, q["reach"] + .1, .02), np.arange(x0, x0 + 21.1, .75); G = np.full((len(ts), len(xs)), -np.inf); a, x, h = (P[:, 1:] - c) @ u / ln, P[:, 0], (P[:, 1:] - c) @ n; i, j = np.round(a / .02).astype(int), np.round((x - x0) / .75).astype(int); o = (i >= 0) & (i < len(ts)) & (j >= 0) & (j < len(xs)); np.maximum.at(G, (i[o], j[o]), h[o]); e, d, hollow = int(round(q["reach"] / .02)), np.zeros_like(G), q["hollow"] / 10
    for j in range(len(xs)):
        ok = np.isfinite(G[:, j])
        if ok[:e + 1].sum() < e * .7: continue
        y = np.interp(ts, ts[ok], G[ok, j]); t = np.clip(ts / q["reach"], 0, 1); d[:, j] = np.maximum(y - (y[0] * (1 - t) + y[e] * t - hollow * 4 * t * (1 - t)), 0) * (ts < q["reach"])
    d = gaussian_filter(d, 1.2, mode="nearest"); G = np.where(np.isfinite(G), G, -20); out = {}
    for nm, p in parts.items():
        Y, M = X[nm]; Y = Y * u_ * g; r = np.asarray(p.V, float) * u_ * g; a, x, h = (Y[:, 1:] - c) @ u / ln, Y[:, 0], (Y[:, 1:] - c) @ n; at = [np.clip(a, 0, q["reach"] + .08) / .02, np.clip(x - x0, 0, 21) / .75]; v, top = (map_coordinates(y, at, order=1, mode="nearest") for y in (d, G))
        mv = np.zeros_like(Y); mv[:, 1:] = -n * (v * ss(-6.5, -.5, h - top) * ss(-.01, .03, a) * ss(-.4, .6, r[:, 1]) * (r[:, 2] < hz[0] + 2.5))[:, None]      # 面から 6.5cm 奥へ、なだらかに弱める
        z = p.weld if p.weld is not None else np.arange(len(Y)); N = z.max() + 1; E = np.unique(np.sort(np.concatenate([z[p.T[:, [0, 1]]], z[p.T[:, [1, 2]]], z[p.T[:, [2, 0]]]]), 1), axis=0); A = coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), (N, N)).tocsr(); A = A + A.T; dg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)[:, None]; w = np.stack([np.bincount(z, mv[:, k], N) for k in range(3)], 1) / np.maximum(np.bincount(z, minlength=N), 1)[:, None]
        for _ in range(ease): w += .5 * ((A @ w) / dg - w)
        out[nm] = np.einsum("vij,vj->vi", np.linalg.inv(M), w[z] * g / u_)
    return out


def mirrored(p, d):
    """左の脚の動きを右の脚へ写した物。左右で形の違う部品は None。左右を別々に解くと、升目の丸めで 1mm ほどずれる"""
    V = np.asarray(p.V, float); h, i = cKDTree(V).query(V * [1, -1, 1], k=min(4, len(V))); go = np.abs(d).max(1) > 1e-6
    if go.any() and h[np.isin(i[:, 0], np.flatnonzero(go)), 0].max(initial=0) > .003: return None
    w = 1 / (h + 1e-6) ** 2; return np.einsum("ij,ijk->ik", w / w.sum(1, keepdims=True), d[i]) * [1, -1, 1]


def apply(b, q):
    """人物 b（体の比率まで済んだ物）へ当てる。戻り値は動かした部品の名前"""
    from . import legline
    validate(q); q = {k: float(q.get(k, a)) for k, (a, *_) in SET.items()}; f = b.face
    if KEY + "L" not in f.keys or KEY + "R" not in f.keys: return []
    skin = copy.copy(f); skin.T = np.asarray(getattr(b, "skin_T", f.T)); parts = {f.name: skin, **{n: p for n, p in b.parts.items() if p is not f and len(p.V) and p.W and KEY + "L" in p.keys and np.abs(p.keys[KEY + "L"]).max() > 1e-6}}; r = b.rig; s = float(np.linalg.norm(r.H[r.i["UpperLeg.L"]] - r.H[r.i["LowerLeg.L"]])) / .38
    L = solve(b, parts, "L", q, s)
    if L is None: return []
    R, alone = {n: mirrored(parts[n], d) for n, d in L.items()}, None
    for n, d in R.items():
        if d is None: alone = alone or solve(b, parts, "R", q, s); R[n] = alone[n]
    done = []
    for n in parts:
        if max(np.abs(L[n]).max(), np.abs(R[n]).max()) < 1e-6: continue
        p = b.parts[n]; p.keys = dict(p.keys); done.append(n)
        for side, d in (("L", L[n]), ("R", R[n])): p.keys[KEY + side] = (np.asarray(p.keys.get(KEY + side, 0.), float) + d).astype(np.float32)
    legline.shade(b, dict(on=[n for n in done if n != f.name]), {}); r.__dict__.pop("_single_pose", None); return done
