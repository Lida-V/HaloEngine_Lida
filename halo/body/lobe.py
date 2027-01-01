# Copyright (c) 2026 Lida
"""お尻の下側の丸み。縦の断面ごとに、もものうしろの線 → 折れ目 → いちばん出る所、を引き直す。
折れ目を股のすぐ下にほぼ水平に通し、そこから すぐ丸く立ち上げる。下へすぼんで垂れた形（たるみ）と、股のまわりの内側の引っ込み（へこみ）が無くなる。
outline.json の seat に書く。試験は tests/bodyfit_check.py lobe

  {"seat": {"full": 1, "under": 1.2, "round": 0.6}}
    full    効かせる割合 0〜1
    under   折れ目の、股の底からの深さ cm（0.3〜2.5）
    round   ふくらみの強さ −1〜1（省くと 0）。体型のつまみ「お尻の丸み」の後ろへの丸みを、服を着せる前の体に入れる（横幅は変えない）。ここに書いた形が、つまみ（morph.json の seat）の 0 になる"""
import numpy as np
from scipy.ndimage import gaussian_filter

ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, float) - a) / (b - a), 0, 1))
RISE = 3.1                                                        # 折れ目からの立ち上がりの速さ。大きいほど、下側が丸く張る
LINE = ([1., 2.5, 4., 6., 8., 10., 12.], [.35, .75, .96, 1., .85, .5, .2])      # 折れ目の深さの配り方（まん中からの距離 cm → under への割合）


def validate(q):
    if not isinstance(q, dict) or not q or set(q) - {"full", "under", "round"}: raise ValueError("outline の seat に書けるのは full・under・round です")
    for k, lo, hi, u in (("full", 0, 1, ""), ("under", .3, 2.5, "cm"), ("round", -1, 1, "")):
        v = q.get(k, max(lo, 0))
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi: raise ValueError(f"outline の seat.{k} は {lo}〜{hi}{u} です（今 {v}）")
    return q


def table(b, p, q):
    """後ろの面（左右の位置 × 高さ）と、動かす量 m。測れなければ None"""
    from ..core.geom import Tree
    from .groin import crotch
    r = b.rig; h, k = (r.H[r.i[n]] for n in ("UpperLeg.L", "LowerLeg.L")); s = float(np.linalg.norm(h - k)) / .38; w = abs(float(h[1])) / .085; cr = crotch(p)
    if cr is None: return None
    tree = Tree(p.V, p.T); Y = np.arange(.6, 14.01, .4) * w / 100; Z = cr + np.arange(-9., 11.01, .25) * s / 100; G = np.stack(np.meshgrid(Y, Z, indexing="ij"), -1).reshape(-1, 2); n = len(G)
    def back(sd): d = np.array(tree.ray(np.c_[np.full(n, -.5), sd * G[:, 0], G[:, 1]], np.tile([1., 0, 0], (n, 1)), .9)[0], float) - .5; return np.where(np.isfinite(d) & (d < h[0] + .03 * s), d, np.nan).reshape(len(Y), len(Z))
    X, x = back(1), back(-1); X = np.where(np.isfinite(X) & np.isfinite(x), (X + x) / 2, np.where(np.isfinite(X), X, x)); D = np.zeros_like(X); full, under = float(q.get("full", 1)), float(q.get("under", 1.2)) * s / 100; zf = cr - under * np.interp(Y / w * 100, *LINE); low = (Z > cr - .085 * s) & (Z < cr - .035 * s); hip = Z > cr + .02 * s
    thigh, apex, top = np.full((len(Y), 2), np.nan), np.full(len(Y), np.nan), np.full(len(Y), np.nan)
    for i in range(len(Y)):
        a = low & np.isfinite(X[i])
        if a.sum() > 8: thigh[i] = np.polyfit(Z[a], X[i][a], 1)
        a = np.flatnonzero(hip & np.isfinite(X[i]))
        if len(a) > 8: j = a[X[i][a].argmin()]; apex[i], top[i] = X[i][j], Z[j]
    ok = np.isfinite(apex)
    if ok.sum() < 10: return None
    y = Y / w * 100; apex, top = (np.interp(Y, Y[ok], v[ok]) for v in (apex, top)); good = np.isfinite(thigh[:, 0]) & (y > 2.6); thigh = np.stack([np.interp(Y, Y[good], thigh[good, j]) for j in (0, 1)], 1); top = np.clip(np.polyval(np.polyfit(Y, top, 2), Y), cr + .045 * s, cr + .075 * s); go = ss(.7, 1.9, y) * (1 - ss(8.5, 13., y)) * full
    foot = thigh[:, 0] * zf + thigh[:, 1]; inner = 1 - ss(1.2, 4., y); foot = foot + inner * np.maximum(0, .012 * s)      # 内側は、すき間へ回り込む分だけ浅く
    for i in range(len(Y)):
        t = np.clip((Z - zf[i]) / (top[i] - zf[i]), 0, 1); over = foot[i] + (np.interp(top[i], Z, np.where(np.isfinite(X[i]), X[i], apex[i])) - foot[i]) * (1 - (1 - t) ** RISE); leg = thigh[i, 0] * Z + thigh[i, 1] + inner[i] * .012 * s; want = np.where(Z > zf[i], over, leg); span = ss(cr - .055 * s, cr - .03 * s, Z) * (1 - ss(top[i] - .012 * s, top[i] + .002 * s, Z)); D[i] = np.where(np.isfinite(X[i]), (want - X[i]) * span * go[i], 0)
    return Y, Z, np.where(np.isfinite(X), X, 9.), gaussian_filter(D, (1.5, 1.8)), s


def apply(b, q, bodies):
    from scipy.interpolate import RegularGridInterpolator as Grid
    done = False
    for p in bodies:
        g = table(b, p, q)
        if g is None: continue
        Y, Z, X, D, s = g; V = np.asarray(p.V, float).copy(); i = np.flatnonzero((V[:, 2] > Z[0]) & (V[:, 2] < Z[-1]) & (np.abs(V[:, 1]) < Y[-1]) & (V[:, 0] < .02)); u = np.c_[np.clip(np.abs(V[i, 1]), Y[0], Y[-1]), V[i, 2]]; near = 1 - ss(.006 * s, .045 * s, V[i, 0] - Grid((Y, Z), np.where(X > 8, .05, X))(u)); w = sum((np.asarray(v, float) for n, v in p.W.items() if n in ("Pelvis", "Spine") or n.startswith("UpperLeg")), np.zeros(len(V)))[i]
        V[i, 0] += Grid((Y, Z), D)(u) * near * np.clip(w, 0, 1) * ss(.004 * s, .014 * s, np.abs(V[i, 1])); p.V = V.astype(p.V.dtype); done = True
    if not done: raise ValueError("outline の seat を付けられる肌がありません（腰まわりの肌が服に隠れて外されています）")


def swell(b, amount, bodies):
    """後ろへのふくらみだけを足す・減らす。後ろの形は体型のつまみ「お尻の丸み」と同じ（横幅は変えない。体の線は絵に合わせてあるため）。陰影の向きは outline がまとめて作り直す"""
    from .morph import Work, _round
    k = Work(b); F = _round(k.body, np.sign(amount)); f = lambda X, w: F(X) * abs(float(amount))
    for p in bodies:
        d = k.ride(f, p)
        if d is not None: p.V = (np.asarray(p.V, float) + d).astype(p.V.dtype)
