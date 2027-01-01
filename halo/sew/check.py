# Copyright (c) 2026 Lida
"""布の確認。見た目の良し悪しは決めない。形として壊れている所だけを数える（python -m halo sew <作品> --check）。

突き抜け  over に書いた内側の物が、この布より外へ出ている点の数と、最大の深さ mm
重なり    同じ布の中で、隣のひだと交わっている所の数
裏返り    隣の面と向きが150度以上違う面の数    つぶれ  面積がほぼ0の面の数
広いひだ  幅が、その布のひだの真ん中の値の3倍を超える物（絵の読み違いで起きる）"""
import numpy as np
from ..core.geom import Tree, unit


def through(p, against, names):
    """(突き抜けた点の割合, 最大 mm)。表の面の点と、面の真ん中で調べる"""
    from ..poly import _of
    n, m = p.grid; P = p.V[:n * m].reshape(n, m, 3); N = p.cloth["N"]; mid = lambda A: (A[1:, 1:] + A[:-1, 1:] + A[1:, :-1] + A[:-1, :-1]) / 4; X, D = np.r_[P.reshape(-1, 3), mid(P).reshape(-1, 3)], unit(np.r_[N.reshape(-1, 3), mid(N).reshape(-1, 3)]); far = min(.05, p.cloth.get("far", .05)); h = Tree(*_of(against, list(names))).ray(X + D * far, -D, far)[0]; e = np.where(np.isfinite(h), far - h, 0); e = np.where(e < far * .95, e, 0); return float((e > .001).mean()), float(e.max() * 1000)


def tangle(p):
    """同じ段の中で、布の断面の線が自分と交わる所の数"""
    x, y, n = p.cloth["x"], p.cloth["y"], 0
    A = np.stack([x, y], -1); a, b = A[:, :-1], A[:, 1:]; c = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    for k in range(2, min(80, a.shape[1])): p0, p1, q0, q1 = a[:, :-k], b[:, :-k], a[:, k:], b[:, k:]; n += int(((c(p1 - p0, q0 - p0) * c(p1 - p0, q1 - p0) < -1e-16) & (c(q1 - q0, p0 - q0) * c(q1 - q0, p1 - q0) < -1e-16)).sum())
    return n


def faces(p):
    n, m = p.grid; P = p.V[:n * m].reshape(n, m, 3); C = np.cross(P[1:, 1:] - P[:-1, :-1], P[1:, :-1] - P[:-1, 1:]); s = np.linalg.norm(C, axis=-1); U = C / np.maximum(s, 1e-12)[..., None]; k = np.cos(np.radians(150)); return int(((U[1:] * U[:-1]).sum(-1) < k).sum() + ((U[:, 1:] * U[:, :-1]).sum(-1) < k).sum()), int((s / 2 < 1e-9).sum())


def one(p, against=None, over=()):
    f, z = faces(p); w = np.array([q["s1"] - q["s0"] for q in p.cloth["folds"]]); r = dict(三角形=len(p.T), ひだ=len(w), 重なり=tangle(p), 裏返り=f, つぶれ=z, 広いひだ=[i + 1 for i in np.flatnonzero(w > 3 * np.median(w))])
    if over and against is not None: q, mm = through(p, against, over); r.update({"突き抜け%": round(q * 100, 2), "突き抜けmm": round(mm, 1)})
    return r


def desk(d):
    """作品の布の全部"""
    import json
    over = {q["name"]: q["cloth"].get("over", ()) for f in sorted((d.folder / "models").glob("*.json")) for q in json.loads(f.read_text("utf8"))["parts"] if "cloth" in q}; b = d.bare; P = {n: (p.V, p.T) for n, p in d.cloths().items()}; A = dict(V=b["skin"], T=d.shot.b.face.T, parts={**{n: (d.shot.b.parts[n].V, d.shot.b.parts[n].T) for n in d.made}, **P}, rims={}, face={n: (p.V, p.T[np.asarray(p.mat) == 0]) for n, p in d.cloths().items()}); return {n: one(p, A, over.get(n, ())) for n, p in d.cloths().items() if not p.both}
