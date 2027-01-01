# Copyright (c) 2026 Lida
"""素体の確認図（無地・網目・トゥーン）。"""
import numpy as np
from ..core.geom import *
from ..core import render as Rn
from .. import spec
ROOT_M = np.array([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.]])
_R = None


def wire(V, F, E, mask=None, w=.0007):
    """辺を細い帯の部品にする（隠れた線は出ない）"""
    N = normals(V, tris(F)[0]); E = E if mask is None else E[mask[E].all(1)]; a, b = E.T; d = unit(V[b] - V[a]); n = unit(N[a] + N[b]); s = np.cross(d, n) * w / 2; o = n * w * .6; P = np.concatenate([V[a] - s + o, V[a] + s + o, V[b] + s + o, V[b] - s + o]); k = np.arange(len(E)); e = len(E); return P, np.stack([k, k + e, k + 2 * e, k + 3 * e], 1)


def shot(parts, views, size=(480, 640), preset="clay", fov=16., sun=(-35, 42), **look):
    """views: [(中心(骨格の座標), yaw, pitch, 写る高さ m)] → 画像の一覧"""
    global _R
    if _R is None: _R = Rn.Renderer()
    _R.clear(); s = spec.normalize({"look": {"preset": preset, **look}, "world": {"sky": {"sun_yaw": sun[0], "sun_pitch": sun[1]}}}); _R.bones(ROOT_M[None, :3]); out = []
    for i, p in enumerate(parts): q = Part(f"{p.name}#{i}", p.V, p.T, p.mats, p.mat, uv=p.uv, col=p.col, ink=p.ink, weld=p.weld, W={"r": np.ones(len(p.V))}); _R.add(q, {"r": 0})
    for c, yaw, pitch, hgt in views: c = ROOT_M[:3, :3] @ np.asarray(c, float); dist = hgt / 2 / np.tan(np.radians(fov) / 2); e, v = Rn.orbit(c, yaw, pitch, dist); out.append(_R.frame(v, Rn.perspective(fov, size[0] / size[1], dist * .2, dist * 5), s["world"]["sky"], s["look"], size, head=c, focus=c, radius=max(hgt, .3)))
    return out


def sheet(rows, path): Rn.save(path, np.concatenate([np.concatenate(r, 1) for r in rows], 0))


def mesh_parts(V, F, E, color=(.8, .62, .55), wired=False, w=.0007, mask=None):
    o = [make("body", V, F, [Material("skin", color, "skin", ink=0.)], orient=False)]
    if wired: P, Q = wire(V, F, E, mask, w); o.append(make("wire", P, Q, [Material("wire", (.05, .08, .16), "flat", ink=0., shadow=False)], orient=False))
    return o
