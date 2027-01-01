# Copyright (c) 2026 Lida
"""網目の不具合の寄りの図。直した物は、同じ向きの前と後を並べる"""
import numpy as np

from ..bends import sheet as S
from ..core.geom import Tree
from ..quality.view import Camera, grid, label, save

R = .012          # 1コマに集める範囲 m


def spot(e):
    """不具合 e のうち、外から見える物がいちばん集まる所の点の列。見える物が無ければ None"""
    X = e["eye"]
    if not len(X): return None
    Y = X[np.linspace(0, len(X) - 1, min(len(X), 600)).astype(int)]; d = np.linalg.norm(Y[:, None] - Y[None], axis=2) < R; return Y[d[d.sum(1).argmax()]]


def pictures(file, E, before, after=None, most=18):
    """E の件ごとに、いちばん集まる所を描く。before・after は find.Look"""
    S.frame.cam = cam = Camera(); tiles = []; V = {n: t.V for n, t in before.tp.items()}; T = Tree(S.world(np.concatenate(list(V.values()))), np.concatenate([before.tp[n].part.T + k for n, k in zip(V, np.cumsum([0] + [len(v) for v in V.values()]))]))
    for e in E:
        x = spot(e)
        if x is None or len(tiles) >= most: continue
        look = type("L", (), dict(tp=before.tp)); eye, p, r = S.frame(look, dict(part=e["part"], worst=dict(x=x)), T, V); L = [label(S._draw(cam, before, V, eye, p, r), f"{'前　' if after else ''}{e['kind']}　{e['part']}　{e['seen']}")]
        if after: L.append(label(S._draw(cam, after, {n: t.V for n, t in after.tp.items()}, eye, p, r), f"後　幅{2000 * r:.0f}mm"))
        tiles.append(np.concatenate(L, 1))
    if not tiles: return None
    save(file, grid(tiles, 3 if after else 5)); return file
