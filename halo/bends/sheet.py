# Copyright (c) 2026 Lida
"""曲げ崩れの寄りの図。直した物は、同じ姿勢・同じ向きの前と後を並べる。"""
import copy

import numpy as np

from ..core.geom import Tree
from ..quality.view import Camera, grid, label, look_at, ortho, save, unit, world
from .cause import TEXT

PX, WIDTH = 360, (.05, .16)      # 1コマの大きさ、写す幅の下限・上限 m


def _state(look, pose): V = look.shape(pose)[0]; o = np.cumsum([0] + [len(v) for v in V.values()]); return V, Tree(world(np.concatenate(list(V.values()))), np.concatenate([look.tp[n].part.T + k for n, k in zip(V, o)]))


def _draw(cam, look, V, eye, p, r):
    cam.R.clear()
    for n, X in V.items():
        q = copy.copy(look.tp[n].part); q.V, q.N, q.W, q.keys = world(X), None, {}, {}; cam.R.add(q)
    from ..quality.view import LOOK, SKY
    return cam.R.frame(look_at(eye, p), ortho(2 * r, 1, .02, 2.), SKY, LOOK, (PX, PX), ss=2, head=p, focus=p, radius=max(3 * r, .1))


def frame(look, e, tree, V):
    """件 e を見る向き → (目の位置, 見る点, 半径)"""
    k = e["worst"]; T = look.tp[e["part"]].part.T; X = world(V[e["part"]]); c = world(k["x"]); m = c.mean(0); p = c[np.linalg.norm(c - m, axis=1).argmin()]; f = np.linalg.norm(X[T].mean(1) - p, axis=1).argsort()[:6]; q = X[T[f]]; n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]).sum(0)
    cam = frame.cam; d, hid = cam.direction(tree, p, n if np.linalg.norm(n) > 1e-12 else np.array([0, -1., 0])); d2, h2 = cam.direction(tree, p, -n) if hid else (d, hid); d = d2 if hid and not h2 else d; r = float(np.clip(1.6 * np.linalg.norm(c - p, axis=1).max(initial=0.) + .01, *WIDTH)) / 2 * 1.4; return p + unit(d) * .8, p, r


def thin(cam, text, e, pose, a, b):
    """痩せた関節を、曲げる向きの真横から写す。太さが分かるよう、その部品だけを描く"""
    n = e["part"]; w = e["worst"]; j = w["joint"][int(np.argmin(w["ratio"]))]; k = a.rig.i[j]; V = {n: a.shape(pose, {n})[0][n]}; D, P = a.skin.solve(pose); R = D[a.rig.p[k]].T @ D[k]; x = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]); x = D[a.rig.p[k]] @ (x if np.linalg.norm(x) > 1e-6 else np.array([0, 1., 0])); x = unit(x); L0 = np.linalg.norm(a.rig.T[k] - a.rig.H[k]); c = P[k]; r = float(np.clip(.75 * L0, .02, .16))
    far = [np.linalg.norm(V[n] - (c + s * x * .3), axis=1).min() for s in (1, -1)]; eye = world(c + x * .8 * (1 if far[0] >= far[1] else -1)); out = [label(_draw(cam, a, V, eye, world(c), r), f"前　{text}" if b else text)]
    if b is not None: out.append(label(_draw(cam, b, {n: b.shape(pose, {n})[0][n]}, eye, world(c), r), f"後　{pose.name}　幅{2000 * r:.0f}mm"))
    return out


def pictures(file, pairs):
    """pairs: [(見出し, 件, 前の Look, 後の Look か None)]。横に 前｜後 を並べ、3組ごとに折り返す"""
    if not pairs: return None
    cam = frame.cam = Camera(); tiles = []
    for text, e, a, b in pairs:
        pose = next(p for p in a.last if p.name == e["worst"]["pose"])
        if e["kind"] == "痩せ": tiles.append(np.concatenate(thin(cam, text, e, pose, a, b), 1)); continue
        V, tree = _state(a, pose); eye, p, r = frame(a, e, tree, V); L = [label(_draw(cam, a, V, eye, p, r), f"前　{text}" if b else text)]
        if b is not None: L.append(label(_draw(cam, b, b.shape(pose)[0], eye, p, r), f"後　{e['worst']['pose']}　幅{2000 * r:.0f}mm"))
        tiles.append(np.concatenate(L, 1))
    save(file, grid(tiles, 3 if pairs[0][3] is not None else 5)); return file


def events(file, look, E, most=20): return pictures(file, [(f"{TEXT[e['cause']]}　{e['part']}" + (f"×{e['other']}" if e["other"] else "") + f"　{e['worst']['pose']}", e, look, None) for e in E[:most]])


def fixes(file, before, after, taken, first, most=18):
    """採った案ごとに、いちばん悪かった姿勢の前後"""
    out = []
    for t in taken[:most]:
        e = next((e for e in first if (e["kind"], e["part"], e["other"], e["place"]) == tuple(t["key"])), None)
        if e: out.append((f"{e['kind']}　{e['part']}" + (f"×{e['other']}" if e["other"] else ""), e, before, after))
    return pictures(file, out)
