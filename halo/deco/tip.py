# Copyright (c) 2026 Lida
"""羽根の先のしなり。長い羽根だけに、先の骨 QuillTip〜 を羽軸の子として足す。何もしなければ羽軸と一緒に動くので、立ち姿も羽ばたきも変わらない。
床に着いた羽根を寝かせる動き（ground.py の lay）が使う。人物の骨は全部で256本までなので、足りないときは足さない（羽根はまっすぐのまま床に触れる）"""
import numpy as np

from . import spread

LONG = .6                                          # いちばん長い羽根の、この割合より長い羽根に付ける
HINGE = .52                                        # 曲がりの中心。根元からの割合
RAMP = (.28, .84)                                  # この間で、羽軸から先の骨へ少しずつ移す。狭いと折れて見える


def which(q):
    """先の骨を付ける羽軸の番号（0 始まり）"""
    J = spread.joints(q); L = np.linalg.norm(J["tail"] - J["head"], axis=1)[J["arm"]:]; return np.flatnonzero(L > LONG * L.max())


def sides(q): return (("L", 1.), ("R", -1.)) if q.get("鏡", True) else (("L", 1.),)


def add(rig, q, most=256):
    """骨を足す → 足した骨の名前。もう付いていれば何もしない"""
    J = spread.joints(q); m = J["arm"]; k = which(q); N = [(f"QuillTip{i + 1}.{sd}", f"Quill{i + 1}.{sd}", i, s) for sd, s in sides(q) for i in k]
    if all(n[0] in rig.i for n in N): return [n[0] for n in N]
    if len(rig.names) + len(N) > most: return []
    old = list(rig.names)
    for n, up, i, s in N: a, b = J["head"][m + i], J["tail"][m + i]; rig.b[n] = dict(head=((a + (b - a) * HINGE) * [1, s, 1]).tolist(), tail=(b * [1, s, 1]).tolist(), parent=up)
    rig.refresh(old); return [n[0] for n in N]


def split(rig, q, p):
    """部品 p の羽軸の重みを、先へ向かって先の骨へ移す（合計は変えない）"""
    W = dict(p.W)
    for sd, _ in sides(q):
        for i in which(q):
            a, b = f"Quill{i + 1}.{sd}", f"QuillTip{i + 1}.{sd}"
            if a not in W or b not in rig.i or b in W: continue
            h, t = rig.H[rig.i[a]], rig.T[rig.i[b]]; u = (np.asarray(p.V) - h) @ (t - h) / ((t - h) @ (t - h)); u = np.clip((u - RAMP[0]) / (RAMP[1] - RAMP[0]), 0, 1); u = u * u * (3 - 2 * u); w = np.asarray(W[a], float); W[a], W[b] = w * (1 - u), w * u
    p.W = {n: w for n, w in W.items() if np.any(w)}


def follow(rig, q, D, P, only=None):
    """先の骨を、羽軸と同じ向きにそろえる（その場で書き換える）。only: "L" か "R" の片側だけ"""
    for sd, _ in sides(q):
        if only and sd != only: continue
        for i in which(q):
            b = rig.i.get(f"QuillTip{i + 1}.{sd}")
            if b is not None: a = rig.i[f"Quill{i + 1}.{sd}"]; D[b] = D[a]; P[b] = P[a] + np.einsum("fij,j->fi", D[a], rig.H[b] - rig.H[a])
    return D, P
