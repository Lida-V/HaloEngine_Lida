# Copyright (c) 2026 Lida
"""MP27。指を1本ずつ直す編集の、曲げの軸・可動範囲・指どうしの重なり。角度は度で、曲げる向きが正。

    部位      Thumb.L Index.L Middle.L Ring.L Little.L（右は .R）
    bend      [根元, 第2関節, 第1関節] へ足す曲げ。親指は [付け根, 中の関節, 先の関節]
    spread    となりの指から離す向きへ足す開き。中指は小指の側へ、親指は手のひらから離れる側へ
"""
import numpy as np

from ..body.fix import finger_axis
from ..move.tools import exp, log, mv, unit, Z

NAMES = {"Thumb": "親指", "Index": "人さし指", "Middle": "中指", "Ring": "薬指", "Little": "小指"}
PARTS = {f"{k}.{s}": j+v for s, j in (("R", "右"), ("L", "左")) for k, v in NAMES.items()}
JOINT = ("根元", "第2関節", "第1関節")
RANGE = dict(finger=((-35., 98.), (-8., 118.), (-12., 88.)), thumb=((-35., 75.), (-15., 75.), (-25., 90.)))     # 【仮】
SPREAD = dict(finger=(-14., 28.), thumb=(-25., 50.))       # 【仮】
DEEP_MM, WORSE_MM = 4., 1.5     # 指どうしの重なりの上限と、編集で増えてよい量。指の太さは骨の長さからの見積もり
STEP_DEG = 35.     # 1コマに増えてよい曲げ


def bones(part):
    f, s = part.split(".")
    return [f"{f}{j}.{s}" for j in (1, 2, 3)]


def axes(rig, part):
    """休止の姿勢での、節ごとの (曲げの軸, 開きの軸)"""
    f, s = part.split(".")
    sg = 1 if s == "L" else -1
    out = []
    for b in bones(part):
        i = rig.i[b]
        d = unit(rig.T[i]-rig.H[i])
        if f == "Thumb":
            bend = finger_axis(rig, f, sg, int(b.split(".")[0][-1]))
            away = unit(np.cross(d, bend))*sg
        else:
            bend = unit(np.cross(d, -Z))
            way = {"Index": 1, "Middle": -1, "Ring": -1, "Little": -1}[f]
            away = -Z*(sg*way)
        out.append((bend, away))
    return out


def solve(sk, D, P, part, bend, spread, k):
    """D・P（骨, コマ）を、効き k だけ曲げる・開く"""
    rig = sk.rig
    for n, (b, (axis, away)) in enumerate(zip(bones(part), axes(rig, part))):
        i = rig.i[b]
        up = D[rig.p[i]]
        w = np.radians(bend[n])*axis
        Q = exp(mv(up, w)*k[:, None])
        if n == 0 and spread:
            Q = exp(mv(up, away)*(np.radians(spread)*k)[:, None])@Q
        sk.turn(D, P, b, Q)


def angles(rig, D, part):
    """いまの角度 → (曲げ (3, コマ), 開き (コマ,))"""
    out, wide = [], None
    for n, (b, (axis, away)) in enumerate(zip(bones(part), axes(rig, part))):
        i = rig.i[b]
        w = np.degrees(log(np.swapaxes(D[rig.p[i]], -1, -2)@D[i]))
        out.append(w@axis)
        if n == 0:
            wide = w@away
    return np.stack(out), wide


def tips(rig, D, P, part):
    i = rig.i[bones(part)[-1]]
    return P[i]+mv(D[i], rig.T[i]-rig.H[i])


def _segments(rig, D, P, part):
    ids = [rig.i[b] for b in bones(part)]
    pts = [P[i] for i in ids]+[tips(rig, D, P, part)]
    size = np.linalg.norm(rig.T[ids[-1]]-rig.H[ids[1]])*.155*(1.12 if part.startswith("Thumb") else 1.)
    return pts, size


def overlap(rig, D, P, part, scale):
    """この指が、同じ手のほかの指へ入る深さ mm の最大（コマごと）と相手。負は離れている"""
    s = part[-1]
    a, ra = _segments(rig, D, P, part)
    u = np.linspace(0, 1, 7)
    line = lambda q: np.stack([q[j]+(q[j+1]-q[j])*v for j in range(3) for v in (u if j == 2 else u[:-1])])
    A = line(a)[4:]                                     # 根元は、となりの指と肉がつながっている
    best, who = np.full(D.shape[1], -1e9), [None]*D.shape[1]
    for f in NAMES:
        o = f"{f}.{s}"
        if o == part or bones(o)[0] not in rig.i:
            continue
        b, rb = _segments(rig, D, P, o)
        B = line(b)[4:]
        gap = np.linalg.norm(A[:, None]-B[None], axis=-1).min((0, 1))
        deep = (ra+rb-gap)*scale*1000
        for k in np.flatnonzero(deep > best):
            who[k] = o
        best = np.maximum(best, deep)
    return best, who


def check(rig, part, new, old, scale):
    """可動範囲と、指どうしの重なり。悪くなった分だけを見る → 問題の (コマ, 理由, 手がかり) か None"""
    kind = "thumb" if part.startswith("Thumb") else "finger"
    (a, wa), (b, wb) = angles(rig, new[0], part), angles(rig, old[0], part)
    for n in range(3):
        lo, hi = RANGE[kind][n]
        for bad in ((a[n] > hi) & (a[n] > b[n]+.5), (a[n] < lo) & (a[n] < b[n]-.5)):
            if bad.any():
                j = int(np.argmax(np.where(bad, np.abs(a[n]), 0)))
                return j, f"{JOINT[n]}が {a[n][j]:.0f} 度になります（{lo:g}〜{hi:g}）", "bend を減らす"
    lo, hi = SPREAD[kind]
    bad = (wa > hi) & (wa > wb+.5) | (wa < lo) & (wa < wb-.5)
    if bad.any():
        j = int(np.argmax(np.where(bad, np.abs(wa), 0)))
        return j, f"開きが {wa[j]:.0f} 度になります（{lo:g}〜{hi:g}）", "spread を減らす"
    x, who = overlap(rig, *new, part, scale)
    y, _ = overlap(rig, *old, part, scale)
    bad = (x > DEEP_MM) & (x > y+WORSE_MM)
    if bad.any():
        j = int(np.argmax(np.where(bad, x, 0)))
        return j, f"{PARTS[who[j]]}へ {x[j]:.0f} mm 入ります", "spread を足すか、先に相手の指を動かす"
    return None
