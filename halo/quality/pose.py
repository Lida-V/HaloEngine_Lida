# Copyright (c) 2026 Lida
"""ポーズと表情の検査。描画と同じ「骨の回転を重みで混ぜる」計算で動かし、動かす前と比べる。
骨組みは 正面 +X・本人の左 +Y・上 +Z、腕は横に伸ばした姿勢を休止とする。"""
import math, re
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import numpy as np
from scipy.spatial import cKDTree
from ..core.geom import unit, Tree
from .cross import _boxes, crossing, visible
from .mesh import item, tag, top, M, Q, OK, NG, EYE, NA
from .topo import spots, groups
from .limits import merge


def rot(axis, deg):
    a = unit(np.asarray(axis, float)); t = math.radians(deg); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]); return np.eye(3) + math.sin(t) * K + (1 - math.cos(t)) * K @ K


X, Y, Z = (1, 0, 0), (0, 1, 0), (0, 0, 1)
def sides(f): return {k: v for s, g in (("L", 1), ("R", -1)) for k, v in f(s, g).items()}


OPEN = (0, 20, 35, 45, 88), (0, 10, 25, 35, 72), (0, 0, 5, 7, 20)      # 左右へ開く角度（片脚）・ももを外へ回す角度・骨盤を前へ倒す角度


def apart(t):
    """脚を左右へ t 度ずつ開く、人の開き方 → {骨: 回転}。まっすぐ立って真横へだけ倒せるのは 33〜42 度ほどまで。開くほど、つま先とひざを外へ向け（ももの骨を軸のまわりに外へ回す）、25 度を超えたら骨盤も少し前へ倒す（背骨は起こしたまま）。
    88 度（左右の開脚）では、ひざが上を向く。45 度より先の外回しと骨盤の角度は、大転子が腰骨に当たらない向きから決めた見積もり"""
    turn, tilt = (float(np.interp(t, OPEN[0], v)) for v in OPEN[1:]); q = sides(lambda s, g: {f"UpperLeg.{s}": rot(X, g * t) @ rot(Z, g * turn)}); return {**q, "Pelvis": rot(Y, tilt), "Spine": rot(Y, -tilt)} if tilt else q


STRIDE = (0, 60, 120, 180), (0, 22, 36, 48), (0, 6, 20, 42)      # 前後に開く角度（両脚の間）・後ろの脚を骨盤から引く角度・骨盤を前へ倒す角度


def stride(t, side="L"):
    """脚を前後へ、両脚の間が t 度になるまで開く（180 で前後の開脚）→ {骨: 回転}。side が前の脚。後ろの脚は、骨盤からは 50 度ほどしか引けないので、残りは骨盤を前へ倒し、腰を反らせて作る。180 度では、後ろの脚を少し外へ回す（見積もり）"""
    back, tilt = (float(np.interp(t, STRIDE[0], v)) for v in STRIDE[1:]); o = "R" if side == "L" else "L"; g = 1 if o == "L" else -1; q = {f"UpperLeg.{side}": rot(Y, back - t), f"UpperLeg.{o}": rot(Y, back) @ rot(Z, g * back * .3)}; return {**q, "Pelvis": rot(Y, tilt), "Spine": rot(Y, -tilt)} if tilt else q


def tucked(t, side="L"):
    """片ひざを胸へ引き上げる。t は、体と ももの間の角度（90 で水平、140 で胸の近く）→ {骨: 回転}。骨盤は、上げる角度の 15% ほど後ろへ傾いて手伝い、腰は丸まる（骨盤の受け持ちは、調べた資料で 13〜37%）"""
    tilt = float(np.interp(t, (0, 60, 90, 140), (0, 4, 10, 22))); return {f"UpperLeg.{side}": rot(Y, tilt - t), f"LowerLeg.{side}": rot(Y, min(float(t), 118.)), "Pelvis": rot(Y, -tilt), "Spine": rot(Y, tilt)}


def crouch(t, out=.15):
    """両ひざを曲げて、ももを体へ引き寄せながら外へ開く（しゃがむ・あぐら・蹴る前の構え）→ {骨: 回転}。t は体と ももの間の角度、out は横の割合（0 で真ん前、.15 でしゃがむ姿、.5 であぐら、1 で真横）。外へ開くほど、ももを外へ回す"""
    turn = float(np.interp(out, (0, .15, .5, 1), (0, 20, 45, 72))) * t / 90; return sides(lambda s, g: {f"UpperLeg.{s}": rot(np.array([g * out ** .5, -(1 - out) ** .5, 0]), t) @ rot(Z, g * turn), f"LowerLeg.{s}": rot(Y, min(float(t), 118.))})


def raised(t, side="L", knee=None):
    """片脚を前へ t 度上げる → {骨: 回転}。ひざは、上げた分だけ曲げる（50〜80 度）。両脚を一緒に曲げる姿では出ない、腰とお尻の左右の引かれ方を見る"""
    return {f"UpperLeg.{side}": rot(Y, -t), f"LowerLeg.{side}": rot(Y, float(np.clip(t, 50, 80)) if knee is None else knee)}


class Pose:
    """name: 名前、t: 角度、local: {骨: 親から見た回転 (3,3)}、joints: 断面と伸びを測る骨、keys: 一緒に入れる表情"""
    def __init__(s, group, t, local, joints=(), top=False, keys=None, twist=False, unit="度"): s.group, s.t, s.local, s.joints, s.top, s.keys, s.twist, s.unit, s.fix = group, t, local, tuple(joints), top, keys or {}, twist, unit, {}
    @property
    def name(s): return f"{s.group} {s.t:g}{s.unit}"
    @property
    def all(s): """表情と、姿勢の補正（fix。correct から入る）を足した量"""; return {k: s.keys.get(k, 0) + s.fix.get(k, 0) for k in {**s.keys, **s.fix}}


def corrected(poses, rig, correct):
    """姿勢の補正を入れる。correct(rig, D) → {キーの名前: 量}。D は rig.fk の回転 (骨,1,3,3)。使ったキーの名前を返す"""
    used = set()
    if correct is None: return used
    for p in poses:
        D, _ = rig.fk(world(rig, p.local), np.zeros((1, 3))); p.fix = {k: float(np.ravel(v)[0]) for k, v in correct(rig, D).items()}; used |= set(p.fix)
    return used


def standard(rig, angles=None):
    """標準の姿勢。角度は基準書 5.4。angles: {動きの名前: 角度の列} で替えられる。骨が無い物は外す"""
    from ..move import girdle
    P = []; angles = dict(angles or {}); known = set()
    def add(group, ts, f, joints, twist=False, unit="度"):
        known.add(group); ts = tuple(angles.get(group, ts)); have = [j for j in joints if j in rig.i]
        if have and ts:
            for t in ts: P.append(Pose(group, t, {k: v for k, v in f(t).items() if k in rig.i}, have, t == max(ts, key=abs), twist=twist, unit=unit))
    LR = lambda *n: [f"{k}.{s}" for k in n for s in "LR"]
    add("腕を下げる", (40, 80), lambda t: sides(lambda s, g: {f"UpperArm.{s}": rot(X, -g * t)}), LR("UpperArm"))
    def between(a, b):
        a = unit(np.asarray(a, float)); b = unit(np.asarray(b, float)); c = float(np.clip(a @ b, -1., 1.))
        if c > 1. - 1e-12: return np.eye(3)
        if c < -1. + 1e-12: ax = np.cross(a, X); return rot(ax if np.linalg.norm(ax) > 1e-6 else np.cross(a, Z), 180.)
        return rot(np.cross(a, b), math.degrees(math.acos(c)))
    def front(t):       # 腕の軸まわりのひねりを足さない、最短の回転で向ける（ひねりは別の姿勢で見る）
        d0 = np.array([math.sin(math.radians(t)), 0, -math.cos(math.radians(t))])
        def one(s, g):
            d = girdle.clear_dir(rig, d0, g, t); S = girdle.turn(d[None], g)[0]
            return {f"Shoulder.{s}": S, f"UpperArm.{s}": S.T @ between([0, g, 0], d)}   # 肩は動きと同じ連動。高挙上時は骨格寸法から不足分だけ外転併用
        return sides(one)
    add("腕を前から上げる", (45, 90, 135, 170), front, LR("UpperArm"))
    def out(t): G = front(t); return {k: v @ rot(Y, -.35 * t) if k.startswith("UpperArm") else v for k, v in G.items()}       # 腕の軸まわりに外へひねる（真上で約60度）
    add("腕を前から上げる・外へひねる", (90, 170), out, LR("UpperArm"))
    add("肘を曲げる", (45, 90, 120, 145), lambda t: sides(lambda s, g: {f"Forearm.{s}": rot(Z, -g * t)}), LR("Forearm"))
    add("前腕をひねる", (-80, -40, 45, 85), lambda t: sides(lambda s, g: {f"Hand.{s}": rot(Y, g * t)}), LR("Hand"), True)
    add("股を前へ曲げる", (45, 90, 130), lambda t: sides(lambda s, g: {f"UpperLeg.{s}": rot(Y, -t)}), LR("UpperLeg"))
    # 片方だけ動かす：両方一緒より、間の皮膚が強く引かれる
    for sd, nm in (("L", "左脚だけ前へ曲げる"), ("R", "右脚だけ前へ曲げる")): add(nm, (90, 130), lambda t, sd=sd: {f"UpperLeg.{sd}": rot(Y, -t)}, [f"UpperLeg.{sd}"])
    add("股を後ろへ伸ばす", (17,), lambda t: sides(lambda s, g: {f"UpperLeg.{s}": rot(Y, t)}), LR("UpperLeg"))
    add("脚を横へ開く", (22, 45), apart, LR("UpperLeg"))
    far = getattr(rig, "deep", False)      # 股の深い補正を持つ体（outline.json の hip）だけ、開脚と、ひざを胸へ上げる姿まで見る
    add("左右の開脚", (70, 88) if far else (), apart, LR("UpperLeg")); add("前後の開脚", (120, 176) if far else (), stride, LR("UpperLeg")); add("左ひざを胸へ上げる", (140,) if far else (), tucked, ["UpperLeg.L"])
    add("しゃがんでひざを開く", (90, 125) if far else (), crouch, LR("UpperLeg")); add("あぐらの向きに開く", (100,) if far else (), lambda t: crouch(t, .5), LR("UpperLeg"))
    add("膝を曲げる", (45, 90, 120, 140), lambda t: sides(lambda s, g: {f"LowerLeg.{s}": rot(Y, t)}), LR("LowerLeg"))
    add("足首を曲げる", (13, -28, -55), lambda t: sides(lambda s, g: {f"Foot.{s}": rot(Y, -t)}), LR("Foot"))
    fg = ("Index", "Middle", "Ring", "Little")
    def curl(n, t): k = rig.i.get(n); return {} if k is None else {n: rot(np.cross(rig.T[k] - rig.H[k], [0, 0, -1.]), t)}       # 手のひら（下）の側へ
    def fingers(**q): return {a: b for f in fg for s in "LR" for k, t in q.items() for a, b in curl(f"{f}{k[1]}.{s}", t).items()}
    for k, nm, ts in ((1, "指の付け根を曲げる", (45, 90)), (2, "指の中を曲げる", (45, 90)), (3, "指の先を曲げる", (35, 70))): add(nm, ts, lambda t, k=k: fingers(**{f"_{k}": t}), [f"{f}{k}.{s}" for f in fg for s in "LR"])
    add("指の付け根を1本おきに曲げる", (45, 90), lambda t: {n: r for f in ("Index", "Ring") for sd in "LR" for n, r in curl(f"{f}1.{sd}", t).items()}, LR("Index1", "Ring1"))
    add("首をひねる", (30, 60), lambda t: {"Neck": rot(Z, t * .4), "Head": rot(Z, t * .6)}, ["Neck"], True)
    add("首を前へ倒す", (20, 40), lambda t: {"Neck": rot(Y, t * .5), "Head": rot(Y, t * .5)}, ["Neck"])
    add("胴をひねる", (20, 40), lambda t: {k: rot(Z, t / 3) for k in ("Spine", "Chest", "UpperChest")}, ["Chest"], True)
    add("胴を前へ曲げる", (25, 50), lambda t: {k: rot(Y, t / 3) for k in ("Spine", "Chest", "UpperChest")}, ["Chest"])
    # 複合姿勢（基準書 5.4）。t は動きの割合
    hip = lambda a: sides(lambda s, g: {f"UpperLeg.{s}": rot(Y, -a)}); knee = lambda a: sides(lambda s, g: {f"LowerLeg.{s}": rot(Y, a)}); back = lambda a: {k: rot(Y, a / 3) for k in ("Spine", "Chest", "UpperChest")}
    add("座る", (50, 100), lambda t: hip(.9 * t) | knee(.9 * t), LR("UpperLeg", "LowerLeg"), unit="%")
    add("しゃがむ", (50, 100), lambda t: hip(1.2 * t) | knee(1.3 * t) | sides(lambda s, g: {f"Foot.{s}": rot(Y, -.13 * t)}) | back(.25 * t), LR("UpperLeg", "LowerLeg"), unit="%")
    add("腕を頭上へ上げる", (50, 100), lambda t: sides(lambda s, g: {f"Shoulder.{s}": rot(X, g * .25 * t), f"UpperArm.{s}": rot(X, g * .5 * t)}), LR("UpperArm"), unit="%")
    add("握る", (50, 100), lambda t: fingers(_1=.8 * t, _2=.95 * t, _3=.6 * t), [f"{f}2.{s}" for f in fg for s in "LR"], unit="%")
    bad = set(angles) - known
    if bad: raise ValueError(f"angles: 知らない動き {', '.join(sorted(bad))}。使えるのは {', '.join(sorted(known))}")
    return P


def world(rig, local):
    """親から見た回転 → rig.fk に渡す世界の回転"""
    G, D = {}, [np.eye(3)] * len(rig.names)
    for k, n in enumerate(rig.names):
        d = D[rig.p[k]] if rig.p[k] >= 0 else np.eye(3)
        if n in local: d = d @ local[n]; G[n] = d[None]
        D[k] = d
    return G


class Skin:
    """部品ごとの重みの表。動かした点を返す"""
    def __init__(s, parts, rig, most=4):
        s.rig, s.A = rig, {}
        for n, p in parts.items():
            k = [b for b in p.W if b in rig.i]
            if not k: continue
            W = np.maximum(np.array([p.W[b] for b in k], float), 0)
            if len(k) > most: W = np.where(W < np.sort(W, 0)[-most], 0, W)
            W /= np.maximum(W.sum(0), 1e-12); s.A[n] = (np.array([rig.i[b] for b in k]), W)
    def solve(s, pose): D, P = s.rig.fk(world(s.rig, pose.local), np.zeros((1, 3))); return D[:, 0], P[:, 0]
    def move(s, part, D, P, keys=None):
        V = part.V + sum((np.asarray(part.keys[k]) * w for k, w in (keys or {}).items() if k in part.keys), 0.)
        if part.name not in s.A: return V
        I, W = s.A[part.name]; out = np.zeros_like(V)
        for a, b in enumerate(I):
            i = np.flatnonzero(W[a])
            if len(i): out[i] += W[a, i, None] * ((V[i] - s.rig.H[b]) @ D[b].T + P[b])
        return out
    def main(s, n):
        """点ごとの主な骨"""
        I, W = s.A[n]; return I[W.argmax(0)]
    def share(s, n, names):
        """点ごとに、names の骨（とその先）の重みの合計"""
        I, W = s.A[n]; u = np.isin(np.array(s.rig.names), list(names))
        for c, p in enumerate(s.rig.p): u[c] |= p >= 0 and u[p]
        return W[u[I]].sum(0)
    def label(s, n, T, D):
        """1本の骨と一緒に固く動く面の番号。混ざる面は -1。同じ回転の骨は1つとみなす"""
        I, W = s.A[n]; key = np.unique(np.round(D[I].reshape(len(I), 9), 6), axis=0, return_inverse=True)[1].ravel(); m = np.zeros((key.max() + 1, W.shape[1]))
        for a, k in enumerate(key): m[k] += W[a]
        r = np.unique(np.round(D.reshape(len(D), 9), 6), axis=0, return_inverse=True)[1].ravel(); name = np.zeros(key.max() + 1, int); name[key] = r[I]
        j = m.argmax(0); v = np.where(m.max(0) > .9999, name[j], -1); q = v[T]; return np.where((q == q[:, :1]).all(1), q[:, 0], -1)


def turned(t, N0, V):
    """動かした後の向き N0（期待）と比べて裏返り、かつ隣の面と折り重なった面"""
    T = t.part.T; n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); a = np.linalg.norm(n, axis=1) / 2; n = unit(n); f = ((n * N0).sum(1) < -.2) & ~t.zero & t.ok
    if not f.any(): return f, a
    p = t.pair; fold = ((n[p[:, 0]] * n[p[:, 1]]).sum(1) < -.3) & ((t.N[p[:, 0]] * t.N[p[:, 1]]).sum(1) > 0); g = np.zeros(len(T), bool); g[p[fold].ravel()] = True; return f & g, a


def stretch(t, V):
    """辺の長さの比（動かした後 ÷ 前）と、伸びた長さ"""
    A = np.zeros((t.n, 3)); A[t.g] = V; e = t.E; a = np.linalg.norm(t.P[e[:, 0]] - t.P[e[:, 1]], axis=1); b = np.linalg.norm(A[e[:, 0]] - A[e[:, 1]], axis=1); return b / np.maximum(a, 1e-9), b - a, A


def gaps(t, V):
    """同じ場所だった点が離れた量（裂け目）"""
    A = np.full((t.n, 3), np.inf); B = -A; np.minimum.at(A, t.g, V); np.maximum.at(B, t.g, V); return np.linalg.norm(B - A, axis=1)[t.g]


def section(t, o, d, reach):
    """点 o を通り d に垂直な平面と部品の切り口のうち、o を囲む輪。戻り値 [(辺の点a, 点b, 割合), …] を面ごとに2点ずつ"""
    h = (t.P - o) @ d; h = np.where(np.abs(h) < 1e-9, 1e-9, h); F = np.flatnonzero(t.ok & ~t.zero); G = t.G[F]; s = h[G] > 0; k = (s.any(1)) & (~s.all(1)); G, s = G[k], s[k]
    if len(G) < 3: return None
    q = [];
    for i in range(3):
        a, b = G[:, i], G[:, (i + 1) % 3]; sa, sb = s[:, i], s[:, (i + 1) % 3]; q.append((a, b, h[a] / np.where(sa != sb, h[a] - h[b], 1), sa & ~sb, ~sa & sb))
    ent = np.array([np.select([x[3] for x in q], [x[j] for x in q]) for j in range(3)]).T; ext = np.array([np.select([x[4] for x in q], [x[j] for x in q]) for j in range(3)]).T
    c0, c1 = np.sort(ent[:, :2], 1), np.sort(ext[:, :2], 1); code = np.concatenate([c0[:, 0] * t.n + c0[:, 1], c1[:, 0] * t.n + c1[:, 1]]).astype(np.int64); u, i = np.unique(code, return_inverse=True); m = len(G); a, b = i[:m], i[m:]; g = groups(len(u), a, b)[a]; closed = np.bincount(i, minlength=len(u)) == 2; best, r0 = None, 1e9
    pt = lambda e: t.P[e[:, 0].astype(int)] * (1 - e[:, 2:3]) + t.P[e[:, 1].astype(int)] * e[:, 2:3]; A, B = pt(ent), pt(ext)
    for k in np.unique(g):
        j = g == k
        if j.sum() < 5 or not closed[np.concatenate([a[j], b[j]])].all(): continue
        ar = np.linalg.norm(np.cross(A[j] - o, B[j] - o).sum(0)) / 2; ang = np.abs(np.arctan2(np.einsum("ij,j->i", np.cross(A[j] - o, B[j] - o), d), ((A[j] - o) * (B[j] - o)).sum(1)).sum())
        if ang < 6 or ar < 1e-7 or np.linalg.norm(A[j] - o, axis=1).max() > reach: continue                                      # o を1周しない輪、遠すぎる輪は使わない
        if ar < r0: best, r0 = (ent[j], ext[j], ar), ar
    return best


def loop_area(sec, A):
    pt = lambda e: A[e[:, 0].astype(int)] * (1 - e[:, 2:3]) + A[e[:, 1].astype(int)] * e[:, 2:3]; a, b = pt(sec[0]), pt(sec[1]); c = a.mean(0); return np.linalg.norm(np.cross(a - c, b - c).sum(0)) / 2, c


def lines(sec, A): pt = lambda e: A[e[:, 0].astype(int)] * (1 - e[:, 2:3]) + A[e[:, 1].astype(int)] * e[:, 2:3]; return np.stack([pt(sec[0]), pt(sec[1])])


SKIP_UP = ("UpperArm", "UpperLeg", "Foot", "Neck", "Shoulder", "Thumb1", "Index1", "Middle1", "Ring1", "Little1")   # 親の側が胴や足首で、同じ太さの筒にならない関節


def sections(tp, skin, rig, joints):
    """関節ごとに、前後の数か所の切り口を用意する"""
    out = []; sub = lambda k: next((c for c in range(len(rig.p)) if rig.p[c] == k), None)
    for n in joints:
        k = rig.i[n]; q = rig.p[k]
        while q >= 0 and "Bend" in rig.names[q]: q = rig.p[q]
        L = np.linalg.norm(rig.T[k] - rig.H[k]); Lp = np.linalg.norm(rig.H[k] - rig.H[q]) if q >= 0 else L; m = min(L, Lp) if not n.startswith(SKIP_UP) else L; d = unit(rig.T[k] - rig.H[k]); dp = unit(rig.H[k] - rig.H[q]) if q >= 0 and Lp > 1e-6 else d
        for s in ((-.3, -.15, 0., .15, .3) if not n.startswith(SKIP_UP) else (.15, .3, .5)):
            o = rig.H[k] + (d if s > 0 else dp) * s * m; ax = d if s > 0 else dp if s < 0 else unit(d + dp)
            for pn in skin.A:
                t = tp[pn]
                if np.linalg.norm(t.P - o, axis=1).min() > .25 * m + .05: continue
                c = section(t, o, ax, .8 * m + .03)
                if c: out.append(dict(joint=n, at=s, part=pn, sec=c, area=c[2], p=o))
    # 付け根の切り口が、手のひらや胴まで回り込んだ物（先の側の切り口の2倍を超える）は、その関節の太さではないので外す
    tip = {(s["joint"], s["part"]): s["area"] for s in out if s["at"] == .5}; return [s for s in out if not s["joint"].startswith(SKIP_UP) or s["area"] < 2 * tip.get((s["joint"], s["part"]), np.inf)]


def natural(rig, pose, t, main, f):
    """面 f が、曲げた関節の折れ目として触れてよい所か。戻り値 (関節の番号か -1, 先の側か)"""
    J = np.full(len(f), -1); S = np.zeros(len(f), int); near = np.zeros(len(f), bool); C = t.C[f]; b = main[t.part.T[f, 0]]; best = np.full(len(f), np.inf)
    for n in pose.local:
        k = rig.i[n]; L = max(np.linalg.norm(rig.T[k] - rig.H[k]), .01); r = np.linalg.norm(C - rig.H[k], axis=1) / L; under = np.zeros(len(rig.p), bool); under[k] = True
        for c in range(k + 1, len(rig.p)): under[c] = under[rig.p[c]] if rig.p[c] >= 0 else False
        h = (r < 1.) & (r < best); J[h], S[h], best[h], near[h] = k, under[b[h]], r[h], r[h] < .4
    return J, S, near


def limbs(rig, pose, main):
    """点ごとに、動かした骨のどれの先にあるか（番号の印）。同じ部品の中で、違う手足どうしの触れ合いを見分ける"""
    m = np.zeros(len(rig.p), np.int64)
    for a, n in enumerate(pose.local):
        u = np.zeros(len(rig.p), bool); u[rig.i[n]] = True
        for c in range(rig.i[n] + 1, len(rig.p)): u[c] |= rig.p[c] >= 0 and u[rig.p[c]]
        m += u * 2 ** a
    return m[main]


def _new(c, base, t, r=.0015):
    """休止で交わっていた所を除く。面の番号は少し滑るだけで変わるので、休止の位置で近いかどうかで決める"""
    if not len(c["i"]) or base is None or not len(base["i"]): return np.arange(len(c["i"]))
    d, _ = cKDTree(t.C[base["i"]]).query(t.C[c["i"]]); return np.flatnonzero(d > np.maximum(r, 1.5 * np.sqrt(t.area[c["i"]])))


def _boxes_touch(a, b, g=1e-4): return bool((a[0] - g <= b[1]).all() and (b[0] - g <= a[1]).all())       # (最小, 最大) どうし


def crosses(tp, V, lab, base, only=None, skip=None):
    """新しく増えた交差。[(部品, 相手, 交差, 増えた番号)]。skip は、調べない面の印 {部品: 面ごと}"""
    N = list(V); out = []; nz = {n: ~tp[n].ok | tp[n].zero | (skip[n] if skip else False) for n in N}; still = {n: (len(lab[n]) == 0 or (lab[n].min() >= 0 and lab[n].min() == lab[n].max())) for n in N}
    near = {n: (V[n].min(0), V[n].max(0)) if len(V[n]) else (np.full(3, np.inf), np.full(3, -np.inf)) for n in N}; box = {}
    def boxes(n):
        if n not in box: box[n] = _boxes(V[n], tp[n].part.T)
        return box[n]
    for a, n in enumerate(N):
        la = lab[n]
        for m in N[a:]:
            lb = lab[m]
            if still[n] and still[m] and (not len(la) or not len(lb) or la[0] == lb[0]): continue
            if n != m and not _boxes_touch(near[n], near[m]) or n == m and tp[n].laid: continue
            c = crossing(V[n], tp[n].part.T, GA=tp[n].G, labelA=la, skipA=nz[n], group=tp[n].group, boxA=boxes(n)) if n == m else crossing(V[n], tp[n].part.T, V[m], tp[m].part.T, labelA=la, labelB=lb, skipA=nz[n], skipB=nz[m], boxA=boxes(n), boxB=boxes(m)); k = _new(c, base.get((n, m)), tp[n])
            if len(k): out.append((n, m, c, k))
    return out


class Lazy:
    """動いた後の全部品への光線。木は、最初に使うときに作る（ぶつかりも裏返りも無い姿勢では要らない）"""
    def __init__(s, tp, V): s.tp, s.V, s.t = tp, V, None
    def ray(s, *a, **k):
        if s.t is None: o = np.cumsum([0] + [len(v) for v in s.V.values()]); s.t = Tree(np.concatenate(list(s.V.values())), np.concatenate([s.tp[n].part.T + i for n, i in zip(s.V, o)]))
        return s.t.ray(*a, **k)


def seen(tp, V, hits, most=1500, tree=None):
    """増えた交差のうち、外から見える交線の長さ mm。hits: [(部品, 相手, 交差, 番号)]。各組に見えるかの列を付けて返す"""
    if not hits: return [], 0.
    tree = tree or Lazy(tp, V)
    out, mm = [], 0.
    for n, m, c, k in hits:
        s = k[np.linspace(0, len(k) - 1, min(len(k), most)).astype(int)]; f = lambda a, i: (lambda q: unit(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])))(V[a][tp[a].part.T[i]]); v = np.zeros(len(c["i"]), bool); v[s] = visible(tree, (c["p0"][s] + c["p1"][s]) / 2, f(n, c["i"][s]) + f(m, c["j"][s])); out.append((n, m, c, k, v[k])); mm += float(c["length"][k][v[k]].sum()) * 1000 * len(k) / len(s)
    return out, mm


def girth(secs, rig, j, part):
    """関節のまわりの太さ（半径）。切り口が作れなければ骨の長さの1/4"""
    a = [s["area"] for s in secs if s["joint"] == j and s["part"] == part and (s["at"] >= .3 or not j.startswith(SKIP_UP))]       # 付け根に近い切り口は、胴や手のひらを含んで太く出るので使わない
    k = rig.i[j]; return float(np.sqrt(np.median(a) / np.pi)) if a else .25 * float(np.linalg.norm(rig.T[k] - rig.H[k]))


def beyond(t, rig, j):
    """関節 j の反対側（.L ⇔ .R）の手足で動く点（付け根から先の全部）。関節のまわりを測るとき、隣に並んだ反対の手足を混ぜないため"""
    m = t.__dict__.setdefault("_beyond", {})
    if j not in m:
        o = j[:-2] + {".L": ".R", ".R": ".L"}.get(j[-2:], ""); w = np.zeros(t.n)
        if j.endswith((".L", ".R")) and o in rig.i:
            a = rig.i[o]
            while rig.p[a] >= 0 and rig.names[rig.p[a]].endswith(o[-2:]): a = rig.p[a]
            u = np.zeros(len(rig.p), bool); u[a] = True
            for c in range(a + 1, len(rig.p)): u[c] |= rig.p[c] >= 0 and u[rig.p[c]]
            w[t.g] = sum((np.asarray(v, float) for b, v in t.part.W.items() if b in rig.i and u[rig.i[b]]), np.zeros(len(t.V)))
        m[j] = w > .5
    return m[j]


def measure(tp, rig, secs, pose, n, A, LIM):
    """1部品の、関節ごとの断面積の比と辺の伸び。A: 位置でまとめた点"""
    t = tp[n]; area, edge = [], []
    for s in secs:
        if s["part"] == n and s["joint"] in pose.joints: a, c = loop_area(s["sec"], A); area.append(dict(joint=s["joint"], at=s["at"], part=n, ratio=float(a / s["area"]), p=c, size=float(np.sqrt(s["area"])), lines=lines(s["sec"], A)))
    if not pose.twist:       # M24：関節のまわり全体。曲げの内側も外側も入れる
        E = t.quad_edges if t.all_edges is None else t.all_edges; drawn = None if t.all_edges is None else np.isin(E[:, 0] * (t.n + 1) + E[:, 1], t.E[:, 0] * (t.n + 1) + t.E[:, 1]); a, b = t.P[E[:, 0]], t.P[E[:, 1]]; l0 = np.linalg.norm(a - b, axis=1); mid = (a + b) / 2; q = np.linalg.norm(A[E[:, 0]] - A[E[:, 1]], axis=1) / np.maximum(l0, 1e-9)
        for j in pose.joints:
            r = girth(secs, rig, j, n); i = np.flatnonzero((np.linalg.norm(mid - rig.H[rig.i[j]], axis=1) < LIM["reach"] * r) & (l0 > 1e-4) & ~beyond(t, rig, j)[E].all(1))
            if len(i) < 8: continue
            v = float(np.quantile(q[i], .995)); w = i[q[i].argmax()]; h = i[q[i] >= min(v, q[w])]; edge.append(dict(joint=j, part=n, drawn=float(np.quantile(q[i][drawn[i]], .995)) if drawn is not None and drawn[i].sum() >= 8 else None, ratio=v, most=float(q[w]), p=A[E[w]].mean(0), rest=mid[w], lines=A[E[h]].transpose(1, 0, 2), size=float(max(r, 3 * l0[w])), edges=len(i)))
    return area, edge


def run_pose(tp, rig, skin, secs, base, pose, LIM):
    """1つの姿勢。補正を効かせた形で全部を調べ、補正なしの形では断面積と伸びと裏返りの数だけを出す"""
    parts = {n: t.part for n, t in tp.items()}; D, P = skin.solve(pose); V = {n: skin.move(p, D, P, pose.all) for n, p in parts.items()}; r = dict(name=pose.name, group=pose.group, t=pose.t, flip=[], flip_in=[], tear=[], gap=[], cross=[], cross_in=[], touch=[], area=[], edge=[], area_raw=[], edge_raw=[]); lab = {}; F = []; raw = 0; wide = 0.; smax = 0.; smin = 9.; tree = Lazy(tp, V); soft = {n: skin.share(n, LIM["sway_bones"])[tp[n].part.T].mean(1) > .5 if n in skin.A else np.zeros(len(tp[n].part.T), bool) for n in tp}; fixed = bool(pose.fix) and any(k in p.keys for k in pose.fix for p in parts.values()); nf = [0, 0]
    for n, t in tp.items():
        if n not in skin.A: lab[n] = np.full(len(t.G), -1); continue
        mb = skin.main(n); lab[n] = skin.label(n, t.part.T, D); f = np.flatnonzero(lab[n] < 0)
        if pose.all: d = np.any([np.abs(np.asarray(t.part.keys[k])).max(1) > 1e-7 for k in pose.all if k in t.part.keys] or [np.zeros(len(t.V), bool)], 0); lab[n] = np.where(d[t.part.T].any(1), -1, lab[n]); f = np.flatnonzero(lab[n] < 0)
        if not len(f) or t.laid: continue
        T = t.part.T; loose = np.zeros(t.n, bool); loose[t.G[soft[n]].ravel()] = True; N0 = np.einsum("fab,fb->fa", D[mb[T]].mean(1), t.N); u, a = turned(t, N0, V[n]); u = np.flatnonzero(u & ~soft[n])
        if len(u):       # 裏の側が外から見えるか。表だけが見える面は、折れ目の底で向きが変わっただけ
            q = V[n][T[u]]; c = q.mean(1); m = unit(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])); s = visible(tree, c, -m, 5e-5); nf[0] += int(s.sum()); nf[1] += int((~s).sum())
            for sel, key, nt in ((s, "flip", "裏が外から見える"), (~s, "flip_in", "折れ目の中")): r[key] += [dict(x, note=nt) for x in tag(spots(c[sel], .01, a[u[sel]] + 1e-9, u[sel]), n)]
        q, dl, A = stretch(t, V[n]); l0 = np.maximum(np.linalg.norm(t.P[t.E[:, 0]] - t.P[t.E[:, 1]], axis=1), 1e-9); long_ = l0 > 5e-4; smax = max(smax, float(q[long_].max()) if long_.any() else 0); smin = min(smin, float(q[long_].min()) if long_.any() else 9); b = np.flatnonzero((q > LIM["tear"]) & (dl * 1000 > LIM["tear_mm"]) & ~loose[t.E].any(1)); r["tear"] += [dict(x, lines=A[t.E[b]].transpose(1, 0, 2), note=f"最大 {q[b].max():.1f}倍") for x in tag(spots(A[t.E[b]].mean(1) if len(b) else [], .015, dl[b]), n)]
        g = gaps(t, V[n]); g0 = gaps(t, t.V); b = np.flatnonzero((g - g0) * 1000 > LIM["gap_mm"]); wide = max(wide, float((g - g0).max())); r["gap"] += tag(spots(V[n][b], .01, g[b]), n); a, e = measure(tp, rig, secs, pose, n, A, LIM); r["area"] += a; r["edge"] += e
        if fixed: W = skin.move(t.part, D, P, pose.keys); raw += int(turned(t, N0, W)[0].sum()); B = np.zeros((t.n, 3)); B[t.g] = W; a, e = measure(tp, rig, secs, pose, n, B, LIM); r["area_raw"] += a; r["edge_raw"] += e
    nc = dict(cross=0, cross_in=0, touch=0, touch_seen=0); deep = 0.; hits, mm = seen(tp, V, crosses(tp, V, lab, base, skip=soft), tree=tree, most=4000)
    for n, m, c, k, v in hits:
        i, j = c["i"][k], c["j"][k]; X = (c["p0"][k] + c["p1"][k]) / 2
        if n in skin.A and m in skin.A: J0, S0, n0 = natural(rig, pose, tp[n], skin.main(n), i); J1, S1, n1 = natural(rig, pose, tp[m], skin.main(m), j); ok = (J0 >= 0) & (J0 == J1) & ((S0 != S1) | (n0 & n1)); ok |= (n == m) & (limbs(rig, pose, skin.main(n)[tp[n].part.T[i, 0]]) != limbs(rig, pose, skin.main(m)[tp[m].part.T[j, 0]]))
        else: ok = np.zeros(len(i), bool)
        for sel, key, nt in ((~ok & v, "cross", "外から見える交差"), (~ok & ~v, "cross_in", "隠れた交差"), (ok, "touch", "接触とみなした所")):
            if sel.any(): r[key] += [dict(x, other=m, note=nt) for x in tag(spots(X[sel], .015, c["length"][k][sel] + 1e-6, i[sel]), n)]; nc[key] += int(sel.sum())
        nc["touch_seen"] += int((ok & v).sum()); deep = max(deep, float(c["depth"][k][ok].max()) if ok.any() else 0.)
    r.update(flips=nf[0], flips_hidden=nf[1], flips_raw=raw if fixed else None, corrected=fixed, stretch=[round(smin, 3), round(smax, 3)] if smax else None, gap_mm=round(wide * 1000, 3), crossing=nc["cross"], crossing_hidden=nc["cross_in"], sway={n: int(x.sum()) for n, x in soft.items() if x.any()}, touching=nc["touch"], touching_seen=nc["touch_seen"], touch_depth_mm=round(deep * 1000, 2)); return r


HINGE = re.compile(r"^(Forearm|LowerLeg|[A-Z][a-z]+[23])(\.|$)"); BALL = re.compile(r"^(UpperArm|UpperLeg|(Thumb|Index|Middle|Ring|Little)1)(\.|$)")


def check_poses(tp, rig, base, poses=None, workers=8, pre=None, lim=None):
    """M20〜M24。戻り値 (項目, 姿勢ごとの結果, 姿勢の一覧)"""
    parts = {n: t.part for n, t in tp.items()}; skin = Skin(parts, rig); LIM = merge(lim); poses = standard(rig, LIM["angles"]) if poses is None else poses
    if not skin.A or not poses: return [item("M20", M, "ポーズの検査", NA, cause="骨で動く部品か、骨の名前が合う姿勢が無い")], [], []
    if pre and ("pose", len(poses) - 1) in pre: R = [pre["pose", i] for i in range(len(poses))]
    else:
        secs = sections(tp, skin, rig, sorted({j for p in poses for j in p.joints}))
        with ThreadPoolExecutor(workers) as ex: R = list(ex.map(lambda p: run_pose(tp, rig, skin, secs, base, p, LIM), poses))
    pk = lambda key, n=12: top([dict(x, pose=i) for i, r in enumerate(R) for x in r[key]], n); s = lambda k: sum(r[k] or 0 for r in R); wst = lambda k: "、".join(f"{r['name']} {r[k]}" for r in sorted(R, key=lambda r: -r[k])[:3] if r[k]); out = []; idle = list(dict.fromkeys(r["group"] for r in R if r["stretch"] is None)); lost = "、".join(idle); fx = any(r["corrected"] for r in R)
    state = "姿勢の補正を効かせた状態" if fx else "補正は渡されていない"
    a, b = s("flips"), s("flips_hidden"); out.append(item("M20", M, "動かしたときの面の裏返り", NG if a else EYE if b else OK, a, "面（裏が外から見える所、全姿勢の合計）", "外から見える所は 0", pk("flip", 8) + pk("flip_in", 6), (f"見える裏返りが多い姿勢: {wst('flips')}。重みの急な切れ目か、折れ目の列が足りない所。" if a else "") + (f"折れ目の中など、裏が外から見えない所に {b} 面（{wst('flips_hidden')}）" if b else ""), "曲げから見込んだ向きと100度ほど逆になり、隣と折り重なった面を探し、裏の側が外から見える物を不合格にする。見えるかどうかは48方向の光線の推定" + (f"。動く面が無く、試せていない姿勢: {lost}" if lost else ""), hidden=b, uncorrected=s("flips_raw") if fx else None, state=state, untested=idle))
    a, b, c, y = s("crossing"), s("crossing_hidden"), s("touching"), R[0]["sway"]; out.append(item("M21", M, "動かしたときの交差", NG if a else EYE if b + c or y else OK, a, "組の面（外から見える所、全姿勢の合計）", "外から見える交差は 0", pk("cross", 8) + pk("cross_in", 4) + pk("touch", 8), (f"見える交差が多い姿勢: {wst('crossing')}。" if a else "") + (f"隠れた交差 {b} 組（{wst('crossing_hidden')}）。" if b else "") + (f"接触とみなした所 {c} 組、うち外から見える所 {s('touching_seen')} 組（{wst('touching')}）。突き抜けていないか寄りの図で見る。" if c else "") + (f"揺れる骨で動く {sum(y.values())} 面（{'・'.join(y)}）は、骨を止めた仮の位置なので、裏返り・伸び・交差を調べない。揺らした後の形は、動きの検査（halo motion-audit、halo sew --sway、halo hair --sway）で見る" if y else ""), "接触かどうかは、曲げた関節からの距離と、別の手足どうしかで推定する。深さは面の大きさまでしか測れないので、突き抜けは図で決める。休止で交わっていた所は数えない", hidden=b, sway=y, contact=c, contact_seen=s("touching_seen"), contact_depth_mm=max(r["touch_depth_mm"] for r in R), state=state))
    def pair(r, key, a): return next((x["ratio"] for x in r[key + "_raw"] if x["joint"] == a["joint"] and x["part"] == a["part"] and x.get("at") == a.get("at")), None)
    def areas(sel, lim, id, name):
        A = [dict(a, pose=i, raw=pair(r, "area", a)) for i, r in enumerate(R) if sel(poses[i]) for a in r["area"]]
        if not A: return item(id, M, name, NA, cause="切り口を作れる関節が無い（輪が閉じていない、または骨の名前が違う）")
        A.sort(key=lambda a: a["ratio"]); b = [a for a in A if a["ratio"] < lim]; pc = lambda v: None if v is None else round(v * 100, 1); rw = [a["raw"] for a in A if a["raw"] is not None]; w = [dict(p=a["p"], size=a["size"] * 1.6, count=1, amount=1 - a["ratio"], part=a["part"], pose=a["pose"], lines=a["lines"], note=f"{a['joint']} {pc(a['ratio'])}%" + (f"（補正なし {pc(a['raw'])}%）" if a["raw"] is not None else "")) for a in b[:12]]
        return item(id, M, name, NG if b else OK, pc(A[0]["ratio"]), "%（最小）", f"{lim * 100:g}% 以上", w, "" if not b else f"{len(b)} か所が下回る。最小は {R[A[0]['pose']]['name']} の {A[0]['joint']}（位置 {A[0]['at']:+g}）。骨の位置、折れ目、重みの広がり、補助の骨、補正の形の順に見直す", "休止の切り口の輪を材料に固定して、動いた後の面積（向きを持つ面積）を測る。斜めに折れた輪は小さめに出る。肩・股・指の付け根は、胴や手の側で輪にならないので先の側だけを測る", uncorrected=pc(min(rw)) if rw else None, state=state, table=[dict(pose=R[a["pose"]]["name"], joint=a["joint"], at=a["at"], part=a["part"], percent=pc(a["ratio"]), uncorrected=pc(a["raw"])) for a in A[:60]])
    out += [areas(lambda p: p.unit == "度" and 80 <= abs(p.t) <= 95 and not p.twist, LIM["area90"], "M22", "90度での断面積"), areas(lambda p: p.top, LIM["area_max"], "M23", "上限の角度での断面積")]
    # M24：90度の姿勢。90度まで曲げない関節は、その上限で見る
    full = {j for p in poses if p.unit == "度" and not p.twist and 80 <= abs(p.t) <= 95 for j in p.joints}
    judged = lambda p, j: p.unit == "度" and (80 <= abs(p.t) <= 95 or (j not in full and p.top))
    E = []
    for i, r in enumerate(R):
        p = poses[i]
        for e in r["edge"]:
            l = LIM["stretch90"] if HINGE.match(e["joint"]) else LIM["stretch_ball"] if BALL.match(e["joint"]) else None
            if l: x = next((x for x in r["edge_raw"] if x["joint"] == e["joint"] and x["part"] == e["part"]), None); E.append(dict(e, pose=i, limit=l, over=e["ratio"] / l, raw=x and x["ratio"], raw_most=x and x["most"], judged=judged(p, e["joint"])))
    E.sort(key=lambda e: -e["over"]); others = [e for e in E if not e["judged"]]; E = [e for e in E if e["judged"]]; far = [e for e in others if e["over"] > 1]; b = [e for e in E if e["ratio"] > e["limit"]]; big_ = [e for e in E if e["ratio"] <= e["limit"] and e["most"] > LIM["stretch_look"]]; hi = max(E, key=lambda e: e["most"], default=None); f2 = lambda v: None if v is None else round(v, 2); w = [dict(p=e["p"], size=e["size"] * 1.5, count=e["edges"], amount=e["ratio"], part=e["part"], pose=e["pose"], lines=e["lines"], note=f"{e['joint']} {e['ratio']:.2f}倍・最大{e['most']:.2f}" + (f"（補正なし {e['raw']:.2f}）" if e["raw"] else "") + (f"（描いている面だけ {e['drawn']:.2f}）" if e["drawn"] else "")) for e in b[:10] + big_[:4] + far[:4]]
    out.append(item("M24", M, "90度での辺の伸び", NA if not E else NG if b else EYE if big_ or far else OK, f2(E[0]["ratio"]) if E else None, "倍（99.5%の値。基準にいちばん遠い関節）", f"肘・膝・指の中と先 {LIM['stretch90']:g} 倍、肩・股・指の付け根 {LIM['stretch_ball']:g} 倍以下", w, "" if not E else (f"{len(b)} か所が超える。" + "、".join(f"{e['joint']} {e['ratio']:.2f}" for e in b[:6]) + "。" if b else "") + f"最大は {R[hi['pose']]['name']} の {hi['joint']} {hi['most']:.2f}倍" + (f"。服で隠した面も含めて測った。描いている面だけの最大は {max(e['drawn'] for e in E if e['drawn']):.2f}倍" if any(e["drawn"] for e in E) else "") + (f"。基準内でも最大が {LIM['stretch_look']:g} 倍を超える所 {len(big_)}。寄りの図で見る" if big_ else "") + (f"。90度以外の姿勢で同じ値を超える所 {len(far)}（合否には入れない。最大は {R[far[0]['pose']]['name']} の {far[0]['joint']} {far[0]['ratio']:.2f}倍）" if far else ""), f"関節の中心から、太さの半径の {LIM['reach']:g} 倍までの辺を全部測る。四角面の一覧が無いときは、三角に割った斜めの辺も入る", most=f2(hi["most"]) if hi else None, most_at=dict(pose=R[hi["pose"]]["name"], joint=hi["joint"], part=hi["part"], p=hi["p"], rest=hi["rest"]) if hi else None, state=state, table=[dict(pose=R[e["pose"]]["name"], joint=e["joint"], part=e["part"], ratio=f2(e["ratio"]), most=f2(e["most"]), limit=e["limit"], uncorrected=f2(e["raw"]), uncorrected_most=f2(e["raw_most"]), p=e["p"], edges=e["edges"]) for e in E[:60]], other_poses=[dict(pose=R[e["pose"]]["name"], joint=e["joint"], ratio=f2(e["ratio"]), most=f2(e["most"]), uncorrected=f2(e["raw"])) for e in others[:40]]))
    cg, ct = (sum(len(r[k]) for r in R) for k in ("gap", "tear")); c = cg + ct; out.append(item("X07", M, "動かしたときの裂けと伸びすぎ", OK if not c else NG, c, "か所", f"切れ目の開き {LIM['gap_mm']}mm 以下、3倍かつ5mmを超えて伸びる辺 0", pk("gap") + pk("tear"), "" if not c else (f"切れ目の開き {cg} か所。切れ目の両側で重みが違う。" if cg else "") + (f"伸びすぎ {ct} か所（面はつながっている）。隣の点が別の骨に付いているか、動きを受ける列が足りない" if ct else ""), opened=cg, stretched=ct, worst_gap_mm=max(r["gap_mm"] for r in R)))
    out += [item("Q26", Q, "曲げた輪郭", EYE, cause="姿勢の図で、肘・膝・指の角とくびれを見る"), item("Q27", Q, "動きの途中", EYE, cause="途中の角度の図で、急なふくらみと折れ目の移動を見る")]; return out, R, poses


# ---- 表情 ----
MIX = [("E01", "両目を閉じる", dict(eyeBlinkLeft=1, eyeBlinkRight=1)), ("E01", "左目を閉じる", dict(eyeBlinkLeft=1)), ("E01", "右目を閉じる", dict(eyeBlinkRight=1)),
       ("E02", "あ", dict(jawOpen=.8)), ("E02", "い", dict(jawOpen=.15, mouthStretchLeft=.6, mouthStretchRight=.6, mouthSmileLeft=.3, mouthSmileRight=.3)), ("E02", "う", dict(jawOpen=.15, mouthPucker=.9)), ("E02", "え", dict(jawOpen=.4, mouthStretchLeft=.4, mouthStretchRight=.4)), ("E02", "お", dict(jawOpen=.5, mouthFunnel=.7)),
       ("E03", "笑顔", dict(mouthSmileLeft=.8, mouthSmileRight=.8, cheekSquintLeft=.6, cheekSquintRight=.6)), ("E04", "怒り", dict(browDownLeft=1, browDownRight=1, eyeSquintLeft=.4, eyeSquintRight=.4, mouthFrownLeft=.5, mouthFrownRight=.5)), ("E04", "悲しみ", dict(browInnerUp=1, mouthFrownLeft=.7, mouthFrownRight=.7)), ("E04", "驚き", dict(eyeWideLeft=1, eyeWideRight=1, browInnerUp=.7, browOuterUpLeft=.8, browOuterUpRight=.8, jawOpen=.5)),
       ("E05", "笑顔＋あ", dict(mouthSmileLeft=.8, mouthSmileRight=.8, jawOpen=.8)), ("E05", "笑顔＋閉じ目", dict(mouthSmileLeft=.8, mouthSmileRight=.8, eyeBlinkLeft=1, eyeBlinkRight=1))]


def run_face(tp, base, LIM, id, name, w, s, rest_tree=None):
    keys = {k: v * s for k, v in w.items()}; r = dict(id=id, name=name, s=s, flip=[], cross=[], gap=[], tear=[], pairs=[]); V, lab = {}, {}; nf = 0; lo, hi, gm = 9., 0., 0.; moved = False
    for n, t in tp.items():
        p = t.part; d = [np.asarray(p.keys[k]) * v for k, v in keys.items() if k in p.keys]
        if not d:
            V[n] = p.V; lab[n] = np.zeros(len(p.T), int); continue
        d = sum(d); V[n] = p.V + d; mv = np.abs(d).max(1) > 1e-7
        if not mv.any():
            lab[n] = np.zeros(len(p.T), int); continue
        moved = True; lab[n] = np.where(mv[p.T].any(1), -1, 0)
        if t.laid: continue
        u, a = turned(t, t.N, V[n]); u = np.flatnonzero(u); nf += len(u); r["flip"] += tag(spots(V[n][p.T[u]].mean(1), .003, a[u] + 1e-10, u), n)
        q, dl, A = stretch(t, V[n]); l0 = np.linalg.norm(t.P[t.E[:, 0]] - t.P[t.E[:, 1]], axis=1); k = l0 > 3e-4
        if k.any(): lo, hi = min(lo, float(q[k].min())), max(hi, float(q[k].max()))
        g = gaps(t, V[n]) - gaps(t, t.V); b = np.flatnonzero(g * 1000 > LIM["gap_mm"]); gm = max(gm, float(g.max())); r["gap"] += tag(spots(V[n][b], .004, g[b]), n)
    nc = nv = 0
    if moved:
        hits, vis = seen(tp, V, crosses(tp, V, lab, base), tree=None)
    else:
        hits, vis = [], 0.
    for n, m, c, k, v in hits:
        X = (c["p0"][k] + c["p1"][k]) / 2; L = c["length"][k]; ok = (c["depth"][k] > 2e-5) | c["flat"][k]; nc += int(ok.sum()); ok &= v; nv += int(ok.sum()); r["pairs"].append(dict(a=n, b=m, crossing=len(k), visible=int(ok.sum()), visible_mm=round(float(L[ok].sum()) * 1000, 2), depth_mm=round(float(c["depth"][k].max()) * 1000, 3))); r["cross"] += [dict(x, other=m) for x in tag(spots(X[ok], .004, L[ok] + 1e-7, c["i"][k][ok]), n)]
    r.update(flips=nf, crossing=nc, visible=nv, crossing_mm=round(vis, 2), stretch=[round(lo, 3), round(hi, 3)] if hi else None, gap_mm=round(gm * 1000, 3)); return r


def matcher(skip, heads=()):
    """表情ではないキーの見分け。skip: 名前の列（終わりが * なら、その頭で始まる物全部）か、名前 → 真偽 の関数"""
    if callable(skip): return lambda k: bool(skip(k)) or k.startswith(tuple(heads))
    L = [skip] if isinstance(skip, str) else list(skip or ()); full = {x for x in L if not x.endswith("*")}; head = tuple(x[:-1] for x in L if x.endswith("*")) + tuple(heads); return lambda k: k in full or k.startswith(head)


def names(tp): return list(dict.fromkeys(k for t in tp.values() for k in t.part.keys))


def helper_keys(tp, rule, have):
    """補助の表情キー → 効かせる元のキーの組。have のキーを1つずつ・2つずつ 1 にして rule に通し、新しく出てきたキーを補助とみなす（3つ以上がそろって初めて効く物は見つからない）"""
    if rule is None: return {}
    every, H = set(names(tp)), {}
    def ask(q):
        for k, v in rule({a: 1. for a in q}).items():
            if k in every and k not in q and abs(float(np.ravel(v)[0])) > 1e-6 and not any(set(o) <= set(q) for o in H.get(k, ())): H.setdefault(k, []).append(q)
    for a in have: ask((a,))
    for i, a in enumerate(have):
        for b in have[i + 1:]: ask((a, b))
    return H


def face_jobs(tp, mixes=None, singles=True, lim=None, skip=(), rule=None):
    """試す表情の一覧。割合と、試さない名前は limits で決める。補助のキーは、rule が決める組と量で試す（skip に名前があっても試す）。単独の形は "単独" の印を付けて別に記録する"""
    LIM = merge(lim); no = matcher(skip, LIM["skip_keys"])
    have = [k for k in names(tp) if not no(k)]; help_ = helper_keys(tp, rule, have); have = [k for k in have if k not in help_]; jobs = []; miss = []
    for id, n, w in MIX if mixes is None else mixes:
        lack = [k for k in w if k not in have]
        if lack: miss.append(f"{n}（{', '.join(lack[:3])}）")
        else: jobs += [(id, n, w, s) for s in LIM["steps"]]
    if singles: jobs += [("E00", k, {k: 1.}, s) for k in have for s in LIM["single_steps"]]
    for k, L in help_.items():
        for q in L:
            if any(a in help_ for a in q): continue
            for v in product(LIM["single_steps"], repeat=len(q)): jobs.append(("E00", f"{k}（{'・'.join(f'{a} {x * 100:g}%' for a, x in zip(q, v))}）", {a: float(np.ravel(x)[0]) for a, x in rule(dict(zip(q, v))).items()}, 1.))
        if singles: jobs += [("単独", k, {k: 1.}, s) for s in LIM["single_steps"]]
    return jobs, miss


def check_faces(tp, base, mixes=None, singles=True, workers=8, pre=None, lim=None, jobs=None):
    lim = merge(lim); jobs, miss = jobs or face_jobs(tp, mixes, singles, lim)
    if not jobs: return [item("E00", M, "表情の検査", NA, cause="表情を持つ部品が無いか、名前が合う表情が無い")], [], []
    if pre and ("face", len(jobs) - 1) in pre: R = [pre["face", i] for i in range(len(jobs))]
    else:
        with ThreadPoolExecutor(workers) as ex: R = list(ex.map(lambda j: run_face(tp, base, lim, *j), jobs))
    out = []; T = dict(E00="単位の形と、補助のキー", E01="目を閉じる", E02="あいうえお", E03="笑顔", E04="怒り・悲しみ・驚き", E05="組み合わせ")
    alone = [{a: r[a] for a in ("name", "s", "flips", "visible", "crossing_mm")} for r in R if r["id"] == "単独"]; worst = [r for r in alone if r["flips"] or r["visible"]]
    for id in sorted({j[0] for j in jobs} - {"単独"}):
        i = [k for k, r in enumerate(R) if r["id"] == id]; bad = [R[k] for k in i if R[k]["flips"] or R[k]["crossing"] or R[k]["gap"]]; w = lambda key: top([dict(x, face=k) for k in i for x in R[k][key]], 6); f, c, g = sum(R[k]["flips"] for k in i), sum(R[k]["crossing"] for k in i), sum(len(R[k]["gap"]) for k in i); sv = sum(R[k]["visible"] for k in i); bad.sort(key=lambda r: -(r["crossing_mm"] + r["flips"]))
        hard = f or g; out.append(item(id, M, f"表情：{T.get(id, id)}", NG if hard else EYE if sv or id == "E01" else OK, f"裏返り {f} 面・外から見える新しい交差 {sv} 組（隠れた所も入れて {c} 組）・裂け {g} か所", "", "0", w("flip") + w("cross") + w("gap"), "" if not bad else "多い所: " + "、".join(f"{r['name']} {r['s'] * 100:g}%" + (f"（裏返り{r['flips']}）" if r["flips"] else "") + (f"（見える交線 {r['crossing_mm']}mm）" if r["visible"] else "") for r in bad[:4]), "交差には、唇やまぶたが触れて閉じる所も入る。触れ合いか突き抜けかは寄りの図で見る。眼球の露出と形の良し悪しは数えていない" + (f"。補助のキーは実際に効く組み合わせで調べた。単独で 1 にすると崩れるが、その使い方は無いので合否に入れない: {'、'.join(dict.fromkeys(r['name'] for r in worst))}" if id == "E00" and worst else ""), **(dict(alone=alone) if id == "E00" and alone else {})))
    out.append(item("E09", Q, "表情の形と読みやすさ", EYE, cause="閉じ線、口角、感情の区別は図で見る" + (f"。名前が無く試していない表情: {'、'.join(miss)}" if miss else ""))); return out, R, jobs
