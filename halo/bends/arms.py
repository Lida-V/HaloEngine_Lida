# Copyright (c) 2026 Lida
"""手が、広がったスカートの布へ埋もれないように、腕を肩から外へ開く。揺れる骨の無い布（取り込んだ素体の衣装）用。

    base.json：{"arms": {"clear": ["Body_Skirt", …], "most": 30}}      clear 手がよける布の部品（裏地は書かなくてよい。外側の布を越えれば一緒に抜ける）、most 開く角度の上限 度

揺れる骨を持つスカートは、揺れを解いた後に halo/move/clearance.py が同じことをする。ここでよけるのは手だけ（広い袖は、垂れて布に重なるのが自然）。
骨の長さと、ひじ・手首・指の曲がりは変えない。持ち物のあるカットは、握りを優先して動かさない"""
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter, maximum_filter1d
from scipy.sparse import csr_matrix, vstack
from scipy.spatial import cKDTree

from ..move.tools import X, rot

TOUCH = .012              # 手からこれより近い布があれば、よける m（身長 1.5 m の体で）
CELL = .012               # 肩からの前後・遠さを区切る升 m
GAP = .006                # よけた後の、布とのすき間 m
HOLD = .45                # 触れる前後も開いたままにする時間 秒。歩きの1振りより長くして、腕が開いたり閉じたりしないように
SOFT = .14                # 開き始め・終わりをならす時間 秒
SIDES = ("L", 1), ("R", -1)


def _rows(p, rig, u):
    """部品 p の点 u を、骨の行列（骨×4, 3）から求める疎行列"""
    r, q, d = [], [], []
    for n, w in p.W.items():
        w = np.asarray(w, float).ravel()[u]; j = np.flatnonzero(w > 0); i = rig.i[n]
        r.append(np.repeat(j, 4)); q.append(np.tile(i * 4 + np.arange(4), len(j))); d.append((w[j, None] * np.c_[p.V[u[j]] - rig.H[i], np.ones(len(j))]).ravel())
    return csr_matrix((np.concatenate(d), (np.concatenate(r), np.concatenate(q))), shape=(len(u), len(rig.names) * 4))


def _cloth(p, rig):
    """布の点と、面・辺のまん中（粗い面の間を手が抜けないように）"""
    m = _rows(p, rig, np.arange(len(p.V))); T = np.asarray(p.T); n = len(T); mix = lambda w: csr_matrix((np.tile(w, n), (np.repeat(np.arange(n), 3), T.ravel())), shape=(n, len(p.V))) @ m
    return vstack([m, *map(mix, ([1 / 3] * 3, [.5, .5, 0.], [0., .5, .5], [.5, 0., .5]))])


class Arms:
    """体と布の組。need で、コマごとに開く角度を出す"""
    def __init__(s, base, q):
        rig = s.rig = base.rig; s.unit = base.height / 1.5; s.most = np.radians(q.get("most", 30.)); s.chest = rig.i["UpperChest"]; s.cloth = vstack([_cloth(base.parts[n], rig) for n in q["clear"]]).tocsr(); s.sides = []
        for side, sign in SIDES:
            own = lambda n: s._under(rig.i[n]); hand = {rig.names[i] for i in own(f"Hand.{side}")}; rows = []
            for p in base.parts.values():
                if p.W and hand & set(p.W):
                    u = np.flatnonzero(sum(np.asarray(w, float).ravel() for n, w in p.W.items() if n in hand) > .5)
                    if len(u): rows.append(_rows(p, rig, u))
            s.sides.append((side, sign, rig.i[f"UpperArm.{side}"], own(f"UpperArm.{side}"), vstack(rows).tocsr()))

    def _under(s, top):
        own = {top}
        for i, p in enumerate(s.rig.p):
            if p in own: own.add(i)
        return sorted(own)

    def need(s, D, P):
        """D (骨,F,3,3)・P (骨,F,3) → {側: (F,) 手が布の外へ出る角度 rad}。触れていないコマは0"""
        out = {side: np.zeros(D.shape[1]) for side, *_ in s.sides}
        for f in range(D.shape[1]):
            M = np.concatenate((D[:, f].transpose(0, 2, 1), P[:, f, None]), 1).reshape(-1, 3); C = D[s.chest, f]; cloth = s.cloth @ M
            for side, sign, top, _, hand in s.sides:
                h = hand @ M
                t = TOUCH * s.unit; close = cloth[((cloth > h.min(0) - t) & (cloth < h.max(0) + t)).all(1)]
                if len(close) and np.isfinite(cKDTree(h).query(close, distance_upper_bound=t)[0]).any(): out[side][f] = _past((h - P[top, f]) @ C, (cloth - P[top, f]) @ C, sign, s.unit)
        return out

    def turn(s, D, P, angle):
        """肩から先をまとめて外へ回す → (D, P)"""
        D, P = D.copy(), P.copy(); C = D[s.chest]
        for side, sign, top, own, _ in s.sides:
            if angle[side].any():
                Q = C @ rot(X, sign * angle[side]) @ C.transpose(0, 2, 1); o = P[top].copy()
                for i in own: P[i] = o + np.einsum("fij,fj->fi", Q, P[i] - o); D[i] = Q @ D[i]
        return D, P


def _past(hand, cloth, sign, unit):
    """肩を通る前後の軸で回すとき、手の全部の点が、同じ通り道にある布のいちばん外を越える角度。軸からの遠さと前後の位置は、回しても変わらない"""
    cell = CELL * unit
    def polar(v): r = np.hypot(v[:, 1], v[:, 2]); return np.floor(v[:, 0] / cell).astype(int), np.floor(r / cell).astype(int), np.arctan2(sign * v[:, 1], -v[:, 2]), r
    x, r, a, _ = polar(cloth[cloth[:, 2] < -.10 * unit]); u, v, b, far = polar(hand); i, j = u.min() - 2, v.min() - 2; w, h = u.max() - i + 3, v.max() - j + 3; on = (x >= i) & (x < i + w) & (r >= j) & (r < j + h)
    if not on.any(): return 0.
    edge = np.full((w, h), -np.inf); np.maximum.at(edge, (x[on] - i, r[on] - j), a[on]); edge = maximum_filter(edge, 5, mode="constant", cval=-np.inf)[u - i, v - j]
    return max(0., float(np.max(edge - b + GAP * unit / far)))


def _ease(need, fps, loop):
    """触れる前から開き、離れてから戻す"""
    n = max(1, round(HOLD * fps)); mode = "wrap" if loop else "nearest"; n = min(n, (len(need) - 1) // 2) if loop else n; wide = maximum_filter1d(need, 2 * n + 1, mode=mode); return np.maximum(need, gaussian_filter1d(wide, SOFT * fps, mode=mode))


def clear(base, D, P, cuts, fps, props=(), loop=False):
    """cuts [(始まり, 終わり)] ごとに開く → (D, P, {側: {frames, max_deg, limited}})。書いていない素体は、そのまま返す"""
    q = (getattr(base, "info", None) or {}).get("arms")
    if not q or any(n not in base.parts for n in q["clear"]): return D, P, {}
    s = Arms(base, q); need = s.need(D, P); ang = {k: np.zeros(D.shape[1]) for k in need}; hard = dict.fromkeys(need, 0)
    for k, (a, b) in enumerate(cuts):
        if len(props) and props[k] is not None: continue
        for side, x in need.items():
            if x[a:b].any(): ang[side][a:b] = np.minimum(_ease(np.minimum(x[a:b], s.most), fps, loop), s.most); hard[side] += int((x[a:b] > s.most).sum())
    if not any(v.any() for v in ang.values()): return D, P, {}
    D, P = s.turn(D, P, ang); return D, P, {k: dict(frames=int((v > 1e-3).sum()), max_deg=round(float(np.degrees(v.max())), 1), limited=hard[k]) for k, v in ang.items() if v.any()}


def key(base):
    """clear の結果を決める入力の印。書いていない素体は None"""
    q = (getattr(base, "info", None) or {}).get("arms")
    if not q or any(n not in base.parts for n in q["clear"]): return None
    import hashlib, pickle
    h = hashlib.sha256(pickle.dumps((q, base.height, TOUCH, CELL, GAP, HOLD, SOFT), 5)); hand = {n for n in base.rig.names if any(x in n for x in ("Hand", "Thumb", "Index", "Middle", "Ring", "Little"))}
    for n, p in base.parts.items():
        if n in q["clear"] or hand & set(p.W or ()): h.update(pickle.dumps((n, p.V, p.T, p.W), 5))
    return h.digest()
