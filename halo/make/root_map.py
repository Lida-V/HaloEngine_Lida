# Copyright (c) 2026 Lida
"""髪の根元の地図と検査。房がどこから生え、根元が上の髪で覆われているかを見る。
頭を5つに分ける：A 前髪、B こめかみ、C1 頭頂の覆い、C2 後ろの中段、D うなじ（Lida の参考図「HAIR ROOT MAP」2026-12-26）。
根元が外から見える房は、毛先のように切り口が出る。覆いの下へ入れるか、頭の地まで沈める。

    r = root_map.check(base)      # [{"房", "地図", "見える根元 %", "頭から mm"}]"""
import numpy as np
from ..core.geom import Tree, unit
ZONES = {"A": "前髪", "B": "こめかみ", "C1": "頭頂の覆い", "C2": "後ろの中段", "D": "うなじ"}


def zone(p, L):
    """p (n,3) → 地図の記号。頭の中心から見た向きと高さで決める（目〜あご先＝1）"""
    c = np.asarray(L["head_center"], float); u = L["eye"][2] - L["chin"][2]; d = np.atleast_2d(p) - c; az = np.degrees(np.abs(np.arctan2(d[:, 1], d[:, 0]))); h = d[:, 2] / u
    return np.where((h > 1.15) & (az > 40) | (h > 1.45), "C1", np.where(az < 52, "A", np.where(az < 100, np.where(h > .95, "C1", "B"), np.where(h > .75, "C1", np.where(h > -.15, "C2", "D")))))


def check(base, name="Halo_Hair", near=.10, gap=.0025):
    """near: 根元とみなす長さの割合"""
    p = base.parts[name]; L = base.landmarks; c = np.asarray(L["head_center"], float); T = p.T; owner = p.piece[T[:, 0]]; others = [q for n, q in base.parts.items() if n != name and n not in getattr(base, "helpers", ()) and n.startswith(("Halo_", "Crown_"))]; V, F, O, o = [p.V], [T], [owner], len(p.V)
    for q in others: V.append(q.V); F.append(q.T + o); O.append(np.full(len(q.T), -1)); o += len(q.V)
    V, F, O = np.concatenate(V), np.concatenate(F), np.concatenate(O); tree = Tree(V, F); skin = Tree(base.face.V, base.face.T); out = []
    for i, n in enumerate(p.pieces):
        n = str(n)
        if n.startswith(("頭の地", "分け目", "編み込み", "後頭部")): continue
        m = np.flatnonzero(p.piece == i)
        if len(m) < 12: continue
        P = p.V[m]; far = np.linalg.norm(P - [c[0], c[1], c[2] + .06], axis=1); hi = P[:, 2] >= P[:, 2].max() - near * np.ptp(P[:, 2]); Q = P[hi]; d = unit(Q - [c[0], c[1], 0] * np.array([1, 1, 0]) - np.stack([0 * Q[:, 0], 0 * Q[:, 0], np.minimum(Q[:, 2], c[2] + .03)], 1)); t, f = tree.ray(Q + d * .25, -d, .25 + gap); own = (f >= 0) & (O[np.maximum(f, 0)] == i); see = own | (t > .25 - gap)
        e = np.linalg.norm(Q - skin.near(Q)[0], axis=1); z = zone(Q.mean(0), L)[0]; out.append(dict(房=n, 地図=f"{z} {ZONES[z]}", 見える根元=round(float(100 * see.mean())), 頭からmm=round(float(np.median(e)) * 1000, 1), 根元の高さmm=round(float(Q[:, 2].mean()) * 1000)))
    return out
