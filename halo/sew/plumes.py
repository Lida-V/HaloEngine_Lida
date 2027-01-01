# Copyright (c) 2026 Lida
"""小さい羽飾り（足首・髪留め・帽子）。羽根を1枚ずつ、付け根と先で書く。部品に steps の代わりに plumes を書く。

{"name": "足首の羽", "bone": "LowerLeg.L", "material": 布, "plumes": {
  "up": [x, y, z]                                              表の向き
  "list": [{"root": [前後, 左右, 高さ], "tip": [前後, 左右, 高さ], "width": 幅, "bow": そり, "bend": 上へのしなり}, …]   cm。後に書いた羽根ほど手前に重なる
  "step": 1.2                                                  1枚ごとの重なりの高さ mm
  "mirror": true, "color": {"body", "shade", "line"}}}
羽根の形は halo/deco/plume.py（頭と背中の羽と同じ）。"""
import numpy as np
from ..core.geom import Part, unit, weld
KEYS = {"up", "list", "step", "mirror", "color", "points", "tip"}


def make(d, mats, against=None):
    from ..deco.plume import blade, color, paint
    name, q = d["name"], d["plumes"]; bad = set(q) - KEYS
    if bad: raise ValueError(f"{name}: plumes: 知らない項目 {'、'.join(sorted(bad))}（使えるのは {'・'.join(sorted(KEYS))}）")
    up = unit(np.asarray(q["up"], float)); pal = {**dict(body="#fdfdff", shade="#cfd2ec", line="#a9acd2"), **q.get("color", {})}; body, shade, line = (color(pal[k]) for k in ("body", "shade", "line")); V, Q, N, C, o = [], [], [], [], 0
    for i, f in enumerate(q["list"]):
        x = set(f) - {"root", "tip", "width", "bow", "bend"}
        if x or not {"root", "tip", "width"} <= set(f): raise ValueError(f"{name}: 羽根 {i + 1}: 項目を直してください（{'、'.join(sorted(x)) or 'root・tip・width が要ります'}）")
        a, b = np.array(f["root"], float) / 100, np.array(f["tip"], float) / 100; L = np.linalg.norm(b - a); T = unit(b - a); S = np.cross(up, T); S = S if S[2] > 0 else -S; w = (1 - (1 - np.linspace(0, 1, q.get("points", 8))) ** 1.25)[:, None]; m = (a + b) / 2 + up * f.get("bow", .08) * L * 2 + S * f.get("bend", .06) * L * 2; P = (1 - w) ** 2 * a + 2 * w * (1 - w) * m + w * w * b + up * (i * q.get("step", 1.2) / 1000); B = blade(P, np.tile(up, (len(P), 1)), f["width"] / 100, tip=q.get("tip", .5), base=.55, belly=.45); V.append(B.V); Q.append(B.Q + o); N.append(B.N); C.append(paint(B.a, body, shade, line, cover=.18, dark=.6)); o += len(B.V)
    V, Q, N, C = np.concatenate(V), np.concatenate(Q), np.concatenate(N), np.concatenate(C)
    if q.get("mirror"): m = np.array([1, -1, 1.]); Q = np.r_[Q, Q[:, ::-1] + len(V)]; V, N, C = np.r_[V, V * m], np.r_[N, N * m], np.r_[C, C]
    T = np.stack([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]], 1).reshape(-1, 3); a = np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1) > 1e-12; T = T[a]; p = Part(name, V, T, mats, np.zeros(len(T), int)); p.N = N; p.col = C; p.weld = weld(V, 1e-7)
    for x in p.mats: x.vcol, x.color = True, (1, 1, 1)
    return p
