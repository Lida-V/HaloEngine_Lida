# Copyright (c) 2026 Lida
"""ほかの道具との受け渡し。線 1 本 ＝ 辞書 {path (n,3), width, thick, up (n,3), name}。
width は全幅、thick は全体の厚み。どちらも m で、数 1 つか点ごとの並び。先細りは房を作る側で掛ける。"""
import numpy as np
from ..core.geom import ss
from .build import Strands
from .lock import clear, make_lock
from .wire import curve, dice, normalize


def export(st):
    """ワイヤー 1 本ごとの線。向きは、そのワイヤーが入る房の断面の外向き"""
    out = []
    for w in st.doc["wires"]: q = st.get(w["group"]); p, r, _ = curve(w["points"], w["radius"] * st.doc["settings"]["scale"], q.n); g = next(g for g in st.doc["groups"] if g["id"] == w["group"]); out.append(dict(path=p, width=2 * r, thick=2 * r * g["flat"], up=q.U.copy(), name=w["group"]))
    return out


def build_lines(lines, head=None, settings=None, seed=1):
    """線の一覧 → 房の一覧。線 1 本を房 1 つにし、束は補わない。name は揺れの束の名前として残す"""
    d = normalize({"format": "halo-strand", "version": 1, "seed": seed, "settings": settings or {}}); S = d["settings"]; q = {k: S[k] for k in ("flat", "tip", "root", "clump", "wrap", "edge", "groove", "twist", "tilt", "jitter")}; out = []; n = S["rings"]
    for i, l in enumerate(lines):
        P = np.asarray(l["path"], float); m = len(P); wd, th = (np.broadcast_to(np.asarray(l[k], float), m) for k in ("width", "thick")); up = np.broadcast_to(np.asarray(l["up"], float), (m, 3))
        if P.shape != (m, 3) or m < 2 or not (np.isfinite(P).all() and np.isfinite(up).all() and (wd > 0).all() and (th > 0).all()): raise ValueError(f"線 {i}（{l.get('name')}）：path (n,3)・正の width と thick・up が要ります")
        d0 = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))] ; p, r, L = curve(P, wd / 2, n); at = lambda a: np.interp(np.linspace(0, 1, n), d0 / d0[-1], a); u = np.stack([at(up[:, k]) for k in range(3)], 1); id = f"{l.get('name') or '線'}/{i}"
        make = lambda x, r=r, L=L, u=u, t=at(th), id=id, l=l: make_lock(id, x, r[None], L, q, S["sides"], dice(seed, id), u, head and head.C, chain=l.get("name"), thick=t)
        out.append(clear(make, p[None], head, S["gap"], S["root_free"], L) if head else make(p[None]))
    return Strands(out, d)
