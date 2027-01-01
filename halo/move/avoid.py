# Copyright (c) 2026 Lida
"""髪がよける、付け足しの物（背中の羽・マント・背負った物など）の当たり。ふだんは使わない。

使うのは、hair.json の sway の組に "avoid" を書いた髪だけ：
    "sway": [{"name": "後ろ", …, "avoid": ["背中の羽"]}]      部品の名前の頭で選ぶ。書いていない組は、その物をすり抜ける
Python で組んだ列では、列の辞書に avoid を書く（chains[i]["avoid"] = ["背中の羽"]）。

体と服の当たり（surface.fields）は、これと関係なくいつも効く。体の骨に固く付いた物（背負った箱など）も服と同じに数えるので、書かなくてよい。
書く必要があるのは、自分の骨で動く物。背中の羽は、付け根が胸の骨に付いていても体の面には数えない（wing）。薄い物でもすり抜けないように、面のまわりへ1マスの厚みを持たせる。
背中と物の間が狭いと、髪がはさまれて裏返ることがある。使うときは `python -m halo hair <作品> --sway` の「折れ」を見る。
リダの背中の羽と髪は、当てない決まり（2026-12-29 Lida）。元の作りは M06（Gemini）"""
import re
import numpy as np
from .tools import *

EASE = .005      # 休止ですでに近い所は、その近さからさらにこれだけ許す。呼吸の揺れで押し返さないため（m）
WING = re.compile(r"^Wing\d+\.[LR]$")


def wing(p):
    """背中の羽か。名前か、羽の骨（Wing1.L など）で見分ける"""
    return p.name.startswith(("背中の羽", "WingL", "WingR")) or any(WING.match(b) for b in p.W)


def heads(chain):
    """列に書いた avoid を検査して返す"""
    v = chain.get("avoid") or ()
    if isinstance(v, str) or not all(isinstance(a, str) and a for a in v): raise ValueError(f"avoid は、よける部品の名前の頭を並べてください（今は {v!r}）")
    return tuple(v)


def chosen(base, names):
    """名前の頭が合う部品。髪そのものは選ばない"""
    return [p for n, p in base.parts.items() if p is not None and p.W and any(n.startswith(a) for a in names) and not all(m.role == "hair" for m in p.mats)]


def _filled(V, T, cell):
    """点に、大きい三角の中の点を足す。マスより粗い網目の物でも、面に穴が開かない"""
    A = V[T]; L = np.linalg.norm(A - A[:, [1, 2, 0]], axis=2).max(1); o = [V[np.unique(T)]] if len(T) else [V]
    for k in range(1, 7):      # 辺の長さがマスの 2^(k-1)〜2^k 倍の三角を、その細かさで埋める
        m = (L > cell * 2 ** (k - 1)) & ((L <= cell * 2 ** k) | (k == 6)); n = 2 ** k
        if m.any(): w = np.array([(i, j, n - i - j) for i in range(n + 1) for j in range(n + 1 - i)]) / n; o.append(np.einsum("sk,tkx->tsx", w, A[m]).reshape(-1, 3))
    return np.concatenate(o)


def plate(bone, S):
    """薄い板の点の群れから、1マスふくらませた距離の場を作る"""
    from scipy.ndimage import binary_closing, binary_dilation, distance_transform_edt, gaussian_filter
    from .surface import CELL, Field
    if len(S) < 50: return None
    lo = S.min(0) - CELL * 3; n = np.ceil((S.max(0) + CELL * 3 - lo) / CELL).astype(int) + 1
    if int(np.prod(n)) > 4_000_000: return None      # 1つの骨で約2m四方を超える物は、場にしない
    i = np.clip(np.round((S - lo) / CELL).astype(int), 0, n - 1); M = np.zeros(tuple(n), bool); M[i[:, 0], i[:, 1], i[:, 2]] = True; M = binary_dilation(binary_closing(M))      # 羽根のすき間を閉じ、1マスの厚みを持たせる
    return Field(bone, lo, gaussian_filter((distance_transform_edt(~M) - distance_transform_edt(M)) * CELL + CELL / 2 * np.where(M, 1, -1), .7))


def owner(rig, bone):
    """場を動かす骨。羽軸（Quill）は、親の羽の骨 Wing〜 へまとめる"""
    i = rig.i[bone]
    while i >= 0:
        if WING.match(rig.names[i]): return rig.names[i]
        i = rig.p[i]
    return bone


def fields(rig, base, names):
    """名前の頭 names に合う部品の場。それぞれ .of に部品の名前を持つ。同じ衣装のあいだは使い回す"""
    names = tuple(sorted(set(names)))
    if not names: return []
    from .surface import CELL
    keep = base.__dict__.setdefault("_avoid", {}); P = chosen(base, names); key = (names, tuple((p.name, len(p.V)) for p in P), len(rig.names))
    if key in keep: return keep[key]
    out = []
    for p in P:
        k = [b for b in p.W if b in rig.i]; name = [owner(rig, b) for b in k]; to = sorted(set(name)); d = np.array([to.index(n) for n in name])[np.argmax([p.W[b] for b in k], 0)]; own = np.array([bool(WING.match(n)) for n in to])[d]
        if own.any() and not own.all(): from scipy.spatial import cKDTree; d[~own] = d[own][cKDTree(p.V[own]).query(p.V[~own])[1]]      # 体の骨に付いた羽の付け根は、いちばん近い羽の骨へまとめる。別の場にすると、境目を髪が抜ける
        for j, b in enumerate(to):
            T = p.T[(d == j)[p.T].any(1)]
            if not len(T): continue
            f = plate(b, _filled(p.V, T, CELL))
            if f is not None: f.of = p.name; out.append(f)
    keep.clear(); keep[key] = out; return out


def report(base, chains):
    """avoid を書いた髪の組ごとに、よけている部品と、書いたのに見つからない名前"""
    o = {}
    for c in chains:
        if (h := heads(c)) and c.get("kind") == "hair": o[re.sub(r"^HairSway_|\d+(\.[LR])?_\d+$", "", c["bones"][0])] = dict(よける物=[p.name for p in chosen(base, h)], 見つからない=[a for a in h if not chosen(base, [a])])
    return o
