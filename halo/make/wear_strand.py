# Copyright (c) 2026 Lida
"""hair.py の房の一部を halo/strand の房に替える（比較試験用。既定では使わない）。"""
import numpy as np
from ..core.geom import *
from ..strand import Head, build
from ..strand.build import as_hair
from ..strand.lines import build_lines


def _dict(q, line, tone):
    """as_hair に足りない分を補う：毛先の線の細り（to_part と同じ式）、頭から離れる輪の番号、親の房のどこにあるか"""
    d = as_hair(q, tone); d["t"] = q.span[0] + (q.span[1] - q.span[0]) * q.t; d["ink"] = 1 - .7 * ss(.7, 1, q.t); d["chain"] = line["chain"]; p = line["path"]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; d["cut"] = int(round(s[line["cut"]] / s[-1] * (q.n - 1))) if line["chain"] else q.n - 1; return d


def swap(base, parts, how, seed=1, rings=22, sides=12):
    """parts の中の {"line": …}（まだ房になっていない線）を、strand の房にする。how: {種類: "lines" か "guide"}"""
    head = Head.of(base); mark = [i for i, p in enumerate(parts) if "line" in p]; new = {i: [] for i in mark}
    for kind, way in how.items():
        idx = [i for i in mark if parts[i]["line"]["kind"].startswith(kind)]; L = [parts[i]["line"] for i in idx]
        if way == "lines":      # 今と同じ線を1本1房で
            st = build_lines(L, head, {"rings": rings, "sides": sides}, seed)
            for i, l, q in zip(idx, L, st.locks): new[i] = [_dict(q, l, l["tone"])]
        else:                   # 太い房だけをワイヤーにし、中・小の束は strand が補う
            K = sorted((l["path"][-1, 1], i, l) for i, l in zip(idx, L) if l["kind"].endswith("/主")); G, W, own = [], [], {}
            for n, (_, i, l) in enumerate(K):
                s = np.linspace(0, len(l["path"]) - 1, 8).round().astype(int); G.append(dict(id=str(i), order=n % 2, flat=float(np.clip(np.max(l["thick"]) / np.max(l["width"]), .05, 1.2)))); W.append(dict(group=str(i), points=l["path"][s].tolist(), radius=(l["width"][s] / 2).tolist())); own[str(i)] = (i, l)
            st = build(dict(format="halo-strand", version=1, seed=seed, settings=dict(rings=rings, sides=sides, mid=1, small=2), groups=G, wires=W), head)
            for q in st.locks: i, l = own[q.id if q.parent is None else q.parent[0]]; new[i].append(_dict(q, l, l["tone"] * (.93 if q.level == "mid" else 1)))
    return [x for i, p in enumerate(parts) for x in (new[i] if i in new else [p])]
