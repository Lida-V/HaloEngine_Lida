# Copyright (c) 2026 Lida
"""前後の比較。点の対応を確かめてから、直す範囲の中と外に分けて、形・UV・重み・表情の差を出す。"""
import numpy as np
from scipy.spatial import cKDTree
from ..core.geom import Tree
from .mesh import item, tag, top, M, OK, NG, EYE, NA
from .topo import spots
TOL = dict(V=1e-6, uv=1e-6, W=1e-4, keys=1e-6, col=1e-4, ink=1e-4)


def inside(region, name, part):
    """直す範囲に入る点。region: None（範囲なし＝全部が外）／{"p","r"} 球／{"lo","hi"} 箱／{"part": 名前, …} で部品を限る／
    {部品名: 点の番号か真偽の列}／関数 (名前, 部品) → 真偽／それらの列"""
    n = len(part.V); m = np.zeros(n, bool)
    if region is None: return m
    if callable(region): return np.asarray(region(name, part), bool)
    if isinstance(region, (list, tuple)):
        for r in region: m |= inside(r, name, part)
        return m
    if isinstance(region, str): return m | (region == name)
    if "part" in region and region["part"] != name: return m
    if "p" in region: return np.linalg.norm(part.V - np.asarray(region["p"], float), axis=1) <= region["r"]
    if "lo" in region: return ((part.V >= np.asarray(region["lo"])) & (part.V <= np.asarray(region["hi"]))).all(1)
    if "part" in region: return ~m
    if name in region: m[np.asarray(region[name])] = True
    return m


def match(a, b):
    """前の点 → 後の点。戻り値 (番号, 番号がそのまま使えるか, 説明)"""
    if len(a.V) == len(b.V) and a.T.shape == b.T.shape and np.array_equal(a.T, b.T): return np.arange(len(a.V)), True, "点の番号と面が同じ"
    f = lambda p: np.concatenate([p.V, (np.zeros((len(p.V), 2)) if p.uv is None else np.asarray(p.uv)[:, :2]) * .01], 1); d, i = cKDTree(f(b)).query(f(a)); why = "点の数が違う" if len(a.V) != len(b.V) else "点の数は同じだが、面の構成が違う"
    return i, False, why + "。いちばん近い点（位置とUV）で対応させた"


def weights(p, names): return np.stack([np.asarray(p.W.get(k, np.zeros(len(p.V))), float) for k in names], 1) if names else np.zeros((len(p.V), 0))


def compare_parts(A, B, region=None, tol=None):
    tol = TOL | (tol or {}); gone, new = [n for n in A if n not in B], [n for n in B if n not in A]; rows = []; acc = {k: dict(out=0, inn=0, worst=0., worst_in=0., w=[]) for k in ("V", "uv", "W", "keys", "col")}; bad = []; paint = {}; kd = {}
    for n in A:
        if n not in B: continue
        a, b = A[n], B[n]; i, same, why = match(a, b); R = inside(region, n, a); row = dict(part=n, points=[len(a.V), len(b.V)], faces=[len(a.T), len(b.T)], same_index=same, how=why, region_points=int(R.sum())); hot = np.zeros(len(a.V), bool)
        def put(key, d, lim):
            o = ~R & (d > lim); q = R & (d > lim); x = acc[key]; x["out"] += int(o.sum()); x["inn"] += int(q.sum()); x["worst"] = max(x["worst"], float(d[~R].max()) if (~R).any() else 0); x["worst_in"] = max(x["worst_in"], float(d[R].max()) if R.any() else 0); x["w"] += tag(spots(a.V[o], .01, d[o]), n); hot[o] = True; row[key] = dict(outside=int(o.sum()), inside=int(q.sum()), outside_max=float(d[~R].max()) if (~R).any() else 0., inside_max=float(d[R].max()) if R.any() else 0.)
        d = np.linalg.norm(b.V[i] - a.V, axis=1); put("V", d, tol["V"]); fit = np.ones(len(d), bool) if same else d <= tol["V"]
        if not same:
            sd = np.linalg.norm(Tree(b.V, b.T).near(a.V)[0] - a.V, axis=1); row["surface_outside_max"] = float(sd[~R].max()) if (~R).any() else 0.; row["unmatched_outside"] = int((~fit & ~R).sum()); bad.append(n)
        if a.uv is not None and b.uv is not None: put("uv", np.where(fit, np.abs(np.asarray(b.uv)[i, :2] - np.asarray(a.uv)[:, :2]).max(1), 0), tol["uv"])
        elif (a.uv is None) != (b.uv is None): put("uv", np.ones(len(a.V)), 0)
        k = sorted(set(a.W) | set(b.W))
        if k: put("W", np.where(fit, np.abs(weights(b, k)[i] - weights(a, k)).max(1), 0), tol["W"])
        g, h = [x for x in a.keys if x not in b.keys], [x for x in b.keys if x not in a.keys]; row["keys_removed"], row["keys_added"] = g, h; e = np.zeros(len(a.V))
        for x in a.keys:
            if x in b.keys: q = np.where(fit, np.linalg.norm(np.asarray(b.keys[x])[i] - np.asarray(a.keys[x]), axis=1), 0); kd[x] = max(kd.get(x, 0), float(q[~R].max()) if (~R).any() else 0); e = np.maximum(e, q)
        if a.keys or b.keys: put("keys", e, tol["keys"])
        c = np.zeros(len(a.V))
        for x, t in (("col", tol["col"]), ("ink", tol["ink"])):
            u, v = getattr(a, x), getattr(b, x)
            if u is not None and v is not None: w = np.abs(np.asarray(v, float)[i] - np.asarray(u, float)); c = np.maximum(c, np.where(fit, w if w.ndim == 1 else w.max(1), 0))
        put("col", c, tol["col"]); row["materials_same"] = [m.name for m in a.mats] == [m.name for m in b.mats] and (not same or np.array_equal(a.mat, b.mat)); rows.append(row); paint[n] = (R, hot)
    diff = any(x["out"] + x["inn"] for x in acc.values()) or gone or new or bad or any(r["keys_removed"] or r["keys_added"] or not r["materials_same"] for r in rows)
    out = [item("M05", M, "点の数・番号・面の構成", NG if bad or gone or new else OK, len(bad), "部品が違う", "0", cause="" if not (bad or gone or new) else "; ".join(filter(None, [f"構成が違う: {', '.join(bad)}" if bad else "", f"無くなった: {', '.join(gone)}" if gone else "", f"増えた: {', '.join(new)}" if new else ""])), limits="番号が違うと、点ごとの重み・表情・差分をそのまま使えない")]
    for k, id, nm, un, sc in (("V", "C01", "形", "mm", 1000), ("uv", "C02", "UV", "", 1), ("W", "C03", "骨の重み", "", 1), ("keys", "C04", "表情の動き", "mm", 1000), ("col", "C05", "頂点の色・線の太さ", "", 1)):
        x = acc[k]; miss = k == "keys" and any(r["keys_removed"] or r["keys_added"] for r in rows); out.append(item(id, M, f"{nm}：直す範囲の外", NG if x["out"] or miss else OK, round(x["worst"] * sc, 6), f"{un}（最大の差）".strip(), "0（丸めの分を除く）", top(x["w"]), "" if not (x["out"] or miss) else f"範囲の外で {x['out']} 点が変わった" + ("。表情の数が違う" if miss else ""), "対応が番号でない部品は、位置が合った点だけを比べる" if bad else "", outside_points=x["out"], inside_points=x["inn"], inside_max=round(x["worst_in"] * sc, 6)))
    return out, dict(identical=not diff, removed=gone, added=new, parts=rows, keys_outside_mm={k: round(v * 1000, 5) for k, v in sorted(kd.items(), key=lambda q: -q[1]) if v > tol["keys"]}), paint
