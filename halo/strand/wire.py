# Copyright (c) 2026 Lida
"""ワイヤーの JSON。点は骨格の座標（正面 +X・左 +Y・上 +Z・m）、根元 → 毛先の順。"""
import copy, json, zlib
from pathlib import Path
import numpy as np
LEVELS = ("large", "mid", "small")
# 名前: (下限, 上限, 既定, 説明)。settings に書くと全体、groups の要素に書くとその房だけ
SHAPE = {
    "flat": (.05, 1.2, .24, "平たさ：厚み ÷ 幅"),
    "tip": (0, 1, .62, "毛先の細さ：0 は先だけ、1 は根元から細くなる"),
    "root": (.1, 1, .62, "根元の幅の割合"),
    "clump": (0, 1, .85, "集まり具合：同じ房のワイヤーが毛先へ寄る割合"),
    "wrap": (0, 1.5, .8, "断面を頭の丸みへ沿わせる割合"),
    "edge": (.6, 2.5, 1.25, "断面のふち：1 は楕円、大きいほど薄い"),
    "groove": (0, .6, .16, "毛流れの溝の深さ"),
    "twist": (-360, 360, 0, "根元から毛先までに足すねじれ 度"),
    "tilt": (-90, 90, 0, "根元の断面の傾き 度"),
    "jitter": (0, 1, .5, "ばらつき：溝・補う束の位置と長さ"),
}
SETTINGS = {
    "scale": (.2, 3, 1, "全部の太さの倍率"),
    "rings": (6, 96, 28, "根元 → 毛先の分割数"),
    "sides": (8, 48, 18, "断面の分割数（偶数）"),
    "gap": (0, .03, .0015, "頭の面から空ける距離 m"),
    "root_free": (0, .1, .012, "根元で頭の中へ入ってよい長さ m"),
    "layer": (0, .02, .0022, "重なりの順 1 つぶんの浮き m"),
    "mid": (0, 4, 1, "隣り合う大きな房の間へ補う中の束の数"),
    "mid_length": (.3, 1, .86, "中の束の長さ（両隣の房に対する割合）"),
    "max_gap": (0, .3, .075, "この距離より離れた房の間は補わない m"),
    "small": (0, 8, 2, "大きな房 1 つへ重ねる小の束の数"),
    "small_width": (.05, .6, .20, "小の束の幅（大きな房に対する割合）"),
    "stray": (0, .02, .003, "小の束が房の外へ出てよい距離 m"),
}


def _num(d, rules, where, fill):
    o = {}
    for k, (lo, hi, de, _) in rules.items():
        if k not in d:
            if fill: o[k] = de
            continue
        v = d[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi: raise ValueError(f"{where}.{k} は {lo}〜{hi} の数で書いてください（今は {v!r}）")
        o[k] = v
    return o


def _keys(d, ok, where):
    x = set(d) - set(ok)
    if x: raise ValueError(f"{where} に知らない項目があります：{', '.join(sorted(x))}")


def normalize(doc):
    """検査して既定値を埋めた写しを返す。間違いは場所つきの ValueError"""
    d = copy.deepcopy(doc); _keys(d, ("format", "version", "seed", "settings", "color", "groups", "wires", "note"), "一番上")
    if d.get("format") != "halo-strand" or d.get("version") != 1: raise ValueError('format は "halo-strand"、version は 1 です')
    s = d.get("settings", {}); _keys(s, [*SHAPE, *SETTINGS], "settings"); S = {**_num(s, SHAPE, "settings", True), **_num(s, SETTINGS, "settings", True)}
    for k in ("rings", "sides", "mid", "small"): S[k] = int(S[k])
    S["sides"] += S["sides"] % 2; G, W, gid, wid = [], [], set(), set()
    for i, g in enumerate(d.get("groups", [])):
        w = f"groups[{i}]"; _keys(g, ["id", "level", "order", "chain", "fill", *SHAPE], w); n = g.get("id")
        if not isinstance(n, str) or not n or n in gid: raise ValueError(f"{w}.id は重ならない文字にしてください")
        if g.get("level", "large") not in LEVELS: raise ValueError(f"{w}.level は {'・'.join(LEVELS)} のどれかです")
        o = g.get("order", 0)
        if isinstance(o, bool) or not isinstance(o, int) or not -20 <= o <= 20: raise ValueError(f"{w}.order は -20〜20 の整数です")
        gid.add(n); G.append({"id": n, "level": g.get("level", "large"), "order": o, "chain": g.get("chain"), "fill": bool(g.get("fill", True)), **{k: S[k] for k in SHAPE}, **_num(g, SHAPE, w, False)})
    for i, x in enumerate(d.get("wires", [])):
        w = f"wires[{i}]"; _keys(x, ("id", "group", "points", "radius"), w)
        if x.get("group") not in gid: raise ValueError(f"{w}.group「{x.get('group')}」が groups にありません")
        try: P = np.asarray(x["points"], float); r = np.broadcast_to(np.asarray(x.get("radius", .012), float), len(P)).copy()
        except Exception: raise ValueError(f"{w}：points は [x,y,z] の並び、radius は数か、点と同じ数の並びです") from None
        if P.ndim != 2 or P.shape[1] != 3 or len(P) < 2 or not np.isfinite(P).all(): raise ValueError(f"{w}.points は [x,y,z] が 2 点以上要ります")
        if (np.linalg.norm(np.diff(P, axis=0), axis=1) < 1e-4).any(): raise ValueError(f"{w}.points に、ほぼ同じ位置の続いた点があります")
        if not ((r > 0) & (r < .2)).all(): raise ValueError(f"{w}.radius は 0 より大きく 0.2 m より小さい数です")
        n = x.get("id", f"w{i}")
        if n in wid: raise ValueError(f"{w}.id「{n}」が重なっています")
        wid.add(n); W.append({"id": n, "group": x["group"], "points": P, "radius": r})
    for g in G:
        if not any(w["group"] == g["id"] for w in W): raise ValueError(f"房「{g['id']}」にワイヤーがありません")
    c = d.get("color", {}); return {"seed": int(d.get("seed", 1)), "settings": S, "color": {"root": c.get("root", "#8a6f86"), "tip": c.get("tip", "#d9a9b4")}, "groups": G, "wires": W}


def load(path): return json.loads(Path(path).read_text("utf8"))


def save(path, doc):
    """点 1 つを 1 行で書く。手で直しやすい形"""
    import re
    t = json.dumps(doc, ensure_ascii=False, indent=1); t = re.sub(r"\[\s+(-?[\d.e-]+),\s+(-?[\d.e-]+),\s+(-?[\d.e-]+)\s+\]", r"[\1, \2, \3]", t); Path(path).write_text(t + "\n", "utf8")


def curve(P, r, n):
    """制御点を通るなめらかな線を、長さで等分した n 点にする → (点, 半幅, 長さ)"""
    from scipy.interpolate import CubicSpline
    k = np.r_[0, np.cumsum(np.sqrt(np.linalg.norm(np.diff(P, axis=0), axis=1)))]; u = np.linspace(0, k[-1], max(200, n * 8)); q = CubicSpline(k, P, bc_type="natural")(u) if len(P) > 2 else np.stack([np.interp(u, k, P[:, a]) for a in range(3)], 1)
    from scipy.interpolate import PchipInterpolator
    w = PchipInterpolator(k, r)(u); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; s = np.linspace(0, d[-1], n); return np.stack([np.interp(s, d, q[:, a]) for a in range(3)], 1), np.interp(s, d, w), d[-1]


def dice(seed, name):
    """房ごとに独立した乱数。ほかの房を足し引きしても変わらない"""
    return np.random.default_rng([seed & 0xffffffff, zlib.crc32(name.encode("utf8"))])
