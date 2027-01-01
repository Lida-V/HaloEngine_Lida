# Copyright (c) 2026 Lida
"""布を1枚作る。作品の models/*.json の部品に、steps の代わりに cloth を書く。

{"name": "段2", "bone": "Pelvis", "materials": [表の材質, 裏の材質], "cloth": {
  "rings": [[[角度, 半径, 高さ], …], …]   土台の面。縫い目から裾まで、上から順に2段以上の輪（m）。角度 0 正面・90 左・180 後ろ・270 右。どの輪も同じ角度の範囲で書く
  "mirror": true                        0〜180 度だけ書いて、反対側へ写す
  "center": [0, 0]                      輪の中心（前後, 左右）
  "folds": [{"view": 180, "x": [-15, -5], "low": 50.5, "depth": 21, "round": 70, …}, …]   絵で読んだひだ（下の表）
  "auto": {"width": 68, "seed": 1, "depth": [18, 30], "round": [68, 100]}                 絵で読まなかった所を埋めるひだ。false で埋めない（平らな布）
  "edge": {"kind": "wave", "height": 9, "width": 27}   裾の形。wave 丸い波・point とがり・plain まっすぐ。height と width は mm。half を true にすると、後ろのまん中（180度）が波の谷でなく山になる
  "bulge": 12                           縫い目と裾の間のふくらみ mm    "both": true  左右の反対側にも同じ布を置く
  "soft": 0.9, "curl": 0.55             ひだの深まり方（大きいほど裾に寄る）・裾の丸まりが始まる所（縫い目 0〜裾 1）
  "swag": 0.55                          裾の垂れの丸み。0.55 は平たく下がる、1 前後は丸い房のように下がる
  "pitch": 12                           ひだの無い布の、列の間隔 mm
  "gather": 2                           縫い目の細かい寄せ mm
  "over": ["体", "段3"]                  この布より内側にある物。先に作った部品の名前。必ずその外へ出す
  "far": 160                            内側の物を探す距離 mm。首のように、すぐ外に別の体の面がある所では小さくする
  "level": true                         外へ出す向きを水平にする（ほぼ水平に広がる短い布が、上へはね上がらない）
  "gap": 4, "thick": 2.2, "rows": 12     内側の物とのすき間・布の厚み（mm）、縦の段の数
  "paint": {"valley": "#a9add9", "lining": "#b4b7dc", …}   塗り（paint の説明を見る）。{"brush": {…}} なら、筆で描いた絵を貼る（brush.py）}}

ひだ（長さは mm、x と low は絵の目盛りの cm）
  view・x   絵の向き（度。0 正面・90・180 後ろ・-90。シートの yaw と同じ）と、裾での左右の端。または at [始まり, 終わり]（裾の線の割合 0〜1）
  low       いちばん低い所の床からの高さ。書かなければ土台の裾のまま。drop なら土台の裾からの下がり mm
  depth     深さ    round 丸まり（度）。90 を超えると裾が折り返し、裏が見える
  flare     山の裾を外へ張り出す量    start 縫い目からどこまで平らか 0〜1    lean 山を横へ倒す量 -1〜1    lobes 裾の波の数

直しは作品の sew.json（[{"part": "段2", "op": "fold", "at": 0.43, "set": {"depth": 30}}, …]）。元の設計値は変えない。操作は fix の説明を見る。"""
import json
from pathlib import Path
import numpy as np
from ..core.geom import Part, Tree, grid_faces, lin, normals, unit
FOLD = dict(depth=20., round=74., flare=0., start=.12, lean=0., lobes=None, drop=0.)
OPS = ("fold", "split", "merge", "edge", "hem", "grab", "lift", "smooth")
CLOTH = {"rings", "mirror", "center", "folds", "auto", "edge", "gather", "over", "gap", "thick", "rows", "paint", "soft", "curl", "bulge", "both", "far", "swag", "pitch", "level"}


def smooth(x, y, q):
    """列ごとに違う位置 x (段, 列) の値 y (段, 列, 値) を、行き過ぎない3次の曲線で q (問, ) の位置へ → (問, 列, 値)"""
    h = np.diff(x, axis=0)[..., None]; m = np.diff(y, axis=0) / h; g = np.zeros_like(y)
    if len(x) > 2:
        a, b, w0, w1 = m[:-1], m[1:], 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]; on = a * b > 0; g[1:-1] = np.where(on, (w0 + w1) / np.where(on, w0 / np.where(on, a, 1) + w1 / np.where(on, b, 1), 1), 0)
        for e, i, j in ((0, 0, 1), (-1, -1, -2)): v = ((2 * h[i] + h[j]) * m[i] - h[i] * m[j]) / (h[i] + h[j]); v = np.where(v * m[i] <= 0, 0, v); g[e] = np.where((m[i] * m[j] <= 0) & (np.abs(v) > 3 * np.abs(m[i])), 3 * m[i], v)
    else: g[:] = m[0]
    k = np.clip((x[None, 1:-1] <= q[:, None, None]).sum(1), 0, len(x) - 2); c = np.arange(x.shape[1])[None]; H = h[k, c]; t = ((q[:, None] - x[k, c]) / H[..., 0])[..., None]; return y[k, c] * (1 + 2 * t) * (1 - t) ** 2 + g[k, c] * H * t * (1 - t) ** 2 + y[k + 1, c] * t * t * (3 - 2 * t) + g[k + 1, c] * H * t * t * (t - 1)


# ---------------------------------------------------------------- 土台の面
class Guide:
    """布を置く面。角度 a と、縫い目 0 から裾 1 までの割合 v で場所を指す（1 を超えると、そのまま下へ延びる）"""
    def __init__(s, rings, mirror=False, center=(0., 0.), bulge=0.):
        from scipy.interpolate import PchipInterpolator
        R = [np.array(sorted(r), float) for r in rings]
        if len(R) < 2: raise ValueError("rings は、縫い目と裾の2段以上にしてください")
        if any(r.shape[1:] != (3,) for r in R): raise ValueError("rings の点は [角度, 半径, 高さ] です")
        if mirror: R = [np.r_[r, (lambda q: np.c_[360 - q[:, 0], q[:, 1:]])(r[(r[:, 0] < 180 - 1e-6) & ((r[:, 0] > 1e-6) | True)][::-1])] for r in R]
        lo, hi = R[-1][0, 0], R[-1][-1, 0]; s.lo, s.hi, s.c = lo, hi, np.r_[np.asarray(center, float), 0.]; s.closed = hi - lo > 359.9
        for k, r in enumerate(R):
            if abs(r[0, 0] - lo) > .5 or abs(r[-1, 0] - hi) > .5: raise ValueError(f"rings の {k + 1} 段目の角度の範囲が、裾の段と違います（{lo:.0f}〜{hi:.0f} 度にそろえてください）")
        s.A = np.linspace(lo, hi, 1441); C = np.stack([PchipInterpolator(r[:, 0], r[:, 1:], extrapolate=True)(s.A) for r in R])      # (段, 角度, 半径と高さ)
        d = np.r_[np.zeros((1, len(s.A))), np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=2), 0)]; s.len = d[-1]; K = np.linspace(0, 1, 65); s.T = smooth(d / np.maximum(d[-1:], 1e-9) + np.arange(len(R))[:, None] * 1e-9, C, K)
        s.T[..., 0] += bulge / 1000 * np.sin(np.pi * K ** .9)[:, None]; s.q = s.at(s.A, 1.); s.ln = np.r_[0, np.cumsum(np.linalg.norm(np.diff(s.q, axis=0), axis=1))]; s.size = s.ln[-1]

    def at(s, a, v):
        a, v = np.broadcast_arrays(np.asarray(a, float), np.asarray(v, float)); a = s.lo + (a - s.lo) % 360. if s.closed else a; x = np.clip((a - s.lo) / (s.hi - s.lo), 0, 1) * (len(s.A) - 1); j = np.minimum(x.astype(int), len(s.A) - 2); g = (x - j)[..., None]; y = np.maximum(v, 0) * 64; i = np.minimum(y.astype(int), 63); f = (y - i)[..., None]; T = s.T; h = (T[i, j] * (1 - g) + T[i, j + 1] * g) * (1 - f) + (T[i + 1, j] * (1 - g) + T[i + 1, j + 1] * g) * f; r = np.radians(a); return np.stack([h[..., 0] * np.cos(r), h[..., 0] * np.sin(r), h[..., 1]], -1) + s.c

    def ang(s, l): n = np.floor(np.asarray(l, float) / s.size) if s.closed else 0.; return np.interp(l - n * s.size, s.ln, s.A) + 360. * n
    def long(s, a): return np.interp(s.lo + (a - s.lo) % 360. if s.closed else a, s.A, s.len)

    def frame(s, a, v):
        """(裾に沿う向き, 下へ向かう向き, 外の向き)"""
        T = unit(s.at(a + .4 if s.closed else np.minimum(a + .4, s.hi), v) - s.at(a - .4 if s.closed else np.maximum(a - .4, s.lo), v)); w = np.clip(v, .012, 1); D = unit(s.at(a, w + .012) - s.at(a, w - .012)); return T, D, unit(np.cross(D, T))

    def span(s, view, x):
        """絵の向き view（度）で、軸からの横の位置が x [左, 右]（m）に入る裾 → 裾の線の上の長さ (始まり, 終わり)。ひと続きの範囲のうち、いちばん正面を向いた所を選ぶ"""
        y = np.radians(view); X = s.q @ np.array([np.sin(y), np.cos(y), 0]); a = np.radians(s.A); n = np.cos(a) * np.cos(y) - np.sin(a) * np.sin(y); x0, x1 = sorted(x); best = None; m = len(X) - 1 if s.closed else len(X); on = (X[:m] >= x0) & (X[:m] <= x1) & (n[:m] > -.6); o = int(np.flatnonzero(~on)[0]) if s.closed and not on.all() else 0; k = (np.arange(m) + o) % m; e = np.flatnonzero(np.diff(np.r_[0, on[k].astype(int), 0]))
        for i, j in zip(e[::2], e[1::2]):
            w = k[i:j]; g = float(n[w].mean()); l = s.ln[w[-1]] - s.ln[w[0]] + (s.size if w[-1] < w[0] else 0)
            if l > .004 and (best is None or g > best[0]): best = (g, float(s.ln[w[0]]), float(s.ln[w[0]] + l))
        if best is None: raise ValueError(f"この向きの絵（{view}度）の横 {x0 * 100:.1f}〜{x1 * 100:.1f}cm に、手前を向いた裾がありません。別の向きの絵で書いてください")
        return best[1:]


# ---------------------------------------------------------------- ひだの断面
def wall(w):
    """丸まり w の壁1枚：布の長さ1あたりの (横へ進む量, 高さ)"""
    a = np.radians(np.asarray(w, float))[..., None] * np.sin(np.linspace(0, np.pi, 65)); m = lambda y: (y[..., 1:] + y[..., :-1]).mean(-1) / 2; return m(np.cos(a)), m(np.sin(a))


def bend(w, depth, width):
    """上が平らなひだの断面。丸まり w（度）・深さ・幅（m） → 布の長さで等間隔の点 (横／幅, 高さ m) と、布の長さ m。
    幅に対して深すぎるときは、入る深さまで浅くする"""
    c0, c1 = wall(w); l = depth / np.maximum(c1, 1e-3); flat = width - 2 * l * c0; l = np.where(flat < 0, width / (2 * np.maximum(c0, .10)), l); l = np.maximum(l, width * .01); flat = np.maximum(width - 2 * l * c0, 0); L = 2 * l + flat; q = np.linspace(0, 1, 129); h = np.clip(l / L, 1e-4, .5)[..., None]
    a = np.radians(w)[..., None] * np.where(q < h, np.sin(np.pi * np.minimum(q / h, 1)), np.where(q > 1 - h, -np.sin(np.pi * np.minimum((1 - q) / h, 1)), 0)); f = lambda y: np.concatenate([0 * y[..., :1], np.cumsum((y[..., 1:] + y[..., :-1]) / 2, -1)], -1) / 128 * L[..., None]; X, Y = f(np.cos(a)), f(np.sin(a)); return X / X[..., -1:], Y - Y[..., -1:] * q, L


# ---------------------------------------------------------------- ひだの一覧
def folds(g, q, edge):
    """絵で読んだひだを裾の線の上へ並べ、間を自動で埋める → [{s0, s1（m）, depth, …（m と度）}]"""
    auto = q.get("auto", {}); auto = {} if auto is True else auto; E = g.size; zh = lambda l: float(np.interp(l % E if g.closed else l, g.ln, g.q[:, 2])); L = []
    for f in q.get("folds", []):
        bad = set(f) - set(FOLD) - {"view", "x", "at", "low"}
        if bad: raise ValueError(f"folds: 知らない項目 {'、'.join(sorted(bad))}（使えるのは view・x・at・low・{'・'.join(FOLD)}）")
        a, b = np.asarray(f["at"], float) * E if "at" in f else g.span(f["view"], [x / 100 for x in f["x"]])
        if b - a < .006: raise ValueError(f"folds {json.dumps(f, ensure_ascii=False)}: 裾の上でほとんど幅がありません（{(b - a) * 1000:.0f}mm）")
        d = {**FOLD, **{k: v for k, v in f.items() if k in FOLD}}; d["drop"] = (zh((a + b) / 2) - f["low"] / 100) * 1000 if "low" in f else d["drop"]; L.append(dict(d, s0=a, s1=b, own=True))
    L.sort(key=lambda f: f["s0"]); out, p = [], (L[0]["s0"] if g.closed and L else 0.); E += p
    if auto is False or auto is None:
        if not L: return [dict(FOLD, s0=E * i / 8, s1=E * (i + 1) / 8, depth=0., own=False) for i in range(8)]
        auto = {}; plain = True
    else: plain = False
    r = np.random.default_rng(int(auto.get("seed", 1))); width = auto.get("width", 68) / 1000; (d0, d1), (w0, w1) = auto.get("depth", (18, 30)), auto.get("round", (68, 100)); dr = auto.get("drop", 14)
    for f in L + [None]:
        s0 = f["s0"] if f else E; gap = s0 - p
        if gap > width * .42 or gap > 1e-6 and not out and not f:
            n = max(1, round(gap / width)); w = r.uniform(.68, 1.4, n); w = np.r_[0, np.cumsum(w)] / w.sum() * gap + p
            for i in range(n): big = w[i + 1] - w[i] > gap / n * 1.0001 or n == 1; t = r.uniform(0, 1, 5); out.append(dict(FOLD, s0=w[i], s1=w[i + 1], own=False, depth=0. if plain else d0 + (d1 - d0) * (.45 * t[0] if big else .55 + .45 * t[0]), round=w0 + (w1 - w0) * (.35 * t[1] if big else .7 + .3 * t[1]), flare=0. if big else 12 * t[2], start=.05 + .30 * t[3], lean=(t[4] - .5) * .5, drop=dr * (.5 + .5 * t[2]) if big else -dr * .6 * t[2]))
            p = s0
        if not f: break
        f = dict(f, s0=p if out else (0. if s0 < width * .42 and not g.closed else s0))      # 隣との細いすき間や重なりは、境を合わせて無くす
        if f["s1"] - f["s0"] > .006: out.append(f); p = f["s1"]
    out[-1]["s1"] = E
    if not g.closed:      # 布の両端は、絵で読んでいなければ浅くする（深いままだと、端が筒のように巻いて見える）
        for f in (out[0], out[-1]): f["own"] or f.update(depth=f["depth"] * .4, round=min(f["round"], 60.), flare=0.)
    return out


def fix(F, ops, g):
    """直し。ひだは、そのひだの中の1点 at（裾の線の割合 0〜1）で指す。
    fold  set {項目: 値}・add {項目: 足す量}（mm・度）。項目に left・right を書くと、左右の端を mm だけ動かす（隣のひだが受ける）
    split 2本に分ける（ratio 割合）   merge 右隣とまとめる
    hem（裾の線）・grab・lift・smooth（面）・edge（裾の波）は、形を作るところで当てる"""
    E = g.size; one = lambda a: next((i for z in ((0, 1, -1) if g.closed else (0,)) for i, f in enumerate(F) if f["s0"] - 1e-9 <= (a + z) * E <= f["s1"] + 1e-9), len(F) - 1)
    for q in ops:
        if q["op"] not in ("fold", "split", "merge"): continue
        i = one(q["at"]); f = F[i]
        if q["op"] == "split": m = f["s0"] + (f["s1"] - f["s0"]) * q.get("ratio", .5); F[i:i + 1] = [dict(f, s1=m, lobes=None), dict(f, s0=m, lobes=None)]; continue
        if q["op"] == "merge":
            if i + 1 >= len(F): raise ValueError("いちばん端のひだは、右隣とまとめられません")
            h = F[i + 1]; F[i:i + 2] = [dict(f if f["s1"] - f["s0"] > h["s1"] - h["s0"] else h, s0=f["s0"], s1=h["s1"], lobes=None)]; continue
        for k, v in {**q.get("set", {}), **{k: (f[k] or 0) + v for k, v in q.get("add", {}).items() if k in FOLD}}.items():
            if k not in FOLD: raise ValueError(f"fold: 知らない項目 {k}（使えるのは {'・'.join(FOLD)}・left・right）")
            f[k] = v
        for k, j in (("left", i - 1), ("right", i + 1)):
            v = q.get("add", {}).get(k, 0) / 1000
            if not v or not 0 <= j < len(F): continue
            e = "s0" if k == "left" else "s1"; lim = (F[j]["s0"] + .008, f["s1"] - .008) if k == "left" else (f["s0"] + .008, F[j]["s1"] - .008); m = float(np.clip(f[e] + v, *lim)); f[e] = m; F[j]["s1" if k == "left" else "s0"] = m
    return F


# ---------------------------------------------------------------- 布の面
def shape(q, against=None, ops=()):
    """設計値 → 点の格子 (段, 列, 3) と、布の座標などの表"""
    bad = set(q) - CLOTH
    if bad: raise ValueError(f"cloth: 知らない項目 {'、'.join(sorted(bad))}（使えるのは {'・'.join(sorted(CLOTH))}）")
    g = Guide(q["rings"], q.get("mirror", False), q.get("center", (0, 0)), q.get("bulge", 0)); e = dict(dict(kind="wave", height=9., width=27.), **q.get("edge", {})); F = fix(folds(g, q, e), ops, g); rows = int(q.get("rows", 12)); n = len(F); K = lambda k, z=1.: np.array([f[k] * z for f in F], float)
    s0, s1 = K("s0"), K("s1"); W = s1 - s0; c = (s0 + s1) / 2; ends = np.array([bend(f["round"], f["depth"] / 1000, w)[2] for f, w in zip(F, W)]); lobes = np.array([int(f["lobes"] or max(1, round(L / (e["width"] / 1000)))) for f, L in zip(F, ends)]) if e["kind"] != "plain" else np.ones(n, int); per = lobes * np.maximum(np.ceil((14 if "swag" not in q else 18) / lobes), (6 if "swag" not in q else 8) if e["kind"] != "plain" else 1).astype(int)
    if not any(f["depth"] for f in F): per = np.maximum((W / (q.get("pitch", 12) / 1000)).astype(int), 4) if e["kind"] == "plain" else per
    fi = np.r_[np.repeat(np.arange(n), per), n - 1]; u = np.r_[np.concatenate([np.arange(p) / p for p in per]), 1.]; m = s0[fi] + W[fi] * u; dome = np.clip(np.sin(np.pi * u), 0, 1) ** .55 if "swag" not in q else swags(F, W, fi, u) ** q["swag"]; ridge = (1 - np.cos(2 * np.pi * u)) / 2; mid_ = float(np.interp(180., g.A, g.ln)); on_ = bool(e.get("half")); ends_, starts_ = on_ & (np.abs(s1 - mid_) < 2e-3), on_ & (np.abs(s0 - mid_) < 2e-3); lb, ph = lobes + .5 * (ends_ | starts_), .5 * starts_; k = np.abs(np.sin(np.pi * (u * lb[fi] + ph[fi]))); lob = (k ** .5 if e["kind"] == "wave" else 1 - np.abs(((u * lb[fi] + ph[fi]) % 1) * 2 - 1) if e["kind"] == "point" else 0 * k)
    more = K("drop", .001)[fi] * dome + (e["height"] / 1000 * (lob - .65) if e["kind"] != "plain" else 0)
    for o in ops:
        if o["op"] == "hem": more = more + near(m / g.size % 1 if g.closed else m / g.size, o["at"], o.get("r", 60) / 1000 / g.size, g.closed) * o["mm"] / 1000      # 裾の線を、まわりごと下げる・上げる
    end = np.maximum(1 + more / np.maximum(g.long(g.ang(m)), .01), .15); t = np.linspace(0, 1, rows + 1)[:, None]; st = K("start")[None]; z = np.clip((t - st) / np.maximum(1 - st, .05), 0, 1); z = .10 * np.minimum(1, t * 5) + .90 * (z * z * (3 - 2 * z)) ** q.get("soft", .9)
    A0, A1 = g.ang(s0)[None], g.ang(s1)[None]; wd = np.linalg.norm(g.at(A1, t) - g.at(A0, t), axis=-1); X, Y, _ = bend(np.minimum(K("round"), 58)[None] * z + np.maximum(K("round") - 58, 0)[None] * np.clip((t - q.get("curl", .55)) / (1 - q.get("curl", .55)), 0, 1) ** 1.4, K("depth", .001)[None] * z, np.maximum(wd, 1e-4)); b = u * 128; j = np.minimum(b.astype(int), 127); f = (b - j)[None]; i = np.arange(rows + 1)[:, None]; x = X[i, fi, j] * (1 - f) + X[i, fi, j + 1] * f; y = Y[i, fi, j] * (1 - f) + Y[i, fi, j + 1] * f
    x = x + K("lean")[fi][None] * t ** 2 * ridge * .4; a = g.ang(s0[fi] + W[fi] * x); v = t * end[None]; G = g.at(a, v); T, D, N = g.frame(a, np.minimum(v, 1)); ga = q.get("gather", 0) / 1000
    d = y + K("flare", .001)[fi] * ridge * t ** 2.5 + ga * np.cos(2 * np.pi * m / .017) * np.exp(-(t / .18) ** 2) * np.minimum(1, t * 14); P = G + N * d[..., None]; S = np.broadcast_to(m / g.size % 1 if g.closed else m / g.size, P.shape[:2])
    P = over(P, N, q, against); size = (g.size, float(np.mean(g.len)))
    for o in ops: P = push(P, N, T, D, S, t, o, size, g.closed)
    if any(o["op"] in ("grab", "lift", "smooth") for o in ops): P = over(P, N, q, against)
    deep = np.where(K("depth")[fi][None] > 0, np.clip(y / np.maximum(K("depth", .001)[fi][None] * z[i, fi], 1e-4), 0, 1), 1.); return P, dict(s=np.array(S), t=np.broadcast_to(t, P.shape[:2]).copy(), ridge=deep, fold=fi, folds=F, guide=g, N=N, z=z[i, fi], x=np.interp(a - (a.min() // 360) * 360 * g.closed, np.r_[g.A, g.A[1:] + 360], np.r_[g.ln, g.ln[1:] + g.size]) if g.closed else np.interp(a, g.A, g.ln), y=d)


def swags(F, W, fi, u):
    """裾の垂れの形。布の長さでなく、正面から見た横の位置で丸く下げる（ひだの壁で裾が縦に切り立たない）"""
    X = bend(np.array([min(f["round"], 85.) for f in F]), np.array([f["depth"] / 1000 for f in F]), W)[0]; b = u * 128; j = np.minimum(b.astype(int), 127); x = np.clip(X[fi, j] * (1 - b + j) + X[fi, j + 1] * (b - j), 0, 1); return np.sin(np.pi * x).clip(0, 1)


def near(s, at, r, closed=False):
    d = np.abs(s - at); d = np.minimum(d, 1 - d) if closed else d; k = np.clip(d / max(r, 1e-6), 0, 1); return (1 - k * k) ** 2


def push(P, N, T, D, S, t, o, size, closed):
    """面の直し。at [s, t]、r は布の上の広さ mm。grab は move [横, 下, 外] mm、lift は外へ mm、smooth はならす割合"""
    if o["op"] not in ("grab", "lift", "smooth"): return P
    s, v = o["at"]; r = o.get("r", 50) / 1000; d = np.abs(S - s); d = np.minimum(d, 1 - d) if closed else d; k = np.clip(np.hypot(d * size[0], (t - v) * size[1]) / r, 0, 1); w = ((1 - k * k) ** 2)[..., None]
    if o["op"] == "lift": return P + N * w * o["mm"] / 1000
    if o["op"] == "grab": x = np.asarray(o["move"], float) / 1000; return P + w * (T * x[0] + D * x[1] + N * x[2])
    for _ in range(int(o.get("times", 8))): A = P.copy(); A[1:-1, 1:-1] = (P[:-2, 1:-1] + P[2:, 1:-1] + P[1:-1, :-2] + P[1:-1, 2:]) / 4; P = P + w * o.get("amount", .5) * (A - P)
    return P


def over(P, N, q, against):
    """内側の物より内へ入った所を、まわりごとなだらかに外へ出す"""
    names = q.get("over") or ()
    if not names: return P
    if against is None: raise ValueError("over: 内側の物がありません。作品の models/ に置いたときだけ使えます")
    from scipy.ndimage import gaussian_filter, maximum_filter
    from ..poly import _surface
    if q.get("level"): c_ = np.asarray(q.get("center", (0, 0)), float); N = unit(np.concatenate([P[..., :2] - c_, 0 * P[..., 2:]], -1))
    tree = _surface(against, list(names)); gap = (q.get("gap", 4) + q.get("thick", 2.2)) / 1000; far = q.get("far", 160) / 1000
    for _ in range(3):
        h = tree.ray(P + N * far, -N, far * 1.9)[0]; need = np.where(np.isfinite(h), far - h + gap, 0); need = np.where((need > 0) & (need < far * .9), need, 0)
        if need.max() < 2e-4: break
        P = P + N * gaussian_filter(maximum_filter(need, (3, 9)), (1.5, 5.), mode="nearest")[..., None]
    return P


# ---------------------------------------------------------------- 部品
def sheet(name, P, mats, thick=.0022, inside=0.):
    """点の格子 → 表・裏・縁のある部品。すべて四角面。inside より上の段は裏の面を作らない（上の布に隠れて見えない所）"""
    n, m = P.shape[:2]; V = P.reshape(-1, 3); A = grid_faces(n, m, False, True); T = np.r_[A[:, [0, 1, 2]], A[:, [0, 2, 3]]]; N = normals(V, T); k = len(V); keep = (A.min(1) // m) >= int(round(inside * (n - 1))); B = A[keep][:, [0, 3, 2, 1]] + k; E = np.r_[np.arange(m), np.arange(1, n) * m + m - 1, (n - 1) * m + np.arange(m - 2, -1, -1), np.arange(n - 2, 0, -1) * m]; e = len(E); i = np.arange(e); j = (i + 1) % e; Z = np.stack([i, j, j + e, i + e], 1) + 2 * k; Z = Z[(E[i] // m >= int(round(inside * (n - 1)))) | (E[j] // m >= int(round(inside * (n - 1))))]
    back = V - N * thick; W = np.r_[V, back, V[E], back[E]]; F = np.r_[A, B, Z]; T = np.stack([F[:, [0, 1, 2]], F[:, [0, 2, 3]]], 1).reshape(-1, 3); mat = np.repeat(np.r_[np.zeros(len(A), int), np.full(len(B), min(1, len(mats) - 1)), np.zeros(len(Z), int)], 2); en = normals(W, T); p = Part(name, W, T, mats, mat, quads=F); p.N = np.r_[N, -N, en[2 * k:]]; p.weld = np.r_[np.arange(2 * k), E, E + k]; p.grid = (n, m); p.index = np.r_[np.arange(k), np.arange(k), E, E]; p.back = np.r_[np.zeros(k, bool), np.ones(k, bool), np.zeros(e, bool), np.ones(e, bool)]; return p


def paint(p, C, q, against=None):
    """塗り。height [[高さ, 色], …] 上下の色、valley 谷の色、sharp 谷の陰の鋭さ、streak 谷の陰が縫い目側から裾へ消える割合、
    under 上に重なる布の影の色と reach（mm）、lining 裏の色、edge 裾の縁の色と edge_width（段の割合）"""
    k = p.index; n = len(p.V); c = np.tile(np.asarray(p.mats[0].color, float), (n, 1))
    if q.get("height"): g = sorted(q["height"]); c = np.stack([np.interp(p.V[:, 2], [x[0] for x in g], [lin(x[1])[i] for x in g]) for i in range(3)], 1)
    mix = lambda c, w, col: c * (1 - w[:, None] + w[:, None] * lin(col))
    if q.get("valley"): s, t, r = C["s"].ravel()[k], C["t"].ravel()[k], C["ridge"].ravel()[k]; a = np.clip(1.12 - r * 1.25, 0, 1) ** q.get("sharp", 1.) * np.clip(C["z"].ravel()[k] * 1.6, 0, 1) * (1 - q.get("streak", .35) * t ** 2); c = mix(c, a * ~p.back, q["valley"])
    if q.get("lining"): c = np.where(p.back[:, None], np.asarray(lin(q["lining"])), c)
    if q.get("edge"): c = mix(c, np.clip((C["t"].ravel()[k] - 1 + q.get("edge_width", .06)) / q.get("edge_width", .06), 0, 1), q["edge"])
    p.col = c
    for m in p.mats: m.vcol, m.color = True, (1, 1, 1)


def shade(parts, against):
    """重なる布が下の布へ落とす影。1つのファイルの布が全部できてから塗る"""
    from . import brush
    for p in parts:
        if getattr(p, "cloth", None) and p.cloth["paint"].get("brush"):
            try: brush.apply(p, p.cloth["paint"]["brush"], against["parts"], p.cloth["over"], p.cloth["inside"])
            except ValueError as e: raise ValueError(f"{p.name}: {e}") from e
    L = [p for p in parts if getattr(p, "cloth", None) and p.cloth["paint"].get("under") and not p.cloth["paint"].get("brush")]
    if not L: return
    V, T, o = [], [], 0
    for v, f in against["parts"].values(): V.append(np.asarray(v, float)); T.append(np.asarray(f) + o); o += len(v)
    tree = Tree(np.concatenate(V), np.concatenate(T))
    for p in L:
        q = p.cloth["paint"]; R = q.get("reach", 55) / 1000; f = ~p.back; f[len(f) // (2 if p.both else 1):] = False; a = 0.
        for d in ((0, 0, 1.), (.5, 0, .85), (-.5, 0, .85), (0, .5, .85), (0, -.5, .85)): h = tree.ray(p.V[f] + p.N[f] * .003, unit(p.N[f] * .55 + unit(np.array(d))), R)[0]; a = a + np.where(np.isfinite(h), 1 - h / R, 0) ** .7 / 5
        w = np.zeros(len(p.V)); w[f] = np.clip(a * q.get("strong", 1.4), 0, 1)
        if p.both: w[len(w) // 2:] = w[:len(w) // 2]
        p.col = p.col * (1 - w[:, None] + w[:, None] * lin(q["under"]))


def rims(p):
    """布の縁の線（縁取り piping が使う）"""
    if p.grid is None: return []
    n, m = p.grid; L = []
    for k in range(2 if p.both else 1): P = p.V[k * (len(p.V) // 2):][:n * m].reshape(n, m, 3); L += [P[0, :-1], P[-1, :-1]] if p.cloth["guide"].closed else [np.concatenate([P[0], P[1:, -1], P[-1, -2::-1], P[-2:0:-1, 0]])]
    return L


def twin(p):
    """左右の反対側にも同じ布を置く"""
    n, m = len(p.V), np.array([1, -1, 1.]); o = Part(p.name, np.r_[p.V, p.V * m], np.r_[p.T, p.T[:, ::-1] + n], p.mats, np.r_[p.mat, p.mat], quads=np.r_[p.quads, p.quads[:, [0, 3, 2, 1]] + n]); o.N = np.r_[p.N, p.N * m]; o.weld = np.r_[p.weld, p.weld + p.weld.max() + 1]; o.grid, o.index, o.back = p.grid, np.r_[p.index, p.index], np.r_[p.back, p.back]; return o


def edits(folder):
    """作品の sew.json（直しの積み重ね）"""
    f = Path(folder) / "sew.json"; return json.loads(f.read_text("utf8")) if f.exists() else []


def make(d, mats, against=None, folder=None, ops=None):
    """部品の設計 {"name", "cloth" か "petals"} → 部品"""
    name = d["name"]; ops = [o for o in (edits(folder) if ops is None and folder else ops or []) if o["part"] == name]
    if "petals" in d: from . import petal; return petal.make(d, mats, against, ops)
    q = d["cloth"]
    for o in ops:
        if o["op"] not in OPS: raise ValueError(f"sew.json {name}: 知らない直し {o['op']}（使えるのは {'・'.join(OPS)}）")
        if o["op"] == "edge": q = dict(q, edge={**q.get("edge", {}), **o["set"]})
    try: P, C = shape(q, against, ops)
    except (KeyError, ValueError, IndexError) as e: raise ValueError(f"{name}: {e}") from e
    p = sheet(name, P, mats, q.get("thick", 2.2) / 1000, d.get("inside", 0.)); both = bool(q.get("both")); p = twin(p) if both else p; p.both = both; C["paint"], C["far"] = q.get("paint", {}), q.get("far", 160) / 1000; C["over"], C["inside"] = tuple(q.get("over") or ()), d.get("inside", 0.); p.cloth = C; paint(p, C, C["paint"], against); return p
