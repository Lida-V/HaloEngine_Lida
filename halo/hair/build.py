# Copyright (c) 2026 Lida
"""設計値 → 房・面・編み込みの立体 → 1つの部品。変わった束だけを作り直す。"""
import hashlib, json, math
from dataclasses import dataclass, field
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter, gaussian_filter1d, maximum_filter, maximum_filter1d
from ..core.geom import Tree, Material, Part, grid_faces, lin, normals, ss, tris, unit
from ..strand.head import Head
from ..strand.lock import clear, make_lock
from ..strand.wire import SHAPE, dice
from ..strand.lock import facing
from . import carve
from .cover import levels
from .paint import atlas, check
from .panel import surface
from .thin import cap, full, lay, thin, turned, under
from .data import SECTIONS, _radius, follow, kind, normalize, puff
RINGS = dict(large=44, mid=34, small=24); SIDES = dict(large=18, mid=14, small=10)
GAP = .0015                                              # 頭の面から空ける距離 m
STEP = .0016                                             # 重なりの順1つぶんの浮き m
HIDE = 14.                                               # seam の範囲で、線を奥へずらす量 mm。これより後ろの面との境には、線が出る
INK = dict(large=1., mid=.7, small=.25)                  # 輪郭線の太さ
BEND, LEAST = .5, .0003                                  # 面の裏側（ease）：溝の側へ面の向きを曲げる割合、溝のすき間の最小 m
ROWS, COLS = 44, 8                                       # 面の、長さと1区切りの分割


@dataclass
class Piece:
    id: str; kind: str; zone: str; level: str
    V: np.ndarray; F: np.ndarray                         # 四角面
    t: np.ndarray; x: np.ndarray                         # 点ごとの、根元 0〜毛先 1・横 -1〜1
    strip: object = None                                 # strip(t, u) → (位置, 外向き)。子の束が沿う面
    P: np.ndarray = None                                 # 中心線（表示・骨に使う）
    root: np.ndarray = None                              # 根元の切り口の点の番号
    u: np.ndarray = None                                 # 点ごとの、横の位置 0〜1（面は全体で通し）
    span: tuple = (40., 200.)                            # 幅と長さ mm
    segs: int = 1; closed: bool = False
    of: str = ""                                         # 設計値の id（鏡の側も同じ）
    share: tuple = None                                  # 子の束：(親の id, u の範囲, t の範囲)。画像は親の同じ所を使う
    dye: str = None                                      # この束だけの色
    shade: float = 0.                                    # 影の色へ沈める割合
    seam: float = 0.                                     # 根元からここまでは、隣の束との境に線を出さない
    N: np.ndarray = None; T: np.ndarray = None
    dark: tuple = None                                   # (横の位置, 濃さ) 行ごと。刻んだ谷と、割れた縁
    flat: float = 0.                                     # 1 なら、形から影を測らず、絵のような平らな塗りにする（leaf）
    pic: object = None                                   # 手本の絵の場所（leaf）。塗りを絵から写す
    grid: tuple = None; pit: object = None; bake: float = .2   # 彫った束（carve）：点の並び (行, 列)、谷の深さの図、谷の底の濃さ
    ring: int = 12; plait: bool = False                  # 編み込み：断面1周の点の数、本当に編んだ房か
    whole: tuple = None                                  # 段を抜く前の束と、残した点の番号。塗りは、これから測る（thin）
    fill: tuple = None                                   # 抜いた点が、残した点の間のどこにあったか（thin.gone）
    lay: tuple = None                                    # 点ごとの (段, 列) と縁の列。段を抜くときに使う（thin）


def ring(p, m): i = np.arange(len(p.V)); return lay(p, i // m, i % m)


def rail(P, n, *vals):
    """制御点を通るなめらかな線を、長さで等分した n 点にする → 点, 長さ, 値…"""
    P = np.asarray(P, float); k = np.r_[0, np.cumsum(np.sqrt(np.linalg.norm(np.diff(P, axis=0), axis=1)))]; u = np.linspace(0, k[-1], max(200, n * 8)); q = CubicSpline(k, P, bc_type="natural")(u) if len(P) > 2 else np.stack([np.interp(u, k, P[:, a]) for a in range(3)], 1); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; s = np.linspace(0, d[-1], n)
    f = lambda v: np.full(n, float(v)) if np.ndim(v) == 0 else np.interp(s, d, PchipInterpolator(k, np.asarray(v, float))(u)); return (np.stack([np.interp(s, d, q[:, a]) for a in range(3)], 1), d[-1], *(f(v) for v in vals))


def crease(lk, deep, rng, cell=11.):
    """房の上の面に、根元から先まで通る溝を刻む（その場で書き換える）。deep：溝の深さ mm、cell：溝の間隔の目安 mm。細い所では浅くなる
    → 溝の横の位置 (輪, 溝の数) 0〜1。塗りが、同じ所に影の線を入れる"""
    n, m = lk.n, lk.m; h = m // 2; k = int(np.clip(round(lk.half.max() * 2000 / cell), 2, 12)); t = np.linspace(0, 1, n); u = np.cumsum(rng.uniform(.6, 1.4, k)); u = u[:-1] / u[-1]
    F = np.clip(u + (np.sin(np.pi * (t[:, None] * rng.uniform(.6, 1.6, k - 1) + rng.uniform(0, 2, k - 1))) * rng.uniform(.1, .28, k - 1) / k), .04, .96); F = np.sort(F, 1); B = np.concatenate([np.zeros((n, 1)), F, np.ones((n, 1))], 1); X = (lk.x.reshape(n, m)[:, :h] + 1) / 2; y = np.zeros((n, h)); tall = rng.uniform(.45, 1., k)
    for i in range(n): j = np.clip(np.searchsorted(B[i], X[i], "right") - 1, 0, k - 1); a = (X[i] - B[i][j]) / np.maximum(B[i][j + 1] - B[i][j], 1e-6); y[i] = (1 - np.abs(2 * a - 1) ** 2.4) * tall[j] - 1      # 束の山と、鋭い谷
    size = np.minimum(np.minimum(deep / 1000, .3 * lk.half), .55 * lk.thick) * np.interp(t, [0, .12, .9, 1], [.3, 1, .8, 0]); edge = np.clip(np.minimum(X, 1 - X) / .06, 0, 1); d = y * size[:, None] * edge; V = lk.V.reshape(n, m, 3); V[:, :h] += lk.U[:, None] * d[..., None]; lk.top = lk.top + d
    return F


def _fibre(lk, deep, rng):
    """編み込みの房に、毛筋を4〜5本刻む（その場で書き換える）"""
    if not deep: return
    n, m = lk.n, lk.m; h = m // 2; X = lk.x.reshape(n, m)[:, :h]; t = np.linspace(0, 1, n); y = sum(-g * np.exp(-np.abs(X - (c + .08 * np.sin(2 * np.pi * t * r + v))[:, None]) / .10) for c, g, v, r in zip((-.6, -.24, .12, .5), rng.uniform(.5, 1., 4), rng.uniform(0, 6.3, 4), rng.uniform(.3, .7, 4))); lk.dark = ((X[:, ::-1] + 1) / 2, np.clip(-y[:, ::-1], 0, 1) ** 1.6); V = lk.V.reshape(n, m, 3); V[:, :h] += lk.U[:, None] * (y * np.minimum(deep / 1000, .19 * lk.half)[:, None] * np.clip((1 - np.abs(X)) / .12, 0, 1))[..., None]


def outward(P, C):
    """外向き。頭の中心より下では、体の軸から水平に"""
    o = np.asarray(P, float) - [C[0] - .02, 0, 0]; o[..., 2] = np.maximum(np.asarray(P)[..., 2] - C[2], 0); return unit(o)


def _grab(L, e):
    """直接編集：at (t, u) のまわりの点を by だけ動かす。L は1つの束の Piece（その場で書き換える）"""
    if "piece" in e and not 0 <= e["piece"] < len(L): raise ValueError(f"{L[0].id}：edit の piece は 0〜{len(L) - 1} です")
    p = L[e.get("piece", 0)]; (a, b), (rt, ru) = e["at"], e.get("r", [.12, .3]); du = np.abs(p.u - b); du = np.minimum(du, 1 - du) if p.closed else du; d = np.sqrt(((p.t - a) / rt) ** 2 + (du / ru) ** 2); g = lambda d: np.where(d < 1, (1 - d * d) ** 2, 0.); by = np.asarray(e["by"], float) / 1000; p.V = p.V + g(d)[:, None] * by
    if p.strip is not None and not hasattr(p, "still"): p.still, p.grabs = p.strip, []; p.strip = lambda t, u, p=p: (lambda r: (r[0] + sum(f(np.asarray(t), np.asarray(u)) for f in p.grabs), r[1]))(p.still(t, u))
    if p.strip is not None: p.grabs.append(lambda t, u: g(np.sqrt(((t - a) / rt) ** 2 + ((u - b) / ru) ** 2))[:, None] * by)


class Body:
    """首から下の肌。髪を、前か後ろへ逃がす量を返す"""
    def __init__(s, base, wear=False):
        f = base.face; s.top = float(base.landmarks["chin"][2]) + .01; L = [f] + ([p for p in base.parts.values() if p is not f and len(p.T) and float(p.V[:, 2].max()) < s.top + .02 and float(p.V[:, 2].max()) > s.top - .9] if wear else []); c = np.cumsum([0] + [len(p.V) for p in L])      # wear：服も数える（あごより上まである髪・冠・羽は除く）
        V, T = (f.V, f.T) if len(L) == 1 else (np.concatenate([p.V for p in L]), np.concatenate([p.T + i for p, i in zip(L, c)])); s.tree = Tree(V, T[V[T][:, :, 2].min(1) < s.top])

    def push(s, P, side, gap=.003, far=.16):
        """P が体の中、または面から gap より近いとき、side（-1 後ろ・1 前）へ動かす量 m"""
        P = np.asarray(P, float); q = P.reshape(-1, 3); out = np.zeros(len(q)); k = np.flatnonzero(q[:, 2] < s.top); sd = np.broadcast_to(side, P.shape[:-1]).reshape(-1)
        if len(k): D = np.zeros((len(k), 3)); D[:, 0] = sd[k]; t, f = s.tree.ray(q[k] - D * gap, D, far); hit = np.flatnonzero(f >= 0); n = s.tree.normal(np.asarray(f[hit], int)); ok = (n * D[hit]).sum(1) > .05; out[k[hit[ok]]] = t[hit[ok]]
        return out.reshape(P.shape[:-1])


class Hair:
    """髪ひとつ。h = Hair(base, doc) で組み、h.part() で部品にする。doc を変えて h.renew(doc) を呼ぶと、変わった束だけ作り直す"""
    def __init__(s, base, doc, name="Halo_Hair"):
        s.name, s.head, s.body, s.kept, s.pieces = name, Head.of(base), Body(base), {}, []; s.base = base; s.C = s.head.C; s.levels = levels(base); s.drawn = {}; s.table = (s.head.R[::2, ::3] * 1000).round(1); s.moved = {}; s.renew(doc)

    def renew(s, doc):
        """→ 作り直した束の id"""
        d = normalize(doc); d, moved = follow(d, s.head); s.moved.update(moved); s.doc = d; s.at = {}; out, done, keys = [], [], {}
        for q in puff(d, s.head)["locks"]:
            key = hashlib.md5((json.dumps({k: v for k, v in q.items() if k not in ("note", "from")}, sort_keys=True) + keys.get(q.get("parent"), "") + keys.get(q.get("on"), "") + "".join(v for k, v in keys.items() if k.startswith(tuple(q.get("over") or ()))) + str(d["seed"])).encode()).hexdigest(); keys[q["id"]] = key; old = s.kept.get(q["id"])
            if not old or old[0] != key: s.kept[q["id"]] = old = (key, s._make(q)); done.append(q["id"])
            s.at[q["id"]] = old[1][0]; out += old[1]
        s.kept = {k: v for k, v in s.kept.items() if k in keys}; s.pieces = out; return done

    # ---- 1つの束
    def _make(s, q):
        L = getattr(s, "_" + {"child": "lock"}.get(kind(q), kind(q)))(q, s._child(q) if kind(q) == "child" else q)
        for e in q.get("edit") or []: _grab(L, e)
        if q["mirror"]: L += [s._flip(p, bool(s.doc.get("thin"))) for p in L]
        seen = {}
        for p in L:
            p.flat = max(q.get("flat", 0.), q.get("cel", 0.)); p.dye = q.get("dye"); p.of, p.shade, p.cast, p.seam, p.share = q["id"], q["shade"], q["cast"], q["seam"], (q["parent"], q["u"], q["t"]) if kind(q) == "child" else None; p.T = tris(p.F)[0]; n = normals(p.V, p.T); p.N = unit(.7 * n + .3 * s.out(p.V)) if kind(q) != "leaf" else n if q["face"] else np.where((p.back if hasattr(p, 'back') else np.zeros(len(n), bool))[:, None], n, unit((1 - q["soft"]) * n + q["soft"] * s.out(p.V)))      # 髪全体の丸みを混ぜて、影の境をまとめる
            if getattr(p, "rw", None) is not None: p.N = unit(p.N * (1 - p.rw[:, None]) + p.rn * p.rw[:, None])      # 裏の面は、1枚の面の向きから始めて、溝の分だけ少しずつ曲げる
            if p.grid: p.N = carve.lit(p, n, s.out(p.V), q["soft"], q["lit"])
            thin(p, s.doc.get("thin", 0), seen)
        return L

    @staticmethod
    def _flip(p, plain=False):
        M = np.array([1, -1, 1.]); return Piece(p.id + " 鏡", p.kind, p.zone, p.level, p.V * M, turned(p.F) if plain else p.F[:, ::-1], p.t, p.x, None, None if p.P is None else p.P * M, p.root, p.u, p.span, p.segs, p.closed, ring=p.ring, plait=p.plait, pic=p.pic, flat=p.flat, grid=p.grid, pit=p.pit, bake=p.bake, lay=p.lay)

    def out(s, P): return outward(P, s.C)

    def _child(s, q):
        """親の面に沿う線と幅へ直す"""
        p = s.at[q["parent"]]; n = 7; g = np.linspace(0, 1, n); t = q["t"][0] + (q["t"][1] - q["t"][0]) * g; (a, ua), (b, ub) = p.strip(t, np.full(n, q["u"][0])), p.strip(t, np.full(n, q["u"][1])); c = (a + b) / 2 + unit(ua + ub) * (-.0085 + .0100 * ss(0, .5, g))[:, None]; w = np.linalg.norm(b - a, axis=1); w = np.maximum(w, .35 * w.max()) * q["scale"] * np.minimum(1, .12 + 3 * g) * np.sqrt(np.clip(1 - g ** 2.4, 0, 1))
        if "move" in q: m = np.asarray(q["move"], float).reshape(-1, 3) / 1000; c = c + np.stack([np.interp(g, np.linspace(0, 1, len(m)), m[:, i]) if len(m) > 1 else m[0, i] * g for i in range(3)], 1)
        return dict(q, points=((c - s.C) * 1000).tolist(), width=(w * 1000).tolist())

    def _lock(s, q0, q):
        lv = q["level"]; n, m = RINGS[lv], SIDES[lv]; m = int(m * 1.25) * 2 if q.get("crease") else m; w = np.maximum(np.broadcast_to(np.asarray(q["width"], float), len(q["points"])), .3); th = q.get("thick"); auto = th is None or np.ndim(th) == 0; p, L, w, tw = rail(np.asarray(q["points"], float) / 1000 + s.C, n, w / 2000, q["twist"]); t = np.linspace(0, 1, n)
        top = .010 if th is None else th / 1000 if auto else None; e = np.minimum(top, .68 * w) * np.minimum(1, .35 + 3 * t) if auto else rail(np.asarray(q["points"], float), n, np.asarray(th, float) / 1000)[2]; e = np.minimum(e, 2.2 * w)
        if q["root"] != "flat":      # 付け根：幅と同じくらいの長さで丸く、または、その2.5倍で細くとがらせる。厚みも薄くして、下の面になじませる
            wide = float(np.interp(.12, t, w)); r0 = np.clip((1.1 if q["root"] == "round" else 2.6) * wide / L, 2.2 / n, .45); g0 = np.clip(t / r0, 0, 1); f0 = np.maximum(np.sqrt(1 - (1 - g0) ** 2) if q["root"] == "round" else ss(0, 1, g0) ** .8, .05); w = w * f0; e = e * f0 ** .8
        e = np.maximum(e, 1.5e-4); w = np.maximum(w, 2e-4)
        z = 1 - ss(.1 * q["sink"], 1.2 * q["sink"] + 1e-6, t) if q["sink"] else 0 * t; tw = tw * (1 - z); up = s.out(p)      # 根元は頭の面に寝かせ、そのすぐ上まで沈める
        if np.abs(tw).max() > .01: T = unit(np.gradient(p, axis=0)); a = np.radians(tw)[:, None]; up = up * np.cos(a) + np.cross(T, up) * np.sin(a) + T * (T * up).sum(1)[:, None] * (1 - np.cos(a))
        edge, wrap = SECTIONS[q["section"]]; k = {a: v[2] for a, v in SHAPE.items()}; k.update(tip=.02, root=1., edge=edge, wrap=wrap, groove=q["groove"], twist=0, tilt=0)
        make = lambda P: make_lock(q["id"], P, w[None], L, k, m, dice(s.doc["seed"], q["id"]), up, s.C, lv, q["order"], thick=e)
        r = np.linalg.norm(p - s.C, axis=1); u0 = (p - s.C) / r[:, None]; R = s.head.radius(u0)
        if q.get("on"): b = s.at[q["on"]]; d0, f = Tree(b.V, b.T).ray(s.C + u0 * .6, -u0, .6); hit = f >= 0; R = np.where(hit, .6 - d0, R); z = gaussian_filter1d(z * hit, 1.2, mode="nearest")      # 載せる束の表面。縁の先では、なだらかに離れる
        shift = q["order"] * STEP * (1 - z) + np.where(R > .05, (R + q["under"] / 1000 - r) * z, 0)
        if q.get("on"): shift = np.where(hit & (t > .02), np.maximum(shift, R + .0012 + .3 * e - r), shift); shift = np.where(hit, np.maximum(shift, gaussian_filter1d(shift, 1.5, mode="nearest")), shift)      # 載せる束の上にある間は、その中へ沈まない
        lk = clear(make, p[None], s.head, GAP, 0., L, shift, 4)
        for _ in range(3):      # 肩・胸・背中に入った分を、房ごと前か後ろへ
            sd = 1. if p[t > .5, 0].mean() > s.C[0] - .02 else -1.; m_ = s.body.push(lk.V.reshape(n, m, 3), sd, gap=.007 if sd < 0 else .012).max(1)      # 腕を下ろすと肩が動くので、休止では広めに空ける。前は、胸元のひもや縁の厚みも越える
            if m_.max() < 2e-4: break
            j_ = np.arange(n); m_ = np.maximum(gaussian_filter1d((m_[None] - 1. * L / (n - 1) * np.abs(j_[:, None] - j_[None])).max(1).clip(0), 1.5, mode="nearest"), m_);      # 当たる所の手前から、45度までの坂で前へ出る
            p = p + np.c_[sd * m_, 0 * m_, 0 * m_]; lk = clear(make, p[None], s.head, GAP, 0., L, shift, 4)
        folds = crease(lk, q["crease"], dice(s.doc["seed"], q["id"] + "/溝")) if q.get("crease") else None
        x, tt = lk.x.reshape(n, m), t; h = m // 2; row = lk.x[:h][::-1]; hi = lk.top[:, ::-1]
        def strip(a, u):
            """親の上の面。u 0〜1 は横の端から端"""
            X = 2 * np.asarray(u) - 1; f = lambda A: np.stack([np.interp(a, tt, A[:, i]) for i in range(3)], 1); i = np.clip(np.asarray(a) * (n - 1), 0, n - 1.001); j = i.astype(int); g = i - j; y = np.array([np.interp(v, row, hi[b]) * (1 - c) + np.interp(v, row, hi[b + 1]) * c for v, b, c in zip(X, j, g)]); U = unit(f(lk.U)); return f(lk.path) + unit(f(lk.S)) * (X * np.interp(a, tt, lk.half))[:, None] + U * (y - .0008)[:, None], U
        P = Piece(q["id"], "lock", q["zone"], lv, lk.V, lk.F, lk.t, lk.x, strip, lk.path, np.arange(m)); P.half, P.S, P.folds = lk.half, lk.S, folds; P.u = (lk.x + 1) / 2; P.span = (float(2000 * lk.half.max()), float(L * 1000)); return [ring(P, m)]

    def _panel(s, q0, q):
        n = int(q["rows"]); P0 = np.asarray(q["points"], float) / 1000 + s.C; w = np.maximum(np.broadcast_to(np.asarray(q["width"], float), len(P0)), .3) / 2000; fine = 5 * n + 1; p, L, w, tw = rail(P0, fine, w, q["twist"]); t = 1 - (1 - np.linspace(0, 1, n)) ** 1.35; at = lambda A: np.stack([np.interp(t, np.linspace(0, 1, fine), a) for a in A.T], 1) if A.ndim > 1 else np.interp(t, np.linspace(0, 1, fine), A); p, w, tw = at(p), at(w), at(tw); th = q["thick"] / 1000 * np.minimum(1, .3 + 5 * t)
        if q["root"] != "flat": wide = float(np.interp(.12, t, w)); r0 = np.clip((1. if q["root"] == "round" else 2.6) * wide / L, 2.2 / n, .45); g0 = np.clip(t / r0, 0, 1); f0 = np.maximum(np.sqrt(1 - (1 - g0) ** 2) if q["root"] == "round" else ss(0, 1, g0) ** .8, .3 if q["root"] == "round" else .1); w = w * f0; th = th * f0 ** .8
        z = 1 - ss(.1 * q["sink"], 1.2 * q["sink"] + 1e-6, t) if q["sink"] else 0 * t; r = np.linalg.norm(p - s.C, axis=1); u0 = (p - s.C) / r[:, None]; R = s.head.radius(u0); p = p + u0 * (q["order"] * STEP * (1 - z) + np.where(R > .05, (R + q["under"] / 1000 - r) * z, 0))[:, None]
        arc = .8 * w ** 2 / (2 * np.maximum(np.linalg.norm(p - s.C, axis=1), .03)) if q.get("arc") is None else at(rail(P0, fine, np.broadcast_to(np.asarray(q["arc"], float), len(P0)) / 1000)[2])
        T, S, U = facing(p, s.out(p)); a = np.radians(tw * (1 - z))[:, None]; S, U = S * np.cos(a) + U * np.sin(a), U * np.cos(a) - S * np.sin(a)
        def place(A, E, level):
            o = unit(A - s.C); r = np.linalg.norm(A - s.C, axis=-1); R = s.head.radius(o); m = np.where(R > .05, np.maximum(R + GAP + E - r, 0), 0) * (1 - z)[:, None]
            if m.max() > 1e-5: m = np.maximum(gaussian_filter(maximum_filter(m, 5), 2.), m); m = level(m); A = A + o * m[..., None]
            if q.get("over"):      # 重なりの順：下の束の面より外へ。頭のまわりだけ
                low = [p for k, L_ in s.kept.items() if k != q["id"] and k.startswith(tuple(q["over"])) and k in s.at for p in L_[1]]; c = np.cumsum([0] + [len(p.V) for p in low]); tree = Tree(np.concatenate([p.V for p in low]), np.concatenate([p.T + i for p, i in zip(low, c)])); o = unit(A - s.C); r = np.linalg.norm(A - s.C, axis=-1); far = .30
                h, f = tree.ray((s.C + o * far).reshape(-1, 3), -o.reshape(-1, 3), far); top = np.where(np.asarray(f) >= 0, far - np.asarray(h), 0).reshape(r.shape); m = np.clip(top + .0007 + .3 * E - r, 0, .016) * (top > .05) * ss(-.075, -.045, A[..., 2] - s.C[2]) * (1 - z)[:, None]
                if m.max() > 1e-5:      # 押す量は、流れに沿って3割6分、横に3割の傾きまでにして、面が折り重ならないようにする
                    c = np.c_[np.zeros(n), np.cumsum(np.linalg.norm(np.diff(A, axis=1), axis=2), axis=1)]; m = np.maximum(m, (m[:, None, :] - .30 * np.abs(c[:, :, None] - c[:, None, :])).max(2)); m = np.maximum(m, (m[None] - .36 * L * np.abs(t[:, None] - t[None])[..., None]).max(1)); A = A + o * level(gaussian_filter(m, (2., 1.), mode="nearest"))[..., None]
            sd = (1. if q["clear"] > 0 else -1.) if q["clear"] else 1. if A[n // 2:, :, 0].mean() > s.C[0] - .02 else -1.      # clear：よける側を設計値で決める（-1 後ろ・1 前・0 おまかせ）
            for _ in range(3):      # 肩・胸・背中に入った分を、束ごと前か後ろへ
                m = s.body.push(A, sd, gap=.007 if sd < 0 else .012).max(1)
                if m.max() < 2e-4: break
                m = np.maximum(gaussian_filter1d((m[None] - L * np.abs(t[:, None] - t[None])).max(1).clip(0), 1.5, mode="nearest"), m); A = A + np.stack([sd * m, 0 * m, 0 * m], 1)[:, None]
            return A
        V, F, tt, xx, uu, dark, A, X, root, where = surface(q, dice(s.doc["seed"], q["id"]), t, p, S, U, w, th, L, arc, place, bool(s.doc.get("thin"))); O = s.out(A)
        def strip(a, u): i = np.clip(np.interp(np.asarray(a), t, np.arange(n)), 0, n - 1.001); j = i.astype(int); g = (i - j)[:, None]; f = lambda k: np.stack([[np.interp(v, X[b], A[b, :, c]) for c in range(3)] for v, b in zip(np.asarray(u), k)]); Y = f(j) * (1 - g) + f(j + 1) * g; return Y - s.out(Y) * .0008, s.out(Y)
        P = Piece(q["id"], "panel", q["zone"], q["level"], V, F, tt, xx, strip, p, root, uu, (float(2000 * w.max()), float(L * 1000))); P.half, P.S, P.dark = w, S, (X, dark, t); return [lay(P, *where)]

    def _leaf(s, q0, q):
        """手本の絵から起こした束。lines の間をなめらかに張り、厚みを付けて閉じる"""
        from .paint import PADX, size, tone
        L = np.asarray(q["lines"], float) / 1000 + s.C; K, m, _ = L.shape; n = int(q["rows"]); r = np.linspace(0, 1, n); X = CubicSpline(np.linspace(0, 1, m), L, axis=1)(r); wd = np.linalg.norm(np.diff(X, axis=0), axis=2).sum(0); ln = float(np.linalg.norm(np.diff(X[K // 2], axis=0), axis=1).sum()); cut = q["carve"]
        if cut: n = int(np.clip(ln * 1000 / 4.4, n, 180)); r = np.linspace(0, 1, n); X = CubicSpline(np.linspace(0, 1, m), L, axis=1)(r); wd = np.linalg.norm(np.diff(X, axis=0), axis=2).sum(0)      # 彫る束は、谷が形になる細かさに
        c = int(np.clip(round(wd.max() * 1000 / 2.1), 10, 52)) if cut else int(np.clip(round(wd.max() * 1000 / 3.4), 8, 30)); u = np.linspace(0, 1, c + 1); u = .5 - .5 * np.cos(np.pi * u) * .55 - .45 * (.5 - u); A = CubicSpline(np.linspace(0, 1, K), X, axis=0, bc_type="natural")(u).transpose(1, 0, 2)
        if q["fin"]: mid = A.mean(1, keepdims=True); z = 1 - .9 * wd[-1] / np.maximum(wd, 1e-6) * r ** 12; A = mid + (A - mid) * z[:, None, None]; wd = wd * z      # はね毛は、先を1点までとがらせる
        if wd.min() < .0006: j = np.arange(n); g = np.flatnonzero(wd > .002); g = g if len(g) else [int(wd.argmax())]; j = np.asarray(g)[np.abs(j[:, None] - np.asarray(g)[None]).argmin(1)]; A = A + (unit(A[j, -1] - A[j, 0]) * np.maximum(.0006 - wd, 0)[:, None])[:, None] * (u - .5)[None, :, None]; wd = np.maximum(wd, .0006)      # 1点に集まる根元や先も、面をつぶさない
        e_ = np.maximum.accumulate(wd[::-1])[::-1]; e_ = gaussian_filter1d(e_, .02 * n, mode="nearest"); f_ = 1 + (np.maximum(e_ / np.maximum(wd, 1e-5), 1).clip(1, 2.2) - 1) * ss(.45, .6, r) * (not q["body"]); mid = A.mean(1, keepdims=True); A = mid + (A - mid) * f_[:, None, None]; wd = wd * f_      # 先の方で、いったん細くなってからふくらむ「しずく」にしない
        o = s.out(A); N = unit(np.cross(np.gradient(A, axis=0), np.gradient(A, axis=1))); N = N * (q["face"] or np.sign((N * o).sum() + 1e-12)); N = unit(gaussian_filter(N, (1.2, 1.2, 0), mode="nearest") + .4 * o * (not q["face"])); x = 2 * u - 1; W = np.maximum(wd / 2, 1e-5)[:, None]; th = np.minimum(q["thick"] / 1000 * np.minimum(1, .35 + 5 * r), 1.1 * wd + 2e-4)[:, None]; body = th * (1 - .82 * np.abs(x) ** 3)[None]; h = np.minimum(q["bulge"] / 1000, .30 * W) * (1 - x ** 2)[None] - np.minimum(q["tuck"] / 1000, .35 * W) * np.exp(-(1 - np.abs(x))[None] * W / max(.0035, .9 * q["tuck"] / 1000))
        pic = q.get("pic"); P = Piece(q["id"], "panel", q["zone"], q["level"], None, None, None, None); P.span = (float(wd.max() * 1000), ln * 1000); P.pic, P.flat, P.calm, P.join = pic, q["flat"], q["calm"], q["seam"] >= 1
        if pic and q["relief"]:      # 絵の線の所を、浅い溝にする
            b = tone(pic, np.repeat(r[:, None], c + 1, 1), np.repeat(u[None], n, 0)); g = gaussian_filter(np.clip((.62 - b) / .4, 0, 1), (1.6, .7)); h = h - np.minimum(q["relief"] / 1000, .12 * W) * g * np.clip((1 - np.abs(x)) / .12, 0, 1)[None] * ss(.03, .15, r)[:, None]
        if cut: M, P.pit = carve.field(pic, *P.span, cut, dice(s.doc["seed"], q["id"] + "/彫り"), q["grain"], (lambda w_, h_: carve.comb(unit(A - s.C), np.asarray(q["to"], float), w_, h_, dice(s.doc["seed"], "結び目へ"))) if q.get("to") else (lambda w_, h_: carve.fin(w_, h_, dice(s.doc["seed"], q["id"] + "/はね"), np.sign(q["fin"]), abs(q["fin"]) if abs(q["fin"]) < 1 else .34)) if q["fin"] else None); P.bake, P.grid = q["bake"], (n, c + 1); h = h + .001 * carve.at(M, np.repeat(r[:, None], c + 1, 1), np.repeat(u[None], n, 0)) * np.minimum(1, W / .018) * np.clip((1 - np.abs(x)) / .10, 0, 1)[None]      # 細い所ほど浅く
        h = h * ss(0, .14, r)[:, None]
        if q["body"]: z = q["body"] * W * ss(q["swell"], min(q["swell"] + .4, 1), r)[:, None]; h = h + .62 * z * (1 - np.abs(x) ** 1.7)[None]; body = body + z * (1 - np.abs(x) ** 2.4)[None]      # 平たい板でなく、断面がレンズ形の立体にする。body は 厚み÷幅、swell から先でふくらむ
        A = A + N * h[..., None] + o * (q["order"] * STEP); A = A - o * (.0075 * (1 - ss(.10 * q["sink"], 1.4 * q["sink"] + 1e-6, r)))[:, None, None] if q["sink"] else A; A = s._clear(A, body, r, ln, q["clear"]); B = A - N * body[..., None]; k = c + 1; F = grid_faces(n, k) if False else None
        idx = np.arange(2 * n * k).reshape(2, n, k); a, b = idx; F = [np.stack([a[:-1, :-1], a[:-1, 1:], a[1:, 1:], a[1:, :-1]], -1).reshape(-1, 4), np.stack([b[:-1, :-1], b[1:, :-1], b[1:, 1:], b[:-1, 1:]], -1).reshape(-1, 4), np.stack([a[:-1, 0], a[1:, 0], b[1:, 0], b[:-1, 0]], -1), np.stack([a[:-1, -1], b[:-1, -1], b[1:, -1], a[1:, -1]], -1), np.stack([a[0, :-1], b[0, :-1], b[0, 1:], a[0, 1:]], -1), np.stack([a[-1, :-1], a[-1, 1:], b[-1, 1:], b[-1, :-1]], -1)]; F = np.concatenate(F); V = np.concatenate([A.reshape(-1, 3), B.reshape(-1, 3)]); v = V[F]
        if (v.mean(1) * np.cross(v[:, 2] - v[:, 0], v[:, 3] - v[:, 1])).sum() < 0: F = F[:, ::-1]
        t = np.repeat(r[:, None], k, 1).ravel(); xx = np.repeat(x[None], n, 0).ravel(); P.V, P.F, P.t, P.x = V, F, np.r_[t, t], np.r_[xx, xx]; P.back = np.r_[np.zeros(n * k, bool), np.ones(n * k, bool)]; P.P = A[:, c // 2]; P.root = np.r_[a[0], b[0]]; P.half, P.S = wd / 2, unit(A[:, -1] - A[:, 0]); uu = np.repeat(u[None], n, 0).ravel(); e = PADX / size(P)[0]; P.u = np.r_[e + (1 - 2 * e) * uu, e + (1 - 2 * e) * uu if pic.get("both") else 0 * uu] if pic else np.r_[uu, uu]; P.dark = None
        def strip(a_, u_): i = np.clip(np.asarray(a_) * (n - 1), 0, n - 1.001); j = i.astype(int); g = (i - j)[:, None]; f = lambda M, q_: np.stack([[np.interp(v_, u, M[b_, :, d]) for d in range(3)] for v_, b_ in zip(np.asarray(u_), q_)]); Y = f(A, j) * (1 - g) + f(A, j + 1) * g; return Y, s.out(Y)
        P.strip = strip; i, j = np.mgrid[:n, :k]; return [lay(P, np.r_[i.ravel(), i.ravel()], np.r_[j.ravel(), j.ravel() + k], (0, k - 1, k, 2 * k - 1))]

    def _clear(s, A, E, t, L, clear):
        """格子 A (行,列,3) を、頭と体の外へ。E は厚み"""
        o = unit(A - s.C); r = np.linalg.norm(A - s.C, axis=-1); R = s.head.radius(o); m = np.where(R > .05, np.maximum(R + GAP + E - r, 0), 0)
        if m.max() > 1e-5: A = A + o * np.maximum(gaussian_filter(maximum_filter(m, 5), 2.), m)[..., None]
        sd = (1. if clear > 0 else -1.) if clear else 1. if A[len(A) // 2:, :, 0].mean() > s.C[0] - .02 else -1.
        for _ in range(3):
            m = s.body.push(A, sd, gap=.007 if sd < 0 else .012).max(1)
            if m.max() < 2e-4: break
            m = (m[None] - .55 * L * np.abs(t[:, None] - t[None])).max(1).clip(0); g = gaussian_filter1d(m, .06 * len(t), mode="nearest"); m = g * min(1.6, float((m / np.maximum(g, 1e-6))[m > .5 * m.max()].max())); A = A + np.stack([sd * m, 0 * m, 0 * m], 1)[:, None]
        return A

    def _sheet(s, q0, q):
        L = np.stack([rail(np.asarray(l, float) / 1000 + s.C, ROWS)[0] for l in q["lines"]]); K = len(L); closed = q["closed"]; seg = K if closed else K - 1; G = np.concatenate([L, L[:1]]) if closed else L; k = np.arange(len(G)); f = CubicSpline(k, np.eye(len(G)) if not closed else np.r_[np.eye(K), np.eye(K)[:1]], bc_type="periodic" if closed else "natural"); rows = np.linspace(0, 1, ROWS); at = lambda t: (lambda x: (lambda i, g: L[:, i] * (1 - g)[None, :, None] + L[:, i + 1] * g[None, :, None])(np.minimum(x.astype(int), ROWS - 2), x - np.minimum(x.astype(int), ROWS - 2)))(np.clip(t, 0, 1) * (ROWS - 1))
        surf = lambda t, u: np.einsum("...ck,k...d->...cd", f(u), at(t))                       # t (n)、u (n,列) → (n,列,3)
        cut = q["split"]; g = np.clip((rows - cut) / max(1 - cut, 1e-6), 0, 1) if cut < 1 else 0 * rows; rs = int(np.flatnonzero(g <= 0)[-1]); rng = dice(s.doc["seed"], q["id"]); tips = q.get("tips") or (rng.uniform(.86, 1., seg).tolist() if cut < 1 else [1.] * seg); v = np.linspace(0, 1, COLS + 1); wd = np.sqrt(np.clip(1 - g ** 2.4, 0, 1)) * (1 - .07 * np.minimum(1, 12 * g)); wd[-1] = max(wd[-1], .02); th = q["thick"] / 1000
        # 1) 厚みの無い面 X（区切り, 行, 列）を置く
        tj = np.stack([np.where(rows > cut, cut + (rows - cut) * tips[j], rows) for j in range(seg)]); X = np.stack([surf(tj[j], j + .5 + (v - .5) * wd[:, None]) for j in range(seg)]); fade = ss(0, .2, rows)[:, None]; body = th * (.35 + .65 * np.minimum(1, 4 * rows))[:, None] * np.maximum(wd, .12)[:, None] * (1 - .55 * (2 * v - 1) ** 4 * (g[:, None] > 0)); wide = lambda Y: np.concatenate(list(Y), 1); split = lambda M: M.reshape(ROWS, seg, COLS + 1).transpose(1, 0, 2); thick = np.tile(body, seg)
        # 2) 頭の中へ入る所を、まわりごとなだらかに外へ
        Y = wide(X); o = unit(Y - s.C); r = np.linalg.norm(Y - s.C, axis=-1); R = s.head.radius(o); m = np.where(R > .05, np.maximum(R + GAP + q["order"] * STEP + thick - r, 0), 0); m = np.maximum(m, gaussian_filter(maximum_filter(m, 5), 2.)); X = X + unit(X - s.C) * split(m)[..., None]
        # 3) 体に入る所を前か後ろへ。毛先の長さが房ごとに違うので、同じ高さどうしの表（level）でならす
        col = np.repeat(np.arange(seg), COLS + 1); level = lambda M, back: np.stack([np.interp(tj[c], rows, M[:, a]) if back else np.interp(rows, tj[c], M[:, a]) for a, c in enumerate(col)], 1)
        for _ in range(3):
            W = wide(X); sd = np.where(W[ROWS // 3:, :, 0].mean(0) > s.C[0] + .03, 1., -1.); m = s.body.push(W, sd[None], gap=.003 + th)
            if m.max() < 2e-4: break
            m = maximum_filter(level(m, False), (5, 1)); arc = np.concatenate([np.zeros((ROWS, 1)), np.cumsum(np.linalg.norm(np.diff(W, axis=1), axis=2), axis=1)], 1); m = (m[:, None] - .12 * np.abs(arc[:, :, None] - arc[:, None])).max(2)      # 隣との差を、離れた分の1割ほどに抑える（急に変えると面が折り重なる）
            m = split(level(gaussian_filter1d(np.maximum(m, 0), 2., axis=0, mode="nearest"), True) * sd); c = m.mean(2, keepdims=True); X[..., 0] += c + (m - c) * wd[None, :, None]      # 細る毛先では、差も幅と一緒に狭める
        # 4) 動かした後の面の向きへ、溝・ふくらみ・厚みを付ける。分かれた先の裏は少し細くして、隣とぶつけない
        top, bot = [], []; calm = []; ease = q["ease"]; late = np.r_[0, dice(s.doc["seed"], q["id"] + "/裏").uniform(0, .45, seg - 1), 0] if ease else None
        def soft(j):      # 裏の面だけ：割れ始めを溝ごとにずらし、すき間と縁の薄さを ease の長さでゆっくり付ける。表の面と、毛先の形は変わらない
            e = np.where(v < .5, ss(late[j], min(late[j] + ease, 1.), g[:, None]), ss(late[j + 1], min(late[j + 1] + ease, 1.), g[:, None])); quick = np.minimum(1, 12 * g)[:, None]
            return ((1 - .16 * e) * (1 - .07 * e) / (1 - .07 * quick))[..., None], th * (.35 + .65 * np.minimum(1, 4 * rows))[:, None] * np.maximum(wd, .12)[:, None] * (1 - .55 * (2 * v - 1) ** 4 * e), e
        for j in range(seg):
            Y = X[j]; O = s.out(Y); N = unit(np.cross(np.gradient(Y, axis=0), np.gradient(Y, axis=1))); N = N * np.sign((N * O).sum() + 1e-12); N[-1] = N[-3:-1].mean(0); N = unit(N + .15 * O); N = unit(gaussian_filter1d(N, 1., axis=0, mode="nearest")); inner = np.minimum(v, 1 - v) if closed else np.minimum(v if j else v + 9, 1 - v if j < seg - 1 else 10 - v); h = (-q["groove"] * np.exp(-(inner / .13) ** 2) + q["bulge"] * (1 - (2 * v - 1) ** 2)) / 1000 * fade * wd[:, None]; c = Y.mean(1, keepdims=True); k = (1 - .16 * np.minimum(1, 12 * g))[:, None, None]; back = body
            if ease: k, back, e_ = soft(j); calm.append((-N, np.broadcast_to(1 - BEND * e_, body.shape)))
            top.append(Y + N * h[..., None]); bot.append(c + (Y - c) * k - N * back[..., None])
        A, B = np.stack(top), np.stack(bot)
        if ease:      # 溝のすき間は 0.3 mm から、少しずつ開く。曲がった面の内側では、隣の側面とぶつかるので、境のまん中から左右へ同じだけ離す
            for j in range(seg if closed else seg - 1):
                i = (j + 1) % seg; a, b = B[j][rs + 1:, -1].copy(), B[i][rs + 1:, 0].copy(); m = (a + b) / 2; way = unit(B[i][rs + 1:, COLS // 2] - B[j][rs + 1:, COLS // 2]); open_ = np.maximum(((b - a) * way).sum(-1, keepdims=True), LEAST) / 2; near = 1 - ss(.002, .006, 2 * open_)
                B[j][rs + 1:] += ((m - way * open_ - a) * near)[:, None] * np.clip(2 * v - 1, 0, 1)[None, :, None]; B[i][rs + 1:] += ((m + way * open_ - b) * near)[:, None] * np.clip(1 - 2 * v, 0, 1)[None, :, None]
        for X in (A, B):          # 隣り合う区切りの境は同じ点に
            for j in range(seg if closed else seg - 1): i = (j + 1) % seg; y = (X[j][: rs + 1, -1] + X[i][: rs + 1, 0]) / 2; X[j][: rs + 1, -1] = X[i][: rs + 1, 0] = y
        n, w = ROWS, COLS + 1; idx = np.arange(2 * seg * n * w).reshape(2, seg, n, w)
        for side in range(2):
            for j in range(seg if closed else seg - 1): idx[side, (j + 1) % seg, : rs + 1, 0] = idx[side, j, : rs + 1, -1]
        F = []; crown = closed and np.ptp(L[:, 0], axis=0).max() < .015; extra = np.zeros((0, 3))
        if crown:      # 1周する面の頭頂は、小さなふたでふさぐ
            c = [idx[e, :, 0, :-1].reshape(-1) for e in (0, 1)]; o = idx.size; extra = np.stack([X[:, 0].reshape(-1, 3).mean(0) for X in (A, B)]); f = lambda r, v: np.stack([np.full(len(r) // 2, v), r[::2], np.roll(r, -1)[::2], np.roll(r, -2)[::2]], -1); F += [f(c[0], o)[:, ::-1], f(c[1], o + 1)]
        plain = bool(s.doc.get("thin")) and not crown; few = under(w, COLS) if plain else np.arange(w)      # 裏は、谷と縁の列だけで張る
        for j in range(seg):
            a, b = idx[0, j], idx[1, j]; e_ = b[:, few]; F += [np.stack([a[:-1, :-1], a[:-1, 1:], a[1:, 1:], a[1:, :-1]], -1).reshape(-1, 4), np.stack([e_[:-1, :-1], e_[1:, :-1], e_[1:, 1:], e_[:-1, 1:]], -1).reshape(-1, 4)]
            for e, r0 in ((0, 0 if j == 0 and not closed else rs), (-1, 0 if j == seg - 1 and not closed else rs)):
                x, y = a[r0:, e], b[r0:, e]; F.append(np.stack([x[:-1], x[1:], y[1:], y[:-1]] if e == 0 else [x[:-1], y[:-1], y[1:], x[1:]], -1))
            F += [turned(cap(a[0], b[0], few)), cap(a[-1], b[-1], few)] if plain else ([] if crown else [np.stack([a[0, :-1], b[0, :-1], b[0, 1:], a[0, 1:]], -1)]) + [np.stack([a[-1, :-1], a[-1, 1:], b[-1, 1:], b[-1, :-1]], -1)]
        F = np.concatenate(F); use, new = np.unique(F, return_inverse=True); V = np.concatenate([A.reshape(-1, 3), B.reshape(-1, 3), extra])[use]; F = new.reshape(-1, 4); T = tris(F)[0]; c = V[T] - V.mean(0); F = F if (np.cross(c[:, 0], c[:, 1]) * c[:, 2]).sum() > 0 else turned(F) if plain else F[:, ::-1]
        more = lambda X: np.r_[np.broadcast_to(X, idx.shape).reshape(-1), np.zeros(len(extra))][use]; tt, xx = more(rows[None, None, :, None]), more(2 * v - 1); W = np.stack([np.concatenate([A[j][:, (0 if j == 0 else 1):] for j in range(seg)], 1)])[0]; cols = np.linspace(0, 1, W.shape[1])
        def strip(a, u):
            i = np.clip(np.asarray(a) * (ROWS - 1), 0, ROWS - 1.001); j = i.astype(int); g_ = i - j; row = W[j] * (1 - g_)[:, None, None] + W[j + 1] * g_[:, None, None]; P = np.stack([[np.interp(x, cols, r[:, c]) for c in range(3)] for x, r in zip(np.asarray(u), row)]); return P - s.out(P) * .0008, s.out(P)
        z = np.flatnonzero(tt == 0); P = Piece(q["id"], "sheet", q["zone"], q["level"], V, F, tt, xx, strip, W[:, W.shape[1] // 2], z); ln = lambda Y, ax: np.linalg.norm(np.diff(Y, axis=ax), axis=2).sum(ax); P.u = np.r_[np.broadcast_to(((np.arange(seg)[:, None] + v) / seg)[None, :, None, :], idx.shape).reshape(-1), np.zeros(len(extra))][use]; P.span = (float(np.percentile(ln(W, 1), 80) * 1000), float(np.median(ln(W, 0)) * 1000)); P.segs, P.closed = seg, closed
        if calm:
            n_, w_ = (np.stack([x[c] for x in calm]) for c in (0, 1)); n_ = n_.copy()
            for j in range(seg if closed else seg - 1): i = (j + 1) % seg; n_[j][:, -1] = n_[i][:, 0] = unit(n_[j][:, -1] + n_[i][:, 0])      # 割れた後も、境の両側は同じ向きから始める
            z_ = lambda X: np.concatenate([np.zeros_like(X).reshape((-1,) + X.shape[3:]), X.reshape((-1,) + X.shape[3:]), np.zeros((len(extra),) + X.shape[3:])])[use]; P.rn, P.rw = z_(n_), z_(w_)
        big = idx.size; i_ = np.minimum(use, big - 1); row_, col_ = i_ % (n * w) // w, i_ // (n * w) * w + i_ % w; return [lay(P, np.where(use < big, row_, 0), np.where(use < big, col_, 2 * seg * w + use - big), [] if closed else [0, seg * w - 1])]

    def _plait(s, q):
        """3本の房を、上下を入れ替えながら編む"""
        W = q["width"] / 1000; n = 220; p, L = rail(np.asarray(q["points"], float) / 1000 + s.C, n); r = np.linalg.norm(p - s.C, axis=1); d = (p - s.C) / r[:, None]; R = s.head.radius(d); need = np.where(R > .05, np.maximum(R + .16 * W + q["order"] * STEP - r, 0), 0); p = p + d * gaussian_filter1d(need, 5., mode="nearest")[:, None]; T = unit(np.gradient(p, axis=0)); O = s.out(p); O = unit(O - (O * T).sum(1)[:, None] * T); U = np.cross(T, O); u = np.linspace(0, 1, n); e = q["taper"]; k = np.minimum(1, .30 + .70 * ss(0, e + 1e-6, u)) * np.minimum(1, .30 + .70 * ss(0, e + 1e-6, 1 - u)); K = {a: v[2] for a, v in SHAPE.items()}; K.update(tip=.02, root=1., wrap=0, groove=0, edge=1.15, twist=0, tilt=0); out = []; m = 48
        for j in range(3):
            a = 2 * np.pi * (q["turns"] * u + j / 3); P = p + U * (.205 * W * k * np.sin(a))[:, None] - O * (.10 * W * k * np.sin(2 * a))[:, None]; tw = .55 * np.cos(a); t_ = unit(np.gradient(P, axis=0)); up = unit(O + U * (.55 * np.sin(a))[:, None]); up = unit(up - (up * t_).sum(1)[:, None] * t_); half = .335 * W * k * (.58 + .42 * np.cos(a - .72 * np.pi) ** 2); L1 = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()); name = f"{q['id']}/{j}"; rng = dice(s.doc["seed"], name); lk = make_lock(name, P[None], half[None], L1, K, m, rng, up, s.C, None, thick=.155 * W * k * (.75 + .25 * np.cos(a - .72 * np.pi) ** 2))
            f = _fibre(lk, q["relief"], rng)
            P_ = Piece(name, "braid", q["zone"], q["level"], lk.V, lk.F, lk.t, lk.x, None, p, np.arange(m), (lk.x + 1) / 2, (float(2000 * half.max()), L1 * 1000)); P_.ring, P_.plait, P_.folds = m, True, f; out.append(ring(P_, m))
        return out

    def _braid(s, q0, q):
        if q.get("weave") == "plait": return s._plait(q)
        n = 150; k = q["width"] / 31000; p, L = rail(np.asarray(q["points"], float) / 1000 + s.C, n); u = np.linspace(0, 1, n); r = np.linalg.norm(p - s.C, axis=1); d = (p - s.C) / r[:, None]; R = s.head.radius(d); need = np.where(R > .05, np.maximum(R + 13 * k + q["order"] * STEP - r, 0), 0); p = p + d * np.convolve(np.pad(np.maximum(need, 0), 6, "edge"), np.ones(13) / 13, "valid")[:, None]; T = unit(np.gradient(p, axis=0)); O = s.out(p); O = unit(O - (O * T).sum(1)[:, None] * T); U = np.cross(T, O); W = q["width"] / 1000; n1 = max(int(round(q["turns"] * 3)), 2); step = 1 / (2 * n1); out = []; K = {a: v[2] for a, v in SHAPE.items()}; K.update(tip=.02, root=1., wrap=0, groove=.07, edge=1.05, twist=0, tilt=0)
        def at(s, side, up):      # 道の割合 s、横のずれ、外へのずれ → 位置
            e = s - np.clip(s, 0, 1); s = s - e; f = lambda A: np.stack([np.interp(s, u, A[:, c]) for c in range(3)], 1); return f(p) + f(T) * (e * L)[:, None] + f(U) * side[:, None] + f(O) * up[:, None]
        m = 32 if q["relief"] else 12
        def lobe(k, P, w, e, o0): rng = dice(s.doc["seed"], f"{q['id']}/{k}"); L1 = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()); lk = make_lock(f"{q['id']}/{k}", P[None], w[None], L1, K, m, rng, o0, None, thick=e); k and _fibre(lk, q["relief"], rng); out.append(Piece(f"{q['id']}/{k}", "braid", q["zone"], q["level"], lk.V, lk.F, lk.t, lk.x, None, p, np.arange(m), (lk.x + 1) / 2, (float(2000 * w.max()), L1 * 1000), ring=m, plait=m > 12)); out[-1].dark = getattr(lk, "dark", None); ring(out[-1], m)
        g = np.linspace(0, 1, 40); lobe(0, at(g, 0 * g, 0 * g - .07 * W), .30 * W * np.sin(np.pi * np.clip(.06 + .88 * g, 0, 1)) ** .4, np.full(40, .10 * W), s.out(at(g, 0 * g, 0 * g)))      # 中の芯。葉のすき間から向こうが見えないように
        g = np.linspace(0, 1, 34)
        for k in range(2 * n1):      # 外の縁の裏から出て、斜めに中央へ流れ、次の葉の上にかぶさる
            sg = 1 if k % 2 else -1; c = (k + .5) * step; small = min(1., .72 + 2.6 * min(c, 1 - c + .02)); a = c + (-2.3 + 4.7 * g) * step; f = lambda *v: PchipInterpolator([0, .15, .38, .6, .82, 1], v)(g); side = sg * W * small * f(.33, .345, .30, .205, .07, -.05); up = W * small * f(-.16, -.07, .05, .10, .05, -.09); P = at(a, side, up); prof = PchipInterpolator([0, .12, .32, .55, .8, .93, 1], [.30, .70, .98, 1, .72, .42, .12])(g); lobe(k + 1, P, .215 * W * small * prof, .165 * W * small * prof ** .8, unit(s.out(P) + .4 * sg * np.stack([np.interp(np.clip(a, 0, 1), u, U[:, i]) for i in range(3)], 1)))
        return out

    # ---- 飾りを載せるため
    def outer(s, D):
        """頭の中心 s.C から向き D (n,3) に見た、髪（無い所は頭）のいちばん外側 → (位置 (n,3), 外向き (n,3), 束の名前。頭なら空)"""
        D = unit(np.asarray(D, float).reshape(-1, 3)); o = np.cumsum([0] + [len(p.V) for p in s.pieces]); tr = Tree(np.concatenate([p.V for p in s.pieces]), np.concatenate([p.T + k for p, k in zip(s.pieces, o)])); own = np.repeat(np.arange(len(s.pieces)), [len(p.T) for p in s.pieces]); t, f = tr.ray(s.C + D * .6, -D, .6); r = s.head.radius(D); hit = (f >= 0) & (.6 - t > r); n = D.copy(); n[hit] = tr.normal(np.asarray(f[hit], int)); n = n * np.where((n * D).sum(1) < 0, -1, 1)[:, None]; return s.C + D * np.where(hit, .6 - t, r)[:, None], n, [s.pieces[own[k]].id if h else "" for k, h in zip(f, hit)]

    # ---- 部品
    def part(s):
        """全部の束を1つの部品に。頭の骨に付ける（揺れの骨はまだ）。piece・pieces に束の番号と名前"""
        return s._part(atlas)

    def _part(s, paint):
        A, B = lin(s.doc["color"]["root"]), lin(s.doc["color"]["tip"]); V, T, C, I, N, O, Q, H, o = [], [], [], [], [], [], [], [], 0
        s.fall = .75 * max((s.C[2] + .06 - min(p.V[:, 2].min() for p in s.pieces)) if s.pieces else 0, .2)      # 毛先への色の移りは、束ごとでなく髪全体の高さで
        for i, p in enumerate(s.pieces):
            k = ss(.04, max(.16, s.fall), s.C[2] + .06 - p.V[:, 2])[:, None]; tone = 1 + .05 * dice(s.doc["seed"], p.of + "/色").uniform(-1, 1); c = (A * (1 - k) + B * k) * (1 - .18 * np.abs(p.x) ** 4)[:, None] * tone; V.append(p.V); T.append(p.T + o); C.append(np.clip(c, 0, 1)); N.append(p.N); O.append(np.full(len(p.V), i)); H.append(HIDE * (1 - ss(p.seam - .12, p.seam + .08, p.t)) if p.seam else 0 * p.t); Q.append(p.F + o); I.append(INK[p.level] * (.45 if p.kind == "sheet" else 1) * (ss(.04, .3, p.t) if p.kind in ("lock", "panel") else .3 + .7 * ss(0, .1, p.t)) * (1 - .75 * ss(.8, 1, p.t))); o += len(p.V)
        if not V: raise ValueError("髪に束がありません")
        V, T, C, I, N, O, Q, H = (np.concatenate(x) for x in (V, T, C, I, N, O, Q, H)); G = np.arange(len(V)); mat = Material("Hair", (1, 1, 1), "hair", vcol=True, sphere=.18, ink=.8); uv = None; pic = check(s.doc.get("paint"))
        if pic:
            im, uv = paint([full(p) for p in s.pieces], pic, s.doc["seed"], s.C, s.drawn); uv = np.concatenate([a[p.whole[1]] if p.whole else a for p, a in zip(s.pieces, uv)]); mat = Material("Hair", (1, 1, 1), "hair", texture=im, sphere=.18, ink=.8, ink_color=tuple(lin(pic["ink"])) if pic["ink"] else None)
            if pic["ramp"]: mat.rim, mat.ink, mat.receive, k = 0., 1.05, .6, [lin(pic["ramp"][int(round(v * (len(pic["ramp"]) - 1)))]) for v in (.42, .8)]; mat.shade = tuple(np.clip(np.asarray(k[0]) / np.maximum(k[1], .02), .45, .92) * (.5 if not any(p.pit is not None for p in s.pieces) else 1.) + (.5 if not any(p.pit is not None for p in s.pieces) else 0.))      # 影の色も絵にそろえる。影は絵の中に描いてあるので、光の影は弱く重ねる; C = np.ones_like(C)
            if any(p.closed or p.pic for p in s.pieces):      # 1周する面のつなぎ目は、画像の右端を使う点を足す（形は同じ点なので weld でまとめる）
                w = im.shape[1]; own = np.repeat(np.arange(len(s.pieces)), [len(p.V) for p in s.pieces]); lo = np.array([uv[own == i, 0].min() for i in range(len(s.pieces))]); hi = np.array([uv[own == i, 0].max() for i in range(len(s.pieces))]); shut = np.array([p.closed or p.pic is not None for p in s.pieces]); add = {}
                for X in (T, Q):
                    bad = np.flatnonzero(shut[O[X[:, 0]]] & (np.ptp(uv[X, 0], axis=1) > .5 * (hi - lo)[O[X[:, 0]]]))
                    for r in bad:
                        for c in range(X.shape[1]):
                            v = X[r, c]
                            if uv[v, 0] < lo[O[v]] + .25 * (hi - lo)[O[v]]: X[r, c] = add.setdefault(int(v), len(V) + len(add))
                if add: k = np.fromiter(add, int); V, C, N, O, G = (np.concatenate([x, x[k]]) for x in (V, C, N, O, G)); I = np.concatenate([I, I[k]]); H = np.concatenate([H, H[k]]); e = uv[k].copy(); e[:, 0] = hi[O[k]] + np.array([p.pic is None for p in s.pieces])[O[k]] * (1 - (np.array([p.segs * COLS for p in s.pieces])[O[k]] - 1) / np.array([p.segs * COLS for p in s.pieces])[O[k]]) * (hi - lo)[O[k]]; uv = np.concatenate([uv, e])
        O, Q = [O], [Q]; q = Part(s.name, V, T, [mat], uv=uv, col=C, ink=I, N=N, W={"Head": np.ones(len(V))}, weld=G); q.ridge = H if H.any() else None; q.piece = np.concatenate(O); q.pieces = [p.id for p in s.pieces]; q.quads = np.concatenate(Q); o = np.cumsum([0] + [len(p.V) for p in s.pieces]); L = [(p.fill[0] + o[i], p.fill[1]) for i, p in enumerate(s.pieces) if p.fill]
        if L: q.fill = tuple(np.concatenate(x) for x in zip(*L))
        if s.doc.get("view"):
            from .around import keys
            q.keys.update(keys(s.doc["view"], q.V, q.piece, q.pieces, s.C, s.head))
        return q
