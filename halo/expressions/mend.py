# Copyright (c) 2026 Lida
"""表情の崩れを直す操作。表情の項目（Part.keys）だけを、場所を限って書き換える。真顔の形・重み・曲げの補正は変えない。

    apply(base, ops)      # ops は expressions.json の中身。person.build が、人物を組んだ後に当てる
どの操作も、表情 mix {項目: 量} を掛けた形の上で点を動かし、その差を項目 key へ書く（mix の量で割って戻す）。
{"op": "settle", "part": 載せた物, "of": [下の部品, …], "mixes": [表情, …], "keys": [項目, …], "low": mm, "high": mm}
    載せた物を、書いた表情の全部で、下の面から low 以上・真顔の高さ＋high 以下に収める（項目どうしの足し算になるので、まとめて1度に解く）
{"op": "front",  "part": 部品, "of": 相手, "gap": mm, …}                                相手の面より gap だけ手前へ出す（足りない所だけ）
{"op": "behind", "part": 部品, "of": 相手, "gap": mm, …}                                相手の面より gap だけ奥へ入れる（出ている所だけ）
    front・behind には、rigid 部品を丸ごと同じだけ動かす、far 相手の面から何 mm までの点を動かすか（既定 4）、spread まわりへなだらかにつなぐ回数、inner 相手の口の中・眼窩の壁を面として使う、も書ける
{"op": "lift",   "part": 舌, "mm": mm, …}                                           舌の形を保ったまま、あごを開いたときの下がりすぎを戻す
{"op": "even",   "part": 部品, "times": 回数, …}                                        隣どうしで、動く量をならす
{"op": "relax",  "part": 部品, "times": 回数, …}                                        折れて重なった所を、動いた形の上でならす
{"op": "slide",  "part": 部品, "times": 回数, "most": 倍率, …}                           面の上だけで点を滑らせ、伸びを隣へ分ける
肌を動かす操作に "carry": true を付けると、上に載せた物も同じだけ動かす。"hold": true は、唇とまぶたの縁を動かさない。
at は真顔の位置 m の列。その場所から r までは全部、そこから soft でなだらかに 0 へ。"""
import copy
from types import SimpleNamespace

import numpy as np

from ..bends.cause import touch
from ..bends.mend import field
from ..bends.skin import _net, relax, slide
from ..core.geom import Tree, unit, weld
from ..core.roles import overlay
from ..face.gaze import kind

OPS = {"settle": {"of", "mixes", "keys", "low", "high"}, "front": {"of", "gap"}, "behind": {"of", "gap"}, "lift": {"mm"}, "even": {"times"}, "relax": {"times"}, "slide": {"times", "most"}}
FAR = .004                  # 相手の面からこれより離れた点は、載っている・触れているとみなさない m
DENSE = 5000                # settle：面がこれより多い部品は細かいので、点だけで高さを測る
VIEW = ("AFXF_Design", "AFXF_High", "AFXF_Low")      # カメラの向きで変わる顔の補正
STICK = .0015, .004         # carry：真顔で肌からこの距離 m までの物は全部、そこから後の値まででなだらかに 0 へ連れて動かす
BALL, STICKER = {"sclera", "iris", "cornea"}, {"lash", "line", "brow", "lid_shade", "glint"}      # 材質の役割：目玉、面に載せる物
OUTER = ("skin", "skin_plain")


def roles(p): return {kind(m) for m in p.mats}


def card(p): """面に載せた物か（照れの赤みのように、肌のすぐ下に沈めてある物も）"""; k = roles(p); return k <= STICKER or bool(overlay(p))


def validate(ops):
    if not isinstance(ops, list): raise ValueError("expressions.json: 操作の一覧を書いてください")
    for i, q in enumerate(ops):
        k = q.get("op") if isinstance(q, dict) else None; at = f"expressions.json の {i + 1} 番目"
        if k not in OPS: raise ValueError(f"{at}: op は {'・'.join(OPS)} のどれか")
        if lack := [x for x in ("part", *(() if k == "settle" else ("mix", "key", "at", "r")), *sorted(OPS[k])) if x not in q]: raise ValueError(f"{at}（{k}）: {'・'.join(lack)} がありません")
        if k != "settle" and not abs(float(q["mix"].get(q["key"], 0))) > .05: raise ValueError(f"{at}（{k}）: mix に {q['key']} の量（0.05 より大きい値）がありません")
        if k == "lift":
            amount = float(q["mix"][q["key"]])
            if q["key"] != "jawOpen" or not np.isfinite(amount) or not 0 < float(q["mm"]) <= amount:
                raise ValueError(f"{at}（lift）: あごを開く量に応じて全開で1 mm以内を指定してください")
    return ops


def welded(p):
    """縫い目で分かれた点のまとめ。閉じた唇のように、同じ場所にあっても違う動きをする点は分ける"""
    g = p.weld if getattr(p, "weld", None) is not None else weld(p.V, 1e-6); r = np.random.default_rng(1).uniform(.5, 1.5, 400); K = [np.asarray(v, float) * r[i % 400] for i, (k, v) in enumerate(sorted(p.keys.items())) if not k.startswith("Pose.")]
    g = np.unique(g, return_inverse=True)[1].ravel()
    for x in np.asarray(sum(K)).T if K else ():      # 0.01mm より離れた所で分ける。丸めた値で比べると、境目のわずかな差で縫い目が分かれる
        o = np.lexsort((x, g)); n = np.zeros(len(g), int); n[o] = np.cumsum(np.r_[0, (g[o][1:] != g[o][:-1]) | (np.diff(x[o]) > 1e-5)]); g = n
    return g


def posed(p, mix): return p.V + sum((np.asarray(p.keys[k], float) * v for k, v in mix.items() if k in p.keys), 0.)


def faces(p, inner=False):
    """相手の面として使う三角。肌を持つ部品は、口の中や眼窩の壁を外す（inner なら、その壁だけ）"""
    k = [i for i, m in enumerate(p.mats) if (kind(m) in OUTER) != inner]
    if p.mat is None or not any(kind(m) in OUTER for m in p.mats): return p.T
    f = p.T[np.isin(p.mat, k)]; return f if len(f) else p.T


class Surface:
    """相手の面 (V, T)。高さを何度も測れるように、光線用の木と、点ごとの向きを1度だけ作る"""
    def __init__(s, V, T):
        s.V, s.T, s.tree = V, T, Tree(V, T); s.flat = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); N = np.stack([np.bincount(T.ravel(), np.repeat(s.flat[:, a], 3), len(V)) for a in range(3)], 1); s.N = unit(N); s.flat = unit(s.flat)

    def above(s, X):
        """X の各点の、面からの高さ → (高さ m。面の表の側が正, その場所の向き, 面までの距離)"""
        y, f = s.tree.near(X); v = s.T[f]; A, B, C = (s.V[v[:, a]] for a in range(3)); n = np.cross(B - A, C - A); q = np.maximum((n * n).sum(1), 1e-18); a = (np.cross(C - B, y - B) * n).sum(1) / q; b = (np.cross(A - C, y - C) * n).sum(1) / q; m = np.clip(np.stack([a, b, 1 - a - b], 1), 0, 1); n = unit(np.einsum("nkj,nk->nj", s.N[v], m / m.sum(1, keepdims=True))); flat = s.flat[f]; n = np.where(((n * flat).sum(1) > .2)[:, None], n, flat); return ((X - y) * n).sum(1), n, np.linalg.norm(X - y, axis=1)


def above(X, V, T): return Surface(V, T).above(X)


def lean(n):
    """面の向き n に対して、動かす向き。正面を向いた所は、まっすぐ前後へ動かす（正面から見た形が変わらない）。横を向いた所は面の向きのまま → 向き。n との内積は1（高さの差をそのまま掛けられる）"""
    w = np.clip((np.abs(n[:, :1]) - .25) / .25, 0, 1); v = n * (1 - w) + np.array([1., 0, 0]) * np.sign(n[:, :1]) * w; return v / np.maximum((v * n).sum(1, keepdims=True), .3)


def write(p, key, d, amount):
    """動いた形での差 d (n,3) を、項目 key へ足す"""
    i = np.abs(d).max(1) > 1e-8
    if i.any(): x = np.array(p.keys.get(key, np.zeros((len(p.V), 3))), float); x[i] += d[i] / amount; p.keys = {**p.keys, key: x}


def grouped(d, g):
    """縫い目で分かれた点を、同じだけ動かす"""
    n = np.maximum(np.bincount(g), 1); return np.stack([np.bincount(g, d[:, a]) / n for a in range(3)], 1)[g]


_tables = []


def _table(p, g):
    """点のつながり。まとめ方 g は表情の差でも変わるので、形・面・まとめ方が全部同じときだけ使い回す"""
    for V, T, G, x in _tables:
        if V is p.V and T is p.T and np.array_equal(G, g): return x
    x = _net(SimpleNamespace(V=p.V.view(), T=p.T.view()), g); _tables.append((p.V, p.T, g, x)); del _tables[:-6]; return x


def net(p, g, hold):
    """つながりの表。hold: 肌と口の中・眼窩の境（唇とまぶたの縁）も動かさない"""
    first, P, T, E, l0, free = _table(p, g)
    if hold and p.mat is not None:
        k = np.array([kind(m) in OUTER for m in p.mats])[p.mat]; a, b = np.zeros(len(P), bool), np.zeros(len(P), bool); a[T[k].ravel()] = True; b[T[~k].ravel()] = True; free = free & ~(a & b)
    return SimpleNamespace(first=first, P=P, T=T, E=E, l0=l0, free=free)


def near(s, w):
    """効きのある所と、そのとなりだけの小さな網目 → (網目, 効き, 元の番号)"""
    u, T = np.unique(s.T[(w[s.T] > .02).any(1)], return_inverse=True); at = np.full(len(s.P), -1); at[u] = np.arange(len(u)); k = (at[s.E] >= 0).all(1); return SimpleNamespace(P=s.P[u], T=T.reshape(-1, 3), E=at[s.E[k]], l0=s.l0[k], free=s.free[u], Y=s.Y[u]), w[u], u


def _shift(b, p, q):
    """front・behind：相手の面からの高さを、gap まで動かす"""
    h = b.parts[q["of"]]; g = welded(p); w = field(q, p.V); i = np.flatnonzero(w > 0)
    if not len(i): return
    F = faces(h, bool(q.get("inner"))); far = q.get("far", FAR * 1000) / 1000; X, Y = posed(p, q["mix"]), posed(h, q["mix"]); s, n, d = above(X[i], Y, F); gap = q["gap"] / 1000; need = np.where(d < far, np.maximum(gap - s, 0) if q["op"] == "front" else np.minimum(-gap - s, 0), 0.) * w[i]
    if not np.abs(need).max(initial=0) > 1e-8: return
    n = lean(n)
    if q.get("rigid"): v = unit((n * need[:, None]).sum(0)); need_ = np.maximum((n * need[:, None]) @ v, 0); D = np.tile(v * np.quantile(need_[need_ > 0], .9), (len(p.V), 1)); write(p, q["key"], D, q["mix"][q["key"]]); return
    D = np.zeros_like(X); D[i] = n * need[:, None]; D = grouped(D, g)
    if q.get("spread", 0):      # 動かした所のまわりを、なだらかにつなぐ（動かす量は減らさない）
        o = net(p, g, False); must = D[o.first]; size = np.linalg.norm(must, axis=1); Z = must.copy(); a, c = o.E.T; k = np.maximum(np.bincount(np.r_[a, c], minlength=len(Z)), 1)[:, None]
        for _ in range(int(q["spread"])):
            m = np.stack([np.bincount(np.r_[a, c], np.r_[Z[c, x], Z[a, x]], len(Z)) for x in range(3)], 1) / k; low = np.linalg.norm(m, axis=1) < size; Z = np.where(low[:, None], must, m)
        D = Z[g] * w[:, None]
    write(p, q["key"], D, q["mix"][q["key"]])


def heights(X, o, flip=False):
    """点 X の、下の面 o からの高さ → (高さ, 向き, 面の真上にある点か, 距離)"""
    s, n, d = o.above(X); return (-s if flip else s), (-n if flip else n), np.abs(np.abs(s) - d) < 3e-4, d


def _settle(b, p, q, rounds=8, ridge=.03):
    """全部の表情の高さが決めた幅に収まるように、項目ごとの差をまとめて解く。点と、三角の中央・辺の中央で測る。下の部品が2つ以上なら、どの部品よりも上に置く"""
    L = [q["of"]] if isinstance(q["of"], str) else q["of"]; g = welded(p); T, n_ = p.T, len(p.V); keys = q["keys"]; mixes = [*q["mixes"], *({k: 1.} for k in keys)]; A = np.array([[m.get(k, 0.) for k in keys] for m in mixes]); low, high = q["low"] / 1000, q["high"] / 1000; solve = np.linalg.solve(A.T @ A + ridge * np.eye(len(keys)), A.T); c = copy.copy(p); base = []; down = None
    E = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0); own = np.concatenate([np.arange(n_), T.ravel(), E.ravel()]); at = np.concatenate([np.arange(n_), n_ + np.repeat(np.arange(len(T)), 3), n_ + len(T) + np.repeat(np.arange(len(E)), 2)])      # 測る点 at を動かすのは、点 own
    if len(T) > DENSE: own, at = np.arange(n_), np.arange(n_)
    def spots(V): return V if len(T) > DENSE else np.concatenate([V, V[T].mean(1), V[E].mean(1)])
    reach = max(np.abs(posed(x, m) - x.V).max() for m in mixes for x in [p, *(b.parts[o] for o in L)]); box = p.V.min(0) - reach - 3 * FAR, p.V.max(0) + reach + 3 * FAR
    for o in L:
        q_ = b.parts[o]; F = faces(q_); F = F[((q_.V[F] > box[0]) & (q_.V[F] < box[1])).all(2).any(1)]; u, F = np.unique(F, return_inverse=True); F = F.reshape(-1, 3); K = {k: np.asarray(v, float)[u] for k, v in q_.keys.items()}; face = lambda m: Surface(q_.V[u] + sum((K[k] * w for k, w in m.items() if k in K), 0.), F)      # 近くの面だけを、表情ごとに1度だけ用意する
        rest = face({}); h, _, on, d = heights(spots(p.V), rest); close = d < FAR; flip = bool(not roles(q_) & set(OUTER) and close.any() and np.median(h[close]) < 0); h = -h if flip else h; on &= close
        if down is None: down = bool(overlay(p) and on.any() and np.median(h[on]) < 0)      # 肌のすぐ下に沈めてある物は、下に留める
        F_ = [face(m) for m in mixes]; lo = np.where(on, np.where(h > 0, np.minimum(h, low), -np.inf), low if roles(p) & {"lash", "line"} else -np.inf) if not down else np.where(on & (h < 0), h - high, -np.inf); hi = np.where(on & (h > 0), h + high, np.inf) if not down else np.where(on & (h < 0), np.maximum(h, -low), np.inf); now = [heights(spots(posed(p, m)), F_[a], flip)[0] if any(k.startswith(VIEW) for k in m) else None for a, m in enumerate(mixes)]; base.append((F_, flip, [lo if t is None else np.minimum(lo, t) for t in now], [hi if t is None else np.maximum(hi, t) for t in now]))      # カメラの向きの補正が掛かった表情は、今より沈ませない・浮かせないだけ
    lid = None
    if "lid_shade" in roles(p) and (skin := next((h for h in b.parts.values() if roles(h) & set(OUTER) and "socket" in roles(h)), None)) is not None: F = faces(skin); F = F[((skin.V[F] > box[0]) & (skin.V[F] < box[1])).all(2).any(1)]; u, F = np.unique(F, return_inverse=True); lid = [Surface(posed(skin, m)[u], F.reshape(-1, 3)) for m in mixes]
    live = np.arange(len(own) if len(T) > DENSE else 0)      # 細かい部品は、2回目から、動いた点だけを測り直す
    for step in range(rounds + 6):
        D = np.zeros((len(mixes), n_, 3))
        for a, m in enumerate(mixes):
            X = spots(posed(c, m)); pick = live if len(T) > DENSE else np.arange(len(X)); X = X[pick]; up, fall, vu, vd = np.zeros(len(X)), np.full(len(X), np.inf), np.zeros_like(X), np.zeros_like(X)
            for o, flip, lo, hi in base:
                s, n, on, d = heights(X, o[a], flip); lo, hi = lo[a][pick], hi[a][pick]; need = np.where(on & (s < lo) & (d < 2 * FAR), lo - s, 0.); k = need > up; up[k], vu[k] = need[k], lean(n[k]); over = np.where(np.isfinite(hi) & on, np.maximum(s - hi, 0), np.inf); k = over < fall; fall[k], vd[k] = over[k], lean(n[k])
            if lid is not None: h, _, on, d = heights(X, lid[a]); k = on & (h < 0) & (d < 2 * FAR); up[k] = np.minimum(up[k], np.maximum(-h[k] - 1e-4, 0))      # まぶたに隠れた影は、まぶたの手前へは出さない
            fall = np.where(np.isfinite(fall) & (step < rounds), fall, 0.)      # 両立しない所は、浮きより沈みの方が目立つ。最後は沈みだけを持ち上げる
            if len(T) > DENSE: D[a, pick] = np.where((up > 0)[:, None], vu * up[:, None], -vd * fall[:, None]); continue
            most = np.zeros(n_); np.maximum.at(most, own, up[at]); k = np.flatnonzero((up[at] > 0) & (up[at] >= most[own] - 1e-12)); D[a, own[k]] = vu[at[k]] * up[at[k], None]      # 沈みは、まわりの測る点でいちばん足りない量だけ上げる
            k = most <= 0; D[a, k] = -(vd * fall[:, None])[:n_][k]
        if np.abs(D).max() < 1e-5: break
        E_ = [grouped(x, g) for x in np.einsum("km,mnj->knj", solve, D)]; live = np.flatnonzero(np.any([np.abs(x).max(1) > 1e-7 for x in E_], 0)); [write(c, keys[a], x, 1.) for a, x in enumerate(E_)]
    p.keys = c.keys


def _even(b, p, q):
    g = welded(p); o = net(p, g, q.get("hold")); K = np.asarray(p.keys.get(q["key"], np.zeros((len(p.V), 3))), float); o.Y = K[o.first]; w = field(q, p.V)[o.first]; m, v, at = near(o, w)
    if len(at): D = np.zeros_like(o.Y); D[at] = relax(m, v, q["times"]) - m.Y; write(p, q["key"], D[g], 1.)


def _form(b, p, q):
    """relax・slide：動いた形の上で"""
    g = welded(p); o = net(p, g, q.get("hold")); o.Y = posed(p, q["mix"])[o.first]; w = field(q, p.V)[o.first]; m, v, at = near(o, w)
    if len(at): D = np.zeros_like(o.Y); D[at] = (relax(m, v, q["times"]) if q["op"] == "relax" else slide(m, v, q["times"], q["most"])) - m.Y; write(p, q["key"], D[g], q["mix"][q["key"]])


def carry(b, p, key, before, lines=False):
    """肌 p の項目 key の変化を、上に載せた物へも足す。まぶたの影は、まぶたの縁に付くので連れて行かない。lines: まつ毛も置いていく"""
    off = {"lid_shade", "lash"} if lines else {"lid_shade"}
    d = np.asarray(p.keys.get(key, 0.), float) - (0. if before is None else before)
    if np.ndim(d) < 2 or not (hot := np.abs(d).max(1) > 1e-8).any(): return
    F = faces(p); F = F[hot[F].any(1)]
    if not len(F): return
    lo, hi = p.V[F].min((0, 1)) - STICK[1], p.V[F].max((0, 1)) + STICK[1]; every = faces(p)
    for h in b.parts.values():
        if h is p or not card(h) or roles(h) & off: continue
        i = np.flatnonzero(((h.V > lo) & (h.V < hi)).all(1))
        if not len(i): continue
        v, m, y, _ = touch(p.V, every, h.V[i]); w = np.clip((STICK[1] - np.linalg.norm(h.V[i] - y, axis=1)) / (STICK[1] - STICK[0]), 0, 1); x = np.zeros_like(h.V); x[i] = np.einsum("nkj,nk->nj", d[v], m) * w[:, None]; write(h, key, x, 1.)


def _lift(b, p, q):
    """口を開くときだけ舌の下がり幅を減らす。別の素体で動きが小さいときも上向きにしない。"""
    key = q["key"]
    if key != "jawOpen" or key not in p.keys or roles(p) != {"tongue"}: return
    amount = float(q["mix"][key])
    down = -np.median(p.keys[key][:, 2]) * amount
    if down <= 0: return
    d = np.zeros_like(p.V, dtype=float)
    d[:, 2] = min(float(q["mm"]) / 1000, down)
    write(p, key, d, amount)


DO = {"settle": _settle, "front": _shift, "behind": _shift, "lift": _lift, "even": _even, "relax": _form, "slide": _form}


def apply(b, ops):
    """操作を順に当てる。無い部品の操作は飛ばす → 当てた数"""
    n = 0
    for q in validate(ops):
        of = q.get("of", []); of = [of] if isinstance(of, str) else of
        if any(k not in b.parts for k in (q["part"], *of)): continue
        p = b.parts[q["part"]]; old = p.keys.get(q.get("key")); DO[q["op"]](b, p, q); n += 1
        if q.get("carry"): carry(b, p, q["key"], old, q["carry"] == "lines")
    return n


def trial(b, ops):
    """元の人物を変えずに操作を当てる → {書き換わった部品の名前: 新しい部品}"""
    c = copy.copy(b); c.parts = {n: copy.copy(p) for n, p in b.parts.items()}; apply(c, ops); return {n: p for n, p in c.parts.items() if p.keys is not b.parts[n].keys}
