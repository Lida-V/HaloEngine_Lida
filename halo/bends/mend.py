# Copyright (c) 2026 Lida
"""曲げ崩れを直す操作。人物の部品の重みと曲げの補正だけを、場所を限って書き換える（lift だけは、立ち姿の形も mm 単位で動かす）。

    apply(base, ops)      # ops は bends.json の中身。person.build が、人物を組んだ最後に当てる
{"op": "match", "part": 部品, "to": 相手, "at": [[x, y, z], …], "r": m, "soft": m}   重みと補正を、いちばん近い相手の面に合わせる（"what": "weights"・"keys" で片方だけ。"far": m で、合わせる相手までの距離の上限を変える。ゆったりした袖の下の腕など）
{"op": "grip",  "part": 部品, "at", "r", "soft"}                                     固い部品の縁を、その部品の大半が付いている骨だけに付ける
{"op": "solid", "part": 部品, "at", "r"}                                             小さい塊ごとに、重みと補正を1つにそろえる（石・金具が曲がらない）
{"op": "hang",  "part": 部品, "to": 相手, "at", "r"}                                     下がる飾りを、塊ごとに、相手のいちばん近い1点と同じ重み・補正にする（形は変わらず、付け根が離れない）
{"op": "even",  "part": 部品, "at", "r", "soft", "times": 回数}                      隣どうしで重みと補正をならす
{"op": "lift",  "part": 部品, "from": 相手, "at", "r", "soft", "mm": 量}             立ち姿で、相手の面から外へ離す（mm を負にすると、服の下の肌を内側へ逃がす）
{"op": "thick", "part": 部品, "key": 動き, "amount": 割合, …}                             曲げると痩せる関節の太さを戻す（joint.py）
{"op": "slide"・"relax", "part": 部品, "turn": 姿勢, "key": 補正の名前, …}             曲げた形の上で点を動かす（skin.py）
体の肌の重み・補正を変える操作に "carry": true を付けると、上に着た物も同じだけ動かす（すき間が保たれる）。
at は立ち姿（T字）の位置 m。その場所から r までは全部、そこから soft でなだらかに 0 へ。"""
import copy
from contextvars import ContextVar

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from ..core.geom import weld
from ..quality.topo import groups
from .cause import SOLID, touch
from . import joint

OPS = {"match": {"to"}, "grip": set(), "solid": set(), "hang": {"to"}, "even": set(), "lift": {"from", "mm"}, "slide": {"turn", "key"}, "relax": {"turn", "key"}, "thick": {"key", "amount"}}
FAR = .012       # match で、これより遠い相手には合わせない m
WIDE = .06       # far に書ける上限 m。これより離れた服は、体の別の所を覆っている
RIDE = .15, .002  # carry で、肌に載っているとみなす違い：骨の重みの差の合計と、補正の差 m【仮】
HEAD = "Pose."   # 曲げの補正の名前の頭


class Memo:
    """1回の apply の間だけの計算の控え。元の配列そのもの（is）で見分け、配列を持ち続けるので、捨てた配列の番号の使い回しで取り違えない"""
    def __init__(s): s.kept, s.skins = {}, {}

    def once(s, name, src, make):
        key = (name, *map(id, src))
        if key not in s.kept: s.kept[key] = src, make()
        return s.kept[key][1]

    def clear(s): s.kept.clear(); s.skins.clear()


_memo = ContextVar("bends_memo", default=None)      # apply の外では None（控えを使わない）


def once(name, src, make):
    m = _memo.get(); return make() if m is None else m.once(name, src, make)


def validate(ops):
    if not isinstance(ops, list): raise ValueError("bends.json: 操作の一覧を書いてください")
    for i, q in enumerate(ops):
        k = q.get("op") if isinstance(q, dict) else None
        if k not in OPS: raise ValueError(f"bends.json の {i + 1} 番目: op は {'・'.join(OPS)} のどれか")
        if lack := [x for x in ("part", "at", "r", *sorted(OPS[k])) if x not in q]: raise ValueError(f"bends.json の {i + 1} 番目（{k}）: {'・'.join(lack)} がありません")
        if "far" in q and not (k == "match" and isinstance(q["far"], (int, float)) and 0 < q["far"] <= WIDE): raise ValueError(f"bends.json の {i + 1} 番目（{k}）: far は match だけの項目で、0 より大きく {WIDE} m までです")
        if k == "thick" and not (isinstance(q["amount"], (int, float)) and 0 < q["amount"] <= 1.5): raise ValueError(f"bends.json の {i + 1} 番目（thick）: amount は 0 より大きく 1.5 までです")
    return ops


def field(q, V):
    """点ごとの効き 0〜1"""
    d = cKDTree(np.asarray(q["at"], float).reshape(-1, 3)).query(V)[0]; s = float(q.get("soft", 0)); t = np.clip(1 - (d - q["r"]) / s, 0, 1) if s > 0 else (d <= q["r"]).astype(float); return t * t * (3 - 2 * t)


def welded(p): return p.weld if getattr(p, "weld", None) is not None else once("weld", (p.V,), lambda: weld(p.V, 1e-6))


def _clumps(h):
    """部品のつながった塊 → (点ごとの塊の番号, 塊ごとの点の数, 点ごとの「小さい塊か」)。読むだけにする"""
    g = welded(h)
    def make():
        T = g[h.T]; c = groups(g.max() + 1, np.r_[T[:, 0], T[:, 1]], np.r_[T[:, 1], T[:, 2]])[g]; size = np.bincount(c, minlength=c.max() + 1)
        lo, hi = np.full((c.max() + 1, 3), np.inf), np.full((c.max() + 1, 3), -np.inf); np.minimum.at(lo, c, h.V); np.maximum.at(hi, c, h.V); return c, size, np.linalg.norm(hi - lo, axis=1)[c] < SOLID
    return once("clumps", (h.V, h.T, g), make)


def _pick(x, i, tail=()):
    """要る点だけを取り出してから float にする。無い物は 0"""
    return np.zeros((*i.shape, *tail)) if x is None else np.asarray(np.asarray(x)[i], float)


def blend(p, i, w, W, K):
    """点 i の重みと補正を、割合 w で W {骨: 値}・K {キー: (n,3)} へ寄せる。None は触らない"""
    n = len(p.V)
    if W is not None:
        new = {}
        for k in dict.fromkeys([*p.W, *W]):
            x = np.array(p.W.get(k, np.zeros(n)), float); x[i] = x[i] * (1 - w) + W.get(k, np.zeros(len(i))) * w
            if x.any(): new[k] = x
        X = np.stack(list(new.values())); j = X[:, i]; keep = np.argsort(np.argsort(-j, 0, kind="stable"), 0) < 4; j = np.where(keep, j, 0); X[:, i] = j / np.maximum(j.sum(0), 1e-12); p.W = {k: X[a] for a, k in enumerate(new) if X[a].any()}
    if K is not None:
        keys = dict(p.keys)
        for k in dict.fromkeys([*(k for k in p.keys if k.startswith(HEAD)), *K]):
            x = np.array(p.keys.get(k, np.zeros((n, 3))), float); x[i] = x[i] * (1 - w[:, None]) + K.get(k, np.zeros((len(i), 3))) * w[:, None]
            if np.abs(x).max() > 1e-7: keys[k] = x
            else: keys.pop(k, None)
        p.keys = keys


def _match(b, p, q):
    """縫い目で分かれた点も同じ値になるよう、点のまとめごとに相手を選ぶ"""
    h = b.parts[q["to"]]; w = field(q, p.V); g = welded(p); i = np.flatnonzero(w > 0)
    if not len(i): return
    v, m, y, _ = touch(h.V, h.T, p.V[i]); far = np.linalg.norm(p.V[i] - y, axis=1); w = w[i] * np.clip(2 - far / q.get("far", FAR), 0, 1); what = q.get("what", "both"); u, first, inv = np.unique(g[i], return_index=True, return_inverse=True); v, m, w = v[first][inv.ravel()], m[first][inv.ravel()], w[first][inv.ravel()]
    W = {k: (np.asarray(x, float)[v] * m).sum(1) for k, x in h.W.items()} if what != "keys" else None; K = {k: np.einsum("nkj,nk->nj", np.asarray(x, float)[v], m) for k, x in h.keys.items() if k.startswith(HEAD)} if what != "weights" else None; blend(p, i, w, W, K)


def _grip(b, p, q):
    w = field(q, p.V); i = np.flatnonzero(w > 0); s = {k: float(np.asarray(x).sum()) for k, x in p.W.items()}; k = max(s, key=s.get)
    if len(i): blend(p, i, w[i], {k: np.ones(len(i))}, None)


def _solid(b, p, q):
    g = welded(p); T = g[p.T]; c = groups(g.max() + 1, np.r_[T[:, 0], T[:, 1]], np.r_[T[:, 1], T[:, 2]])[g]; near = np.unique(c[field(q, p.V) > 0]); lo, hi = np.full((c.max() + 1, 3), np.inf), np.full((c.max() + 1, 3), -np.inf); np.minimum.at(lo, c, p.V); np.maximum.at(hi, c, p.V); near = near[np.linalg.norm(hi - lo, axis=1)[near] < q.get("size", SOLID)]
    i = np.flatnonzero(np.isin(c, near))
    if not len(i): return
    j = np.unique(c[i], return_inverse=True)[1].ravel(); n = np.bincount(j); mean = lambda x: (np.bincount(j, x[i]) / n)[j]
    blend(p, i, np.ones(len(i)), {k: mean(np.asarray(x, float)) for k, x in p.W.items()}, {k: np.stack([mean(np.asarray(x, float)[:, a]) for a in range(3)], 1) for k, x in p.keys.items() if k.startswith(HEAD)})


def _hang(b, p, q):
    h = b.parts[q["to"]]; g = welded(p); T = g[p.T]; c = groups(g.max() + 1, np.r_[T[:, 0], T[:, 1]], np.r_[T[:, 1], T[:, 2]])[g]; on = field(q, p.V) > 0; tree = cKDTree(h.V)
    for k in np.unique(c[on]):
        i = np.flatnonzero(c == k)
        if not on[i].all(): continue                       # 場所の外まで続く物（脚の肌など）は、飾りではない
        d, j = tree.query(p.V[i]); j = j[d.argmin()]
        if d.min() > FAR: raise ValueError(f"bends の hang: {q['part']} の飾りから {q['to']} まで {d.min() * 1000:.0f} mm 離れています")
        blend(p, i, np.ones(len(i)), {n: np.full(len(i), float(np.ravel(x)[j])) for n, x in h.W.items()}, {n: np.repeat(np.asarray(x, float)[j][None], len(i), 0) for n, x in h.keys.items() if n.startswith(HEAD)})


def _even(b, p, q):
    g = welded(p); m = g.max() + 1; T = g[p.T]; E = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0); E = E[E[:, 0] != E[:, 1]]; n = np.maximum(np.bincount(g, minlength=m), 1); mean = lambda X: np.stack([np.bincount(g, X[:, k], m) for k in range(X.shape[1])], 1) / n[:, None]
    P = mean(p.V); w = field(q, P); on = np.flatnonzero(w > 0)
    if not len(on): return
    # 長い辺ほど弱くつなぐ（細かい所と粗い所が混ざっていても、同じ広さでならす）
    l = 1 / np.maximum(np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1), 1e-4); A = coo_matrix((np.r_[l, l], (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (m, m)).tocsr()[on]; s = np.maximum(np.asarray(A.sum(1)).ravel(), 1e-12)[:, None]
    bones = list(p.W); names = [k for k in p.keys if k.startswith(HEAD)]; what = q.get("what", "both"); X = np.concatenate([np.stack([np.asarray(p.W[k], float) for k in bones], 1)] + [np.asarray(p.keys[k], float) for k in names], 1); Y = mean(X)
    # times 回ならした先を、連立方程式で1度に解く。範囲の外の点は、動かない縁になる
    t = .5 * int(q.get("times", 20)) * w[on, None]; B = A.multiply(t / s).tocsr(); inside = np.zeros(m, bool); inside[on] = True; out = np.flatnonzero(~inside); M = (diags((1 + t).ravel()) - B[:, on]).tocsc(); Y[on] = splu(M).solve(np.asarray(Y[on] + B[:, out] @ Y[out]))
    i = np.flatnonzero(w[g] > 0); Z = Y[g[i]]; e = len(bones); blend(p, i, np.ones(len(i)), {k: Z[:, a] for a, k in enumerate(bones)} if what != "keys" else None, {k: Z[:, e + 3 * a:e + 3 * a + 3] for a, k in enumerate(names)} if what != "weights" else None)


def _lift(b, p, q):
    h = b.parts[q["from"]]; w = field(q, p.V); i = np.flatnonzero(w > 0)
    if not len(i): return
    _, _, y, n = touch(h.V, h.T, p.V[i]); g = welded(p); d = np.zeros((g.max() + 1, 3)); c = np.zeros(g.max() + 1); s = np.where(((p.V[i] - y) * n).sum(1) >= -.002, 1., 0.) * np.clip(2 - np.linalg.norm(p.V[i] - y, axis=1) / FAR, 0, 1) * w[i]; np.add.at(d, g[i], n * s[:, None]); np.add.at(c, g[i], 1.); V = np.array(p.V); V[i] += (d / np.maximum(c, 1)[:, None])[g[i]] * q["mm"] / 1000; p.V = V


def _bend(b, p, q):
    from . import skin
    skin.bend(b, p, q, field(q, p.V), welded(p), _memo.get())


def _thick(b, p, q): joint.bend(b, p, q, field(q, p.V), None)


def carry(b, p, W, K):
    """肌 p の重み W・補正 K（直す前）からの変化を、肌に載っている部品へも足す。小さい塊（石・金具）は、塊ごとに同じだけ"""
    n = len(p.V); dW = {k: np.asarray(p.W.get(k, np.zeros(n)), float) - np.asarray(W.get(k, np.zeros(n)), float) for k in dict.fromkeys([*W, *p.W]) if p.W.get(k) is not W.get(k)}; dW = {k: v for k, v in dW.items() if np.abs(v).max() > 1e-6}; zero = np.zeros((n, 3)); dK = {k: np.asarray(p.keys.get(k, zero), float) - np.asarray(K.get(k, zero), float) for k in dict.fromkeys([*K, *p.keys]) if p.keys.get(k) is not K.get(k)}; dK = {k: v for k, v in dK.items() if np.abs(v).max() > 1e-6}
    hot = np.zeros(n, bool)
    for v in dW.values(): hot |= np.abs(v) > 1e-6
    for v in dK.values(): hot |= np.abs(v).max(1) > 1e-6
    if not hot.any(): return
    F = p.T[hot[p.T].any(1)]
    if not len(F): return
    P = p.V[np.unique(F)]; tree = cKDTree(P); low, high = P.min(0) - .051, P.max(0) + .051; off = set(getattr(b, "helpers", ()) or ())
    for name, h in b.parts.items():
        if h is p or name in off or "Hair" in name or name.startswith("髪") or not len(h.T): continue
        i = np.flatnonzero(((h.V >= low) & (h.V <= high)).all(1))      # 箱の外の点は .05 m より必ず遠い
        if not len(i): continue
        i = i[tree.query(h.V[i], distance_upper_bound=.05)[0] < .05]
        if not len(i): continue
        v, m, y, _ = touch(p.V, F, h.V[i]); w = np.clip(2 - np.linalg.norm(h.V[i] - y, axis=1) / FAR, 0, 1); k = w > 0; i, v, m, w = i[k], v[k], m[k], w[k]
        if not len(i): continue
        # 肌と一緒に動いていた物だけを連れて動かす（靴の上の飾りのように、近くても肌に載っていない物は動かさない）。つながった塊ごとに決める
        apart = np.zeros(len(i))
        for b_ in dict.fromkeys([*W, *h.W]): apart += np.abs((_pick(W.get(b_), v) * m).sum(1) - _pick(h.W.get(b_), i)) / 2
        same = apart < RIDE[0]
        for q in dK: same &= np.linalg.norm(np.einsum("nkj,nk->nj", _pick(K.get(q), v, (3,)), m) - _pick(h.keys.get(q), i, (3,)), axis=1) < RIDE[1]
        c, size, solid = _clumps(h); on = np.bincount(c[i], same, c.max() + 1) > .6 * np.maximum(np.bincount(c[i], minlength=c.max() + 1), 1); k = on[c[i]]; i, v, m, w = i[k], v[k], m[k], w[k]
        if not len(i): continue
        def spread(x):      # 点ごとの変化 → 部品の全部の点。塊の中は平均にそろえる
            o = np.zeros((len(h.V), x.shape[1])); o[i] = x * w[:, None]; a = np.stack([np.bincount(c, o[:, j], c.max() + 1) for j in range(x.shape[1])], 1) / np.maximum(size, 1)[:, None]; return np.where(solid[:, None], a[c], o)
        if dW:
            X = {k: spread((d[v] * m).sum(1)[:, None])[:, 0] for k, d in dW.items()}; hit = np.any([np.abs(x) > 1e-7 for x in X.values()], 0); j = np.flatnonzero(hit)
            if len(j): blend(h, j, np.ones(len(j)), {k: np.maximum(np.asarray(h.W.get(k, np.zeros(len(h.V))), float)[j] + X.get(k, np.zeros(len(h.V)))[j], 0) for k in dict.fromkeys([*h.W, *X])}, None)
        for k, d in dK.items():
            x = spread(np.einsum("nkj,nk->nj", d[v], m))
            if np.abs(x).max() > 1e-7: h.keys = {**h.keys, k: np.asarray(h.keys.get(k, np.zeros((len(h.V), 3))), float) + x}


DO = {"slide": _bend, "relax": _bend, "match": _match, "grip": _grip, "solid": _solid, "hang": _hang, "even": _even, "lift": _lift, "thick": _thick}


def apply(b, ops):
    """操作を順に当てる。無い部品の操作は飛ばす（髪や服を外した組み立てのとき）→ 当てた数"""
    n = 0; memo = Memo(); token = _memo.set(memo)
    try:
        for q in validate(ops):
            if any(q[k] not in b.parts for k in ("part", "to", "from") if k in q): continue
            p = b.parts[q["part"]]; W, K = p.W, p.keys; DO[q["op"]](b, p, q); n += 1
            if q["op"] == "thick": memo.clear()      # joint.py の中での書き換え方に頼らない
            if q.get("carry"): carry(b, p, W, K)
    finally: _memo.reset(token)
    if n and hasattr(b, "_drive") and not b._drive and any(k.startswith(HEAD) for p in b.parts.values() for k in p.keys): b._drive = joint.rule(b)      # 補正を初めて持った体で、姿勢に合わせて効くようにする
    return n


def trial(b, ops):
    """元の人物を変えずに操作を当てる → {書き換わった部品の名前: 新しい部品}"""
    c = copy.copy(b); c.parts = {n: copy.copy(p) for n, p in b.parts.items()}; apply(c, ops); same = lambda p, q: p.V is q.V and p.W is q.W and p.keys is q.keys; return {n: p for n, p in c.parts.items() if not same(p, b.parts[n])}


def spots(X, step=.012):
    """点の集まり → 操作に書く場所（step ごとに1つ、mm まで）"""
    k = np.unique(np.round(np.asarray(X) / step).astype(int), axis=0, return_inverse=True)[1].ravel(); n = np.bincount(k); return np.round(np.stack([np.bincount(k, X[:, a]) / n for a in range(3)], 1), 4).tolist()


def middle(p): """布の全体を指すときに、操作に書く場所"""; return np.round((p.V.min(0) + p.V.max(0)) / 2, 4).tolist()
