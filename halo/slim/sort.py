# Copyright (c) 2026 Lida
"""人物の部品を、ポリゴンを下げてよい順に分ける。名前ではなく、骨の付き方と表情・補正の動きから決める。

固い    つながった塊ごとに、全部の点が同じ骨に同じ割合で付き、補正の動きも「移動・回転・傾き」だけの物（冠・爪・羽根・花）。
        三角の中の点も三角の動きから正確に決まるので、減らしても、動かしたときに新しいずれは出ない
飾り    体や服に付いて曲がる、細かい物（銀の線・刺しゅう・ひも）。骨の割り当ての変わり方も守って減らす
髪・布・肌・表情    ここでは減らさない。揺れ・着せ方・へこみ・表情の計算や見た目に関わるので、それぞれの道具で減らす"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from ..core.geom import weld
ORDER = "固い", "飾り", "髪", "布", "肌", "表情"
SAME = .02          # 塊の中の骨の割合の差が、これより小さければ同じとみなす
STILL = .00005      # 補正の動きを「移動・回転・傾き」で表した残りが、これより小さければ形は変わらないとみなす（m）
HAIR = "Halo_Hair",
FINE = .0016        # 三角のいちばん短い辺の中央がこれより短い部品は、細かい飾りとみなす（m）


def groups(V): return np.unique(weld(V), return_inverse=True)[1].ravel()


def pieces(p, g=None):
    """つながった塊の番号（点ごと）。同じ場所の点は、つながっているとみなす"""
    g = groups(p.V) if g is None else g; n = int(g.max()) + 1 if len(g) else 0; F = g[p.T]
    return connected_components(coo_matrix((np.ones(2 * len(F)), (F[:, [0, 1]].ravel(), F[:, [1, 2]].ravel())), shape=(n, n)), False)[1][g]


def loose(V, v):
    """動き v のうち、移動・回転・傾きで表せない残りの最大（m）"""
    if np.linalg.norm(v, axis=1).max() < STILL: return 0.
    A = np.c_[V - V.mean(0), np.full(len(V), .01)]; return float(np.linalg.norm(A @ np.linalg.lstsq(A, v, rcond=None)[0] - v, axis=1).max())


def rigid(p, c=None):
    """塊ごとに、動かしても形が変わらないか → (塊の番号（点ごと）, 塊ごとの真偽)"""
    c = pieces(p) if c is None else c; m = int(c.max()) + 1; used = np.zeros(len(p.V), bool); used[p.T] = True; ok = np.ones(m, bool)
    for w in p.W.values():
        w = np.asarray(w, float); hi, lo = np.zeros(m), np.ones(m); np.maximum.at(hi, c[used], w[used]); np.minimum.at(lo, c[used], w[used]); ok &= (hi - lo < SAME) | (hi < lo)
    at = [np.flatnonzero(used & (c == k)) if ok[k] else None for k in range(m)] if p.keys else []
    for v in p.keys.values():
        v = np.asarray(v, float); live = np.unique(c[used & (np.abs(v).max(1) > STILL)])
        for k in live:
            if ok[k] and loose(p.V[at[k]], v[at[k]]) > STILL: ok[k] = False
    return c, ok


def short(p): f = p.V[p.T]; return float(np.median(np.linalg.norm(f - np.roll(f, 1, 1), axis=2).min(1)))


def kinds(b):
    """{部品: (種類, 塊の番号, 塊ごとの固さ)}。b は組み上がった人物"""
    out = {}
    for n, p in b.parts.items():
        if n.startswith("影の") or not len(p.T): continue
        if p is b.face or n.startswith(("Face", "Ear")): out[n] = "肌", None, None; continue
        if n in HAIR: out[n] = "髪", None, None; continue
        if any(not k.startswith("Pose.") and np.abs(np.asarray(v)).max() > STILL for k, v in p.keys.items()): out[n] = "表情", None, None; continue
        c, ok = rigid(p); t = c[p.T[:, 0]]; out[n] = "固い" if ok[t].mean() > .5 else "飾り" if short(p) < FINE else "布", c, ok
    return out


def table(b, K=None):
    """種類ごとの三角の数"""
    K = kinds(b) if K is None else K; return {k: sum(len(b.parts[n].T) for n, q in K.items() if q[0] == k) for k in ORDER}
