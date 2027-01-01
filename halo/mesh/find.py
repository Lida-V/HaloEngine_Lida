# Copyright (c) 2026 Lida
"""立ち姿の網目の不具合を、部品ごとに数える。数え方は halo check（quality/mesh.py）と同じ。

    look = Look(parts); look.events()      # [{"kind", "part", "count", "seen", "x"}]
種類： 重複（同じ場所・同じ値の点）、つぶれ（面積0の面）、枝分かれ（3面以上が使う辺・同じ面の重なり）、裏返り、穴（小さい開いた縁）、骨（5本以上の骨で動く点）、貼り違い（画像の離れた場所を指す角のある面）、向き（面と逆を向く法線）、交差（ひとつながりの面が自分を突き抜けた所）"""
import numpy as np

from ..core.geom import Tree, normals
from ..core.roles import overlay
from ..quality import mesh as Q
from ..quality.cross import crossing, visible
from ..quality.topo import Topo
from . import paste

KINDS = ("重複", "つぶれ", "枝分かれ", "裏返り", "穴", "骨", "貼り違い", "向き", "交差")
TOUCH = 1e-6          # 交線がこれより短い組は、触れているだけとみなす m
MOST = 4              # 1点を動かす骨の数の上限（描画と GLB が使う本数）


def topo(p): t = Topo(p); t.laid = bool(overlay(p)); t.group = t.fcomp if Q.strands(p) else None; return t


def own(t):
    """部品が自分を突き抜けた組（触れているだけの組は除く）"""
    c = crossing(t.V, t.part.T, GA=t.G, skipA=~t.ok | t.zero, group=t.fcomp); k = c["length"] > TOUCH; return {q: v[k] for q, v in c.items()}


def small(t):
    """小さい穴の縁 [辺の番号の列]。check_edges の「小さい穴」と同じ決まり"""
    size = np.linalg.norm(np.ptp(t.V, axis=0)) if len(t.V) else 1.; out = []
    for e in t.loops():
        L = np.linalg.norm(t.P[t.E[e, 0]] - t.P[t.E[e, 1]], axis=1).sum()
        if len(e) <= 12 and L < .12 * size or len(e) <= 4 or L < .02 * size: out.append(e)
    return out


def twins(t):
    """1つにまとめてよい重複点 → 点ごとの代表（まとめない点は自分）"""
    p = t.part; r = np.arange(len(t.V)); b = Q.duplicates({p.name: t})[0][2]
    if not len(b): return r
    m = np.full(len(t.V), -1); m[p.T.ravel()] = np.repeat(p.mat, 3); k = [t.g, m]
    for a in (p.uv, p.col): k += [] if a is None else list(np.round(np.asarray(a)[:, :3] * 1e5).astype(int).T)
    i = np.unique(np.stack(k, 1)[b], axis=0, return_inverse=True)[1].ravel(); first = np.full(i.max() + 1, len(r)); np.minimum.at(first, i, b); r[b] = first[i]; return r


def turned(t):
    """法線 Part.N が、面と逆を向いている角 (面, 3)。面から計算した法線でも逆を向く角は、折れた形なので数えない"""
    p = t.part
    if p.N is None or np.shape(p.N) != t.V.shape or Q.strands(p): return np.zeros((len(p.T), 3), bool)
    ok = (t.ok & ~t.zero)[:, None]; G = normals(t.V, p.T, p.weld); return ok & (np.einsum("tkj,tj->tk", np.asarray(p.N, float)[p.T], t.N) < 0) & (np.einsum("tkj,tj->tk", G[p.T], t.N) >= 0)


def many(p):
    """MOST 本より多い骨で動く点"""
    if not p.W: return np.zeros(0, int)
    u = np.zeros(len(p.V), bool); u[p.T.ravel()] = True; return np.flatnonzero(u & ((np.array(list(p.W.values())) != 0).sum(0) > MOST))


def _mouth(t, e, N):
    """穴の外の向き。お椀のように面が片側へ寄っていれば、面の反対側"""
    u = np.unique(t.E[e]); m = t.P[u].mean(0); f = np.isin(t.G, u).any(1); d = m - t.C[f].mean(0); r = np.linalg.norm(t.P[u] - m, axis=1).mean(); return d if np.linalg.norm(d) > .3 * r else N[u].sum(0)


def places(t, tree=None):
    """1部品の不具合の場所 → {種類: (数, 場所 (n,3), 見る向き (n,3))}。tree を渡すと裏返りも調べる"""
    p, out = t.part, {}
    def put(k, n, X, N): out[k] = (int(n), np.asarray(X, float).reshape(-1, 3), np.asarray(N, float).reshape(-1, 3)) if n else out.pop(k, None) or (0, np.zeros((0, 3)), np.zeros((0, 3)))
    G = normals(t.V, p.T, p.weld); r = twins(t); i = np.flatnonzero(r != np.arange(len(r))); put("重複", len(np.unique(t.g[i])), t.V[i], G[i]); i = np.flatnonzero(t.zero); put("つぶれ", len(i), t.C[i], G[p.T[i, 0]])
    e = np.flatnonzero(t.ec > 2); f = np.flatnonzero(t.extra & ~t.zero & ((t.N * t.N[t.twin]).sum(1) > 0)); X = np.concatenate([t.P[t.E[e]].mean(1).reshape(-1, 3), t.C[f]]); N = np.zeros((t.n, 3)); N[t.g] = G; put("枝分かれ", len(e) + len(f), X, np.concatenate([N[t.E[e, 0]], t.N[f]]))
    L = small(t); put("穴", len(L), [t.P[np.unique(t.E[q])].mean(0) for q in L], [_mouth(t, q, N) for q in L]); i = many(p); put("骨", len(i), t.V[i], G[i]); i = np.flatnonzero(paste.wrong(p)); put("貼り違い", len(i), t.C[i], t.N[i]); f, k = np.nonzero(turned(t)); put("向き", len(f), t.C[f], t.N[f])
    if tree is not None: i = Q.flipped({p.name: t}, tree)[p.name]; put("裏返り", len(i), t.C[i], -t.N[i])
    c = own(t); put("交差", len(c["i"]), (c["p0"] + c["p1"]) / 2, t.N[c["i"]] + t.N[c["j"]]); return out


class Look:
    """人物の全部の部品。わざと重ねた面（まつ毛・口の線など）は調べない"""
    def __init__(s, parts):
        s.tp = {n: topo(p) for n, p in parts.items() if len(p.T)}; s._tree = None

    @property
    def tree(s):
        if s._tree is None: V = [t.V for t in s.tp.values()]; o = np.cumsum([0] + [len(v) for v in V]); s._tree = Tree(np.concatenate(V), np.concatenate([t.part.T + k for t, k in zip(s.tp.values(), o)]))
        return s._tree

    def part(s, n):
        """部品 n の不具合の列"""
        out = []
        for k, (c, X, N) in places(s.tp[n], s.tree).items():
            if not c: continue
            j = np.linspace(0, len(X) - 1, min(len(X), 4000)).astype(int); v = visible(s.tree, X[j], N[j]); out.append(dict(kind=k, part=n, count=c, seen=int(round(v.sum() * len(X) / len(j))), x=X, eye=X[j][v]))
        return out

    def events(s, only=None):
        E = [e for n, t in s.tp.items() if not t.laid and (not only or n in only) for e in s.part(n)]; return sorted(E, key=lambda e: (-e["seen"], -e["count"]))


def total(E):
    """種類ごとの合計 {種類: [数, 外から見える数]}"""
    r = {k: [0, 0] for k in KINDS}
    for e in E: r[e["kind"]][0] += e["count"]; r[e["kind"]][1] += e["seen"]
    return r

