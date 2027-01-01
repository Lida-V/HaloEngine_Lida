# Copyright (c) 2026 Lida
"""張り直しの手順（輪の位置・分かれ目・列の数）を、形と骨から自動で決める。結果は halo/retopo.py の手順と同じ書式なので、手で直して張り直せる。

  python -m halo.retopo_auto base:lida_base --bone Hand.L --write 手.json     骨から先だけを張る（指の関節には輪を3本ずつ置く）
  python -m halo.retopo_auto 三脚.npz --write 三脚.json                           形だけから決める
  python -m halo.retopo_auto 台.npz --at 0,0,.04 --write 台.json                  どこから始めるかを点で書く（平たい板から脚が出る形）

作り方
  1. 始まりの縁（または点）からの、面の上の道のりを測り、同じ道のりの輪切りをたどる。輪切りが分かれる所が、分かれ目になる（Reeb グラフ）
  2. 太さより短い出っ張りは枝とみなさない。すぐ続く分かれ目は1つにまとめる
  3. 輪は、ほかの枝を拾わない所まで離して置く。筒が曲がる所・太さが変わる所と、骨の関節に足す。
     関節の3本は、太さ（半径）の joint 倍ずつ離す。狭いと、深く曲げたとき内側の面どうしが交わる（0.3倍で18組、0.6倍で0組。標準の手・強い握り）
  4. 列の数は、いちばん細い枝を cols 列とし、面の大きさがそろうように決める（親は子から決まる）
できないこと：輪になってつながる形（取っ手）、別々の部品が重なった形、指どうしがくっついた形。理由を返して止まる。
参考にした公開資料：Shinagawa・Kunii「Constructing a Reeb graph automatically from cross sections」1991、Hilaga ほか「Topology matching」2001（道のりの関数で枝を見分ける考え方）。"""
import json, re
import numpy as np
from .core.geom import Tree, unit, weld


def say(text): raise ValueError(text)
def r5(x): return np.round(np.asarray(x, float), 5).tolist()


# ---- 形を読む
def region(V, T, W=None, rig=None, bone=None, at=None, normal=None):
    """張る範囲の面と、道のりの始まりの点を決める → (点, 三角, 始まりの点の番号, 骨の名前)"""
    g = weld(V, 1e-5); u, first, inv = np.unique(g, return_index=True, return_inverse=True); X = np.asarray(V, float)[first]; G = inv.reshape(-1)[np.asarray(T)]; G = G[(G[:, 0] != G[:, 1]) & (G[:, 1] != G[:, 2]) & (G[:, 2] != G[:, 0])]; names = []
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    def pieces(G): return connected_components(coo_matrix((np.ones(2 * len(G)), (np.r_[G[:, 0], G[:, 1]], np.r_[G[:, 1], G[:, 2]])), (len(X), len(X))), False)[1]
    def rim(G): E = np.sort(np.concatenate([G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 0]]]), 1); q, n = np.unique(E, axis=0, return_counts=True); return q[n == 1]
    if bone is not None:
        if rig is None: say("bone は、骨のある素体（base:素体）だけに書けます")
        if bone not in rig.i: say(f"骨「{bone}」がありません（近い名前: {'、'.join([n for n in rig.names if bone.split('.')[0].lower() in n.lower()][:6]) or 'なし'}）")
        for i, n in enumerate(rig.names):
            j = i
            while j >= 0 and rig.names[j] != bone: j = rig.p[j]
            if j >= 0: names.append(n)
        w = sum(np.asarray(W[n], float) for n in names if n in W); w = np.zeros(len(X)) if np.ndim(w) == 0 else w[first]
        if not (w > .5).any(): say(f"骨「{bone}」から先に、重みの付いた面がありません")
        G = G[(w[G] > .5).all(1)]; h = np.asarray(rig.H[rig.i[bone]], float); d = unit(np.asarray(rig.T[rig.i[bone]], float) - h); G = G[((X[G].mean(1) - h) @ d) > -.0]
        if not len(G): say(f"骨「{bone}」から先に面がありません")
        seed = h
    elif at is not None: seed = np.asarray(at, float)
    if bone is not None or at is not None:
        q = pieces(G); c = np.unique(G); G = G[q[G[:, 0]] == q[c[np.linalg.norm(X[c] - seed, axis=1).argmin()]]]
        if at is not None and normal is not None:
            m = unit(np.asarray(normal, float)); G = G[((X[G] - seed) @ m > 0).all(1)]; q = pieces(G); c = np.unique(G)
            if not len(c): say("at と normal の先に面がありません")
            G = G[q[G[:, 0]] == q[c[np.linalg.norm(X[c] - seed, axis=1).argmin()]]]
    else: q = pieces(G); n = np.bincount(q[G[:, 0]]); G = G[q[G[:, 0]] == n.argmax()]
    c = np.unique(G); E = rim(G); start = None
    if bone is not None or normal is not None:      # 切り口の縁から始める
        if not len(E): say("始まりの縁が見つかりません。bone か at・normal を確かめてください")
        k = connected_components(coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), (len(X), len(X))), False)[1]; e = np.unique(E); L = [e[k[e] == i] for i in np.unique(k[e])]; start = min(L, key=lambda q: np.linalg.norm(X[q].mean(0) - seed))
    elif at is not None: start = c[[np.linalg.norm(X[c] - seed, axis=1).argmin()]]
    return X, G, start, names


def finer(X, G, start, most=24000):
    """面を4つに割って細かくする（形は変えない）。粗いままだと、輪切りの段が太さより広くなる"""
    for _ in range(3):
        if 4 * len(G) > most: break
        E = np.sort(np.concatenate([G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 0]]]), 1); e, i, c = np.unique(E, axis=0, return_inverse=True, return_counts=True); i = i.reshape(-1); a, b, d = (len(X) + i.reshape(3, -1)); g = np.isin(e, start).all(1) & (c == 1) if start is not None else np.zeros(len(e), bool); X = np.r_[X, X[e].mean(1)]; start = start if start is None else np.r_[start, len(X) - len(e) + np.flatnonzero(g)]; G = np.concatenate([np.c_[G[:, 0], a, d], np.c_[a, G[:, 1], b], np.c_[d, b, G[:, 2]], np.c_[a, b, d]])
    return X, G, start


def way(X, G, start):
    """start からの、面の上の道のり。三角の向かい側へまたぐ線も通して、辺だけより正確にする"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    E = np.sort(np.concatenate([G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 0]]]), 1); o = np.concatenate([G[:, 2], G[:, 0], G[:, 1]]); i = np.lexsort(E.T); s = (E[i][1:] == E[i][:-1]).all(1); a, b = o[i][1:][s], o[i][:-1][s]; e = np.unique(E, axis=0); P = np.r_[e, np.c_[a, b]]; d = np.linalg.norm(X[P[:, 0]] - X[P[:, 1]], axis=1)
    e0 = E[i][1:][s]; n = lambda p: unit(np.cross(X[e0[:, 1]] - X[e0[:, 0]], X[p] - X[e0[:, 0]]) + 1e-30); flat = (n(a) * -n(b)).sum(1) > .8; keep = np.r_[np.ones(len(e), bool), flat]; P, d = P[keep], d[keep]; M = coo_matrix((np.maximum(np.r_[d, d], 1e-9), (np.r_[P[:, 0], P[:, 1]], np.r_[P[:, 1], P[:, 0]])), (len(X), len(X))).tocsr(); return dijkstra(M, indices=start, min_only=True)


# ---- 枝の骨組み
class Arm:
    """枝1本。C: 輪切りの中心の並び、R: 太さ（周の長さから）、kids: 先の枝"""
    def __init__(s): s.C, s.R, s.nodes, s.kids, s.up, s.tip, s.open = [], [], [], [], None, None, False


def skeleton(X, G, start, merge=None):
    """merge: すぐ続く分かれ目をまとめる回数。省くと、先の枝の太さの2倍までの続きをまとめる。道のりの輪切りから、枝の木を作る → 根の Arm、三角ごとの枝の番号、枝の並び"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    D = way(X, G, start); f = D[G]; ok = np.isfinite(f).all(1); G, f = G[ok], f[ok]; edge = float(np.median(np.linalg.norm(X[G[:, 0]] - X[G[:, 1]], axis=1))); top = float(f.max()); h = max(1.6 * edge, top / 140); lo, hi = np.floor(f.min(1) / h).astype(int), np.floor(f.max(1) / h - 1e-9).astype(int); hi = np.maximum(hi, lo); n = hi - lo + 1; base = np.r_[0, np.cumsum(n)]; tri = np.repeat(np.arange(len(G)), n); lev = np.concatenate([np.arange(a, b + 1) for a, b in zip(lo, hi)]); at = lambda t, l: base[t] + l - lo[t]
    # 同じ段の中で、辺を分け合う三角をつなぐ
    E = np.sort(np.concatenate([G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 0]]]), 1); t = np.tile(np.arange(len(G)), 3); i = np.lexsort(E.T); s = (E[i][1:] == E[i][:-1]).all(1); a, b, e = t[i][1:][s], t[i][:-1][s], E[i][1:][s]; l0, l1 = np.floor(D[e].min(1) / h).astype(int), np.floor(D[e].max(1) / h - 1e-9).astype(int); l1 = np.maximum(l0, l1); m = l1 - l0 + 1; q = np.repeat(np.arange(len(e)), m); l = np.concatenate([np.arange(x, y + 1) for x, y in zip(l0, l1)]) if len(e) else np.zeros(0, int); g = (l >= np.maximum(lo[a[q]], lo[b[q]])) & (l <= np.minimum(hi[a[q]], hi[b[q]])); q, l = q[g], l[g]; N = base[-1]; k, comp = connected_components(coo_matrix((np.ones(len(q)), (at(a[q], l), at(b[q], l))), (N, N)), False)
    level = np.zeros(k, int); level[comp] = lev; go = lev < hi[tri]; j = np.flatnonzero(go); L = np.unique(np.c_[comp[j], comp[j + 1]], axis=0)
    # 段の真ん中の輪切り：中心と周の長さ
    z = (lev + .5) * h; P, w = np.zeros((k, 3)), np.zeros(k); Q = X[G[tri]]; F = f[tri] - z[:, None]; side = F > 0; cut = side.any(1) & ~side.all(1); ends = np.zeros((N, 2, 3)); c = np.zeros(N, int)
    for x, y in ((0, 1), (1, 2), (2, 0)): g = np.flatnonzero(cut & (side[:, x] != side[:, y])); r = (F[g, x] / (F[g, x] - F[g, y]))[:, None]; ends[g, c[g]] = Q[g, x] + (Q[g, y] - Q[g, x]) * r; c[g] += 1
    d = np.linalg.norm(ends[:, 0] - ends[:, 1], axis=1) * cut; np.add.at(P, comp, ends.mean(1) * d[:, None]); np.add.at(w, comp, d); mean, cnt = np.zeros((k, 3)), np.bincount(comp, minlength=k); np.add.at(mean, comp, Q.mean(1)); C = np.where(w[:, None] > 1e-9, P / np.maximum(w, 1e-12)[:, None], mean / cnt[:, None]); R = w / (2 * np.pi)
    kids = [[] for _ in range(k)]; ups = [[] for _ in range(k)]
    for x, y in L: kids[x].append(int(y)); ups[y].append(int(x))
    # 小さく分かれて、すぐ戻る所はまとめる。戻るまでが長ければ、取っ手のある形
    alias = np.arange(k)
    def find(x):
        while alias[x] != x: x = alias[x]
        return x
    for y in np.argsort(level, kind="stable"):
        u = sorted({find(x) for x in ups[y]})
        while len(u) > 1:
            span = 0; a = u
            while len(set(a)) > 1 and a:
                span += 1; nxt = sorted({find(z) for x in a for z in ups[x]}); r = float(max(R[x] for x in a)); keep = a; a = nxt
                for x in keep[1:]: alias[find(x)] = find(keep[0])
                if not nxt: break
            if span * h > max(4 * r, 6 * h): say(f"輪になってつながる所（取っ手のような形）が {r5(C[y])[:3]} の近くにあります。ひと続きの枝としては張れません。輪のどこかで切るか、筒を手で書いてください")
            u = sorted({find(x) for x in u})
    root = find(comp[at(np.flatnonzero((lo == lo.min()))[0], lo.min())]); down = {}
    for x, y in L:
        x, y = find(x), find(y)
        if x != y: down.setdefault(x, set()).add(y)
    rep = {}
    for x in range(k): rep.setdefault(find(x), []).append(x)
    cen = {x: np.average(C[q], 0, np.maximum(w[q], 1e-9)) for x, q in rep.items()}; rad = {x: max(R[q].max(), 1e-9) for x, q in rep.items()}
    # 分かれるまでを1本の枝にする
    first = Arm(); stack = [(first, root)]; seen = set()
    while stack:
        arm, x = stack.pop()
        while True:
            if x in seen: break
            seen.add(x); arm.nodes.append(x); arm.C.append(cen[x]); arm.R.append(rad[x]); nx = sorted(down.get(x, ()))
            if len(nx) != 1: break
            x = nx[0]
        for y in nx if len(nx) > 1 else (): o = Arm(); o.up = arm; arm.kids.append(o); stack.append((o, y))
    def tidy(arm):
        """短い出っ張りを外し、枝が1本になった所をつなぐ"""
        for o in list(arm.kids): tidy(o)
        base = float(np.median(arm.R)) if arm.R else 0.
        for o in list(arm.kids):
            if not o.kids and len(o.nodes) * h < 1.3 * max(np.median(o.R), .35 * base) and len(arm.kids) > 1: arm.kids.remove(o); lost.extend(o.nodes)
        if len(arm.kids) == 1: o = arm.kids[0]; arm.C += o.C; arm.R += o.R; arm.nodes += o.nodes; arm.kids = o.kids; [setattr(x, "up", arm) for x in o.kids]
    lost = []; tidy(first)
    def reach_(o):
        """枝 o の始まりから、先の枝の始まりまでの長さの並び"""
        return [0.] if not o.kids else [len(o.nodes) * h + x for k in o.kids for x in reach_(k)]
    def inner(arm): return [x for o in arm.kids for x in ([o] if o.kids else []) + inner(o)]
    def tips(o): return [o] if not o.kids else [x for k in o.kids for x in tips(k)]
    joint = []; first.merged = 0
    while True:      # すぐ続く分かれ目を、近い所から1つにまとめる
        L = [(float(np.mean(reach_(o))) / float(np.median([np.median(k.R) for k in tips(o)])), n, o) for n, o in enumerate(inner(first))]
        if not L or (min(L)[0] > 2 if merge is None else first.merged >= merge): break
        o = min(L)[2]; a = o.up; first.merged += 1; i = a.kids.index(o); a.kids[i:i + 1] = o.kids; joint.extend(o.nodes); [setattr(x, "up", a) for x in o.kids]
    arms = []
    def walk(a): arms.append(a); [walk(o) for o in a.kids]
    walk(first); own = np.full(k, -2)      # -2: 枝に入らない所（分かれ目の中、短い出っ張り）
    for i, a in enumerate(arms): a.i = i; own[[z for x in a.nodes for z in rep[x]]] = i
    rim = np.unique(E, axis=0, return_counts=True); rim = np.unique(rim[0][rim[1] == 1]); last = np.full(len(X), -1); last[G.ravel()] = np.repeat(own[comp[at(np.arange(len(G)), hi)]], 3)
    for a in arms:
        if not a.kids: p = np.flatnonzero(last == a.i); p = p if len(p) else np.unique(G[(own[comp[at(np.arange(len(G)), hi)]] == a.i)]); p = p if len(p) else np.unique(G); p = p[np.argsort(-D[p])]; a.tip = X[p[0]]; a.open = bool(np.isin(p[:max(3, len(p) // 200)], rim).any())
    first.open0 = bool(np.isin(start, rim).all()); first.start = X[start].mean(0)
    return first, last, arms, G, h


# ---- 輪を置く
class Line:
    """枝の芯。輪切りの中心を均した線。s は始まりからの長さ"""
    def __init__(s, C, R):
        from scipy.ndimage import gaussian_filter1d
        C, R = np.asarray(C, float), np.asarray(R, float); q = np.r_[True, np.linalg.norm(np.diff(C, axis=0), axis=1) > 1e-7]; C, R = C[q], R[q]
        if len(C) == 1: C, R = np.r_[C, C + [[0, 0, 1e-6]]], np.r_[R, R]
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; n = max(12, int(L[-1] / max(.12 * np.median(R), 1e-6)) + 1); t = np.linspace(0, L[-1], min(n, 400)); k = max(.6 * float(np.median(R)) / max(t[1], 1e-9), .5); f = lambda y: gaussian_filter1d(np.interp(t, L, y), k, mode="nearest"); P = np.stack([np.interp(t, L, C[:, a]) for a in range(3)], 1); e = 2 * P[[0]] - P[1:][::-1], 2 * P[[-1]] - P[:-1][::-1]; Q = np.concatenate([e[0], P, e[1]]); s.P = gaussian_filter1d(Q, k, axis=0, mode="nearest")[len(e[0]):len(e[0]) + len(P)]; s.t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(s.P, axis=0), axis=1))]; s.R = f(R); s.len = float(s.t[-1])
    def at(s, x): return np.array([np.interp(x, s.t, s.P[:, a]) for a in range(3)])
    def r(s, x): return np.interp(x, s.t, s.R)
    axis = None
    def dir(s, x):
        if s.axis is not None: return s.axis
        e = max(.8 * s.r(x), 1e-6); return unit(s.at(min(x + e, s.len)) - s.at(max(x - e, 0)) + 1e-15)


class Plan:
    """骨組みを1度だけ調べ、輪の置き方を変えながら手順（辞書）を書く"""
    def __init__(s, source, bone=None, at=None, normal=None, cols=8, size=1., joint=.6, merge=None, folder="."):
        from . import retopo
        from .core.base import Base
        s.source, s.bone, s.cols, s.size, s.rig, W = source, bone, cols, size, None, None; V, T = retopo.load(source, folder)
        if isinstance(source, str) and source.startswith("base:"): n, _, k = source[5:].partition("/"); b = Base(n); s.rig, W = b.rig, (b.parts[k] if k else b.face).W
        if cols < 6 or cols % 2: say(f"cols は 6 以上の偶数にしてください: {cols}")
        if not size > 0: say(f"size は 0 より大きい数にしてください: {size}")
        if not .05 < joint < 1.5: say(f"joint（関節の輪の間隔）は 0.05 より大きく 1.5 より小さい数にしてください: {joint}")
        X, G, start, s.names = region(V, T, W, s.rig, bone, at, normal); X, G, start = finer(X, G, start); c = np.unique(G)
        if start is None:      # 始まりを、いちばん太い枝の端にする
            a = c[np.linalg.norm(X[c] - X[c].mean(0), axis=1).argmax()]; first, _, arms, _, _ = skeleton(X, G, np.array([a])); q = max([o for o in arms if not o.kids] + [first], key=lambda o: float(np.median(o.R))); line = Line([X[a]] + first.C, first.R[:1] + first.R) if q is first else Line(q.C + [q.tip], q.R + q.R[-1:]); r = float(np.median(q.R)); inner, d = (line.at(min(2 * r, .6 * line.len)), -line.dir(min(2 * r, .6 * line.len))) if q is first else (line.at(max(line.len - r, 0)), line.dir(line.len - r)); E = np.sort(np.concatenate([G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 0]]]), 1); e, n = np.unique(E, axis=0, return_counts=True); e = e[n == 1]; p = X[a] if q is first else q.tip
            hit = Tree(X, G).ray(inner[None], d[None] + 0., 6 * r)[0][0]; start = c[[np.linalg.norm(X[c] - (inner + d * hit if np.isfinite(hit) else p), axis=1).argmin()]]      # 端の真ん中から始めないと、輪切りが斜めになる
            if len(e) and np.linalg.norm(X[np.unique(e)] - p, axis=1).min() < .5 * r:      # 開いた端なら、縁の全部から始める
                from scipy.sparse import coo_matrix
                from scipy.sparse.csgraph import connected_components
                z = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(X), len(X))), False)[1]; u = np.unique(e); start = u[z[u] == z[u[np.linalg.norm(X[u] - p, axis=1).argmin()]]]
        s.first, last, s.arms, G, _ = skeleton(X, G, start, merge); s.last, s.G, s.X, s.tree = last, G, X, Tree(X, G); s.flat = at is not None and normal is None; s.reach = float(np.linalg.norm(np.ptp(X, axis=0))); s.V, s.T = V, T; s.joint = joint; s.reset()
        for a in s.arms:
            closed = a.tip is not None and not a.open
            if closed:      # 先のいちばん遠い点は端の角のことがある。芯をまっすぐ延ばして当たる所を先とする
                q = Line(a.C, a.R); r = float(np.median(a.R)); x = max(q.len - .6 * r, .5 * q.len); d = q.dir(x); h = s.tree.ray(q.at(x)[None], d[None] + 0., 4 * r)[0][0]; a.tip = q.at(x) + d * h if np.isfinite(h) else a.tip; k = [i for i, c in enumerate(a.C) if (a.tip - c) @ d > 0] or [0]; a.C, a.R = [a.C[i] for i in k], [a.R[i] for i in k]
            back = []; a.back = 0.
            if a.up and not a.kids:      # 輪切りが分かれるのは付け根より先。芯を付け根の方へまっすぐ延ばしておく
                q = Line(a.C + ([a.tip] if closed else []), a.R + (a.R[-1:] if closed else [])); a.back = min(3. * float(np.median(a.R)), .8 * float(np.linalg.norm(a.C[0] - a.up.C[0]))); x = min(1.2 * float(np.median(a.R)), .5 * q.len); back = [q.at(0) - unit(q.at(x) - q.at(0) + 1e-12) * a.back * t for t in (1., .75, .5, .25)]; a.R = a.R[:1] * 4 + a.R
            a.line = Line(back + ([a.up.C[-1]] if a.up and a.kids else [] if a.up else [s.first.start]) + a.C + ([a.tip] if closed else []), a.R[:0 if a.up and not a.kids else 1] + a.R + (a.R[-1:] if closed else [])); a.bones = []      # 先の枝の芯は、付け根まで自分の向きのまま。親の中心から引くと輪が斜めになる
        for a in s.arms:      # 短い枝（てのひら）の芯は、分かれた側へ寄って傾く。前後の枝を結ぶ向きを使う
            if a.up and a.kids and a.line.len < 1.5 * float(np.median(a.line.R)): a.line.axis = unit(np.mean([o.line.at(min(float(np.median(o.line.R)), o.line.len)) for o in a.kids], 0) - a.up.line.at(.4 * a.up.line.len))
        s.trouble = None
        try: s.limits()
        except ValueError as e: s.trouble = str(e)
        if s.rig is not None: s.label(W, V)
    def reset(s, push=0., pull=0., near=False):
        """輪の余白を決め直す。near: 先の枝の始めの輪を、付け根の方へ戻れるだけ戻す"""
        for a in s.arms:
            if a.up and not a.kids and hasattr(a, "near"): a.lo = a.near if near else a.far
        s.push, s.pull, s.noavoid = {a.i: push for a in s.arms}, {a.i: pull for a in s.arms}, set(); s.grain = 1.
    def owner(s, P): t = s.G[s.tree.near(P)[1]]; return s.last[np.take_along_axis(t, np.linalg.norm(s.X[t] - P[:, None], axis=2).argmin(1)[:, None], 1)[:, 0]]
    def ring(s, a, x, m=None, base=False):
        """芯の長さ x の所の輪 → (中心, 向き, 太さ, ほかの枝を拾わずに一周しているか)"""
        from . import retopo
        c = a.line.at(x); m = a.line.dir(x) if m is None else unit(m); ref = np.eye(3)[np.abs(m).argmin()]
        for _ in range(3):
            try: P, hit, _ = retopo.section(s.tree, c, m, ref, s.reach, 0., "内")
            except ValueError: return c, m, a.line.r(x), False
            e = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1); q = (P * (e + np.roll(e, 1))[:, None]).sum(0) / (2 * e.sum()); d = np.linalg.norm(q - c)
            if d > .8 * a.line.r(x): break
            c = q
            if d < .02 * a.line.r(x): break
        r = np.linalg.norm(P - c, axis=1); R = float(e.sum() / (2 * np.pi)); o = s.owner(P[::9]); mine = (o == a.i).mean(); up = np.isin(o, [-2] + ([a.up.i] if a.up else []) + ([x.i for x in a.kids] if a.up and a.line.len < 1.5 * a.size else [])).mean() if a.up else 0.      # 短い枝（てのひら）では、前後の枝にかかってよい。隣の枝だけは拾わない
        return c, m, R, bool(hit > .96 and np.abs(np.roll(r, -1) - r).max() < .45 * np.median(r) and mine + up > .97 and (mine > .45 or base or a.line.len < 1.5 * a.size) and R < 1.35 * a.size)
    def limits(s):
        """枝ごとに、ほかの枝を拾わずに輪を置ける範囲"""
        for a in s.arms:
            L = a.line; a.size = float(np.percentile(L.R, 90 if a is s.first and s.flat else 50)); r = a.size; g = np.linspace(0, L.len, max(10, min(40, int(L.len / (.15 * r)) + 1))); name = f"{r5(L.at(.5 * L.len))} のあたりの枝"; good = lambda x: s.ring(a, x)[3]; lo, hi = 0., L.len
            if a.up is not None:
                base_ = a.back > 0; i = next((i for i in range(len(g) - 1) if g[i] >= a.back - 1e-9 and good(g[i]) and good(g[i + 1])), None)
                if i is None: say(f"{name}に、輪を一周まわせる所がありません。ほかの枝とくっついているか、面に穴があります。その枝の輪を手で書いてください")
                lo = far = float(g[i])
                while base_ and lo - .12 * r > 0 and s.ring(a, lo - .12 * r, None, True)[3]: lo -= .12 * r      # 付け根の方へ戻れるだけ戻る
                lo += .15 * r; a.far = max(far + .1 * r, lo)
            if a.kids:
                i = next((i for i in range(len(g) - 1, -1, -1) if g[i] >= lo - .1 * r and good(g[i])), None)
                if i is None: say(f"{name}に、分かれ目までの輪を置けません。始まりを分かれ目から離すか、輪を手で書いてください")
                hi = float(g[i]) - (.12 * r if g[i] - lo > .5 * r else 0)
            else: hi = L.len - (.28 if not a.open else .1) * L.r(L.len * .9)
            if a.up is None: lo = min((.28 if not s.first.open0 else .1) * L.r(0.), .3 * hi)
            if hi <= lo + .15 * r: hi = lo + .15 * r if a.kids else max(hi, .5 * (lo + L.len)); lo = min(lo, hi - .1 * r)
            a.near = lo; a.lo, a.hi = lo if a.kids or not a.up else a.far, hi
    def label(s, W, V):
        """枝ごとに、いちばん重みの大きい骨の並びを付ける"""
        from scipy.spatial import cKDTree
        rig = s.rig; j = cKDTree(V).query(s.X)[1]; N = [n for n in s.names or rig.names if n in W]; M = np.stack([np.asarray(W[n], float)[j] for n in N], 1)
        for a in s.arms:
            q = s.last == a.i
            if not q.any(): continue
            n = N[int(M[q].sum(0).argmax())]; near = [m for m in N if M[q, N.index(m)].sum() > .04 * M[q].sum()]; up = n
            kids = np.bincount([p for p in rig.p if p >= 0], minlength=len(rig.names))      # 1本道の骨は、付け根まで戻って名付ける（腕の太さで分かれ目を取ると、親指の枝が2本目の骨から始まる）
            while (p := rig.p[rig.i[up]]) >= 0 and rig.names[p] != s.bone and (rig.names[p] in near or kids[p] == 1 and rig.names[p] in N): up = rig.names[p]
            a.bones = [m for m in near if s.under(m, up)]; a.main = up
    def under(s, n, top):
        j = s.rig.i[n]
        while j >= 0 and s.rig.names[j] != top: j = s.rig.p[j]
        return j >= 0
    def recipe(s):
        """手順を書く"""
        from . import retopo_branch
        rig = s.rig; thin = min(a.size for a in s.arms if not a.kids); cell = 2 * np.pi * thin / s.cols / s.size
        for a in s.arms:
            L = a.line; short = a.hi - a.lo < .8 * a.size; hi = a.hi - (s.pull[a.i] * a.size if a.kids and not (s.flat and a.up is None) else 0); lo = a.lo + (s.push[a.i] * a.size if a.up else 0); lo = min(lo, a.hi - .25 * a.size) if not a.kids else a.lo if short else lo; hi = max(hi, .5 * a.lo) if short else max(hi, lo + .15 * a.size); lo = min(lo, hi - .12 * a.size); S = {round(lo, 7): None, round(hi, 7): None}; a.start = lo; a.skip = []; a.joint = []
            for n in a.bones:      # 骨の関節：曲がる所に3本
                i = rig.i[n]; j = rig.p[i]
                if j < 0: continue
                p, u, v = np.asarray(rig.H[i], float), unit(np.asarray(rig.H[i], float) - np.asarray(rig.H[j], float) + 1e-12), unit(np.asarray(rig.T[i], float) - np.asarray(rig.H[i], float) + 1e-12); d = np.linalg.norm(L.P - p, axis=1); k = int(d.argmin()); x = float(L.t[k]); r = min(L.r(x), 1.3 * a.size)
                if d[k] > 1.2 * r or L.dir(x) @ v < .6 or u @ v < .3: continue
                e = s.joint * r
                if x - e > lo + .2 * r and x + e < hi - .2 * r: S.update({round(x - e, 7): u, round(x, 7): u + v, round(x + e, 7): v}); a.joint.append(n)
                elif a.up is not None and x < lo + .5 * r: a.skip.append((p, v, r))
            q = sorted(S)
            if not a.kids and not a.open and hi - .3 * L.r(hi) > q[-2]: S[round(hi - .3 * L.r(hi), 7)] = None      # 丸い先は2本で受ける
            if a.up is None and not s.first.open0 and a.lo + .3 * L.r(0.) < q[1]: S[round(a.lo + .3 * L.r(a.lo), 7)] = None
            for _ in range(10):      # 芯の曲がりと太さの変わり目に足す
                q = sorted(S); best = (0., None)
                for x, y in zip(q, q[1:]):
                    if y - x < 1.2 * a.size: continue
                    t = np.linspace(x, y, 13)[1:-1]; w = (t - x) / (y - x); off = np.linalg.norm(L.at(t).T - ((1 - w)[:, None] * L.at(x) + w[:, None] * L.at(y)), axis=1) + .7 * np.abs(L.r(t) - ((1 - w) * L.r(x) + w * L.r(y))); k = int(off.argmax())
                    if off[k] / a.size > best[0]: best = (off[k] / a.size, float(np.clip(t[k], x + .35 * (y - x), y - .35 * (y - x))))
                if best[0] < .1: break
                S[round(best[1], 7)] = None
            if len(S) == 2 and hi - lo > .6 * a.size: S[round((lo + hi) / 2, 7)] = None
            q = sorted(S); R = [s.ring(a, x, S[x]) for x in q]; gap = [float(np.linalg.norm(y[0] - x[0])) for x, y in zip(R, R[1:])]; n = max(s.cols, 2 * round(2 * np.pi * float(np.median([x[2] for x in R])) / cell / 2)); e = [2 * np.pi * (x[2] + y[2]) / 2 / n * 1.15 for x, y in zip(R, R[1:])]
            a.rings = [dict(at=r5(c), normal=np.round(m, 4).tolist()) for c, m, *_ in R]; a.n = n; a.rows = [int(np.clip(round(d / z), 1, 12)) for d, z in zip(gap, e)]; a.cell = e[-1]
        used = {}
        for a in s.arms:
            n = (s.bone if a.up is None and s.bone else a.main) if a.bones and s.bone else "幹" if a.up is None else f"枝{a.i}"; used[n] = used.get(n, 0) + 1; a.name = n if used[n] == 1 else f"{n}の{used[n]}"
        tubes, branches = [], []
        for a in s.arms:
            k = dict(name=a.name, rings=a.rings, rows=a.rows)
            if not a.kids: k["n"] = a.n
            c = (["始め"] if a.up is None and not s.first.open0 else []) + (["終わり"] if not a.kids and not a.open else [])
            if c: k["cap"] = c
            tubes.append(k)
        for a in s.arms:
            if not a.kids: continue
            P, m = np.array(a.rings[-1]["at"]), np.array(a.rings[-1]["normal"]); C = np.array([o.rings[0]["at"] for o in a.kids]); v = C - C.mean(0); v = v - np.outer(v @ m, m); x, t = (v @ np.linalg.svd(v)[2][:2].T).T; o = np.argsort(x)
            if len(o) > 2 and np.abs(t).max() > .5 * np.diff(x[o]).min(): w = C - P; w = w - np.outer(w @ m, m); y = np.eye(3)[np.abs(m).argmin()]; y = unit(y - m * (y @ m)); g = np.arctan2(w @ np.cross(m, y), w @ y); q = np.argsort(g); o = q if np.diff(np.r_[g[q], g[q][0] + 2 * np.pi]).max() < np.radians(150) else o
            gap = np.mean([np.linalg.norm(a.kids[i].line.P[0] - P) for i in o]); k = {"from": a.name, "to": [a.kids[i].name for i in o], "rows": [int(np.clip(round(gap / a.cell * .5), 1, 3)), int(np.clip(round(np.mean([a.kids[i].start / a.kids[i].cell for i in o]) * .7), 1, 2))]}; mid = a.kids[o[len(o) // 2]].skip
            if mid and a.i not in s.noavoid: k["avoid"] = [dict(at=r5(p), normal=np.round(v, 4).tolist(), r=round(.3 * r, 5)) for p, v, r in mid[:1]]      # 付け根の関節には、極を置かない
            # 離れて平行に立つ脚（机・台）は、脚の間の広さに合わせて帯の幅を増やす
            L = [a.kids[i] for i in o]; ringy = len(L) > 2 and retopo_branch.layout(k, [dict(name=t["name"], rings=t["rings"]) for t in tubes], {t["name"]: i for i, t in enumerate(tubes)})
            if ringy and min(float(np.array(x.rings[0]["normal"]) @ m) for x in L) > .95:
                k["rows"][1] = min(k["rows"][1], 2); g = [(np.linalg.norm(np.array(x.rings[0]["at"]) - y.rings[0]["at"]) - x.size - y.size) / (1.15 * a.kids[0].cell) - 2 * k["rows"][1] for x, y in zip(L, L[1:] + L[:1])]
                w = [max(1, round(s.grain * (g[i] + g[(i + 2) % 4]) / 2)) for i in range(4)] if len(L) == 4 else [max(2, 2 * round(s.grain * np.mean(g) / 2))] * len(L); a.wide = max(w)
                k["rows"][0] = int(np.clip(round(max(float(np.mean([(x.line.P[0] - P) @ m for x in L])), 0) / a.kids[0].cell), 1, 2))      # 脚の付け根までの高さだけ
                if max(w) > 2: k["webs"] = [{"wide": int(min(x, 24))} for x in w]
            branches.append(k)
        return dict(**({"source": s.source} if isinstance(s.source, str) else {}), tubes=tubes, **({"branches": branches} if branches else {}))
    def fix(s, err):
        """張れない理由から、直す枝を選ぶ → 直した内容（無ければ None）"""
        a = next((a for a in s.arms if a.kids and f"（「{a.name}」→" in err), None)
        if a is None: return None
        far = re.search("「([^」]+)」の始めの輪が、.*輪を (\\d+)mm 以上、先へ", err); o = next((o for o in a.kids if far and o.name == far[1]), None)
        if o and s.push[o.i] < 4.: d = int(far[2]) / 1000 + .25 * o.size; s.push[o.i] += d / o.size; return f"{o.name} の始めの輪を {d * 1000:.1f}mm 先へ"
        if ("手前へ" in err or f"親「{a.name}」" in err) and s.pull[a.i] < 1.2 and not (s.flat and a.up is None): s.pull[a.i] += .25; return f"「{a.name}」の終わりの輪を {.25 * a.size * 1000:.1f}mm 手前へ"
        if "張れません。" in err and getattr(a, "wide", 0) > 2: s.grain *= .7; return f"「{a.name}」の先の、脚の間の列を減らした"
        if a.i not in s.noavoid and any(o.skip for o in a.kids): s.noavoid.add(a.i); return f"「{a.name}」の分かれ目の avoid を外した"
        tail = err.split("）", 1)[-1]; L = [o for o in a.kids if f"「{o.name}」" in tail] or a.kids; L = [o for o in L if s.push[o.i] < 2.]
        if not L: return None
        for o in L: s.push[o.i] += .3
        return f"{'・'.join(o.name for o in L)} の始めの輪を {.3 * L[0].size * 1000:.1f}mm 先へ"


def plan(source, **k):
    A = Plan(source, **k)
    if A.trouble: say(A.trouble)
    return A.recipe()


def auto(source, folder=".", good=45., **k):
    """手順を作り、付け根の余白を変えて試し、いちばん狭い角が広い手順を選ぶ → (手順, Poly, 元の点, 元の三角, 記録, 直した所)"""
    from . import retopo
    from .retopo_branch import faults
    best = None; err = q = None
    c = None
    for d in (0, -1, 1):      # まとめる数は、張れなかったときだけ1つ変える
        if d and (c is None or c + d < 0): continue
        try: A = Plan(source, folder=folder, merge=None if not d else c + d, **k); c = A.first.merged if not d else c
        except ValueError as e:
            if d: continue
            raise e
        if d and A.first.merged != c + d: continue
        for push, pull, near in ((0., 0., False), (.35, .25, False), (.35, .25, True), (.7, .5, False), (.8, .5, True)):
            A.reset(push, pull, near); fixed = [f"付け根の余白 {push}・{pull}{'（付け根寄り）' if near else ''}"] if push else []; p = None
            if A.trouble: err = err or A.trouble; break
            for _ in range(6 + 2 * len(A.arms)):
                q = A.recipe()
                try: p, _, _, log = retopo.build(dict(q, source=(A.V, A.T))); break
                except ValueError as e: err = str(e); z = A.fix(err)
                if z is None: break
                fixed.append(z)
            if p is None: continue
            z = faults(p.V, [x for x in p.F if len(x) == 4]); w = float(z["angle"].min()) - 90 * bool(z["back"].any())
            v = w + 4 * sum(len(a.joint) for a in A.arms)      # 関節の輪がそろう手順を優先する
            if best is None or v > best[0]: best = (v, q, p, log, fixed)
            if w >= good or not A.first.kids: break
        if best: break
    if best is None: e = ValueError(f"自動の手順では張れませんでした。{err}"); e.recipe = q or {}; raise e
    return best[1], best[2], A.V, A.T, best[3], best[4]


def main(argv=None):
    import argparse
    from pathlib import Path
    from . import retopo
    a = argparse.ArgumentParser(prog="halo.retopo_auto", description="張り直しの手順を、形と骨から自動で作る"); a.add_argument("source", help="base:素体・base:素体/部品・.npz・.glb・.json"); a.add_argument("--bone", help="この骨から先を張る"); a.add_argument("--at", help="始まりの点 x,y,z"); a.add_argument("--normal", help="始まりの切り口の向き x,y,z。書くと、その先だけを張る"); a.add_argument("--cols", type=int, default=8, help="いちばん細い枝の列の数"); a.add_argument("--size", type=float, default=1., help="面の細かさ。大きいほど太い枝の列が増える"); a.add_argument("--joint", type=float, default=.6, help="関節の輪3本の間隔（太さの何倍か）"); a.add_argument("--write", required=True, help="手順の保存先 .json（図は同じ名前の .png）"); a = a.parse_args(argv); v = lambda x: None if x is None else [float(y) for y in x.split(",")]; f = Path(a.write)
    if f.exists(): print(f"手順がもうあります。別の名前にしてください: {f}"); return 1
    src = a.source if a.source.startswith("base:") else str(Path(a.source).resolve())
    try: q, p, V, T, log, fixed = auto(src, bone=a.bone, at=v(a.at), normal=v(a.normal), cols=a.cols, size=a.size, joint=a.joint)
    except ValueError as e:
        print(e)
        if hasattr(e, "recipe"): f.parent.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(e.recipe, ensure_ascii=False, indent=1), "utf8"); print(f"途中の手順を残しました。直して python -m halo.retopo {f} で張れます")
        return 1
    f.parent.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(q, ensure_ascii=False, indent=1), "utf8"); print(json.dumps(dict(手順=str(f), 直した所=fixed, 筒=[k["name"] for k in q["tubes"]], 分かれ目=[{x: b[x] for x in ("親", "子", "いちばん狭い角度", "交差", "ずれmm")} for b in log.get("分かれ目", ())], 網目=log["網目"], 図=retopo.draw(p, V, T, f.with_suffix(".png"))), ensure_ascii=False, indent=1)); return 0


if __name__ == "__main__": raise SystemExit(main())
