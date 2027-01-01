# Copyright (c) 2026 Lida
"""頭の飾りを、今の髪の面へ乗せる。髪や頭の形が変わっても、組むたびに合わせ直す。

"付ける": {"相手": "髪", "骨": "Head", "離す": 1.5, "組": "花"}
  離す  髪の面から空ける mm。書かなければ何もしない（設計値の位置のまま）
  組    同じ名前の飾りは、一緒に同じ量だけ動かす（花と、その後ろの羽など）
花          真ん中を髪に乗せ、全体を髪の面に沿って傾け、花びらは1枚ずつ、先が髪に沈まないように少し反らせる（浮いていれば寄せる）
羽飾り       「外」の向きへ、髪に沈まない所まで出す
金具         本体は、頭のまわりの角度ごとに、沈む分だけなめらかに外へ出す。離れて下がる鎖と飾りは、正面からの見え方を変えずに前へ出して髪に乗せる"""
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from ..core.geom import Tree
FAR = .3


def surface(b, folder):
    """今の髪の面。まだ付いていなければ hair.json から組む。髪が無ければ None"""
    p = b.parts.get("Halo_Hair"); f = Path(folder) / "hair.json"
    if p is None and f.is_file():
        from .. import hair
        d = hair.load(f); p = hair.Hair(b, d).part() if d["locks"] else None
    return None if p is None else Tree(np.asarray(p.V, float), np.asarray(p.T))


def _join(b, folder, extra):
    """髪と、先に載せた部品を合わせた面"""
    from .. import hair
    p = b.parts.get("Halo_Hair") or hair.Hair(b, hair.load(Path(folder) / "hair.json")).part(); L = [p, *extra]; o = np.cumsum([0] + [len(x.V) for x in L]); return Tree(np.concatenate([np.asarray(x.V, float) for x in L]), np.concatenate([np.asarray(x.T) + k for x, k in zip(L, o)]))


def _under(tr, P, n):
    """点 P から、髪の外の面までの向き n の距離 m（正は沈んでいる）。当たらなければ -1"""
    n = np.broadcast_to(np.asarray(n, float), P.shape) + 0.; t, f = tr.ray(P + n * FAR, -n, 2 * FAR); return np.where(f >= 0, FAR - t, -1.)


def _push(q, P, tr):
    """花・羽飾りを外へ出す量 m（左の部品で測る。鏡の側は同じ量）"""
    n = np.array(q["外"], float); n /= np.linalg.norm(n); V = P[0].V; d = _under(tr, V, n); d = d[d > -.06]
    return float(np.percentile(d, 94)) + q["付ける"]["離す"] / 1000 if len(d) > .2 * len(V) else 0.


def _bloom(q, P, tr):
    """花：真ん中の動かす量と、花びらごとの先の反り → (真ん中 m, 点ごとの量 (N,) m)"""
    n = np.array(q["外"], float); n /= np.linalg.norm(n); p = P[0]; c = np.array(q["位置"], float) / 1000 + 0.; c = p.V[p.piece == len(p.pieces) - 1].mean(0) if len(p.pieces) > 5 else p.V.mean(0); w = p.V - c; w = w - (w @ n)[:, None] * n; R = np.linalg.norm(w, axis=1); u = R / R.max(); d = _under(tr, p.V, n); gap = q["付ける"]["離す"] / 1000; ok = d > -.06; m = ok & (u < .4); s0 = (float(np.percentile(d[m], 90)) if m.sum() > 5 else 0.) + gap
    e = np.linalg.svd(n[None])[2][1:]; X = w @ e.T; k = np.zeros(2)      # 花全体を、下の髪の面に沿って傾ける（20度まで）
    if ok.sum() > 20: k = np.linalg.lstsq(np.c_[np.ones(ok.sum()), X[ok]], d[ok], rcond=None)[0][1:]; k *= min(1, .36 / max(np.linalg.norm(k), 1e-9))
    lean = X @ k; need = d - lean; s0 = max(s0, float(np.max(need[ok] + gap - .006 * u[ok] ** 1.5)) if ok.any() else s0); s = s0 + lean      # 花びらの反りは6mm まで。足りなければ、真ん中ごと浮かせる
    for i in range(int(q.get("花びら", 5))):
        a = p.piece == i; h = a & ok & (u > .4)
        if h.sum() < 5: continue
        k = float(np.max((need[h] + gap - s0) / u[h] ** 1.5)); s[a] += np.clip(k, -.001, .006) * u[a] ** 1.5      # どの点も沈まない、いちばん小さい反り
    return s0, s


def behind(V, flower, n, room=.008):
    """花を正面（n の向き）から見て、花びらの内側か、縁から room m 以内の点か。羽の根元は、ここで髪の中へ潜ってよい"""
    from scipy.spatial import cKDTree
    e = np.linalg.svd((np.asarray(n, float) * [1, -1 if flower.name.endswith(".R") else 1, 1])[None])[2][1:]; return cKDTree(flower.V @ e.T).query(V @ e.T)[0] < room


def _tuck(flower, P, n, tr, room=.0025):
    """花の後ろの羽の根元を、花びらの下へなめらかに入れる。下げる量は場所だけで決め、羽根の重なりの順と厚みを保つ"""
    from scipy.spatial.distance import cdist
    ease = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
    for p in P:
        f = next((x for x in flower if x.name[-2:] == p.name[-2:]), flower[0])
        m = n * [1, -1 if p.name.endswith(".R") else 1, 1]
        e = np.linalg.svd(m[None])[2][1:]
        c = f.V[f.piece == len(f.pieces) - 1].mean(0)
        X, h = (f.V - c) @ e.T, (f.V - c) @ m
        W, g = (p.V - c) @ e.T, (p.V - c) @ m
        # 花の縁：向きごとの半径。q は花の真ん中で 0、花びらの縁で 1
        turn, size = (lambda Y: np.degrees(np.arctan2(Y[:, 1], Y[:, 0]))), np.linalg.norm(X, axis=1)
        B, a = np.arange(-180, 180, 6.), turn(X)
        rim = np.array([size[np.abs((a - x + 180) % 360 - 180) < 6].max(initial=.4 * size.max()) for x in B])
        q = np.linalg.norm(W, axis=1) / np.interp(turn(W), B, gaussian_filter1d(rim, .7, mode="wrap"), period=360)
        # 花の裏の面（傾いた平面）より上に出ている分だけ、全部の羽根を同じように下げる
        k = np.linalg.lstsq(np.c_[np.ones(len(h)), X], h, rcond=None)[0]
        back = np.min(h - np.c_[np.ones(len(h)), X] @ k)
        over = g - (np.c_[np.ones(len(g)), W] @ k + back - room)
        d = max(0., float(over[q < 1].max(initial=0.)))
        V = p.V - (d * ease(1 - (q - 1) / .5))[:, None] * m
        # 花の外に見える所が髪に沈むなら、その近くを戻す。根元のすぐ脇（8mm ほど）は、髪と花のすき間に羽の厚みが入りきらないので、潜ったままにする
        i = np.flatnonzero(q > 1.02)
        s = _under(tr, V[i], m) + .001
        i, s = i[s > 0], s[s > 0]
        if len(i): V = V + ((np.exp(-cdist(W, W[i]) ** 2 / (2 * .014 ** 2)) * s).max(1) * ease((q - 1) / .25))[:, None] * m
        p.V = V


def _lumps(p):
    """部品の中の、つながった塊の番号"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components as cc
    w = np.asarray(p.weld); T = w[np.asarray(p.T)]; n = len(p.V); return cc(coo_matrix((np.ones(2 * len(T)), (np.r_[T[:, 0], T[:, 1]], np.r_[T[:, 1], T[:, 2]])), (n, n)), directed=False)[1][w]


def _metal(q, P, tr, gap):
    from scipy.spatial import cKDTree
    L = [_lumps(p) for p in P]; body = next(p for p in P if p.name.endswith("金具")); l0 = L[P.index(body)]; k, n = np.unique(l0, return_counts=True); big = np.isin(l0, k[n > .12 * n.max()]); main = cKDTree(body.V[big]); on = []      # 本体＝大きい塊と、それに触れている石。ほかは下がる飾り
    for p, l in zip(P, L):
        d = main.query(p.V)[0]; near = np.full(l.max() + 1, 9.); np.minimum.at(near, l, d); on.append(near[l] < (0. if p.name.endswith("鎖") else .0025) + 1e-9)
    a, w = np.asarray(q["巻き"]["半径"], float) / 1000 if q.get("巻き") else (.08, .08); c = body.V[on[P.index(body)]].copy(); O = np.array([c[:, 0].max() - a, (c[:, 1].max() + c[:, 1].min()) / 2, 0]); az = lambda V: np.degrees(np.arctan2(V[:, 1] - O[1], V[:, 0] - O[0]))
    def out(V): r = np.radians(az(V)); n = np.stack([np.cos(r), np.sin(r), 0 * r], 1); return n
    g = np.arange(-180, 181, 3.); need, seen = np.zeros(len(g)), np.zeros(len(g), bool); A = az(c); D = _under(tr, c, out(c))
    for i, x in enumerate(g):
        m = (np.abs(A - x) < 3) & (D > -.04)
        if m.sum() > 6: seen[i] = True; need[i] = max(0., np.percentile(D[m], 92) + gap)
    if seen.any(): need = np.interp(g, g[seen], need[seen])
    need = np.maximum(need, need[::-1]); need = gaussian_filter1d(maximum_filter1d(need, 5), 2.5)      # 左右をそろえ、沈まない側へならす
    for p in P: p.V = p.V + np.interp(az(p.V), g, need)[:, None] * out(p.V)      # 下がる飾りも、付け根が離れないように一緒に動かす
    H = []      # 下がる飾り：塊ごとに、前へ出す量
    for i, (p, o, l) in enumerate(zip(P, on, L)):
        for j in np.unique(l[~o]): v = p.V[(l == j) & ~o]; d = _under(tr, v, [1., 0, 0]); H.append((i, j, v.mean(0), max(0., d.max() + gap)))
    if H:
        X, d = np.array([h[2] for h in H]), np.array([h[3] for h in H]); W = np.exp(-(((X[:, None, 1:] - X[None, :, 1:]) ** 2).sum(2)) / (2 * .007 ** 2)); up = np.array([d[np.linalg.norm(X[:, 1:] - x[1:], axis=1) < .006].max() for x in X]); e = np.maximum(d, (W * up).sum(1) / W.sum(1))      # 隣の玉とそろえる
        for (i, j, _, _), s in zip(H, e): m = (L[i] == j) & ~on[i]; V = P[i].V.copy(); V[m] += [s, 0, 0]; P[i].V = V
    return round(float(need.max()) * 1000, 1), round(max([h[3] for h in H], default=0.) * 1000, 1)


def settle(b, folder, made):
    """made: [(設計値, [部品])]。位置を直し、動かした量 mm を返す"""
    L = [(q, P) for q, P in made if q.get("付ける", {}).get("離す") is not None]
    if not L: return {}
    tr = surface(b, folder); say, group = {}, {}
    if tr is None: return {}
    for q, P in L:
        if q["種類"] == "金具": say[q["名"]] = _metal(q, P, tr, q["付ける"]["離す"] / 1000)
    L = [x for x in L if x[0]["種類"] in ("花", "羽飾り")]; metal = [p for q, P in made if q["種類"] == "金具" for p in P if p.name.endswith("金具")]
    ground = tr if not metal else _join(b, folder, metal)      # 花は、髪と冠の帯の両方の上に載せる
    for q, P in L: z = _bloom(q, P, ground) if q["種類"] == "花" else (_push(q, P, tr), None); group.setdefault(q["付ける"].get("組", q["名"]), []).append((q, P, *z))
    for G in group.values():
        s = max(x[2] for x in G)
        for q, P, own, bend in G:
            n = np.array(q["外"], float); n /= np.linalg.norm(n); say[q["名"]] = round(s * 1000, 1)
            for p in P: p.V = p.V + (s if bend is None else (s - own + bend)[:, None]) * n * [1, -1 if p.name.endswith(".R") else 1, 1]
        top = next((x for x in G if x[0]["種類"] == "花"), None)
        if top:
            n = np.array(top[0]["外"], float); n /= np.linalg.norm(n); [_tuck(top[1], P, n, tr) for q, P, _, _ in G if q["種類"] == "羽飾り"]
    return say
