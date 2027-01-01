# Copyright (c) 2026 Lida
"""組み立ての最後に、どの作品にも自動で当てる掃除。立ち姿でも曲げた姿でも、描かれる絵が変わらない物だけを直す。
  ・場所・色・画像の位置・線・重み・表情まで同じ値の点を、1つの点として使う
  ・面積0の面を外す（短い辺の両端を1点にして消す。できない所は、となりの面と対角線を入れ替える）
  ・5本以上の骨で動く点を、描画と書き出しが実際に使う4本にする
点の数と番号は変えない。わざと重ねた面（roles.overlay）は、点と面に触れない。値が少しでも違う物・形を直す物は halo mesh --mend が受け持つ"""
import copy
import numpy as np

from ..core.geom import normals
from ..core.roles import overlay
from ..modeling.weights import MIN_WEIGHT
from .find import MOST

AT, MOVE, W = 1e-6, 1e-5, 1e-4      # 同じ場所とみなす幅 m、表情で動く量の差 m、重みの差
NEAR = 5e-6                         # 面積0の面だけは、短い辺の両端がこの近さなら1点にする m（寄りの絵でも1画素の数十分の1）
FLAT = 1e-6                         # 面積0とみなす高さ m（検査 M01b と同じ）


def clean(b):
    """人物 b の全部の部品へ当てる → {部品: {直した物: 数}}（直した部品だけ）"""
    out = {}
    for n, p in b.parts.items():
        q, r = part(p)
        if r: b.parts[n] = q; out[n] = r
    b.cleaned = out; return out


def part(p):
    """→ (直した部品, {直した物: 数})。直す物が無ければ、渡した部品をそのまま返す。渡した部品は書き換えない"""
    r = {}
    if not len(p.T): return p, r
    i = _over(p)
    if len(i): p = copy.copy(p); p.W = _four(p.W, i); r["骨"] = len(i)
    if overlay(p): return p, r
    same = _same(p); c = int((same != np.arange(len(same))).sum()); flat = _flat(p.V, p.T)
    if not c and not flat.any(): return p, r
    from .fix import _faces
    q = copy.copy(p); T, m, n = same[p.T], p.mat, 0
    if c: r["重複"] = c
    for _ in range(4):      # 短い辺を閉じると、となりの細い面も面積0になることがある
        if not flat.any(): break
        to = _close(p, T[flat]); T = to[T]; same = to[same]; s = (T[:, 0] == T[:, 1]) | (T[:, 1] == T[:, 2]) | (T[:, 2] == T[:, 0])
        if not s.any(): break
        T, m = T[~s], m[~s]; n += int(s.sum()); flat = _flat(p.V, T)
    _faces(q, T, m, same)
    if flat.any(): n += _swap(q)
    if n: r["つぶれ"] = n
    return (q, r) if r else (p, r)


# ------------------------------------------------------------ 骨
def _over(p):
    """描画が使う本数より多い骨で動く点"""
    if len(p.W or ()) <= MOST: return np.zeros(0, int)
    c = np.zeros(len(p.V), np.int16)
    for w in p.W.values(): c += np.asarray(w) != 0
    u = np.zeros(len(p.V), bool); u[p.T.ravel()] = True; return np.flatnonzero(u & (c > MOST))


def _four(D, i):
    """点 i の重みを、描画（modeling/weights.py）と同じ選び方で4本にする"""
    k = list(D); w = np.stack([np.asarray(D[a])[i] for a in k], 1).astype(float); w[w < MIN_WEIGHT] = 0; o = np.argsort(-w, axis=1, kind="stable")[:, :MOST]; keep = np.zeros(w.shape, bool); np.put_along_axis(keep, o, True, 1)
    w *= keep; t = w.sum(1, keepdims=True); w = np.divide(w, t, out=np.stack([np.asarray(D[a])[i] for a in k], 1).astype(float), where=t > 0); out = {}
    for j, a in enumerate(k): x = np.array(D[a]); x[i] = w[:, j]; out[a] = x
    return out


# ------------------------------------------------------------ 点
def _values(p, i):
    """点 i の、描き方を決める値を全部並べる（点ごとに持つ物は、名前を知らなくても見る。はい・いいえの印だけは、組み立ての途中で使う物なので見ない）。場所・重み・表情は別に比べる"""
    n = len(p.V); m = np.full(n, -1); m[p.T.ravel()] = np.repeat(p.mat, 3); out = [m[i, None]]
    for k, x in vars(p).items():
        if k in ("V", "T", "mat", "quads", "faces") or not isinstance(x, np.ndarray) or x.shape[:1] != (n,) or x.dtype.kind not in "fiu": continue
        x = x[i].reshape(len(i), -1); out.append(np.round(x * 1e5) if x.dtype.kind == "f" else x)
    return out


def _same(p):
    """1つの点として使ってよい点 → 点ごとの代表（まとめない点は自分）"""
    n = len(p.V); r = np.arange(n); used = np.zeros(n, bool); used[p.T.ravel()] = True; i = np.flatnonzero(used)
    if len(i) < 2: return r
    a = np.random.default_rng(1).integers(1, 2 ** 62, 64) | 1; mix = lambda x, k: ((x.astype(np.int64) if x.dtype.kind != "f" else np.nan_to_num(x).astype(np.int64)) * a[k:k + x.shape[1]]).sum(1)      # 列をまとめて1つの数にする
    g = mix(np.round(p.V[i] / AT), 0); o = np.argsort(g, kind="stable"); d = g[o][1:] == g[o][:-1]; s = np.zeros(len(i), bool); s[o[1:][d]] = s[o[:-1][d]] = True; i, g = i[s], g[s]
    if not len(i): return r
    for k, x in enumerate(_values(p, i)):
        for c in range(0, x.shape[1], 32): g = g * a[63] + mix(x[:, c:c + 32], 3 + k % 24)
    if p.N is None and p.weld is None:      # 書き出し（GLB）は、印の無い部品の陰影を点ごとに計算する。まとめると変わる点は残す
        N = normals(p.V, p.T, None)[i]; g = g * a[63] + mix(np.round(N * 1e3), 40)
    f, j = np.unique(g, return_index=True, return_inverse=True)[1:]; to = i[f[j.ravel()]]; k = to != i; i, to = i[k], to[k]
    k = _moves(p, i, to); r[i[k]] = to[k]; return r


def _moves(p, a, b, near=AT):
    """点 a と b が、near m 以内にあって、骨でも表情でも同じ動きをするか"""
    ok = (np.abs(p.V[a] - p.V[b]) < near).all(1)
    for w in (p.W or {}).values(): w = np.asarray(w); ok &= np.abs(w[a] - w[b]) < W
    for x in p.keys.values(): ok &= (np.abs(x[a] - x[b]) < MOVE).all(1)
    for i, d in (getattr(p, "nkeys", None) or {}).values(): x = np.zeros((len(p.V), 3)); x[i] = d; ok &= (np.abs(x[a] - x[b]) < 1e-3).all(1)
    return ok


# ------------------------------------------------------------ 面
def _flat(V, T):
    e = [V[T[:, (k + 1) % 3]] - V[T[:, k]] for k in range(3)]; l = (e[0] ** 2).sum(1), (e[1] ** 2).sum(1), (e[2] ** 2).sum(1); q = np.maximum(np.maximum(l[0], l[1]), l[2]); a = np.linalg.norm(np.cross(e[0], e[1]), axis=1); return (a < FLAT * np.maximum(np.sqrt(q), 1e-12)) & (a <= 1e-4 * q)


def _close(p, t):
    """面 t（面積0の面だけを渡す）の短い辺の両端を1点にする → 点ごとの行き先。曲げると離れる点・画像の位置や陰影が違う点は、そのまま"""
    from ..core.tidy import _join
    E = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); E = np.unique(np.sort(E[E[:, 0] != E[:, 1]], 1), axis=0); r = np.arange(len(p.V))
    if not len(E): return r
    a, b = E.T; ok = _moves(p, a, b, NEAR)
    for k, most in (("uv", 1e-3), ("col", 4e-3), ("N", .1), ("ink", .05)):
        x = getattr(p, k)
        if x is not None: x = np.asarray(x, float).reshape(len(p.V), -1); ok &= (np.abs(x[a] - x[b]) < most).all(1)
    return _join(len(p.V), a[ok], b[ok]) if ok.any() else r


def _swap(p):
    """残った面積0の面を、となりの面と対角線を入れ替えて消す → 消えた面の数"""
    from ..core.tidy import _flat as high
    from .fix import _faces
    T = p.T.copy(); first = n = int(_flat(p.V, T).sum())
    while n:
        h, k = high(p.V, T); own = {}; done = set(); bad = np.flatnonzero(_flat(p.V, T)); hit = np.zeros(len(p.V), bool); hit[T[bad]] = True; near = np.flatnonzero(hit[T].any(1))
        for i in near.tolist():
            for c in range(3): own.setdefault((int(T[i, c]), int(T[i, (c + 1) % 3])), (i, c))
        for i in bad.tolist():
            a, b, c = (int(T[i, (k[i] + q) % 3]) for q in range(3)); o = own.get((b, a))
            if o is None or o[0] in done or i in done or p.mat[o[0]] != p.mat[i]: continue
            d = int(T[o[0], (o[1] + 2) % 3])
            if d == c or (c, d) in own or (d, c) in own: continue
            new = np.array([[a, d, c], [d, b, c]])
            if _flat(p.V, new).any(): continue
            T[i], T[o[0]] = new; done |= {i, o[0]}
        now = int(_flat(p.V, T).sum())
        if not done or now >= n: break
        n = now
    if n < first: _faces(p, T, p.mat)
    return first - n
