# Copyright (c) 2026 Lida
"""世界の部品の形づくり。頂点色に「色そのもの」（線形）を入れ、材質は名前で持つ。
G は法線をまとめる番号（同じ番号の点は同じ法線になる）。葉や草の面は、塊・地面の点の番号を指して、塊・地面の法線を借りる。"""
import numpy as np
from ..core.geom import lin, ss, unit, tris, outward, normals, components, Part, Material


def color(c): return lin(c) if isinstance(c, str) else np.asarray(c, float)


def smooth_split(V, T, angle):
    """折れ角が angle 度を超える辺で面を区切り、点を分ける。戻り値 (V, T, 元の点の番号)"""
    n = unit(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])); E = np.sort(T[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1); f = np.repeat(np.arange(len(T)), 3); k = E[:, 0] * len(V) + E[:, 1]; o = np.argsort(k, kind="stable"); k, f = k[o], f[o]; s = np.flatnonzero(k[1:] == k[:-1]); a, b = f[s], f[s + 1]; ok = (n[a] * n[b]).sum(1) > np.cos(np.radians(angle)); a, b = a[ok], b[ok]
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    g = connected_components(coo_matrix((np.ones(len(a)), (a, b)), (len(T), len(T))), False)[1]; key = T.astype(np.int64) * (g.max() + 1) + g[:, None]; u, inv = np.unique(key, return_inverse=True); src = u // (g.max() + 1); return V[src], inv.reshape(-1, 3), src


class Mesh:
    F = ("V", "T", "m", "C", "G", "K", "U", "A")   # A：風の受け方（core.geom.Part.wind）
    def __init__(s): s.names = []; s.p = {k: [] for k in s.F}; s.n = 0

    def _mat(s, name):
        if name not in s.names: s.names.append(name)
        return s.names.index(name)

    def raw(s, V, T, mat, col, G=None, ink=1., uv=None, wind=None):
        """そのまま足す。G は、この呼び出しの点の番号（負なら、すでに足した点 -1-番号）。戻り値は最初の点の番号"""
        V = np.asarray(V, float).reshape(-1, 3); T = np.asarray(T, np.int64).reshape(-1, 3); n, o = len(V), s.n; G = np.arange(n) if G is None else np.asarray(G); p = s.p
        p["V"].append(V); p["T"].append(T + o); p["m"].append(np.full(len(T), s._mat(mat))); p["C"].append(np.broadcast_to(np.asarray(col, float), (n, 3)).copy()); p["G"].append(np.where(G >= 0, G + o, -1 - G)); p["K"].append(np.broadcast_to(np.asarray(ink, float), (n,)).copy()); p["U"].append(np.zeros((n, 2)) if uv is None else np.asarray(uv, float)); p["A"].append(np.zeros((n, 4)) if wind is None else np.asarray(wind, float)); s.n += n; return o

    def add(s, V, F, mat, col, angle=40., orient=True, ink=1., uv=None):
        """形を足す。角は自動で分ける"""
        V = np.asarray(V, float); T = tris(F)[0]; T = outward(V, T) if orient else T; V2, T2, src = smooth_split(V, T, angle); col = np.asarray(color(col)); col = col[src] if col.ndim == 2 else col; return s.raw(V2, T2, mat, col, ink=ink, uv=None if uv is None else np.asarray(uv)[src])

    def done(s):
        if any(len(v) != 1 for v in s.p.values()): d = dict(V=np.zeros((0, 3)), T=np.zeros((0, 3), np.int64), m=np.zeros(0, int), C=np.zeros((0, 3)), G=np.zeros(0, np.int64), K=np.zeros(0), U=np.zeros((0, 2)), A=np.zeros((0, 4))); s.p = {k: [np.concatenate(v) if v else d[k]] for k, v in s.p.items()}
        return s
    def __getattr__(s, k):
        if k in Mesh.F: return s.done().p[k][0]
        raise AttributeError(k)
    def set(s, **kw):
        s.done()
        for k, v in kw.items(): s.p[k][0] = v
        return s

    def join(s, o, pos=(0, 0, 0), turn=0., scale=1., M=None, tint=None):
        """ほかの形を1つ足す"""
        o.done(); V = o.V * scale; V = V @ (rotz(turn) if M is None else M).T + np.asarray(pos); return s.append(o, V, None if tint is None else o.C * tint)
    def append(s, o, V=None, C=None, reps=1, A=None):
        """o を reps 回くり返した点 V で足す"""
        o.done(); n = len(o.V)
        if not n or not reps: return s
        off = np.repeat(np.arange(reps) * n, len(o.T))[:, None]; mp = np.array([s._mat(x) for x in o.names]); p = s.p; b = s.n; p["V"].append(o.V if V is None else V); p["T"].append(np.tile(o.T, (reps, 1)) + off + b); p["m"].append(np.tile(mp[o.m], reps)); p["C"].append(np.tile(o.C, (reps, 1)) if C is None else C); p["G"].append(np.tile(o.G, reps) + np.repeat(np.arange(reps) * n, n) + b); p["K"].append(np.tile(o.K, reps)); p["U"].append(np.tile(o.U, (reps, 1))); p["A"].append(np.tile(o.A, (reps, 1)) if A is None else A); s.n += n * reps; return s
    def copies(s, o, pos, turn=None, scale=None, tint=None, tilt=None, wind=None):
        """o を pos (k,3) へまとめて置く。turn 度・scale・tint (k,3)・tilt (k,3,3)。
        wind: 風への弱さ（いちばん上が、高さの何倍まで倒れるか）。根元は動かず、上ほど大きく曲がる"""
        pos = np.asarray(pos, float).reshape(-1, 3); k = len(pos); o.done(); a = np.radians(np.zeros(k) if turn is None else np.asarray(turn, float)); c, d = np.cos(a), np.sin(a); R = np.zeros((k, 3, 3)); R[:, 0, 0] = c; R[:, 0, 1] = -d; R[:, 1, 0] = d; R[:, 1, 1] = c; R[:, 2, 2] = 1; R = R if tilt is None else tilt @ R; sc = np.ones((k, 1)) if scale is None else np.broadcast_to(np.asarray(scale, float).reshape(-1, 1), (k, 1)); V = np.einsum("kij,knj->kni", R, o.V[None] * sc[:, None]) + pos[:, None]; C = None if tint is None else (o.C[None] * np.asarray(tint)[:, None]).reshape(-1, 3); A = None
        if wind and k:
            z = np.maximum(o.V[:, 2], 0); H = max(z.max(), 1e-6); A = np.tile(o.A, (k, 1)).reshape(k, -1, 4); A[..., 0] = np.minimum(wind * H * sc, .48) * (z / H) ** (1.7 if H > 1.5 else 1.3) / .5; A[..., 2] = (((np.sin(pos[:, 0] * 12.99 + pos[:, 1] * 78.23) * 43758.5) % 1) * 127 / 255 + (128 / 255 if H > 1.5 else 0))[:, None]; A = A.reshape(-1, 4)
            if getattr(s, "tufts", None) is not None and tilt is None and tint is not None:
                from .instances import group
                s.tufts.append(group(o, pos, c, d, sc, tint, wind, H, z, A))
        if getattr(s, "grove", None) is not None and k and tilt is None and tint is not None:
            # 配置の順番は編集用の点と同じ。材質の割当は append 後の部品から読む。
            s.grove.append((o.V.astype(np.float32), len(o.T), np.c_[pos, sc, a, tint]))
        return s.append(o, V.reshape(-1, 3), C, k, A)

    def normals(s): return normals(s.V, s.T, s.G)
    def tris(s): return sum(len(t) for t in s.p["T"])
    def part(s, name, mats): s.done(); return Part(name, s.V, s.T, [mats[x] for x in s.names], s.m, uv=s.U if s.U.any() else None, col=s.C, ink=s.K, weld=s.G, wind=s.A if len(s.A) == len(s.V) and s.A.any() else None)


def rotz(d): a = np.radians(d); c, s = np.cos(a), np.sin(a); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


# ------------------------------------------------------------ 形
def box(size, at=(0, 0, 0), M=None):
    """中心 at の箱"""
    V = np.array([[x, y, z] for z in (-.5, .5) for y in (-.5, .5) for x in (-.5, .5)]) * size; V = V if M is None else V @ np.asarray(M).T; return V + np.asarray(at, float), [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]]


def boxes(sizes, ats, Ms=None):
    """箱をまとめて（外向き）。戻り値 (V, F)"""
    sizes, ats = np.atleast_2d(np.asarray(sizes, float)), np.atleast_2d(np.asarray(ats, float)); k = max(len(sizes), len(ats)); b, f = box((1, 1, 1)); f = np.array(f); V = np.broadcast_to(b, (k, 8, 3)) * np.broadcast_to(sizes, (k, 3))[:, None]; V = V if Ms is None else np.einsum("kij,knj->kni", Ms, V); return (V + np.broadcast_to(ats, (k, 3))[:, None]).reshape(-1, 3), (f[None] + np.arange(k)[:, None, None] * 8).reshape(-1, 4)


def lathe(prof, n=16, phase=0., cap=True):
    """(半径, 高さ) の列を縦の軸のまわりに回す"""
    prof = np.asarray(prof, float); a = np.arange(n) * 2 * np.pi / n + phase; V = np.stack([prof[:, :1] * np.cos(a), prof[:, :1] * np.sin(a), np.repeat(prof[:, 1:2], n, 1)], -1).reshape(-1, 3); F = []
    for i in range(len(prof) - 1): F += [[i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j] for j in range(n)]
    if cap:
        k = len(V); V = np.concatenate([V, [[0, 0, prof[0, 1]], [0, 0, prof[-1, 1]]]]); e = (len(prof) - 1) * n; F += [[k, (j + 1) % n, j] for j in range(n)] + [[k + 1, e + j, e + (j + 1) % n] for j in range(n)]
    return V, F


def tube(P, r, n=8, cap=True):
    """点の列 P に沿う管。r は半径（列）"""
    P = np.asarray(P, float); m = len(P); r = np.broadcast_to(np.asarray(r, float), (m,)); t = unit(np.gradient(P, axis=0)); u = np.cross(t[0], [0, 1, 0] if abs(t[0][1]) < .9 else [1, 0, 0]); U = []
    for i in range(m): u = unit(u - t[i] * (u @ t[i])); U.append(u)
    U = np.array(U); W = np.cross(t, U); a = np.arange(n) * 2 * np.pi / n; V = P[:, None] + r[:, None, None] * (U[:, None] * np.cos(a)[:, None] + W[:, None] * np.sin(a)[:, None]); V = V.reshape(-1, 3); F = [[i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j] for i in range(m - 1) for j in range(n)]
    if cap: k = len(V); V = np.concatenate([V, [P[0], P[-1]]]); e = (m - 1) * n; F += [[k, (j + 1) % n, j] for j in range(n)] + [[k + 1, e + j, e + (j + 1) % n] for j in range(n)]
    return V, F


def prism(poly, y0, y1):
    """(x,z) の多角形（凸）を y 方向に押し出す"""
    p = np.asarray(poly, float); n = len(p); V = np.concatenate([np.c_[p[:, 0], np.full(n, y0), p[:, 1]], np.c_[p[:, 0], np.full(n, y1), p[:, 1]]]); return V, [list(range(n)), list(range(2 * n - 1, n - 1, -1))] + [[j, (j + 1) % n, n + (j + 1) % n, n + j] for j in range(n)]


_ico = {}
def ico(k):
    """正二十面体を k 回分けた球 (V, T)。外向き"""
    if k not in _ico:
        if k == 0:
            g = (1 + 5 ** .5) / 2; V = unit(np.array([[-1, g, 0], [1, g, 0], [-1, -g, 0], [1, -g, 0], [0, -1, g], [0, 1, g], [0, -1, -g], [0, 1, -g], [g, 0, -1], [g, 0, 1], [-g, 0, -1], [-g, 0, 1]])); T = np.array([[0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11], [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8], [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9], [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1]])
        else:
            V, T = ico(k - 1); E = np.sort(T[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), 1); u, i = np.unique(E, axis=0, return_inverse=True); m = i.reshape(-1, 3) + len(V); V = np.concatenate([V, unit(V[u].sum(1))]); a, b, c = T.T; x, y, z = m.T; T = np.concatenate([np.c_[a, x, z], np.c_[b, y, x], np.c_[c, z, y], np.c_[x, y, z]])
        _ico[k] = V, T
    return _ico[k]


# ------------------------------------------------------------ 雑音
def _h(i, j, seed):
    x = (i * 374761393 + j * 668265263 + seed * 1442695041).astype(np.uint64) & 0xFFFFFFFF
    x = ((x ^ (x >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((x ^ (x >> 16)) & 0xFFFFFF) * (1.0 / 0xFFFFFF)


def noise(x, y, seed=0):
    """なめらかな2次元の雑音 およそ -1〜1"""
    x, y = np.asarray(x, float), np.asarray(y, float); i, j = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64); u, v = x - i, y - j; a, b = u * u * u * (u * (u * 6 - 15) + 10), v * v * v * (v * (v * 6 - 15) + 10); two = 2.0 * np.pi
    t0 = _h(i, j, seed) * two; r0 = np.cos(t0) * u + np.sin(t0) * v
    t1 = _h(i + 1, j, seed) * two; r1 = np.cos(t1) * (u - 1) + np.sin(t1) * v
    t2 = _h(i, j + 1, seed) * two; r2 = np.cos(t2) * u + np.sin(t2) * (v - 1)
    t3 = _h(i + 1, j + 1, seed) * two; r3 = np.cos(t3) * (u - 1) + np.sin(t3) * (v - 1)
    return 1.5 * ((r0 + (r1 - r0) * a) * (1 - b) + (r2 + (r3 - r2) * a) * b)


def fbm(x, y, seed=0, n=4):
    x, y = np.asarray(x, float), np.asarray(y, float); s, a, f = 0., .5, 1.
    for k in range(n): s = s + a * noise(x * f + 13.7 * k, y * f - 7.1 * k, seed + k); a *= .5; f *= 2.
    return s
