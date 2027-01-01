# Copyright (c) 2026 Lida
"""形の共通部品。すべて numpy。座標は「骨格の座標」（正面 +X・左 +Y・上 +Z・m）。"""
import ctypes
from dataclasses import dataclass, field
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
_dll = None


def dll(*, game=False):
    global _dll
    if _dll is None:
        windows = sys.platform == "win32"
        p = ROOT / "bin/halo_core.dll"
        if windows and not p.is_file(): raise RuntimeError("bin/halo_core.dll がありません。engine/build.cmd を実行してください")
        # 開発機専用。最小実行版より古いDLLやSDKを使わない通常の制作では切り替えない。
        optional = ROOT / "work/sdk/bin/halo_core.dll"
        if windows and game and optional.is_file() and optional.stat().st_mtime_ns >= p.stat().st_mtime_ns:
            p = optional
        if windows: d = ctypes.CDLL(str(p))
        else:
            from .calc import load      # 描画を含まない計算だけの版（OS03）
            d = load()
        d.hc_error.restype = ctypes.c_char_p; d.ht_new.restype = ctypes.c_void_p; d.ht_free.argtypes = [ctypes.c_void_p]; d.ht_ray.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_double, ctypes.c_void_p, ctypes.c_void_p]; d.ht_near.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]; d.ht_new.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        from . import gpu
        _dll = gpu.Pair(d) if gpu.wanted() else d      # Linux は SDL_GPU で描く（OS06）
    return _dll


def ptr(a): return a.ctypes.data_as(ctypes.c_void_p)


def lin(h):
    """#RRGGBB → 線形の色 (3,)"""
    v = np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]); return np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4)


def ss(a, b, x): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)
def bump(d, r0, r1): return 1 - ss(r0, r1, d)
def unit(v): v = np.asarray(v, float); return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def smooth_ring(a, n=1):
    for _ in range(n): a = (np.roll(a, 1, -1) + 2 * a + np.roll(a, -1, -1)) / 4
    return a


def grid_faces(n, m, closed=True, flip=False):
    """n 行 m 列の点の四角面 (k,4)。closed なら列がひとまわり"""
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m if closed else m - 1), indexing="ij"); k = (j + 1) % m; q = np.stack([i * m + j, i * m + k, (i + 1) * m + k, (i + 1) * m + j], -1).reshape(-1, 4); return q[:, ::-1] if flip else q


def tris(F):
    """四角・三角の混ざった一覧、または配列（-1 パディング可）→ (三角 (t,3), 元の面の番号 (t,))"""
    if isinstance(F, np.ndarray) and F.ndim == 2:
        if F.shape[1] == 3: return F.astype(np.int64), np.arange(len(F))
        if F.shape[1] == 4 and (F[:, 3] >= 0).all():
            return np.stack([F[:, [0, 1, 2]], F[:, [0, 2, 3]]], 1).reshape(-1, 3).astype(np.int64), np.repeat(np.arange(len(F)), 2)
        F = [row[row >= 0] for row in F]
    T, S = [], []
    for i, f in enumerate(F):
        for a in range(1, len(f) - 1): T.append((int(f[0]), int(f[a]), int(f[a + 1]))); S.append(i)
    return np.array(T, np.int64).reshape(-1, 3), np.array(S, np.int64)


def weld(V, tol=1e-6):
    """同じ場所の点に同じ番号。番号は座標（x、y、z の順）の小さい順"""
    q = np.round(np.asarray(V) / tol).astype(np.int64)
    if q.ndim == 2 and q.shape[1] == 3 and len(q):
        q = q - q.min(0); r = q.max(0) + 1; f = [int(v) for v in r]
        if f[0] * f[1] < 2 ** 62 and len(q) * f[2] < 2 ** 62: i = np.unique(q[:, 0] * r[1] + q[:, 1], return_inverse=True)[1].ravel(); return np.unique(i * r[2] + q[:, 2], return_inverse=True)[1].ravel()      # 行ごとに並べ替えるのと同じ番号で、数倍速い
    return np.unique(q, axis=0, return_inverse=True)[1].ravel()


def normals(V, T, group=None):
    """なめらかな法線。group を渡すと、同じ番号の点（UV の切れ目など）を1つとみなす"""
    g = np.arange(len(V)) if group is None else group
    if (len(T) >= 8192 and V.shape[1:] == (3,) and T.shape[1:] == (3,)
            and V.dtype in (np.float32, np.float64) and isinstance(g, np.ndarray)
            and g.shape == (len(V),) and g.dtype.kind in "iu" and g.dtype != np.uint64 and g.min() >= 0):
        from .compute import areas
        return unit(areas(V, T, g, int(g.max()) + 1))[g]
    n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); N = np.zeros((g.max() + 1, 3))
    for k in range(3): np.add.at(N, g[T[:, k]], n)
    return unit(N)[g]


class Fan:
    """網目の一部だけの向きを計算する。点を動かしたとき、全部を計算し直さずに済ませる"""
    def __init__(s, T, group): s.T, s.g, s.G, s.n = T, group, group[T], int(group.max()) + 1
    def faces(s, v):
        """点 v（と同じ番号の点）に触れる面の番号（もとの順）"""
        h = np.zeros(s.n, bool); h[s.g[v]] = True; G = s.G; return np.flatnonzero(h[G[:, 0]] | h[G[:, 1]] | h[G[:, 2]])
    def touched(s, moved):
        """点 moved を動かしたとき、向きが変わりうる点の番号"""
        h = np.zeros(s.n, bool); h[s.G[s.faces(moved)]] = True; return np.flatnonzero(h[s.g])
    def normals(s, v, *shapes):
        """点 v だけの法線を、形ごとに返す。normals(V, T, group)[v] と同じ値"""
        f = s.faces(v); q = s.T[f]; u, i = np.unique(np.concatenate([s.g[v], s.G[f].T.ravel()]), return_inverse=True); i = i.ravel(); out = []
        for V in shapes:
            n = np.cross(V[q[:, 1]] - V[q[:, 0]], V[q[:, 2]] - V[q[:, 0]]); N = np.zeros((len(u), 3))
            for k in range(3): N[:, k] = np.bincount(i[len(v):], np.tile(n[:, k], 3), len(u))
            out.append(unit(N)[i[:len(v)]])
        return out


def follow_normals(N, n0, n1):
    """指定した法線 N を、面の向きの変化 n0 → n1 と同じ最小の回転で動かす。動いていない点では N のまま"""
    v = np.cross(n0, n1); c = (n0 * n1).sum(1); w = np.cross(v, N); r = N + w + np.cross(v, w) / np.maximum(1 + c, 1e-6)[:, None]; bad = c < -.999; r[bad] = -N[bad]; return unit(r)


def components(n, T):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    return connected_components(coo_matrix((np.ones(len(T) * 2), (T[:, [0, 1]].ravel(), T[:, [1, 2]].ravel())), (n, n)), False)[1]


def outward(V, T):
    """つながった塊ごとに、面を外向きにそろえる"""
    c = components(len(V), T); k = c.max() + 1; m = np.zeros((k, 3)); w = np.bincount(c, minlength=k)
    for a in range(3): m[:, a] = np.bincount(c, V[:, a], k) / np.maximum(w, 1)
    n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); d = (n * (V[T].mean(1) - m[c[T[:, 0]]])).sum(1); s = np.bincount(c[T[:, 0]], d, k); f = s[c[T[:, 0]]] < 0; T = T.copy(); T[f] = T[f][:, ::-1]; return T


class Tree:
    """面への光線と最近点（C++）"""
    def __init__(s, V, T): s.V, s.T = np.ascontiguousarray(V, np.float64), np.ascontiguousarray(T, np.int32); s.h = dll().ht_new(len(s.V), ptr(s.V), len(s.T), ptr(s.T))
    def __del__(s):
        if getattr(s, "h", None) and _dll: _dll.ht_free(s.h)
    def ray(s, O, D, maxd=1e9):
        """戻り値 (距離。当たらなければ inf, 三角の番号。なければ -1)"""
        O, D = np.broadcast_arrays(np.asarray(O, float), np.asarray(D, float)); sh = O.shape[:-1]; O, D = np.ascontiguousarray(O.reshape(-1, 3)), np.ascontiguousarray(D.reshape(-1, 3)); d, t = np.empty(len(O)), np.empty(len(O), np.int32); dll().ht_ray(s.h, len(O), ptr(O), ptr(D), maxd, ptr(d), ptr(t)); return d.reshape(sh), t.reshape(sh)
    def near(s, X):
        """戻り値 (いちばん近い面の点, 三角の番号)"""
        X = np.ascontiguousarray(X, float); p, t = np.empty_like(X), np.empty(len(X), np.int32); dll().ht_near(s.h, len(X), ptr(X), ptr(p), ptr(t)); return p, t
    def normal(s, t): a, b, c = (s.V[s.T[t, k]] for k in range(3)); return unit(np.cross(b - a, c - a))


@dataclass
class Material:
    """role: skin hair cloth metal world water flat（flat は光を受けない）"""
    name: str
    color: tuple = (.8, .8, .8)          # 線形
    role: str = "cloth"
    texture: object = None                # RGB(A) の uint8 配列
    vcol: bool = False                    # 頂点色を掛ける
    visible: bool = True                  # False: 影だけ落とし、画面には描かない
    iris: tuple = None                    # (濃い色, 明るい色)：画像の明暗から瞳を塗る
    sphere: float = 0.                    # 頭の中心から外への向きを陰影に混ぜる割合
    gloss: float = 0.
    rim: float = None
    emit: float = 0.
    noise: tuple = None                   # (大きさ, 混ぜる色, 量)
    alpha: float = 1.
    double: bool = True
    ink: float = 1.                       # 輪郭線の太さの倍率。0 で線なし
    shadow: bool = True                   # 影を落とす
    receive: float = 1.                   # 落ち影を受ける割合（トゥーンだけ）
    ink_color: tuple = None               # 輪郭線の色（線形）。None は元の色から決まる濃い灰色
    shade: tuple = None                   # トゥーンの影の色（render.SHADE の代わり。面の色に掛ける割合で、look.shade_depth だけ効く。負も可）
    world: bool = False                   # 背景の物。霞がかかり、灯りで夜の色が元へ戻る
    # ここから下は、写実（look.preset "real"）だけで使う
    rough: float = None                   # 粗さ 0〜1。None は役割ごとの既定
    metal: float = None                   # 金属 0〜1
    fuzz: float = None                    # 布の毛羽 0〜2。縁が明るくなる
    through: float = 0.                   # 光の透け 0〜1（葉・花びら・草）
    relief: tuple = None                  # 細かい凹凸 (種類, 1つの幅 m, 高さ m)。種類は render.RELIEF
    normal: object = None                 # 法線の画像（uint8、値のまま）
    both: bool = False                    # 裏から見ても同じ法線で塗る（塊の法線を借りた葉）
    orm: object = None                    # 赤：くぼみの陰、緑：粗さ、青：金属 の画像（glTF と同じ並び）
    solid: object = None                  # 写実の立体材質。shade.solid.Solid または同じ項目の辞書
    cutout: bool = False                  # 葉などの輪郭。描画と落ち影で同じ透明部分を抜く
    behind: float = 0.                    # 裏側が見える所の奥行きを奥へずらす量 m（0〜0.05）。表の布と裏地を向かい合わせた衣装で、すぐ後ろの表を勝たせる

    def __post_init__(self):
        if not 0 <= self.behind <= .05: raise ValueError(f"材質 {self.name}.behind: 0〜0.05 m で指定してください")
        if self.solid is not None:
            from ..shade.solid import Solid
            if isinstance(self.solid, dict):
                try: self.solid = Solid(**self.solid)
                except (TypeError, ValueError) as e: raise ValueError(f"材質 {self.name}.solid: {e}") from e
            if not isinstance(self.solid, Solid):
                raise ValueError(f"材質 {self.name}.solid: 種類 kind を含むオブジェクトが必要です")


@dataclass
class Part:
    """1つの部品。T は三角 (t,3)、mat は三角ごとの材質番号"""
    name: str
    V: np.ndarray
    T: np.ndarray
    mats: list
    mat: np.ndarray = None
    uv: np.ndarray = None
    col: np.ndarray = None                # (n,3) 線形
    ink: np.ndarray = None                # 点ごとの線の太さ 0〜1
    ridge: np.ndarray = None              # 点ごと。輪郭線を奥へずらす量 mm。後ろの面がそれより近い所では線が出ない（斜めの鼻筋など）
    W: dict = field(default_factory=dict) # {骨: (n,) 重み}。空なら動かない物（世界の座標）
    keys: dict = field(default_factory=dict)   # {名前: (n,3) 差}
    weld: np.ndarray = None
    nkeys: dict = field(default_factory=dict)  # {キーの名前: (点の番号, (m,3) 差)}。曲げた形と陰影の向きを合わせる直し（body/turn.py）
    N: np.ndarray = None                  # 休止の法線 (n,3)。無ければ面から計算する。形が変わったら follow_normals で付いて行く
    wind: np.ndarray = None               # (n,4) 0〜1 風の受け方：曲がる量（1で0.5m）、葉のはためき、株ごとのずれ（.5 以上は大きい木で、ゆっくり揺れる）、葉ごとのずれ。骨の無い部品だけ
    Nk: np.ndarray = None                 # N が形の変化に付いて行く割合 (n,) 0〜1。無ければ 1
    quads: object = None                  # 元の四角面（混在なら -1 パディングの (m,4) やポリゴン列）。三角展開前の流れを保持する
    solid_xyz: np.ndarray = None          # 配置前の材質座標 m。省略時は休止位置

    def __post_init__(s):
        s.V = np.asarray(s.V, float); s.T = np.asarray(s.T, np.int64); s.mat = np.zeros(len(s.T), int) if s.mat is None else np.asarray(s.mat, int)

    def limit(s, k=4):
        """重みを1点4本までにして合計を1にそろえる"""
        if not s.W: return s
        n = list(s.W); W = np.maximum(np.array([s.W[x] for x in n], float), 0)
        if len(n) > k: th = np.sort(W, 0)[-k]; W[W < th] = 0
        W[W < 1e-3] = 0; t = W.sum(0); W /= np.where(t > 0, t, 1); s.W = {x: w for x, w in zip(n, W) if w.any()}; return s


def _orient_quads(F, flipped):
    """outward() で反転した元面に合わせて四角面・混在面の向きをそろえる（対角線 [0,2] を維持）"""
    if isinstance(F, np.ndarray) and F.ndim == 2 and F.shape[1] == 4:
        if (F[:, 3] >= 0).all():
            n = len(F); f0, f1 = flipped[0::2], flipped[1::2]; Q = F.astype(np.int64, copy=True)
            if np.array_equal(f0, f1):
                both = f0; Q[both] = Q[both][:, [0, 3, 2, 1]]; return Q, True
            out = []
            for i in range(n):
                q = Q[i]
                if f0[i] and f1[i]: out.append(q[[0, 3, 2, 1]])
                elif not f0[i] and not f1[i]: out.append(q)
                else:
                    t0 = q[[0, 1, 2]][::-1] if f0[i] else q[[0, 1, 2]]
                    t1 = q[[0, 2, 3]][::-1] if f1[i] else q[[0, 2, 3]]
                    out.append(np.r_[t0, -1]); out.append(np.r_[t1, -1])
            return np.array(out, np.int64).reshape(-1, 4), False
        # -1 パディングを含む混在配列は tris(F) と同様に展開して汎用ポリゴン経路へ流す
        F = [row[row >= 0] for row in F]
    out, o, max_n, intact = [], 0, 0, True
    for f in F:
        m = len(f); nt = max(m - 2, 0); fl = flipped[o:o + nt]; o += nt; max_n = max(max_n, m)
        if nt and fl.all(): out.append([int(f[0])] + [int(x) for x in reversed(f[1:])])
        elif not nt or not fl.any(): out.append([int(x) for x in f])
        else:
            intact = False
            for a in range(nt):
                tri = [int(f[0]), int(f[a + 1]), int(f[a + 2])]
                out.append(tri[::-1] if fl[a] else tri)
    if max_n <= 4 and out:
        Q = np.full((len(out), 4), -1, np.int64)
        for i, f in enumerate(out): Q[i, :len(f)] = f
        return Q, intact
    return out, intact


def make(name, V, F, mats, mat=None, orient=True, **kw):
    """面の一覧から部品を作る。mat は面ごとの番号。閉じた形・筒は外向きにそろえる。四角面を含む入力は Part.quads に自動保持する"""
    V = np.asarray(V, float); T, src = tris(F); has_quad = isinstance(F, np.ndarray) and F.ndim == 2 and F.shape[1] == 4 or (not isinstance(F, np.ndarray) and any(len(f) == 4 for f in F))
    quads = kw.pop("quads", None); keep_auto = quads is None and has_quad and len(T) > 0
    if orient and len(T):
        T_out = outward(V, T)
        if keep_auto:
            flipped = (T_out[:, 0] != T[:, 0]) | (T_out[:, 1] != T[:, 1]) | (T_out[:, 2] != T[:, 2])
            quads, intact = _orient_quads(F, flipped)
            if intact: T, src = tris(quads)
            else: T = T_out
        else:
            T = T_out
    elif keep_auto:
        if isinstance(F, np.ndarray) and F.ndim == 2 and F.shape[1] == 4: quads = F.astype(np.int64, copy=True)
        elif max((len(f) for f in F), default=0) <= 4:
            quads = np.full((len(F), 4), -1, np.int64)
            for i, f in enumerate(F): quads[i, :len(f)] = f
        else: quads = [list(map(int, f)) for f in F]
    return Part(name, V, T, list(mats), None if mat is None else np.asarray(mat, int)[src], quads=quads, **kw)


def chain_weights(names, z, stops):
    """位置 stops に置いた骨 names へ、位置 z から線形に配る"""
    o = np.argsort(stops); st = np.asarray(stops, float)[o]; t = {}
    for a, k in enumerate(o): t[names[k]] = t.get(names[k], 0) + np.interp(z, st, np.eye(len(st))[a])
    return t
