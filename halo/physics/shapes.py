# Copyright (c) 2026 Lida
"""汎用剛体物理の形状・四元数・当たり判定（描画非依存・世界座標 +Z 上・単位 m）。

接触法線 normal の規約:
  - 常に物体 A から物体 B へ向かう単位ベクトル。
  - 貫通解消では A を -normal 方向、B を +normal 方向へ押し戻す。
  - 法線インパルス j >= 0 に対し、A の速度変化は -j * inv_m_a * normal、
    B の速度変化は +j * inv_m_b * normal。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np


# ------------------------------------------------------------ 四元数 [w, x, y, z]
def _as_vec3(v, name="vec") -> np.ndarray:
    a = np.asarray(v, dtype=np.float64)
    if a.shape != (3,) or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} は有限な長さ 3 のベクトルが必要です: {v!r}")
    return a.copy()


def _unit_vec3(v, default=(0.0, 0.0, 1.0)) -> np.ndarray:
    a = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(a))
    if not np.isfinite(n) or n < 1e-12:
        return np.asarray(default, dtype=np.float64)
    return a / n


def quat_identity() -> np.ndarray:
    return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def quat_normalize(q) -> np.ndarray:
    a = np.asarray(q, dtype=np.float64)
    if a.shape != (4,) or not np.all(np.isfinite(a)):
        raise ValueError(f"四元数は有限な長さ 4 の配列 [w, x, y, z] が必要です: {q!r}")
    n = float(np.linalg.norm(a))
    if n < 1e-12:
        return quat_identity()
    return a / n


def quat_conj(q) -> np.ndarray:
    w, x, y, z = quat_normalize(q)
    return np.array([w, -x, -y, -z], dtype=np.float64)


def quat_mul(a, b) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dtype=np.float64)


def quat_rotate(q, v) -> np.ndarray:
    """四元数 q=[w,x,y,z] でベクトル v (3,) または (N,3) を回転する。"""
    qw, qx, qy, qz = q
    u = np.array([qx, qy, qz], dtype=np.float64)
    a = np.asarray(v, dtype=np.float64)
    t = 2.0 * np.cross(u, a)
    return a + qw * t + np.cross(u, t)


def quat_to_mat(q) -> np.ndarray:
    w, x, y, z = quat_normalize(q)
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z),       2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y),       2.0 * (y * z + w * x),       1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def mat_to_quat(R) -> np.ndarray:
    m = np.asarray(R, dtype=np.float64)
    if m.shape != (3, 3) or not np.all(np.isfinite(m)):
        raise ValueError(f"回転行列は有限な (3, 3) が必要です: {m.shape}")
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        q = np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        q = np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s])
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        q = np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s])
    return quat_normalize(q)


def quat_from_axis_angle(axis, angle: float) -> np.ndarray:
    ax = _as_vec3(axis, "axis")
    n = float(np.linalg.norm(ax))
    if n < 1e-12:
        return quat_identity()
    ax = ax / n
    half = 0.5 * float(angle)
    s = math.sin(half)
    return quat_normalize(np.array([math.cos(half), ax[0] * s, ax[1] * s, ax[2] * s], dtype=np.float64))


def quat_integrate(q, omega, dt: float) -> np.ndarray:
    """角速度 omega (世界座標, rad/s) で四元数を指数写像積分する。"""
    w_len = float(np.linalg.norm(omega))
    if w_len < 1e-12 or dt == 0.0:
        return quat_normalize(q)
    half = 0.5 * w_len * dt
    s = math.sin(half) / w_len
    dq = np.array([math.cos(half), omega[0] * s, omega[1] * s, omega[2] * s], dtype=np.float64)
    return quat_normalize(quat_mul(dq, q))


def _ortho_basis(n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """単位法線 n に対する右手直交接線基底 (t1, t2) を返す。"""
    if abs(n[2]) < 0.9:
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    t1 = _unit_vec3(np.cross(n, ref))
    t2 = _unit_vec3(np.cross(n, t1))
    return t1, t2


# ------------------------------------------------------------ 接触構造体
@dataclass
class Contact:
    """2つの剛体間の単一接触点。normal は A -> B 向き。"""
    a_idx: int
    b_idx: int
    point: np.ndarray
    normal: np.ndarray
    depth: float
    feature_id: int = 0
    jn: float = 0.0
    jt1: float = 0.0
    jt2: float = 0.0


# ------------------------------------------------------------ 形状クラス
class Shape:
    """衝突・質量特性を提供する形状基底クラス。"""
    kind: str = "shape"

    def volume(self) -> float:
        raise NotImplementedError

    def inertia(self, mass: float) -> np.ndarray:
        raise NotImplementedError

    def aabb(self, pos: np.ndarray, rot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError


@dataclass
class Sphere(Shape):
    """球形状。"""
    radius: float
    kind: str = field(default="sphere", init=False)

    def __post_init__(self):
        r = float(self.radius)
        if not math.isfinite(r) or r <= 0.0:
            raise ValueError(f"Sphere.radius は正の有限値が必要です: {self.radius!r}")
        self.radius = r

    def volume(self) -> float:
        return (4.0 / 3.0) * math.pi * self.radius ** 3

    def inertia(self, mass: float) -> np.ndarray:
        i = 0.4 * float(mass) * self.radius ** 2
        return np.diag([i, i, i]).astype(np.float64)

    def aabb(self, pos: np.ndarray, rot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r = np.array([self.radius, self.radius, self.radius], dtype=np.float64)
        return pos - r, pos + r


@dataclass
class Box(Shape):
    """直方体（OBB）。half_extents は各軸の半径（全幅の半分）。"""
    half_extents: np.ndarray
    kind: str = field(default="box", init=False)

    def __post_init__(self):
        h = _as_vec3(self.half_extents, "Box.half_extents")
        if np.any(h <= 0.0):
            raise ValueError(f"Box.half_extents の全要素は正の値が必要です: {self.half_extents!r}")
        self.half_extents = h

    def volume(self) -> float:
        return 8.0 * float(self.half_extents[0] * self.half_extents[1] * self.half_extents[2])

    def inertia(self, mass: float) -> np.ndarray:
        m = float(mass)
        hx, hy, hz = self.half_extents
        ix = (1.0 / 3.0) * m * (hy * hy + hz * hz)
        iy = (1.0 / 3.0) * m * (hx * hx + hz * hz)
        iz = (1.0 / 3.0) * m * (hx * hx + hy * hy)
        return np.diag([ix, iy, iz]).astype(np.float64)

    def aabb(self, pos: np.ndarray, rot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        R = quat_to_mat(rot)
        ext = np.abs(R) @ self.half_extents
        return pos - ext, pos + ext

    def corners(self, pos: np.ndarray, rot: np.ndarray) -> np.ndarray:
        """世界の8頂点 (8, 3) を返す。"""
        R = quat_to_mat(rot)
        hx, hy, hz = self.half_extents
        local = np.array([
            [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
            [-hx, -hy,  hz], [hx, -hy,  hz], [hx, hy,  hz], [-hx, hy,  hz],
        ], dtype=np.float64)
        return local @ R.T + pos


@dataclass
class Capsule(Shape):
    """カプセル形状（円柱部分の長さが 2 * half_height、両端半球の半径が radius）。"""
    radius: float
    half_height: float
    axis: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0], dtype=np.float64))
    kind: str = field(default="capsule", init=False)

    def __post_init__(self):
        r = float(self.radius)
        hh = float(self.half_height)
        if not math.isfinite(r) or r <= 0.0:
            raise ValueError(f"Capsule.radius は正の有限値が必要です: {self.radius!r}")
        if not math.isfinite(hh) or hh < 0.0:
            raise ValueError(f"Capsule.half_height は 0 以上の有限値が必要です: {self.half_height!r}")
        ax = _as_vec3(self.axis, "Capsule.axis")
        n = float(np.linalg.norm(ax))
        if n < 1e-12:
            raise ValueError(f"Capsule.axis は非ゼロベクトルが必要です: {self.axis!r}")
        self.radius = r
        self.half_height = hh
        self.axis = ax / n

    def volume(self) -> float:
        r, h = self.radius, 2.0 * self.half_height
        return math.pi * r * r * h + (4.0 / 3.0) * math.pi * r ** 3

    def inertia(self, mass: float) -> np.ndarray:
        r, h = self.radius, 2.0 * self.half_height
        vc = math.pi * r * r * h
        vs = (4.0 / 3.0) * math.pi * r ** 3
        vt = vc + vs
        mc = float(mass) * (vc / vt)
        ms = float(mass) * (vs / vt)
        # 軸方向（z 基準）と横方向の厳密慣性
        i_axis = 0.5 * mc * r * r + 0.4 * ms * r * r
        i_perp = (
            mc * (r * r / 4.0 + h * h / 12.0)
            + ms * (0.4 * r * r + (0.5 * h) ** 2 + 0.375 * h * r)
        )
        # ローカル軸に沿って回転配置
        ax = self.axis
        return i_perp * np.eye(3, dtype=np.float64) + (i_axis - i_perp) * np.outer(ax, ax)

    def endpoints(self, pos: np.ndarray, rot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w_ax = quat_rotate(rot, self.axis)
        off = self.half_height * w_ax
        return pos - off, pos + off

    def aabb(self, pos: np.ndarray, rot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        a, b = self.endpoints(pos, rot)
        r = np.array([self.radius, self.radius, self.radius], dtype=np.float64)
        return np.minimum(a, b) - r, np.maximum(a, b) + r


@dataclass
class Plane(Shape):
    """静的無限平面: dot(normal, x) = offset。"""
    normal: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0], dtype=np.float64))
    offset: float = 0.0
    kind: str = field(default="plane", init=False)

    def __post_init__(self):
        n = _as_vec3(self.normal, "Plane.normal")
        ln = float(np.linalg.norm(n))
        if ln < 1e-12:
            raise ValueError(f"Plane.normal は非ゼロベクトルが必要です: {self.normal!r}")
        off = float(self.offset)
        if not math.isfinite(off):
            raise ValueError(f"Plane.offset は有限値が必要です: {self.offset!r}")
        self.normal = n / ln
        self.offset = off

    def volume(self) -> float:
        return 0.0

    def inertia(self, mass: float) -> np.ndarray:
        return np.zeros((3, 3), dtype=np.float64)

    def aabb(self, pos: np.ndarray, rot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        big = 1e6
        return np.array([-big, -big, -big], dtype=np.float64), np.array([big, big, big], dtype=np.float64)


class HeightField(Shape):
    """静的地形ハイトフィールド。
    fn(x, y) -> z の関数、または 2D 配列 + origin + cell_size のどちらでも初期化できる。
    """
    kind: str = "heightfield"

    def __init__(self, fn=None, *, grid=None, origin=(0.0, 0.0), cell_size: float = 1.0, eps: float = 0.02):
        if fn is None and grid is None:
            raise ValueError("HeightField は fn または grid のどちらかが必要です")
        if fn is not None and not callable(fn):
            raise ValueError(f"HeightField.fn は呼び出し可能オブジェクトが必要です: {fn!r}")
        self.eps = float(eps)
        if not math.isfinite(self.eps) or self.eps <= 0.0:
            raise ValueError(f"HeightField.eps は正の有限値が必要です: {eps!r}")
        self.fn = fn
        self.grid = None
        self.origin = (float(origin[0]), float(origin[1]))
        self.cell_size = float(cell_size)
        if grid is not None:
            g = np.asarray(grid, dtype=np.float64)
            if g.ndim != 2 or g.shape[0] < 2 or g.shape[1] < 2 or not np.all(np.isfinite(g)):
                raise ValueError("HeightField.grid は 2x2 以上の有限な 2D 配列が必要です")
            if not math.isfinite(self.cell_size) or self.cell_size <= 0.0:
                raise ValueError(f"HeightField.cell_size は正の有限値が必要です: {cell_size!r}")
            self.grid = g

    def height(self, x: float, y: float) -> float:
        if self.fn is not None:
            val = self.fn(float(x), float(y))
            arr = np.asarray(val, dtype=np.float64)
            return float(arr.reshape(-1)[0])
        g = self.grid
        ox, oy = self.origin
        cs = self.cell_size
        fx = (float(x) - ox) / cs
        fy = (float(y) - oy) / cs
        nx, ny = g.shape[1] - 1, g.shape[0] - 1
        fx = min(max(fx, 0.0), float(nx))
        fy = min(max(fy, 0.0), float(ny))
        ix = min(int(math.floor(fx)), nx - 1)
        iy = min(int(math.floor(fy)), ny - 1)
        tx = fx - ix
        ty = fy - iy
        z00 = g[iy, ix]
        z10 = g[iy, ix + 1]
        z01 = g[iy + 1, ix]
        z11 = g[iy + 1, ix + 1]
        z0 = z00 + (z10 - z00) * tx
        z1 = z01 + (z11 - z01) * tx
        return float(z0 + (z1 - z0) * ty)

    def normal(self, x: float, y: float) -> np.ndarray:
        e = self.eps
        zx = (self.height(x + e, y) - self.height(x - e, y)) / (2.0 * e)
        zy = (self.height(x, y + e) - self.height(x, y - e)) / (2.0 * e)
        return _unit_vec3(np.array([-zx, -zy, 1.0], dtype=np.float64))

    def volume(self) -> float:
        return 0.0

    def inertia(self, mass: float) -> np.ndarray:
        return np.zeros((3, 3), dtype=np.float64)

    def aabb(self, pos: np.ndarray, rot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        big = 1e6
        return np.array([-big, -big, -big], dtype=np.float64), np.array([big, big, big], dtype=np.float64)


# ------------------------------------------------------------ 静的凹メッシュ（MeshCollider）
def _closest_point_on_triangle(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """点 p から三角形 (a, b, c) 上への厳密な最近点を返す（Ericson のボロノイ領域法）。"""
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = float(np.dot(ab, ap))
    d2 = float(np.dot(ac, ap))
    if d1 <= 0.0 and d2 <= 0.0:
        return a.copy()

    bp = p - b
    d3 = float(np.dot(ab, bp))
    d4 = float(np.dot(ac, bp))
    if d3 >= 0.0 and d4 <= d3:
        return b.copy()

    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        return a + v * ab

    cp = p - c
    d5 = float(np.dot(ab, cp))
    d6 = float(np.dot(ac, cp))
    if d6 >= 0.0 and d5 <= d6:
        return c.copy()

    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        return a + w * ac

    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return b + w * (c - b)

    denom = 1.0 / max(va + vb + vc, 1e-18)
    v = vb * denom
    w = vc * denom
    return a + ab * v + ac * w


def _closest_point_on_triangles(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """点 p (3,) から複数の三角形 (a, b, c) 各 (M, 3) 上への厳密な最近点 (M, 3) を NumPy 一括計算する。"""
    m = a.shape[0]
    if m == 0:
        return np.empty((0, 3), dtype=np.float64)
    ab = b - a
    ac = c - a
    ap = p - a
    d1 = (ab * ap).sum(axis=1)
    d2 = (ac * ap).sum(axis=1)

    bp = p - b
    d3 = (ab * bp).sum(axis=1)
    d4 = (ac * bp).sum(axis=1)

    cp = p - c
    d5 = (ab * cp).sum(axis=1)
    d6 = (ac * cp).sum(axis=1)

    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4

    out = np.empty((m, 3), dtype=np.float64)
    # Ericson のボロノイ領域を排他的に割り当て
    r1 = (d1 <= 0.0) & (d2 <= 0.0)
    rem = ~r1
    r2 = rem & (d3 >= 0.0) & (d4 <= d3)
    rem &= ~r2
    r3 = rem & (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
    rem &= ~r3
    r4 = rem & (d6 >= 0.0) & (d5 <= d6)
    rem &= ~r4
    r5 = rem & (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
    rem &= ~r5
    r6 = rem & (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
    r7 = rem & ~r6

    if r1.any():
        out[r1] = a[r1]
    if r2.any():
        out[r2] = b[r2]
    if r3.any():
        v = d1[r3] / (d1[r3] - d3[r3])
        out[r3] = a[r3] + v[:, None] * ab[r3]
    if r4.any():
        out[r4] = c[r4]
    if r5.any():
        w = d2[r5] / (d2[r5] - d6[r5])
        out[r5] = a[r5] + w[:, None] * ac[r5]
    if r6.any():
        w = (d4[r6] - d3[r6]) / ((d4[r6] - d3[r6]) + (d5[r6] - d6[r6]))
        out[r6] = b[r6] + w[:, None] * (c[r6] - b[r6])
    if r7.any():
        denom = 1.0 / np.maximum(va[r7] + vb[r7] + vc[r7], 1e-18)
        v = vb[r7] * denom
        w = vc[r7] * denom
        out[r7] = a[r7] + ab[r7] * v[:, None] + ac[r7] * w[:, None]
    return out


class MeshCollider(Shape):
    """静的凹メッシュ衝突形状（Tree.near / Tree.ray 併用）。

    source には halo.core.geom.Part または (V, T) のタプル/リストを渡す。
    thickness は面の片側あたりの衝突厚み（m, >= 0）。
    """
    kind: str = "mesh"

    def __init__(self, source, thickness: float = 0.005, *, name: str = "", tree=None):
        th = float(thickness)
        if not math.isfinite(th) or th < 0.0:
            raise ValueError(f"MeshCollider.thickness は 0 以上の有限値が必要です: {thickness!r}")
        self.thickness = th
        self.name = str(name)

        if isinstance(source, (tuple, list)):
            if len(source) != 2:
                raise ValueError("MeshCollider のタプル指定は (V, T) の 2 要素が必要です")
            V_raw, T_raw = source
        elif hasattr(source, "V") and hasattr(source, "T"):
            V_raw, T_raw = source.V, source.T
            if not self.name:
                self.name = str(getattr(source, "name", ""))
        else:
            raise ValueError(f"MeshCollider の source は Part または (V, T) が必要です: {type(source).__name__}")

        V = np.asarray(V_raw, dtype=np.float64)
        T = np.asarray(T_raw, dtype=np.int64)
        if V.ndim != 2 or V.shape[1] != 3 or len(V) < 3 or not np.all(np.isfinite(V)):
            raise ValueError(f"MeshCollider.V は 3 点以上の有限な (N, 3) 配列が必要です: {V.shape}")
        if T.ndim != 2 or T.shape[1] != 3 or len(T) < 1:
            raise ValueError(f"MeshCollider.T は 1 面以上の (M, 3) 配列が必要です: {T.shape}")
        if int(T.min()) < 0 or int(T.max()) >= len(V):
            raise ValueError(f"MeshCollider.T に範囲外の頂点番号があります: [{int(T.min())}, {int(T.max())}] vs N={len(V)}")

        self.V = np.ascontiguousarray(V, dtype=np.float64)
        self.T = np.ascontiguousarray(T, dtype=np.int64)
        tris_v = self.V[self.T]
        self.tri_min = tris_v.min(axis=1)
        self.tri_max = tris_v.max(axis=1)
        e1 = tris_v[:, 1] - tris_v[:, 0]
        e2 = tris_v[:, 2] - tris_v[:, 0]
        cr = np.cross(e1, e2)
        ln = np.linalg.norm(cr, axis=1)
        self.tri_valid = ln > 1e-12
        self.tri_normals = np.zeros_like(cr)
        self.tri_normals[self.tri_valid] = cr[self.tri_valid] / ln[self.tri_valid, None]

        self.local_min = self.V.min(axis=0) - self.thickness
        self.local_max = self.V.max(axis=0) + self.thickness

        if tree is None:
            from ..core.geom import Tree
            self._tree = Tree(self.V, self.T)
        else:
            self._tree = tree

    @property
    def tree(self):
        return self._tree

    def volume(self) -> float:
        return 0.0

    def inertia(self, mass: float) -> np.ndarray:
        return np.zeros((3, 3), dtype=np.float64)

    def aabb(self, pos: np.ndarray, rot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        R = quat_to_mat(rot)
        center = 0.5 * (self.local_min + self.local_max)
        half = 0.5 * (self.local_max - self.local_min)
        ext = np.abs(R) @ half
        wc = pos + R @ center
        return wc - ext, wc + ext

    def nearest_point(self, p_local: np.ndarray) -> tuple[np.ndarray, int]:
        """Tree.near でローカル座標点 p_local に最も近い表面点と三角番号を返す。"""
        pts, tids = self._tree.near(np.asarray([p_local], dtype=np.float64))
        return pts[0], int(tids[0])

    def ray_cast(self, origin_local: np.ndarray, dir_local: np.ndarray, maxd: float = 1e9) -> tuple[float, int]:
        """Tree.ray でローカル空間レイキャストを行う。"""
        d, t = self._tree.ray(
            np.asarray(origin_local, dtype=np.float64),
            np.asarray(dir_local, dtype=np.float64),
            float(maxd),
        )
        return float(d), int(t)

    def query_sphere_contacts(
        self,
        p_local: np.ndarray,
        radius: float,
        max_contacts: int = 6,
        _tid_near: int | None = None,
    ) -> list[tuple[np.ndarray, np.ndarray, float, int]]:
        """ローカル座標の球 (p_local, radius) と衝突する (pt, outward_normal, depth, tid) の一覧を返す。

        outward_normal はメッシュから球へ向かう単位ベクトル。
        まず Tree.near で高速棄却し、接触時のみ AABB 内の近傍面をベクトル化厳密列挙して
        凹角（床＋壁、ボウル底＋側面、階段段差など）の複数同時接触を安定検出する。
        _tid_near はバッチ近傍棄却済みの呼び出し元が重複 Tree.near を省くための内部引数。
        """
        eff_r = float(radius) + self.thickness
        if eff_r <= 0.0:
            return []
        if _tid_near is None:
            if (
                p_local[0] < self.local_min[0] - radius or p_local[0] > self.local_max[0] + radius
                or p_local[1] < self.local_min[1] - radius or p_local[1] > self.local_max[1] + radius
                or p_local[2] < self.local_min[2] - radius or p_local[2] > self.local_max[2] + radius
            ):
                return []

            q_near, tid_near = self.nearest_point(p_local)
            if tid_near < 0:
                return []
            diff_near = p_local - q_near
            if float(np.dot(diff_near, diff_near)) >= eff_r * eff_r:
                return []
        else:
            tid_near = int(_tid_near)

        lo = p_local - eff_r
        hi = p_local + eff_r
        mask = (
            self.tri_valid
            & (self.tri_max[:, 0] >= lo[0]) & (self.tri_min[:, 0] <= hi[0])
            & (self.tri_max[:, 1] >= lo[1]) & (self.tri_min[:, 1] <= hi[1])
            & (self.tri_max[:, 2] >= lo[2]) & (self.tri_min[:, 2] <= hi[2])
        )
        cand_ids = np.flatnonzero(mask)
        if len(cand_ids) == 0:
            cand_ids = np.array([tid_near], dtype=np.int64)

        tri_idx = self.T[cand_ids]
        A = self.V[tri_idx[:, 0]]
        B = self.V[tri_idx[:, 1]]
        C = self.V[tri_idx[:, 2]]
        cps = _closest_point_on_triangles(p_local, A, B, C)
        d_vecs = p_local - cps
        d_sqs = (d_vecs * d_vecs).sum(axis=1)
        eff_r_sq = eff_r * eff_r
        hit_pos = np.flatnonzero(d_sqs < eff_r_sq)
        if len(hit_pos) == 0:
            return []

        raw = []
        for idx_raw in hit_pos:
            idx = int(idx_raw)
            ti = int(cand_ids[idx])
            d_sq = float(d_sqs[idx])
            d = math.sqrt(d_sq)
            if d > 1e-9:
                n_out = d_vecs[idx] / d
            else:
                n_out = self.tri_normals[ti].copy()
                if float(np.dot(n_out, n_out)) < 1e-12:
                    n_out = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            depth = eff_r - d
            raw.append((cps[idx], n_out, depth, ti))

        # 深い順に並べ、ほぼ同じ向きの接触点は代表1点へ統合（凹角の直交面は両方保持）
        raw.sort(key=lambda item: item[2], reverse=True)
        selected = []
        for item in raw:
            n_cur = item[1]
            dup = False
            for prev in selected:
                if float(np.dot(n_cur, prev[1])) > 0.90:
                    dup = True
                    break
            if not dup:
                selected.append(item)
                if len(selected) >= max_contacts:
                    break
        return selected


# ------------------------------------------------------------ Part から境界・慣性導出
@dataclass
class ShapeBounds:
    """part_bounds() の戻り値。"""
    shape: Shape
    center: np.ndarray
    rot: np.ndarray
    volume: float
    inertia_unit: np.ndarray
    aabb_min: np.ndarray
    aabb_max: np.ndarray
    kind: str


def _signed_mesh_volume(V: np.ndarray, T: np.ndarray) -> float:
    if len(T) == 0:
        return 0.0
    v0 = V[T[:, 0]]
    v1 = V[T[:, 1]]
    v2 = V[T[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)


def _oriented_box_from_points(V: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """PCA による OBB (center, R, half_extents) を返す。R は右手正規直交行列。"""
    center = V.mean(axis=0)
    dv = V - center
    cov = (dv.T @ dv) / max(len(V), 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    R = eigvecs[:, order].copy()
    if np.linalg.det(R) < 0.0:
        R[:, 2] = -R[:, 2]
    local = dv @ R
    lo = local.min(axis=0)
    hi = local.max(axis=0)
    l_center = 0.5 * (lo + hi)
    half = np.maximum(0.5 * (hi - lo), 1e-4)
    return center + R @ l_center, R, half


def part_bounds(part, kind: str = "auto") -> ShapeBounds:
    """任意の halo.core.geom.Part から形状・体積・単位質量慣性テンソルを導出する。
    kind: "auto" | "sphere" | "box" | "aabb" | "obb" | "capsule"
    """
    V = np.asarray(part.V, dtype=np.float64)
    if V.ndim != 2 or V.shape[1] != 3 or len(V) == 0:
        raise ValueError("Part.V は 1 点以上の (N, 3) 配列が必要です")
    T = np.asarray(getattr(part, "T", np.zeros((0, 3), np.int64)), dtype=np.int64)
    aabb_min = V.min(axis=0)
    aabb_max = V.max(axis=0)
    aabb_center = 0.5 * (aabb_min + aabb_max)
    aabb_half = np.maximum(0.5 * (aabb_max - aabb_min), 1e-4)
    sphere_r = max(float(np.linalg.norm(V - aabb_center, axis=1).max()), 1e-4)

    k = str(kind).lower()
    if k not in ("auto", "sphere", "box", "aabb", "obb", "capsule"):
        raise ValueError(f"未対応の kind です: {kind!r}（auto/sphere/box/aabb/obb/capsule）")

    obb_c, obb_R, obb_half = _oriented_box_from_points(V)
    vol_sphere = (4.0 / 3.0) * math.pi * sphere_r ** 3
    vol_obb = 8.0 * float(obb_half[0] * obb_half[1] * obb_half[2])
    vol_aabb = 8.0 * float(aabb_half[0] * aabb_half[1] * aabb_half[2])

    if k == "auto":
        mesh_vol = abs(_signed_mesh_volume(V, T)) if len(T) > 0 else 0.0
        # より体積がタイトに合う基本形状を選択（OBB と Sphere を比較）
        if vol_sphere < vol_obb * 1.15 and vol_sphere <= vol_aabb * 1.15:
            k = "sphere"
        elif vol_obb < vol_aabb * 0.92:
            k = "obb"
        else:
            k = "aabb"
        _ = mesh_vol

    if k == "sphere":
        shape = Sphere(sphere_r)
        center = aabb_center
        rot = quat_identity()
        chosen = "sphere"
    elif k in ("box", "aabb"):
        shape = Box(aabb_half)
        center = aabb_center
        rot = quat_identity()
        chosen = "box"
    elif k == "obb":
        shape = Box(obb_half)
        center = obb_c
        rot = mat_to_quat(obb_R)
        chosen = "obb"
    else:  # capsule（最長主軸を軸とする）
        r = max(float(np.hypot(obb_half[1], obb_half[2])), 1e-4)
        hh = max(float(obb_half[0] - r), 0.0)
        shape = Capsule(radius=r, half_height=hh, axis=(1.0, 0.0, 0.0))
        center = obb_c
        rot = mat_to_quat(obb_R)
        chosen = "capsule"

    vol = shape.volume()
    # 閉じたメッシュの符号付き体積が妥当な場合は採用する
    if len(T) >= 4:
        mv = abs(_signed_mesh_volume(V, T))
        if 0.05 * vol <= mv <= 1.2 * vol_aabb:
            vol = mv
    return ShapeBounds(
        shape=shape,
        center=center,
        rot=rot,
        volume=float(vol),
        inertia_unit=shape.inertia(1.0),
        aabb_min=aabb_min,
        aabb_max=aabb_max,
        kind=chosen,
    )


# ------------------------------------------------------------ 線分・最近点補助
def _closest_point_on_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-18:
        return a.copy()
    t = min(max(float(np.dot(p - a, ab)) / denom, 0.0), 1.0)
    return a + t * ab


def _closest_points_segments(p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """2つの線分 [p1,q1] と [p2,q2] の最近点ペア (c1, c2) を返す。"""
    d1 = q1 - p1
    d2 = q2 - p2
    r = p1 - p2
    a = float(np.dot(d1, d1))
    e = float(np.dot(d2, d2))
    f = float(np.dot(d2, r))
    eps = 1e-15
    if a <= eps and e <= eps:
        return p1.copy(), p2.copy()
    if a <= eps:
        s = 0.0
        t = min(max(f / e, 0.0), 1.0)
    else:
        c = float(np.dot(d1, r))
        if e <= eps:
            t = 0.0
            s = min(max(-c / a, 0.0), 1.0)
        else:
            b = float(np.dot(d1, d2))
            denom = a * e - b * b
            if denom != 0.0:
                s = min(max((b * f - c * e) / denom, 0.0), 1.0)
            else:
                s = 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t = 0.0
                s = min(max(-c / a, 0.0), 1.0)
            elif t > 1.0:
                t = 1.0
                s = min(max((b - c) / a, 0.0), 1.0)
    return p1 + d1 * s, p2 + d2 * t


def _closest_point_on_box(p: np.ndarray, pos: np.ndarray, R: np.ndarray, half: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """点 p に最も近い OBB 上の点を返す。(世界最近点, ローカル最近点, 内部フラグ)"""
    local = R.T @ (p - pos)
    clamped = np.clip(local, -half, half)
    inside = bool(np.all(np.abs(local) <= half + 1e-12))
    return pos + R @ clamped, clamped, inside


# ------------------------------------------------------------ 個別当たり判定
def _sphere_sphere(i_a, sa: Sphere, pa, i_b, sb: Sphere, pb) -> list[Contact]:
    d = pb - pa
    dist_sq = float(np.dot(d, d))
    r_sum = sa.radius + sb.radius
    if dist_sq >= r_sum * r_sum:
        return []
    dist = math.sqrt(dist_sq)
    if dist > 1e-12:
        n = d / dist
    else:
        n = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    depth = r_sum - dist
    pt = pa + n * (sa.radius - 0.5 * depth)
    return [Contact(i_a, i_b, pt, n, depth, feature_id=0)]


def _sphere_plane(i_a, sa: Sphere, pa, i_b, pl: Plane) -> list[Contact]:
    # 平面法線は pl.normal。球が B 側になるよう A=球, B=平面 なら A->B は -pl.normal
    dist = float(np.dot(pl.normal, pa)) - pl.offset
    depth = sa.radius - dist
    if depth <= 0.0:
        return []
    pt = pa - pl.normal * dist
    return [Contact(i_a, i_b, pt, -pl.normal.copy(), depth, feature_id=0)]


def _sphere_box(i_a, sa: Sphere, pa, i_b, bb: Box, pb, qb) -> list[Contact]:
    R = quat_to_mat(qb)
    local = R.T @ (pa - pb)
    clamped = np.clip(local, -bb.half_extents, bb.half_extents)
    diff = local - clamped
    dist_sq = float(np.dot(diff, diff))
    if dist_sq > 1e-18:
        if dist_sq >= sa.radius * sa.radius:
            return []
        dist = math.sqrt(dist_sq)
        # diff は B表面 -> A中心。A -> B は -diff / dist
        n_local = -diff / dist
        depth = sa.radius - dist
        pt = pb + R @ clamped
        return [Contact(i_a, i_b, pt, R @ n_local, depth, feature_id=0)]
    # 球中心が箱内部：最も近い面へ押し出す
    pen = bb.half_extents - np.abs(local)
    axis = int(np.argmin(pen))
    sign = 1.0 if local[axis] >= 0.0 else -1.0
    n_local = np.zeros(3, dtype=np.float64)
    # 箱表面の外向き法線は sign * e_axis。A -> B はその逆。
    n_local[axis] = -sign
    surf_local = local.copy()
    surf_local[axis] = sign * bb.half_extents[axis]
    depth = sa.radius + float(pen[axis])
    pt = pb + R @ surf_local
    return [Contact(i_a, i_b, pt, R @ n_local, depth, feature_id=axis)]


def _sphere_heightfield(i_a, sa: Sphere, pa, i_b, hf: HeightField) -> list[Contact]:
    # 球中心真下＋半径内8方向のサンプリングで斜面上の正確な最深接触を取る
    best_depth = 0.0
    best_pt = None
    best_n = None
    samples = [(0.0, 0.0)]
    r_s = sa.radius * 0.7071
    for k in range(8):
        ang = k * (math.pi * 0.25)
        samples.append((math.cos(ang) * r_s, math.sin(ang) * r_s))
    for dx, dy in samples:
        sx, sy = float(pa[0] + dx), float(pa[1] + dy)
        hz = hf.height(sx, sy)
        n_up = hf.normal(sx, sy)
        surf = np.array([sx, sy, hz], dtype=np.float64)
        # 接平面までの符号付き距離
        dist = float(np.dot(pa - surf, n_up))
        # サンプル点自体が球に十分近い場合のみ採用
        if float(np.linalg.norm((pa - surf) - dist * n_up)) > sa.radius * 1.05:
            continue
        depth = sa.radius - dist
        if depth > best_depth:
            best_depth = depth
            best_pt = surf
            best_n = n_up
    if best_depth <= 0.0 or best_pt is None:
        return []
    # A=球, B=地形 なので A->B は -best_n
    return [Contact(i_a, i_b, best_pt, -best_n, best_depth, feature_id=0)]


def _box_plane(i_a, ba: Box, pa, qa, i_b, pl: Plane) -> list[Contact]:
    corners = ba.corners(pa, qa)
    contacts = []
    for k, c in enumerate(corners):
        dist = float(np.dot(pl.normal, c)) - pl.offset
        depth = -dist
        if depth > 0.0:
            pt = c - pl.normal * dist
            contacts.append(Contact(i_a, i_b, pt, -pl.normal.copy(), depth, feature_id=k))
    return contacts


def _box_heightfield(i_a, ba: Box, pa, qa, i_b, hf: HeightField) -> list[Contact]:
    corners = ba.corners(pa, qa)
    contacts = []
    for k, c in enumerate(corners):
        hz = hf.height(float(c[0]), float(c[1]))
        diff_z = hz - float(c[2])
        if diff_z > 0.0:
            n_up = hf.normal(float(c[0]), float(c[1]))
            depth = diff_z * float(n_up[2])
            if depth > 0.0:
                pt = np.array([c[0], c[1], hz], dtype=np.float64)
                contacts.append(Contact(i_a, i_b, pt, -n_up, depth, feature_id=k))
    return contacts


def _capsule_plane(i_a, ca: Capsule, pa, qa, i_b, pl: Plane) -> list[Contact]:
    p0, p1 = ca.endpoints(pa, qa)
    contacts = []
    for k, p in enumerate((p0, p1)):
        dist = float(np.dot(pl.normal, p)) - pl.offset
        depth = ca.radius - dist
        if depth > 0.0:
            pt = p - pl.normal * dist
            contacts.append(Contact(i_a, i_b, pt, -pl.normal.copy(), depth, feature_id=k))
    return contacts


def _capsule_sphere(i_a, ca: Capsule, pa, qa, i_b, sb: Sphere, pb) -> list[Contact]:
    p0, p1 = ca.endpoints(pa, qa)
    c = _closest_point_on_segment(pb, p0, p1)
    d = pb - c
    dist_sq = float(np.dot(d, d))
    r_sum = ca.radius + sb.radius
    if dist_sq >= r_sum * r_sum:
        return []
    dist = math.sqrt(dist_sq)
    n = d / dist if dist > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    depth = r_sum - dist
    pt = c + n * (ca.radius - 0.5 * depth)
    return [Contact(i_a, i_b, pt, n, depth, feature_id=0)]


def _capsule_capsule(i_a, ca: Capsule, pa, qa, i_b, cb: Capsule, pb, qb) -> list[Contact]:
    a0, a1 = ca.endpoints(pa, qa)
    b0, b1 = cb.endpoints(pb, qb)
    c1, c2 = _closest_points_segments(a0, a1, b0, b1)
    d = c2 - c1
    dist_sq = float(np.dot(d, d))
    r_sum = ca.radius + cb.radius
    if dist_sq >= r_sum * r_sum:
        return []
    dist = math.sqrt(dist_sq)
    n = d / dist if dist > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    depth = r_sum - dist
    pt = c1 + n * (ca.radius - 0.5 * depth)
    return [Contact(i_a, i_b, pt, n, depth, feature_id=0)]


def _capsule_box(i_a, ca: Capsule, pa, qa, i_b, bb: Box, pb, qb) -> list[Contact]:
    """線分 AB と OBB の距離を黄金分割＋端点反復で正確に最小化して球-箱判定する。"""
    p0, p1 = ca.endpoints(pa, qa)
    R = quat_to_mat(qb)

    def dist_sq_at(t: float) -> float:
        p = p0 + (p1 - p0) * t
        c, _, inside = _closest_point_on_box(p, pb, R, bb.half_extents)
        if inside:
            return -1.0
        d = p - c
        return float(np.dot(d, d))

    # 粗探索 + 黄金分割で最小点を見つける
    ts = np.linspace(0.0, 1.0, 9)
    vals = [dist_sq_at(float(t)) for t in ts]
    idx = int(np.argmin(vals))
    lo = float(ts[max(idx - 1, 0)])
    hi = float(ts[min(idx + 1, len(ts) - 1)])
    phi = (math.sqrt(5.0) - 1.0) * 0.5
    c_t = hi - phi * (hi - lo)
    d_t = lo + phi * (hi - lo)
    fc, fd = dist_sq_at(c_t), dist_sq_at(d_t)
    for _ in range(10):
        if fc < fd:
            hi, d_t, fd = d_t, c_t, fc
            c_t = hi - phi * (hi - lo)
            fc = dist_sq_at(c_t)
        else:
            lo, c_t, fc = c_t, d_t, fd
            d_t = lo + phi * (hi - lo)
            fd = dist_sq_at(d_t)
    t_best = 0.5 * (lo + hi)
    p_best = p0 + (p1 - p0) * t_best
    return _sphere_box(i_a, Sphere(ca.radius), p_best, i_b, bb, pb, qb)


def _capsule_heightfield(i_a, ca: Capsule, pa, qa, i_b, hf: HeightField) -> list[Contact]:
    p0, p1 = ca.endpoints(pa, qa)
    contacts = []
    for k, p in enumerate((p0, 0.5 * (p0 + p1), p1)):
        cs = _sphere_heightfield(i_a, Sphere(ca.radius), p, i_b, hf)
        for c in cs:
            c.feature_id = k
            contacts.append(c)
    return contacts


def _sphere_mesh(i_a, sa: Sphere, pa, i_b, ms: MeshCollider, pb, qb) -> list[Contact]:
    R = quat_to_mat(qb)
    p_local = R.T @ (pa - pb)
    hits = ms.query_sphere_contacts(p_local, sa.radius, max_contacts=6)
    if not hits:
        return []
    contacts = []
    for cp_local, n_out_local, depth, tid in hits:
        pt = pb + R @ cp_local
        # n_out はメッシュ -> 球。Contact.normal は A(球) -> B(メッシュ) なので逆向き
        n_ab = -(R @ n_out_local)
        contacts.append(Contact(i_a, i_b, pt, n_ab, depth, feature_id=tid))
    return contacts


_BOX_26_UNIT = np.array([
    # 8頂点
    [-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [1.0, 1.0, -1.0], [-1.0, 1.0, -1.0],
    [-1.0, -1.0,  1.0], [1.0, -1.0,  1.0], [1.0, 1.0,  1.0], [-1.0, 1.0,  1.0],
    # 12辺中点
    [0.0, -1.0, -1.0], [1.0, 0.0, -1.0], [0.0, 1.0, -1.0], [-1.0, 0.0, -1.0],
    [0.0, -1.0,  1.0], [1.0, 0.0,  1.0], [0.0, 1.0,  1.0], [-1.0, 0.0,  1.0],
    [-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0],
    # 6面中心
    [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0],
    [0.0, -1.0, 0.0], [0.0, 1.0, 0.0],
    [0.0, 0.0, -1.0], [0.0, 0.0, 1.0],
], dtype=np.float64)


def _capsule_mesh(i_a, ca: Capsule, pa, qa, i_b, ms: MeshCollider, pb, qb) -> list[Contact]:
    p0, p1 = ca.endpoints(pa, qa)
    R = quat_to_mat(qb)
    pts_w = np.stack((p0, 0.5 * (p0 + p1), p1), axis=0)
    pts_local = (pts_w - pb) @ R
    eff_r = ca.radius + ms.thickness
    if eff_r <= 0.0:
        return []
    b_lo = pts_local.min(axis=0) - ca.radius
    b_hi = pts_local.max(axis=0) + ca.radius
    if (
        b_hi[0] < ms.local_min[0] or b_lo[0] > ms.local_max[0]
        or b_hi[1] < ms.local_min[1] or b_lo[1] > ms.local_max[1]
        or b_hi[2] < ms.local_min[2] or b_lo[2] > ms.local_max[2]
    ):
        return []
    # 3点を1回の Tree.near バッチ呼び出しで一括棄却
    q_pts, tids = ms._tree.near(pts_local)
    diff = pts_local - q_pts
    dist_sq = (diff * diff).sum(axis=1)
    in_box = (
        (pts_local[:, 0] >= ms.local_min[0] - ca.radius) & (pts_local[:, 0] <= ms.local_max[0] + ca.radius)
        & (pts_local[:, 1] >= ms.local_min[1] - ca.radius) & (pts_local[:, 1] <= ms.local_max[1] + ca.radius)
        & (pts_local[:, 2] >= ms.local_min[2] - ca.radius) & (pts_local[:, 2] <= ms.local_max[2] + ca.radius)
    )
    hit_ks = np.flatnonzero(in_box & (tids >= 0) & (dist_sq < eff_r * eff_r))
    if len(hit_ks) == 0:
        return []
    raw = []
    for k_raw in hit_ks:
        k = int(k_raw)
        hits = ms.query_sphere_contacts(pts_local[k], ca.radius, max_contacts=4, _tid_near=int(tids[k]))
        for cp_local, n_out_local, depth, tid in hits:
            pt = pb + R @ cp_local
            n_ab = -(R @ n_out_local)
            raw.append(Contact(i_a, i_b, pt, n_ab, depth, feature_id=tid * 4 + k))
    if not raw:
        return []
    raw.sort(key=lambda c: c.depth, reverse=True)
    out = []
    for c in raw:
        if any(float(np.dot(c.normal, o.normal)) > 0.92 and float(np.linalg.norm(c.point - o.point)) < ca.radius * 0.6 for o in out):
            continue
        out.append(c)
        if len(out) >= 6:
            break
    return out


def _box_mesh(i_a, ba: Box, pa, qa, i_b, ms: MeshCollider, pb, qb) -> list[Contact]:
    """Box の8頂点＋12辺中点＋6面中心（26点）で静的凹メッシュと接触判定する。"""
    R_b = quat_to_mat(qb)
    R_a = quat_to_mat(qa)
    pts_w = (_BOX_26_UNIT * ba.half_extents) @ R_a.T + pa
    pts_local = (pts_w - pb) @ R_b

    # 高速 AABB 棄却
    b_lo = pts_local.min(axis=0)
    b_hi = pts_local.max(axis=0)
    if (
        b_hi[0] < ms.local_min[0] or b_lo[0] > ms.local_max[0]
        or b_hi[1] < ms.local_min[1] or b_lo[1] > ms.local_max[1]
        or b_hi[2] < ms.local_min[2] or b_lo[2] > ms.local_max[2]
    ):
        return []

    eff_r = ms.thickness
    if eff_r <= 0.0:
        return []
    # 26点を1回の Tree.near バッチ呼び出しで一括棄却し、接触点のみ詳細クエリ
    q_pts, tids = ms._tree.near(pts_local)
    diff = pts_local - q_pts
    dist_sq = (diff * diff).sum(axis=1)
    in_box = (
        (pts_local[:, 0] >= ms.local_min[0]) & (pts_local[:, 0] <= ms.local_max[0])
        & (pts_local[:, 1] >= ms.local_min[1]) & (pts_local[:, 1] <= ms.local_max[1])
        & (pts_local[:, 2] >= ms.local_min[2]) & (pts_local[:, 2] <= ms.local_max[2])
    )
    hit_ks = np.flatnonzero(in_box & (tids >= 0) & (dist_sq < eff_r * eff_r))
    if len(hit_ks) == 0:
        return []

    raw = []
    # 各接触サンプル点について厚さ半径の球として詳細判定
    sample_r = max(ms.thickness, 1e-4)
    for k_raw in hit_ks:
        k = int(k_raw)
        hits = ms.query_sphere_contacts(pts_local[k], 0.0, max_contacts=2, _tid_near=int(tids[k]))
        for cp_local, n_out_local, depth, tid in hits:
            if depth <= 0.0:
                continue
            pt = pb + R_b @ cp_local
            n_ab = -(R_b @ n_out_local)
            raw.append(Contact(i_a, i_b, pt, n_ab, depth, feature_id=k * 1000 + (tid % 1000)))

    if not raw:
        return []
    # 最大6点に安定削減（法線の多様性を保ちつつ深い接触を残す）
    raw.sort(key=lambda c: c.depth, reverse=True)
    out = []
    min_sep = max(float(ba.half_extents.min()) * 0.25, sample_r * 2.0, 0.01)
    for c in raw:
        if any(float(np.dot(c.normal, o.normal)) > 0.90 and float(np.linalg.norm(c.point - o.point)) < min_sep for o in out):
            continue
        out.append(c)
        if len(out) >= 6:
            break
    return out


# ------------------------------------------------------------ 箱-箱 SAT + マニホールドクリッピング
def _clip_polygon_plane(poly: list[np.ndarray], n: np.ndarray, offset: float) -> list[np.ndarray]:
    """ポリゴンを半空間 dot(n, x) <= offset でクリップする（Sutherland-Hodgman）。"""
    if not poly:
        return []
    out = []
    prev = poly[-1]
    d_prev = float(np.dot(n, prev)) - offset
    for curr in poly:
        d_curr = float(np.dot(n, curr)) - offset
        prev_in = d_prev <= 0.0
        curr_in = d_curr <= 0.0
        if curr_in:
            if not prev_in:
                t = d_prev / (d_prev - d_curr)
                out.append(prev + t * (curr - prev))
            out.append(curr)
        elif prev_in:
            t = d_prev / (d_prev - d_curr)
            out.append(prev + t * (curr - prev))
        prev = curr
        d_prev = d_curr
    return out


def _box_face_vertices(pos: np.ndarray, R: np.ndarray, half: np.ndarray, axis: int, sign: float) -> list[np.ndarray]:
    """OBB の指定軸・符号面の4頂点を CCW 順で返す。"""
    u_ax = (axis + 1) % 3
    v_ax = (axis + 2) % 3
    c = pos + R[:, axis] * (sign * half[axis])
    u = R[:, u_ax] * half[u_ax]
    v = R[:, v_ax] * half[v_ax]
    if sign > 0:
        return [c - u - v, c + u - v, c + u + v, c - u + v]
    return [c - u - v, c - u + v, c + u + v, c + u - v]


def _reduce_manifold(pts: list[tuple[np.ndarray, float, int]], max_pts: int = 4) -> list[tuple[np.ndarray, float, int]]:
    """接触点を最大 4 点へ安定削減する（最深点＋三角形・四角形の最大面積）。"""
    if len(pts) <= max_pts:
        return pts
    # 1: 最深点
    i0 = max(range(len(pts)), key=lambda i: pts[i][1])
    p0 = pts[i0][0]
    # 2: p0 から最も遠い点
    i1 = max(range(len(pts)), key=lambda i: float(np.dot(pts[i][0] - p0, pts[i][0] - p0)))
    p1 = pts[i1][0]
    # 3: p0-p1 線分から面積最大の点
    v01 = p1 - p0
    i2 = max(range(len(pts)), key=lambda i: float(np.linalg.norm(np.cross(v01, pts[i][0] - p0))))
    p2 = pts[i2][0]
    chosen = [i0, i1, i2]
    # 4: p0,p1,p2 から構成される最大の追加点
    best_i3 = -1
    best_dist = -1.0
    for i in range(len(pts)):
        if i in chosen:
            continue
        p = pts[i][0]
        d = min(
            float(np.dot(p - p0, p - p0)),
            float(np.dot(p - p1, p - p1)),
            float(np.dot(p - p2, p - p2)),
        )
        if d > best_dist:
            best_dist = d
            best_i3 = i
    if best_i3 >= 0:
        chosen.append(best_i3)
    return [pts[i] for i in chosen]


def _support_edge(pos: np.ndarray, R: np.ndarray, half: np.ndarray, dir_vec: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """dir_vec 方向で最大となる、axis に平行なエッジの両端点を返す。"""
    p = pos.copy()
    for k in range(3):
        if k == axis:
            continue
        s = 1.0 if float(np.dot(R[:, k], dir_vec)) >= 0.0 else -1.0
        p = p + R[:, k] * (s * half[k])
    off = R[:, axis] * half[axis]
    return p - off, p + off


def _box_box(i_a, ba: Box, pa, qa, i_b, bb: Box, pb, qb) -> list[Contact]:
    Ra = quat_to_mat(qa)
    Rb = quat_to_mat(qb)
    ha, hb = ba.half_extents, bb.half_extents
    d = pb - pa

    # 分離軸15本を評価
    best_overlap = float("inf")
    best_axis = None
    best_kind = -1  # 0..2: A面, 3..5: B面, 6..14: 辺x辺
    best_edge = (0, 0)

    def test_axis(ax_vec: np.ndarray, kind_id: int, bias: float = 0.0, edge_pair=(0, 0)) -> bool:
        nonlocal best_overlap, best_axis, best_kind, best_edge
        ln = float(np.linalg.norm(ax_vec))
        if ln < 1e-9:
            return True
        n = ax_vec / ln
        dist = abs(float(np.dot(d, n)))
        ra = float(ha[0] * abs(np.dot(Ra[:, 0], n)) + ha[1] * abs(np.dot(Ra[:, 1], n)) + ha[2] * abs(np.dot(Ra[:, 2], n)))
        rb = float(hb[0] * abs(np.dot(Rb[:, 0], n)) + hb[1] * abs(np.dot(Rb[:, 1], n)) + hb[2] * abs(np.dot(Rb[:, 2], n)))
        overlap = ra + rb - dist
        if overlap <= 0.0:
            return False
        # 面-面接触を安定に優先するための小さな相対バイアス
        if overlap + bias < best_overlap:
            best_overlap = overlap
            best_axis = n if float(np.dot(d, n)) >= 0.0 else -n
            best_kind = kind_id
            best_edge = edge_pair
        return True

    for i in range(3):
        if not test_axis(Ra[:, i], i, bias=0.0):
            return []
    for j in range(3):
        if not test_axis(Rb[:, j], 3 + j, bias=0.0):
            return []
    edge_bias = 0.002 * min(float(ha.min()), float(hb.min()))
    for i in range(3):
        for j in range(3):
            if not test_axis(np.cross(Ra[:, i], Rb[:, j]), 6 + i * 3 + j, bias=edge_bias, edge_pair=(i, j)):
                return []

    assert best_axis is not None

    # 辺-辺接触
    if best_kind >= 6:
        ia, jb = best_edge
        a0, a1 = _support_edge(pa, Ra, ha, best_axis, ia)
        b0, b1 = _support_edge(pb, Rb, hb, -best_axis, jb)
        ca, cb = _closest_points_segments(a0, a1, b0, b1)
        pt = 0.5 * (ca + cb)
        return [Contact(i_a, i_b, pt, best_axis, best_overlap, feature_id=100 + best_kind)]

    # 面-面クリッピング（reference face / incident face）
    if best_kind < 3:
        ref_pos, ref_R, ref_h = pa, Ra, ha
        inc_pos, inc_R, inc_h = pb, Rb, hb
        ref_axis = best_kind
        # ref_n は参照面から外向き（incident 側）
        ref_n = best_axis.copy()
        ref_sign = 1.0 if float(np.dot(ref_R[:, ref_axis], ref_n)) >= 0.0 else -1.0
        flip_normal = False
    else:
        ref_pos, ref_R, ref_h = pb, Rb, hb
        inc_pos, inc_R, inc_h = pa, Ra, ha
        ref_axis = best_kind - 3
        ref_n = -best_axis.copy()
        ref_sign = 1.0 if float(np.dot(ref_R[:, ref_axis], ref_n)) >= 0.0 else -1.0
        flip_normal = True

    # incident 側で ref_n に最も逆向きの面を選ぶ
    inc_axis = 0
    inc_sign = 1.0
    min_dot = float("inf")
    for k in range(3):
        dv = float(np.dot(inc_R[:, k], ref_n))
        if dv < min_dot:
            min_dot = dv
            inc_axis = k
            inc_sign = 1.0
        if -dv < min_dot:
            min_dot = -dv
            inc_axis = k
            inc_sign = -1.0

    poly = _box_face_vertices(inc_pos, inc_R, inc_h, inc_axis, inc_sign)

    # 参照面の4側面平面でクリップ
    ref_face_center = ref_pos + ref_R[:, ref_axis] * (ref_sign * ref_h[ref_axis])
    for k in range(3):
        if k == ref_axis:
            continue
        side = ref_R[:, k]
        off_pos = float(np.dot(side, ref_face_center)) + float(ref_h[k])
        off_neg = float(np.dot(-side, ref_face_center)) + float(ref_h[k])
        poly = _clip_polygon_plane(poly, side, off_pos)
        poly = _clip_polygon_plane(poly, -side, off_neg)
        if not poly:
            break

    ref_plane_off = float(np.dot(ref_n, ref_face_center))
    raw_pts: list[tuple[np.ndarray, float, int]] = []
    for k, p in enumerate(poly):
        sep = float(np.dot(ref_n, p)) - ref_plane_off
        depth = -sep
        if depth > -1e-6:
            depth = max(depth, 0.0)
            if depth > 0.0:
                proj_pt = p - ref_n * sep
                raw_pts.append((proj_pt, depth, best_kind * 16 + k))

    if not raw_pts:
        # 数値境界のフォールバック（SAT で交差確定済）
        pt = 0.5 * (pa + pb)
        return [Contact(i_a, i_b, pt, best_axis, best_overlap, feature_id=best_kind)]

    reduced = _reduce_manifold(raw_pts, max_pts=4)
    n_out = -ref_n if flip_normal else ref_n
    return [Contact(i_a, i_b, pt, n_out.copy(), depth, feature_id=fid) for pt, depth, fid in reduced]


# ------------------------------------------------------------ 汎用ディスパッチ
def _swap_contacts(contacts: list[Contact]) -> list[Contact]:
    return [
        Contact(c.b_idx, c.a_idx, c.point, -c.normal, c.depth, c.feature_id)
        for c in contacts
    ]


def collide(
    i_a: int, sa: Shape, pa: np.ndarray, qa: np.ndarray,
    i_b: int, sb: Shape, pb: np.ndarray, qb: np.ndarray,
) -> list[Contact]:
    """任意の形状ペア (sa, sb) に対する接触リストを返す。normal は A -> B 向き。"""
    ka, kb = sa.kind, sb.kind

    # 静的平面・地形・メッシュ同士は無視
    if ka in ("plane", "heightfield", "mesh") and kb in ("plane", "heightfield", "mesh"):
        return []

    if ka == "sphere":
        if kb == "sphere":
            return _sphere_sphere(i_a, sa, pa, i_b, sb, pb)
        if kb == "box":
            return _sphere_box(i_a, sa, pa, i_b, sb, pb, qb)
        if kb == "plane":
            return _sphere_plane(i_a, sa, pa, i_b, sb)
        if kb == "heightfield":
            return _sphere_heightfield(i_a, sa, pa, i_b, sb)
        if kb == "mesh":
            return _sphere_mesh(i_a, sa, pa, i_b, sb, pb, qb)
        if kb == "capsule":
            return _swap_contacts(_capsule_sphere(i_b, sb, pb, qb, i_a, sa, pa))

    elif ka == "box":
        if kb == "sphere":
            return _swap_contacts(_sphere_box(i_b, sb, pb, i_a, sa, pa, qa))
        if kb == "box":
            return _box_box(i_a, sa, pa, qa, i_b, sb, pb, qb)
        if kb == "plane":
            return _box_plane(i_a, sa, pa, qa, i_b, sb)
        if kb == "heightfield":
            return _box_heightfield(i_a, sa, pa, qa, i_b, sb)
        if kb == "mesh":
            return _box_mesh(i_a, sa, pa, qa, i_b, sb, pb, qb)
        if kb == "capsule":
            return _swap_contacts(_capsule_box(i_b, sb, pb, qb, i_a, sa, pa, qa))

    elif ka == "capsule":
        if kb == "sphere":
            return _capsule_sphere(i_a, sa, pa, qa, i_b, sb, pb)
        if kb == "box":
            return _capsule_box(i_a, sa, pa, qa, i_b, sb, pb, qb)
        if kb == "plane":
            return _capsule_plane(i_a, sa, pa, qa, i_b, sb)
        if kb == "heightfield":
            return _capsule_heightfield(i_a, sa, pa, qa, i_b, sb)
        if kb == "mesh":
            return _capsule_mesh(i_a, sa, pa, qa, i_b, sb, pb, qb)
        if kb == "capsule":
            return _capsule_capsule(i_a, sa, pa, qa, i_b, sb, pb, qb)

    elif ka in ("plane", "heightfield", "mesh"):
        return _swap_contacts(collide(i_b, sb, pb, qb, i_a, sa, pa, qa))

    raise ValueError(f"未対応の形状ペアです: {ka!r} - {kb!r}")
