"""有理Bスプライン。位置はm。周期入力は1周を両端固定の形へ変換する。"""
from dataclasses import dataclass
import numpy as np
from scipy.interpolate import BSpline


def numeric(x):
    a = np.asarray(x)
    if a.dtype.kind not in "iuf" or not np.isfinite(a).all():
        raise ValueError("有限の実数が必要です")
    return a.astype(float)


def basis(knots, degree, count):
    k = numeric(knots)
    if type(degree) is not int or not 1 <= degree < count or degree > 25:
        raise ValueError("次数は1〜25、制御点数未満です")
    if k.shape != (count + degree + 1,) or np.any(np.diff(k) < 0):
        raise ValueError("ノット数または順序が不正です")
    _, mult = np.unique(k, return_counts=True)
    if len(mult) < 2 or mult[0] != degree+1 or mult[-1] != degree+1 or np.any(mult[1:-1] > degree):
        raise ValueError("開いたノット列の重複度が不正です")
    return BSpline(k, np.eye(count), degree, extrapolate=False)


def period(h, knots, degree, axis=0):
    """周期の前後をつないで両端へノットを挿入。一周分の同次制御点とノットを返す。"""
    t = numeric(knots)
    p = np.moveaxis(h,axis,0)
    n = len(p)
    k = degree
    if type(k) is not int or not 1<=k<min(26,n) or t.shape!=(n+1,) or np.any(np.diff(t)<=0):
        raise ValueError("周期入力は重複しない制御点列と、その点数+1個の昇順ノットです")
    span = t[-1]-t[0]
    ext = np.r_[t[-k-1:-1]-span,t,t[1:k+1]+span]
    spline = BSpline(ext,np.concatenate([p,p[:k]]),k,extrapolate=False)
    both = spline.insert_knot(t[0],k).insert_knot(t[-1],k)
    return np.moveaxis(both.c[k:-k],0,axis),both.t[k:-k]


def homogeneous(points, weights):
    p = numeric(points)
    w = np.ones(p.shape[:-1]) if weights is None else numeric(weights)
    if p.ndim not in (2, 3) or p.shape[-1] != 3 or w.shape != p.shape[:-1] or np.any(w <= 0):
        raise ValueError("各3次元制御点に正の重みを指定してください")
    return np.concatenate([p*w[..., None], w[..., None]], axis=-1)


def cartesian(h, *derivatives):
    w = h[..., 3:]
    if not np.isfinite(h).all() or np.any(w <= 0):
        raise ValueError("評価範囲または同次座標が不正です")
    p = h[..., :3]/w
    return (p, *((d[..., :3] - p*d[..., 3:])/w for d in derivatives))


@dataclass
class Curve:
    h: np.ndarray
    knots: np.ndarray
    degree: int

    def __post_init__(self):
        if self.h.ndim != 2 or self.h.shape[-1] != 4:
            raise ValueError("曲線には制御点の列が必要です")
        self.knots = basis(self.knots, self.degree, len(self.h)).t
        self.spline = BSpline(self.knots, self.h, self.degree, extrapolate=False)

    def evaluate(self, t):
        return cartesian(self.spline(t), self.spline(t, nu=1))

    def edit(self, index, point=None, weight=None):
        if type(index) is not int or not 0 <= index < len(self.h) or (point is None and weight is None):
            raise ValueError("編集する制御点と位置または重みを指定してください")
        p, = cartesian(self.h)
        w = self.h[:, 3].copy()
        if point is not None:
            if numeric(point).shape != (3,):
                raise ValueError("位置は3次元です")
            p[index] = point
        if weight is not None:
            w[index] = weight
        return Curve(homogeneous(p, w), self.knots, self.degree)

    def insert(self, t, split=False):
        if not self.knots[0] < t < self.knots[-1]:
            raise ValueError("内側のノットを指定してください")
        m = int(np.sum(self.knots == t))
        if not split and m >= self.degree:
            raise ValueError("重複度が次数を超えます")
        n = self.degree-m if split else 1
        s = self.spline.insert_knot(t, n) if n else self.spline
        if not split:
            return Curve(s.c, s.t, self.degree)
        i = int(np.searchsorted(s.t, t))
        return (Curve(s.c[:i], np.r_[s.t[:i+self.degree], t], self.degree),
                Curve(s.c[i-1:], np.r_[t, s.t[i:]], self.degree))


@dataclass
class Surface:
    h: np.ndarray
    u: BSpline
    v: BSpline

    @classmethod
    def grid(cls, h, knots_u, knots_v, degree_u, degree_v):
        if h.ndim != 3 or h.shape[-1] != 4:
            raise ValueError("曲面には制御点の格子が必要です")
        return cls(h, basis(knots_u, degree_u, len(h)), basis(knots_v, degree_v, h.shape[1]))

    def evaluate(self, u, v):
        """位置と2方向の偏微分。引数は同じ形にブロードキャストする。"""
        u, v = np.broadcast_arrays(u, v)
        def value(a, b):
            return np.einsum("...i,...j,ijc->...c", self.u(u, nu=a), self.v(v, nu=b), self.h)
        return cartesian(value(0, 0), value(1, 0), value(0, 1))

    def normal(self, u, v):
        _, du, dv = self.evaluate(u, v)
        n = np.cross(du, dv)
        length = np.linalg.norm(n, axis=-1, keepdims=True)
        if np.any(length <= 1e-14) or not np.isfinite(n).all():
            raise ValueError("曲面の特異点で法線を定義できません")
        return n / length

    def insert(self, axis, t, split=False):
        """uかv方向へノットを挿入。splitなら低側・高側の2面を返す。"""
        if not isinstance(axis, str) or axis not in ("u", "v"):
            raise ValueError("方向はuかvです")
        base = getattr(self, axis)
        k, p = base.t, base.k
        x = numeric(t)
        if x.ndim != 0 or not k[0] < x < k[-1]:
            raise ValueError("内側のノットを有限の実数で指定してください")
        t = float(x)
        m = int(np.sum(k == t))
        if not split and m >= p:
            raise ValueError("重複度が次数を超えます")
        n = p-m if split else 1
        dim = 0 if axis == "u" else 1
        # 挿入方向を先頭にして、同次座標(wx, wy, wz, w)のまま処理する。
        s = BSpline(k, np.moveaxis(self.h, dim, 0), p, extrapolate=False)
        if n:
            s = s.insert_knot(t, n)

        def part(c, knots):
            # 制御格子は複製し、入力や分割相手と共有しない。
            new = basis(knots, p, len(c))
            u, v = (new, self.v) if dim == 0 else (self.u, new)
            return type(self)(np.moveaxis(c, 0, dim).copy(), u, v)

        if not split:
            return part(s.c, s.t)
        i = int(np.searchsorted(s.t, t))
        # 境界の制御点列は両側に含める。元のパラメータ値と向きは変えない。
        return (part(s.c[:i], np.r_[s.t[:i+p], t]),
                part(s.c[i-1:], np.r_[t, s.t[i:]]))

    @classmethod
    def extrude(cls, curve, vector):
        q = curve.h.copy()
        q[:, :3] += q[:, 3:] * vector
        return cls.grid(np.stack([curve.h, q], axis=1), curve.knots, [0, 0, 1, 1], curve.degree, 1)

    @classmethod
    def revolve(cls, curve, degrees):
        """Z軸回り。各区間90度以下の有理2次円弧を連結する。"""
        if not 0 < degrees <= 360:
            raise ValueError("回転角は0度より大きく360度以下です")
        count = int(np.ceil(degrees/90))
        angles = np.linspace(0., np.deg2rad(degrees), 2*count+1)
        h = np.repeat(curve.h[:, None], len(angles), axis=1)
        x, y = curve.h[:, 0:1], curve.h[:, 1:2]
        h[..., 0] = x*np.cos(angles) - y*np.sin(angles)
        h[..., 1] = x*np.sin(angles) + y*np.cos(angles)
        h[:, 1::2, 2:] *= np.cos(angles[1])
        if degrees == 360:
            h[:, -1] = h[:, 0]
        knots = np.r_[0., np.repeat(np.linspace(0., 1., count+1), 2), 1.]
        return cls.grid(h, curve.knots, knots, curve.degree, 2)
