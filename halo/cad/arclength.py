"""NURBS曲線の弧長とその逆算。距離の単位はm。"""
import math
import numpy as np
from scipy.integrate import quad
from scipy.interpolate import BSpline
from scipy.optimize import brentq
from .nurbs import Curve, basis, cartesian, numeric

EPS = np.finfo(float).eps
SNAP = 1e-13        # 全長に対する、ノットへ丸める距離の比
ABS_ERROR = 1e-10   # 曲線全体で許す積分の推定誤差 [m]
REL_ERROR = 1e-12   # 長い曲線で許す相対誤差


class ArcLength:
    """生成時の曲線の弧長表。後から曲線を変更しても反映しない。"""

    def __init__(self, curve):
        if not isinstance(curve, Curve):
            raise ValueError("NURBS曲線を指定してください")
        h = numeric(curve.h)
        if h.ndim != 2 or h.shape[1] != 4 or np.any(h[:, 3] <= 0):
            raise ValueError("曲線の制御点または重みが不正です")
        k = curve.degree
        knots = basis(curve.knots, k, len(h)).t
        points, = cartesian(h)
        index = np.flatnonzero(np.diff(knots) > 0)
        self._knots = np.r_[knots[index], knots[-1]]
        self._budget = ABS_ERROR/len(index)
        self._spans = [self._local(h[i-k:i+1], points[i-k:i+1], knots[i-k:i+k+2], k)
                       for i in index]
        self._lengths = [self._integrate(span, 1.) for span in self._spans]
        # 各区間を一度ずつ加算し、丸めで落ちた分を次へ持ち越す。
        self._cumulative = np.zeros(len(index)+1)
        total = correction = 0.
        for i, length in enumerate(self._lengths, 1):
            nxt = total + length
            correction += math.fsum((total, length, -nxt))
            total = nxt
            self._cumulative[i] = total + correction
        self.total = float(self._cumulative[-1])
        if not math.isfinite(self.total) or self.total <= 0:
            raise ValueError("曲線の全長が0または有限ではありません")

    @staticmethod
    def _local(h, points, knots, degree):
        """1区間を[0, 1]へ正規化する。静止区間はNone。"""
        origin = points[0]
        # 同一点でも重みの掛け戻しで末尾がずれる。離れた軸の大きな値は混ぜない。
        if np.all(np.abs(points-origin) <= 2*EPS*np.abs(origin)):
            return None
        # 原点と重みの尺度を区間に合わせ、桁落ちを抑える。
        w = h[:, 3:]/np.max(h[:, 3])
        a, b = knots[degree], knots[degree+1]
        with np.errstate(over="ignore", invalid="ignore"):
            t = (knots-a)/(b-a)
        if not np.isfinite(t).all():
            raise ValueError("ノット間隔が極端で弧長を計算できません")
        # この区間の基底だけを使うので、右端でも左側の微分になる。
        return BSpline(t, np.hstack([(points-origin)*w, w]), degree, extrapolate=False)

    def _integrate(self, span, end):
        """区間の始点から正規化位置endまでの長さ。"""
        if span is None or end == 0:
            return 0.

        def speed(s):
            return math.hypot(*cartesian(span(s), span(s, nu=1))[1])

        size = min(1., float(np.ptp(cartesian(span.c)[0], axis=0).max()))
        value, error, *_ = quad(speed, 0., end, epsabs=0.1*self._budget*size,
                                epsrel=0.1*REL_ERROR, limit=200, full_output=1)
        allowed = max(self._budget, REL_ERROR*abs(value))
        # 弦より短い結果は、鋭い速度の山を見落としている。
        p, = cartesian(span(np.array([0., end])))
        chord = math.dist(p[0], p[1])
        if not (math.isfinite(value) and error <= allowed and value >= chord-allowed):
            raise ValueError("弧長の数値積分が収束しません")
        return value

    def distance(self, t):
        """パラメータtまでの弧長。全区間を積分し直さず、途中の区間だけを測る。"""
        t = numeric(t)
        if t.ndim != 0 or not self._knots[0] <= t <= self._knots[-1]:
            raise ValueError("曲線の範囲内の位置 t を指定してください")
        i = int(np.searchsorted(self._knots, t))
        if self._knots[i] == t:
            return float(self._cumulative[i])
        a, b = self._knots[i-1:i+1]
        return float(self._cumulative[i-1]+self._integrate(self._spans[i-1], (float(t)-a)/(b-a)))

    def parameter(self, distance):
        """始点からの距離 [m] に対応するパラメータ。

        両端は定義域の両端、途中の静止区間は最初に到達するノットを返す。
        """
        x = numeric(distance)
        if x.ndim != 0:
            raise ValueError("距離はスカラーで指定してください")
        x = float(x)
        tolerance = SNAP*self.total
        if not -tolerance <= x <= self.total+tolerance:
            raise ValueError("距離は0以上、全長以下で指定してください")
        if x <= tolerance:
            return float(self._knots[0])
        if x >= self.total-tolerance:
            return float(self._knots[-1])
        i = int(np.searchsorted(self._cumulative, x-tolerance))
        if self._cumulative[i] <= x+tolerance:
            return float(self._knots[i])

        i -= 1
        target = x-self._cumulative[i]
        span, length = self._spans[i], self._lengths[i]

        def residual(s):
            return (length if s == 1 else self._integrate(span, s))-target

        s, result = brentq(residual, 0., 1., xtol=1e-20, rtol=4*EPS,
                           maxiter=200, full_output=True, disp=False)
        if not result.converged:
            raise ValueError("弧長の逆算が収束しません")
        a, b = self._knots[i:i+2]
        t = float(min(b, max(a, a+s*(b-a))))
        # 定義域を元へ戻すとき、大きなノット値に小さな差を足すと位置がずれる。
        if abs(residual((t-a)/(b-a))) > max(ABS_ERROR, REL_ERROR*self.total):
            raise ValueError("ノットの精度が足りません。曲線のパラメータ範囲を取り直してください")
        return t
