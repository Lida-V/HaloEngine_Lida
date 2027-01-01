"""有理Bスプライン曲面のV方向を、近似せずに昇次する。位置はm。"""
from math import comb
import numpy as np
from scipy.interpolate import BSpline

from .nurbs import Surface, basis, numeric


def _bezier_matrix(old, new):
    """old次のBezier制御点列をnew次へ移す係数行列。各行は非負で和が1。"""
    a = np.zeros((new+1, old+1))
    for i in range(new+1):
        for j in range(max(0, i-new+old), min(old, i)+1):
            a[i, j] = comb(old, j)*comb(new-old, i-j)/comb(new, i)
    return a


def _checked(surface):
    """同次制御点を返す。形・重み・基底が不正ならValueError。"""
    if not isinstance(surface, Surface):
        raise ValueError("Surfaceを指定してください")
    h = numeric(surface.h)
    if h.ndim != 3 or h.shape[-1] != 4 or np.any(h[..., 3] <= 0):
        raise ValueError("正の重みを持つ同次制御点の格子が必要です")
    for b, count in ((surface.u, h.shape[0]), (surface.v, h.shape[1])):
        if not isinstance(b, BSpline):
            raise ValueError("UとVにはBSpline基底が必要です")
        basis(b.t, b.k, count)
        if not np.array_equal(b.c, np.eye(count)):
            raise ValueError("基底の係数は単位行列である必要があります")
    return h


def elevate_v(surface, degree):
    """V次数をdegreeへ上げた曲面を返す。形・向き・U基底・V範囲は不変。

    同次数なら入力をそのまま返す。昇次時の内部ノット重複度はdegreeになる。
    degreeは現在のV次数以上25以下のint。不正入力はValueError。
    """
    h = _checked(surface)
    old = surface.v.k
    if type(degree) is not int or not old <= degree <= 25:
        raise ValueError("次数は現在のV次数以上、25以下の整数です")
    if degree == old:
        return surface

    # 同次座標のまま内部ノットを元の次数まで重ね、Bezier区間へ分ける。
    s = BSpline(surface.v.t, np.moveaxis(h, 1, 0), old, extrapolate=False)
    knots, mult = np.unique(s.t, return_counts=True)
    for t, m in zip(knots[1:-1], mult[1:-1]):
        if m < old:
            s = s.insert_knot(t, int(old-m))

    # 隣り合う区間は境界の制御点列を共有する。
    segments = len(knots)-1
    a = _bezier_matrix(old, degree)
    c = np.empty((segments*degree+1, *s.c.shape[1:]))
    for i in range(segments):
        part = s.c[i*old:(i+1)*old+1]
        c[i*degree:(i+1)*degree+1] = np.tensordot(a, part, axes=(1, 0))
    if not np.isfinite(c).all() or np.any(c[..., 3] <= 0):
        raise ValueError("昇次後の同次座標が数値範囲を超えました")

    repeats = np.full(len(knots), degree)
    repeats[[0, -1]] += 1
    v = basis(np.repeat(knots, repeats), degree, len(c))
    return Surface(np.moveaxis(c, 0, 1).copy(), surface.u, v)
