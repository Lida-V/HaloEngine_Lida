# Copyright (c) 2026 Lida
"""平面（2次元）の計算。"""
import numpy as np


def cross2(a, b):
    """2次元の外積（符号つきの面積の2倍）。a, b は (…,2)。
    NumPy 2.6 の np.cross は3次元だけを受け取る。前の版の2次元の計算と、式も順も同じ。"""
    a, b = np.asarray(a), np.asarray(b)
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
