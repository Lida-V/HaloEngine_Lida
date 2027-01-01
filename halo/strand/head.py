# Copyright (c) 2026 Lida
"""頭の外側の面。中心からの向き → 半径の表で持つ。"""
import math
import numpy as np
from scipy.ndimage import gaussian_filter, grey_closing
from ..core.geom import Tree


def direction(az, el): return np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)


def center(base):
    """頭の丸みの中心。目印 head_center が、頭の骨の付け根のように低い所にある人物では、目とあごの間の長さから求め直す（髪は、いちばん広い高さを中心とみなして作るため）"""
    L = base.landmarks; c, e, a = (np.asarray(L[k], float) for k in ("head_center", "eye", "chin")); u = e[2] - a[2]
    if not u > 1e-3 or .45 <= (c[2] - e[2]) / u <= .95: return c
    z = e[2] + .68 * u; V = base.face.V; s = V[(np.abs(V[:, 2] - z) < .08 * u) & (np.abs(V[:, 1]) < .5 * u)][:, 0]; return np.array([s.min() + .46 * np.ptp(s), c[1], z]) if len(s) > 8 else np.array([c[0], c[1], z])


class Head:
    def __init__(s, V, T, center, bottom, far=.3):
        """bottom より上の面だけを頭とみなす。外から当てるので、口の中などの内側の面は入らない"""
        s.C = np.asarray(center, float); tree = Tree(V, T[V[T][:, :, 2].min(1) > bottom]); s.az, s.el = np.linspace(-math.pi, math.pi, 145), np.linspace(-math.pi / 2, math.pi / 2, 109); d = direction(*np.meshgrid(s.az, s.el, indexing="ij")); h, _ = tree.ray(s.C + d * far, -d, far); R = np.where(np.isfinite(h), far - h, 0.); W = 11       # 目や口の穴（約 25 度まで）は、まわりの面でふさぐ
        Q = np.concatenate([R[-1 - 2 * W:-1], R, R[1:1 + 2 * W]]); s.R = np.maximum(R, gaussian_filter(grey_closing(Q, (W, W)), 1.)[2 * W:-2 * W]); s.tree = tree
    @classmethod
    def of(cls, base): return cls(base.face.V, base.face.T, center(base), base.landmarks["chin"][2] - .02)
    def radius(s, D):
        """単位の向き (…,3) → 面までの距離。面のない向きは 0"""
        a = (np.arctan2(D[..., 1], D[..., 0]) + math.pi) / (2 * math.pi) * (len(s.az) - 1); b = (np.arcsin(np.clip(D[..., 2], -1, 1)) + math.pi / 2) / math.pi * (len(s.el) - 1); i, j = np.minimum(a.astype(int), len(s.az) - 2), np.minimum(b.astype(int), len(s.el) - 2); u, v = a - i, b - j; R = s.R; return (R[i, j] * (1 - v) + R[i, j + 1] * v) * (1 - u) + (R[i + 1, j] * (1 - v) + R[i + 1, j + 1] * v) * u
    def depth(s, P):
        """頭の面より内側にある深さ m（外は負）"""
        q = P - s.C; r = np.maximum(np.linalg.norm(q, axis=-1), 1e-9); return s.radius(q / r[..., None]) - r
    def on(s, az, el, off=0.): d = direction(np.asarray(az, float), np.asarray(el, float)); return s.C + d * (s.radius(d) + off)[..., None]
