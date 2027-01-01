# Copyright (c) 2026 Lida
"""羽根1枚。羽軸の線と表の向きから、閉じた四角面の羽根を作る。羽・花びら・葉・飾り布に使える。人物が無くても呼べる。

    P = blade(C, up, w, tip=.6)      → Blade(V 点, Q 四角面, N 向き, a (長さの割合, 横 -1〜1, 表1・裏0))
C 羽軸の点 (n,3)、up 点ごとの表の向き (n,3)、w 幅 m。面は羽枝（軸から先へ流れる細い毛）の向きに並ぶので、裂け目はその線で開く。"""
from collections import namedtuple
import numpy as np
from scipy.interpolate import CubicSpline
from ..core.geom import lin, ss, unit
Blade = namedtuple("Blade", "V Q N a")
COLS = np.array([0, .05, .32, .62, .87, .925, 1.])      # 軸 → 縁。縁の細い帯は、淡い線を塗る所
_memo = {}


def width(u, base=.4, belly=.5, tip=.5):
    """長さの割合 u での幅 0〜1。base 付け根の幅、belly いちばん広い所、tip 0 丸い〜1 とがる"""
    u = np.clip(u, 0, 1); q = np.clip((u - belly) / (1 - belly), 0, 1); return np.where(u < belly, base + (1 - base) * np.sin(np.pi / 2 * np.minimum(u / belly, 1)) ** .8, np.maximum(1 - q ** (3.2 - 1.9 * tip), 0) ** (.50 + .42 * tip))


def mesh(n, splits=()):
    """面の並び（形によらない）→ (点ごとの [羽枝, 側, 列, ずれ], 四角面, 表の点の数)。splits [(側 0/1, 羽枝の番号, 切れ込みの始まる列)]"""
    k = (n, tuple(sorted(splits)))
    if k in _memo: return _memo[k]
    m = len(COLS); R = [(i, 0, 0, 0.) for i in range(n)]; F, get = [], {}; cut = {(s, r): c for s, r, c in k[1] if 0 < r < n - 1}
    for sd in (0, 1):
        for i in range(n):
            for j in range(1, m):
                c = cut.get((sd, i), m)
                if j > c: g = (j - c) / (m - 1 - c); get[sd, i, j, 0] = len(R); R.append((i, sd, j, -g)); get[sd, i, j, 1] = len(R); R.append((i, sd, j, g))
                else: get[sd, i, j, 0] = get[sd, i, j, 1] = len(R); R.append((i, sd, j, 0.))
        for i in range(n - 1):
            for j in range(m - 1): a, b = (i, i + 1) if j == 0 else (get[sd, i, j, 1], get[sd, i + 1, j, 0]); c, d = get[sd, i + 1, j + 1, 0], get[sd, i, j + 1, 1]; F.append((b, c, d, a) if sd == 0 else (d, c, b, a))
    F, R = np.array(F), np.array(R); N = len(R); E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 3]], F[:, [3, 0]]]); _, i, c = np.unique(np.sort(E, 1), axis=0, return_index=True, return_counts=True); B = E[i[c == 1]]
    _memo[k] = R, np.concatenate([F, F[:, ::-1] + N, np.c_[B[:, 1], B[:, 0], B[:, 0] + N, B[:, 1] + N]]), N; return _memo[k]


def blade(C, up, w, th=.0009, cup=.18, tip=.5, base=.4, belly=.5, lean=0., slant=.15, splits=(), gap=.02, ridge=.0006):
    """th 厚み、cup 幅方向の丸み、lean 軸を片側の縁へ寄せる割合、slant 羽枝の傾き、gap 裂け目の開き（長さの割合）、ridge 軸の盛り上がり m"""
    C, up = np.asarray(C, float), np.asarray(up, float); n = len(C); R, Q, _ = mesh(n, splits); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; t = s / s[-1]; f, g = CubicSpline(t, C), CubicSpline(t, up); i, sg, j = R[:, 0].astype(int), np.where(R[:, 1] == 0, 1., -1.), R[:, 2].astype(int); x = COLS[j]; last = i == n - 1
    a = t[i]; end = np.where(last, 1., np.minimum(a + slant * (1 - a) ** .8 * np.minimum(1, 4 * a + .5), .999)); a = np.where(last, 1., a); end = np.where(last, .996, end); u = np.clip(a + (end - a) * x ** 1.15 + R[:, 3] * gap, 0, 1); h = w / 2 * (1 - sg * lean) * np.maximum(width(u, base, belly, tip), np.where(last, .006, .02))
    T = unit(f(np.clip(u, .001, .999), 1)); U = g(u); U = unit(U - (U * T).sum(1, keepdims=True) * T); S = np.cross(U, T) * sg[:, None]; V = f(u) + S * (h * x)[:, None] + U * (ridge * (j == 0) * (1 - u) - cup * h * x ** 2)[:, None]; e = (np.where(j == len(COLS) - 1, .35, 1.) * th / 2)[:, None]
    n_ = unit(U + S * (2 * cup * x * .8)[:, None]); return Blade(np.r_[V + U * e, V - U * e], Q, np.r_[n_, -n_], np.c_[np.r_[u, u], np.r_[sg * x, sg * x], np.r_[np.ones(len(u)), np.zeros(len(u))]])


def paint(a, body, shade, line, tip=None, cover=.3, dark=.55, edge=.8, shaft=.22, fade=.22):
    """羽根の色。cover 上の羽根に隠れる長さの割合。そこから先へ fade の間だけ、落ちる陰（shade）が残る。縁と軸に line の細い線、tip を書くと先へ向かって色が移る"""
    body, shade, line = (np.asarray(x, float) for x in (body, shade, line)); t, x = a[:, :1], np.abs(a[:, 1:2]); k = (1 - ss(cover, cover + fade, t)) * dark; c = body * (1 - k) + shade * k
    if tip is not None: k = ss(max(.45, cover), 1., t) * .85; c = c * (1 - k) + np.asarray(tip, float) * k
    k = np.where(x > .9, edge, np.where(x < .001, shaft * (1 - .5 * t), 0.)); return c * (1 - k) + line * k


def color(c): return np.asarray(lin(c), float) if isinstance(c, str) else np.asarray(c, float)
