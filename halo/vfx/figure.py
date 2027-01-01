# Copyright (c) 2026 Lida
"""VX38 線の形を式で作る。描き上がる紋様（内トロコイド・外トロコイド・バラ曲線・星形）と、渦を巻いて集まる粒。

points = trochoid(7, 3, 5)          大きい円7の内側を、円3が転がる。ペンは中心から5
"spiral": {"center":[0,0,0], "turns":1.5, "end":.03, "ease":1.6}   粒の層に書く。対数螺旋で中心へ吸い込む（end>1 で外へ巻き出す）"""
from math import gcd
import numpy as np


def _done(x, y, radius, plane):
    k = radius/max(np.hypot(x, y).max(), 1e-9)
    p = np.stack([x*k, y*k, 0*x], 1)
    p = p if plane == "floor" else p[:, [0, 2, 1]]
    return np.round(p, 5).tolist()


def trochoid(big=7, small=3, pen=5., radius=1., plane="wall", n=None, outside=False):
    """円の中（outside なら外）を転がる円に付けたペンの跡。big・small は歯の数の整数で、一周で必ず閉じる"""
    if type(big) is not int or type(small) is not int or not 1 <= small <= 60 or not 1 <= big <= 60 or (not outside and small >= big):
        raise ValueError("trochoid：big・small は1〜60の整数。内側を転がすときは small < big")
    loops = small//gcd(big, small)
    n = n or min(480, max(97, 1+36*(big//gcd(big, small))))
    t = np.linspace(0, 2*np.pi*loops, n)
    s = 1 if outside else -1
    a = big+s*small
    return _done(a*np.cos(t)-s*pen*np.cos(a/small*t), a*np.sin(t)-pen*np.sin(a/small*t), radius, plane)


def rose(petals=5, radius=1., plane="wall", n=241):
    """花の形。花びらの数だけ中心を通る"""
    if type(petals) is not int or not 2 <= petals <= 24:
        raise ValueError("rose：petals は2〜24の整数")
    t = np.linspace(0, 2*np.pi, n)
    r = np.abs(np.cos(petals*t/2))
    return _done(r*np.cos(t), r*np.sin(t), radius, plane)


def star(points=5, skip=2, radius=1., plane="wall"):
    """一筆書きの星。skip 個先の角へ線を引く"""
    if type(points) is not int or type(skip) is not int or not 5 <= points <= 24 or not 1 <= skip < points/2 or gcd(points, skip) != 1:
        raise ValueError("star：points は5〜24、skip は points の半分より小さく、互いに割り切れない数")
    a = np.pi/2+2*np.pi*skip*np.arange(points+1)/points
    return _done(np.cos(a), np.sin(a), radius, plane)


def pen(points, seconds, start=0.):
    """線と同じ速さで進むペン先の keys（[秒,x,y,z]）"""
    p = np.asarray(points, float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    t = start+seconds*d/d[-1]
    keep = np.r_[True, np.diff(np.round(t, 5)) > 0]
    return [[round(float(a), 5), *map(float, b)] for a, b in zip(t[keep], p[keep])]


def smooth(p, n):
    """通る点を、折れずにつなぐ（カトマル・ロム。間の広い所と狭い所が混ざっても輪にならない形）"""
    p = np.asarray(p, float)
    if len(p) < 3:
        return p
    shut = np.linalg.norm(p[0]-p[-1]) < 1e-6
    q = np.vstack([p[-2] if shut else 2*p[0]-p[1], p, p[1] if shut else 2*p[-1]-p[-2]])
    t = np.r_[0, np.cumsum(np.maximum(np.linalg.norm(np.diff(q, axis=0), axis=1), 1e-9)**.5)]
    x = np.linspace(t[1], t[-2], n)
    i = np.clip(np.searchsorted(t, x, "right")-1, 1, len(p)-1)
    a, b, c, d = (q[i+k] for k in (-1, 0, 1, 2))
    ta, tb, tc, td = (t[i+k] for k in (-1, 0, 1, 2))
    mix = lambda u, v, tu, tv: ((tv-x)/(tv-tu))[:, None]*u+((x-tu)/(tv-tu))[:, None]*v
    A, B, C = mix(a, b, ta, tb), mix(b, c, tb, tc), mix(c, d, tc, td)
    out = mix(mix(A, B, ta, tc), mix(B, C, tb, td), tb, tc)
    out[0], out[-1] = p[0], p[-1]
    return out


def fractal(rng, x, rough):
    """中点を順にずらした折れ（中点変位法）。大きなうねりに、半分ずつ細かい折れを重ねる。両端は0"""
    keep = .32+.36*rough                                  # 1段細かくなるごとに残るずれ
    out = np.zeros((len(x), 3))
    for k in range(7):
        n = 2**k
        node = np.zeros((2*n+1, 3))
        node[1::2] = rng.normal(size=(n, 3))*keep**k
        out += np.stack([np.interp(x, np.linspace(0, 1, 2*n+1), c) for c in node.T], 1)
    return out


# ---- 渦
SPIRAL = dict(center=[0, 0, 0], axis=[0, 0, 1], turns=1.5, end=.03, ease=1.6)


def check(q, name):
    from . import fields
    fields(q["spiral"], dict(center=3, axis=3, turns=(-12, 12), end=(.001, 50), ease=(.2, 6)), [], name+".spiral")
    if not any((SPIRAL | q["spiral"])["axis"]):
        raise ValueError(f"{name}.spiral.axis はゼロ以外の向き")
    bad = [k for k in ("stream", "follow", "surface", "field", "motion", "skin") if q.get(k)]
    if bad:
        raise ValueError(f"{name}.spiral は {'・'.join(bad)} と一緒に使えません。粒の道が決まっているためです")


def spiral(m, home, u, base=0.):
    """生まれた所 home から、割合 u（0〜1）まで進んだ場所。中心から見た角度と縮み方の比が一定（対数螺旋）。中心は層の場所 base から測る"""
    m = SPIRAL | m
    c, w = np.asarray(m["center"], float)+base, np.asarray(m["axis"], float)
    w = w/np.linalg.norm(w)
    v = home-c
    x = np.clip(u, 0, 1)**m["ease"]
    k, a = (m["end"]**x)[:, None], (2*np.pi*m["turns"]*x)[:, None]
    side = v-(v@w)[:, None]*w
    return c+k*(v-side+side*np.cos(a)+np.cross(w, side)*np.sin(a))
