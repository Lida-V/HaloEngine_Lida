# Copyright (c) 2026 Lida
"""VX38 粒どうしを1つの塊につなげて、もくもくふくらませる（メタボール）。

"model": {"kind":"blob", "merge":.55, "grow":.2, "shrink":.45}

粒の1つずつを玉とみなし、近づくと首がつながり、小さくなると千切れて消える。width は玉の半径（m）。
色は、生まれてからの割合で colors を左から右へ進む。境の線と陰は、自作の立体と同じ描き方。"""
from types import SimpleNamespace
import numpy as np
from ..core.geom import lin

DEFAULT = dict(merge=.55, grow=.2, shrink=.45, detail=30, rim=.25, light=0., ink=1., ink_color="#3a2c4a", gloss=.1, shade=[.62, .55, .74])
LIMIT = dict(merge=(0, 1), grow=(0, .9), shrink=(0, .95), detail=(12, 48), rim=(0, 2), light=(0, 1), ink=(0, 6), gloss=(0, 2), shade=3, scatter=3)
MOST = 9800                                             # 三角の上限（描く側は1万枚まで）
POOL = 6                                                 # 1コマに描ける塊の数。形は毎コマ作り直す


def get(m, k):
    return m.get(k, DEFAULT[k])


def check(q, path):
    import re
    from . import fields
    m = q["model"]
    fields(m, LIMIT, ["kind", "ink_color"], path+".model")
    if type(get(m, "detail")) is not int:
        raise ValueError(f"{path}.model.detail は整数（12〜48）")
    if not isinstance(get(m, "ink_color"), str) or not re.fullmatch("#[0-9a-fA-F]{6}", get(m, "ink_color")):
        raise ValueError(f"{path}.model.ink_color は #RRGGBB")
    if q.get("count", 80) > 64:
        raise ValueError(f"{path}.count：塊にする玉は64個まで")


def balls(cloud, tick, path):
    """いまある玉の 中心・半径・年齢の割合"""
    m = cloud.q["model"]
    u = (tick-cloud.birth)/cloud.lifetime
    ids = np.flatnonzero((u >= 0) & (u < 1))
    u = u[ids]
    g, s = get(m, "grow"), get(m, "shrink")
    k = np.ones(len(ids))
    if g:
        x = np.clip(u/g, 0, 1)
        k *= 1-(1-x)**3
    if s:
        x = np.clip((1-u)/s, 0, 1)
        k *= x*x*(3-2*x)
    r = cloud.width[ids]*k
    on = r > 1e-3
    return path[-1][ids][on], r[on], u[on]


def surface(P, R, age, merge, detail):
    """玉の集まり → 三角 (m,3,3)・角の向き・角ごとの年齢。格子の升ごとに1点を置く方法で張る"""
    wide = R*(1.12+.75*merge)                              # 玉の影響が届く所。広いほど早くつながる
    level = (1-(R/wide)**2)**2                             # 1つだけのとき、ちょうど半径 R に面が来る高さ
    lo, hi = (P-wide[:, None]).min(0), (P+wide[:, None]).max(0)
    h = max(float((hi-lo).max())/detail, float(R.min())*.12)
    n = np.ceil((hi-lo)/h).astype(int)+3
    lo = lo-h
    F, A = np.zeros(n, np.float32), np.zeros(n, np.float32)
    axes = [lo[a]+h*np.arange(n[a]) for a in range(3)]
    for p, w, k, u in zip(P, wide, level, age):            # 玉の届く升だけを足す
        s = [slice(max(int((p[a]-w-lo[a])/h), 0), int((p[a]+w-lo[a])/h)+2) for a in range(3)]
        x, y, z = (axes[a][s[a]]-p[a] for a in range(3))
        d = np.clip(1-(x[:, None, None]**2+y[None, :, None]**2+z[None, None, :]**2)/w**2, 0, None)**2/k
        F[tuple(s)] += d
        A[tuple(s)] += d*u
    inside = F > 1
    idx = -np.ones(np.array(n)-1, int)
    corner = [np.array([i & 1, i >> 1 & 1, i >> 2 & 1]) for i in range(8)]
    cut = lambda a, o: a[tuple(slice(o[k], n[k]-1+o[k]) for k in range(3))]
    count = sum(cut(inside, o).astype(int) for o in corner)
    cells = np.argwhere((count > 0) & (count < 8))
    if not len(cells):
        return None
    idx[tuple(cells.T)] = np.arange(len(cells))
    total, hits = np.zeros((len(cells), 3)), np.zeros(len(cells))
    for a in range(3):                                     # 升の12本の辺と面が交わる点の平均
        step = np.eye(3, dtype=int)[a]
        for o in corner:
            if o[a]:
                continue
            f0, f1 = F[tuple((cells+o).T)], F[tuple((cells+o+step).T)]
            on = (f0 > 1) != (f1 > 1)
            t = (1-f0[on])/(f1[on]-f0[on])
            total[on] += o+t[:, None]*step
            hits[on] += 1
    V = lo+h*(cells+total/hits[:, None])
    g = np.stack([np.gradient(F, h, axis=a) for a in range(3)], -1)
    near = tuple(np.minimum(np.rint((V-lo)/h).astype(int), np.array(n)-1).T)
    N = -g[near]
    N = N/np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
    old = np.clip((A[near]/np.maximum(F[near], 1e-6)), 0, 1)
    Q = []
    for a in range(3):                                     # 内と外の境をまたぐ辺ごとに、まわりの4升を四角で結ぶ
        step = np.eye(3, dtype=int)[a]
        b, c = np.eye(3, dtype=int)[(a+1) % 3], np.eye(3, dtype=int)[(a+2) % 3]
        s0 = inside[tuple(slice(0, n[k]-step[k]) for k in range(3))]
        s1 = inside[tuple(slice(step[k], n[k]) for k in range(3))]
        e = np.argwhere(s0 != s1)
        e = e[(e @ b > 0) & (e @ c > 0)]
        q = np.stack([idx[tuple((e-d).T)] for d in (b+c, c, 0*b, b)], 1)
        flip = ~s0[tuple(e.T)]
        q[flip] = q[flip][:, ::-1]
        Q.append(q)
    q = np.concatenate(Q)
    f = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    return V[f], N[f], old[f]


def build(cloud, tick, path):
    """描く形。自作の立体（solid.Form）と同じ並び"""
    P, R, u = balls(cloud, tick, path)
    if not len(P):
        return None
    m = cloud.q["model"]
    fine = get(m, "detail")
    while (got := surface(P.astype(float), R.astype(float), u, get(m, "merge"), fine)) is not None and len(got[0]) > MOST:
        fine *= .9*(MOST/len(got[0]))**.5                  # 玉が多いと三角が増えすぎる。1コマに描ける数まで粗くする
    if got is None:
        return None
    V, N, age = got
    ramp = np.array([lin(c) for c in cloud.q["colors"]])
    x = np.linspace(0, 1, len(ramp))
    C = np.stack([np.interp(age, x, c) for c in ramp.T], -1)
    return SimpleNamespace(A=np.concatenate([V, N, C], -1), F=np.zeros(len(V), int), owner=np.zeros(len(V), int))
