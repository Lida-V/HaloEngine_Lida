# Copyright (c) 2026 Lida
"""丸みを囲む輪を、ふくらみの縁に合わせて丸く並べ直す（面の流れ 2 の素体だけ）。形は変えず、点を面の上で動かす。

考え方：胸は、胴に付いた別の丸み（半球）として扱う。縁の輪はふくらみの付け根に、中の輪は同じ中心の円に近い形で置き、上の外の角は腕の付け根へ伸ばし、
下の縁は胸の下の折れ目に重ねる。輪が四角くゆがんでいると、なめらかにしたとき、ふくらみの途中に角や平らな所が出る。
先端に全部の辺を集める作り（球の極）は使わない。1点に10本以上の辺が集まると、光るとき・動くときにしわになるので、先端は 3×3 マスの四角のふたで受ける
"""
import numpy as np
from . import topo
from ..core.geom import Tree, normals, unit
SIZE = (1., .72, .45, .17)      # 輪の大きさ（縁を 1 とする）。最後は、ふたの内側の4点


def match(b):
    """素体に残してある寸法で組み直した体と、今の肌の点の対応。戻り値 (素体, 素体の点ごとの、肌の点の番号)。面を割る前だけ使える"""
    from scipy.spatial import cKDTree
    from . import shape
    from ..core.base import Base
    if not b.info.get("dims"): raise ValueError(f"輪：素体 {b.info['name']} に寸法（dims）の記録がありません。エンジンで作った素体だけに使えます")
    sh = shape.build(shape.dims("standard", **b.info["dims"])); old = Base(b.info["name"]).face
    if "胸" not in topo.BLOCKS[sh.N.kind]: raise ValueError('輪：body.json に "flow": 2 を書いて素体を作り直してください（胸を囲む輪がありません）')
    if len(old.V) != len(b.face.V): raise ValueError("輪：面を割る（split・refine）前に書いてください")
    d, at = cKDTree(old.V.astype(float)).query(sh.V); body = sh.V[:, 2] < b.rig.H[b.rig.i["UpperArm.L"]][2] - .05
    if (d[body] < 1e-4).mean() < .98: raise ValueError("輪：素体の形と、記録された寸法が合いません。python -m halo face <作品> で素体を作り直してください")
    return sh, at


def nodes(N, name):
    """囲みの中の、細かくした後の点（本人の左）と、中心からの (割合, 向き rad)。向きは 0 が体の外側、90度が上"""
    R, C = topo.BLOCKS[N.kind][name]; per = [(0, a) for a in range(3)] + [(a, 3) for a in range(3)] + [(3, a) for a in (3, 2, 1)] + [(a, 0) for a in (3, 2, 1)]; U = {}
    for k in range(len(topo.INSET)):
        for a, e in enumerate(per): U[N.i(topo.inset(R, C, k, *e))] = (SIZE[k], np.radians(225 + 30 * a))
    for (i, j), t in (((1, 1), 225), ((1, 2), 315), ((2, 2), 45), ((2, 1), 135)): U[N.i(topo.inset(R, C, len(topo.INSET) - 1, i, j))] = (SIZE[-1], np.radians(t))
    def mean(L):
        r, t = np.array([U[i] for i in L]).T; xy = np.stack([np.cos(t), np.sin(t)], 1)
        if r.min() >= SIZE[-2] - 1e-9: m = xy.mean(0); return float(r.mean()), float(np.arctan2(m[1], m[0]))
        m = (xy * r[:, None]).mean(0); return float(np.hypot(*m)), float(np.arctan2(m[1], m[0]))
    O = dict(U); O.update({i: mean(e) for e, i in N._edge.items() if e[0] in U and e[1] in U}); O.update({i: mean(c) for c, i in N._cell.items() if all(j in U for j in c)})
    i = np.array(list(O)); return i, np.array([O[k] for k in i])


def fan(tree, c, n, way, deep=.075, wide=125., step=1.25):
    """丸みの中心 c の内側（深さ deep m）の1点から、扇のように光線を出して、向き way（rad の並び。体の外側 0・上 90度）ごとの面の上の線を読む。
    戻り値 (点 (段, 向き, 3), 中心からの道のり (段, 向き))。内側から見るので、横や谷へ回り込んだ面も1回ずつ当たる"""
    n = unit(np.asarray(n, float)); e1 = unit(np.array([0, 1., 0]) - n * n[1]); e2 = np.cross(n, e1); e2 = e2 * np.sign(e2[2]); f = np.radians(np.arange(0, wide + step, step))[:, None, None]; d = np.cos(f) * n + np.sin(f) * (np.cos(way)[:, None] * e1 + np.sin(way)[:, None] * e2); o = c - n * deep; t = tree.ray(np.broadcast_to(o, d.shape).reshape(-1, 3).copy(), d.reshape(-1, 3), .4)[0].reshape(d.shape[:2]); bad = ~np.isfinite(t) | (t > .39); t = np.where(bad, 0, t); hold = np.maximum.accumulate(np.where(bad, 0, np.arange(len(t))[:, None]), 0); t = np.take_along_axis(t, hold, 0); X = o + d * t[..., None]; return X, np.concatenate([np.zeros((1, len(way))), np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=2), 0)])


def rounds(b, inside, center, name="胸", round_=.5, around=120, near=14., mid=1., tail=.55):
    """name の囲みを、丸みの縁に合わせる（本人の左で決めて、右へ写す）。inside(点) は 縁で 1 になる割合、center は丸みの中心の点 m。
    内側から扇状に光線を出して、縁までの面の上の道のりをどの向きでも測る。中心は道のりの偏りが小さくなる所へ寄せ、輪は道のりの割合 SIZE で置く。round_ は縁の輪を円へ寄せる割合、mid は中央の線から空ける幅 cm、tail は縁の輪の上の外側を腕の付け根へ伸ばす割合、around は外側の面をならす回数、near はならす広さ cm。
    戻り値 dict（輪の、中心からの道のりのばらつき % の前と後、中心 cm、縁までの道のり cm）"""
    from .form import slide
    sh, at = match(b); p = b.face; g = p.weld if p.weld is not None else np.arange(len(p.V)); V = p.V.astype(float); I, U = nodes(sh.N, name); arm = sum((w for k, w in p.W.items() if k.startswith(("UpperArm", "Forearm", "Hand"))), np.zeros(len(V))); tree = Tree(V, p.T[arm[p.T].max(1) < .6]); T = np.linspace(-np.pi, np.pi, 73)[:-1]; c = np.asarray(center, float); N0 = normals(V, p.T, g); q = np.exp(-((V - c) ** 2).sum(1) / (2 * .025 ** 2)) * (arm < .5); n = unit((N0 * q[:, None]).sum(0))
    def rim(X, L):      # 向きごとの、縁までの道のり
        over = (X[:, :, 1] < mid / 100) | (inside(X.reshape(-1, 3)).reshape(X.shape[:2]) >= 1); over[0] = False; k = np.where(over.any(0), over.argmax(0), len(X) - 1); r = np.minimum(L[k, np.arange(L.shape[1])], .11)
        for _ in range(6): r = .5 * r + .25 * (np.roll(r, 1) + np.roll(r, -1))
        return r
    for _ in range(8):
        X, L = fan(tree, c, n, T); r = rim(X, L); half = np.array([X[np.searchsorted(L[:, i], r[i] * .5).clip(1, len(X) - 1), i] for i in range(len(T))]); c = tree.near((c + .6 * ((r - r.mean())[:, None] * unit(half - X[0])).mean(0))[None])[0][0]
    X, L = fan(tree, c, n, T); r = rim(X, L); low = X[:, :, 1] < mid / 100; stop = np.where(low.any(0), L[low.argmax(0), np.arange(len(T))], 9.); r = np.minimum(r * (1 - round_) + r.mean() * round_, stop)
    s, t = U.T; Y, M = fan(tree, c, n, t); to = np.angle(np.exp(1j * (t - np.radians(48)))); w = s * np.interp(t, np.r_[T - 2 * np.pi, T, T + 2 * np.pi], np.tile(r, 3)) * (1 + tail * np.exp(-(to / np.radians(32)) ** 2) * np.clip((s - SIZE[2]) / (1 - SIZE[2]), 0, 1) ** 1.5);      # 上の外側は、腕の付け根へ向けて伸ばす
    Q = np.stack([[np.interp(w[i], M[:, i], Y[:, i, k]) for k in range(3)] for i in range(len(t))])
    def spread(P): return [round(float(d.std() / d.mean() * 100), 1) for a in SIZE[:3] for d in [np.linalg.norm(P[np.abs(s - a) < 1e-6] - P[np.abs(s - a) < 1e-6].mean(0), axis=1)]]
    now = V[at[I]]; ids = np.concatenate([g[at[I]], g[at[sh.N.mirror[I]]]]); X = np.concatenate([Q, Q * [1, -1, 1]]); n, k = np.unique(ids, return_index=True); slide(b, times=around, put=(n, X[k]), near=near)
    return dict(前=spread(now), 後=spread(b.face.V[at[I]]), 中心=(c * 100).round(1).tolist(), 縁まで=[round(float(r.min() * 100), 1), round(float(r.max() * 100), 1)])
