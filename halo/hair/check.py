# Copyright (c) 2026 Lida
"""髪の検査。壊れている所を見つけるための物で、通っても見た目の合格ではない。
check(base, hair) → {"ok", "見直す所", "すき間", "根元", "突き抜け", "面", "未確認"}"""
import numpy as np
from ..core.geom import Tree, normals, tris, unit
from ..make.hair import hairline
from ..strand.check import crossing, topology
VIEWS = [(y, 0) for y in range(0, 360, 30)] + [(y, 35) for y in range(0, 360, 60)] + [(y, -20) for y in (0, 45, 180, 315)]


def axes(yaw, pitch): y, p = np.radians([yaw, pitch]); n = np.array([np.cos(y) * np.cos(p), -np.sin(y) * np.cos(p), np.sin(p)]); r = np.array([np.sin(y), np.cos(y), 0.]); return r, np.cross(n, r), n


def scene(base, hair):
    """頭・耳・目と髪を1つにした網目 → (点, 三角, 三角の持ち主)。持ち主は 髪の束の番号、肌 -1、瞳 -2、ほか -3"""
    V, T, O, o = [], [], [], 0
    for i, p in enumerate(hair.pieces): V.append(p.V); T.append(p.T + o); O.append(np.full(len(p.T), i)); o += len(p.V)
    skip = getattr(base, "helpers", ())
    for n, p in base.parts.items():
        if n in skip or n.startswith(hair.name) or not any(getattr(m, "visible", True) for m in p.mats): continue
        t = p.T; V.append(p.V); T.append(t + o); O.append(np.full(len(t), -1 if p is base.face or n.startswith("Ear") else -2 if any(k in n for k in ("Iris", "Cornea", "Glint", "Sclera")) else -3)); o += len(p.V)
    return np.concatenate(V), np.concatenate(T), np.concatenate(O)


def gaps(tree, own, hair, views=VIEWS, px=150, size=.34, margin=5.):
    """生え際より内側の肌が見える広さ cm² を、向きごとに"""
    C = hair.C + [0, 0, .01]; g = (np.arange(px) + .5) / px - .5; X, Y = np.meshgrid(g * size, -g * size); out = {}
    for y, p in views:
        r, u, n = axes(y, p); O = (C + X[..., None] * r + Y[..., None] * u + n * 1.).reshape(-1, 3); d, t = tree.ray(O, np.broadcast_to(-n, O.shape), 1.6); h = np.flatnonzero((t >= 0) & (own[np.maximum(t, 0)] == -1)); q = O[h] - n * d[h, None] - hair.C; az = np.arctan2(q[:, 1], q[:, 0]); el = np.arcsin(np.clip(q[:, 2] / np.linalg.norm(q, axis=1), -1, 1)); m = el > hairline(az) + np.radians(margin); out[(y, p)] = float(m.sum() * (size / px * 100) ** 2)
    return out


def roots(tree, own, hair, gap=.0025):
    """根元の切り口が外から見える房 → {束: 見える割合 %}"""
    out = {}
    for i, p in enumerate(hair.pieces):
        if p.root is None or p.kind == "braid": continue
        Q = p.V[p.root]
        if p.kind == "sheet" and np.ptp(Q, axis=0).max() < .02 and Q[:, 2].mean() > hair.C[2] + .05: continue      # 頭頂で1点に集まる根元は、つむじ
        e = hair.C[2]; c = np.array([hair.C[0], 0, 0]); a = Q - c; a[:, 2] = np.where(Q[:, 2] > e, Q[:, 2] - e, 0); d = unit(a); t, f = tree.ray(Q + d * .25, -d, .25 + gap); see = (f >= 0) & (own[np.maximum(f, 0)] == i) | (t > .25 - gap) | (f < 0); v = 100 * see.mean()
        if v > 35: out[p.id] = round(float(v))
    return out


def inside(base, hair, deep=.001):
    """頭と体の中へ入った点 → {束: [点の数, 最大 mm]}。根元の2割は数えない"""
    f = base.face; tb = Tree(f.V, f.T[f.V[f.T][:, :, 2].min(1) < base.landmarks["chin"][2] + .01]); N = normals(f.V, f.T); out = {}
    for p in hair.pieces:
        k = p.t > .25; Q = p.V[k]; d = np.where(Q[:, 2] > base.landmarks["chin"][2] + .01, hair.head.depth(Q), 0); low = np.flatnonzero(Q[:, 2] < base.landmarks["chin"][2] + .01)
        if len(low): r = tb.near(Q[low]); X, t = r[0], r[-1]; n = tb.normal(np.asarray(t, int)); e = ((X - Q[low]) * n).sum(1); d[low] = np.where(np.linalg.norm(X - Q[low], axis=1) < .06, e, 0)
        if (d > deep).any(): out[p.id] = [int((d > deep).sum()), round(float(d.max() * 1000), 1)]
    return out


def mesh(hair, cross=True):
    """面の壊れ → {束: {開いた辺・3枚の辺・つぶれ・向き・自分との交差}}（0 でない物だけ）"""
    out = {}
    for p in hair.pieces:
        r = topology(p.V, p.F); q = dict(開いた辺=r["open"], 三枚の辺=r["nonmanifold"], 向きの食い違い=r["winding"], つぶれ=r["zero"])
        c = p.V[p.T]; q["裏返し"] = int((np.cross(c[:, 0], c[:, 1]) * c[:, 2]).sum() <= 0)
        if cross: q["自分との交差"] = crossing(p.V, p.T)
        if any(q.values()): out[p.id] = {k: v for k, v in q.items() if v}
    return out


def eyes(tree, own, bald, bown, hair, base):
    """斜めの向きで、前髪が瞳をどれだけ隠すか → {向き: 隠れる %}。いちばん隠れる側"""
    e = base.landmarks["eye"]; out = {}
    for y in (0, 30, 45):
        r, u, n = axes(y, 0); w = []
        for sg in (1, -1): g = np.linspace(-.02, .02, 45); X, Y = np.meshgrid(g, g); O = (e * [1, sg, 1] + X[..., None] * r + Y[..., None] * u + n * .5).reshape(-1, 3); D = np.broadcast_to(-n, O.shape); a, b = (o[np.maximum(t, 0)] == -2 for o, t in ((bown, bald.ray(O, D, 1.)[1]), (own, tree.ray(O, D, 1.)[1]))); a.sum() > 20 and w.append(100 * (1 - (a & b).sum() / a.sum()))
        if w: out[y] = round(float(max(w)))
    return out


def check(base, hair, full=True):
    V, T, O = scene(base, hair); tree = Tree(V, T); g = gaps(tree, O, hair) if full else gaps(tree, O, hair, [(0, 0), (45, 0), (-45, 0), (90, 0), (180, 0)]); k = O < 0; bald = Tree(V, T[k]); r, i, m, e = roots(tree, O, hair), inside(base, hair), mesh(hair, full), eyes(tree, O, bald, O[k], hair, base); say = lambda v: f"{v[0]}度" + (f"・{'見下ろし' if v[1] > 0 else '見上げ'}{abs(v[1])}度" if v[1] else "")
    L = [f"{say(v)}：生え際の内側の肌が {a:.1f} cm² 見える" for v, a in sorted(g.items(), key=lambda x: -x[1])[:4] if a > .5] + [f"{n}：根元の切り口が {v}% 見える" for n, v in sorted(r.items(), key=lambda x: -x[1])[:8]] + [f"{n}：頭か体の中へ {v[1]} mm 入っている（{v[0]} 点）" for n, v in sorted(i.items(), key=lambda x: -x[1][1])[:8]] + [f"{n}：面の壊れ {v}" for n, v in m.items()] + [f"{y}度：瞳が {v}% 隠れる" for y, v in e.items() if v > 60]
    return dict(ok=not L, 見直す所=L, すき間={say(v): round(a, 1) for v, a in g.items() if a > .05}, 根元=r, 突き抜け=i, 面=m, 瞳の隠れ=e, 未確認=["見た目", "服・羽・飾りとの重なり", "揺れたときの形"])
