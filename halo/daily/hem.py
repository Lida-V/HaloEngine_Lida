# Copyright (c) 2026 Lida
"""座る・立つ間の裾と手の見え方。決めた向きから光線を当て、座面が布を抜けて見える画素と、下ばきが見える画素を数える。

描画を使わないので、画面のない端末でも同じ数になる。抜けは「座面の面の奥、板から出る前に布がある」画素とする。
裾の切れ目から見える座面や、椅子の脚の向こうに垂れた布は数えない。
"""
import numpy as np

from ..core import worn
from ..core.geom import Tree
from ..move import audit
from ..move.tools import *
from . import check

NEAR = .060            # 座面の面から、板の中の布を探す深さ m
VIEWS = {              # 向き 度（0 が後ろ、90 が人物の左）、仰角 度、見る範囲の高さ m
    "横": (90, 6, .80), "右横": (-90, 6, .80), "斜め後ろ": (45, 8, .80), "右斜め後ろ": (-45, 8, .80), "低い後ろ": (0, 0, .70),
}
N = 150                # 1辺の光線の数。範囲 .8 m で1画素 約5 mm


def cloths(stage):
    """座面に載る布の部品名"""
    return list(worn.covers(stage.base, "skirt"))


def shorts(stage):
    n = worn.under(stage.base)
    return [n] if n else []


def rays(center, front, view, up=0.):
    """平行な光線 (原点 (N,N,3), 向き)。front: 人物の前（世界の水平の単位ベクトル）"""
    turn_, tip, size = VIEWS[view]
    back = -np.array([front[0], front[1], 0.])
    a, e = np.radians(turn_), np.radians(tip)
    side = np.array([-back[1], back[0], 0.])
    # 「左」は、後ろから見て右ではなく、人物の左手の側
    d = (back*np.cos(a)-side*np.sin(a))*np.cos(e)+Z*np.sin(e)
    x = unit(np.cross(Z, d))
    y = np.cross(d, x)
    g = (np.arange(N)+.5)/N-.5
    u, v = np.meshgrid(g*size, -g*size)
    O = center+d*3.+u[..., None]*x+v[..., None]*y
    return O, -d, size/N


def seat_mesh(s):
    from . import route
    parts, key = route.meshes(s), s.q["椅子"]["物"]
    V, T, n = [], [], 0
    for o in s.world.objects:
        if o["key"] != key:
            continue
        for name, a, b in o["spans"]:
            q = parts[name]
            t = q.T[((q.T >= a) & (q.T < b)).all(1)]-a
            V.append(q.V[a:b])
            T.append(t+n)
            n += b-a
    return np.concatenate(V), np.concatenate(T)


def look(s, p, frames=None, views=VIEWS, keep=False):
    """{向き: {コマ: (抜けた座面 cm², 下ばき cm²)}}。keep は色分けの絵も返す"""
    rig, r = s.rig, s.steps
    w = check.report(p)["座面の効き"]
    if frames is None:
        a, b = [(q["時"][0], q["時"][2]) for q in r.m["段"] if q["種"] in ("座る",)][0]
        e = [q["時"][2] for q in r.m["段"] if q["種"] == "立つ"]
        frames = range(round(a*p.fps), min(p.F, round((e[-1] if e else b)*p.fps)+1))
    if getattr(s, "_hem_sf", None) is None:
        s._hem_sf = [audit.Surface(q, rig, s.scale) for q in s.base.parts.values() if q.W and len(q.T) and any(m.visible for m in q.mats) and q.name not in ("影の代理", "鼻の印", "Mouth.ProfileInk")]
    sf = s._hem_sf
    hem, inner = set(cloths(s)), set(shorts(s))
    SV, ST = seat_mesh(s)
    kind = np.concatenate([np.full(len(q.tri), 1 if q.part.name in hem else 2 if q.part.name in inner else 0) for q in sf]+[np.full(len(ST), 3)])
    out = {v: {} for v in views}
    pics = {v: {} for v in views}
    x = np.radians(r.seat["向き"])
    front = np.array([np.sin(x), -np.cos(x), 0.])           # 骨格軸 (前 +X・左 +Y) → 世界
    for f, (M, keys) in check.frames(s, p, frames):
        vs = [q.vertices(M, keys) for q in sf]
        at, tri = 0, []
        for q, v in zip(sf, vs):
            tri.append(q.tri+at)
            at += len(v)
        V = np.concatenate(vs+[SV])
        T = np.concatenate(tri+[ST+at])
        tree = Tree(V, T)
        hip = np.array([*np.asarray(r.seat["腰"][:2]), r.seat["上"]])
        from .route import world
        c = world(hip)+[0, 0, p.root[f, 2, 3]+.0]
        for name in views:
            O, d, px = rays(c, front, name)
            t, i = tree.ray(O, d)
            k = np.where(i >= 0, kind[i], -1)
            seat = k == 3
            poke = np.zeros_like(seat)
            if seat.any():
                # 座面へ入った光線が、座面を出る前に布に当たる ＝ 布が座面の板の中にある
                t2, i2 = tree.ray(O[seat]+d*(t[seat][:, None]+1e-4), d, NEAR)
                poke[seat] = (i2 >= 0) & (kind[i2] == 1)
            area = px*px*1e4
            out[name][f] = float(poke.sum()*area), float((k == 2).sum()*area)
            if keep:
                im = np.full((*k.shape, 3), 255, np.uint8)
                for c_, col in ((0, (225, 205, 195)), (1, (205, 180, 215)), (2, (30, 40, 120)), (3, (190, 120, 80))):
                    im[k == c_] = col
                n = tree.normal(np.maximum(i, 0).ravel()).reshape(*i.shape, 3)
                im = (im*(.55+.45*np.abs(n@d))[..., None]).astype(np.uint8)
                im[k < 0] = 255
                im[poke] = (255, 0, 0)
                pics[name][f] = im
    return (out, pics) if keep else out


def sunk(s, p, frames):
    """裾と裾の飾りが、床の下と椅子の中へ入った最大の深さ mm とコマ・部品。床の下は図に写らないので数で見る"""
    from . import cloth
    boxes = [(q[3], q[4]) for q in check.solids(s) if q[0] == s.q["椅子"]["物"]]
    out = dict(床=(0., None, None), 椅子=(0., None, None))
    for f, (M, keys) in check.frames(s, p, frames):
        for row in cloth._tail(s):
            sf = row["sf"]
            on = ~sf.unbound if row["三角"] is not None else np.isin(np.arange(len(sf.part.V)), row["付き"][0])
            v = sf.vertices(M, keys)[on]
            deep = dict(床=p.root[f, 2, 3]-v[:, 2].min(), 椅子=max(np.minimum(v-a, b-v).min(1).max() for a, b in boxes))
            for k, d in deep.items():
                if d*1000 > out[k][0]:
                    out[k] = (round(float(d*1000), 1), int(f), sf.part.name)
    return {k: dict(深さmm=a, コマ=b, 部品=c) for k, (a, b, c) in out.items()}


def brief(out):
    return {v: dict(抜けcm2=round(max(a for a, _ in x.values()), 2), 抜けのコマ=int(max(x, key=lambda f: x[f][0])), 下ばきcm2=round(max(b for _, b in x.values()), 2), 下ばきのコマ=int(max(x, key=lambda f: x[f][1]))) for v, x in out.items()}


def through(s, p, frames, side, size=.24, step=.004, deep=.05):
    """手がスカートの布を通り抜けた所の広さ cm²。{コマ: 広さ}
    手のまわり8方向から平行な光線を当て、布のすぐ奥（deep m 以内）に手がある画素を数え、いちばん広い向きの値を返す。
    手が全部布の後ろにある向きは、ただの遮りなので数えない"""
    rig, k = s.rig, s.scale
    own = {rig.i["Hand."+side]}
    for j, up in enumerate(rig.p):                         # 親は子より前に並ぶ
        if up in own:
            own.add(j)
    rows = []
    for q in s.base.parts.values():
        if q.W and len(q.T) and any(m.visible for m in q.mats):
            sf = audit.Surface(q, rig, k)
            hand = np.asarray(sf.weights[:, sorted(own)].sum(1)).ravel() > .5
            is_hem = q.name in cloths(s)
            tri = sf.tri if is_hem else sf.tri[hand[sf.tri].all(1)]
            if len(tri):
                rows.append((sf, tri, is_hem))
    F, hem_, at = [], [], 0
    for sf, tri, is_hem in rows:
        F.append(tri+at)
        hem_.append(np.full(len(tri), is_hem))
        at += len(sf.part.V)
    F, hem_ = np.concatenate(F).astype(np.int32), np.concatenate(hem_)
    ids = np.unique(F[~hem_])
    g = np.arange(-size/2, size/2, step)
    u, v = (x.ravel() for x in np.meshgrid(g, g))
    area, out = step*step*1e4, {}
    for f, (M, keys) in check.frames(s, p, frames):
        V = np.concatenate([sf.vertices(M, keys) for sf, *_ in rows]).astype(float)
        tree, c, best = Tree(V, F), V[ids].mean(0), 0.
        for yaw in np.radians(np.arange(0, 360, 45)):
            tip = np.radians(10.)
            d = -np.array([np.cos(yaw)*np.cos(tip), np.sin(yaw)*np.cos(tip), np.sin(tip)])
            x = unit(np.cross(d, Z))
            O = c-2.*d+u[:, None]*x+v[:, None]*np.cross(x, d)
            t, hit = tree.ray(O, np.broadcast_to(d, O.shape))
            seen = (hit >= 0) & ~hem_[np.maximum(hit, 0)]
            if seen.sum()*area <= 4.:
                continue
            live = np.flatnonzero((hit >= 0) & hem_[np.maximum(hit, 0)])
            first, now, n = t[live], t[live].copy(), 0
            for _ in range(4):                             # 表地・裏地・飾り布を続けて抜ける
                if not len(live):
                    break
                t2, h2 = tree.ray(O[live]+d*(now+1e-5)[:, None], np.broadcast_to(d, (len(live), 3)))
                now = now+np.where(h2 >= 0, t2, 9.)+1e-5
                ok = (h2 >= 0) & (now-first < deep)
                cloth_ = hem_[np.maximum(h2, 0)]
                n += int((ok & ~cloth_).sum())
                keep = ok & cloth_
                live, first, now = live[keep], first[keep], now[keep]
            best = max(best, n*area)
        out[f] = round(best, 1)
    return out
