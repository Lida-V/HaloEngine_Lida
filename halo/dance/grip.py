# Copyright (c) 2026 Lida
"""拳の握り。指の表の角度（tools.CURL["fist"]）のままだと、手の寸法しだいで指先が掌に届かず、拳の中に穴が残る。
指と掌を太さのある棒とみなし、指先が掌に触れ、肉が少しつぶれるまで巻く角度を、人物ごとに1回だけ解く。"""
import numpy as np

from ..move.tools import CURL, deg, mv, slerp, unit, Z

FINGERS = ("Index", "Middle", "Ring", "Little")
MORE = np.array([14., 24., 34.])        # 指の表の角度へ足す割合（付け根・第2・第1関節）
MOST = np.array([97., 122., 92.])       # 人の指の、曲がる上限の目安（度）
LOOSE, TIGHT = -.010, .030              # 触れた所から押し込む量。中指の長さに対する比（ゆるく握る・固く握り込む）
STEPS = np.linspace(.15, .98, 12)       # 手首から指の付け根までの、掌の厚みを測る場所


def _line(rig, f, sd):
    """手首 → 指の付け根"""
    a, b = rig.H[rig.i["Hand."+sd]], rig.H[rig.i[f"{f}1.{sd}"]]
    return a, b


def measure(rig, points, names):
    """肌の点（休止の座標）と、いちばん重い骨の名前から、掌と指の腹の厚みを測って rig に残す。
    素体を読んだ時に1回呼ぶ。呼ばなければ、体型の違う5体の平均の太さを使う"""
    out = {}
    for sd in "LR":
        V = points[names == "Hand."+sd]
        if len(V) < 40:
            continue
        for f in FINGERS:
            a, b = _line(rig, f, sd)
            d = b-a
            u = (V-a)@d/(d@d)
            side = np.linalg.norm((V-a-u[:, None]*d)*[1, 1, 0], axis=1)
            wide = .16*np.linalg.norm(d)
            z = a[2]+u*d[2]-V[:, 2]                     # 骨より掌の側へ、どれだけ出ているか
            thick = np.full(len(STEPS), np.nan)
            for k, s in enumerate(STEPS):
                m = (np.abs(u-s) < .10) & (side < wide)
                if m.sum() >= 3:
                    thick[k] = np.percentile(z[m], 92)
            ok = np.isfinite(thick)
            if ok.sum() < 3:
                continue
            thick = np.interp(STEPS, STEPS[ok], thick[ok])
            n = f"{f}3.{sd}"
            W, h, e = points[names == n], rig.H[rig.i[n]], rig.T[rig.i[n]]
            pad = np.percentile(h[2]+np.clip((W-h)@(e-h)/((e-h)@(e-h)), 0, 1)*(e[2]-h[2])-W[:, 2], 90) if len(W) > 8 else np.nan
            if np.isfinite(pad) and pad > 0:
                out[f, sd] = thick, float(pad)
    rig._palms = out
    rig.__dict__.pop("_fists", None)


def _palm(rig, f, sd):
    got = getattr(rig, "_palms", {}).get((f, sd))
    if got:
        return got
    a, b = _line(rig, f, sd)
    size = sum(np.linalg.norm(rig.T[rig.i[f"{f}{j}.{sd}"]]-rig.H[rig.i[f"{f}{j}.{sd}"]]) for j in (1, 2, 3))
    return np.full(len(STEPS), .15*np.linalg.norm(b-a)), .075*size


def curl(rig, sd="L"):
    """→ {指: (ゆるい拳で足す角度 (3,), 固い拳で足す角度 (3,))}（度）"""
    cache = rig.__dict__.setdefault("_fists", {})
    if sd in cache:
        return cache[sd]
    H = lambda n: rig.H[rig.i[n+"."+sd]]
    T = lambda n: rig.T[rig.i[n+"."+sd]]
    size = sum(np.linalg.norm(T(f"Middle{j}")-H(f"Middle{j}")) for j in (1, 2, 3))
    base = np.array(CURL["fist"], float)

    def gap(f, ang):
        """先の節の腹と掌の、すき間（負なら食い込み）"""
        a, b = _line(rig, f, sd)
        thick, pad = _palm(rig, f, sd)
        M, at = np.eye(3), b
        for j in (1, 2, 3):
            h, e = H(f"{f}{j}"), T(f"{f}{j}")
            M = M@deg(np.cross(unit(e-h), -Z), float(ang[j-1]))
            end = at+M@(e-h)
            if j == 3:
                x = at+(end-at)*np.linspace(.3, 1, 8)[:, None]
                d = b-a
                u = (x-a)@d/(d@d)
                roof = a[2]+u*d[2]-np.interp(u, STEPS, thick)
                return float((roof-x[:, 2]-pad*.92).min())
            at = at+M@(H(f"{f}{j+1}")-h)
    out = {}
    for f in FINGERS:
        row = []
        for deep in (LOOSE, TIGHT):
            lo, hi = -.6, 1.6
            at = lambda u: np.minimum(base+MORE*u, MOST)
            for _ in range(18):
                mid = (lo+hi)/2
                lo, hi = (mid, hi) if gap(f, at(mid)) > -deep*size else (lo, mid)
            row.append(at(hi)-base)
        out[f] = tuple(row)
    out["gap"] = {f: round(gap(f, base+out[f][1])/size, 3) for f in FINGERS}       # 上限まで曲げても届かない指は正
    cache[sd] = out
    return out


def _chain(rig, f, sd, turn):
    """指1本の、節ごとの (始まり, 終わり)。turn(j) は手から見た節の回転"""
    at, out = rig.H[rig.i[f"{f}1.{sd}"]], []
    for j in (1, 2, 3):
        n = rig.i[f"{f}{j}.{sd}"]
        M = turn(j)
        end = at+M@(rig.T[n]-rig.H[n])
        out.append((at, end))
        if j < 3:
            at = at+M@(rig.H[rig.i[f"{f}{j+1}.{sd}"]]-rig.H[n])
    return out


def thumb(rig, sd="L"):
    """固い拳の親指を、曲げた人さし指・中指に触れるまで起こす → [節ごとの、手から見た回転 (3,3)]"""
    from .build import FIST_THUMB, NAIL
    from .pair import bones
    cache = rig.__dict__.setdefault("_fists", {})
    if "thumb"+sd in cache:
        return cache["thumb"+sd]
    frame = lambda d, n: np.stack([unit(d), unit(np.cross(n, d)), unit(np.cross(d, np.cross(n, d)))], 1)
    flip = np.array([1., 1. if sd == "L" else -1., 1.])
    fat = {n: (p, q) for n, _, _, p, q in bones(rig, sd)}
    R = []
    for j, (d, n) in enumerate(FIST_THUMB, 1):
        i = rig.i[f"Thumb{j}.{sd}"]
        rest = (rig.H[rig.i[f"Thumb{j+1}.{sd}"]] if j < 3 else rig.T[i])-rig.H[i]
        R.append(frame(np.array(d)*flip, np.array(n)*flip)@frame(rest, np.array(NAIL)*flip).T)
    walls = []
    for f in ("Index", "Middle"):
        ang = np.array(CURL["fist"], float)+curl(rig, sd)[f][1]

        def turn(j, f=f, ang=ang):
            M = np.eye(3)
            for k in range(1, j+1):
                n = rig.i[f"{f}{k}.{sd}"]
                M = M@deg(np.cross(unit(rig.T[n]-rig.H[n]), -Z), float(ang[k-1]))
            return M
        walls += [(a, b, *fat[f"{f}{j}"]) for j, (a, b) in enumerate(_chain(rig, f, sd, turn), 1)]
    v = np.linspace(0, 1, 9)
    size = np.linalg.norm(rig.T[rig.i[f"Middle3.{sd}"]]-rig.H[rig.i[f"Middle1.{sd}"]])

    def gap(M, last):
        g = 9.
        for j, (a, b) in enumerate(_chain(rig, "Thumb", sd, lambda j: M[j-1]), 1):
            if j < last:
                continue
            p, q = fat[f"Thumb{j}"]
            x, r = a+(b-a)*v[:, None], p+(q-p)*v
            for c, d, e, h in walls:
                y = c+(d-c)*v[:, None]
                g = min(g, (np.linalg.norm(x[:, None]-y[None], axis=-1)-r[:, None]-(e+(h-e)*v)[None]).min())
        return g
    for joint, most in ((2, 55.), (3, 60.)):             # 付け根の次の関節で起こし、先の節も触れるまで倒す
        n = rig.i[f"Thumb{joint}.{sd}"]
        way = R[joint-1]@(rig.T[n]-rig.H[n])
        axis = unit(np.cross(way, Z))
        make = lambda a: [M if j < joint else deg(axis, a)@M for j, M in enumerate(R, 1)]
        steps = np.arange(0., most, 1.5)
        a = next((s for s in steps if gap(make(float(s)), joint) < -.022*size), steps[-1])
        R = make(float(a))
    cache["thumb"+sd] = R
    return R


def face(rig, sd):
    """拳の面（付け根の節の背）の真ん中と、外への向き。手から見た休止の座標"""
    X, N = [], []
    for f in FINGERS:
        h, e = rig.H[rig.i[f"{f}1.{sd}"]], rig.T[rig.i[f"{f}1.{sd}"]]
        M = deg(np.cross(unit(e-h), -Z), float(CURL["fist"][0]+curl(rig, sd)[f][0][0]))
        n = unit(M@(Z-unit(e-h)*(Z@unit(e-h))))
        X.append(h+M@(e-h)*.5+n*_palm(rig, f, sd)[1]*1.1)
        N.append(n)
    return np.mean(X, 0)-rig.H[rig.i["Hand."+sd]], unit(np.mean(N, 0))


def palm(rig, sd, along=.74):
    """掌の真ん中と、外への向き。along: 手首（0）から指の付け根（1）までのどこか"""
    X = []
    for f in ("Middle", "Ring"):
        a, b = _line(rig, f, sd)
        X.append(a+(b-a)*along-Z*np.interp(along, STEPS, _palm(rig, f, sd)[0]))
    return np.mean(X, 0)-rig.H[rig.i["Hand."+sd]], -Z


def apart(rig, G, P, fist="R", hand="L"):
    """掌の真ん中から、反対の手の拳の面までの (F,3)"""
    at = lambda s, v: P[rig.i["Hand."+s]]+mv(G["Hand."+s], np.repeat(v[None], len(P[0]), 0))
    return at(fist, face(rig, fist)[0])-at(hand, palm(rig, hand)[0])


def close(rig, G, sd, fist, clench):
    """拳の指を、触れるまで巻く。fist: 拳の割合 (F,)、clench: 固く握り込む割合 (F,)"""
    if fist.max() < 1e-3:
        return
    for f in FINGERS:
        loose, tight = curl(rig, sd)[f]
        M = None
        for j in range(3):
            n = f"{f}{j+1}.{sd}"
            if n not in rig.i:
                continue
            ax = np.cross(unit(rig.T[rig.i[n]]-rig.H[rig.i[n]]), -Z)
            r = deg(ax, fist*(loose[j]+(tight[j]-loose[j])*clench))
            M = r if M is None else M@r
            G[n] = G[n]@M
    for j, R in enumerate(thumb(rig, sd), 1):
        n = f"Thumb{j}.{sd}"
        if n in G:
            G[n] = slerp(G[n], G["Hand."+sd]@R, np.clip(fist, 0, 1)*(.75+.25*clench))
