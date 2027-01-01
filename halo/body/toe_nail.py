# Copyright (c) 2026 Lida
"""足の爪。指ごとに、指先の上の面へ沿わせた丸みのある板を1枚ずつ載せる（outline.json の foot の nails）。

  {"foot": {"nails": true}}      true はすべて既定。false・省略で付けない
  {"foot": {"nails": {"color": "#f3cfc8", "wide": 0.74, "long": 1.0, "over": 0.3}}}
    color  爪の色 "#rrggbb"（省くと肌を少し赤くした色。手の爪と同じ決め方）
    wide   指の幅に対する爪の幅（既定 .72）      long   爪の長さの倍率（既定 1。親指は幅の約 .95 倍、ほかは約 .8 倍）
    over   指先から出す長さ mm（既定 .3）
爪はつま先の骨だけに付く。つま先の閉じた靴の作品では隠れるので、付けなくてよい"""
import numpy as np
from ..core.geom import Material, Part, Tree, lin

KEYS = {"color", "wide", "long", "over"}
NU, NV = 11, 10


SMALL = (1., .96, .94, .90, .66)      # 指の幅に対する爪の幅の割合（親指を 1 とする）。小指は、指の幅のわりに爪がいちばん小さい


def ramp(x, a, b): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def validate(q):
    if isinstance(q, bool): return q
    if not isinstance(q, dict) or set(q) - KEYS: raise ValueError("foot の nails に書けるのは true・false か、color・wide・long・over です")
    if "color" in q: lin(q["color"])
    for k, lo, hi in (("wide", .4, .95), ("long", .4, 1.6), ("over", 0, 3)):
        v = q.get(k, lo)
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi: raise ValueError(f"foot の nails.{k} は {lo:g}〜{hi:g} です（今 {v}）")
    return q


def apply(b, q, sets=None):
    """爪10枚を1つの部品 Body_ToeNails にする。sets: {側: [指ごとの点の番号（親指から）]}。無ければ、形から指を分ける"""
    from .foot_form import _net, _side, split
    from .nail import _tone
    if not validate(q): return None
    q = {} if q is True else q; p = b.face; skin = next(m for m in p.mats if m.name.startswith("Skin.Body") or m.role == "skin"); base, _ = _tone(p, skin, q, None); Vs, Ts, Cs, Is, W, Ks = [], [], [], [], {"L": [], "R": []}, []; uu, vv = np.meshgrid(np.sin(np.linspace(-1, 1, NU) * np.pi / 2), np.linspace(0, 1, NV) ** .85); G = np.arange(NU * NV).reshape(NV, NU); F = np.stack([G[:-1, :-1], G[1:, :-1], G[1:, 1:], G[:-1, 1:]], -1).reshape(-1, 4)
    for sd, sg in (("L", 1.), ("R", -1.)):
        i = _side(b, p, sd); full, rep, E = _net(p, i); P = p.V[rep].astype(float) * [1, sg, 1]; T = full[p.T[i[p.T].all(1)]]; T = T if sg > 0 else T[:, ::-1]; toes = split(P * 100, E) if sets is None else [(np.unique(full[k]), 0) for k in sets[sd]]
        if not toes or len(toes) != 5: continue
        tree = Tree(P, T); u = np.ptp(P[P[:, 2] < P[:, 2].min() + .03][:, 0]) / .20
        for n, (c, _) in enumerate(toes):
            X = P[c]; tip = X[:, 0].max(); end = X[X[:, 0] > tip - .012 * u]; w = np.ptp(X[(X[:, 0] > tip - .009 * u)][:, 1]); y0 = (end[:, 1].max() + end[:, 1].min()) / 2; half = w * q.get("wide", .72) * SMALL[min(n, 4)] / 2; L = 2 * half * (.98 if n == 0 else .84) * q.get("long", 1.); front = tip - w * .13 + q.get("over", .3) / 1000
            # 先は丸く、根元は少し丸い。面へ上から光線を当てて載せ、両わきと根元は肌へ沈める
            y = y0 + uu * half * (1 - .10 * ramp(vv, .75, 1)); x = front - L * (1 - vv) - np.abs(uu) ** 2.4 * half * (.62 * ramp(vv, .35, 1) - .30 * (1 - ramp(vv, 0, .5))); O = np.stack([x, y, np.full_like(x, P[:, 2].max() + .1)], -1); d, _ = tree.ray(O.reshape(-1, 3), np.array([[0, 0, -1.]])); z = np.where(np.isfinite(d), O[..., 2].ravel() - d, np.nan).reshape(x.shape)
            for k in range(1, NV): z[k] = np.where(np.isfinite(z[k]), np.maximum(z[k], z[k - 1] - np.maximum(x[k] - x[k - 1], 0) * 1.0), z[k - 1] - np.maximum(x[k] - x[k - 1], 0) * .8)
            z[0] = np.where(np.isfinite(z[0]), z[0], np.nanmean(z[0])); mid = z[:, NU // 2][:, None]; skin_z = z; z = .45 * z + .55 * (mid - (np.abs(uu) ** 2.2) * half * .42); rim = np.maximum(ramp(np.abs(uu), .80, 1), 1 - ramp(vv, 0, .16)); z = np.maximum(z, skin_z); z = z + u * (.00042 * (1 - rim) + .00008 * rim); top = np.stack([x, y, z], -1).reshape(-1, 3); low = top - [0, 0, .0013 * u]
            r = np.concatenate([G[0], G[1:, -1], G[-1, -2::-1], G[-2:0:-1, 0]]); m = np.roll(r, -1); K = NU * NV; quad = np.concatenate([F, F[:, ::-1] + K, np.stack([r, m, m + K, r + K], 1)]); at = sum(map(len, Vs)); X2 = np.concatenate([top, low]) * [1, sg, 1]
            nz = np.cross(top[F[0, 1]] - top[F[0, 0]], top[F[0, 2]] - top[F[0, 0]])[2] * sg
            if nz < 0: quad = quad[:, ::-1]
            line = np.maximum(ramp(np.abs(uu), .74, .97), 1 - ramp(vv, .02, .15)) * (1 - .7 * ramp(vv, .7, 1)); C = 1 + (np.array([.72, .52, .50]) - 1) * line[..., None]; Vs.append(X2); Ts.append(quad[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3) + at); Cs += [C.reshape(-1, 3), np.ones((K, 3))]; Is.append(np.tile((ramp(vv, .7, 1) * .5).ravel(), 2)); W[sd].append((at, at + 2 * K)); near = rep[c[np.linalg.norm(X - top.mean(0), axis=1).argsort()[:12]]]; Ks.append((at, at + 2 * K, {k: v[near].mean(0) for k, v in p.keys.items() if np.abs(v[near]).max() > 2e-5}))
    if not Vs: return None
    X = np.concatenate(Vs); m = Material("Body_ToeNails", tuple(base), skin.role, gloss=.3, ink=.6); m.kind, m.vcol = "nail", True
    for k in ("ink_color", "shade", "receive", "rim"):
        if getattr(skin, k, None) is not None: setattr(m, k, getattr(skin, k))
    w = {}
    for sd, spans in W.items(): w[f"Toes.{sd}"] = np.zeros(len(X)); [w[f"Toes.{sd}"].__setitem__(slice(*s), 1.) for s in spans]
    o = Part("Body_ToeNails", X, np.concatenate(Ts), [m], uv=np.zeros((len(X), 2)), col=np.concatenate(Cs), ink=np.concatenate(Is), W=w)
    for a, e, keys in Ks:
        for k, v in keys.items(): o.keys.setdefault(k, np.zeros_like(X))[a:e] = v
    b.parts[o.name] = o; b.roles[o.name] = "nail"; return o
