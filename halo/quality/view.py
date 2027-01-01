# Copyright (c) 2026 Lida
"""検査の図。無地・シルエット・網目の固定した向きと、問題の場所へ寄せた図。部品の座標は骨組みの座標で受ける。"""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ..core import fonts
from ..core.geom import Part, Material, Tree, unit, normals, weld
from ..core.render import Renderer, look_at, perspective, ortho, orbit, save
from .cross import sphere
SKY = dict(top="#c9ced6", horizon="#e6e8ec", clouds=0., stars=0., sun_yaw=-35, sun_pitch=42, sun_color="#ffffff", sun_power=3.2, haze=0.)
LOOK = dict(preset="clay", outline_mm=0., shade_depth=.55, shade_soft=.03, bloom=0., saturation=1.)
VIEWS = (("正面", 0, 0), ("左45度", 45, 0), ("右45度", -45, 0), ("左真横", 90, 0), ("右真横", -90, 0), ("俯瞰30度", 0, 30), ("あおり30度", 0, -30)); BACK = ("背面", 180, 0)
RED, BLUE, BLACK = (.80, .02, .02), (.05, .25, .80), (.012, .012, .015)
def world(V): V = np.asarray(V, float); return np.stack([V[..., 1], -V[..., 0], V[..., 2]], -1)


def font(n):
    try: return fonts.font(n, False)
    except RuntimeError: return ImageFont.load_default()


def label(im, text, h=22, size=13):
    """上に帯を付けて字を書く"""
    a = Image.fromarray(im) if isinstance(im, np.ndarray) else im; o = Image.new("RGB", (a.width, a.height + h), (28, 30, 36)); o.paste(a, (0, h)); d = ImageDraw.Draw(o); f = font(size)
    while text and d.textlength(text, font=f) > a.width - 8: text = text[:-1]
    d.text((4, 2), text, (240, 240, 240), font=f); return np.asarray(o)


def stack(rows):
    """大きさの違う一覧を縦に積む"""
    w = max(r.shape[1] for r in rows); return np.concatenate([np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0)), constant_values=255) for r in rows])


def grid(tiles, cols):
    """大きさのそろった図を並べる"""
    if not tiles: return np.zeros((8, 8, 3), np.uint8)
    h, w = max(t.shape[0] for t in tiles), max(t.shape[1] for t in tiles); n = -(-len(tiles) // cols); o = np.full((n * h, min(cols, len(tiles)) * w, 3), 255, np.uint8)
    for k, t in enumerate(tiles): y, x = k // cols * h, k % cols * w; o[y:y + t.shape[0], x:x + t.shape[1]] = t
    return o


def ribbons(A, B, eye_dir, width, lift):
    """線 A-B を、カメラを向く細い帯にする（世界の座標）"""
    d = unit(np.cross(B - A, eye_dir)) * width / 2; o = eye_dir * lift; V = np.stack([A - d, A + d, B + d, B - d], 1).reshape(-1, 3) + np.repeat(np.broadcast_to(o, A.shape), 4, 0); k = np.arange(len(A))[:, None] * 4; return V, np.concatenate([k + [0, 1, 2], k + [0, 2, 3]])


class Camera:
    def __init__(s, fov=18.):
        s.fov = fov; s.R = Renderer(); s.gray = Material("無地", (.8, .8, .8), "skin", ink=0.); s.flat = {}
    def color(s, c): return s.flat.setdefault(c, Material(str(c), c, "flat", ink=0., shadow=False))
    def draw(s, meshes, view, proj, size, focus, radius, ss=2, keep=False):
        """meshes: [(点（世界）, 三角, 材質, 法線をまとめる番号 or None)]。keep: 前に渡した物をそのまま使う"""
        if not keep: s.R.clear()
        for k, (V, T, m, g) in enumerate([] if keep else meshes):
            if len(T): s.R.add(Part(f"q{k}", V, T, [m], weld=np.arange(len(V)) if g is None else g))
        return s.R.frame(view, proj, SKY, LOOK, size, ss=ss, head=focus, focus=focus, radius=radius)

    def direction(s, tree, p, n):
        """場所 p（世界）を見る向き。面の向き n に近く、さえぎられない方向。見つからなければ n のまま、隠れている印を返す"""
        d = sphere(90); d = np.concatenate([[unit(n)], d]); d = d[np.abs(d[:, 2]) < .95]; h, _ = tree.ray(np.broadcast_to(p + unit(n) * 3e-4, d.shape), d, 5.); f = ~np.isfinite(h) | (h > 4.9); w = d @ unit(n) - .15 * np.abs(d[:, 2]); return (d[np.where(f, w, -9).argmax()], False) if (f & (d @ unit(n) > .1)).any() else (unit(n) if abs(unit(n)[2]) < .95 else unit(n + [.4, -.4, 0]), True)

    def closeup(s, tp, V, w, tree, px=300, alone=False):
        """問題の場所 w の2枚組（左 無地、右 網目）。赤：問題の面・縁"""
        n = w.get("part"); t = tp[n]; T = t.part.T; X = world(V[n]); p = world(w["p"]); fs = w.get("faces"); fs = None if fs is None else np.asarray(fs, int); i = fs if fs is not None and len(fs) else np.linalg.norm(X[T].mean(1) - p, axis=1).argsort()[:6]
        if fs is not None and len(fs): p = X[T[i[np.linalg.norm(X[T[i]].mean(1) - p, axis=1).argmin()]]].mean(0)
        q = X[T[i]]; nn = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]); nn = nn[np.linalg.norm(q.mean(1) - p, axis=1).argsort()[:4]].sum(0); nn = nn if np.linalg.norm(nn) > 1e-14 else p - world(t.V.mean(0)); e = np.median(np.linalg.norm(q[:, 0] - q[:, 1], axis=1)); r = float(np.clip(max(w["size"] * .75, 1.5 * e, .003), .003, .3)); at = w.get("lines")
        if at is not None: nn = X[np.linalg.norm(X - p, axis=1).argmin()] - p + [.3, -.6, .3] * np.array(r)
        d, hid = s.direction(tree, p, nn); d2, h2 = s.direction(tree, p, -nn) if hid else (d, hid)
        if hid and not h2: d, hid = d2, False
        D = .6; eye = p + d * D; view = look_at(eye, p); pr = ortho(2 * r, 1, max(.01, D - (.3 * r if hid else max(3 * r, .05))), D + 1.); ms, wire = [], []; lift = r * .02
        for k in ([n] if alone else V):
            u = tp[k]; Y = world(V[k]); c = Y[u.part.T].mean(1); a = np.abs((c - p) - ((c - p) @ d)[:, None] * d).max(1) < 2.6 * r; f = np.flatnonzero(a)
            if not len(f): continue
            z, inv = np.unique(u.part.T[f], return_inverse=True); ms.append((Y[z], inv.reshape(-1, 3), s.gray, np.unique(u.g[z], return_inverse=True)[1].ravel())); E = u.E[np.isin(u.E, np.unique(u.g[z])).all(1)]; Q = np.zeros((u.n, 3)); Q[u.g] = Y; wire.append((*ribbons(Q[E[:, 0]], Q[E[:, 1]], d, 2 * r / px * (1.3 if k == n else .7), lift * .5), s.color(BLACK if k == n else (.25, .32, .45)), None))
        hot = []
        if fs is not None and len(fs): z, inv = np.unique(T[i], return_inverse=True); hot.append((X[z] + d * lift, inv.reshape(-1, 3), s.color(RED), None)); f2 = inv.reshape(-1, 3)[:, ::-1]; hot.append((X[z] + d * lift, f2, s.color(RED), None))
        if "edges" in w: Q = np.zeros((t.n, 3)); Q[t.g] = X; E = np.asarray(w["edges"]); hot.append((*ribbons(Q[E[:, 0]], Q[E[:, 1]], d, 2 * r / px * 4, lift * 1.5), s.color(RED), None))
        if at is not None: at = [world(x) for x in at]; at = [x - ((x - p) @ d)[:, None] * d for x in at] if hid else at; hot.append((*ribbons(at[0], at[1], d, 2 * r / px * 5, r * (.25 if hid else 1.2)), s.color(RED), None))
        if not hot: a = np.linspace(0, 2 * np.pi, 33); u = unit(np.cross(d, [0, 0, 1.])); v = np.cross(u, d); c = p + (np.cos(a)[:, None] * u + np.sin(a)[:, None] * v) * r * .45; hot.append((*ribbons(c[:-1], c[1:], d, 2 * r / px * 3, r * .5), s.color(RED), None))
        a = s.draw(ms + hot, view, pr, (px, px), p, max(r * 3, .1)); b = s.draw(ms + wire + hot, view, pr, (px, px), p, max(r * 3, .1)); return np.concatenate([a, b], 1), hid, r

    def views(s, tp, V, center, half, cols=VIEWS, size=(300, 400), mode="無地", paint=None, fov=None):
        """固定した向き。mode: 無地・シルエット・網目・差。center・half は骨組みの座標の中心と、縦の半分"""
        fov = fov or s.fov; c = world(center); asp = size[0] / size[1]; dist = half / math.tan(math.radians(fov) / 2) * 1.04; out = []; ms = []
        for n, X in V.items():
            t = tp[n]; Y = world(X)
            if mode == "差" and paint: R, hot = paint.get(n, (np.zeros(len(Y), bool),) * 2); g = np.where(hot[t.part.T].any(1), 2, np.where(R[t.part.T].all(1), 1, 0)); ms += [(Y, t.part.T[g == k], m, t.g) for k, m in ((0, s.gray), (1, s.color(BLUE)), (2, s.color(RED)))]
            else: ms.append((Y, t.part.T, s.color((.03, .03, .04)) if mode == "シルエット" else s.gray, t.g))
        for name, yaw, pitch in cols:
            eye, view = orbit(c, yaw, pitch, dist); q = list(ms)
            if mode == "網目":
                d = unit(eye - c)
                for n, X in V.items(): t = tp[n]; Q = np.zeros((t.n, 3)); Q[t.g] = world(X); m = np.linalg.norm(Q[t.E].mean(1) - c, axis=1) < half * 1.6; q.append((*ribbons(Q[t.E[m, 0]], Q[t.E[m, 1]], d, 2 * half / size[1] * .8, half * .003), s.color(BLACK), None))
            out.append(s.draw(q, view, perspective(fov, asp, max(.03, dist - 3 * half - .5), dist + 6), size, c, half * 1.5, keep=mode != "網目" and len(out) > 0))
        return out


def frames(parts, rig):
    """全身と頭の枠 (中心, 縦の半分)"""
    V = np.concatenate([p.V for p in parts.values()]); lo, hi = V.min(0), V.max(0); out = {"全体": ((lo + hi) / 2, max((hi[2] - lo[2]) / 2 * 1.06, (hi[1] - lo[1]) / 2 / .75 * 1.04, .01))}
    if rig is not None and "Head" in rig.i: h = rig.H[rig.i["Head"]]; top = max(rig.T[rig.i["Head"]][2], h[2] + .05); k = (V[:, 2] > h[2] - .03) & (np.linalg.norm(V[:, :2] - h[:2], axis=1) < 1.2 * (top - h[2])); U = V[k] if k.any() else V; m = (U.min(0) + U.max(0)) / 2; out["頭"] = (m, max((U[:, 2].max() - U[:, 2].min()) / 2 * 1.1, .02))
    return out


def standard_sheet(cam, tp, rig, V=None, title=""):
    """固定7方向＋背面の一覧。全体（無地・シルエット・網目）と頭（無地・網目）"""
    parts = {n: t.part for n, t in tp.items()}; V = V or {n: p.V for n, p in parts.items()}; fr = frames(parts, rig); rows = []
    for k, (c, h) in fr.items():
        for m in ("無地", "シルエット", "網目"):
            size = (300, 400) if k == "全体" else (300, 300); cols = VIEWS + (BACK,); rows.append(grid([label(a, f"{k} {m} {v[0]}") for a, v in zip(cam.views(tp, V, c, h, cols, size, m), cols)], 8))
    return stack(rows)


def pair_sheet(cam, ta, tb, rig, paint=None):
    """前後の比較図。前・後・差（青：直す範囲、赤：範囲の外で変わった所）を同じカメラで"""
    pa, pb = ({n: t.part for n, t in q.items()} for q in (ta, tb)); rows = []
    for k, (c, h) in frames(pa, rig).items():
        size = (300, 400) if k == "全体" else (300, 300)
        for nm, tp, P, m in (("前", ta, pa, "無地"), ("後", tb, pb, "無地"), ("差", ta, pa, "差")): rows.append(grid([label(a, f"{nm} {k} {v[0]}") for a, v in zip(cam.views(tp, {n: p.V for n, p in P.items()}, c, h, VIEWS, size, m, paint), VIEWS)], 7))
    return stack(rows)
