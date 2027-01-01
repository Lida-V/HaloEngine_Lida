# Copyright (c) 2026 Lida
"""地形：近くほど細かい網目。中央は平ら、まわりは起伏、遠くは山。池・道・石段の土地・建物の敷地で高さを直す。"""
from scipy.spatial import Delaunay, cKDTree
from .mesh import *
from ..core.geom import Tree
from .vertical import down
from ..core.coords import mm_to_m
FAR = 1380.                 # 地面の端（m）。霞と山の向こうで、描画の遠い端 1500 m の内側
GREEN = "#7fae5a"           # spec の初期値。草以外の地面で色が書かれていないかを見分ける
TYPE_COLOR = {"grass": GREEN, "stone": "#b9b3a6", "sand": "#e6d2a4", "snow": "#eef3fb"}


class Lake:
    def __init__(s, it, h):
        s.c = np.array(it["at"]); s.R = it["size"] * it["scale"]; s.sx = it["stretch"]; s.turn = it["turn"]; s.wob = it["wobble"]; s.seed = it["seed"]; s.depth = it["depth"]; s.it = it
        s._rot = rotz(s.turn)[:2, :2]; s._lut_a = np.linspace(-np.pi, np.pi, 1025)
        s._lut_r = s.R * (1 + s.wob * .42 * (noise(np.cos(s._lut_a) * 1.1 + 5, np.sin(s._lut_a) * 1.1, s.seed + 31) + .5 * noise(np.cos(s._lut_a) * 2.6, np.sin(s._lut_a) * 2.6 + 9, s.seed + 32)))
        s._lut_r[-1] = s._lut_r[0]
        p = s.ring(1.05, 96); s.level = float(np.percentile(h(p[:, 0], p[:, 1]), 12)) - .16; s.reach = 1 + max(.35, 5. / s.R)
    def _r(s, a):
        aa = (np.asarray(a, float) + np.pi) % (2 * np.pi) - np.pi
        return np.interp(aa, s._lut_a, s._lut_r)
    def q(s, x, y): L = (np.stack([np.asarray(x, float) - s.c[0], np.asarray(y, float) - s.c[1]], -1)) @ s._rot; u, v = L[..., 0] / s.sx, L[..., 1]; return np.hypot(u, v) / s._r(np.arctan2(v, u))
    def ring(s, q, n): a = np.arange(n) * 2 * np.pi / n; r = s._r(a) * q; return np.c_[np.cos(a) * r * s.sx, np.sin(a) * r] @ s._rot.T + s.c
    def apply(s, x, y, h): q = s.q(x, y); bank = s.level + (q - 1) * s.R * np.where(q > 1, .10, .30); bank = np.maximum(bank, s.level - s.depth); w = ss(1.02, s.reach, q); return np.where(q < s.reach, bank * (1 - w) + h * w, h)


class Path:
    def __init__(s, it, h):
        s.w=it["width"]*it["scale"]
        s.kind,s.it=it["kind"],it
        if "points" in it:
            from .routes import sample
            s.P=sample(it["points"],.32,s.w,"path.points")
        else:
            a = np.array(it["at"]); d = np.array([-np.sin(np.radians(it["turn"])), np.cos(np.radians(it["turn"]))]); b = np.array(it["to"]) if "to" in it else a + d * it["length"]; L = max(np.linalg.norm(b - a), .5); d = (b - a) / L; n = max(3, int(L / .45) + 1); t = np.linspace(0, 1, n); s.P = a + (b - a) * t[:, None] + np.array([d[1], -d[0]]) * (np.sin(np.pi * t) * it["curve"])[:, None]
        z=h(s.P[:,0],s.P[:,1])
        from scipy.ndimage import gaussian_filter1d
        s.z = gaussian_filter1d(z, max(2, int(round(8 * .25 / .45))), mode="nearest"); g = np.gradient(s.P, axis=0); s.T = unit(g); s.N = np.c_[s.T[:, 1], -s.T[:, 0]]; s.S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(s.P, axis=0), axis=1))]; s.kd = cKDTree(s.P)
        from .bridges import plan
        plan(s,h,z)
    def near(s, x, y):
        """(中心線からの距離, 中心線の高さ)"""
        Q = np.stack([np.asarray(x, float), np.asarray(y, float)], -1); d, i = s.kd.query(Q); r = Q - s.P[i]; along = (r * s.T[i]).sum(-1); inner = (i > 0) & (i < len(s.P) - 1); side = np.abs((r * s.N[i]).sum(-1)); return np.where(inner, side, np.hypot(side, along)), np.interp(s.S[i] + along, s.S, s.z)
    def apply(s, x, y, h): d, z = s.near(x, y); w = ss(s.w * .5 + .25, s.w * .5 + 2.6, d); return (z - (.035 if s.kind == "stone" else .02) * (d < s.w * .5 + .1)) * (1 - w) + h * w


class Terrace:
    """石段の上の平らな土地"""
    def __init__(s, it, at, turn, h):
        s.at = np.array(at); s.R = rotz(turn)[:2, :2]; k = it["scale"]; s.n, s.r, s.t, s.w = it["steps"], it["rise"] * k, it["tread"] * k, it["width"] * k; s.L = s.n * s.t; s.z0 = float(h(*[np.array([v]) for v in at])[0]); s.top = s.z0 + s.n * s.r; s.D = it["terrace"]; s.W = (it["terrace_width"] or s.D) / 2; s.slope = max(1.2, s.n * s.r * 1.25)
    def loc(s, x, y): return np.stack([np.asarray(x, float) - s.at[0], np.asarray(y, float) - s.at[1]], -1) @ s.R
    def apply(s, x, y, h):
        p = s.loc(x, y); u, v = p[..., 0], p[..., 1]
        if s.D <= 0: ins = (np.abs(u) < s.w / 2 + .3) & (v > -.3) & (v < s.L + .3); return np.where(ins, np.minimum(h, s.z0), h)
        W = max(s.W, s.w / 2 + 1); dx = np.maximum(np.abs(u) - W, 0); dy = np.maximum(np.maximum(s.L - v, v - s.L - s.D), 0); d = np.hypot(dx, dy); w = 1 - ss(0, s.slope, d); front = v < s.L; r = h + (np.maximum(s.top, h * 0 + s.top) - h) * w; cut = (np.abs(u) < s.w / 2 + .22) & front & (v > -.4); return np.where(cut, np.minimum(np.where(v > 0, s.z0 + (v / s.t) * s.r - .32, s.z0), r), r)
    def step(s, x, y): p = s.loc(x, y); u, v = p[..., 0], p[..., 1]; ins = (np.abs(u) < s.w / 2) & (v >= 0) & (v < s.L + .02); return np.where(ins, s.z0 + (np.minimum(np.floor(np.maximum(v, 0) / s.t), s.n - 1) + 1) * s.r, -1e9)


class Pad:
    """建物の敷地"""
    def __init__(s, x, y, r, h): s.x, s.y, s.r = x, y, r; a = np.arange(12) * np.pi / 6; z = h(x + np.cos(a) * r * .8, y + np.sin(a) * r * .8); s.z = float(z.mean()); s.need = np.ptp(z) > .02
    def apply(s, x, y, h): d = np.hypot(x - s.x, y - s.y); w = ss(s.r, s.r * 1.6 + 2, d); return s.z * (1 - w) + h * w if s.need else h


class Cuts:
    """固定の掘削と足跡。深さは元の地面からの差。重なりは深い方を採用する。"""
    def __init__(self, cuts):
        self.shapes = []
        for c in cuts:
            foot = c["type"] == "footprint"
            axes = (.055, .14) if foot else (c["radius"], c["radius"])
            self.shapes.append((np.array([c["x"], c["y"]]), rotz(c.get("turn", 0))[:2, :2],
                                axes, mm_to_m(c["depth_mm"]), foot))

    @staticmethod
    def _sole(y):
        # かかととつま先の間に土踏まずのくびれ。
        return 1 + .22*y - .36*np.exp(-((y+.24)/.23)**2)

    def depth(self, x, y):
        x, y = np.broadcast_arrays(x, y)
        out = np.zeros(x.shape)
        for at, R, (w, h), depth, foot in self.shapes:
            use = (np.abs(x-at[0]) <= h) & (np.abs(y-at[1]) <= h)
            if not use.any(): continue
            u, v = ((np.c_[x[use], y[use]] - at) @ R / (w, h)).T
            if foot: u /= self._sole(v)
            q = np.hypot(u, v)
            out[use] = np.maximum(out[use], depth * (1 - ss(.74 if foot else .48, 1., q)))
        return out

    def apply(self, x, y, h):
        return h - self.depth(x, y)

    def samples(self):
        # 掘削部分だけ網目を細かくし、外周の一段は元の地面に合わせる。
        points = []
        for at, R, axes, _, foot in self.shapes:
            points.append(at[None])
            for j, r in enumerate((.24, .48, .58, .67, .74, .81, .88, .94, 1., 1.12, 1.36)):
                n = max(10, round(64*min(r*1.45, 1)))
                # 靴の側面では隣の輪の頂点をそろえて土踏まずの縁を保つ。
                a = (np.arange(n) + (0 if foot else .5*(j % 2))) * (2*np.pi/n)
                u, v = r*np.cos(a), r*np.sin(a)
                if foot: u *= self._sole(v)
                points.append((np.c_[u,v] * axes) @ R.T + at)
        return np.unique(np.concatenate(points), axis=0), .006


class Ground:
    def __init__(s, g):
        s.profile = g.get("profile","default")
        s.cuts = None
        s.deformation = None
        s.g, s.type, s.flat, s.hills, s.seed, s.mods, s.walk = g, g["type"], g["flat"], g["hills"], g["seed"], [], []; s.base = color(TYPE_COLOR[s.type] if s.type != "none" and s.type != "grass" and g["color"].lower() == GREEN else g["color"]); s.tri = None; s.rim = max(g["size"] * 1.5, 230.)
    def natural(s, x, y):
        x, y = np.asarray(x, float), np.asarray(y, float); r = np.hypot(x, y); q = s.seed * 7 + 11
        if s.type == "none": return np.zeros(np.broadcast(x, y).shape)
        f = ss(s.flat, s.flat * 2.2 + 14, r); n = fbm(x / 74, y / 74, q, 3); h = s.hills * f * (.18 + n * 1.25 + .16 * noise(x / 15, y / 15, q + 9)) * (1 + .7 * ss(60, 260, r)); m = ss(s.rim, s.rim + 330, r) * (1 - .85 * ss(980, 1330, r)); a = np.arctan2(y, x); H = 46 + 95 * np.clip(.45 + .8 * noise(np.cos(a) * 1.7 + 3, np.sin(a) * 1.7, q + 3), 0, 1.2); ridge = 1 - np.abs(noise(x / 190, y / 190, q + 4)); ridge = .55 * ridge ** 2 + .30 * (1 - np.abs(noise(x / 82, y / 82, q + 5))) ** 2 + .15 * (1 - np.abs(noise(x / 37, y / 37, q + 6))); return h + m * H * (ridge * 1.25 - .10) * (.7 if s.type == "sand" else 1.)
    def __call__(s, x, y):
        h = s.natural(x, y)
        if s.profile!="default":
            from .landform import terrain
            h=terrain(s,np.asarray(x,float),np.asarray(y,float),h)
        for brush in getattr(s,"brushes",()):h=brush.apply(x,y,h)
        if (getattr(s,"river",None) is not None or getattr(s,"crossing",False)) and s.mods:
            from .landform import bank as bank_distance
            d=bank_distance(s,x,y)
            bank=ss(.4,1.24,d)
            for m in s.mods:
                candidate=m.apply(x,y,h)
                # 桁が岸に乗る位置では道の高さまで整地し、床板との段差を防ぐ。
                weight=ss(.4,.72,d) if isinstance(m,Path) and m.spans else bank
                h=h+weight*(candidate-h) if isinstance(m,(Path,Pad)) else candidate
        else:
            for m in s.mods: h = m.apply(x, y, h)
        return h
    def mesh(s):
        """網目を作る。以後 height() は網目そのものの高さを返す"""
        P = [np.zeros((1, 2))]; r = .5; rng = np.random.default_rng(3); k = 0
        while r < FAR: d = max(.42, r * (.021 + .027 * ss(30., 220., r))); n = max(6, int(2 * np.pi * r / d)); a = (np.arange(n) + .5 * (k % 2)) * 2 * np.pi / n; P.append(np.c_[np.cos(a), np.sin(a)] * r + rng.normal(0, d * .05, (n, 2))); r += d * .87; k += 1
        P = np.concatenate(P); X = []
        # 同じ格子の筆跡をまとめ、遠景の粗い網目だけを置き換える。
        detail={}
        for brush in getattr(s,"brushes",()):
            q,d=brush.detail()
            detail.setdefault(d,[]).append(q)
        for d in sorted(detail,reverse=True):
            X.append((np.unique(np.vstack(detail[d]),axis=0),min(.12,d)))
        if getattr(s,"river",None) is not None:
            X.append((s.river.mesh_points(),.17))
        elif s.profile in ("stream","coast","kibune"):
            from .landform import channel,coast,valley_axis
            u,v=np.meshgrid(np.arange(-15.,15.,.15),np.arange(-3.,3.,.12))
            xy=(channel(u,s.seed)[0]+v,u) if s.profile=="stream" else (u,coast(u,s.seed)+v)
            if s.profile=="kibune":
                # 奥の尾根の折れ線を避け、山肌を約1m間隔で補う。
                a,b=np.meshgrid(np.arange(-55,56,1.17),np.arange(-30,107,1.25))
                bank=abs(a)>7
                q=np.c_[a[bank],b[bank]]+rng.uniform(-.37,.37,(bank.sum(),2))
                X.append((q,1.05))
                # 沢の上流。蛇行に沿って河床と両岸の境を保つ。
                u,v=np.meshgrid(np.arange(34.18,94.,.32),np.arange(-6.,6.01,.32))
                X.append((np.c_[(valley_axis(u)+v).ravel(),u.ravel()],.28))
                u,v=np.meshgrid(np.arange(-17.,34.,.14),np.arange(-5.,5.,.12))
                xy=(valley_axis(u)+v,u)
            X.append((np.column_stack([a.ravel() for a in xy]),.13))
        for m in s.mods:   # 岸・道の縁・土地の縁に点を足す
            if isinstance(m, Cuts):
                X.append(m.samples())
                continue
            if isinstance(m, Lake): n = int(np.clip(2 * np.pi * m.R * max(1, m.sx) / .35, 60, 700)); X += [(m.ring(q, n), 2 * m.R * max(m.sx, 1) * np.pi / n) for q in (.93, .97, 1., 1.03, 1.08, 1.16)]
            elif isinstance(m, Path): i = np.arange(0, len(m.P), 2 if m.w < 4 else 3); X += [(m.P[i] + m.N[i] * o, .30) for e in (m.w / 2, m.w / 2 + .14, m.w / 2 + 1.) for o in (-e, e)] + [(m.P[i], .3)]
            elif isinstance(m, Terrace):
                u = np.arange(-m.w / 2 - .6, m.w / 2 + .61, .3); v = np.arange(-.6, m.L + .61, .3); G = np.stack(np.meshgrid(u, v), -1).reshape(-1, 2); X.append((G @ m.R.T + m.at, .2))
                if m.D > 0: W = max(m.W, m.w / 2 + 1); q = np.arange(-W - m.slope, W + m.slope, .6); p = np.arange(m.L - m.slope, m.L + m.D + m.slope, .6); G = np.stack(np.meshgrid(q, p), -1).reshape(-1, 2); X.append((G @ m.R.T + m.at, .45))
            elif isinstance(m, Pad) and m.need: a = np.arange(40) * np.pi / 20; X += [(np.c_[m.x + np.cos(a) * m.r * f, m.y + np.sin(a) * m.r * f], .5) for f in (1., 1.3, 1.6)]
        for Q, d in X: far = cKDTree(Q).query(P, distance_upper_bound=d * .7)[0]; P = np.r_[P[np.isinf(far)], Q]
        P = P[cKDTree(P).query(P, k=2)[0][:, 1] > 1e-4] if len(X) else P; P = P[np.hypot(*P.T) < FAR + 20]; T = Delaunay(P).simplices; a = P[T]; ar = (a[:, 1, 0] - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1]) - (a[:, 1, 1] - a[:, 0, 1]) * (a[:, 2, 0] - a[:, 0, 0])
        # 靴底の縁には従来のしきい値より小さい三角形もある。消すと穴が開く。
        T = np.where(ar[:, None] < 0, T[:, ::-1], T)[np.abs(ar) > (1e-9 if s.cuts else 1e-5)]
        V = np.c_[P, s(P[:, 0], P[:, 1])]; s.tri = Tree(V, T); return V, T
    def original_surface(s, x, y):
        """固定の掘削や道を含む、歩行前の地面。"""
        x, y = np.asarray(x, float), np.asarray(y, float)
        if x.shape != y.shape:
            x,y = np.broadcast_arrays(x,y)
        if s.tri is None: return s(x, y)
        d, _ = down(s.tri,x,y)
        z = 1000. - d
        bad = ~np.isfinite(z)
        if bad.any(): z[bad] = s(x.ravel()[bad], y.ravel()[bad])
        return z.reshape(x.shape)
    def surface(s, x, y):
        if s.deformation is not None and s.deformation.active and hasattr(s.deformation,"surface"):
            return s.deformation.surface(x,y)
        z = s.original_surface(x, y)
        if s.deformation is not None and s.deformation.active:
            z -= s.deformation.offset(x, y)
        return z
    def height(s, x, y):
        """立てる高さ（地面・石段・敷石のうち高い方）"""
        return s.walk_height(x,y,s.surface(x,y))
    def walk_height(s,x,y,z):
        for f in s.walk: z = np.maximum(z, f(np.asarray(x, float), np.asarray(y, float)))
        return z
    def slope(s, x, y, d=.6): return np.hypot(s(x + d, y) - s(x - d, y), s(x, y + d) - s(x, y - d)) / (2 * d)

    def paint(s, V, N):
        """点の色"""
        x, y, z = V.T; r = np.hypot(x, y); b = s.base; n1, n2 = fbm(x / 21, y / 21, 71, 3), noise(x / 5.5, y / 5.5, 72); C = b * (1 + .16 * n1 + .07 * n2)[:, None]; rock = color("#8c897f")
        if s.type == "grass": w = ss(.05, .5, n1 + .3 * n2)[:, None]; C = C * (1 - .55 * w) + .55 * w * b * [1.28, 1.08, .62]
        if s.type == "stone": w = (ss(s.flat * 1.05, s.flat * 1.5 + 3, r + 2 * n2))[:, None]; C = C * .80 * (1 - w) + w * color("#8aa362") * (1 + .18 * n1)[:, None]
        far = ss(150, 420, r)[:, None]; tone = {"grass": color(getattr(s, "far", "#5f8a5c")), "stone": color(getattr(s, "far", "#6d8a68")), "sand": b * [.95, .88, .80], "snow": b}[s.type]; C = C * (1 - far) + far * tone * (1 + .20 * n1)[:, None]; w = (1 - ss(.70, .86, N[:, 2]))[:, None] * (.85 if s.type != "sand" else .4); C = C * (1 - w) + w * rock * (1 + .15 * n2)[:, None]
        if s.type in ("grass", "stone"): w = (ss(62, 100, z + 14 * n1) * ss(.60, .80, N[:, 2]))[:, None]; C = C * (1 - w) + w * color("#eef3fb")
        for m in s.mods:
            if isinstance(m, Path): d, _ = m.near(x, y); e = m.w / 2 + .10 * noise(x * 1.7, y * 1.7, 5) * (m.kind != "stone"); w = (1 - ss(e - .02, e + .13, d))[:, None]; c = color(m.it["color"]) if "color" in m.it["given"] or m.kind == "dirt" else color("#a79f90" if m.kind == "stone" else "#c4beb2"); C = C * (1 - w) + w * c * (.80 if m.kind == "stone" else 1 + .10 * n2[:, None]); u = ((1 - ss(e + .1, e + .8, d))[:, None]) * (1 - w) * .35; C = C * (1 - u) + u * c
            if isinstance(m, Lake): q = m.q(x, y); w = (1 - ss(1.02, 1 + (m.reach - 1) * .45, q + .02 * n2))[:, None]; c = color("#cdbb93") if s.type != "snow" else color("#cfdbe8"); C = C * (1 - w) + w * c * (.45 + .55 * ss(.80, 1.02, q))[:, None]
        if s.profile in ("stream","coast","kibune"):
            from .landform import paint
            C=paint(s,x,y,C)
        return C
