# Copyright (c) 2026 Lida
"""計算した布の動きを実物の服へ写し、中に服を着た人物と一緒に描く"""
import copy, subprocess
import numpy as np
from scipy.spatial import cKDTree
from ..core.geom import Material, Part, Tree, lin
from ..core.render import Renderer, orbit, perspective
from ..core.rig import Rig
from ..film import video
from ..move.sway import sway
from .act import FPS, Hands, lbs
from .garment import border, side_of, which
from .mesh import bary, chunks
from .person import Person


def frames(V, T):
    """点ごとの、なめらかな向き（面の回転）の元になる面の枠"""
    a = V[T]; x = a[:, 1] - a[:, 0]; n = np.cross(x, a[:, 2] - a[:, 0]); x /= np.linalg.norm(x, axis=1)[:, None] + 1e-15; n /= np.linalg.norm(n, axis=1)[:, None] + 1e-15; return np.stack([x, np.cross(n, x), n], 2)


class Bind:
    def __init__(s, V, T, P, own=None):
        """own: 使ってよい面（その部品の布の面だけ）。1点を近くの面 k 枚の重みで動かし、折れ目でも裂けないようにする"""
        use = np.arange(len(T)) if own is None else own; c = V[T[use]].mean(1); f0, B, d = bary(V, T[use], P); s.far = d; k = 6; dd, i = cKDTree(c).query(P, k=k); h = np.maximum(.012, d)[:, None]; w = np.exp(-(dd / h / 1.4)**2) + 1e-9; w /= w.sum(1, keepdims=True); s.T = T; s.f = use[i]; s.w = w; F = frames(V, T); s.f0, s.B = use[f0], B; q = np.einsum("ij,ijk->ik", B, V[T[s.f0]]); s.off = np.einsum("nkji,nj->nki", F[s.f], P - q)      # 面ごとの枠で見た、布からのずれ
    def __call__(s, V):
        F = frames(V, s.T); q = np.einsum("ij,ijk->ik", s.B, V[s.T[s.f0]]); return q + np.einsum("nk,nkij,nkj->ni", s.w, F[s.f], s.off)


def split(p, side):
    """三角ごとの所属（0〜3）で点を分ける。分かれ目の点は、両側に1つずつ持つ"""
    k = p.T.ravel() * 4 + np.repeat(side, 3); u, i = np.unique(k, return_inverse=True); v = u // 4; q = copy.copy(p); n = len(p.V)
    for a, x in vars(p).items():
        if isinstance(x, np.ndarray) and x.ndim and len(x) == n and a not in ("T", "mat"): setattr(q, a, x[v].copy())
    q.T = i.reshape(-1, 3).astype(p.T.dtype); q.weld = None if getattr(p, "weld", None) is None or len(np.shape(p.weld)) == 0 else u.astype(int); return q, u % 4


def rigid(X0, X): c0, c = X0.mean(0), X.mean(0); U, _, W = np.linalg.svd((X0 - c0).T @ (X - c)); R = W.T @ np.diag([1, 1, np.sign(np.linalg.det(W.T @ U.T))]) @ U.T; return R, c - R @ c0


def weld_(P):
    """同じ場所の点を1つに数えた番号"""
    return np.unique(np.round(P / 5e-5).astype(np.int64), axis=0, return_inverse=True)[1].ravel()


class Real:
    """実物の服（厚み・フリル・銀の飾り）を、計算した布に付けて動かす。板に載る物は板と、開き口の両側は別々に動く"""
    def __init__(s, d, clothes, o, B, R=True):
        s.R = Renderer() if R else None; s.d = d; s.root = d["root"]; s.B = B; s.P = {}; C_ = d["c"]; side = lambda P: side_of(P, C_.opening["angle"]); LOW = C_.opening["low"]; l0, l1 = min(LOW.values()), max(LOW.values()); s.body = None
        for n in C_.show: p = copy.copy(d["parts"][n]); p.W, p.keys, p.nkeys, p.N, p.Nk = {}, {}, {}, None, None; s.P[n] = p
        S, V, T, off = o["S"], o["V"], o["T"], o["off"]; b = border(d); s.plate = {}; s.bind = {}; s.c = clothes; a = off[C_.plate["part"]]; soft = T[(T < a).all(1)]; V0 = V[:a]; e_ = V0[soft]; big = np.linalg.norm(np.cross(e_[:, 1] - e_[:, 0], e_[:, 2] - e_[:, 0]), axis=1) / 2 > 6e-6; own = {k: (soft[:, 0] >= off[k]) & (soft[:, 0] < off[k] + len(S[k][0])) for k in C_.soft}; c = V0[soft].mean(1); sd, fr = side(c); high = c[:, 2] > l0; sideA, sideB = big & ~(fr & high & (sd > 0) & (sd < .15)), big & ~(fr & high & (sd < 0) & (sd > -.15)); seat = V[a:]; Ft = T[T[:, 0] >= a] - a
        layer = np.zeros(len(soft), int); [layer.__setitem__(v, i) for i, v in enumerate(own.values())]
        for n in C_.show:
            p = s.P[n]; P = np.asarray(p.V, float); l = np.full(len(P), 3); part = ((n in C_.over) & (P[:, 1] > .005)).astype(int)
            if n in C_.plated: m = P[p.T].mean(1); at_ = which(m, b); _, _, dd = bary(seat, Ft, m); at_ = np.where(dd < .02, at_, 3) if n != C_.plate["part"] else at_; p, l = split(p, at_); s.plate[n] = l; P = np.asarray(p.V, float); part = np.zeros(len(P), int)
            if n in C_.cut:
                m = P[p.T].mean(1); q, f = side(m); lab = (f & (q > 0) & (abs(q) < .15) & (m[:, 2] > LOW.get(n, l1))).astype(int); old = l; p2, part = split(p, lab)
                _, i = np.unique(p.T.ravel() * 4 + np.repeat(lab, 3), return_index=True); l = old[p.T.ravel()[i]]
                if n in s.plate: s.plate[n] = l
                p = p2; P = np.asarray(p.V, float)
            s.P[n] = p; p.rest = P; s.bind[n] = []; g3 = l == 3; q, f = side(P); near = f & (P[:, 2] > LOW.get(n, l1) - .002) & (abs(q) < .10); base = own.get(n, np.ones(len(soft), bool))
            if n in C_.cut: part = np.where(q > .02, 1, np.where(q < -.02, 0, part))      # 切り口の下の端の高さでは、三角の分け方でなく、その点がどちら側にあるかで決める
            on = np.full(len(P), -1)      # つながった1つの飾りは、1つの段だけに付ける（段が離れたときに裂けない）
            if n not in own and n not in C_.cut and g3.any(): c = chunks(len(P), weld_(P)[p.T])[weld_(P)]; f0 = Tree(V0, soft).near(P)[1]; M = np.zeros((c.max() + 1, len(own))); np.add.at(M, (c, layer[f0]), 1); on = M.argmax(1)[c]
            for q in np.unique(on):
                m = on == q; use = base if q < 0 else base & (layer == q)
                for g, u in ((g3 & ~near, use), (g3 & near & (part == 0), use & sideA), (g3 & near & (part == 1), use & sideB)):
                    g = g & m
                    if g.any(): s.bind[n].append((np.flatnonzero(g), Bind(V0, soft, P[g], np.flatnonzero(u if u.any() else use))))
        s.main = C_.stiff["parts"][0]; s.under = C_.stiff["under"]
        # 花弁のような硬い飾り：まわり4.5 cm の布の動きに、形を変えずに付いて行く
        sv, fv = side(V0); s.stiff = []; one = own[C_.band]; cloth = np.unique(soft[one]); C0 = V0[cloth]
        for g in (1, -1):
            ks = {n: np.flatnonzero(s.P[n].rest[:, 1] * g > 0) for n in C_.stiff["parts"]}; m = s.P[s.main].rest[ks[s.main]].mean(0); m[2] = s.P[s.main].rest[ks[s.main]][:, 2].max() - .015; i = cloth[(np.linalg.norm(C0 - m, axis=1) < .045) & ((sv[cloth] > 0) if g > 0 else True)]; s.stiff.append((ks, i, V0[i]))

    def world(s, X): return np.asarray(X, float) @ s.root[:3, :3].T + s.root[:3, 3]

    def shapes(s, X, body=None):
        """X: 服ごとの点（布、板3枚）。body: 体の点。渡すと、布の裏地や飾りの点が体へ入った分だけ外へ戻す（板は形を変えない）"""
        M = [rigid(c.V, x) for c, x in zip(s.c[1:], X[1:])]; out = {}
        for n, p in s.P.items():
            q = p.rest.copy()
            if n in s.plate:
                for i, (R, t) in enumerate(M): k = s.plate[n] == i; q[k] = q[k] @ R.T + t
            for g, b in s.bind[n]: q[g] = b(X[0])
            out[n] = q
        for ks, i, R0 in s.stiff:
            R, t_ = rigid(R0, X[0][i])
            q = s.P[s.main].rest[ks[s.main]]; a_ = np.radians(24. if q[:, 1].mean() > 0 else -24.); w0 = np.array([np.cos(a_), np.sin(a_), .15]); w0 /= np.linalg.norm(w0); u = R @ w0; y = q @ R.T + t_; under = np.vstack([out[n] for n in s.under]); under = under[np.linalg.norm(under - y.mean(0), axis=1) < .09]; lift = 0.      # 下の布の表へ出す
            if len(under):
                e = np.linalg.svd(np.eye(3) - np.outer(u, u))[0][:, :2]; L = cKDTree(under @ e).query_ball_point(y @ e, .005); hu = under @ u; hy = y @ u; g_ = [hu[l][abs(hu[l] - h) < .035].max(initial=-9) + .0012 - h for l, h in zip(L, hy) if l]; lift = float(np.clip(np.percentile(g_, 92), 0, .03)) if g_ else 0.
            for n, k in ks.items(): out[n][k] = s.P[n].rest[k] @ R.T + t_ + u * lift
        if body is None: return out
        t = Tree(body, s.B); lo, hi = body.min(0) - .02, body.max(0) + .02
        for n, q in out.items():
            m = np.full(len(q), n not in s.d["c"].stiff["parts"]) if n not in s.plate else s.plate[n] == 3; i = np.flatnonzero(m & ((q > lo) & (q < hi)).all(1)); y, f = t.near(q[i]); u = t.normal(f); h = ((q[i] - y) * u).sum(1); k = (h < .0004) & (h > -.03); q[i[k]] += u[k] * (.0004 - h[k])[:, None]
        return out


class Film:
    """1つの動きを描く。move: 骨格と人物 → 体の動き（off.show・on.show）。inner: 中に着る服。None なら体は1色の殻"""
    def __init__(o, d, k, clothes, X, B, move, inner=None):
        o.d, o.k, o.X, o.n = d, k, [x.astype(float) for x in X], len(X[0]); o.rig = Rig(d["bones"]); o.BV, BT, o.BW = B; _, _, o.D, o.P, _ = move(o.rig, d); o.w = Real(d, clothes, k, Hands(d, o.rig).cut(BT, o.BW)); o.now = None; o.who = None; o.BT = BT
        if inner:
            m = o.who = Person(d, inner); G, pel, _, _, _ = move(m.rig, d); sway(m.rig, m.chains, G, pel, FPS, [(0, o.n)]); o.at = m.pose(*m.rig.fk(G, pel)); o.draw = {}
            for n, p in m.parts.items(): q = copy.copy(p); q.W, q.keys, q.nkeys, q.N, q.Nk = {}, {}, {}, None, None; q.name = "人." + n; o.draw[n] = q
        else: o.mat = Material("殻", "cloth"); o.mat.color = lin("#b9bccb")

    def set(o, f):
        if o.now == f: return
        w = o.w; body = lbs(o.rig, o.BV, o.BW, o.D, o.P, f); o.now = f; A = w.root[:3, :3]
        for n, X in w.shapes([x[f] for x in o.X], body).items(): p = w.P[n]; p.V = w.world(X); w.R.add(p)
        if o.who is None: w.R.add(Part("殻", w.world(body), o.BT, mats=[o.mat])); return
        N = {}
        for n, X in o.at(f, normal=N).items(): q = o.draw[n]; q.V = w.world(X); q.N = (N[n] @ A.T).astype(np.float32) if n in N else None; w.R.add(q)

    def shot(o, f, yaw, pitch=6, at=(0, 0, .78), dist=4.4, size=(330, 470)):
        o.set(f); e, v = orbit(at, yaw, pitch, dist); return o.w.R.frame(v, perspective(24, size[0] / size[1]), o.d["sky"], o.d["look"], size, head=(0, 0, 1.45), focus=(0, 0, .7), radius=1.8)[..., :3]

    def hook(o, f): p = o.k["pairs"][o.d["c"].band][:3].ravel(); return tuple(o.w.world(o.X[0][f][p].mean(0)[None])[0])

    def rows(o, frames, views, near=False):
        P = [[o.shot(f, y, 10, o.hook(f), 1., (420, 400)) if near else o.shot(f, y) for y in views] for f in frames]; return np.vstack([np.hstack([p[i] for p in P]) for i in range(len(views))])      # 同じコマを続けて描く

    def movie(o, file):
        video.write(file, (np.hstack([o.shot(f, 20, 7, (0, 0, .78), 4.4, (540, 720)), o.shot(f, 25, 9, (0, 0, .87), 1.7, (720, 720))]).astype("u1") for f in range(o.n)), FPS)


def join(files, out):
    """続けて見る1本にする"""
    t = out.with_suffix(".txt"); t.write_text("".join(f"file '{f.name}'\n" for f in files), "utf8")
    try: subprocess.run([video.ffmpeg(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", t.name, "-c", "copy", out.name], cwd=out.parent, check=True)
    finally: t.unlink()
