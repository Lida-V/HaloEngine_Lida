# Copyright (c) 2026 Lida
"""草履。足の裏に沿う台と、鼻緒。足の形から作るので、かかとの上がった足には、かかとの高い台になる。

{"name": "草履", "materials": [台, 鼻緒], "zori": {
  "fore": 1.7, "out": .45, "color": {"top": "#…", "side": "#…", "edge": "#…", "strap": "#…"}, "strap": .62}}
fore はつま先の下の厚み cm、out は足の外形より外へ出す幅 cm、strap は鼻緒の太さ（半径 cm）。左足で作り、右足へ写す。"""
import numpy as np
from ..core.geom import Part, Tree, lin, normals, unit, weld
KEYS = {"fore", "out", "color", "strap"}


def make(d, mats, against):
    from scipy.interpolate import CubicSpline
    from scipy.ndimage import gaussian_filter1d
    from .shoe import measure, outline
    name, q = d["name"], d["zori"]; bad = set(q) - KEYS
    if bad: raise ValueError(f"{name}: zori に知らない項目があります：{'、'.join(sorted(bad))}（使えるのは {'・'.join(sorted(KEYS))}）")
    V, T = np.asarray(against["V"], float), np.asarray(against["T"]); F = np.asarray(against["at"]["Foot.L"], float); keep = (V[T][:, :, 1].min(1) > 0) & (V[T][:, :, 2].max(1) < F[2] + .12); foot = Tree(V, T[keep]); m, x0, x1 = measure(V, T, F); n = 96; O = outline({}, m, x0, x1, n); pal = {**dict(top="#c9a878", side="#b58f5c", edge="#8a6a42", strap="#a8434f"), **q.get("color", {})}
    # 外形：足の外形を少し広げ、くびれを埋めて小判形に
    c = O[:, :2].mean(0); a = np.arctan2(O[:, 1] - c[1], (O[:, 0] - c[0]) * .45); k = np.argsort(a); r = np.hypot(O[k, 0] - c[0], O[k, 1] - c[1]); g = np.linspace(-np.pi, np.pi, n, endpoint=False); dirs = np.stack([np.cos(g) / .45, np.sin(g)], 1); dirs = dirs / np.linalg.norm(dirs, axis=1)[:, None]; R = np.interp(g, a[k], r, period=2 * np.pi)
    from ..poly import taut
    th = np.arctan2(dirs[:, 1], dirs[:, 0]); j = np.argsort(th); R[j] = gaussian_filter1d(np.maximum(taut(R[j], th[j]), R[j]), 1.5, mode="wrap") + q.get("out", .45) / 100; xy = c + dirs * R[:, None]
    low = lambda x: np.interp(x, m[:, 0], gaussian_filter1d(m[:, 3], 1.5)) - .0022; flat = float(m[:, 3].min()); fl = flat - q.get("fore", 1.7) / 100; top = low(xy[:, 0]); mid = np.array([c[0], c[1], 0]); inn = lambda e: np.c_[c + (xy - c) * (1 - e / R)[:, None], 0 * R]; toe = np.clip((xy[:, 0] - (x1 - .05)) / .06, 0, 1) ** 2 * .006; ring = []; col = []
    for e, z, h in ((.0035, 0., "top"), (.0010, -.0006, "top"), (.0, -.0022, "edge"), (.0, -.0046, "edge"), (.0002, -.0050, "side"), (.0006, .5, "side"), (.0010, 1., "side"), (.0040, 1.001, "edge")): X = inn(e); X[:, 2] = top + z if z <= 0 else top - .005 + (fl + toe - top + .005) * min(z, 1.) - (.0008 if z > 1 else 0); ring.append(X); col.append(h)
    P, U, M, C, o = [], [], [], [], 0
    def add(X, F_, mat, cl): nonlocal o; P.append(X); U.append(np.asarray(F_) + o); M.append(np.full(len(F_), mat)); C.append(np.broadcast_to(cl, (len(X), 3)) + 0.); o += len(X)
    G = np.array(ring); w = np.arange(n); nx = (w + 1) % n; f = np.concatenate([np.r_[np.c_[i * n + w, (i + 1) * n + w, (i + 1) * n + nx], np.c_[i * n + w, (i + 1) * n + nx, i * n + nx]] for i in range(len(G) - 1)]); X = G.reshape(-1, 3); s = (np.cross(X[f[:, 1]] - X[f[:, 0]], X[f[:, 2]] - X[f[:, 0]]) * (X[f].mean(1) - X.mean(0))).sum(); add(X, f if s > 0 else f[:, ::-1], 0, np.repeat([lin(pal[h]) for h in col], n, 0))
    # 台の上の面と底の面：外の輪から内へ、格子で閉じる
    for ri, up, h in ((G[0], 1, "top"), (G[-1], -1, "edge")):
        t = np.linspace(1, 0, 9)[:, None, None]; Y = np.r_[ri[None, :, :2] * t + c * (1 - t)]; Z = low(Y[..., 0]) if up > 0 else np.broadcast_to(ri[:, 2], Y.shape[:2]) * t[..., 0] + float(np.median(ri[:, 2])) * (1 - t[..., 0]); X = np.concatenate([Y, Z[..., None]], -1); X[0] = ri; X = X.reshape(-1, 3); f = np.concatenate([np.r_[np.c_[i * n + w, (i + 1) * n + w, (i + 1) * n + nx], np.c_[i * n + w, (i + 1) * n + nx, i * n + nx]] for i in range(8)]); f = f[np.linalg.norm(np.cross(X[f[:, 1]] - X[f[:, 0]], X[f[:, 2]] - X[f[:, 0]]), axis=1) > 1e-12]; nz = np.cross(X[f[:, 1]] - X[f[:, 0]], X[f[:, 2]] - X[f[:, 0]])[:, 2].sum(); add(X, f if nz * up > 0 else f[:, ::-1], 0, lin(pal[h]))
    # 鼻緒：親指と人さし指の間から、甲の左右へ
    rad = q.get("strap", .62) / 100; L = x1 - x0; xa, xb = x0 + .80 * L, x0 + .40 * L; row = lambda x, i: float(np.interp(x, m[:, 0], m[:, i])); ya = row(xa, 1) + (row(xa, 2) - row(xa, 1)) * .30
    def over(x, y): t = foot.ray(np.array([[x, y, .2]]), np.array([[0, 0, -1.]]), .5)[0][0]; return .2 - t if np.isfinite(t) else row(x, 3)
    for sg in (0, 1):
        ye = (row(xb, 1) - .003, row(xb, 2) + .003)[sg]; s = np.linspace(0, 1, 26); x = xa + (xb - xa) * s ** 1.15; y = ya + (ye - ya) * np.sin(s * np.pi / 2) ** 1.1; z = np.array([over(*v) for v in zip(x, y)]); z = gaussian_filter1d(z, 2.2, mode="nearest") + rad * .45; z[0] = over(xa, ya); e = np.clip((s - .80) / .20, 0, 1); z = z * (1 - e ** 1.6) + (low(xb) - .002) * e ** 1.6; p0 = np.array([[xa + .006, ya, low(xa) - .002], [xa + .004, ya, (low(xa) + z[2]) / 2]]); Q = np.r_[p0, np.stack([x, y, z], 1)[1:]]; u = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]; Q = CubicSpline(u, Q)(np.linspace(0, u[-1], 46)); tg = unit(np.gradient(Q, axis=0)); _, fi = foot.near(Q)[:2]; nn = foot.normal(fi); nn = np.stack([gaussian_filter1d(nn[:, i], 3) for i in range(3)], 1); b = unit(np.cross(tg, nn)); nn = np.cross(b, tg); h = np.linspace(0, 2 * np.pi, 12, endpoint=False); wide = rad * np.interp(np.linspace(0, 1, 46), [0, .1, .35, .8, 1], [.42, .5, 1., 1., .8])[:, None, None]; Y = Q[:, None] + wide * (np.cos(h)[None, :, None] * b[:, None] + .62 * np.sin(h)[None, :, None] * nn[:, None]); y_ = np.arange(12); f = np.concatenate([np.r_[np.c_[i * 12 + y_, (i + 1) * 12 + y_, (i + 1) * 12 + (y_ + 1) % 12], np.c_[i * 12 + y_, (i + 1) * 12 + (y_ + 1) % 12, i * 12 + (y_ + 1) % 12]] for i in range(45)]); X = Y.reshape(-1, 3); s_ = (np.cross(X[f[:, 1]] - X[f[:, 0]], X[f[:, 2]] - X[f[:, 0]]) * (X[f].mean(1) - np.repeat(Q, 12, 0)[f[:, 0]])).sum(); add(X, f if s_ > 0 else f[:, ::-1], min(1, len(mats) - 1), lin(pal["strap"]))
    W, F_, M, C = np.concatenate(P), np.concatenate(U), np.concatenate(M), np.concatenate(C); mr = np.array([1, -1, 1.]); k = len(W); p = Part(name, np.r_[W, W * mr], np.r_[F_, F_[:, ::-1] + k], mats, np.r_[M, M]); g = weld(W, 1e-5); nn = normals(W, F_, g); p.N = np.r_[nn, nn * mr]; p.col = np.r_[C, C]; p.weld = weld(p.V, 1e-5)
    for x in p.mats: x.vcol, x.color = True, (1, 1, 1)
    return p
