# Copyright (c) 2026 Lida
"""建てる部品：柱・アーチ・灯り・柵・石段・家・塔・長椅子・鳥居。正面 −Y、足元 z=0。基礎は地面の下まで延ばす。"""
from .mesh import *


def _bricks(m, col, rng, n, place, size=(.42, .05, .2)):
    """壁に少し浮いた石をまばらに置く。place(rng, n) → (中心, 回転)"""
    P, M = place(rng, n); s = np.array(size) * np.c_[rng.uniform(.6, 1.25, n), np.ones(n), rng.uniform(.75, 1.1, n)]; V, F = boxes(s, P, M); m.add(V, F, "stone", np.repeat(color(col) * rng.uniform(.80, 1.10, (n, 1)), 8, 0), orient=False, ink=.6)


def pillar(k, seed):
    rng = np.random.default_rng(seed); m = Mesh(); H = k["height"]; r = H * .075; c = color(k["color"]); b = r * 2.9; V, F = boxes([[b, b, .5], [b * .88, b * .88, .09 * H * .5]], [[0, 0, -.25 + H * .035], [0, 0, H * .035 + H * .0225]]); m.add(V, F, "stone", c * .92, orient=False); z0 = H * .08
    m.add(*lathe([(r * 1.32, z0 - .002), (r * 1.36, z0 + H * .012), (r * 1.12, z0 + H * .024), (r * 1.18, z0 + H * .034), (r * 1.02, z0 + H * .045)], 24), "stone", c, angle=50); top = H * .90; cut = H * (.10 + (.80) * (1 - k["broken"])); n = 24; a = np.arange(n * 2) * np.pi / n; z = np.linspace(z0 + H * .04, min(top, cut), 5); rr = r * (1 - .16 * (z - z0) / (top - z0)); V = np.stack([np.c_[np.cos(a) * q * np.where(np.arange(n * 2) % 2, .925, 1), np.sin(a) * q * np.where(np.arange(n * 2) % 2, .925, 1), np.full(n * 2, h)] for q, h in zip(rr, z)]); w = n * 2
    if k["broken"] > 0: d = rng.uniform(0, 6.28); V[-1, :, 2] += r * (.55 * np.cos(a - d) + .22 * np.sin(a * 3 + d) + .10 * np.sin(a * 7))
    V = V.reshape(-1, 3); F = [[i * w + j, i * w + (j + 1) % w, (i + 1) * w + (j + 1) % w, (i + 1) * w + j] for i in range(4) for j in range(w)]; V = np.r_[V, [[0, 0, V[-w:, 2].mean() - (r * .15 if k["broken"] else 0)]]]; F += [[4 * w + j, 4 * w + (j + 1) % w, 5 * w] for j in range(w)]; m.add(V, F, "stone", c * (.86 + .16 * np.clip(V[:, 2:] / H, 0, 1)), angle=62)
    if k["broken"] <= 0: q = r * .84; m.add(*lathe([(q, top - .003), (q * 1.12, top + H * .008), (q * 1.04, top + H * .016), (q * 1.5, top + H * .046)], 24), "stone", c, angle=50); V, F = boxes([[q * 3.2, q * 3.2, H * .030], [q * 3.7, q * 3.7, H * .024]], [[0, 0, top + H * .061], [0, 0, top + H * .088]]); m.add(V, F, "stone", c * 1.03, orient=False)
    else:   # 折れて落ちた輪切り
        a = rng.uniform(0, 6.28)
        for i in range(2): V, F = lathe([(r * .92, -r * .7), (r * .92, r * .7)], 18); d = r * rng.uniform(3.6, 5.2) * (1 if i else 1); m.add((V @ np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0.]]).T) @ rotz(rng.uniform(0, 180)).T + [np.cos(a + i * 2.6) * d, np.sin(a + i * 2.6) * d, r * .78], F, "stone", c * .9, angle=50)
    return m


def arch(k, seed):
    rng = np.random.default_rng(seed); m = Mesh(); W, H, D = k["width"], k["height"], k["depth"]; c = color(k["color"]); p = max(.32, W * .24); r = W / 2; t = min(p * .95, .75); spring = max(.4, H - r - t); X = r + p / 2
    for s in (-1, 1):
        n = max(2, int(round(spring / .46))); h = spring / n; o = np.where(np.arange(n) % 2 == 0, 0, .03); V, F = boxes(np.c_[np.full(n, p) - o, np.full(n, D) - o, np.full(n, h - .012)], np.c_[np.full(n, s * X), np.zeros(n), (np.arange(n) + .5) * h]); m.add(V, F, "stone", np.repeat(c * rng.uniform(.86, 1.05, (n, 1)), 8, 0), orient=False); V, F = box((p - .06, D - .06, spring), (s * X, 0, spring / 2)); m.add(V, F, "stone", c * .55, orient=False, ink=0); V, F = boxes([[p + .16, D + .16, .75], [p + .14, D + .14, .11]], [[s * X, 0, -.225], [s * X, 0, spring - .045]]); m.add(V, F, "stone", c * .88, orient=False)
    n = max(9, int(np.pi * (r + t / 2) / .42) | 1); a = np.linspace(0, np.pi, n + 1); g = .003 / r
    for i in range(n):
        q = np.linspace(a[i] + g * (i > 0), a[i + 1] - g * (i < n - 1), 3); key = i == n // 2; R = r + t * (1.22 if key else 1); d = D / 2 + (.06 if key else 0); poly = np.r_[np.c_[-np.cos(q) * r, spring + np.sin(q) * r], np.c_[-np.cos(q[::-1]) * R, spring + np.sin(q[::-1]) * R]]; V, F = prism(poly, -d, d); F = [[0, 1, 4, 5], [1, 2, 3, 4], [11, 10, 7, 6], [10, 9, 8, 7]] + [[j, (j + 1) % 6, 6 + (j + 1) % 6, 6 + j] for j in range(6)]; m.add(V, F, "stone", c * rng.uniform(.86, 1.06) * (1.06 if key else 1), angle=20)
    return m


def _lantern(m, z, w, h, frame, glow, n=4):
    """灯の入った箱（枠つき）"""
    V, F = lathe([(w * .62, z), (w * .74, z + h)], n, np.pi / n if n != 4 else np.pi / 4); m.add(V, F, "glow", glow, angle=20, ink=0)
    for i in range(n):
        a = (i + .5) * 2 * np.pi / n if n != 4 else np.pi / 4 + i * np.pi / 2; e = np.array([np.cos(a), np.sin(a), 0]); V, F = tube([e * w * .66 + [0, 0, z - .005], e * w * .78 + [0, 0, z + h + .005]], .016, 4); m.add(V, F, "iron", frame, angle=20)
    m.add(*lathe([(w * .55, z - .05), (w * .82, z - .03), (w * .82, z)], max(n, 8)), "iron", frame, angle=40); m.add(*lathe([(w * 1.02, z + h), (w * 1.02, z + h + .025), (w * .62, z + h + .11), (w * .20, z + h + .18), (w * .16, z + h + .22), (.004, z + h + .28)], max(n, 8)), "iron", frame, angle=40)


LAMP_H = {"street": 3.3, "toro": 1.95, "post": 2.5}
def lamp(k, seed, lit=1.):
    """戻り値 (形, 灯の高さ)"""
    m = Mesh(); H = k["height"] or LAMP_H[k["style"]]; c = color(k["body"]); g = color(k["color"]) * (.55 + .75 * lit) + .12
    if k["style"] == "street": m.add(*lathe([(.15, -.4), (.15, .10), (.115, .16), (.12, .34), (.07, .44), (.048, .60), (.042, H - .92), (.07, H - .88), (.045, H - .82), (.045, H - .62)], 12), "iron", c, angle=42); _lantern(m, H - .60, .19, .34, c, g); z = H - .42
    elif k["style"] == "toro":
        s = H / 1.95; q = color("#aaa79f") if "body" not in k["given"] else c; m.add(*lathe(np.array([(.34, -.4), (.34, .13), (.26, .17), (.24, .25)]) * [s, s], 6), "stone", q * .92, angle=30); m.add(*lathe(np.array([(.125, .24), (.112, .62), (.135, .64), (.135, .69), (.112, .71), (.125, 1.09)]) * s, 14), "stone", q, angle=40); m.add(*lathe(np.array([(.13, 1.08), (.29, 1.18), (.29, 1.25), (.20, 1.27)]) * s, 6), "stone", q * .96, angle=30); m.add(*lathe(np.array([(.135, 1.265), (.135, 1.56)]) * s, 6), "glow", g, angle=20, ink=0)
        for i in range(6): a = i * np.pi / 3; V, F = box((.055 * s, .055 * s, .30 * s), (np.cos(a) * .15 * s, np.sin(a) * .15 * s, 1.415 * s), rotz(np.degrees(a))); m.add(V, F, "stone", q, orient=False)
        a = np.arange(6) * np.pi / 3; r0, r1, z0 = .42 * s, .10 * s, 1.56 * s; V = [[0, 0, z0]] + [[np.cos(t) * r0 * f, np.sin(t) * r0 * f, z0 + h * s] for f, h in ((1, .0), (1.03, .07), (.55, .13), (.24, .25)) for t in a]; F = [[0, 1 + (j + 1) % 6, 1 + j] for j in range(6)] + [[1 + i * 6 + j, 1 + i * 6 + (j + 1) % 6, 7 + i * 6 + (j + 1) % 6, 7 + i * 6 + j] for i in range(3) for j in range(6)] + [[19 + j for j in range(6)]]; m.add(V, F, "stone", q * .94, angle=32); m.add(*lathe(np.array([(.08, 1.80), (.105, 1.86), (.085, 1.92), (.004, 2.02)]) * s, 10), "stone", q, angle=50); z = 1.41 * s
    else:
        w = color("#5b4030") if "body" not in k["given"] else c; V, F = boxes([[.11, .11, H + .4], [.62, .07, .07], [.34, .05, .05]], [[0, 0, H / 2 - .2], [.24, 0, H - .16], [.13, 0, H - .30]]); m.add(V, F, "wood", w, orient=False); z = H - .52; V, F = tube([[.44, 0, H - .18], [.44, 0, z + .17]], .008, 4); m.add(V, F, "iron", c * .6); t = np.linspace(-1, 1, 9); V, F = lathe(np.c_[.15 * np.sqrt(1 - .82 * t ** 2) , z + t * .17], 14); O = np.array([.44, 0, 0]); m.add(V + O, F, "glow", g, angle=60, ink=0); [m.add(q + O, F, "iron", c * .5) for q, F in (lathe([(.075, z + .165), (.075, z + .20)], 12), lathe([(.075, z - .20), (.075, z - .165)], 12))]
    return m, z


def fence(k, pts, seed):
    """pts: 柱の位置 (n,3)（世界の座標・地面の高さ）"""
    rng = np.random.default_rng(seed); m = Mesh(); H = k["height"]; c = color(k["color"]); n = len(pts); d = pts[-1] - pts[0]; yaw = np.degrees(np.arctan2(d[1], d[0])); R = rotz(yaw); wood = k["style"] == "wood"; mat = "wood" if wood else "stone"; w = .10 if wood else .26; V, F = boxes([[w, w, H + .5]], pts + [0, 0, H / 2 - .25], np.repeat(R[None], n, 0)); m.add(V, F, mat, np.repeat(c * rng.uniform(.88, 1.04, (n, 1)), 8, 0), orient=False); V, F = boxes([[w * 1.35, w * 1.35, .05]], pts + [0, 0, H + .02], np.repeat(R[None], n, 0)); m.add(V, F, mat, c, orient=False)
    if n < 2: return m
    a, b = pts[:-1], pts[1:]; L = np.linalg.norm(b - a, axis=1); x = (b - a) / L[:, None]; y = np.broadcast_to(R[:, 1], x.shape); M = np.stack([x, y, np.cross(x, y)], -1)
    for q, h, t in (((.36, .11, .045), (.80, .11, .045)) if wood else ((.88, .16, .20), (.10, .16, .20))): V, F = boxes(np.c_[L, np.full(n - 1, t), np.full(n - 1, h)], (a + b) / 2 + [0, 0, H * q], M); m.add(V, F, mat, np.repeat(c * rng.uniform(.88, 1.02, (n - 1, 1)), 8, 0), orient=False)
    s = .24 if wood else .34; j = max(2, int(round(L.mean() / s))); u = (np.arange(1, j) / j)[None, :, None]; P = (a[:, None] + (b - a)[:, None] * u).reshape(-1, 3); q = len(P)
    if wood:
        hh = H * (.93 + .05 * (np.arange(q) % 2)); poly = np.array([[-.045, -.18], [.045, -.18], [.045, 0], [0, .07], [-.045, 0]])
        V = np.stack([np.c_[np.tile(poly[:, 0], 2), np.repeat([-.05, -.028], 5), np.tile(poly[:, 1], 2) + np.r_[[0, 0, h, h, h], [0, 0, h, h, h]]] for h in hh]); V = np.einsum("ij,knj->kni", R, V) + P[:, None] + [0, 0, .06]; f = np.array([[0, 1, 2], [0, 2, 4], [2, 3, 4], [7, 6, 5], [9, 7, 5], [9, 8, 7]] + [t for i in range(5) for t in ([i, 5 + i, 5 + (i + 1) % 5], [i, 5 + (i + 1) % 5, (i + 1) % 5])]); m.add(V.reshape(-1, 3), (f[None] + np.arange(q)[:, None, None] * 10).reshape(-1, 3), mat, np.repeat(c * rng.uniform(.88, 1.06, (q, 1)), 10, 0), angle=20, orient=False)
    else: V, F = boxes([[.12, .12, H * .74]], P + [0, 0, H * .47], np.repeat(R[None], q, 0)); m.add(V, F, mat, np.repeat(c * rng.uniform(.88, 1.02, (q, 1)), 8, 0), orient=False)
    return m


def stairs(k, seed):
    rng = np.random.default_rng(seed); m = Mesh(); n, W, r, t = k["steps"], k["width"], k["rise"], k["tread"]; c = color(k["color"]); i = np.arange(n); L = n * t; V, F = boxes(np.c_[np.full(n, W), np.full(n, t + .03), r * (i + 1) + .5], np.c_[np.zeros(n), (i + .5) * t + .015, (r * (i + 1) - .5) / 2]); m.add(V, F, "stone", np.repeat(c * rng.uniform(.66, .74, (n, 1)), 8, 0), orient=False); V, F = boxes([[W, t + .065, .055]], np.c_[np.zeros(n), (i + .5) * t - .0, r * (i + 1) - .0255]); m.add(V, F, "stone", np.repeat(c * rng.uniform(.97, 1.08, (n, 1)), 8, 0), orient=False); w = .30
    for s in (-1, 1):
        x = s * (W / 2 + w / 2); V, F = prism([(-.16, -.5), (L + .25, -.5), (L + .25, n * r + .20), (L, n * r + .20), (.02, r + .20), (-.16, r + .20)], -w / 2, w / 2); F = [[0, 1, 2, 3], [0, 3, 4, 5], [9, 8, 7, 6], [6, 11, 10, 9]] + F[2:]; V = np.c_[-V[:, 1] + x, V[:, 0], V[:, 2]]; m.add(V, F, "stone", c * .90, angle=12)
    return m


def _window(m, x, z, w, h, M, at, frame, glass, sill=True, cross=(1, 1)):
    """壁の面（局所 −Y が外）に窓。M と at で壁へ置く"""
    P = lambda V: np.asarray(V) @ M.T + at; f = .075; V, F = box((w, .05, h), (x, -.012, z)); m.add(P(V), F, "glass", glass, orient=False, ink=0); S, A = [[w + 2 * f, .11, f], [w + 2 * f, .11, f], [f, .11, h], [f, .11, h]], [[x, -.045, z + h / 2 + f / 2], [x, -.045, z - h / 2 - f / 2], [x - w / 2 - f / 2, -.045, z], [x + w / 2 + f / 2, -.045, z]]
    for i in range(cross[0]): S.append([.035, .06, h]); A.append([x - w / 2 + w * (i + 1) / (cross[0] + 1), -.04, z])
    for i in range(cross[1]): S.append([w, .06, .035]); A.append([x, -.04, z - h / 2 + h * (i + 1) / (cross[1] + 1)])
    if sill: S.append([w + .30, .20, .055]); A.append([x, -.09, z - h / 2 - f - .02])
    V, F = boxes(S, A); m.add(P(V), F, "wood", frame, orient=False)


def _door(m, x, w, h, M, at, wood, frame):
    P = lambda V: np.asarray(V) @ M.T + at; n = 5; V, F = boxes([[w / n - .008, .06, h]], np.c_[x - w / 2 + (np.arange(n) + .5) * w / n, np.full(n, -.02), np.full(n, h / 2)]); m.add(P(V), F, "wood", wood, orient=False); V, F = boxes([[.10, .15, h + .1], [.10, .15, h + .1], [w + .34, .17, .11], [w * .92, .025, .06], [w * .92, .025, .06], [w + .5, .55, .30]], [[x - w / 2 - .05, -.04, h / 2 + .05], [x + w / 2 + .05, -.04, h / 2 + .05], [x, -.05, h + .06], [x, -.058, h * .22], [x, -.058, h * .78], [x, -.28, -.08]]); C = np.repeat([frame, frame, frame, wood * .55, wood * .55, color("#aaa59b")], 8, 0); m.add(P(V), F, "wood", C, orient=False); V, F = ico(1); m.add(P(V * .035 + [x + w * .36, -.085, h * .48]), F, "iron", color("#c9a24a"), orient=False)


def _gable(m, W, D, z, rise, eave, col, rng, tile=.30, thick=.10, wood=None, curve=0.):
    """切妻の屋根。棟は X 方向。軒は四方へ eave 出る。瓦の段を重ねる"""
    L = W + 2 * eave; hy = D / 2 + eave; n = max(4, int(round(np.hypot(hy, rise) / tile))); s = np.linspace(0, 1, n + 1); slope = rise / (D / 2)
    def prof(q): y = hy * (1 - q); return y, z + rise - y * slope + curve * ((y / hy) ** 2.4 - .0) * hy
    for sd in (-1, 1):
        for i in range(n):
            y0, z0 = prof(s[i]); y1, z1 = prof(min(1, s[i + 1] + .25 / n)); cx = rng.uniform(.88, 1.05) * col
            poly = np.array([[y0, z0 + .055], [y1, z1 + .004], [y1, z1 - thick * .5], [y0, z0 - .012]]); V, F = prism(poly, -L / 2, L / 2); V = np.c_[V[:, 1], sd * V[:, 0], V[:, 2]]; m.add(V, F, "roof", cx, angle=8, ink=.7)
            k = int(L / .42); x = (np.arange(k) + .5 + .5 * (i % 2)) * L / k - L / 2; x = x[np.abs(x) < L / 2 - .02]; d = np.array([y1 - y0, z1 - z0]); ln = np.hypot(*d); M = np.array([[1, 0, 0], [0, d[0] / ln * sd, -d[1] / ln * sd], [0, d[1] / ln, d[0] / ln]]); V, F = boxes([[.022, ln * .80, .02]], np.c_[x, np.full(len(x), sd * (y0 + y1) / 2), np.full(len(x), (z0 + z1) / 2 + .034)], np.repeat(M[None], len(x), 0)); m.add(V, F, "roof", cx * .72, orient=False, ink=0)
        y0, z0 = prof(0); y1, z1 = prof(1)
        for sx in (-1, 1):   # 破風板
            q = np.linspace(0, 1, 7); yy, zz = prof(q); V = np.concatenate([np.c_[np.full(7, sx * (L / 2 + e)), sd * yy, zz + dz] for e in (-.05, .035) for dz in (.05, -.20)]); F = [[a * 7 + j, a * 7 + j + 1, b * 7 + j + 1, b * 7 + j] for a, b in ((0, 1), (1, 3), (3, 2), (2, 0)) for j in range(6)] + [[0, 7, 21, 14], [6, 13, 27, 20]]; m.add(V, F, "wood", wood, angle=30)
    y, zr = prof(1); V, F = tube([[-L / 2 - .08, 0, zr + .06], [L / 2 + .08, 0, zr + .06]], .11, 10); m.add(V, F, "roof", col * .82, angle=40)
    return prof


def _tri(m, x, y, z, rise, up, s, col):
    """妻壁の三角"""
    V = np.array([[x, -y, z - .02], [x, y, z - .02], [x, y, z + up], [x, 0, z + rise + up], [x, -y, z + up]]); V = np.r_[V, V - [s * .2, 0, 0]]; m.add(V, [[0, 1, 2, 3, 4], [9, 8, 7, 6, 5]] + [[j, 5 + j, 5 + (j + 1) % 5, (j + 1) % 5] for j in range(5)], "plaster", col, angle=20)


def house(k, seed, lit=0.):
    if k["style"]=="lodge":return lodge(k,seed,lit)
    return (shrine if k["style"] == "shrine" else cottage)(k, seed, lit)


def lodge(k,seed,lit):
    """1〜3階の木造宿。奥行きの内側に縁側を取り、柱割に合わせて建具を作る。"""
    from .riverside import _checks
    rng=np.random.default_rng([seed,187])
    m=Mesh()
    W,D,n=k["width"],k["depth"],k["floors"]
    x,y=W/2,D/2
    wood=color(k["wood"])
    plaster=color(k["color"])
    roof=color(k["roof"] if "roof" in k.get("given",k) else "#424548")
    bay=max(2,round(W/1.64))
    spacing=W/bay
    posts=np.linspace(-x,x,bay+1)
    z0=.36
    height=2.48
    H=z0+n*height
    def block(size,at,mat="wood",tint=None,split=False):
        v,f=box(size,at)
        c=wood*rng.uniform(.64,1.14) if tint is None else tint
        m.add(v,f,mat,c,ink=.45,orient=False)
        if split:
            face=next(q for q in f if np.ptp(v[q,1])<1e-6 and v[q,1].mean()<at[1])
            _checks(m,v,face,size[2],size[0],True,rng)
    block((W+.13,D+.10,z0+1.15),(0,0,(z0-1.15)/2),"stone",color("#726861"))
    block((W,D-.86,H-z0),(0,.43,(H+z0)/2),"plaster",plaster*.73)
    for side in (-1,1):
        _tri(m,side*x,y,H,.31*D,.06,side,plaster*.76)
        # 側面の腰板。板ごとに焼けと雨染みを変える。
        for b in np.linspace(-y+.96,y-.08,max(4,int(D/.17)-5)):
            block((.055,.15,.91),(side*(x+.019),b,z0+.46))
        for b in np.linspace(-y+.86,y,max(3,int(D/1.45)+1)):
            block((.14,.14,H-z0),(side*x,b,(z0+H)/2))
    for q in posts:
        block((.14,.16,H-z0+.14),(q,-y+.04,(H+z0)/2),split=True)
    for k0 in range(n):
        z=z0+height*k0
        block((W+.26,1.12,.13),(0,-y+.37,z))
        block((W+.29,.18,.20),(0,-y+.04,z+height-.11))
        for i in range(bay):
            cx=posts[i]+spacing*.5
            entry=k0==0 and i==bay//2
            # 奥にある障子、手前の縦桟、雨戸の位置をずらす。
            bottom=.09 if entry else .49
            h=2.12-bottom
            panel=color("#dcc296")*(.28+lit*.84)*rng.uniform(.6,1.13)
            block((spacing-.08,.05,h),(cx,-y+.828,z+bottom+.5*h),"glass",panel)
            for u in np.linspace(-spacing*.5+.08,spacing*.5-.08,9):
                block((.029,.055,h),(cx+u,-y+.78,z+bottom+.5*h))
            for dz in [bottom,.97,1.66,2.12]:
                block((spacing,.06,.052),(cx,-y+.76,z+dz))
            if not entry:
                for j in range(3):
                    block((spacing-.03,.065,.124),(cx,-y+.79,z+.16+j*.13))
                if rng.random()<.52:
                    block((spacing*.27,.078,h),(cx-spacing*.35,-y+.71,z+bottom+.5*h),split=True)
                for u in np.linspace(-.38,.38,7):
                    block((.037,.04,.66),(cx+u*spacing,-y+.03,z+.39))
                block((spacing,.105,.09),(cx,-y+.03,z+.754))
            else:
                for j in range(2):
                    block((spacing+.15,.33,.16),(cx,-y-.29-j*.32,z-.07-.15*j),"stone",color("#897d6f"))
        for u in np.linspace(-x,x,2*bay+1):
            block((.085,1.6,.095),(u,-y+.13,z+height-.045))
    _gable(m,W,D,H,.31*D,.65,roof,rng,wood=wood,curve=.055)
    return m.done()


def _glass(lit): return color("#7fa3bd") * (1 - min(lit, 1)) * .8 + color("#ffc56b") * lit * 1.5


def cottage(k, seed, lit=0.):
    rng = np.random.default_rng(seed); m = Mesh(); W, D, n = k["width"], k["depth"], k["floors"]; fh = 2.65; z0 = .32; H = z0 + n * fh; wall, wood, stone, roof = color(k["color"]), color(k["wood"]), color("#a8a296"), color(k["roof"]); rise = D / 2 * 1.02; g = _glass(lit); I = np.eye(3)
    V, F = box((W + .16, D + .16, z0 + 1.6), (0, 0, (z0 - 1.6) / 2)); m.add(V, F, "stone", stone, orient=False); x, y = W / 2, D / 2; V = np.array([[-x, z0], [x, z0], [x, H], [-x, H]]); V, F = prism(V, -y, y); m.add(V, F, "plaster", wall * (.90 + .10 * np.clip((V[:, 2:] - z0) / (H - z0), 0, 1)), angle=20)
    for s in (-1, 1): _tri(m, s * x, y, H, rise, .13, s, wall)
    sides = [(rotz(0), np.array([0, -y, 0]), W), (rotz(180), np.array([0, y, 0]), W), (rotz(90), np.array([x, 0, 0]), D), (rotz(-90), np.array([-x, 0, 0]), D)]
    for a, (R, at, w) in enumerate(sides):   # 木の骨組み
        S, A = [[.18, .09, H - z0], [.18, .09, H - z0]], [[-w / 2 + .05, -.02, (H + z0) / 2], [w / 2 - .05, -.02, (H + z0) / 2]]
        for f in range(n + 1): S.append([w + .02, .10, .17]); A.append([0, -.02, min(z0 + f * fh + .06, H - .09)])
        if a > 1: S += [[.14, .08, rise * .36]]; A += [[0, -.02, H + rise * .18]]; S += [[w * .52, .08, .13]]; A += [[0, -.02, H + rise * .36]]
        V, F = boxes(S, A); m.add(V @ R.T + at, F, "wood", wood, orient=False)
        for f in range(n):
            zf = z0 + f * fh; cz = zf + 1.45; door = a == 0 and f == 0; c = max(1, int(w / 2.1)); xs = (np.arange(c) + .5) * w / c - w / 2
            if door: _door(m, 0., 1.0, 2.1, R, at + [0, 0, z0], color("#8a5a3a"), wood); xs = np.array([-1, 1]) * (w / 4 + .32)
            for xx in xs:
                if w < 3.4 and door: continue
                _window(m, xx, cz, .92, 1.12, R, at, color("#f4efe6"), g)
                if a < 2:   # 花の箱
                    V, F = box((1.05, .22, .20), (xx, -.20, cz - .82)); m.add(V @ R.T + at, F, "wood", wood * .9, orient=False); u = 9; V, T = ico(1); P = np.c_[xx + np.linspace(-.44, .44, u), -.21 + rng.uniform(-.05, .05, u), cz - .68 + rng.uniform(-.02, .05, u)]; q = Mesh(); C = np.where(np.arange(u)[:, None] % 2 == 0, color("#79a852"), color(["#e87a90", "#f4c95d", "#ffffff"][seed % 3])); q.raw(V * .085, T, "puff", (1, 1, 1), ink=.4); m.copies(q, P @ R.T + at, tint=C)
        if a > 1: _window(m, 0, H + rise * .36 + .50, .56, .62, R, at + [0, 0, 0], color("#f4efe6"), g, sill=False)
    _gable(m, W, D, H + .15, rise, .48, roof, rng, wood=wood * .85)
    cx, cy = W * .27, D * .20; ct = H + rise + .55; V, F = boxes([[.62, .62, ct - H], [.76, .76, .12], [.30, .30, .22]], [[cx, cy, (ct + H) / 2], [cx, cy, ct], [cx, cy, ct + .15]]); m.add(V, F, "stone", np.repeat([stone * .95, stone * .8, color("#8a4a3a")], 8, 0), orient=False)
    if n == 1: return m
    V, F = boxes([[1.62, .85, .08], [.07, .07, .9], [.07, .07, .9]], [[0, 0, 0], [0, 0, 0], [0, 0, 0]]); q = np.radians(24); Rx = np.array([[1, 0, 0], [0, np.cos(q), -np.sin(q)], [0, np.sin(q), np.cos(q)]]); V[:8] = V[:8] @ Rx.T + [0, -y - .36, z0 + 2.42]; Rb = np.array([[1, 0, 0], [0, np.cos(-.85), -np.sin(-.85)], [0, np.sin(-.85), np.cos(-.85)]]); V[8:16] = V[8:16] @ Rb.T + [-.68, -y - .32, z0 + 2.02]; V[16:] = V[16:] @ Rb.T + [.68, -y - .32, z0 + 2.02]; m.add(V, F, "roof", np.repeat([roof, wood, wood], 8, 0), orient=False)
    return m


def shrine(k, seed, lit=0.):
    """社：高床・向拝の階段・反った大屋根・千木と鰹木"""
    rng = np.random.default_rng(seed); m = Mesh(); W, D = k["width"], k["depth"]; g = "given"; wall = color(k["color"]); wood = color(k["wood"]) if "wood" in k[g] else color("#8a5a3f"); roof = color(k["roof"]) if "roof" in k[g] else color("#4d6a66"); stone = color("#aaa59b"); fl = .95; H = fl + 2.65; x, y = W / 2, D / 2; ve = .95
    V, F = box((W + 2.6, D + 2.6, 1.9), (0, 0, -.78)); m.add(V, F, "stone", stone, orient=False); z = .17; V, F = boxes([[W + 2 * ve, D + 2 * ve, .13], [W + 2 * ve + .06, D + 2 * ve + .06, .07]], [[0, 0, fl - .065], [0, 0, fl - .17]]); m.add(V, F, "wood", np.repeat([wood * 1.12, wood * .8], 8, 0), orient=False)
    nx, ny = max(2, int(round(W / 1.9))), max(2, int(round(D / 1.9))); X, Y = np.linspace(-x, x, nx + 1), np.linspace(-y, y, ny + 1); P = [(a, b) for a in X for b in (-y, y)] + [(a, b) for a in (-x, x) for b in Y[1:-1]]
    for a, b in P: V, F = lathe([(.13, z), (.13, H + .1)], 12); m.add(V + [a, b, 0], F, "wood", wood, angle=40)
    V, F = boxes([[.16, .16, fl - .1]], [[a, b, (fl + z) / 2 - .05] for a in np.linspace(-x - ve + .15, x + ve - .15, nx + 2) for b in (-y - ve + .15, y + ve - .15)]); m.add(V, F, "wood", wood * .85, orient=False); V, F = box((W - .1, D - .1, H - fl), (0, 0, (H + fl) / 2)); m.add(V, F, "plaster", wall, orient=False); S, A = [], []
    for h in (fl + .12, fl + 1.95, H - .06): S += [[W + .2, .12, .16]] * 2 + [[.12, D + .2, .16]] * 2; A += [[0, -y, h], [0, y, h], [-x, 0, h], [x, 0, h]]
    V, F = boxes(S, A); m.add(V, F, "wood", wood * .95, orient=False); w = W / nx
    for i in range(nx):   # 正面の格子戸
        cx = (X[i] + X[i + 1]) / 2; V, F = box((w - .3, .05, 1.62), (cx, -y - .02, fl + 1.02)); m.add(V, F, "glass", color("#f3ead2") * .62 * (1 - min(lit, 1)) + color("#ffc56b") * lit * 1.25, orient=False, ink=0); n = 9; S = [[.03, .05, 1.62]] * n + [[w - .3, .05, .03]] * 6 + [[.05, .07, 1.7], [w - .26, .07, .42]]; A = [[cx + q, -y - .055, fl + 1.02] for q in np.linspace(-w / 2 + .15, w / 2 - .15, n)] + [[cx, -y - .055, h] for h in fl + np.linspace(.62, 1.80, 6)] + [[cx, -y - .06, fl + 1.02], [cx, -y - .06, fl + .40]]; V, F = boxes(S, A); m.add(V, F, "wood", wood * .72, orient=False, ink=.5)
    for sx in (-1, 1): V, F = boxes([[.06, .06, .62]] * 4 + [[.07, D + 2 * ve - .1, .07]] * 2, [[sx * (x + ve - .1), q, fl + .31] for q in np.linspace(-y - ve + .1, y + ve - .1, 4)] + [[sx * (x + ve - .1), 0, fl + .60], [sx * (x + ve - .1), 0, fl + .34]]); m.add(V, F, "wood", color("#c0432f"), orient=False)
    for q in (-1, 1): L = x + ve - .1 - 1.15; V, F = boxes([[.06, .06, .62]] * 2 + [[L, .07, .07]] * 2, [[q * 1.15, -y - ve + .1, fl + .31], [q * (1.15 + L / 2), -y - ve + .1, fl + .31], [q * (1.15 + L / 2), -y - ve + .1, fl + .60], [q * (1.15 + L / 2), -y - ve + .1, fl + .34]]); m.add(V, F, "wood", color("#c0432f"), orient=False)
    n = 5; t = .27; i = np.arange(n); hh = z + (fl - z) * (i + 1) / (n + 1); V, F = boxes(np.c_[np.full(n, 2.1), np.full(n, t + .04), np.full(n, .10)], np.c_[np.zeros(n), -y - ve - (n - i - .5) * t, hh - .05]); m.add(V, F, "wood", wood * 1.1, orient=False)
    for s in (-1, 1): a, b = np.array([s * 1.06, -y - ve - n * t - .05, z - .02]), np.array([s * 1.06, -y - ve, fl - .08]); V, F = tube([a, b], .10, 4); m.add(V, F, "wood", wood * .9, angle=20)
    for s in (-1, 1): V, F = lathe([(.17, z - .05), (.17, z + .1), (.125, z + .12), (.125, H + .02)], 12); m.add(V + [s * 1.35, -y - ve - n * t + .12, 0], F, "wood", wood, angle=40)
    yp = -y - ve - n * t + .12; V, F = boxes([[3.1, .17, .22], [.16, abs(yp) - y, .16], [.16, abs(yp) - y, .16]], [[0, yp, H - .02], [1.35, (yp - y) / 2, H + .16], [-1.35, (yp - y) / 2, H + .16]]); m.add(V, F, "wood", wood * .9, orient=False)
    rise = D * .60; [_tri(m, s * (x - .05), y, H, rise, .08, s, wall) for s in (-1, 1)]; prof = _gable(m, W, D, H + .10, rise, 1.55, roof, rng, tile=.36, wood=wood * .75, curve=.30)   # 向拝の庇
    V = np.concatenate([np.c_[np.full(5, s * 2.05), -np.linspace(abs(yp) + .75, D / 2 + .4, 5), np.linspace(H + .16, H + .16 + .95, 5) ** 1 + .12 * np.linspace(1, 0, 5) ** 2 + e] for s in (-1, 1) for e in (0, .13)]); F = [[a * 5 + j, a * 5 + j + 1, b * 5 + j + 1, b * 5 + j] for a, b in ((0, 1), (1, 3), (3, 2), (2, 0)) for j in range(4)] + [[0, 5, 15, 10], [4, 9, 19, 14]]; m.add(V, F, "roof", roof * .96, angle=30)
    _, zr = prof(1); L = W / 2 + 1.55; n = 5 if W > 4.5 else 3
    for q in np.linspace(-L * .55, L * .55, n): V, F = tube([[q, -.62, zr + .27], [q, 0, zr + .27], [q, .62, zr + .27]], [.085, .12, .085], 10); m.add(V, F, "wood", wood * .9, angle=50)
    for s in (-1, 1):
        for e in (-1, 1): a, b = np.array([s * (L - .12), -e * .32, zr - .26]), np.array([s * (L - .12), e * 1.05, zr + 1.05]); V, F = box((.10, np.linalg.norm(b - a), .17)); d = unit(b - a); M = np.stack([[1, 0, 0], d, np.cross([1, 0, 0], d)], 1); m.add(V @ M.T + (a + b) / 2, F, "wood", wood * .85, orient=False)
    V, F = tube([[-1.3, yp - .05, H - .20], [-.65, yp - .06, H - .36], [0, yp - .06, H - .40], [.65, yp - .06, H - .36], [1.3, yp - .05, H - .20]], [.04, .085, .115, .085, .04], 10); m.add(V, F, "plaster", color("#dcc68e"), angle=70)   # しめ縄と紙垂
    for q in (-.85, -.3, .3, .85): s = .13; V = np.array([[0, 0], [s, 0], [s, -.16], [s * 1.5, -.16], [s * 1.5, -.34], [s * .5, -.34], [s * .5, -.16], [0, -.16]]); z1 = H - .40 + .09 * abs(q); V = np.c_[V[:, 0] + q - s * .7, np.full(8, yp - .17), V[:, 1] + z1]; m.add(np.r_[V, V + [0, .008, 0]], [[0, 1, 2, 7], [6, 3, 4, 5], [10, 9, 8, 15], [12, 11, 14, 13]], "plaster", color("#ffffff"), orient=False)
    return m


def tower(k, seed, lit=0.):
    rng = np.random.default_rng(seed); m = Mesh(); H, r = k["height"], k["width"] / 2; c = color(k["color"]); roof = color(k["roof"]); wood = color("#6d4a33"); g = _glass(lit); n = 40; zz = np.linspace(.9, H, 8); rad = lambda z: r * (1 - .12 * np.clip(np.asarray(z, float) / H, 0, 1))
    V, F = lathe([(r * 1.16, -2.2), (r * 1.16, .55), (r * 1.03, .92)] + [(rad(z), z) for z in zz[1:]], n); m.add(V, F, "stone", c * (.82 + .20 * np.clip(V[:, 2:] / H, 0, 1)), angle=35)
    for z in np.arange(4.2, H - 1.5, 4.2): m.add(*lathe([(rad(z) - .05, z - .13), (rad(z) + .09, z - .10), (rad(z) + .09, z + .08), (rad(z) - .05, z + .15)], n), "stone", c * .92, angle=35)
    def place(rng, q): a = rng.uniform(0, 6.28, q); z = 1.2 + (np.round(rng.uniform(0, (H - 1.8) / .3, q)) * .3); R = rad(z); return np.c_[np.cos(a) * R, np.sin(a) * R, z], np.array([rotz(np.degrees(t) + 90) for t in a])
    _bricks(m, c, rng, int(H * r * 5), place, (.5, .06, .24)); fl = int((H - 1.6) // 4.2) + 1
    for f in range(fl):
        z = 2.6 + f * 4.2
        if z > H - 1.: break
        for a in (0, 90, 180, 270) if f % 2 else (45, 135, 225, 315, *(() if f else ())): R = rotz(a); _window(m, 0, z, .62, 1.25, R, R @ np.array([0, -rad(z) - .02, 0]), c * .74, g, cross=(1, 2)); V, F = tube([[-.40 * np.cos(q), -.05, z + .66 + .34 * np.sin(q)] for q in np.linspace(0, np.pi, 7)], .075, 6); m.add(V @ R.T + R @ np.array([0, -rad(z), 0]), F, "stone", c * .74, angle=50)
    _door(m, 0, 1.25, 2.35, np.eye(3), np.array([0, -r * 1.10, .22]), color("#7a4a30"), c * .72); V, F = box((1.75, r * .30, 3.4), (0, -r * .965, .95)); m.add(V, F, "stone", c * .86, orient=False); q = np.linspace(0, np.pi, 9); V, F = tube(np.c_[-.72 * np.cos(q), np.full(9, -r * 1.115 - .01), 2.60 + .42 * np.sin(q)], .10, 6); m.add(V, F, "stone", c * .72, angle=50)
    V, F = boxes([[2.1, .55, .7], [2.6, 1.0, .5]], [[0, -r * 1.16 - .28, -.13], [0, -r * 1.16 - .5, -.18]]); m.add(V, F, "stone", c * .8, orient=False)
    R = rad(H); m.add(*lathe([(R - .1, H - .55), (R + .10, H - .5), (R + .42, H + .02), (R + .42, H + .28), (R - .1, H + .28)], n), "stone", c * .9, angle=30); q = 20; a = np.arange(q) * 2 * np.pi / q; V, F = boxes([[.16, .34, .42]], np.c_[np.cos(a) * (R + .20), np.sin(a) * (R + .20), np.full(q, H - .22)], np.array([rotz(np.degrees(t) + 90) for t in a])); m.add(V, F, "stone", c * .8, orient=False)
    if k["top"] == "battlement":
        m.add(*lathe([(R + .42, H + .27), (R + .42, H + .95), (R + .12, H + .95), (R + .12, H + .26)], n, cap=False), "stone", c, angle=30); q = 12; a = np.arange(q) * 2 * np.pi / q; V, F = boxes([[(R + .3) * 2 * np.pi / q * .56, .32, .62]], np.c_[np.cos(a) * (R + .27), np.sin(a) * (R + .27), np.full(q, H + 1.24)], np.array([rotz(np.degrees(t) + 90) for t in a])); m.add(V, F, "stone", c * 1.03, orient=False); top = H + 1.0
    else:
        e, h = R + .85, R * 2.5 + 1.; t = 13; z0 = H + .22; s = np.linspace(0, 1, t + 1); pr = lambda q: e * ((1 - q) * (1 - .22 * np.sin(np.pi * q))) + .02
        for i in range(t):
            a, b = pr(s[i]), pr(min(1, s[i + 1] + .02)); w = 28; j = np.arange(w * 2); sc = np.where(j % 2, .985, 1.02); ang = j * np.pi / w; V = np.concatenate([np.c_[np.cos(ang) * q * u, np.sin(ang) * q * u, np.full(2 * w, zz)] for q, u, zz in ((a * .93, 1, z0 + h * s[i] - .05), (a, sc, z0 + h * s[i]), (a, sc, z0 + h * s[i] + .06), (b, 1, z0 + h * min(1, s[i + 1] + .02)))]); F = [[p * 2 * w + x, p * 2 * w + (x + 1) % (2 * w), (p + 1) * 2 * w + (x + 1) % (2 * w), (p + 1) * 2 * w + x] for p in range(3) for x in range(2 * w)]; m.add(V, F, "roof", roof * rng.uniform(.88, 1.06), angle=35, ink=.6)
        m.add(*lathe([(e * .9, z0 - .04), (e * .1, z0 - .03)], n), "wood", wood * .8); top = z0 + h; m.add(*lathe([(.10, top - .3), (.14, top), (.03, top + .1), (.03, top + 1.5)], 10), "iron", color("#c9a24a"), angle=40); u = np.linspace(0, 1, 9); w = .45 * (1 - u * .9); y = .10 * np.sin(u * 7); V = np.r_[np.c_[u * 1.5, y, top + 1.42 - .1 * u], np.c_[u * 1.5, y, top + 1.42 - .1 * u - w]]; m.raw(np.r_[V], np.r_[[[i, i + 1, 10 + i] for i in range(8)], [[i, 10 + i, 9 + i] for i in range(8)]], "cloth", roof * 1.15)
    return m


def bench(k, seed):
    m = Mesh(); W = k["width"]; c = color(k["color"]); n = 4; V, F = boxes([[W, .095, .035]] * n + [[W, .03, .095]] * 3, [[0, -.20 + i * .115, .45] for i in range(n)] + [[0, .205 + i * .032, .58 + i * .125] for i in range(3)]); m.add(V, F, "wood", np.repeat(c * np.array([.96, 1.04, .98, 1.06, 1., .95, 1.03])[:, None], 8, 0), orient=False); I = color("#3a4150")
    for s in (-1, 1):
        x = s * (W / 2 - .16)
        for P in ([[x, -.22, -.10], [x, -.20, .22], [x, -.21, .43]], [[x, .20, -.10], [x, .155, .22], [x, .175, .44], [x, .25, .70], [x, .285, .90]], [[x, -.23, .42], [x, 0, .425], [x, .18, .42]], [[x, -.20, .43], [x, -.23, .60], [x, -.05, .655], [x, .235, .64]]): V, F = tube(P, .020, 6); m.add(V, F, "iron", I, angle=50)
    return m


def torii(k, seed):
    m = Mesh(); H = k["height"]; c, d = color(k["color"]), color(k["cap"]); W = H * .86; r = H * .042; x = W / 2; lean = .035 * H
    for s in (-1, 1): z = np.array([-.4, 0, H * .10, H * .101, H * .875]); P = np.c_[s * (x + lean * (1 - z / (H * .84))), np.zeros(5), z]; V, F = tube(P[2:] * [1, 1, 1], [r, r, r * .88], 20); m.add(V, F, "paint", c, angle=40); V, F = tube(P[:3], [r * 1.16] * 3, 20); m.add(V, F, "paint", d, angle=40); m.add(*[(q + [s * (x + lean), 0, 0]) if i == 0 else q for i, q in enumerate(lathe([(r * 1.9, -.4), (r * 1.9, H * .012), (r * 1.55, H * .022)], 20))], "stone", color("#a8a49b"), angle=40)
    y = r * .72; V, F = boxes([[W * 1.24, y * 1.5, H * .062], [H * .10, y * 1.7, H * .115]], [[0, 0, H * .68], [0, 0, H * .765]]); m.add(V, F, "paint", np.repeat([c, c * .9], 8, 0), orient=False); V, F = box((H * .07, y * 2.0, H * .085), (0, 0, H * .765)); m.add(V, F, "paint", color("#d9b45a"), orient=False)
    for s in (-1, 1): V, F = box((r * 1.1, y * 1.9, H * .02), (s * (x + lean * .2 + r * 1.5), 0, H * .72)); m.add(V, F, "paint", d, orient=False)
    t = np.linspace(-1, 1, 25); up = lambda q: H * .052 * np.abs(q) ** 2.4
    for z0, z1, L, yy, cc in ((.838, .890, W * .70, y * 1.05, c), (.888, .965, W * .765, y * 1.35, c), (.962, .998, W * .80, y * 1.9, d)):
        V = np.concatenate([np.c_[t * L * (1 + (.022 if q == z1 else 0)), np.full(25, a), H * q + up(t)] for a in (-yy, yy) for q in (z0, z1)]); F = [[a * 25 + j, a * 25 + j + 1, b * 25 + j + 1, b * 25 + j] for a, b in ((0, 1), (1, 3), (3, 2), (2, 0)) for j in range(24)] + [[0, 25, 75, 50], [24, 49, 99, 74]]; m.add(V, F, "paint", cc, angle=30)
    return m
