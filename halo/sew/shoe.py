# Copyright (c) 2026 Lida
"""パンプス。足の形から、甲・底・かかとをひと続きで作る。作品の models/*.json の部品に steps の代わりに shoe を書く。

{"name": "靴", "materials": [甲, 裏, 底, かかと, かかとの先], "shoe": {
  "last": {"back": -8.6（[前後, 高さ] でもよい）, "tip": [12.7, 5.9], "line": [[前後, まん中の横, 半分の幅, 底の高さ], …]}   底の外形（cm）。横は左足。書かなければ足から決める
  "mouth": {"back": [-5.9, 6.4], "throat": [5.6, -1.0], "dip": 0.5, "vee": 0.6, "gap": 1.2}   口（書かなければ足から決める）。後ろと前の端 [前後, 高さ]、横の下がり cm、前の切れ込みの深さ cm、足とのすき間 mm。
                                                                                             "line": [[前後, 高さ], …] を書くと、横から見た口の線をそのまま使う（後ろの端から前の端まで。back・throat・dip は要らない）
  "box": [[6.0, …]]                                                                          つま先の高さ（cm）
  "sole": {"fore": 7.5, "shank": 2.5, "out": 1.6}                                              底の厚み mm
  "heel": {"top": -2.9, "foot": [3.3, 3.3], "back": 1.6}                                       かかと。前の端 cm、接地面 [前後, 横] cm、後ろの傾き cm
  "band": 0.3                                                                                甲の下のほうを陰の色で塗り分ける高さ（甲の長さに対する割合。書かなければぼかす）
  "spring": 5                                                                                つま先の反り上がり mm
  "side": 5                                                                                  前半分の底の、左右の縁の上がり mm（正面から見たつま先が丸くなる）
  "laces": {"count": 5, "wide": 5, "from": 0.55, "color": "#…"}   靴ひも。甲の前に、口の側から順に並べる（wide は輪の1周を72とした半分の幅、from はつま先側の端の高さの割合）
  "trim": 4.5}}                                                                              口の縁取りの幅 mm
口の縁は、足を斜めの面で切った断面にそのまま乗るので、すき間ができない。左足で作り、右足へ写す。
靴は足の骨だけで動く（すねの骨に引かれると、つま先を伸ばしたとき口がつぶれて肌に埋もれる）。曲げて口の縁からはみ出す肌は、縁の裏へ収める（settle）。"""
import numpy as np
from ..core.geom import Part, Tree, lin, normals, unit, weld
KEYS = {"last", "mouth", "sole", "heel", "trim", "toe", "color", "band", "spring", "side", "laces"}


def measure(V, T, F):
    """左足の前後ごとの [前後, 内, 外, 低, 高]（m）"""
    q = V[(np.abs(V[:, 1] - F[1]) < .06) & (V[:, 1] > .004) & (V[:, 2] < F[2] - .004)]; x0, x1 = q[:, 0].min(), q[:, 0].max(); R = []
    for x in np.linspace(x0 + .004, x1 - .003, 22): p = q[np.abs(q[:, 0] - x) < .005]; R.append([x, p[:, 1].min(), p[:, 1].max(), p[:, 2].min(), p[:, 2].max()])
    return np.array(R), x0, x1


def opening(m):
    """口の位置を書かないときの標準：後ろはかかとの下から 5cm、前は甲の長さの 65% の所（足の長さに合わせる）"""
    x0, x1 = m[0, 0], m[-1, 0]; k = (x1 - x0) / .197; x = x0 + .65 * (x1 - x0); return dict(back=[(x0 + .025 * k) * 100, (m[0, 3] + .050 * k) * 100], throat=[x * 100, (np.interp(x, m[:, 0], m[:, 4]) - .004 * k) * 100])


def outline(q, foot, x0, x1, n):
    """底の外形の輪 (n, 3)。u=0 が後ろのまん中、0.5 がつま先、内側（体の中央の側）から回る"""
    from scipy.interpolate import PchipInterpolator
    if "line" in q: L = np.array(q["line"], float) / 100; back, tip = np.ravel(q["back"])[0] / 100, np.array(q["tip"], float) / 100
    else:
        w = (foot[:, 2] - foot[:, 1]) / 2; c = (foot[:, 2] + foot[:, 1]) / 2; L = np.c_[foot[:, 0], c, w + .003, foot[:, 3] - .0025]; back, tip = x0 - .004, np.array([x1 + .012, c[-1]])
    zb = np.ravel(q["back"])[1] / 100 if "line" in q and np.size(q["back"]) > 1 else L[0, 3]; f = [PchipInterpolator(np.r_[back, L[:, 0], tip[0]], np.r_[a, L[:, i], b]) for i, a, b in ((1, L[0, 1], tip[1]), (2, 0., 0.), (3, zb, L[-1, 3]))]; t = np.linspace(0, np.pi, 400); x = back + (tip[0] - back) * (1 - np.cos(t)) / 2      # 両端を細かく
    y, w, z = (g(x) for g in f); e = lambda x: np.minimum(np.sqrt(np.clip((x - back) / (L[0, 0] - back), 0, 1) * (2 - np.clip((x - back) / (L[0, 0] - back), 0, 1))), 1); k = np.clip((tip[0] - x) / (tip[0] - L[-1, 0]), 0, 1); w = np.where(x < L[0, 0], L[0, 2] * e(x), np.where(x > L[-1, 0], L[-1, 2] * np.sqrt(k), w)); a = np.stack([x, y - w, z], 1); b = np.stack([x, y + w, z], 1)[::-1]; P = np.r_[a, b[1:-1]]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[P, P[:1]], axis=0), axis=1))]; half = s[len(a) - 1]; u = np.arange(n) / n; at = np.where(u <= .5, u * 2 * half, half + (u - .5) * 2 * (s[-1] - half)); return np.stack([np.interp(at, s, np.r_[P, P[:1]][:, i]) for i in range(3)], 1)


def along(ln, q, tree, n, yc):
    """横から見た口の線 [[前後, 高さ], …] と足の面の交わりを、口の輪にする。甲の面と口の線が近い角度でも、横の幅で決めるので乱れない"""
    from scipy.interpolate import PchipInterpolator
    from scipy.ndimage import gaussian_filter1d
    a, b = ln[0], ln[-1]; g = PchipInterpolator(*ln.T); k0, k1 = (float(g(x, 1)) for x in (a[0], b[0])); X = np.linspace(a[0] - .012, b[0] + .012, 480); Z = np.where(X < a[0], a[1] + (X - a[0]) * k0, np.where(X > b[0], b[1] + (X - b[0]) * k1, g(np.clip(X, a[0], b[0])))); W = []
    for sg in (-1, 1): t = tree.ray(np.stack([X, 0 * X + yc + sg * .09, Z], 1), np.tile([0., -sg + 0., 0.], (len(X), 1)), .2)[0]; W.append(np.where(np.isfinite(t), .09 - np.nan_to_num(t, posinf=1.), -1.))
    ok = (W[0] + W[1] > .002) & (W[0] > -.02) & (W[1] > -.02); m = int(np.abs(X - (a[0] + b[0]) / 2).argmin())
    if not ok[m]: raise ValueError("shoe: mouth.line が足に当たっていません。[前後, 高さ]（cm）を直してください")
    i0 = m - int(np.argmin(np.r_[ok[:m + 1][::-1], False])) + 1; i1 = m + int(np.argmin(np.r_[ok[m:], False])) - 1; j = np.arange(i0, i1 + 1); w = [gaussian_filter1d(x[j], 2.) for x in W]; mid = lambda k: yc + (w[1][k] - w[0][k]) / 2; P = np.r_[[[X[i0], mid(0), Z[i0]]], np.stack([X[j], yc - w[0], Z[j]], 1), [[X[i1], mid(-1), Z[i1]]], np.stack([X[j], yc + w[1], Z[j]], 1)[::-1]]
    P[[0, len(j) + 1], 0] += np.array([-1, 1]) * .0004; at = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[P, P[:1]], axis=0), axis=1))]; h = at[len(j) + 1]; u = np.arange(n) / n; K = np.stack([np.interp(np.where(u <= .5, u * 2 * h, h + (u - .5) * 2 * (at[-1] - h)), at, np.r_[P, P[:1]][:, k]) for k in range(3)], 1); fr = np.abs(((u + .5) % 1) - .5) * 2
    e = unit(np.array([b[0] - a[0], 0, b[1] - a[1]])); up = np.array([-e[2], 0, e[0]]); up = up if up[2] > 0 else -up; S_ = np.stack([gaussian_filter1d(K[:, k], 1.4, mode="wrap") for k in range(3)], 1); K = K + (S_ - K) * np.clip((1 - fr) / .10, 0, 1)[:, None]; tip = b - ln[-2]; K = K + np.array([tip[0], 0, tip[1]]) / np.hypot(*tip) * (q.get("vee", .6) / 100 * np.exp(-(1 - fr) / .10))[:, None]
    y, f = tree.near(K)[:2]; N = tree.normal(f); T_ = unit(np.roll(K, -1, 0) - np.roll(K, 1, 0)); D = unit(np.cross(T_, up)); D = D * np.sign(((K - K.mean(0)) * D).sum(1).mean()); return y + N * q.get("gap", 1.2) / 1000, D, up


def mouth(q, tree, n, yc):
    """口の輪 (n, 3) と、その場所の足の面の向き"""
    from scipy.ndimage import gaussian_filter1d
    ln = np.array(q["line"], float) / 100 if q.get("line") else None; B, H = (np.array([a[0], 0, a[1]], float) / 100 for a in ((q["line"][0], q["line"][-1]) if ln is not None else (q["back"], q["throat"]))); c = (B + H) / 2; c[1] = yc; e = unit(H - B); up = np.array([-e[2], 0, e[0]]); up = up if up[2] > 0 else -up; side = np.array([0, 1., 0]); a = np.pi - np.arange(n) / n * 2 * np.pi; L = np.linalg.norm(H - B) / 2; asp = L / .034; ca, sa = np.cos(a), -np.sin(a); d = unit(np.stack([ca * asp, sa], 1)); D = d[:, :1] * e + d[:, 1:] * side      # 楕円の上で均等に
    u = np.abs(((np.arange(n) / n + .5) % 1) - .5) * 2      # 0 後ろ → 1 前
    if ln is not None: return along(ln, q, tree, n, yc)
    i = np.arange(n); lift = -q.get("dip", .5) / 100 * np.sin(np.pi * np.clip(u / .92, 0, 1)) ** 1.3 - q.get("vee", .6) / 100 * np.exp(-(1 - u) / .09)
    O = c + up * lift[:, None]; t, f = tree.ray(O, D, .14)[:2]; ok = np.isfinite(t); t = np.interp(i, i[ok], t[ok], period=n)
    t = t + (gaussian_filter1d(t, 1.6, mode="wrap") - t) * np.clip((1 - u) / .08, 0, 1); t = t + q.get("vee", .6) / 100 * .9 * np.exp(-(1 - u) / .09); g = q.get("gap", 1.2) / 1000; return O + D * (t + g)[:, None], D, up


def make(d, mats, against):
    name, q = d["name"], d["shoe"]; bad = set(q) - KEYS
    if bad: raise ValueError(f"{name}: shoe: 知らない項目 {'、'.join(sorted(bad))}（使えるのは {'・'.join(sorted(KEYS))}）")
    from scipy.ndimage import gaussian_filter
    V, T = np.asarray(against["V"], float), np.asarray(against["T"]); F = np.asarray(against["at"]["Foot.L"], float); keep = (V[T][:, :, 1].min(1) > 0) & (V[T][:, :, 2].max(1) < F[2] + .16); foot = Tree(V, T[keep]); m, x0, x1 = measure(V, T, F); n = 72; O = outline(q.get("last", {}), m, x0, x1, n); q = dict(q, mouth={**opening(m), **q.get("mouth", {})}); K, D, up = mouth(q["mouth"], foot, n, float(np.interp(F[0], m[:, 0], (m[:, 1] + m[:, 2]) / 2)))
    u = np.arange(n) / n; front = np.abs(((u + .5) % 1) - .5) * 2; c = O.mean(0); out = O - np.roll(O, 1, 0) + np.roll(O, -1, 0) - O; out = unit(np.c_[out[:, 1], -out[:, 0], 0 * u]); out = out * np.sign(((O - c) * out).sum(1).mean()); L = np.linalg.norm(K - O, axis=1); toe = np.clip((front - .62) / .38, 0, 1) ** 1.2; hi = q.get("toe", {}); down = unit(-up[None] * (1 - toe[:, None]) + np.array([1., 0, -.10 - hi.get("fall", .06)])[None] * toe[:, None] + D * .30)
    P1 = O + np.array([0, 0, 1.]) * (L * .30 * (1 - toe) + toe * hi.get("up", 2.0) / 100)[:, None] + out * (.0030 + .0100 * np.exp(-((front - .60) / .20) ** 2) * (1 - toe) - .0018 * toe)[:, None]; P2 = K + down * (L * (.36 + .16 * toe))[:, None]
    level = np.ptp(O[:, 2]) < .02      # かかとの上がっていない平らな足：足の指が甲を抜けないように外へ出し、底の縁を下へ押さない
    if level: O[:, :2] += out[:, :2] * .0035; O[:, 2] = O[:, 2] * .2 + O[:, 2].min() * .8; P1 = P1 + out * .0035
    # 段：底の縁から口まで。口の縁取りのところに段を足す
    tr = q.get("trim", 4.5) / 1000; base = np.linspace(0, 1, 15) ** .92; R = []
    for i in range(n):
        dense = np.linspace(0, 1, 60)[:, None]; b = (1 - dense) ** 3 * O[i] + 3 * (1 - dense) ** 2 * dense * P1[i] + 3 * (1 - dense) * dense ** 2 * P2[i] + dense ** 3 * K[i]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(b, axis=0), axis=1))]; at = np.r_[base[:-1] * (s[-1] - tr - .0020), s[-1] - tr - .0020, s[-1] - tr - .0013, s[-1] - tr - .0006, s[-1] - tr, s[-1] - tr * .5, s[-1]]; R.append(np.stack([np.interp(at, s, b[:, k]) for k in range(3)], 1))
    P = np.stack(R, 1); rows = len(P)      # (段, 輪, 3)
    side = lambda N_: unit(N_ * [1, 1, 1] - np.array([0, 0, 1.]) * np.minimum(N_[:, 2:], 0) + 1e-9) if level else N_
    for _ in range(12):      # 足に当たる所を、まわりごとなだらかに外へ
        X = P.reshape(-1, 3); y, f = foot.near(X)[:2]; tn = side(foot.normal(f)); gap = ((X - y) * tn).sum(1).reshape(rows, n); near = np.linalg.norm(X - y, axis=1).reshape(rows, n) < .012; want = (.0014 - .0055 * np.clip((front - .34) / .2, 0, 1)[None]) * (not level) + .0034 * level; push = np.where(near, np.maximum(want - gap, 0), 0); push[0] = 0; push[-1] *= .3
        if push.max() < 1e-4: break
        g = gaussian_filter(push, (1.2, 1.6), mode=("nearest", "wrap")); P = P + tn.reshape(rows, n, 3) * np.maximum(g, push * .6)[..., None]
    P[1:-1] = P[1:-1] * .4 + .6 * np.stack([gaussian_filter(P[..., k], (.8, 1.2), mode=("nearest", "wrap")) for k in range(3)], -1)[1:-1]
    X = P.reshape(-1, 3); y, f = foot.near(X)[:2]; tn = side(foot.normal(f)); gap = ((X - y) * tn).sum(1); near = np.linalg.norm(X - y, axis=1) < .012; fix = np.where(near, np.maximum(np.tile(want[0], rows) - gap, 0), 0).reshape(rows, n); fix[0] = 0; fix[-1] = 0; P = P + tn.reshape(rows, n, 3) * np.maximum(gaussian_filter(fix, (.7, 1.), mode=("nearest", "wrap")), fix)[..., None]
    pal = {**dict(upper="#fbfbff", low="#e0e2f4", trim="#f1f1fb", line="#a7abd0", lining="#cfd1ea", sole="#a9afdc", under="#8b90c4", heel="#eceefa", heel_low="#c8cbe8", tip="#6e5f69"), **q.get("color", {})}; V_, T_, M_, C_, o = [], [], [], [], 0
    def add(X, F_, mat, col): nonlocal o; V_.append(X); T_.append(np.asarray(F_) + o); M_.append(np.full(len(F_), mat)); C_.append(np.broadcast_to(col, (len(X), 3)) + 0.); o += len(X)
    def loft(G, closed=True):      # (段, 輪, 3) → 三角。輪の外が表
        a, b = G.shape[:2]; i, j = np.meshgrid(np.arange(a - 1), np.arange(b if closed else b - 1), indexing="ij"); i, j = i.ravel(), j.ravel(); k = (j + 1) % b; return np.r_[np.c_[i * b + j, i * b + k, (i + 1) * b + k], np.c_[i * b + j, (i + 1) * b + k, (i + 1) * b + j]]
    def outward(X, F_, mid): x = X[F_]; s = (np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]) * (x.mean(1) - mid)).sum(); return F_ if s > 0 else F_[:, ::-1]
    mix = lambda a, b, t: lin(pal[a]) + (lin(pal[b]) - lin(pal[a])) * np.clip(t, 0, 1)[..., None]; ctr = P.reshape(-1, 3).mean(0); F_ = outward(P.reshape(-1, 3), loft(P), ctr); h = np.linspace(0, 1, rows)[:, None] + 0 * u; col = mix("low", "upper", h * 3.2) if "band" not in q else mix("low", "upper", (h - q["band"] * (.75 + .5 * front[None])) / .05 + .5); col[-5:-3] = lin(pal["line"]); col[-3:] = lin(pal["trim"]); col[-6] = col[-7]; add(P.reshape(-1, 3), F_, 0, col.reshape(-1, 3))
    # 裏：口から少し奥まで
    N = normals(P.reshape(-1, 3), F_).reshape(rows, n, 3); lc = q.get("laces")
    if lc:
        for e in np.linspace(lc.get("from", .55), .93, lc.get("count", 5)):
            r = e * (rows - 1); r0 = int(r); w_ = lc.get("wide", 5); j = np.arange(n // 2 - w_, n // 2 + w_ + 1); at = lambda A: A[r0, j] * (1 - r + r0) + A[min(r0 + 1, rows - 1), j] * (r - r0); s_ = np.linspace(-1, 1, len(j)); c_, nn = at(P), unit(at(N)); c_ = c_ + nn * (.0016 * (1 - s_ ** 8) - .0012 * s_ ** 8)[:, None]; tg = unit(np.gradient(c_, axis=0)); b_ = np.cross(nn, tg); h_ = np.linspace(0, 2 * np.pi, 8, endpoint=False); G = c_[:, None] + .0024 * np.cos(h_)[None, :, None] * b_[:, None] + .0013 * np.sin(h_)[None, :, None] * nn[:, None]; X = G.reshape(-1, 3); f = loft(G); g_ = (np.cross(X[f[:, 1]] - X[f[:, 0]], X[f[:, 2]] - X[f[:, 0]]) * (X[f].mean(1) - np.repeat(c_, 8, 0)[f[:, 0]])).sum(); add(X, f if g_ > 0 else f[:, ::-1], 0, lin(lc.get("color", "#ffffff")))
    I = np.concatenate([P[-1:], P[-1:] - N[-1:] * .0012 , P[-3:-2] - N[-3:-2] * .0015, P[-6:-5] - N[-6:-5] * .0015, P[-8:-7] - N[-8:-7] * .0016]); f = loft(I); X = I.reshape(-1, 3); f = f if (np.cross(X[f[:, 1]] - X[f[:, 0]], X[f[:, 2]] - X[f[:, 0]]) * (ctr - X[f].mean(1))).sum() > 0 else f[:, ::-1]; add(X, f, min(1, len(mats) - 1), lin(pal["lining"]))
    # 底：縁の輪 → 下の輪 → 左右をつないで閉じる
    s = q.get("sole", {}); fore, shank, ex = s.get("fore", 7.5) / 1000, s.get("shank", 2.5) / 1000, s.get("out", 1.6) / 1000; flat = O[:, 2].min(); th = shank + (fore - shank) * np.clip(1 - (O[:, 2] - flat) / .018, 0, 1) ** 1.2; floor = flat - fore; z3 = lambda A, z: np.c_[A[:, :2], z]; k = q.get("heel", {}); cut = k.get("top", -2.9) / 100; ex_ = (ex * np.clip((O[:, 0] - cut) / .012, 0, 1)  + .0001 * (O[:, 0] < cut))[:, None]; E = O + out * ex_; rn = np.clip((O[:, 0] - cut) / .03, 0, 1); low = np.maximum(O[:, 2] - th, floor); S = np.stack([z3(O - out * .0016, O[:, 2] + .0050), z3(E - out * .0002, O[:, 2] + .0006), z3(E, O[:, 2] - .0006), z3(E, low + .0034 * rn + .0012), z3(E - out * (.0006 + .0016 * rn)[:, None], low + .0004 + .0008 * rn), z3(E - out * (.0012 + .0034 * rn)[:, None], low)]); X = S.reshape(-1, 3); f = outward(X, loft(S), ctr - [0, 0, .01]); add(X, f, min(2, len(mats) - 1), np.where((X[:, :1] < cut), lin(pal["low"]), lin(pal["sole"]))); a = S[-1]; j = np.arange(1, n // 2); r = n - j; pts = a.copy(); quad = [[0, 1, n - 1]] + [x for k in range(1, n // 2 - 1) for x in ([k, k + 1, n - k], [k + 1, n - k - 1, n - k])] + [[n // 2 - 1, n // 2, n // 2 + 1]]; quad = np.array(quad); g = np.cross(pts[quad[:, 1]] - pts[quad[:, 0]], pts[quad[:, 2]] - pts[quad[:, 0]])[:, 2].sum(); add(pts, quad if g < 0 else quad[:, ::-1], min(2, len(mats) - 1), lin(pal["under"]))
    # かかと：底の後ろの形から、接地面の丸い四角へ
    ln, wd = (x / 100 for x in k.get("foot", [3.3, 3.3])); bk = O[:, 0].min(); w0 = O[np.abs(O[:, 0] - (bk + .032)).argsort()[:6]]; ym, hw = (w0[:, 1].max() + w0[:, 1].min()) / 2, np.ptp(w0[:, 1]) / 2 + ex * .6; ang = np.linspace(0, 2 * np.pi, 40, endpoint=False); sgn = lambda v, p: np.sign(v) * np.abs(v) ** p; bottom = lambda x: np.interp(x, *(lambda A: A[np.argsort(A[:, 0])].T)(np.c_[O[:, 0], O[:, 2] - th])); G, hue = [], []; rise = np.array([0, .050, .052, .064, .066, .12, .22, .36, .52, .70, .86, .9001, .9, 1.0])
    for v in np.sort(rise):
        e = 1 - (1 - v) ** 1.9; a0, a1 = bk - ex * .4 + k.get("back", 1.6) / 100 * (.35 * v + .65 * v ** 2.2) * 1., cut + (bk + k.get("back", 1.6) / 100 + ln - cut) * e; cx, rx = (a0 + a1) / 2, (a1 - a0) / 2; ry = hw + (wd / 2 - hw) * e; bk_ = np.clip(-np.cos(ang) * 1.6, 0, 1); rd = k.get("round", .8); x = cx + rx * sgn(np.cos(ang), .62 + rd * .38 * bk_); y = ym + ry * sgn(np.sin(ang), .72 + rd * .28 * bk_); x = np.where(np.cos(ang) > 0, np.minimum(x, a1 - .0022 * (1 - np.abs(np.sin(ang)))), x); zt = bottom(x) + .0045; inn = .0050 * np.clip(1 - v / .05, 0, 1) ** .6; x = x + np.sign(cx - x) * inn; y = y + np.sign(ym - y) * inn; G.append(np.stack([x, y, zt + (floor - zt) * v], 1)); hue.append(v)
    G = np.array(G); X = G.reshape(-1, 3); f = outward(X, loft(G), X.mean(0)); hue = np.repeat(hue, len(ang)); tip = (hue >= .9)[f].all(1); an = np.tile(ang, len(G)); base_ = mix("heel", "heel_low", np.clip((np.where(np.cos(an) < 0, np.abs(np.sin(2 * an)), 0) - .45) * 2.2, 0, 1) * .9 + hue * .15); base_[hue < .051] = lin(pal["low"]); base_[(hue > .051) & (hue < .065)] = lin(pal["line"]);      # 甲とかかとの境の縫い目
    dark = np.cos(np.tile(ang, len(G))) > .75; base_[dark] = lin(pal["sole"]); add(X, f[~tip], min(3, len(mats) - 1), base_); add(X, f[tip], min(4, len(mats) - 1), lin(pal["tip"])); r_ = G[-1]; tri = np.array([[0, i, i + 1] for i in range(1, len(ang) - 1)]); g = np.cross(r_[tri[:, 1]] - r_[tri[:, 0]], r_[tri[:, 2]] - r_[tri[:, 0]])[:, 2].sum(); add(r_, tri if g < 0 else tri[:, ::-1], min(4, len(mats) - 1), lin(pal["tip"]))
    W, U, M, C = np.concatenate(V_), np.concatenate(T_), np.concatenate(M_), np.concatenate(C_)
    if q.get("side"):      # 底の左右の縁を上げる
        h_ = n // 2; xs = np.linspace(O[:, 0].min() + .004, O[:, 0].max() * .86, 24); side_ = lambda Q: np.interp(xs, *(lambda A: A[np.argsort(A[:, 0])].T)(Q[:, :2])); ym_ = (side_(O[:h_ + 1]) + side_(np.r_[O[h_:], O[:1]])) / 2; xs, ym_ = np.r_[xs, O[h_, 0]], np.r_[ym_, O[h_, 1]]
        up2 = lambda A: q["side"] / 1000 * np.clip((A[..., 0] - cut - .03) / .05, 0, 1) * np.clip(np.abs(A[..., 1] - np.interp(A[..., 0], xs, ym_)) / .034, 0, 1.1) ** 2.2 * np.clip(1 - (A[..., 2] - floor) / .036, 0, 1); W[:, 2] += up2(W); P[..., 2] += up2(P)
    if q.get("spring"): xb, xt = O[:, 0].max() - .055, O[:, 0].max(); up_ = lambda A: np.clip((A[..., 0] - xb) / (xt - xb), 0, 1.1) ** 2 * q["spring"] / 1000; W[:, 2] += up_(W); P[..., 2] += up_(P)      # つま先の反り
    m_ = np.array([1, -1, 1.]); k = len(W); p = Part(name, np.r_[W, W * m_], np.r_[U, U[:, ::-1] + k], mats, np.r_[M, M]); nn = normals(W, U); p.N = np.r_[nn, nn * m_]; p.col = np.r_[C, C]; p.weld = weld(p.V, 2e-5); against.setdefault("rims", {})[name] = [P[-1].copy(), P[-1] * m_]; against.setdefault("face", {})[name] = (p.V, p.T[np.asarray(p.mat) == 0])
    for x in p.mats: x.vcol, x.color = True, (1, 1, 1)
    p.shoe = True; return p


INSIDE, NEAR, FAR = .0022, (-.022, .012), (.006, .030)      # 口の縁から肌まで、縁から見た下・上の範囲、当たりとみなすはみ出しの上限（ふつう・かかと側で縁が隠れている所）m。縁を隠していない肌まで深く押すと、かかとの上に筋が出る
BENDS = (("ankle_down55", (20., 38., 55.)), ("ankle_up20", (20.,)))


def grip(p):
    """すねの骨の分を、足の骨へ移す"""
    for sd in "LR":
        w = p.W.pop(f"LowerLeg.{sd}", None)
        if w is not None: p.W[f"Foot.{sd}"] = p.W.get(f"Foot.{sd}", 0) + w


def rim(R, up):
    """口の輪 (n, 3) と足の上向き → 中心・外向き (n, 3)・上向き。ヒールの口は後ろ上がりなので、口の面でなく足の上下で測る（面で測ると、後ろの「外」がすねを向く）"""
    c = R.mean(0); o = unit(np.cross(np.roll(R, -1, 0) - np.roll(R, 1, 0), up)); return c, o * np.sign(((R - c) * o).sum(1).mean()), up


def beside(V, R, c, o, n):
    """いちばん近い口の点の番号・縁からの高さ・縁より外へ出た量"""
    from scipy.spatial import cKDTree
    flat = lambda q: q - ((q - c) @ n)[:, None] * n; i = cKDTree(flat(R)).query(flat(V))[1]; d = V - R[i]; return i, (d * n).sum(1), (d * o[i]).sum(1), np.linalg.norm(d, axis=1)


def covered(V, T, R, o, n):
    """口の点ごとに、外の少し下から見て、肌の後ろに隠れているか（縁の上へかぶさるだけの肌は数えない）"""
    d = unit(o * .87 - n * .5) + 0.; return np.isfinite(Tree(V, T).ray(R + d * .0004, d, .02)[0])


def _spread(near, degree, groups, rounds):
    """補正の元から rounds 本の辺をたどって届く範囲。平均の分母には外の点も含める。"""
    from scipy.sparse.csgraph import dijkstra
    distance = dijkstra(near, indices=np.unique(groups), unweighted=True, limit=rounds, min_only=True)
    active = np.flatnonzero(np.isfinite(distance))
    local = near[active][:, active]
    row = np.searchsorted(active, groups)
    def spread(need):
        Q = np.zeros((len(active), 3))
        Q[row] = need
        L = np.linalg.norm(Q, axis=1)
        Z = Q.copy()
        for _ in range(rounds):
            Z = local @ Z / degree[active]
            k = np.linalg.norm(Z, axis=1) < L
            Z[k] = Q[k]
        out = np.zeros((near.shape[0], 3))
        out[active] = Z
        return out
    return spread


def settle(b, p, mouths, facing=None):
    """足首を曲げたとき、口の縁から外へはみ出す肌を、縁の裏へ収める。肌の補正 Pose.ankle_… に足す（立ち姿の形は変えない）。
    facing：靴の中へ引っ込める前の、肌の陰影の向き。口より上の見える肌はこちらへ戻し、まわりとならす（口のすぐ上に影の斑が出るため）"""
    from types import SimpleNamespace as NS
    from ..body import drive, fix, turn
    from ..core import stages
    f, r = b.face, b.rig
    plan, used = [], {}
    for sd, M in zip("LR", mouths):
        bends = []
        for name, angles in BENDS:
            key = f"Pose.{name}.{sd}"
            if key not in f.keys: continue
            used[key] = f.keys[key]
            for a in angles:
                D, P = r.fk(fix.pose_G(r, fix.poses()[name], a, sd), np.zeros((1, 3)))
                weights = drive(r, D)
                w = [(k, float(np.ravel(x)[0])) for k, x in weights.items() if k in f.keys and x[0] != 0]
                if dict(w).get(key, 0.) < .05: continue
                for k, _ in w: used[k] = f.keys[k]
                bends.append((key, D, P, w))
        plan.append((sd, M, bends))
    # 足首を動かすキーだけに絞る。服に合わせた後の肌と、合わせる前の向きの両方が必要。
    args = (f.V, f.T, f.weld, list(f.W.items()), f.N if facing is not None else None,
            used, p.V, list(p.W.items()), r.i, r.H, plan, facing)
    N, changed = stages.product("靴の履き口と足首", _settle, args)
    if facing is not None: f.N[:] = N
    if changed:
        f.keys.update(changed)
        s = NS(V=f.V, T=f.T, W=f.W, weld=f.weld, N=f.N, keys=changed)
        turn.set(b, part=s)
        f.nkeys = {k: x for k, x in (getattr(f, "nkeys", None) or {}).items() if k.rstrip("*") not in changed} | s.nkeys
    return list(changed)


def _settle(V0, faces, groups, skin_weights, N, keys, shoe, shoe_weights, indices, heads, plan, facing):
    from types import SimpleNamespace as NS
    from scipy.sparse import coo_matrix
    from scipy.spatial import cKDTree
    from ..body import turn
    f = NS(V=V0, T=faces, W=dict(skin_weights), N=None if N is None else N.copy(), keys=dict(keys))
    p = NS(V=shoe, W=dict(shoe_weights))
    r = NS(i=indices, H=heads)
    g = groups if groups is not None else weld(f.V, 1e-6)
    m = g.max() + 1; T = g[f.T]; E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); E = np.r_[E, E[:, ::-1]]
    near = coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), (m, m)).tocsr(); near.data[:] = 1; dg = np.maximum(np.asarray(near.sum(1)).ravel(), 1)[:, None]; tree = cKDTree(p.V); done = []
    for sd, M, bends in plan:
        ring = tree.query(M)[1]; foot = r.i[f"Foot.{sd}"]; low = np.flatnonzero(np.linalg.norm(f.V - M.mean(0), axis=1) < .13); own = lambda W, i: {k: w[i] for k, w in W.items() if (w[i] > 0).any()}
        turn_ = np.abs(((np.arange(len(ring)) / len(ring) + .5) % 1) - .5) * 2; skin, edge = NS(V=f.V[low], W=own(f.W, low)), NS(V=p.V[ring], W=own(p.W, ring)); _, h, d, _ = beside(skin.V, edge.V, *rim(edge.V, np.array([0, 0, 1.]))); up = low[h > -.004]; mine = d < .0025 + np.maximum(h, 0) * 1.6      # 立ち姿で口の内側にある肌だけ。甲の革の下は触らない
        if facing is not None:
            w = np.clip((h[h > -.004] + .004) / .004, 0, 1)[:, None]; f.N[up] = unit(f.N[up] * (1 - w) + facing[up] * w); q = np.zeros((m, 3)); np.add.at(q, g, f.N); q = first = unit(q); z = np.zeros((m, 1)); z[g[up], 0] = np.clip((.06 - h[h > -.004]) / .025, 0, 1)
            # z が 0 の行は初期値のまま。境界の隣からの寄与も元の列順で読む。
            active = np.flatnonzero(z[:, 0])
            rows = near[active]
            q = first.copy()
            stay = first[active] * (1 - z[active])
            for _ in range(30):
                q[active] = unit(rows @ q / dg[active]) * z[active] + stay
            f.N[up] = unit(q[g[up]])
        at = np.full(len(f.V), -1); at[low] = np.arange(len(low)); tri = at[f.T]; tri = tri[(tri >= 0).all(1)]
        spread = None
        for name, _ in BENDS * 2:      # 2周目は、ならした後に残った分
            key = f"Pose.{name}.{sd}"; need = np.zeros((len(low), 3))
            for target, D, P, weights in bends:
                if target != key: continue
                w = dict(weights)
                V, A = turn.skinned(skin, r, D, P, skin.V + sum((q * f.keys[k][low] for k, q in w.items() if k in f.keys), np.zeros_like(skin.V))); R = turn.skinned(edge, r, D, P, edge.V)[0]; c, o, n = rim(R, D[foot, 0] @ np.array([0, 0, 1.])); i, h, d, away = beside(V, R, c, o, n)
                e = np.where(mine & (h > NEAR[0]) & (h < NEAR[1]) & (away < .05), np.maximum(d + INSIDE - np.maximum(h, 0) * 1.5, 0), 0) * np.clip((h - NEAR[0]) / .006, 0, 1); seen = covered(V, tri, R, o, n); far = FAR[0] + (FAR[1] - FAR[0]) * (np.clip((.45 - turn_) / .15, 0, 1) * np.max([np.roll(seen, k) for k in range(-3, 4)], 0))[i]; e = e * np.clip((far * 1.5 - e) / (far * .5), 0, 1)
                x = np.linalg.solve(A, (-o[i] * e[:, None])[..., None])[..., 0] / w[key]; big = np.linalg.norm(x, axis=1) > np.linalg.norm(need, axis=1); need[big] = x[big]
            if np.abs(need).max(initial=0) < 1e-5: continue
            if spread is None: spread = _spread(near, dg, g[low], 24)
            Z = spread(need)
            f.keys[key] = f.keys[key] + Z[g]; done.append(key)
    return f.N, {k: f.keys[k] for k in done}
