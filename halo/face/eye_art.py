# Copyright (c) 2026 Lida
"""目の絵：瞳・上まつ毛・鼻の光を、数値から描く（look.json の iris.style が "deep"、lash.shape、nose.light）。
瞳の座標は瞳の半径 1（右が外側＝目尻、上が正）。まつ毛の座標は目の幅 1（右が目尻、上が正。瞳のまん中が (-0.08, -0.06) のあたり）"""
import numpy as np
from ..core.geom import ss


def _hex(c): return np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)], float)


def iris(q, n=1024):
    """濃い縁・上の影・楕円の瞳孔・下の明るい所・2つの光。戻り値 (n,n,3) uint8。左右の目で鏡に貼る（mirror）"""
    m = n * 2; a = (np.arange(m) + .5) / m * 2.08 - 1.04; u, v = np.meshgrid(a, -a); r = np.hypot(u, v); e = 2.08 / m; C = {k: _hex(c) for k, c in q["color"].items()}; soft = lambda d, w: np.clip(.5 - d / (w * e), 0, 1)[..., None]; mix = lambda I, c, w: I + (c - I) * w
    def oval(c, h, t=0.): x = np.cos(np.radians(t)) * (u - c[0]) + np.sin(np.radians(t)) * (v - c[1]); y = -np.sin(np.radians(t)) * (u - c[0]) + np.cos(np.radians(t)) * (v - c[1]); return (np.hypot(x / h[0], y / h[1]) - 1) * min(h)
    low = ss(q["shade"][0], q["shade"][1], -v)[..., None]; I = C["mid"] + (C["low"] - C["mid"]) * low                                            # 下ほど明るい
    for x, w in q.get("ray", []): I = mix(I, C["ray"], (np.exp(-((u - x) / w) ** 2) * ss(-.65, -.2, v))[..., None] * .55)      # 縦の淡い筋
    I = mix(I, C["glow"], soft(oval(*q["glow"][:2]), q["glow"][2]))
    for (top, side, p), col, w in ((q["arch2"], "band", q.get("arch_soft", [70, 26])[0]), (q["arch"], "dark", q.get("arch_soft", [70, 26])[1])): I = mix(I, C[col] + ((C["top"] - C[col]) * ss(.35, 1., v)[..., None] if col == "dark" else 0), soft(top - (top - side) * np.abs(u / .9) ** p - v, w))
    c, h = q["pupil"]; d = oval(c, h); I = mix(I, C["pupil"], soft(d, 10)); I = mix(I, C["pupil_top"], soft(oval([c[0], c[1] + h[1] * .35], [h[0] * .72, h[1] * .55]), 60) * soft(d, 10))
    c, h = q["spark"]; I = mix(I, C["white"], soft(oval(c, h), 8))
    w = q["ring"]; rim = w[1] + (w[0] - w[1]) * ss(-.95, -.35, v); I = mix(I, C["ring2"], soft(-(r - 1 + rim * 1.35), 40)); I = mix(I, C["ring"], soft(-(r - 1 + rim), 14))
    for c, h, t, s in q["white"]: I = mix(I, C["white"], soft(oval(c, h, t), s))
    return np.clip(I.reshape(n, 2, n, 2, 3).mean((1, 3)), 0, 255).round().astype(np.uint8)


def mirror(b, side="R"):
    """片方の瞳の絵を左右に返す（光の位置を、両目とも目頭側にそろえる）"""
    for n in b.find("iris", side): i = b.i(n); b.z[f"{i}_uv"] = b.z[f"{i}_uv"] * np.array([-1, 1], np.float32) + np.array([1, 0], np.float32)


def lash(E, q, L):
    """上まつ毛の形と塗りを差し替える。E: style.read の目、L: 絵 (h,w,3) 浮動小数。形は、下の縁がまぶたの線に重なる閉じた折れ線"""
    import cv2
    P = curve(q["shape"], q["sharp"]); g = E["uv"]; h, w = L.shape[:2]; E["lash"] = [P]; px = lambda p: (np.asarray(p) * g[:2] + g[2:]) * [w, h]; M = np.zeros((h, w), np.uint8); cv2.fillPoly(M, [px(P).round().astype(np.int32)], 255); M = cv2.dilate(M, np.ones((25, 25), np.uint8)) > 0; y, x = np.nonzero(M); p = (np.c_[(x + .5) / w, (y + .5) / h] - g[2:]) / g[:2]; c = {k: _hex(v) for k, v in q["paint"].items()}
    lo, hi = [np.interp(p[:, 0], *np.array(q[k], float).T) for k in ("low", "high")]; t = np.clip((p[:, 1] - lo) / np.maximum(hi - lo, .02), 0, 1); s = np.zeros(len(p))      # t：下の縁 0 → 上の縁 1
    for f, a, o in q.get("hair", ((5., .55, .3), (11., .3, 1.7), (19., .15, 4.1))): s += a * np.sin(f * (t + .10 * np.sin(4. * p[:, 0] + o)) + o)      # 毛の流れに沿った筋（細かさ, 強さ, ずれ）
    I = c["base"] + (c["streak"] - c["base"]) * (np.clip(s, 0, 1) ** 2 * ss(.05, .3, t) * (1 - ss(.75, 1., t)) * ss(-.52, -.2, p[:, 0]) * (1 - ss(.25, .5, p[:, 0])))[:, None]; I = I + (c["rim"] - I) * (1 - ss(.0, q.get("rim_wide", .16), t))[:, None] * .8; a, b_ = q["red"]; k = ss(a[0], a[1], p[:, 0]) * ss(b_[0], b_[1], -p[:, 1]); L[y, x] = I + (c["red"] - I) * k[:, None]; return L


def curve(P, sharp, n=7):
    """折れ線の点の間を、なめらかな曲線（Catmull-Rom）で埋める。sharp に書いた番号の点は、とがったまま残す"""
    P = np.asarray(P, float); m = len(P); o = []; S = set(sharp)
    for i in range(m):
        a, b, c, d = P[i - 1], P[i], P[(i + 1) % m], P[(i + 2) % m]; l = np.linalg.norm(c - b); t0 = (c - b) if i in S else (c - a) / 2; t1 = (c - b) if (i + 1) % m in S else (d - b) / 2; t0, t1 = (t * min(1, 1.2 * l / max(np.linalg.norm(t), 1e-9)) for t in (t0, t1)); t = np.arange(n)[:, None] / n; o.append((2 * t ** 3 - 3 * t ** 2 + 1) * b + (t ** 3 - 2 * t ** 2 + t) * t0 + (-2 * t ** 3 + 3 * t ** 2) * c + (t ** 3 - t ** 2) * t1)
    return np.concatenate(o)


def fill(b, grow=(.004, .009), out=.4):
    """白目を、目頭の側へ広げる。広げないと、目頭の上下のすき間から頭の奥が見える。grow 足す輪の、今の縁からの距離 m。目尻の側は out の割合だけ、面の続きへ曲げずに横へ張り出す（約3.5mm。悲しみの顔を斜め45度から見ると、奥の目で板の縁の外を光線が抜け、頭の奥が見えていた。面の続きへ伸ばすと光線と同じ向きになって効かない）。こめかみから出ないように、肌までの距離の6割で止める。外の輪ほど少し奥へ下げ、閉じたまぶたの前へ出ないようにする"""
    from ..core.geom import Tree
    from .gaze import ease, roll
    t = Tree(b.V(b.face), b.T(b.face))
    for sd, g in (("L", 1), ("R", -1)):
        for n in b.find("sclera", sd):
            V, T = b.V(n), b.T(n); e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); u, c = np.unique(np.sort(e, 1), axis=0, return_counts=True); one = {tuple(x) for x in u[c == 1]}; to = {int(a): int(d) for a, d in e if tuple(sorted((a, d))) in one}; r = [next(iter(to))]
            while to[r[-1]] != r[0]: r.append(to[r[-1]])
            r = np.array(r); m = V[r].mean(0); d = V[r][:, 1:] - m[1:]; d /= np.linalg.norm(d, axis=1, keepdims=True); w = ss(-.15, .45, -g * d[:, 0]); room = np.minimum(t.ray(V[r], np.c_[0 * d[:, 0], d])[0], .02) * .6; o = lambda q: np.minimum(out * q, room) * ss(.3, .7, g * d[:, 0]); A = lambda P: np.c_[np.ones(len(P)), P[:, 1] - m[1], P[:, 2] - m[2], (P[:, 1] - m[1]) ** 2, (P[:, 2] - m[2]) ** 2, (P[:, 1] - m[1]) * (P[:, 2] - m[2])]; f = np.linalg.lstsq(A(V), V[:, 0], rcond=None)[0]; X, F, last = [V], [T], r; k = len(r); j = (np.arange(k) + 1) % k
            for q in grow: P = V[r].copy(); P[:, 1:] += d * (q * w)[:, None]; P[:, 0] += (A(P) - A(V[r])) @ f - .22 * q * w; P[:, 1:] += d * o(q)[:, None]; P[:, 0] -= .15 * o(q); now = len(np.concatenate(X)) + np.arange(k); F += [np.c_[last[j], last, now], np.c_[last[j], now, now[j]]]; X.append(P); last = now
            i = b.i(n); uv = b.z[f"{i}_uv"]; at = np.r_[np.arange(len(V)), np.tile(r, len(grow))]; keys = {a: b.key(n, a)[at] for a in b.keys(n)}
            Y = np.concatenate(X); I = b.find("iris", sd)[0]; turn = ease(Y, b.V(I), r, np.arange(len(Y) - k, len(Y)))      # 視線では、瞳の下だけを回し、縁は止める
            for a in keys:
                if a.startswith("eyeLook"): keys[a] = roll(Y, turn, b.V(I), b.key(I, a))
            mat = b.p(n)["mats"][0]; b.drop([n]); b.add(n, np.concatenate(X), np.concatenate(F), mat, uv[at], keys)


def clear(b, gap=.0005, times=3, key=None, names=None):
    """上まつ毛の面の途中へ突き抜けた肌を、まつ毛を手前へ出して隠す（点は肌の上でも、目尻のように曲がりの強い所では、点と点の間で肌が前へ出る）。key を渡すと、その形（閉じた目など）で直し、形の動きの側へ入れる"""
    from .style import Skin
    sk = Skin(b, {key: 1.}) if key else Skin(b); W = np.array([[1, 1, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4], [1, 1, 0], [0, 1, 1], [1, 0, 1]], float); W /= W.sum(1, keepdims=True)
    for n in names or [n for sd in "LR" for n in b.find("lash", sd) if n.startswith("Lash.Upper")]:
        R, T = b.V(n), b.T(n); V = R + b.key(n, key) if key else R; X = V[:, 0].copy()
        for _ in range(times):
            P = np.einsum("ki,tic->tkc", W, V[T]); at = sk.x_at(P[..., 1].ravel(), P[..., 2].ravel()).reshape(P.shape[:2]); need = np.where(at > -5, at + gap - P[..., 0], 0).max(1); up = np.zeros(len(V)); [np.maximum.at(up, T[:, c], np.clip(need, 0, .002)) for c in range(3)]; V[:, 0] = np.minimum(V[:, 0] + up, X + .003)
        b.put(n, None, {key: V - R}) if key else b.put(n, V)


SHUT = ((-.12, .55), (0, .70), (.12, .95), (.2, 1.), (.55, 1.), (.75, .80), (.87, .55), (1., .40), (1.13, .31), (1.35, .31))      # 閉じた目で、まつ毛の高さに掛ける割合（目頭 0 → 目尻 1、その外）。開いた目では、縁が目尻へ向けて下がる分だけ毛先が高いので、閉じて縁が平らになったら縮める


def bow(b, m):
    """笑って閉じた目の、上へふくらむ弧の高さ。m 1 でもとのまま、0 でまばたきと同じ平らな線。高すぎる弧は、斜めから見るとゆがんで見える"""
    for n in b.names:
        for s in ("Left", "Right"):
            a, c = f"eyeBlink{s}", f"eyeBlinkSmile{s}"; K = b.keys(n)
            if a in K or c in K: z = np.zeros_like(b.V(n), float); b.put(n, None, {c: (1 - m) * (b.key(n, a) if a in K else z) + m * (b.key(n, c) if c in K else z)})


def _fit(X, A):
    """折れ線 A の大きさと位置 (k, o) を、網目の縁の点 X から求める：X ≒ A * k + o"""
    from scipy.spatial import cKDTree
    k = np.ptp(X, 0) / np.ptp(A, 0); o = X.min(0) - A.min(0) * k
    for _ in range(40):
        i = cKDTree(A * k + o).query(X)[1]
        for j in (0, 1): k[j], o[j] = np.linalg.lstsq(np.c_[A[i, j], np.ones(len(X))], X[:, j], rcond=None)[0]
    return k, o


def place(b, sd, q):
    """look.json の lash の座標 → 顔の (左右, 高さ) m。(倍率, 中心)"""
    n = next(n for n in b.find("lash", sd) if n.startswith("Lash.Upper")); V, T = b.V(n), b.T(n); E = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1); u, c = np.unique(E, axis=0, return_counts=True); i = np.unique(u[c == 1]); return _fit(np.c_[(1 if sd == "L" else -1) * (V[i, 1] - b.mid), V[i, 2]], curve(q["shape"], q["sharp"]))


def follow(V, T, shape, sharp, to, sharp_to, g=1, mid=0.):
    """まつ毛の網目（正面から見た形が、折れ線 shape で囲んだ面）を、同じ点の並びで描いた別の折れ線 to の形へ移す。→ 動く量 (n,2) の (左右, 高さ)。縁の点は折れ線の同じ所へ、中の点は縁の動きをなめらかに広げる"""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import splu
    A, Z = curve(shape, sharp), curve(to, sharp_to); X = np.c_[g * (V[:, 1] - mid), V[:, 2]]; E = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1); u, c = np.unique(E, axis=0, return_counts=True); B = np.unique(u[c == 1]); k, o = _fit(X[B], A); d = np.roll(A, -1, 0) - A
    P = (X[B] - o) / k; t = np.clip(((P[:, None] - A) * d).sum(2) / np.maximum((d * d).sum(1), 1e-12), 0, 1); e = np.linalg.norm(A + t[..., None] * d - P[:, None], axis=2); i = e.argmin(1); t = t[np.arange(len(B)), i][:, None]; G = Z[i] * (1 - t) + np.roll(Z, -1, 0)[i] * t; M = np.zeros_like(X); M[B] = G * k + o - X[B]
    n = len(V); W = coo_matrix((np.ones(2 * len(u)), (np.r_[u[:, 0], u[:, 1]], np.r_[u[:, 1], u[:, 0]])), shape=(n, n)).tocsr(); L = (diags(np.asarray(W.sum(1)).ravel()) - W).tocsc(); I = np.setdiff1d(np.arange(n), B)
    if len(I): M[I] = splu(L[I][:, I]).solve(-(L[I][:, B] @ M[B]))
    return M * [g, 1], float(np.linalg.norm(M[B] + X[B] - G * k - o, axis=1).max())


def lids(b, k=(.72, .62), curve=None, q=None):
    """まぶたが動く形での、上まつ毛の置き直し。目頭の毛先は、すぐ隣の縁と同じだけ動かす（目頭の点は動かないので、そのままだと毛先だけが上に残る）。まぶたの縁からの高さを保って（閉じた形では k 倍。まばたき・笑った目の順）、動いた縁の上へ並べる。1点ずつ縁に付けて動かすと、毛先と目尻のはねがつぶれて切れる。
    q（look.json の lash）に closed があれば、閉じた形は高さの割合で縮めず、絵から読んだ閉じた輪郭（blink まばたき・smile 笑った目。shape と同じ点の並び）へ移す。開いた形の毛先を縮めるだけだと、縁がささくれる"""
    from .style import Skin, loop
    f = b.face; V = b.V(f); rest = Skin(b); steps = (.25, .5, .75, 1.)
    for sd, g, side in (("L", 1, "Left"), ("R", -1, "Right")):
        i = loop(b, sd); P = V[i]; u = g * (P[:, 1] - b.mid); a, z = u.argmin(), u.argmax(); mid = np.interp(u, u[[a, z]], P[[a, z], 2]); up = P[:, 2] >= mid - 1e-6; up[[a, z]] = True; j = i[up][np.argsort(u[up])]; ur = g * (V[j, 1] - b.mid); names = [n for n in b.find("lash", sd) if n.startswith("Lash.Upper")]
        def rim(Q):      # 縁の線：(左右, 高さ, 端の外の傾き)
            x, h = g * (Q[:, 1] - b.mid), Q[:, 2]; o = np.argsort(x); x, h = x[o], h[o]; q = np.linspace(x[0], x[-1], 41); h = np.interp(q, x, h); h = np.convolve(np.pad(h, 2, "edge"), np.ones(5) / 5, "valid"); return q, h
        q0, h0 = rim(V[j])
        for key, m in ((f"eyeBlink{side}", k[0]), (f"eyeBlinkSmile{side}", k[1]), (f"eyeLidAngry{side}", 1.), (f"eyeLidSad{side}", 1.)):
            if key not in b.keys(f): continue
            q1, h1 = rim(V[j] + b.key(f, key)[j]); shut = key.startswith("eyeBlink"); s1 = float(np.clip((h1[-1] - h1[-6]) / (q1[-1] - q1[-6]), -.30, .20)) if shut else 0.; sk = {t: Skin(b, {key: t}) for t in steps}
            for n in names:
                R = b.V(n); x = g * (R[:, 1] - b.mid); h = R[:, 2] - np.interp(x, q0, h0); far = np.maximum(x - q0[-1], 0) / max((x - q0[-1]).max(), 1e-6); w = q0[-1] - q0[0]; c = q0[0] + .13 * w; inn = 1 - ss(q0[0] - .02 * w, q0[0] + .20 * w, x); xc = x + (np.maximum(x, c) - x) * inn * (.45 if key.startswith("eyeBlink") and "Smile" not in key else 1.); drop = np.interp(xc, q1, h1) - np.interp(xc, q0, h0) - (0. if shut else .0004); t_ = (x - q0[0]) / w; tuck = -.0022 * ss(.66, .90, t_) * (1 - ss(1.08, 1.25, t_)); h = np.where(h < 0, (h * (1 - ss(c - .20 * w, c + .14 * w, x)) + tuck) / m, h) * m * (np.interp((x - q0[0]) / w, *np.array(curve, float).T) if curve else 1 - .35 * far) if shut else h; to = np.interp(x, q0, h0) + drop + s1 * np.maximum(x - q1[-1], 0) + h; D = np.zeros_like(R); D[:, 2] = to - R[:, 2]
                if shut and q and "closed" in q: C = q["closed"]; D[:, 1:] = follow(R, b.T(n), q["shape"], q["sharp"], C["smile" if "Smile" in key else "blink"], C.get("sharp", q["sharp"]), g, b.mid)[0]
                lift = np.maximum(R[:, 0] - rest.x_at(R[:, 1], R[:, 2]), .0006); drawn = shut and q and "closed" in q; tail = ss(q0[-1] - .002, q0[-1] + .006, x + g * D[:, 1]) if drawn else 0.
                for t in steps[::-1]:
                    at = sk[t].x_at(R[:, 1] + t * D[:, 1], R[:, 2] + t * D[:, 2]); need = np.where(at > -5, at + np.clip(lift, .0010 if shut else .0006, .0016) * (1 - .5 * tail) - R[:, 0], -9.); D[:, 0] = need if t == 1. else np.maximum(D[:, 0], np.minimum(need / t, last + .0012 - .0009 * tail) if drawn else need / t); last = need if t == 1. else last      # 途中の形を肌の手前に保つための前出しは 1.2mm（目尻の先は 0.3mm）まで（それより出すと、閉じた目尻が顔から浮いて、斜めから輪郭の外へ出る）
                D[:, 0] = np.where(np.abs(D[:, 0]) < .05, D[:, 0], 0); b.put(n, None, {key: D})
            if shut: clear(b, key=key, names=names)
            if shut and q and "fold_blink" in q.get("closed", {}):      # 二重の線も、絵から読んだ閉じた目の線の上へ
                for n in [n for n in b.find("line", sd) if not n.startswith("Mouth") and key in b.keys(n)]:
                    R = b.V(n); D = np.zeros_like(R); C = np.array(q["closed"]["fold_smile" if "Smile" in key else "fold_blink"], float); k_, o_ = place(b, sd, q); C = C * k_ + o_; x = g * (R[:, 1] - b.mid); a_ = np.argsort(x); mid_ = np.array([R[np.abs(x - v) < .0012, 2].mean() for v in x]); s_ = (x - x.min()) / np.ptp(x); D[:, 1] = g * (np.interp(s_, (C[:, 0] - C[0, 0]) / np.ptp(C[:, 0]), C[:, 0]) - x); D[:, 2] = np.interp(s_, (C[:, 0] - C[0, 0]) / np.ptp(C[:, 0]), C[:, 1]) - mid_; lift = np.clip(R[:, 0] - rest.x_at(R[:, 1], R[:, 2]), .0009, .0014); D[:, 0] = np.max([(sk[t].x_at(R[:, 1] + t * D[:, 1], R[:, 2] + t * D[:, 2]) + lift - R[:, 0]) / t for t in steps], 0); b.put(n, None, {key: D})
            elif curve and shut and "Smile" not in key:      # まばたきでは、二重の線をまつ毛の近くまで下ろす
                for n in [n for n in b.find("line", sd) if not n.startswith("Mouth") and key in b.keys(n)]:
                    R = b.V(n); D = b.key(n, key); D[:, 2] -= .0022; lift = np.clip(R[:, 0] - rest.x_at(R[:, 1], R[:, 2]), .0004, .0012); D[:, 0] = np.max([(sk[t].x_at(R[:, 1] + t * D[:, 1], R[:, 2] + t * D[:, 2]) + lift - R[:, 0]) / t for t in steps], 0); b.put(n, None, {key: D})


def lower(b, least=.0002, most=.0012, tick=.15):
    """下まつ毛の線を、まぶたの下の縁と一緒に、太さと縁からの離れを保って動かす。点ごとに近くの肌へ付けると、線の下側ほど大きく動いて太さがつぶれ、半目で点々に見える（休み 0.6mm → 半分閉じて 0.2mm）。
    目尻側の短いまつ毛は、目を閉じるほど根元へ縮めて（閉じきって tick 倍）、上まつ毛の下へ隠す。least はこれより縁が動く形だけを直す m、most は途中の形を肌の手前に保つための前出しの上限 m。→ {形: 線のいちばん細い所の、休みに対する割合 [直す前, 後]}"""
    from .style import Skin, loop, weld
    f = b.face; V = b.V(f); rest = Skin(b); steps = (.25, .5, .75, 1.); rep = {}
    for sd, g in (("L", 1), ("R", -1)):
        i = loop(b, sd); P = V[i]; u = g * (P[:, 1] - b.mid); a, z = u.argmin(), u.argmax(); mid = np.interp(u, u[[a, z]], P[[a, z], 2]); low = P[:, 2] <= mid + 1e-6; low[[a, z]] = True; j = i[low][np.argsort(u[low])]; x0 = g * (V[j, 1] - b.mid)
        for n in [n for n in b.find("lash", sd) if n.startswith("Lash.Lower")]:
            R, T = b.V(n), b.T(n); x = g * (R[:, 1] - b.mid); lift = np.clip(R[:, 0] - rest.x_at(R[:, 1], R[:, 2]), .0002, .0010); lab = _parts(weld(R, 1e-5)[T], len(R))[weld(R, 1e-5)]; main = np.bincount(lab).argmax(); root, xm = R.copy(), x.copy()
            for q in np.unique(lab[lab != main]): k = np.flatnonzero(lab == q); root[k] = R[k[np.argmax(R[k, 2])]]; xm[k] = x[k[np.argmax(R[k, 2])]]      # 短いまつ毛は、根元の所の縁の動きで、1本まるごと動かす（目尻は縁の動きの差が大きく、点ごとだと縦に伸びる）
            thin = lambda D: _thin(R, D, T, x)
            for key in b.keys(n):
                if key not in b.keys(f) or key.startswith(("AFXF_", "Pose.")): continue
                M = b.key(f, key)[j]
                if np.abs(M[:, 1:]).max() < least: continue
                sm = lambda v: np.convolve(np.pad(np.interp(np.linspace(x0[0], x0[-1], 41), x0, v), 2, "edge"), np.ones(5) / 5, "valid"); q = np.linspace(x0[0], x0[-1], 41); D = np.stack([np.interp(xm, q, sm(M[:, c])) for c in range(3)], 1) + ((tick - 1) * (R - root) if key.startswith("eyeBlink") else 0.); last = None
                for t in steps[::-1]:
                    at = Skin(b, {key: t}).x_at(R[:, 1] + t * D[:, 1], R[:, 2] + t * D[:, 2]); need = np.where(at > -5, at + lift - R[:, 0], -9.); D[:, 0] = np.maximum(D[:, 0], need) if last is None else np.maximum(D[:, 0], np.minimum(need / t, last + most)); last = D[:, 0].copy() if last is None else last
                rep[key] = [round(thin(b.key(n, key)), 2), round(thin(D), 2)]; b.put(n, None, {key: D})
    return rep


def _parts(T, n):
    """面でつながった組の番号 (n,)"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    return connected_components(coo_matrix((np.ones(3 * len(T)), (T.ravel(), T[:, [1, 2, 0]].ravel())), (n, n)), directed=False)[1]


def _thin(R, D, T, x, n=24):
    """線の太さ（列ごとの上下の幅）の、休みに対する割合の、小さい方から1割の所。中央の、つながった線の範囲だけを見る"""
    from .style import weld
    lab = _parts(weld(R, 1e-5)[T], len(R))[weld(R, 1e-5)]
    k = lab == np.bincount(lab).argmax(); e = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0); e = e[k[e].all(1)]
    def wide(P):
        q = np.linspace(x[k].min(), x[k].max(), n + 2)[1:-1]; X = x + (P[:, 1] - R[:, 1]) * np.sign(R[:, 1].mean() or 1.); q = np.interp(q, np.sort(x[k]), X[k][np.argsort(x[k])]); o = []
        for v in q: a, c = e.T; h = (np.minimum(X[a], X[c]) <= v) & (np.maximum(X[a], X[c]) > v); a, c = a[h], c[h]; z = P[a, 2] + (P[c, 2] - P[a, 2]) * (v - X[a]) / (X[c] - X[a]); o.append(np.ptp(z) if len(z) > 1 else 0.)
        return np.array(o)
    w0, w1 = wide(R), wide(R + D); ok = w0 > .3 * w0.max(); return float(np.percentile(w1[ok] / w0[ok], 10))


MIX = np.array([[1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1], [1, 0, 1]], float) / np.array([3, 1, 1, 1, 2, 2, 2])[:, None]      # 面の中の、調べる7点
HALF = (.35, .55, .75, .9)      # 目頭のすき間を調べる、閉じぐあい


def half(b, over=.4, most=3., rounds=3, dry=False):
    """斜めから見た奥の目の、閉じかけの目頭。上まつ毛の帯は目玉より数mm手前にあるので、斜めでは帯が目の縁からずれ、帯の上に瞳の端がのぞく。のぞいた分だけ、帯の目頭の側を鼻の方へ伸ばす。
    開いた目・閉じきった目の形は変えたくないので、閉じかけの間だけ効く項目 AFXF_HalfBlink45・60_<L|R>（film/view.py）へ入れる。over は重ねる量、most は伸ばす上限 mm、dry は、いま入っている項目のまま測るだけ。→ {向き: のぞいた広さの最大 mm² [前, 後]}"""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    from ..core.geom import Tree
    from .fair import posed
    from .style import weld
    f = b.face; e = np.asarray(b.info["landmarks"]["eye"], float); rep = {}; Z, X = np.arange(-11., 9.1, .25), np.arange(-12., 16.1, .2)
    for tag, sg in (("L", 1), ("R", -1)):
        sd, g, side = ("R", -1, "Right") if sg > 0 else ("L", 1, "Left"); n = next((n for n in b.find("lash", sd) if n.startswith("Lash.Upper")), None); eye = [m for k in ("sclera", "iris", "cornea", "socket") for m in b.find(k, sd) if m in b.names and m != f] + [m for m in b.names if "LidShade" in m and m.endswith("." + sd)]; eye = list(dict.fromkeys(eye)); o = e * [1, g, 1]
        if n is None: continue
        C = b.V(f)[b.T(f)].mean(1); near = np.linalg.norm(C - o, axis=1) < .035; skin = b.T(f)[near]; NT = b.T(n); w_ = weld(b.V(n), 1e-5); E = np.unique(np.concatenate([w_[NT][:, [0, 1]], w_[NT][:, [1, 2]], w_[NT][:, [2, 0]]]), axis=0); m_ = w_.max() + 1
        def spread(up, times=6):      # 前へ出す量を、となりへなだらかに広げる（点ごとのままだと、帯の縁がギザギザになる）
            v = np.zeros(m_); np.maximum.at(v, w_, up); k = np.maximum(np.bincount(E.ravel(), minlength=m_), 1)
            for _ in range(times): v = np.maximum(v, (np.bincount(E[:, 0], v[E[:, 1]], m_) + np.bincount(E[:, 1], v[E[:, 0]], m_)) / k)
            return v[w_]
        for yaw in (45, 60):
            a = np.radians(yaw * sg); d = np.array([np.cos(a), np.sin(a), 0.]); r = -g * np.array([-np.sin(a), np.cos(a), 0.]); G = o + X[None, :, None] / 1e3 * r + Z[:, None, None] / 1e3 * [0, 0, 1.] + .05 * d; G = G.reshape(-1, 3); name = f"AFXF_HalfBlink{yaw}_{tag}"; add = b.key(n, name).astype(float) if dry and name in b.keys(n) else np.zeros_like(b.V(n), float); first = 0.
            def look(t, add):
                """閉じぐあい t の、高さごとの (のぞいた幅, 帯の目頭側の端)。のぞいた所 ＝ 同じ列の下に帯があるか、帯の先より高い所で、帯のすぐ鼻側に目玉が見える所"""
                x = {f"eyeBlink{side}": t}; N = posed(b, n, (yaw * sg, 0, 0), x) + add; F = posed(b, f, (yaw * sg, 0, 0), x); hits = [Tree(V, T).ray(G, np.broadcast_to(-d, G.shape))[0] for V, T in [(F, skin), (N, NT)] + [(posed(b, m, (yaw * sg, 0, 0), x), b.T(m)) for m in eye]]; H = np.stack(hits); w = np.where(np.isfinite(H.min(0)), H.argmin(0), -1).reshape(len(Z), len(X)); band = w == 1; most_ = lambda k_: np.array([X[k].max() if k.any() else np.nan for k in k_]); end = most_(band); s_, z_ = (N - o) @ r * 1e3, (N[:, 2] - o[2]) * 1e3; tip = z_[s_ > s_.max() - 3].min(); in_ = np.where(end > np.nanmax(end) - 3.5, end, 99.)[:, None]; see = most_((w >= 2) & (np.logical_or.accumulate(band, 0) | ((Z > tip + .5)[:, None] & (X > in_) & (X < in_ + 4)))); return np.where(np.isfinite(end) & np.isfinite(see) & (see - end < 4), np.maximum(see - end, 0), 0.), end, N, F, float(((w >= 2) & ((np.logical_or.accumulate(band, 0) & (X > np.nanmax(end) - 3)) if yaw <= 45 else ((Z > tip + .5)[:, None] & (X > in_) & (X < in_ + 4)))).sum() * .05)
            for c in range(rounds + 1):
                Q = [look(t, add) for t in HALF]; gap = np.max([q[0] for q in Q], 0); worst = max(q[4] for q in Q[:3]); first = worst if c == 0 else first; best = (worst, add.copy()) if c == 0 or worst < best[0] else best
                if c == rounds or gap.max() < .05 or dry: break
                s = np.where(gap > .05, gap + over, 0.); s = np.clip(gaussian_filter1d(maximum_filter1d(s, 9), 3.), 0, most)
                N, F, end = Q[1][2], Q[1][3], Q[1][1]; k = np.isfinite(end); u, z = (N - o) @ r * 1e3, (N[:, 2] - o[2]) * 1e3; wt = np.interp(z, Z, s) * (1 - ss(0, 10 * np.cos(np.radians(yaw)), np.interp(z, Z[k], end[k]) - u)); add += wt[:, None] * r / 1e3
                if yaw > 45: add += np.minimum(wt / max(wt.max(), 1e-9), 1)[:, None] * .003 * d; worst = max(look(t, add)[4] for t in HALF[:3]); best = (worst, add.copy()); break      # 深い斜めでは、帯の先が鼻筋と目玉の間に入り、点ごとに出す量を決めると縁が裂ける。一度に、なだらかに寄せて前へ出す
                add *= np.minimum(1, most / np.maximum(np.linalg.norm(add, axis=1) * 1e3, 1e-9))[:, None]
                deep = .003 if yaw <= 45 else .0015; moved = NT[(np.linalg.norm(add, axis=1) > 1e-5)[NT].any(1)]
                for t, (_, _, _, F, _) in zip(HALF, Q):      # 伸ばした先が肌や目玉へ沈む所（面の途中も）だけ、見ている側へ出す。鼻筋の陰に隠れる所（deep より深い）は、隠れたままでよい
                    N0 = posed(b, n, (yaw * sg, 0, 0), {f"eyeBlink{side}": t}); at = lambda V: np.einsum("ki,tic->tkc", MIX, V[moved]); P0, P = at(N0), at(N0 + add); need = 0.
                    for V_, T_, lim in [(F, skin, deep)] + [(posed(b, m, (yaw * sg, 0, 0), {f"eyeBlink{side}": t}), b.T(m), .004) for m in eye]:
                        tr = Tree(V_, T_); q0, q1 = (np.where(np.isfinite(h), .03 - h + .0004, 0.).reshape(P.shape[:2]) for h in (tr.ray(p_.reshape(-1, 3) + .03 * d, np.broadcast_to(-d, (P.shape[0] * P.shape[1], 3)))[0] for p_ in (P0, P))); need = np.maximum(need, np.where((q1 > 0) & (q1 < lim) & (q0 < .0004), q1, 0.))      # 動かす前から隠れていた所は、そのまま
                    need = need.max(1); up = np.zeros(len(N0)); [np.maximum.at(up, moved[:, c_], need) for c_ in range(3)]; add += np.minimum(spread(up), np.maximum(.0035 - add @ d, 0))[:, None] * d
            worst, add = best
            rep[f"{yaw}{tag}"] = [round(first, 2), round(worst, 2)]
            if not dry and np.abs(add).max() > 1e-6: b.put(n, None, {name: add})
    return rep


def light(b, q, name="Nose.Light", at=None):
    """鼻すじの白い光を、肌のすぐ上の小さな面で置く。値は目からあごまでの長さに対する比：up 鼻先（at を渡すと、その高さ m）からの高さ、size 半分の (横, 縦)、lift 浮き m"""
    from .style import Skin
    L = b.info["landmarks"]; f = b.face; sk = Skin(b); u = b.unit; m, k = 6, 28; t = np.linspace(0, 2 * np.pi, k, endpoint=False); e = np.concatenate([[[0, 0]]] + [i / m * np.stack([np.cos(t), np.sin(t)], 1) for i in range(1, m + 1)]); e = e * [1, 1] * np.where(e[:, 1:] > 0, [[1, 1.25]], [[1, .85]]); y, z = b.mid + e[:, 0] * q["size"][0] * u, (L["nose"][2] if at is None else at) + (q["up"] + e[:, 1] * q["size"][1]) * u; V = sk.front(y, z, 0.); W = sk.bary(V); i = np.arange(k); T = [np.stack([0 * i, 1 + i, 1 + (i + 1) % k], 1)]
    for r in range(m - 1): o = 1 + r * k; a_, b_, c_, d_ = o + i, o + k + i, o + k + (i + 1) % k, o + (i + 1) % k; T += [np.stack([a_, b_, c_], 1), np.stack([a_, c_, d_], 1)]
    K = {n: sum(w[:, None] * b.key(f, n)[j] for w, j in W) for n in b.keys(f)}; V[:, 0] += q["lift"]; b.material(name, "glint", color=(*q.get("color", [1., 1., 1.]), 1.)); b.add(name, V, np.concatenate(T), name, 0 * V[:, 1:], K)


def hold(b, over=.5, dry=False):
    """奥の目の、目尻のまつ毛と目の間のすき間をふさぐ。斜め60度を過ぎると、まつ毛の帯が目のくぼみの縁から離れて、背景が細く抜けて見える。離れた分だけ、帯を目の側へ寄せる（項目 AFXF_Design60・90）。over は重ねる量 mm、dry は測るだけ。→ {向き: 寄せた最大 mm}"""
    from .fair import posed
    from scipy.ndimage import gaussian_filter1d
    f = b.face; T = b.T(f); C = b.V(f)[T].mean(1); e = np.asarray(b.info["landmarks"]["eye"], float); rep = {}; H = np.arange(-9., 9.1, .5)
    for tag, sg in (("L", 1), ("R", -1)):
        sd = "R" if sg > 0 else "L"; g = -sg; n = next((n for n in b.find("lash", sd) if n.startswith("Lash.Upper")), None); near = T[(np.abs(C[:, 2] - e[2]) < .016) & (g * (C[:, 1] - b.mid) > 0) & (C[:, 0] > e[0] - .06)]
        if n is None: continue
        LT = b.T(n); u = g * (b.V(n)[:, 1] - b.mid); far = ss(e[1] + .004, e[1] + .013, u); shift = {}; o = e * [1, g, 1]
        def line(V, F, r, most):
            X, Y = (V - o) @ r * 1e3, (V[:, 2] - o[2]) * 1e3; E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]); A, B = E.T; out = np.full(len(H), np.nan)
            for j, h in enumerate(H):
                k = np.flatnonzero((np.minimum(Y[A], Y[B]) <= h) & (np.maximum(Y[A], Y[B]) > h))
                if len(k): t = (h - Y[A[k]]) / (Y[B[k]] - Y[A[k]]); x = X[A[k]] * (1 - t) + X[B[k]] * t; out[j] = x.max() if most else x.min()
            return out
        outer = LT[(far[LT] > .3).all(1)]
        for yaw in (60, 69):
            a = np.radians(yaw); r = np.array([np.sin(a), sg * -np.cos(a), 0.]); r = r if r[1] * g > 0 else -r; r = np.array([np.sin(a), g * np.cos(a), 0.]); gap = line(posed(b, n, (yaw * sg, 0, 0)), outer, r, False) - line(posed(b, f, (yaw * sg, 0, 0)), near, r, True); ok = np.isfinite(gap); s = np.where(gap > -over, gap + over, 0.); shift[yaw] = gaussian_filter1d(np.maximum(np.interp(H, H[ok], s[ok]), 0), 2.), r
        s60, r60 = shift[60]; s69, r69 = shift[69]; s90 = np.maximum((s69 - .7 * s60) / .3, 0); y = (b.V(n)[:, 2] - o[2]) * 1e3; rep[f"60{tag}"], rep[f"90{tag}"] = round(float(s60.max()), 2), round(float(s90.max()), 2)
        for k, s, r in () if dry else ((f"AFXF_Design60_{tag}", s60, r60), (f"AFXF_Design90_{tag}", s90, r69)): b.put(n, None, {k: (b.key(n, k) if k in b.keys(n) else 0) - (np.interp(y, H, s) * far)[:, None] * r / 1e3})
    return rep
