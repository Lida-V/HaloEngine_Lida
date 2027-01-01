# Copyright (c) 2026 Lida
"""顔の部品（眼球・まつ毛・眉・歯・舌・耳）と頭の UV を、目印と寸法から作り、素体として保存する。
  p = parts.build(h, b.face_marks)     h は blank.head の戻り値 → {部品名: Part}（骨格の座標）
  parts.save(b, h, "名前")             b は halo.body の Body。体とつなぎ、部品ごと assets/base/<名前>/ へ書く
部品の動きは、付いている相手（まぶたの縁・肌・下あご・眼球）の動きから決める。どの長さも頭の高さ h に対する比。"""
import json
import numpy as np
from ..core.geom import Material, Part, ROOT, Tree, ss, unit, lin
from ..core.plane import cross2
from ..core import roles
from . import blank as B, expr as E, oral
LOOK = dict(In=.60, Out=.48, Up=.49, Down=.49)   # 視線の項目が 1 のとき、瞳の中心が動く長さ。目の開きの半分に対する割合（仮の値）
LIFT = dict(sclera=-.0060, iris=-.0042, cornea=-.0026, glint=-.0020, shade=.0020)   # 眼球の面からの浮き。動きは直線の足し算で、途中は球面より内側を通るので、その分の間を空ける
# 色と透け具合は仮の値（設定画が決まってから決め直す）
COLOR = {"Sclera": "#f6f2f6", "Iris": "#ffffff", "Cornea": "#ffffff", "Glint": "#ffffff", "LidShade": "#3a2a40", "Lash.Upper": "#2a1a26", "Lash.Lower": "#5a3a44", "Lash.Fold": "#a06a68", "Mouth.Line": "#a06a68", "Brow": "#6b4a4a", "Teeth.Upper": "#fbf7f4", "Teeth.Lower": "#f3ece9", "Mouth.Tongue": "#d9727c", "Oral.Inner": "#8c3a42", "Socket.Lid": "#e9b9ac", "Skin.Head": None}
ROLE = {"Skin.Body": "skin", "Skin.Head": "skin", "Socket.Lid": "socket", "Sclera": "sclera", "Iris": "iris", "Cornea": "cornea", "Glint": "glint", "LidShade": "lid_shade", "Lash.Upper": "lash", "Lash.Lower": "lash", "Lash.Fold": "line", "Mouth.Line": "line", "Brow": "brow", "Oral.Inner": "oral", "Teeth.Upper": "teeth", "Teeth.Lower": "teeth", "Mouth.Tongue": "tongue"}   # 材質の役割（base.json の roles）
ALPHA = {"Cornea": .02, "LidShade": .3}
WALL = .07         # 目の奥の壁の深さ
tri = B.tri


class Stick:
    """肌に貼り付く点。肌のいちばん近い面の動きに付いて行く"""
    def __init__(s, h, mix=None):
        k = h.patch < 10; s.h = h; s.T = tri(h.F[k]); s.V = h.posed(mix or {}); s.tree = Tree(s.V, s.T); n = np.cross(s.V[s.T[:, 1]] - s.V[s.T[:, 0]], s.V[s.T[:, 2]] - s.V[s.T[:, 0]]); s.N = np.zeros_like(s.V); [np.add.at(s.N, s.T[:, i], n) for i in range(3)]; s.N = unit(s.N)
    def bary(s, P):
        X, t = s.tree.near(P); A, B_, C = (s.V[s.T[t, i]] for i in range(3)); N = np.cross(B_ - A, C - A); q = np.maximum((N * N).sum(1), 1e-18); u = (np.cross(C - B_, X - B_) * N).sum(1) / q; v = (np.cross(A - C, X - C) * N).sum(1) / q; w = np.clip(np.stack([u, v, 1 - u - v], 1), 0, 1); return X, t, w / w.sum(1, keepdims=True)
    def front(s, y, z, lift):
        """正面から見た (y,z) の肌の上、lift だけ浮かせた点"""
        O = np.stack([np.full(len(y), s.V[:, 0].max() + .1), y, z], 1); x, _ = s.tree.ray(O, np.broadcast_to([-1., 0, 0], O.shape)); P = O.copy(); P[:, 0] -= x; bad = ~np.isfinite(x)
        if bad.any(): P[bad, 0] = s.V[:, 0].max() - .02; P[bad] = s.bary(P[bad])[0]
        X, t, w = s.bary(P); return X + (s.N[s.T[t]] * w[..., None]).sum(1) * lift
    def keys(s, P, names=None):
        _, t, w = s.bary(P); o = {}
        for k in names or s.h.keys:
            d = (s.h.keys[k][s.T[t]] * w[..., None]).sum(1)
            if np.abs(d).max() > 1e-6: o[k] = d
        return o


def above(V, K, rows, steps, lift):
    """貼り物の点 rows を、表情の途中でも肌より lift 以上手前に置く。V: 休止の点、K: {項目: 動き}、steps: [(項目, 強さ, その強さの Stick)]。
    前後（x）だけを、休止の位置と動きの両方へ分けて直す"""
    Q = [(k, t, st.front(V[rows, 1] + t * K[k][rows, 1], V[rows, 2] + t * K[k][rows, 2], 0.)[:, 0] + lift) for k, t, st in steps]; x = V[rows, 0].copy(); D = {k: K[k][rows, 0].copy() for k in {k for k, _, _ in steps}}
    for _ in range(40):
        for k, t, q in Q: e = np.clip(q - (x + t * D[k]), 0, None); w = e / ((1 - t) ** 2 + t ** 2); x += w * (1 - t); D[k] += w * (2 * t - 1)
    V[rows, 0] = x
    for k, d in D.items(): K[k][rows, 0] = d


def grid(n, m, flip=False, wrap=False):
    """n×m の点の四角 → 三角。wrap は m の向きに閉じる"""
    k = np.arange(n * m).reshape(n, m); a = k if not wrap else np.c_[k, k[:, :1]]; q = np.stack([a[:-1, :-1], a[1:, :-1], a[1:, 1:], a[:-1, 1:]], -1).reshape(-1, 4); return tri(q[:, ::-1] if flip else q)


def tube(P):
    """(列, 断面の点, 3) の、両端を閉じた管。断面は外から見て左回り"""
    n, m = P.shape[:2]; T = grid(n, m, wrap=True); c = np.array([[0, i, i + 1] for i in range(1, m - 1)]); T = np.concatenate([T, c, c[:, ::-1] + (n - 1) * m]); V = P.reshape(-1, 3); a, b, d = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]; return V, T if np.einsum("ij,ij->", a, np.cross(b, d)) - np.einsum("j,ij->", V.mean(0), np.cross(b - a, d - a)) > 0 else T[:, ::-1]


def part(name, V, T, mat, keys=None, uv=None, bone="Head"):
    c = COLOR[mat]; col = tuple(lin(c)) if c else (1., .80, .70); r = ROLE[mat]; m = Material(mat, col, "skin" if r == "skin" else "flat", ink=0. if r in roles.NOLINE else 1., alpha=ALPHA.get(mat, 1.)); m.kind = r; return Part(name, V, T, [m], uv=np.zeros((len(V), 2)) if uv is None else uv, col=np.ones((len(V), 3)), ink=np.ones(len(V)), W={bone: np.ones(len(V))}, keys={k: v for k, v in (keys or {}).items() if np.abs(v).max() > 1e-7})


def iris_image(n=512):
    """瞳の明暗の絵 (n,n,3) uint8。色は設計値から掛ける（暗い所 → 濃い色、明るい所 → 明るい色）"""
    v, u = np.mgrid[0:n, 0:n] / (n - 1) * 2 - 1; r = np.hypot(u, v); a = np.arctan2(v, u); l = .40 + .26 * ss(-.5, .95, v) - .20 * ss(.1, -.9, v)   # 上が暗く、下が明るい
    ray = .5 + .5 * np.sin(a * 46 + 2.1 * np.sin(a * 7)); l += (ray - .5) * .10 * ss(.40, .60, r) * (1 - ss(.80, .92, r)); l += .10 * np.exp(-((r - .52) / .07) ** 2) * ss(-.1, .7, v); l = l * (1 - ss(.86, .95, r)) + .10 * ss(.86, .95, r); p = 1 - ss(.27, .33, np.hypot(u, v * .88)); l = l * (1 - p) + .03 * p; return np.repeat((np.clip(l, 0, 1) * 255).round().astype(np.uint8)[..., None], 3, 2)


def cap(c, R, mid, half, more, n=40, m=10):
    """白目：球の前の面。開き（中心 mid・半径 half の楕円）を覆い、視線で回しても端が見えないように、角度 more だけ広げる"""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False); q = np.stack([0 * t, half[1] * np.cos(t), half[2] * np.sin(t)], 1) + [0, *(mid - c)[1:]]; q *= np.minimum(1, .97 * R / np.linalg.norm(q, axis=1))[:, None]; q[:, 0] = np.sqrt(R ** 2 - (q ** 2).sum(1)); a = (mid - c) * [0, 1, 1]; a[0] = np.sqrt(max(R ** 2 - a @ a, 0)); a = unit(a); q = unit(q); w = np.arccos(np.clip(q @ a, -1, 1)); s = unit(q - (q @ a)[:, None] * a); r = np.arange(1, m + 1)[:, None] / m * np.minimum(w + more, np.radians(100)); V = c + R * np.concatenate([a[None], (np.cos(r)[..., None] * a + np.sin(r)[..., None] * s).reshape(-1, 3)])
    k = np.arange(n); T = [np.stack([0 * k, 1 + k, 1 + (k + 1) % n], 1)] + [tri(np.stack([1 + i * n + k, 1 + (i + 1) * n + k, 1 + (i + 1) * n + (k + 1) % n, 1 + i * n + (k + 1) % n], 1)) for i in range(m - 1)]; e = np.repeat(np.arange(1, m + 1) / m, n)
    return V, np.concatenate(T), np.concatenate([[[.5, .5]], .5 + .49 * np.stack([e * np.cos(np.tile(t, m)), -e * np.sin(np.tile(t, m))], 1)])


def look_angles(h):
    """視線の項目が 1 のときの瞳の角度（度）。base.json の "look" に書き、halo-film が読む"""
    p = h.rim0["L"]; w, z = np.ptp(p[:, 1:], axis=0) / 2; R = h.ball["L"][1]; return {k: round(float(np.degrees(np.arcsin(min(v * (w if k in ("In", "Out") else z) / R, .6)))), 1) for k, v in LOOK.items()}


def eyes(h):
    H = h.h; o = {}; deg = look_angles(h)
    for sd, sg, side in (("L", 1, "Left"), ("R", -1, "Right")):
        c, R = h.ball[sd]; p = h.rim0[sd]; a, b = p.min(0), p.max(0); mid, half = (a + b) / 2, (b - a) / 2; y0, z0 = mid[1] - sg * .08 * half[1], mid[2] - .02 * half[2]
        def disk(ry, rz, lift, y=y0, z=z0, n=32, m=6):
            t = np.linspace(0, 2 * np.pi, n, endpoint=False); r = np.arange(1, m + 1) / m; Y = np.r_[y, (y + ry * r[:, None] * np.cos(t)).ravel()]; Z = np.r_[z, (z + rz * r[:, None] * np.sin(t)).ravel()]; V = np.stack([B._on((c, R), Y, Z, lift * H), Y, Z], 1); k = np.arange(n); T = [np.stack([0 * k, 1 + k, 1 + (k + 1) % n], 1)]
            for i in range(m - 1): q = 1 + i * n; T.append(tri(np.stack([q + k, q + n + k, q + n + (k + 1) % n, q + (k + 1) % n], 1)))
            return V, np.concatenate(T), np.stack([.5 + (Y - y) / ry / 2 * .985, .5 - (Z - z) / rz / 2 * .985], 1)
        def look(V):   # 眼球の中心のまわりに回す。動きは位置の一次式なので、目の層の全部に掛ければ、どの強さを足し合わせても前後の順が変わらない
            K = {}
            for n, (ax, s) in dict(In=(2, -sg), Out=(2, sg), Up=(1, -1), Down=(1, 1)).items(): t = np.radians(deg[n]) * s; e = np.zeros(3); e[ax] = 1; d = V - c; K[f"eyeLook{n}{side}"] = d * (np.cos(t) - 1) + np.cross(e, d) * np.sin(t) + np.outer(d @ e, e) * (1 - np.cos(t))
            return K
        V, T, u = cap(c, R + LIFT["sclera"] * H, mid, half * B.CAP, np.radians(np.hypot(max(deg["In"], deg["Out"]), max(deg["Up"], deg["Down"])) + 3)); o[f"L1 | Sclera.{sd}"] = part(f"L1 | Sclera.{sd}", V, T, "Sclera", look(V), u); ry, rz = min(.62 * half[2] * 1.62, .62 * half[1]), half[2] * 1.10
        if getattr(h, "iris", None) is not None: y0, z0, ry, rz = h.iris * [sg, 1, 1, 1]   # 絵から読んだ瞳の場所と大きさ
        for n, m, k in (("L1 | Iris", "Iris", "iris"), ("L2 | Cornea", "Cornea", "cornea")): V, T, u = disk(ry, rz, LIFT[k], y0, z0); o[f"{n}.{sd}"] = part(f"{n}.{sd}", V, T, m, look(V), u)
        for n, dy, dz, r in (("L4 | Glint", -.36, .42, .20), ("L4 | Glint.small", .34, -.40, .10)): V, T, u = disk(r * ry, r * rz * 1.15, LIFT["glint"], y0 + dy * ry, z0 + dz * rz, 16, 2); K = look(V); o[f"{n}.{sd}"] = part(f"{n}.{sd}", V, T, "Glint", K, u)
        # 目の奥の壁：まぶたの裏の縁からまっすぐ奥へ。横から見たとき、まぶたと白目のすき間から頭の中が見えないように
        i = h.back[sd][1]; q = h.V[i]; n = len(i); V = np.concatenate([q, q - [WALL * H, 0, 0]]); T = grid(2, n, wrap=True); d = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); T = T if ((V[T].mean(1) - mid) * d)[:, 1:].sum() < 0 else T[:, ::-1]; o[f"Socket.{sd}"] = part(f"Socket.{sd}", V, T, "Socket.Lid", {k: np.concatenate([v[i], v[i]]) for k, v in h.keys.items()})
        # 上まぶたの影：縁の少し奥から、開きの 2 割下まで
        i, q, k0, k1 = upper(h, sd); s = q * [0, 1, 1]; top = s + np.c_[0 * s[:, 0], 0 * s[:, 0], np.full(len(s), .003 * H)]; w = np.sin(np.pi * np.linspace(.04, .96, len(s))) ** .5; drop = (.40 * half[2] * w)[:, None] * [[0, 0, -1.]]; X = np.stack([top, top + drop], 1).reshape(-1, 3); on = lambda P: B._on((c, R), P[:, 1], P[:, 2], LIFT["shade"] * H); X[:, 0] = on(X); K = {}
        for k in [f"{n}{side}" for n in LIDS]:
            D = h.keys[k][i] * [0, 1, 1]
            if "Sad" in k: e = np.argsort(np.abs(s[:, 1]))[::-1]; D[e[:2]] = D[e[2]]      # 目尻を下げる動きでは、帯の細い端をまとめて動かす（1点ずつ動かすと、端の三角が裏返る）
            Y = X + np.stack([D, D if "Blink" not in k else D - drop * .85], 1).reshape(-1, 3); Y[:, 0] = on(Y) + (.0042 * H if "Blink" in k else 0); K[k] = Y - X
        o[f"L3 | LidShade.{sd}"] = part(f"L3 | LidShade.{sd}", X, face_front(X, grid(len(s), 2)), "LidShade", K)
    return o


def face_front(V, T): return T if np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])[:, 0].sum() > 0 else T[:, ::-1]


def upper(h, sd, low=False):
    """上（low で下）まぶたの縁を、目頭から目尻へ → (点の番号, 位置, 目頭, 目尻)"""
    r = h.eye[sd]; p = h.V[r]; n = len(r); a, b = B._ends(p); a, b = (a, b) if sd == "L" else (b, a); f = (a + np.arange((b - a) % n + 1)) % n; g = (a - np.arange((a - b) % n + 1)) % n; f, g = (f, g) if p[f, 2].mean() > p[g, 2].mean() else (g, f); k = g if low else f; return r[k], p[k], r[a], r[b]


LIDS = ("eyeBlink", "eyeSquint", "eyeWide", "eyeLookDown", "eyeLookUp", "eyeBlinkSmile", "eyeLidAngry", "eyeLidSad")      # まぶたが動く項目（先頭はまばたき）


def lashes(h, st):
    H = h.h; o = {}; posed = {k: Stick(h, {f"{k}Left": 1., f"{k}Right": 1.}) for k in LIDS}; part_way = {t: Stick(h, {"eyeBlinkLeft": t, "eyeBlinkRight": t}) for t in (.25, .5, .625, .75, .85)}
    for sd, sg, side in (("L", 1, "Left"), ("R", -1, "Right")):
        eye = [f"{k}{side}" for k in LIDS]; i, p, _, _ = upper(h, sd); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; k = max(int(np.searchsorted(t / t[-1], .87)), 4); i, p, t = i[:k], p[:k], t[:k] / t[k - 1]   # 目尻のまるみに入る手前まで
        # 上まつ毛：縁に沿う三角の断面。目尻で外へはねる
        d = np.gradient(p[:, 1:], axis=0); n = np.stack([-d[:, 1], d[:, 0]], 1) * sg; n /= np.linalg.norm(n, axis=1, keepdims=True); w = ss(0, .55, t) ** .8; thick = (.004 + .014 * w) * H; fwd = (.004 + .012 * w) * H
        root = p + np.c_[np.full(len(p), .0024 * H), -n * .0006 * H]; tip = p + np.c_[fwd, n * (thick * .62)[:, None] + np.c_[sg * .010 * w ** 3 * (1 - .9 * ss(.70, 1, t)) * H, 0 * w]]; back = p + np.c_[0 * t, n * thick[:, None]]; back[:, 0] = np.maximum(st.front(back[:, 1], back[:, 2], .0022 * H)[:, 0], p[:, 0] - .004 * H)
        tip[:, 0] = np.maximum(tip[:, 0], np.maximum(back[:, 0], root[:, 0]) + .0020 * H)
        W = []; e0, e2 = root[-1], back[-1]; g = np.r_[sg, -.30]   # 目尻のはね：外へ細く伸びる
        for q in (.35, .70, 1.): c = e0[1:] + g * q * .034 * H + np.r_[0, .012 * H * q * q]; v = c + (e2 - e0)[1:] * (1 - q) ** .8 + np.r_[0, .0006 * H]; a = st.front(np.r_[c[0], v[0]], np.r_[c[1], v[1]], .0030 * H); W.append(np.stack([a[0], a.mean(0) + [(1 - q) * fwd[-1] + .0010 * H, 0, 0], a[1]]))
        P = np.concatenate([np.stack([root, tip, back], 1), np.array(W)]); V, T = tube(P); K = {}
        for k in eye:
            D = h.keys[k][i]; a = np.stack([D, D, D], 1); w = np.array(W); on = posed[k[:-len(side)]]
            if "Blink" in k: a[:, 1] += np.c_[.002 * H + 0 * t, 0 * t, -(tip - p)[:, 2] - .55 * thick * (1 - .8 * ss(.72, 1, t)) * (.25 + .75 * ss(0, .25, t))]   # 閉じると毛先が下へ向く
            q = back + D; a[:, 2, 0] = np.maximum(on.front(q[:, 1], q[:, 2], .0030 * H)[:, 0], (p + D)[:, 0] - .004 * H) - back[:, 0]
            v = np.stack([D[-1] * f + (a[-1] - D[-1]) * (1 - u) ** 2 * .4 for u, f in ((.35, .97), (.70, .92), (1., .88))]); q = (w + v).reshape(-1, 3); x = on.front(q[:, 1], q[:, 2], .0030 * H)[:, 0].reshape(3, 3); x[:, 1] += (w[:, 1] - w[:, 0])[:, 0]; v[:, :, 0] = x - w[:, :, 0]; K[k] = np.concatenate([a, v]).reshape(-1, 3)
            if "Look" in k: K[k] = np.concatenate([np.repeat(D, 3, 0), np.repeat(D[-1:] * .9, 9, 0)])   # 閉じた目にも足されるので、形を変えずに動かす
        steps = [(eye[0], 0., st)] + [(eye[0], t, q) for t, q in part_way.items()] + [(k, 1., posed[k[:-len(side)]]) for k in eye]; m = len(p) * 3; z = np.arange(m, len(V)); V0, K0 = V.copy(), {k: v.copy() for k, v in K.items()}
        above(V, K, np.arange(2, m, 3), steps, .0014 * H); bk = np.arange(2, m, 3); q = V[bk, 0] - V0[bk, 0]; V[bk, 0] = V0[bk, 0] + np.maximum(q, np.maximum(np.r_[q[1:], 0], np.r_[0, q[:-1]]) * .6); above(V, K, np.r_[z[0::3], z[2::3]], steps, .0026 * H)
        for a, b in ((V, V0), *((K[k], K0[k]) for k in eye)): a[z[1::3], 0] += (a[z[0::3], 0] - b[z[0::3], 0] + a[z[2::3], 0] - b[z[2::3], 0]) / 2; a[np.arange(1, m, 3), 0] += (a[np.arange(2, m, 3), 0] - b[np.arange(2, m, 3), 0]) * .6   # 毛先も一緒に
        r = np.arange(0, m, 3); V[r + 1, 0] = np.maximum(V[r + 1, 0], np.maximum(V[r, 0], V[r + 2, 0]) + .0020 * H); above(V, K, z[1::3], steps, .0036 * H)   # 毛先は、いつも帯の前
        m0 = m // 3; Y = V[:m].reshape(m0, 3, 3); need = np.zeros(m0)   # 根元〜毛先〜奥の縁の途中でも、肌より前に（まぶたの上の肌の立ち上がりが急な目のため）
        foot = np.zeros(m0)   # 根元の近くは、毛先を出しても届かないので、根元を出す
        for f in (.08, .2, .35): M = Y[:, 0] + (Y[:, 1] - Y[:, 0]) * f; M = np.concatenate([M, (M[1:] + M[:-1]) / 2]); q = np.maximum(st.front(M[:, 1], M[:, 2], 0.)[:, 0] + .0014 * H - M[:, 0], 0) / (1 - f); q[M[:, 0] < p[:, 0].min() - .02 * H] = 0; foot = np.maximum(foot, np.maximum(q[:m0], np.maximum(np.r_[q[m0:], 0], np.r_[0, q[m0:]])))
        foot = np.minimum(foot, .016 * H); foot = np.maximum(foot, np.maximum(np.r_[foot[1:], 0], np.r_[0, foot[:-1]]) * .6); rt = np.arange(0, m, 3); V[rt, 0] += foot; K[eye[0]][rt, 0] -= foot * .9; V[rt + 1, 0] = np.maximum(V[rt + 1, 0], V[rt, 0] + .0020 * H); Y = V[:m].reshape(m0, 3, 3)
        for a, b in ((0, 1), (2, 1)):
            for f in (.2, .35, .55, .75, .9):
                M = Y[:, a] + (Y[:, b] - Y[:, a]) * f; M = np.concatenate([M, (M[1:] + M[:-1]) / 2]); q = np.maximum(st.front(M[:, 1], M[:, 2], 0.)[:, 0] + .0014 * H - M[:, 0], 0) / f; q[M[:, 0] < p[:, 0].min() - .02 * H] = 0; need = np.maximum(need, np.maximum(q[:m0], np.maximum(np.r_[q[m0:], 0], np.r_[0, q[m0:]])))
        need = np.minimum(need, .02 * H)
        for _ in range(3): need = np.maximum(need, np.maximum(np.r_[need[1:], 0], np.r_[0, need[:-1]]) * .75)   # 隣の列となめらかに
        need = np.maximum(need - .0004 * H, 0); V[np.arange(1, m, 3), 0] += need; K[eye[0]][np.arange(1, m, 3), 0] -= need * .8   # 閉じたまぶたでは要らない
        o[f"Lash.Upper.{sd}"] = part(f"Lash.Upper.{sd}", V, T, "Lash.Upper", K)
        # 下まつ毛：目尻側の細い線。ふたえの線：上の縁の少し上
        i, p, _, _ = upper(h, sd, True); t = np.linspace(0, 1, len(p)); m = t > .42; q = p[m]; j = i[m]; w = np.sin(np.pi * np.clip((t[m] - .40) / .66, 0, 1)) ** .7 * .0045 * H + .0004 * H; a = q + np.c_[np.full(len(q), .0010 * H), 0 * w, .0005 * H + 0 * w]; b = q + np.c_[np.full(len(q), .0014 * H), 0 * w, -w]; b[:, 0] = np.maximum(b[:, 0], st.front(b[:, 1], b[:, 2], .0012 * H)[:, 0]); V = np.stack([a, b], 1).reshape(-1, 3); K = {k: np.repeat(h.keys[k][j], 2, 0) for k in eye}; K[eye[0]] = K[eye[0]] - [0, 0, .0014 * H]; above(V, K, np.arange(len(V)), steps, .0010 * H); o[f"Lash.Lower.{sd}"] = part(f"Lash.Lower.{sd}", V, face_front(V, grid(len(q), 2)), "Lash.Lower", K)
        i, p, _, _ = upper(h, sd); t = np.linspace(0, 1, len(p)); m = (t > .10) & (t < .93); q = p[m]; t = (t[m] - .10) / .83; w = np.sin(np.pi * np.clip(t, .02, .98)) ** .6 * .0026 * H; z = q[:, 2] + (.021 + .006 * np.sin(np.pi * t)) * H; a, b = st.front(q[:, 1], z, .0014 * H), st.front(q[:, 1], z + w, .0014 * H); V = np.stack([a, b], 1).reshape(-1, 3); o[f"Lash.Fold.{sd}"] = part(f"Lash.Fold.{sd}", V, face_front(V, grid(len(q), 2)), "Lash.Fold", st.keys(V))
    return o


def brows(h, st):
    H = h.h; o = {}
    for sd, sg, side in (("L", 1, "Left"), ("R", -1, "Right")):
        p = h.V[h.eye[sd]]; top = p[:, 2].max(); y0, y1 = np.abs(p[:, 1]).min() + .012 * H, np.abs(p[:, 1]).max() + .004 * H; t = np.linspace(0, 1, 15); y = y0 + (y1 - y0) * t; z = top + (.046 + .030 * np.sin(np.pi * np.clip(t * .86 + .02, 0, 1)) - .014 * t ** 2) * H; w = (.0125 * (1 - .82 * ss(.45, 1, t)) * (.62 + .38 * ss(0, .12, t))) * H; f = lambda q: st.front(sg * y, z + q * w, .0022 * H); V = np.stack([f(-.5), f(0) + [.0012 * H, 0, 0], f(.5)], 1).reshape(-1, 3); K = st.keys(V)
        o[f"Brow.{sd}"] = part(f"Brow.{sd}", V, face_front(V, grid(15, 3)), "Brow", {k: v for k, v in K.items() if k.startswith("brow")} | {k: v for k, v in K.items() if k.startswith(("noseSneer", "eyeBlink"))})
    return o


def mouth(h):
    """口の線と、口の中の歯・舌"""
    H = h.h; p = h.V[h.mouth]; o = {}
    n = len(p); i = h.mouth[(np.arange(-(n // 4), n // 4 + 1)) % n]; q = h.V[i]; w = np.sin(np.pi * np.linspace(.03, .97, len(i))) ** .5 * .0038 * H; V = np.stack([q + np.c_[0 * w + .0012 * H, 0 * w, .0006 * H + 0 * w], q + np.c_[0 * w + .0012 * H, 0 * w, -w]], 1).reshape(-1, 3); o["Mouth.Line"] = part("Mouth.Line", V, face_front(V, grid(len(i), 2)), "Mouth.Line", {k: np.repeat(v[i], 2, 0) for k, v in h.keys.items()})   # 口の線：上唇の縁に付く
    for k, (V, T, c, K) in oral.shapes(h).items(): n = {"Tongue": "Mouth.Tongue"}.get(k, k); q = o[k] = part(k, V, T, n, K); q.col, q.mats[0].vcol = c, True; q.mats[0].color = tuple(lin(oral.colors(h).get(n, COLOR[n])))      # 歯・舌（oral.py）
    return o


def ears(h, g):
    """耳：耳介の縁・くぼみ・耳たぶを持つ、裏表のある1枚。前の縁は頭の横に埋める"""
    H = h.h; o = {}; T0 = tri(h.F[h.patch < 10]); tree = Tree(h.V, T0); n, m = 28, 7
    for sd, sg in (("L", 1), ("R", -1)):
        c = g("ear_L") * [1, sg, 1]; t = np.linspace(0, 2 * np.pi, n, endpoint=False); up, bk = np.sin(t), -np.cos(t); r = np.arange(1, m + 1) / m   # 0: 前、上回り
        if getattr(h, "ear_box", None): bk = np.where(up < 0, np.sign(bk) * np.abs(bk) ** .72, bk)      # 絵から作る顔は、耳たぶを丸くする
        ez, ew = getattr(h, "ear", None) or (1., 1.); oz = up * np.where(up > 0, .092, .080) * H * ez; ob = (bk * (.046 + .016 * up) * H + .012 * H) * ew;      # h.ear: 絵から読んだ耳の高さ・幅の倍率
        U = np.concatenate([[[.004 * H, .004 * H, 0, 0]], np.stack([(r[:, None] * ob).ravel(), (r[:, None] * oz).ravel(), np.repeat(r, n), np.tile(t, m)], 1)]); b, z, rr, tt = U.T
        rim = np.exp(-((rr - .86) / .13) ** 2) * (1 - .75 * ss(-.45, -.9, np.sin(tt))); bowl = np.exp(-((b + .002 * H) ** 2 + (z + .012 * H) ** 2) / (.020 * H) ** 2); anti = np.exp(-((rr - .52) / .13) ** 2) * ss(-.1, .5, -np.cos(tt)) * .55; f = (.010 * rim + .006 * anti - .010 * bowl) * H   # 外の面の凹凸
        stand = (b + .040 * H) * .42; tilt = np.radians(12); x = c[0] - (b * np.cos(tilt) + z * np.sin(tilt)); zz = c[2] + z * np.cos(tilt) - b * np.sin(tilt); O = np.stack([x, np.full(len(x), sg * .5), zz], 1); d, _ = tree.ray(O, np.broadcast_to([0., -sg, 0], O.shape)); s = np.where(np.isfinite(d), .5 - d, np.nan); y0 = np.nanmedian(s[rr < .5]); slope = np.polyfit(z[np.isfinite(s) & (rr < .8)], s[np.isfinite(s) & (rr < .8)], 1)[0]; base = y0 + slope * z * .8
        if getattr(h, "ear_box", None): e0, e1, e2, e3 = h.ear_box; x = e0 + (x - x.min()) / np.ptp(x) * (e1 - e0); zz = e2 + (zz - zz.min()) / np.ptp(zz) * (e3 - e2)      # 絵の耳の範囲へ、ぴったり合わせる
        A = np.stack([x, sg * (base + stand + f - .004 * H), zz], 1); 
        if getattr(h, "ear_box", None):      # くぼみの前側が頬の肌に隠れて、欠けて見えないように、縁より内側は肌のすぐ外へ出す
            d2, _ = tree.ray(np.stack([x, np.full(len(x), sg * .5), zz], 1), np.broadcast_to([0., -sg, 0], O.shape)); sk = np.where(np.isfinite(d2), .5 - d2, -1.); y_ = sg * A[:, 1]; A[:, 1] = sg * np.where(rr < .93, np.maximum(y_, sk + .0008), y_)
        C = np.stack([x, sg * (base + stand - .011 * H * (1 - .55 * rr ** 4) + .4 * f - .004 * H), zz], 1); V = np.concatenate([A, C]); k = np.arange(n); q = np.stack([0 * k, 1 + k, 1 + (k + 1) % n], 1); F = [q]
        for i in range(m - 1): j = 1 + i * n; F.append(tri(np.stack([j + k, j + n + k, j + n + (k + 1) % n, j + (k + 1) % n], 1)))
        F = np.concatenate(F); e = 1 + (m - 1) * n; N = len(A); side = tri(np.stack([e + (k + 1) % n, e + k, N + e + k, N + e + (k + 1) % n], 1)); T = np.concatenate([F, F[:, ::-1] + N, side]); a, b_, d_ = V[T[:, 0]] - V.mean(0), V[T[:, 1]] - V.mean(0), V[T[:, 2]] - V.mean(0); T = T if np.einsum("ij,ij->", a, np.cross(b_, d_)) > 0 else T[:, ::-1]
        uv = np.stack([(b - b.min()) / np.ptp(b), (z - z.min()) / np.ptp(z)], 1) * .04; o[f"Ear.{sd}"] = part(f"Ear.{sd}", V, T, "Skin.Head", uv=np.concatenate([uv + [.01 + .10 * (sd == "R"), .95], uv + [.06 + .10 * (sd == "R"), .95]]))
    return o


def build(h, marks):
    d = B.marks_from(marks)[0]; g = lambda k: np.asarray(d[k], float); st = Stick(h); return eyes(h) | lashes(h, st) | brows(h, st) | mouth(h) | ears(h, g)


# ---- 頭の UV と保存

def head_uv(h):
    """頭の面の角ごとの UV (面,4,2)。後ろの中央の線で切って1枚に開く。輪郭を円へ置き、中の点をまわりの重み付き平均に置くので、面は重ならない。
    まぶたの裏と口の中は、列をそのまま並べた別の島"""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import splu
    V, F, H = h.posed({"jawOpen": .4}), h.F, h.h; k = h.patch < 10;   # 口を少し開けた形で開く（閉じたままだと上下の唇が重なる）
    f = F[k]; nb = {}
    for q in f:
        for a, b in zip(q, np.roll(q, -1)):
            if abs(V[a, 1]) < 1e-7 and abs(V[b, 1]) < 1e-7: nb.setdefault(int(a), set()).add(int(b)); nb.setdefault(int(b), set()).add(int(a))
    ring = h.ring; path = [int(ring[len(ring) // 2])]; stop = V[:, 0].min() + .62 * np.ptp(V[:, 0])
    while V[path[-1], 0] < stop or V[path[-1], 2] < V[:, 2].max() - .2 * H:
        n = [x for x in nb[path[-1]] if x not in path]
        if not n: break
        path.append(n[0] if len(n) == 1 else max(n, key=lambda x: V[x, 2]))
    n = len(V); cut = np.array(path[:-1]); right = V[f].mean(1)[:, 1] < 0; twin = np.arange(n); twin[cut] = n + np.arange(len(cut)); g = f.copy(); g[right] = twin[f[right]]; X = np.concatenate([V, V[cut]])   # 切り口の右側は写しの点
    half = len(ring) // 2; edge = np.r_[ring[half:], ring[:half], [twin[ring[half]]], twin[cut[1:]], [path[-1]], cut[1:][::-1]]   # 後ろの中央 → 右 → 前 → 左 → 後ろ → 切り口を往復
    if V[ring[half + 1], 1] < 0: edge = np.r_[[twin[ring[half]]], ring[half + 1:], ring[:half], [ring[half]], cut[1:], [path[-1]], twin[cut[1:]][::-1]]
    l = np.linalg.norm(X[edge] - X[np.roll(edge, -1)], axis=1); a = 2 * np.pi * np.r_[0, np.cumsum(l)[:-1]] / l.sum(); U = np.zeros((len(X), 2)); U[edge] = np.stack([np.cos(a), np.sin(a)], 1)
    i, j, w = [], [], []   # 平均値座標（重みは必ず正）
    for t in (g[:, [0, 1, 2]], g[:, [0, 2, 3]]):
        for c in range(3):
            p, q, o = t[:, c], t[:, (c + 1) % 3], t[:, (c + 2) % 3]; e1, e2 = X[q] - X[p], X[o] - X[p]; l1, l2 = np.linalg.norm(e1, axis=1), np.linalg.norm(e2, axis=1); tn = np.tan(np.arccos(np.clip((e1 * e2).sum(1) / np.maximum(l1 * l2, 1e-14), -1, 1)) / 2); i += [p, p]; j += [q, o]; w += [tn / l1, tn / l2]
    m = len(X); W = coo_matrix((np.concatenate(w), (np.concatenate(i), np.concatenate(j))), (m, m)).tocsr(); used = np.zeros(m, bool); used[g] = True; fix = ~used; fix[edge] = True; fr = np.flatnonzero(~fix); L = diags(np.asarray(W.sum(1)).ravel()) - W; U[fr] = splu(L.tocsr()[fr][:, fr].tocsc()).solve(-(L.tocsr()[fr][:, fix] @ U[fix]))
    T = tri(g); U = _relax(X, T, U); up = U[h.eye["L"]].mean(0) + U[h.eye["R"]].mean(0) - 2 * U[h.mouth].mean(0); t = np.arctan2(up[0], up[1]); U = U @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]); q = U[used]; lo, hi = q.min(0), q.max(0); z = min(.97 / (hi - lo)[0], .87 / (hi - lo)[1]); U = (U - (lo + hi) / 2) * z + [.5, .555]; U[:, 1] = 1 - U[:, 1]   # 顔が上向きになるように置く（画像の上が v=0）
    uv = np.zeros((len(F), 4, 2)); uv[k] = U[g]
    def strip(a, b, box, i):   # 列 a・b の間の面
        n = len(a); at = {int(v): (c, 0) for c, v in enumerate(a)} | {int(v): (c, 1) for c, v in enumerate(b)}
        for m in np.flatnonzero(~k):
            q = [at.get(int(v)) for v in F[m]]
            if None in q: continue
            c = np.array(q, float); c[:, 0] = np.where((c[:, 0] == 0) & (c[:, 0].max() == n - 1), n, c[:, 0]) if n > 3 else c[:, 0]; uv[m] = box[:2] + c / [n, 1] * box[2:]
    y = .90
    for sd in "LR": e = [h.eye[sd], *h.back[sd]]; [strip(e[c], e[c + 1], np.array([.01 if sd == "L" else .27, y + c * .020, .24, .018]), c) for c in range(2)]
    [strip(h.bag[c], h.bag[c + 1], np.array([.53, y + c * .020, .30, .018]), c) for c in range(len(h.bag) - 1)]
    e = h.bag[-1]; m = [c for c in np.flatnonzero(h.patch == 11) if (uv[c] == 0).all()]; P = V[F[m]][:, :, 1:]; lo, hi = V[e, 1:].min(0), V[e, 1:].max(0); uv[m] = (P - lo) / (hi - lo) * [.12, .08] + [.85, .90]; return uv


def _relax(X, T, U, n=40):
    """重ならずに開いた UV を、面の形がなるべく元のまま（回転だけ）になるように整える。裏返りが出る手前で止める"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import splu
    P = X[T]; e1 = P[:, 1] - P[:, 0]; l = np.maximum(np.linalg.norm(e1, axis=1), 1e-12); a = e1 / l[:, None]; e2 = P[:, 2] - P[:, 0]; x = (e2 * a).sum(1); y = np.maximum(np.linalg.norm(e2 - x[:, None] * a, axis=1), 1e-9); Q = np.stack([np.zeros((len(T), 2)), np.c_[l, 0 * l], np.c_[x, y]], 1); area = lambda U: cross2(U[T[:, 1]] - U[T[:, 0]], U[T[:, 2]] - U[T[:, 0]])
    if area(U).sum() < 0: U = U * [-1, 1]
    A0 = l * y; U = U * np.sqrt(A0.sum() / area(U).sum()); m = len(X); E = []; I = []; W = []
    for c in range(3): u, v = Q[:, (c + 1) % 3] - Q[:, c], Q[:, (c + 2) % 3] - Q[:, c]; W.append(np.maximum((u * v).sum(1) / np.maximum(np.abs(cross2(u, v)), 1e-12), .05)); I.append((T[:, (c + 1) % 3], T[:, (c + 2) % 3])); E.append(Q[:, (c + 1) % 3] - Q[:, (c + 2) % 3])
    i, j, w = np.concatenate([a for a, _ in I]), np.concatenate([b for _, b in I]), np.concatenate(W); L = coo_matrix((np.r_[w, w, -w, -w], (np.r_[i, j, i, j], np.r_[i, j, j, i])), (m, m)).tocsr(); fr = np.unique(T); L = L[fr][:, fr] + 1e-9 * coo_matrix((np.ones(len(fr)), (np.arange(len(fr)),) * 2)).tocsr(); S = splu(L.tocsc())
    for _ in range(n):
        J = sum(np.einsum("t,ta,tb->tab", w, U[a] - U[b], e) for w, (a, b), e in zip(W, I, E)); c, d = J[:, 0, 0] + J[:, 1, 1], J[:, 1, 0] - J[:, 0, 1]; r = np.maximum(np.hypot(c, d), 1e-12); R = np.stack([np.stack([c / r, -d / r], -1), np.stack([d / r, c / r], -1)], 1); B_ = np.zeros((m, 2))
        for w, (a, b), e in zip(W, I, E): q = w[:, None] * np.einsum("tab,tb->ta", R, e); np.add.at(B_, a, q); np.add.at(B_, b, -q)
        N = U.copy(); N[fr] = S.solve(B_[fr]); t = 1.
        while t > .01 and (area(U + (N - U) * t) < .02 * A0).any(): t *= .6
        if t <= .01: break
        U = U + (N - U) * t
    return U


def attach(b, j, h, ps):
    """体とつないで縁を合わせたときに頭が少し動いた分を、部品にも足す"""
    V = np.asarray(j.V)[j.head]; k = h.patch < 10; T = tri(h.F[k]); D = V - h.V; tree = Tree(h.V, T)
    for p in ps.values():
        X, t = tree.near(p.V); d = D[T[t]].mean(1); p.V = p.V + (d if p.name.startswith("Ear") else 0)
    return ps


def save(b, h, name, marks=None, root=None):
    """体（halo.body の Body）と頭をつなぎ、目・歯・耳などの部品も1つの素体として書く。戻り値 (フォルダ, つないだ結果)"""
    from ..body import join_face
    from ..body.io import save as save_body
    from PIL import Image
    j = join_face(b, h, uv=head_uv(h)); ps = attach(b, j, h, build(h, marks or b.face_marks)); d = save_body(j, name, root); f = d / "base.json"; info = json.loads(f.read_text("utf8")); z = dict(np.load(d / "base.npz"))
    # 口の中とまぶたの裏に、肌と別の材質を付ける
    o = info["parts"][0]; o["mats"] += ["Oral.Inner", "Socket.Lid"]; pt = np.r_[np.full(len(j.F) - len(h.F), -1), h.patch]; _, src = quads(j.F); m = z["0_mat"].copy(); q = pt[src]; m[q == 11], m[q == 10] = 2, 3; z["0_mat"] = m
    w = np.unique(z["0_T"][m == 2]); C = np.ones((len(j.V), 3)); C[np.asarray(j.head)] = oral.bag_color(h); z["0_col"] = z["0_col"].copy(); z["0_col"][w] = C[np.load(d / "quads.npz")["split"][w]]      # 口の袋の奥行きの色
    z["0_V"][np.abs(z["0_V"][:, 1]) < 5e-7, 1] = 1e-6   # 中央の点を y=0 ちょうどに置かない（向きが -0.0 の光線を、共通の Tree が取りこぼすため）
    L = info["landmarks"]; M = marks or {}; [L.__setitem__(k, np.asarray(M[v], float).tolist()) for k, v in (("eye", "eye_L"), ("chin", "chin"), ("head_center", "head_center")) if v in M]      # 体の元の目印でなく、作った頭の目印
    y = z["0_V"]; q = pt[src] < 9; c = np.unique(z["0_T"][(pt[src] >= 0) & q]); c = c[np.abs(y[c, 1]) < 3e-6]; g = h.V[h.mouth]; k = c[np.abs(y[c, 2] - L["nose"][2]) < .012 * h.h]; k = k[y[k, 0].argmax()]; L["nose"] = [float(y[k, 0]), 0., float(y[k, 2])]; L["mouth"] = [float(g[:, 0].max()), 0., float(g[:, 2].mean())]   # 鼻と唇を作った後の位置
    ink = np.asarray(lin(COLOR["Oral.Inner"])); mat = lambda n: dict(color=[*(map(float, lin(COLOR[n])) if COLOR[n] else info["materials"]["Skin.Head"]["color"][:3]), ALPHA.get(n, 1.)], image="iris" if n == "Iris" else None, vcol=ROLE[n] in ("oral", "teeth", "tongue"))
    for n in ("Oral.Inner", "Socket.Lid"): info["materials"][n] = mat(n)
    info["materials"]["Mouth.Tongue"] = mat("Mouth.Tongue")      # 口の中の色は、部品を足した後に oral.finish で決める
    for p in ps.values():
        i = len(info["parts"]); n = p.mats[0].name; info["materials"].setdefault(n, mat(n)); info["parts"].append(dict(name=p.name, mats=[n], bones=["Head"], keys=list(p.keys))); z |= {f"{i}_V": p.V.astype(np.float32), f"{i}_T": p.T.astype(np.int32), f"{i}_uv": p.uv.astype(np.float32), f"{i}_col": p.col.astype(np.float32), f"{i}_mat": np.zeros(len(p.T), np.uint8), f"{i}_W": np.ones((len(p.V), 1), np.float32)}
        for a, v in enumerate(p.keys.values()): c = np.flatnonzero(np.abs(v).max(1) > 1e-7); z[f"{i}_k{a}i"], z[f"{i}_k{a}d"] = c.astype(np.int32), v[c].astype(np.float32)
    oral.finish(h, info); own = {k: v for k, v in oral.setting(h).items() if v != oral.SET[k]}; info |= {"oral": own} if own else {}
    np.savez_compressed(d / "head.npz", tri=pt[src].astype(np.int8), V=h.V, F=h.F, patch=h.patch, ring=h.ring, mouth=h.mouth, n0=h.n0, h=h.h, at=np.asarray(j.head), marks=json.dumps(marks if marks is not None else b.face_marks, default=lambda v: np.asarray(v).tolist()), **{f"eye_{k}": h.eye[k] for k in "LR"}, **{f"back_{k}{a}": h.back[k][a] for k in "LR" for a in (0, 1)}, **{f"bag_{a}": v for a, v in enumerate(h.bag)})   # 形を変えた後に、表情と部品を作り直すため（rebuild）
    info["roles"] = {n: ROLE[n] for n in info["materials"]}; info["look"] = look_angles(h); Image.fromarray(iris_image()).save(d / "iris.png"); info["images"]["iris"] = "iris.png"; np.savez_compressed(d / "base.npz", **z); f.write_text(json.dumps(info, ensure_ascii=False, indent=1), "utf8"); return d, j


def rebuild(raw, out, info, W):
    """head() から作った素体を絵に合わせて変形したあと、新しい形の上で表情と目・口の部品を作り直す（形を写すだけでは、目の形が大きく変わったとき、まばたきが合わないため）。
    raw: build.Raw、out: 書き出す配列（build.save の途中。そろえた座標 m）、W: fit.Warp"""
    from . import fit as F
    q = np.load(raw.dir / "head.npz"); split = np.load(raw.dir / "quads.npz")["split"]; f = raw.i[raw.face]; at = q["at"]; X = np.zeros((max(split.max(), at.max()) + 1, 3)); X[split] = raw.real(out[f"{f}_V"].astype(float)); e = {k: q[f"eye_{k}"] for k in "LR"}
    c, R = raw.real((F.BALL + W.t) / 1000), float(F.RAD.mean() * raw.u / 1000); c = c - [R * (W.ky - 1), 0, 0]; R *= W.ky; h = B.Head(X[at], q["F"], q["patch"], q["ring"], e, q["mouth"], {"L": (c, R), "R": (c * [1, -1, 1], R)}, float(q["h"])); h.n0 = int(q["n0"]); h.back = {k: (q[f"back_{k}0"], q[f"back_{k}1"]) for k in "LR"}; h.bag = [q[f"bag_{a}"] for a in range(sum(k.startswith("bag_") for k in q.files))]
    for sd in "LR":   # まぶたの縁の厚みを、眼球の面に合わせ直す
        r = e[sd]; n = B._outward(h.V[r])
        for i, w, t in ((r, 0, B.RIM_), (h.back[sd][0], B.BEVEL, B.EDGE), (h.back[sd][1], B.UNDER, B.BACK)): p = h.V[r].copy(); p[:, 1:] += n * w * h.h; p[:, 0] = B._on(h.ball[sd], p[:, 1], p[:, 2], t * h.h); h.V[i] = p
    h.rim0 = {k: h.V[i].copy() for k, i in e.items()}; y = W.iris; o = raw.real([0, y[0] / 1000, y[1] / 1000]); h.iris = np.array([o[1], o[2], *(y[2:] * raw.u / 1000)]); back = lambda v: (np.asarray(v, float) - raw.at) / raw.u + F.CHIN / 1000
    d = json.loads(str(q["marks"])); move = lambda v: raw.real(W.full(np.atleast_2d(back(v)) * 1000) / 1000); d |= {k: move(d[k])[0] for k in ("nose", "nose_base", "nose_bridge", "chin", "ear_L", "mouth") if k in d}; g = lambda k: np.asarray(d[k], float); B._seam(h.V, h.mouth, h.bag[1], h.h, .00001); E.build(h, g)
    if "ear_L" in d: info["landmarks"]["ear"] = np.round(np.asarray(d["ear_L"], float), 6).tolist()      # あごの検査（check.jaw）が、関節の位置として使う
    X[at] = h.V; out[f"{f}_V"] = back(X[split]); ks = raw.keys(raw.face)
    for k, v in h.keys.items():
        Y = np.zeros_like(X); Y[at] = v / raw.u; Y = Y[split]; m = np.flatnonzero(np.abs(Y).max(1) > 1e-7); a = ks.index(k); out[f"{f}_k{a}i"], out[f"{f}_k{a}d"] = m.astype(np.int32), Y[m]
    st = Stick(h); info["look"] = look_angles(h)
    for p in (eyes(h) | lashes(h, st) | mouth(h)).values():
        i = raw.i[p.name]
        for k in [k for k in out if k.startswith(f"{i}_k")]: del out[k]
        info["parts"][i]["keys"] = list(p.keys); out |= {f"{i}_V": back(p.V), f"{i}_T": p.T.astype(np.int32), f"{i}_uv": p.uv.astype(np.float32), f"{i}_col": p.col.astype(np.float32), f"{i}_mat": np.zeros(len(p.T), np.uint8), f"{i}_W": np.ones((len(p.V), 1), np.float32)}
        for a, v in enumerate(p.keys.values()): c = np.flatnonzero(np.abs(v).max(1) > 1e-7); out[f"{i}_k{a}i"], out[f"{i}_k{a}d"] = c.astype(np.int32), v[c] / raw.u


def quads(F):
    from ..core.geom import tris
    return tris(F)
