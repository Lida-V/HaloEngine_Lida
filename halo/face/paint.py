# Copyright (c) 2026 Lida
"""瞳の画像と、肌・頬・唇の色。"""
import cv2
import numpy as np
from ..core.geom import lin, ss, weld



def srgb(c): c = np.clip(c, 0, 1); return np.where(c <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055)
def linear(v): v = np.asarray(v, float); return np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4)
def hexc(c): return "#%02x%02x%02x" % tuple(int(round(v * 255)) for v in np.clip(c, 0, 1))


def iris(im, J, side="L", n=512):
    """絵の瞳を、まぶたに隠れた所を補って正面の円にひろげる。戻り値 (画像, 大きいハイライトの [u, v, 半径]（瞳の半径 1）か None)"""
    e = J["eye"][side]; cx, cy, rx, ry = e["iris"]; an = np.radians(J["roll"]); g = np.linspace(-1.04, 1.04, n); U, V = np.meshgrid(g, g); px = cx + (U * rx * np.cos(an) - V * ry * np.sin(an)); py = cy + (U * rx * np.sin(an) + V * ry * np.cos(an)); k = n / (2.08 * rx); src = im if k > .5 else cv2.GaussianBlur(im, (0, 0), .5 / k); C = cv2.remap(src, px.astype(np.float32), py.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    m = np.zeros(im.shape[:2], np.uint8); cv2.fillPoly(m, [np.round(np.array(e["upper"] + e["lower"][::-1]) * 8).astype(np.int32)], 255, cv2.LINE_8, 3); r = max(1, int(round(.055 * ry))); m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)); ok = cv2.remap(m, px.astype(np.float32), py.astype(np.float32), cv2.INTER_LINEAR) > 200; R = np.hypot(U, V); ok &= R < .97
    A = cv2.cvtColor(C.astype(np.float32) / 255, cv2.COLOR_RGB2LAB); inn = A[ok]; ch = np.hypot(A[..., 1], A[..., 2]); cm = np.median(np.hypot(inn[:, 1], inn[:, 2])); white = ok & (A[..., 0] > max(90, np.percentile(inn[:, 0], 60))) & (ch < .35 * cm); white = cv2.morphologyEx(white.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)); nc, lb, st, ce = cv2.connectedComponentsWithStats(white); hl = None
    for i in range(1, nc):   # 上半分のいちばん大きい白い点は、別の部品（Glint）で置くので消す
        a = st[i, 4]; u, v = g[int(ce[i, 0])], g[int(ce[i, 1])]
        if v < .25 and a > (hl[3] if hl else .0012 * n * n): hl = [float(u), float(v), float(np.sqrt(a / np.pi) * 2.08 / n), a, i]
    if hl: ok &= ~(cv2.dilate((lb == hl[4]).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0)
    # 隠れた所：左右の反対側 → 同じ半径の輪の色（上へ行くほど、見えている上の端の濃さに寄せる）
    F = C.astype(np.float32); W = ok.astype(np.float32); mir = ok[:, ::-1] & ~ok; F[mir] = F[:, ::-1][mir]; W[mir] = 1; bins = np.clip((R * 24).astype(int), 0, 25); ring = np.zeros((26, 3), np.float32); last = None
    for b in range(25, -1, -1):
        q = (bins == b) & ok; s = q & (V < np.percentile(V[ok], 45)); s = s if s.sum() > 40 else q
        if s.sum() > 20: last = np.median(F[s], 0)
        if last is not None: ring[b] = last
    for b in range(1, 26):
        if not ring[b].any(): ring[b] = ring[b - 1]
    rim = np.minimum(ring[24] if ring[24].any() else ring[20], ring[20]) * .8; hid = np.stack([np.interp(R, np.arange(26) / 24, ring[:, c]) for c in range(3)], -1); top = np.percentile(V[ok], 3); hid *= (1 - .22 * ss(0, .8, top - V))[..., None]; a = cv2.GaussianBlur(cv2.erode(W, np.ones((9, 9))), (0, 0), 6)[..., None] * W[..., None]; hid_b = cv2.GaussianBlur(hid.astype(np.float32), (0, 0), 4); O = F * a + hid_b * (1 - a); e_ = ss(.93, 1.0, R)[..., None] * .55; O = O * (1 - e_) + rim * e_; O = np.where((R > 1.02)[..., None], rim, O); return np.clip(O, 0, 255).astype(np.uint8), hl[:3] if hl else None


def lowpass(P, C, w, Q, s):
    """点 P の色 C（重み w）を、幅 s でならして Q で読む"""
    from scipy.spatial import cKDTree
    d = cKDTree(Q).sparse_distance_matrix(cKDTree(P), 2.4 * s, output_type="coo_matrix").tocsr(); d.data = np.exp(-.5 * (d.data / s) ** 2); d = d.multiply(w[None]).tocsr(); t = np.asarray(d.sum(1)).ravel(); return np.stack([d @ C[:, c] for c in range(3)], 1) / np.maximum(t, 1e-9)[:, None], t


# 【素体由来】F6 細かい濃淡は、選んだ素体の画像から取る（画像の無い素体では付かない）。頬・鼻先の場所は目印から、大きさは頭の高さに対する比
def skin(raw, out, info, V, m, col, ref):
    from . import fit as F
    """頭の肌を1点ずつの色にする。素体の画像からは、耳のひだ・唇・鼻まわりのような細かい濃淡だけを残す。V: 新しい形 mm、m: 目印"""
    from PIL import Image
    face = raw.face; i = raw.i[face]; T, mt, names = raw.T(face), raw.mat(face), raw.mats(face); uv = raw.z[f"{i}_uv"]; C = raw.z[f"{i}_col"].astype(float).copy(); M = info["materials"]; tex = {}
    use = np.zeros(len(V), int) - 1; use[T.ravel()] = np.repeat(mt, 3); V0 = raw.V(face)
    for a, n in enumerate(names):
        x = raw.info["materials"][n]; k = use == a
        if x["image"] is not None:
            f = raw.info["images"][str(x["image"])]
            if f not in tex: tex[f] = linear(np.asarray(Image.open(raw.dir / f).convert("RGB")) / 255.)
            I = tex[f]; h, w = I.shape[:2]; u = uv[k] % 1; C[k] = I[np.clip((u[:, 1] * h).astype(int), 0, h - 1), np.clip((u[:, 0] * w).astype(int), 0, w - 1)] * np.array(x["color"][:3])
        else: C[k] = (C[k] if x["vcol"] else 1.) * np.array(x["color"][:3])
    bn = raw.body; HEADMAT = [n for n in names if raw.roles[n] in ("skin", "skin_plain") and n != bn]; around = {names[k] for k in np.unique(mt[np.isin(T, np.unique(T[np.isin(weld(V0, .01)[T], weld(V0, .01)[raw.rim]).any(1)])).any(1)]) if names[k] in HEADMAT}; g = F.NECK[0, 2]
    head = np.isin(use, [a for a, n in enumerate(names) if n in HEADMAT]); body = use == names.index(bn); t = T[np.isin(mt, [a for a, n in enumerate(names) if n in HEADMAT])]; P = V0[t].mean(1); c = C[t].mean(1); ar = np.linalg.norm(np.cross(V0[t[:, 1]] - V0[t[:, 0]], V0[t[:, 2]] - V0[t[:, 0]]), axis=1); L, _ = lowpass(P, c, ar, V0[head], 9.); det = np.clip(C[head] / np.maximum(L, 1e-3), .3, 1.12); peri = np.isin(use[head], [names.index(n) for n in around]) & (len(around) < len(HEADMAT)); det = np.where(peri[:, None], det, det ** .7); S = lin(col["skin"]); v = V[head]; y = np.abs(v[:, 1]); new = S * det
    # 頬の赤み：目の下の楕円。唇の赤みは線の近くだけ
    b = lin(col.get("blush") or col["skin"]) / S; b = np.clip(b / max(b.max(), 1e-3), .55, 1); q = np.hypot((y - m["iris"][0] * 1.10) / 17, (v[:, 2] - (m["lower"][len(m["lower"]) // 2, 1] - 9)) / 9.5); w = (np.exp(-q ** 2 * 1.2) * ss(70, 85, v[:, 0]))[:, None]; new *= 1 - w * (1 - b)
    if col.get("nose"): c = np.clip(lin(col["nose"]) / S, .6, 1); q = np.hypot(y / 2.8, (v[:, 2] - m["nose"][1] - 1.) / 3.4); new *= 1 - (.55 * np.exp(-q ** 2) * ss(100, 115, v[:, 0]))[:, None] * (1 - c)
    f = S / np.median(C[body & (V0[:, 2] > g - 55)], 0); f = np.clip(f, .3, 1.6); k = ss(g + 8, g - 4, v[:, 2])[:, None]; near = C[head] * f; new = new * (1 - k) + near * k
    o = raw.z[f"{i}_col"].copy(); o[head] = np.clip(new, 0, 1.3); out[f"{i}_col"] = o.astype(np.float32)
    for n in raw.skins[1:]: out[f"{raw.i[n]}_col"] = np.tile(S, (len(raw.V(n)), 1)).astype(np.float32)   # 別の部品の耳
    for n in HEADMAT: M[n] = dict(color=[1, 1, 1, 1], image=None, vcol=True)
    for n in {bn, *raw.named("nail"), *(raw.mats(raw.info["hip_skin"]) if raw.info.get("hip_skin") else [])}: M[n]["color"] = [*(float(v * (1 if raw.info["materials"][n]["image"] is not None or raw.info["materials"][n]["vcol"] else c)) for v, c in zip(f, raw.info["materials"][n]["color"])), 1.]
    sc = lin(col["sclera"]); M |= {n: M[n] | dict(color=[*map(float, sc), 1.]) for n in raw.named("sclera")}; M |= {n: M[n] | dict(color=[*map(float, sc * .92), 1.]) for n in raw.named("socket") if min(raw.info["materials"][n]["color"][:3]) > .8 or any(n in raw.mats(p) and not raw.keys(p) for p in raw.i)}   # 白目の続きとして塗られた奥の面だけ
    for n, k in [(n, k) for r, k in (("brow", "brow"), ("line", "fold"), ("lash", "lash")) for n in raw.named(r)]:
        if col.get(k): M[n]["color"] = [*map(float, lin(col[k])), 1.]


def calm(raw, V):
    """目のまわりの外側で、動かした量を網目に沿ってならす（目・口の縁は動かさない）"""
    from scipy.sparse import coo_matrix, diags
    from .fit import OPEN as e_
    n = raw.face; V0, T = raw.V(n), raw.T(n); g = weld(V0, .01); t = g[T]; m = g.max() + 1; e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); A = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (m, m)).tocsr(); A.data[:] = 1; A = diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    P = np.zeros((m, 3)); P[g] = V0; D = np.zeros((m, 3)); D[g] = V - V0; y, z = np.abs(P[:, 1]), P[:, 2]; q = np.hypot((y - e_[0]) / (e_[2] * 1.137), (z - e_[1]) / (e_[3] * 1.235)); w = (ss(1.0, 1.35, q) * (1 - ss(2.0, 2.8, q)) * ss(70, 85, P[:, 0]))[:, None] * .7
    for _ in range(14): D = D + w * (A @ D - D)
    return V0 + D[g]


class Unflip:
    """元の素体と向きが逆になった面が無くなるまで、その点とまわりの動かした量をならす。mm"""
    def __init__(s, raw):
        from scipy.sparse import coo_matrix, diags
        n = raw.face; V0, T = raw.V(n), raw.T(n); s.T = T; s.g = weld(V0, .01); s.t = t = s.g[T]; s.m = m = s.g.max() + 1; e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); A = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (m, m)).tocsr(); A.data[:] = 1; s.A = diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A; kd = raw.kind(n); s.out = ~np.isin(kd, ("oral", "teeth")); s.lock = np.zeros(m, bool); s.lock[s.g[T[kd == "socket"]].ravel()] = True; s.rim = np.zeros(m, bool); s.rim[np.intersect1d(s.g[T[kd == "socket"]], s.g[T[np.isin(kd, ("skin", "skin_plain"))]])] = True; s.rim[s.g[raw.rim]] = True   # rim: 目と口の縁
    def __call__(s, V0, V, least=2e-3, rounds=120, lock=False):
        """V0: 元の形、V: 新しい形。least: これより細い面（面積の2倍 mm²）は見ない"""
        t, A, m = s.t, s.A, s.m; P, Q = np.zeros((m, 3)), np.zeros((m, 3)); P[s.g] = V0; Q[s.g] = V; D = Q - P; nr = lambda X: np.cross(X[t[:, 1]] - X[t[:, 0]], X[t[:, 2]] - X[t[:, 0]]); a = nr(P); ok = np.linalg.norm(a, axis=1) > least; n0 = None
        if lock: ok &= s.out
        for r in range(rounds):
            bad = ((a * nr(P + D)).sum(1) < 0) & ok
            if n0 is None: n0 = bad.sum(); best = (n0 + 1, 0, D)
            if bad.sum() < best[0]: best = (bad.sum(), r, D.copy())
            if not bad.any() or r - best[1] > 24: break   # 直しきれない面のために、ならす範囲を広げ続けない
            w = np.zeros(m); w[t[bad].ravel()] = 1
            for k in range(min(2, 1 + r // 12) if lock else 1 + r // 12): w = np.maximum(w, (.9 - .1 * min(k, 6)) * ((A @ (w > 0)) > 0))
            if lock: w[s.lock] = 0
            else: w[s.rim] = 0
            D += .7 * w[:, None] * (A @ D - D)
        return V if lock and best[0] > .5 * n0 else V + (P + best[2] - Q)[s.g]

    def local(s, V0, V, rounds=160):
        """残った裏返り（細片は除く）だけを、その面とまわりで直す。返す物は点の移動量 mm。同じ点とみなすのは、両方の形で同じ場所にある点だけ（合わさった唇をつながない）"""
        from scipy.sparse import coo_matrix, diags
        nr = lambda X, t: np.cross(X[t[:, 1]] - X[t[:, 0]], X[t[:, 2]] - X[t[:, 0]]); a = nr(V0, s.T); la = np.linalg.norm(a, axis=1); e = np.max([np.linalg.norm(V0[s.T[:, i]] - V0[s.T[:, (i + 1) % 3]], axis=1) for i in range(3)], 0); ok = (la > .08) & (la / np.maximum(e, 1e-9) > .27)
        if not (((a * nr(V, s.T)).sum(1) <= 0) & ok).any(): return np.zeros_like(V)
        _, f, g = np.unique(np.round(np.c_[V0, V] / .004).astype(np.int64), axis=0, return_index=True, return_inverse=True); g = g.ravel(); t = g[s.T]; m = len(f); P, Q = V0[f], V[f]; D = Q - P; e = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]); A = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (m, m)).tocsr(); A.data[:] = 1; A = diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
        best, D0 = None, D.copy()
        for r in range(rounds):
            bad = ((a * nr(P + D, t)).sum(1) <= 0) & ok; n = int(bad.sum())
            if best is None or n < best[0]: best = (n, D.copy())
            if not n: break
            w = np.zeros(m); w[t[bad].ravel()] = 1
            for k in range(1 + r // 20): w = np.maximum(w, (.7 - .08 * min(k, 6)) * ((A @ (w > 0)) > 0))
            D += .5 * w[:, None] * (A @ D - D)
        return (best[1] - D0)[g]


def settle(raw, fix, out, i, mixes):
    """表情を組んだ形で残った裏返りを、いちばん効いているキー（休止なら形そのもの）へ戻して直す。顔の左半分と右半分は別々に選ぶ（まとめて片方のまばたきへ戻すと、左目を閉じたとき右目まで動く）"""
    ks = raw.keys(raw.face); V0 = raw.V(raw.face)
    for mix in mixes:
        X, Y = V0.copy(), out[f"{i}_V"].astype(float) * 1000
        for k, w in mix.items():
            if k in ks: a = ks.index(k); X[raw.z[f"{i}_k{a}i"]] += w * 1000 * raw.z[f"{i}_k{a}d"]; Y[out[f"{i}_k{a}i"]] += w * 1000 * out[f"{i}_k{a}d"]
        c = fix.local(X, Y); h = np.flatnonzero(np.abs(c).max(1) > 1e-6)
        if not len(h): continue
        if not mix: out[f"{i}_V"] = out[f"{i}_V"].copy(); out[f"{i}_V"][h] += (c[h] / 1000).astype(np.float32); continue
        left = np.clip(.5 + V0[:, 1] / 8, 0, 1)   # 中央の 8mm で受け持ちを入れ替える
        for side, share in (("Left", left), ("Right", 1 - left)):
            u = c * share[:, None]; h = np.flatnonzero(np.abs(u).max(1) > 1e-6); can = [k for k in mix if k in ks and not k.endswith("Right" if side == "Left" else "Left")]
            if not len(h) or not can: continue
            best = max(can, key=lambda k: mix[k] * np.linalg.norm(out[f"{i}_k{ks.index(k)}d"][np.isin(out[f"{i}_k{ks.index(k)}i"], h)], axis=1).sum()); a = ks.index(best); full = np.zeros_like(V0); full[out[f"{i}_k{a}i"]] = out[f"{i}_k{a}d"]; full[h] += u[h] / 1000 / mix[best]; j = np.flatnonzero(np.abs(full).max(1) > 1e-9); out[f"{i}_k{a}i"] = j.astype(np.int32); out[f"{i}_k{a}d"] = full[j].astype(np.float32)


def seal(raw, V):
    """休止で唇のあいだに残るすき間を、下唇を少し上げて閉じる（mm）"""
    from .fit import RIM
    from scipy.spatial import cKDTree
    r = RIM["mouth"]; q = V[r]; ys = np.linspace(q[:, 1].min(), q[:, 1].max(), 33); up, lo = [], []
    for y in ys: k = np.argsort(np.abs(q[:, 1] - y))[:4]; z = q[k, 2]; up.append(z.max()); lo.append(z.min())
    gap = np.array(up) - np.array(lo); mid = lambda y: np.interp(y, ys, (np.array(up) + lo) / 2); low = q[q[:, 2] < mid(q[:, 1]) + 1e-6]; d, _ = cKDTree(low).query(V, distance_upper_bound=3.); k = np.isfinite(d) & (V[:, 2] <= mid(V[:, 1]) + .02); V = V.copy(); V[k, 2] += (np.interp(V[k, 1], ys, gap) + .28) * (1 - ss(.7, .97, np.abs(V[k, 1]) / np.abs(ys).max())) * (1 - ss(.2, 2.6, d[k])); return V
