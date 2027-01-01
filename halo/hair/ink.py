# Copyright (c) 2026 Lida
"""線画から束を拾う。束1本につき、根元から毛先へ線を1本書くだけで、線画の線に囲まれた所を束の輪郭にする。

手順（recipes の leaves）に書く
  {"make":"ink","name":"前髪","view":"front","zone":"A","root":[0,1.45],"strands":[[[-.2,1.25],[-.27,.7],[-.13,-.03]], …],"else":[[[.9,.5],[.9,0]]]}
strands は束ごとの線 [[横, 高さ], …]（根元 → 毛先。--grid の目盛り。目 0・あご -1）。線は束の中を通ればよく、毛先の近くまで書く。
else は、束にしない所の印（隣の部位へあふれるとき）。root は毛の集まる所（省くと、線の始まりで切る）。
most は束の幅の上限（線からの離れ。目からあごまでを 1 として .45）。隣の束と線で仕切られていない所は、2本の線の真ん中が境になる。ほかの項目は drawn と同じ"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import PchipInterpolator

W = 860                                                   # 解くときの、コマの画素


def _line(P, n=160):
    P = np.asarray(P, float); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; return PchipInterpolator(d, P)(np.linspace(0, d[-1], n)) if len(P) > 2 else P[0] + (P[1] - P[0]) * np.linspace(0, 1, n)[:, None]


def regions(S, view, strands, other=(), most=.45):
    """→ (画素の番号の絵, 画素 → 目盛り, 目盛り → 画素)"""
    import cv2
    from PIL import Image
    from .readart import DIR, VIEW
    from .seeds import spread
    Image.MAX_IMAGE_PIXELS = None; im = np.asarray(Image.open(DIR / f"{S.sheet}.png").convert("RGB")); w = im.shape[1] // 4; i = VIEW[view]; b = -1. if view == "back" else 1.; a = im[S.row * w:(S.row + 1) * w, i * w:(i + 1) * w]
    Q = np.concatenate([np.asarray(P, float) for P in strands]); lo, hi = Q.min(0) - .5, Q.max(0) + .5; mid = (lo + hi) / 2; k = W / (float((hi - lo).max()) * S.u)      # 束のまわりだけを、いつも同じ細かさで解く
    cx, cy = S.x0[view] * S.w + b * mid[0] * S.u - W / k / 2, S.eye * S.w - mid[1] * S.u - W / k / 2; near = w / S.w / k
    def cut(M, hard=False): e = k * S.w / M.shape[1]; return cv2.warpAffine(M, np.float64([[e, 0, -cx * k], [0, e, -cy * k]]), (W, W), flags=cv2.INTER_NEAREST if hard else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    a = cut(cv2.GaussianBlur(a, (0, 0), .45 * near) if near > 1.3 else a)
    to = lambda P: np.stack([(S.x0[view] * S.w + b * np.asarray(P, float)[..., 0] * S.u - cx) * k, (S.eye * S.w - np.asarray(P, float)[..., 1] * S.u - cy) * k], -1); back = lambda Q: np.stack([(np.asarray(Q, float)[..., 0] / k + cx - S.x0[view] * S.w) / S.u * b, (S.eye * S.w - np.asarray(Q, float)[..., 1] / k - cy) / S.u], -1)
    part = {n: cut(S.mask(view, n).astype(np.uint8), True) for n in ("front", "side", "back", "skin", "eye", "tie")}; none = ~(cv2.dilate(sum(part.values()).clip(0, 1), np.ones((3, 3), np.uint8)) > 0); m = np.full((W, W), -1, int); own = np.zeros((W, W), np.uint8)
    for P in strands: cv2.polylines(own, [np.round(to(_line(P))).astype(int).reshape(-1, 1, 2)], False, 1, 1)
    for n, q in part.items():      # 線が通らない部位の芯は、束にしない所とみなす
        if n in ("skin", "eye", "tie") or (q * own).sum() < .06 * own.sum(): core = cv2.erode(q, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(.045 * S.u * k) + 1,) * 2)); m[core > 0] = len(strands)
    for n, P in [(len(strands), q) for q in other] + list(enumerate(strands)):
        t = np.zeros((W, W), np.uint8); q = np.round(to(_line(P))).astype(int); cv2.polylines(t, [q.reshape(-1, 1, 2)], False, 1, 2); m[t > 0] = n
    z = spread(a, np.where(none, -1, m), none, 1 / 45)
    for n, P in enumerate(strands):      # 線から離れすぎた所は、その束に入れない
        t = np.ones((W, W), np.uint8); cv2.polylines(t, [np.round(to(_line(P))).astype(int).reshape(-1, 1, 2)], False, 0, 1); d = cv2.distanceTransform(t, cv2.DIST_L2, 5); z[(z == n) & (d > most * S.u * k)] = -1
    return z, back, to


def edges(mask, P, back, to, root=None, m=30, soft=2.2):
    """束の範囲と、中を通る線 → (左の縁, 右の縁)。どちらも根元 → 毛先"""
    import cv2
    from .readart import _way
    c = to(_line(P)); T = c[-1] - c[-12]; T /= max(np.linalg.norm(T), 1e-6); D0 = c[6] - c[0]; D0 /= max(np.linalg.norm(D0), 1e-6); yy, xx = np.mgrid[:mask.shape[0], :mask.shape[1]]; low = (xx - c[0, 0]) * D0[0] + (yy - c[0, 1]) * D0[1]; near = (np.abs(xx - c[0, 0]) + np.abs(yy - c[0, 1])) < 3.2 * W * .1; k = mask & ~((low < 0) & near)
    n, l, s, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(k.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), connectivity=4); on = np.round(c).astype(int).clip(0, mask.shape[0] - 1); v = l[on[:, 1], on[:, 0]]; v = v[v > 0]
    if not len(v): raise ValueError(f"線 {np.round(P, 2).tolist()} の下に、髪の範囲がありません。線を束の中へ動かしてください")
    k = (l == np.bincount(v).argmax()).astype(np.uint8); C = max(cv2.findContours(k, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len)[:, 0].astype(float); C = np.stack([gaussian_filter1d(C[:, i], soft, mode="wrap") for i in (0, 1)], 1)
    q = C - c[-1]; f = q @ T; tip = int(np.argmax(f - .9 * np.abs(q[:, 0] * T[1] - q[:, 1] * T[0]) - .25 * np.linalg.norm(q, axis=1) * (f < 0))); C = np.roll(C, -tip, 0)      # 毛先：線の先から、その向きへいちばん伸びた所
    q = C - c[0]; g = q @ D0; side = q[:, 0] * -D0[1] + q[:, 1] * D0[0]; ok = np.linalg.norm(q, axis=1) < 3.2 * W * .1; e = []
    for sg in (1, -1): j = np.flatnonzero(ok & (side * sg > 0) & (np.abs(g) < 4)); e.append(int(j[np.argmax(np.abs(side[j]))]) if len(j) else int(np.argmin(np.linalg.norm(q, axis=1))))
    i0, i1 = sorted(e); A, B = C[:i0 + 1][::-1], np.concatenate([C[i1:], C[:1]])      # 毛先 → 両側の根元
    A, B = back(A), back(B); A, B = (A, B) if A[: len(A) // 2, 0].mean() <= B[: len(B) // 2, 0].mean() else (B, A); out = []
    for X in (A, B):
        if len(X) > 30: r_ = np.linspace(0, 1, len(X)); Y = np.stack([gaussian_filter1d(X[:, i], 9, mode="nearest") for i in (0, 1)], 1); t = np.clip((1 - r_) * len(X) / 45, 0, 1)[:, None] * np.clip(r_ * len(X) / 20, 0, 1)[:, None]; X = X + (Y - X) * t      # 線の無い境のがたつきをならす。毛先は動かさない
        if root is not None:
            r = np.asarray(root, float); p = X[0]; d = X[0] - X[min(8, len(X) - 1)]; d /= max(np.linalg.norm(d), 1e-6); h = p + d * np.linalg.norm(p - r) * .45; t = np.linspace(0, 1, 40)[:, None]; X = np.concatenate([((1 - t) ** 2 * r + 2 * t * (1 - t) * h + t * t * p)[:-1], X])
        out.append(_way(X, m))
    return out


def ink(S, name, view, strands, zone="A", root=None, other=(), most=.45, m=30, **more):
    z, back, to = regions(S, view, strands, other, most); out = []; roots = root if root is not None and np.ndim(root) == 2 else [root] * len(strands)
    if len(roots) != len(strands): raise ValueError(f"{name}：root は、1つか、束の数（{len(strands)}）だけ書いてください")
    for i, P in enumerate(strands): L, R = edges(z == i, P, back, to, roots[i], m); out.append(dict(id=f"{name} {i + 1}", view=view, zone=zone, L=L.round(3).tolist(), R=R.round(3).tolist(), **more))
    return out
