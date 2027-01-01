# Copyright (c) 2026 Lida
"""絵に描かれた毛の線を取り出して、髪の面の上に細い線として載せる。
trace(…) … 多方向のカラーのシートから、髪の中の線を細い折れ線にして、髪の設計図の "lines" に書く（立体の座標 mm と太さ）
build(…) … その折れ線を、髪の面から少し浮かせた薄い帯の部品にする。重みと角度の補正は、いちばん近い髪の点から写す"""
import json
import numpy as np
from ..core.geom import *

VIEWS = (0, 90, 135, 180)      # この向きの絵から取る。1本の線は、面がいちばんまっすぐ見える向きの絵だけが持つ


def _walk(sk):
    """細線の画素 → 折れ線の一覧。枝分かれでは、まっすぐ続く方へ進む"""
    P = {tuple(p) for p in np.argwhere(sk)}; nb = lambda p: [q for q in ((p[0] + a, p[1] + b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b) if q in P]; deg = {p: len(nb(p)) for p in P}; seen, out = set(), []
    for s in sorted(P, key=lambda p: (deg[p] != 1, p)):
        if s in seen: continue
        L = [s]; seen.add(s)
        while True:
            q = [x for x in nb(L[-1]) if x not in seen]
            if not q: break
            if len(L) > 6:
                d = np.subtract(L[-1], L[-7]) / (np.linalg.norm(np.subtract(L[-1], L[-7])) + 1e-9); v = [float(np.subtract(x, L[-1]) @ d / np.linalg.norm(np.subtract(x, L[-1]))) for x in q]; j = int(np.argmax(v))
                if v[j] < .3: break
            else: j = 0
            L.append(q[j]); seen.add(q[j])
        out.append(np.array(L))
    # 向きのそろった端どうしを、10画素までのすき間でつなぐ
    out = [l for l in out if len(l) >= 8]; done = False
    while not done:
        done = True
        for i in range(len(out)):
            for j in range(len(out)):
                if i == j: continue
                a, b = out[i], out[j]; g = b[0] - a[-1]; r = np.linalg.norm(g)
                if r > 14: continue
                u, v = a[-1] - a[-min(12, len(a))], b[min(11, len(b) - 1)] - b[0]
                if u @ v > .9 * np.linalg.norm(u) * np.linalg.norm(v) and (r < 3 or g @ u > .85 * r * np.linalg.norm(u)): out[i] = np.r_[a, b]; out.pop(j); done = False; break
            if not done: break
    return out


def trace(sh, sheet, of, px=1400, least=42., dark=.17):
    """sh: part.Shot。least: 短い線は使わない mm。戻り値 [{"p": [[x,y,z]…], "w": [太さ…], "d": 濃さ}]（素体の座標 mm）"""
    import cv2
    from skimage.morphology import skeletonize
    from scipy.ndimage import distance_transform_edt, gaussian_filter1d
    from .. import part
    out = []; mine = [j for j, x in enumerate(sh.names) if x[0] in of]
    for i, c in enumerate(sh.C):
        if c["pitch"] or c["yaw"] not in VIEWS: continue
        mm = c["h"] * 1000 / px; a = sh.picture(i, px); I, N = sh.seen(c, px // 2); I = np.kron(I, np.ones((2, 2), int)); N = np.kron(N, np.ones((2, 2, 1))); g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float32); s = 1.1 / mm; k = np.clip(cv2.GaussianBlur(g, (0, 0), 3.4 * s) - cv2.GaussianBlur(g, (0, 0), .55 * s), 0, 60) / 60
        hair = np.isin(I, mine); sat = a.max(2).astype(int) - a.min(2); hair &= sat < 46      # 肌・宝石は除く
        edge = distance_transform_edt(hair) * mm; m = (k > dark) & (edge > 3.2) & (N[..., 2] > .55 if c["yaw"] != 135 else (N[..., 2] > .80)); sk = skeletonize(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0); o, r, u, n = (np.array(c[q]) for q in "orun")
        for L in _walk(sk):
            if len(L) * mm < least: continue
            p = np.stack([gaussian_filter1d(L[:, q].astype(float), 7, mode="nearest") for q in (0, 1)], 1)[::max(1, int(round(4 / mm)))]; yi, xi = L[::max(1, int(round(4 / mm)))].T[:, : len(p)]
            if len(p) < 4: continue
            X = (p[:, 1] + .5) / px - .5; Y = .5 - (p[:, 0] + .5) / px; O = o * 1000 + (X[:, None] * r + Y[:, None] * u) * c["h"] * 1000; d = k[yi, xi]; out.append(dict(view=c["yaw"], p=O.round(2).tolist(), n=n.round(4).tolist(), d=round(float(np.median(d)), 2)))
    return out


def build(base, hair, lines, k, width=1.0):
    """lines: trace の結果。k: 素体の座標の倍率（いまの体の大きさ ÷ 素体の大きさ）。髪の面へ向きに沿って当て、帯にする"""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    from scipy.spatial import cKDTree
    if not lines: return None
    keys = {q: v for q, v in hair.keys.items() if q.startswith("AFXF_Design")}; V, T, col, o = [], [], [], 0; trees = {}
    own = np.zeros(len(hair.T), int) if getattr(hair, 'piece', None) is None else hair.piece[hair.T[:, 0]]
    y0 = float(base.landmarks["chin"][1]); both = [(q, sg) for q in lines for sg in ((1, -1) if q["view"] in (90, 135) else (1,))]      # 横の絵の線は、左右それぞれの面に当てる
    for q, sg in both:
        a = q["view"]; M = np.array([1, sg, 1.]); name = {90: "AFXF_Design90_", 135: "AFXF_Design135_", 180: "AFXF_Design180"}.get(a); name = name and (name if a == 180 else name + "RL"[sg < 0]); D = keys.get(name)
        if name not in trees: W = hair.V + (D if D is not None else 0); trees[name] = (Tree(W, hair.T), W)
        tr, W = trees[name]; P = (np.array(q["p"]) / 1000 * k - [0, y0, 0]) * M + [0, y0, 0]; n = np.array(q["n"]) * M; h, t = tr.ray(P + n * 1.2, np.broadcast_to(-n, P.shape), 2.4); ok = t >= 0
        if ok.sum() < 4: continue
        X = (P + n * 1.2 - n * np.where(ok, h, 0)[:, None]); z = X @ n
        for g in np.split(np.arange(len(P)), np.flatnonzero((np.abs(np.diff(np.where(ok, z, -9))) > .004) | ~ok[1:] | ~ok[:-1] | (np.diff(own[np.maximum(t, 0)]) != 0)) + 1):      # 段差と房の境をまたぐ所で切る。またぐと、重なった房を交互に拾ってぎざぎざになる。境の線は房の輪郭線が出す
            if len(g) < 7: continue
            zg = gaussian_filter1d(maximum_filter1d(z[g], 5, mode='nearest'), 2., mode='nearest'); x = X[g] + n * (zg - z[g])[:, None]; f = hair.T[t[g]]; N = unit(np.cross(W[f[:, 1]] - W[f[:, 0]], W[f[:, 2]] - W[f[:, 0]])); N = N * np.sign(N @ n)[:, None]
            for j in range(3): N[1:-1] = unit(N[:-2] + 2 * N[1:-1] + N[2:])
            s = np.linspace(0, 1, len(g)); w = width * (.45 + .6 * min(1., q["d"] * 1.6)) * .00105 * np.clip(np.minimum(s * 4, (1 - s) * 2.6), .1, 1); tg = unit(np.gradient(x, axis=0)); sd = np.cross(tg, N); x = x + N * .0013
            if D is not None:      # 角度の補正を入れた形の上で当てたので、休止の形へ戻す
                x = x - (D[f] / 1).mean(1)
            v = np.concatenate([x - sd * (w / 2)[:, None], x + sd * (w / 2)[:, None]]); m = len(g); e = np.arange(m - 1); F = np.r_[np.stack([e, e + m, e + m + 1], 1), np.stack([e, e + m + 1, e + 1], 1)]; c = v[F]; F = F if (np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]) @ np.eye(3) * np.r_[N[:-1], N[:-1]]).sum() > 0 else F[:, ::-1]
            V.append(v); T.append(F + o); o += len(v); col.append(np.full(len(v), min(.8, .30 + .7 * q["d"])))
    if not V: return None
    V, T, d = np.concatenate(V), np.concatenate(T), np.concatenate(col)[:, None]; e, j = cKDTree(hair.V).query(V, k=3); w = 1 / (e + 1e-4); w /= w.sum(1, keepdims=True); mix = lambda A: (np.asarray(A)[j] * w.reshape(w.shape + (1,) * (np.ndim(A) - 1))).sum(1); ink = np.array(lin("#8f849b")); c = mix(hair.col); p = Part("Halo_HairLines", V, T, [Material("Hair Lines", (1, 1, 1), "hair", vcol=True, ink=0.)], col=c + (ink - c) * d, W={q: np.asarray(x)[j[:, 0]] for q, x in hair.W.items()}, ink=np.zeros(len(V))); base.add(p)
    for q, x in hair.keys.items(): p.keys[q] = mix(x)
    return p
