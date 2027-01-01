# Copyright (c) 2026 Lida
"""手本の絵（4方向のシートと色分け）から、服の寸法を読み、布の陰としわを服の絵へ焼く。見本（styles.py）を作るときに1度だけ使う。

shell の服は、体型が違っても同じ網目・同じ貼り方になる。焼いた絵は、そのまま別の人物でも使える。"""
import numpy as np
from ..core.geom import Tree, normals, unit
rgb = lambda c: np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)])


class Sheet:
    """並び1段分の手本。art 絵 (縦, 横, 3)、parts 色分け、cams 段の4つのカメラ"""
    def __init__(s, file, row, cols=4):
        import json
        from pathlib import Path
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None; f = Path(file); im = [np.asarray(Image.open(p).convert("RGB")) for p in (f, f.with_name(f.stem + "_parts.png"))]; n = im[0].shape[1] // cols; s.n = n; s.art, s.part = ([a[row * n:row * n + n, i * n:i * n + n].astype(np.float32) for i in range(cols)] for a in im)
        q = json.loads(f.with_suffix(".json").read_text("utf8")); s.cams = [{k: np.array(v, float) if isinstance(v, list) else v for k, v in c.items()} for c in q["cams"][row * cols:row * cols + cols]]
    def mask(s, i, colors): return np.any([np.abs(s.part[i] - rgb(c)).max(2) < 60 for c in colors], 0)
    def pixel(s, i, P):
        """世界の点 → 絵の画素 (横, 縦)"""
        c = s.cams[i]; k = s.n / c["h"]; d = P - c["o"]; return s.n / 2 - .5 + d @ c["r"] * k, s.n / 2 - .5 - d @ c["u"] * k


def charts(p, V, N, px):
    """服の格子ごとに、絵の1画素ずつの (場所, 向き)。戻り値 {格子: (行の範囲, 列の範囲, 点, 向き)} と絵の大きさ"""
    from scipy.ndimage import map_coordinates
    W, H = p.aspect; w, h = int(np.ceil(W / px)), int(np.ceil(H / px)); o, out = getattr(p, "start", 0), {}
    for name, (x, y, a, b, n, m) in p.rect.items():
        k = np.arange(o, o + n * m).reshape(n, m); o += n * m; u, v = p.uv[k[0], 0] * w - .5, p.uv[k[:, 0], 1] * h - .5; r = np.arange(max(0, int(np.floor(v[0])) - 2), min(h, int(np.ceil(v[-1])) + 3)); c = np.arange(max(0, int(np.floor(u[0])) - 2), min(w, int(np.ceil(u[-1])) + 3)); g = np.meshgrid(np.clip((r - v[0]) / (v[-1] - v[0]), 0, 1) * (n - 1), np.clip((c - u[0]) / (u[-1] - u[0]), 0, 1) * (m - 1), indexing="ij")
        f = lambda X: np.stack([map_coordinates(X[k][..., i], g, order=1, mode="nearest") for i in range(3)], -1); out[name] = r, c, f(V), unit(f(N))
    return out, (h, w)


def bake(p, V, scene, sheet, colors, mirror=True, px=.0010, views=(0, 1, 2, 3), gain=None, edge=3.6, least=.22, through=False):
    """服 p の絵を焼く。V はシートと同じ立ち姿の点、scene (点, 三角) は隠れを調べる全部の形。
    colors は色分けの絵での、この服の色。{"袖": [色], "": [色]} と書くと、格子の名前ごとに読み分ける。gain は向き（0 正面・1 斜め・2 横・3 後ろ）ごとの選ばれやすさ。
    views 使う向き。{"胴": [0, 3], "": [0, 1, 2, 3]} のように、格子の名前ごとに書ける（着物のように、胴と袖が同じ色のとき、横の絵の袖を胴へ写さない）。
    least 絵に対する面の傾き（cos）が、これより小さい所は読まない（格子の名前ごとに書ける）。
    through 内側の面（靴の内側のように、どの絵にも写らない横の面）へ、外側の絵を写す。
    mirror 左右対称の服なら、片側だけの絵を反対側にも使う。戻り値 (絵 uint8, 読めた割合)"""
    import cv2
    from scipy.ndimage import distance_transform_edt, gaussian_filter
    n = len(p.front) if hasattr(p, "start") else int(p.front.sum()); T = p.T[(p.T < n).all(1)]; Nn = normals(V[:n], T, p.weld[:n]); C, (h, w) = charts(p, V, Nn, px); tree = Tree(*scene); img = np.zeros((h, w, 3), np.float32); known = np.zeros((h, w), bool); gain = {0: 1.7, 3: 1.7, **{int(k): v for k, v in (gain or {}).items()}}; memo = {}; mine = lambda x, name: next(v for k, v in sorted(x.items(), key=lambda y: -len(y[0])) if k in name) if isinstance(x, dict) else x
    def far_(i, L):
        if (i, tuple(L)) not in memo: m = cv2.morphologyEx(cv2.morphologyEx(sheet.mask(i, L).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0; memo[i, tuple(L)] = distance_transform_edt(m).astype(np.float32)
        return memo[i, tuple(L)]
    for name, (r, c, P, N) in C.items():
        S, L = [], []; own, look, low = mine(colors, name), mine(views, name), mine(least, name); seen = [far_(i, own) for i in look]
        for i, far in zip(look, seen):
            side = abs(sheet.cams[i]["n"][1]) > .1
            for sg, inn in ([(1, 0), (-1, 0)] if mirror and side else [(1, 0)]) + ([(1, 1), (-1, 1)] if through and side else []):
                f = np.array([1., sg, 1.]); d = sheet.cams[i]["n"] * f; cos = N @ (d * [1, -1, 1] if inn else d); x, y = sheet.pixel(i, P * f); mp = lambda A, o=cv2.INTER_LINEAR: cv2.remap(A, x.astype(np.float32), y.astype(np.float32), o, borderMode=cv2.BORDER_CONSTANT); ok = (cos > low) & (mp(far) > edge); j = np.flatnonzero(ok)
                if len(j) and not inn: Q = P.reshape(-1, 3)[j] + N.reshape(-1, 3)[j] * .002 + d * .003; t = tree.ray(Q, np.broadcast_to(d, Q.shape) + 0., 1.)[0]; ok.reshape(-1)[j[np.isfinite(t)]] = False
                ok = cv2.morphologyEx(ok.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)) > 0      # 隠れの境のぎざぎざを落とす
                k_, lab, st, _ = cv2.connectedComponentsWithStats(ok.astype(np.uint8), connectivity=4); ok &= (st[:, 4] > 260)[lab]      # 小さい切れ端は使わない
                S.append(np.where(ok & (P[..., 1] * d[1] > 0) if inn else ok, np.clip(cos, 0, 1) * (.35 if inn else gain.get(i, 1.)), 0)); L.append(np.clip(mp(sheet.art[i], cv2.INTER_CUBIC), 0, 255))
        S, L = np.stack(S), np.stack(L); B = np.stack([gaussian_filter(q.astype(np.float32), 6) for q in S]); best = B.argmax(0); w_ = np.stack([gaussian_filter((best == q).astype(np.float32), 3.) * (S[q] > 0) for q in range(len(S))]); t = w_.sum(0); X = (L * w_[..., None]).sum(0) / np.maximum(t, 1e-6)[..., None]; k = t > .02; img[np.ix_(r, c)] = np.where(k[..., None], X, img[np.ix_(r, c)]); known[np.ix_(r, c)] |= k
    got = float(known.mean()); full = np.zeros((h, w), bool)
    for r, c, *_ in C.values(): full[np.ix_(r, c)] = True
    # 読めた所の端に残った輪郭線の色は、外してから広げる（黒いにじみになる）
    a = known.astype(np.float32); lum = img.mean(2) * a; mean = cv2.blur(lum, (41, 41)) / np.maximum(cv2.blur(a, (41, 41)), 1e-4); rim = known & (cv2.erode(known.astype(np.uint8), np.ones((23, 23), np.uint8)) == 0) & (lum < mean * .72); known &= cv2.dilate(rim.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0
    img = spread(img, known); return np.clip(img + .5, 0, 255).astype(np.uint8), round(float((known & full).sum() / full.sum()), 3)


def spread(img, known):
    """読めなかった所を、まわりの色からなだらかに広げて埋める（小さい絵から順に）"""
    import cv2
    A, K = [img * known[..., None]], [known.astype(np.float32)]
    while max(A[-1].shape[:2]) > 2: s = (max(1, A[-1].shape[1] // 2), max(1, A[-1].shape[0] // 2)); a, k = (cv2.resize(x, s, interpolation=cv2.INTER_AREA) for x in (A[-1], K[-1])); A.append(a); K.append(k)
    X = A[-1] / np.maximum(K[-1], 1e-6)[..., None]
    for a, k in zip(A[-2::-1], K[-2::-1]): X = cv2.resize(X, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR).reshape(a.shape); X = a + X * (1 - k)[..., None]
    return X


def grid_part(p, back=False):
    """1枚の布（cape）を、bake が読める形で見せる。back なら裏の面"""
    from types import SimpleNamespace
    n, m = p.grid; k = n * m; X = p.V[:k].reshape(n, m, 3); W = float(np.linalg.norm(np.diff(X, axis=1), axis=2).sum(1).max()); H = float(np.linalg.norm(np.diff(X, axis=0), axis=2).sum(0).max()); o = k if back else 0; T = np.asarray(p.T); T = T[((T >= o) & (T < o + k)).all(1)]
    return SimpleNamespace(front=np.r_[np.zeros(o, bool), np.ones(k, bool)], T=T, weld=np.arange(o + k), uv=p.uv, aspect=(W, H), rect={"布": (0, 0, 1, 1, n, m)}, start=o)


def foot_table(sheet, colors, top, pivot=None, steps=30, floor=None):
    """靴の外形を、手本の横・正面・後ろの絵から読む → shell の kind "foot" の (pivot, rows)。top は口の高さ cm。
    横の絵で、甲の上の1点（pivot）から放射状に、甲までと底までの長さを読む。幅は、かかと側は後ろの絵、つま先側は正面の絵から"""
    import cv2
    def grid(i): c = sheet.cams[i]; k = sheet.n / c["h"] / 100; return k, c["o"] @ c["r"] * 100, c["o"] @ c["u"] * 100
    mask = lambda i: cv2.morphologyEx(sheet.mask(i, colors).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    k, ox, oz = grid(2); m = mask(2); sg = float(sheet.cams[2]["r"][0]); n = sheet.n; at = lambda x, z: m[np.clip((n / 2 - (z - oz) * k).astype(int), 0, n - 1), np.clip((n / 2 + (x * sg - ox) * k).astype(int), 0, n - 1)]
    r_, c_ = np.nonzero(m); Z = (n / 2 - r_) / k + oz; X = ((c_ - n / 2) / k + ox) * sg; q = Z < top; X, Z = X[q], Z[q]; lo = float(Z.min()) if floor is None else floor
    if pivot is None: k_ = np.abs(Z - top + .4) < .4; pivot = [float(X[k_].max()) + 3.2, top]
    a = np.degrees(np.arctan2(Z - pivot[1], X - pivot[0])) % 360; end = float(np.percentile(a, 99.9)); A = np.linspace(180, end, steps); R = np.arange(0, 32, .04); out = []
    def wide(i):
        k, oy, oz = grid(i); mm = mask(i); s_ = float(sheet.cams[i]["r"][1])
        def f(z): row = mm[int(np.clip(n / 2 - (z - oz) * k, 0, n - 1))]; y = ((np.flatnonzero(row) - n / 2) / k + oy) * s_; y = y[y > 0]; return (np.percentile(y, 1), np.percentile(y, 99)) if len(y) > 4 else (np.nan, np.nan)
        return f
    fr, bk = wide(0), wide(3)
    for t in A:
        d = np.radians(t); on = at(pivot[0] + R * np.cos(d), pivot[1] + R * np.sin(d))
        if on.sum() < 4: continue
        r0, r1 = R[on][0], R[on][-1]; zc = pivot[1] + (r0 + r1) / 2 * np.sin(d); w = np.clip((t - 215) / 40, 0, 1); a_, b_ = bk(max(zc, lo + .6)), fr(max(min(zc, lo + 3.5), lo + .6)); y = [np.nanmean([a_[j]]) * (1 - w) + b_[j] * w if np.isfinite(a_[j]) else b_[j] for j in (0, 1)]; out.append([round(float(v), 2) for v in (t, r0, r1, *y)])
    return [round(float(v), 2) for v in pivot], out
