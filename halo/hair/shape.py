# Copyright (c) 2026 Lida
"""髪の形の地図：設定画の色分けと3Dの区画（前髪・横髪・後ろ髪・編み込み）を重ねて、どこの形が違うかを色と mm で出す。

  {"map": "hair16", "views": [0, 3, 6, 9], "out": "図.png"}
図は1向きにつき5枚。無地（設定画・3D）、区画（設定画・3D）、差。差の色：
  青 設定画では髪なのに、3Dに髪が無い　赤 3Dの髪が余る　黄 髪どうしだが区画が違う　灰 合っている　白 飾りに隠れて比べられない
表は、高さごとの、区画の左右の端（設定画 → 3D の差 mm。＋は絵の右へずれている）。見た目の合否は決めない"""
import numpy as np
from ..core.geom import Tree
from .art import HAIR
from .desk import COLOR, region
MISS, EXTRA, WRONG, SAME, HIDE = (30, 110, 230), (225, 55, 50), (245, 195, 40), (196, 198, 204), (246, 246, 248)


def seen(d, sheet, i, px):
    """3Dの区画 (px,px)：0〜3 髪、4 顔と体、5 飾り・服、-1 何も無い"""
    d.ready(sheet); c = d.panel(sheet, i)[1]; g = (np.arange(px) + .5) / px - .5; X, Y = np.meshgrid(g * c["h"], -g * c["h"]); n = c["n"]
    O = (c["o"] + X[..., None] * c["r"] + Y[..., None] * c["u"] + n * 1.5).reshape(-1, 3); _, t = Tree(d.shot.V, d.shot.T).ray(O, np.broadcast_to(-n, O.shape), 4.); I = np.where(t >= 0, d.shot.id[np.maximum(t, 0)], -1).reshape(px, px)
    names = d.shot.names; kind = np.full(len(names) + 1, 5); hair = {p.id: HAIR.index(region(p)) for p in d.hair.pieces}
    for k, (part, piece) in enumerate(names): kind[k] = hair.get(piece, 5) if part.startswith("髪 ") else 4 if part.startswith(("Face", "Body", "Eye", "Mouth")) else 5
    kind[-1] = -1; return kind[I], c


def drawn(d, sheet, i, px):
    """設定画の区画 (px,px)：0〜3 髪、4 顔と体、5 飾り・服、-1 何も無い"""
    a = d.art_; M = np.full((px, px), 5); bg = a.tile(sheet, i, "parts", px).max(2) < 48
    for k in ("肌", "耳", "目"): M[a.mask(sheet, i, (k,), px)] = 4
    for j, n in enumerate(HAIR): M[a.mask(sheet, i, (n,), px)] = j
    M[bg] = -1; return M


def edges(M, c, j, C, step=20.):
    """高さごとの、区画 j のかたまりの左右の端 → {高さ mm: [(左, 右) mm …]}。横は頭の中心から"""
    px = len(M); mm = c["h"] / px * 1000; out = {}; z0 = c["o"] @ c["u"] * 1000; o = (c["o"] - C) @ c["r"] * 1000
    for r in range(px):
        z = z0 + (px / 2 - r - .5) * mm; k = round(z / step) * step
        if abs(z - k) > mm / 2: continue
        x = np.r_[False, M[r] == j, False]; a, b = np.flatnonzero(x[1:] & ~x[:-1]), np.flatnonzero(~x[1:] & x[:-1]); L = [((p - px / 2) * mm + o, (q - px / 2) * mm + o) for p, q in zip(a, b) if (q - p) * mm > 5]; out[k] = L
    return out


def table(A, B, c, C):
    """区画ごとの端の差。飾りに触れている端は、当てにならないので出さない"""
    rows = []; px = len(A); mm = c["h"] / px * 1000; z0 = c["o"] @ c["u"] * 1000; o = (c["o"] - C) @ c["r"] * 1000
    free = lambda M, z, x: 5 not in M[int(np.clip(px / 2 - (z - z0) / mm, 0, px - 1)), max(0, int((x - o) / mm + px / 2) - 4):int((x - o) / mm + px / 2) + 4]
    for j, n in enumerate(HAIR):
        a, b = edges(A, c, j, C), edges(B, c, j, C)
        for z in sorted(set(a) & set(b), reverse=True):
            for l, r in a[z]:
                if not b[z]: rows.append(dict(区画=n, 高さcm=round(z / 10), 設定画=[round(l), round(r)], 立体=None)); continue
                k = max(b[z], key=lambda q: min(r, q[1]) - max(l, q[0])); e = dict(区画=n, 高さcm=round(z / 10), 設定画=[round(l), round(r)], 立体=[round(k[0]), round(k[1])])
                if free(A, z, l) and free(B, z, k[0]): e["左の差"] = round(k[0] - l)
                if free(A, z, r) and free(B, z, k[1]): e["右の差"] = round(k[1] - r)
                rows.append(e)
    return rows


def paint(A, B):
    a, b = (A >= 0) & (A < 4), (B >= 0) & (B < 4); im = np.full((*A.shape, 3), 255, np.uint8); im[(A == 4) | (B == 4)] = (232, 226, 222); im[a & b] = SAME; im[a & b & (A != B)] = WRONG; im[a & ~b] = MISS; im[~a & b] = EXTRA; im[(A == 5) & b | (B == 5) & a] = HIDE
    import cv2
    for j in range(4):
        m, _ = cv2.findContours((A == j).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE); cv2.drawContours(im, [x for x in m if len(x) > 40], -1, (25, 25, 30), 2, cv2.LINE_AA)
    return im


def flat(M):
    im = np.full((*M.shape, 3), 255, np.uint8); im[M == 4] = (245, 214, 196); im[M == 5] = (205, 205, 212)
    for j, n in enumerate(HAIR): im[M == j] = COLOR[n]
    return im


def chart(d, sheet, views, px=512, look=True):
    """→ (図, {向き: 表}, {向き: {区画: 重なり}})"""
    from PIL import Image, ImageDraw
    from ..core import fonts
    rows, T, S = [], {}, {}
    for i in views:
        B, c = seen(d, sheet, i, px); A = drawn(d, sheet, i, px); T[str(i)] = table(A, B, c, d.hair.C); v = (A != 5) & (B != 5)
        S[str(i)] = {n: round(float(((A == j) & (B == j)).sum() / max((((A == j) | (B == j)) & v).sum(), 1)), 2) for j, n in enumerate(HAIR) if (A == j).sum() > 60}; L = []
        if look: g = d.art_.tile(sheet, i, "gray", px) if (d.folder / "design").exists() else None; L = [g, d.draw(sheet, i, (px, px), (.5, .5, 1.), "clay")]
        rows.append(np.concatenate(L + [flat(A), flat(B), paint(A, B)], 1))
    im = Image.fromarray(np.concatenate(rows).astype(np.uint8)); D = ImageDraw.Draw(im); F = fonts.font(20, True, "meiryob.ttc"); cams = d.art_.cams(sheet)
    for r, i in enumerate(views):
        for k, t in enumerate((["設定画の無地", "3Dの無地"] if look else []) + ["設定画の区画", "3Dの区画", "差　青 足りない　赤 余る　黄 区画違い"]):
            t = f"{cams[i]['yaw']}度　{t}" if k == 0 else t; D.rectangle((k * px + 4, r * px + 4, k * px + 14 + D.textlength(t, F), r * px + 32), fill=(30, 32, 40)); D.text((k * px + 9, r * px + 5), t, font=F, fill="white")
    return np.asarray(im), T, S


def bulk(d, sheet, step=2., low=-35, high=88):
    """髪のかさの地図：頭の中心から見た、3Dの髪の外の面 − 設定画の外形から読んだ丸み（mm）。横は向き（0 が正面、＋が本人の左）、縦は仰角。
    → (図, {束: [外へ出すぎ mm の中央値, 最大]}, 値の表)"""
    import cv2
    from PIL import Image, ImageDraw
    from ..core import fonts
    az, el = np.arange(-180, 180 + step, step), np.arange(high, low - step, -step); A, E = np.meshgrid(np.radians(az), np.radians(el)); D = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1); C = d.hair.C
    X, _, W = d.hair.outer(D.reshape(-1, 3)); r = np.linalg.norm(X - C, axis=1).reshape(A.shape) * 1000; W = np.array(W, object).reshape(A.shape); R = d.art_.dome(sheet, d.hair.head)(D.reshape(-1, 3)).reshape(A.shape) * 1000; g = r - R; bare = W == ""; g[bare] = np.nan
    v = np.clip(np.nan_to_num(g) / 14, -1, 1)[..., None]; im = np.where(v >= 0, 245 + v * (np.array([215, 40, 40]) - 245), 245 - v * (np.array([30, 90, 220]) - 245)); im[bare] = (228, 222, 214); k = 8; im = cv2.resize(im.astype(np.uint8), None, fx=k, fy=k, interpolation=0)
    names = {n: j for j, n in enumerate(dict.fromkeys(W.ravel()))}; I = np.vectorize(names.get)(W); e = cv2.resize(I.astype(np.int32).astype(np.float32), None, fx=k, fy=k, interpolation=0); im[(np.abs(np.diff(e, axis=0, prepend=e[:1])) + np.abs(np.diff(e, axis=1, prepend=e[:, :1]))) > 0] = (60, 60, 70)
    pic = Image.new("RGB", (im.shape[1] + 60, im.shape[0] + 74), "white"); pic.paste(Image.fromarray(im), (50, 36)); q = ImageDraw.Draw(pic); F = fonts.font(16, False); q.text((50, 8), "髪のかさ（3D − 設定画の丸み）　赤 14mm 外へ出すぎ　白 合っている　青 14mm 足りない　灰 髪が無い", font=F, fill="black")
    for a in range(-180, 181, 30): q.text((50 + (a + 180) / step * k - 12, im.shape[0] + 40), f"{a}°", font=F, fill="black")
    for a in range(-30, 91, 30): q.text((6, 36 + (high - a) / step * k - 10), f"{a}°", font=F, fill="black")
    T = {}
    for n in names:
        if n:
            m = W == n; T[n] = [round(float(np.median(g[m]))), round(float(np.nanmax(g[m]))), int(m.sum())]
            if m.sum() > 60: y, x = np.argwhere(m).mean(0); q.text((50 + x * k - 30, 36 + y * k - 8), f"{n} {T[n][0]:+d}", font=F, fill="black")
    return np.asarray(pic), T, dict(az=az, el=el, gap=g, who=W)
