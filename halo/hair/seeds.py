# Copyright (c) 2026 Lida
"""色分けの絵が無いとき、種の点を数か所打つだけで、線画の線を境に色分けを作る。

    python -m halo hair --learn 名前 --art 絵.png --seeds 種.json

種.json はコマごとに、部位の名前と、その部位の中の点を書く。点はコマの中の割合（左上が 0,0・右下が 100,100）。
  {"正面": {"前髪": [[50,30], [[38,35],[35,52]]], "肌": [[50,66]], "目": [[40,57],[62,57]]}, "真横": {…}, "真後ろ": {…}}
[x, y] は1点、[[x, y], [x, y], …] は線。1つの部位が線で細かく分かれている絵では、分かれた所ごとに打つ。
部位は 前髪・横髪・後ろ髪・髪留め・肌・目・服・飾り。背景は、絵の縁からつながる無地の所を自動で読む（髪に囲まれた背景だけ "背景" と打つ）。

境の決め方：どの種からの道のりがいちばん短いか。道のりは、濃い線を横切る所と、色が変わる所で大きく伸びる。"""
import json
from pathlib import Path
import numpy as np

VIEWS = ("正面", "斜め", "真横", "真後ろ")
SIDE = 720                                                # 解くときの、コマの縦の画素


def ground(a, tol=26, flat=7, big=1.5e-3):
    """絵の縁からつながる無地の背景と、髪や首に囲まれた、背景と同じ色の広い所"""
    import cv2
    h, w = a.shape[:2]; e = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]]); c = np.median(e, 0); m = (np.abs(a.astype(int) - c).max(-1) < tol).astype(np.uint8); n, l = cv2.connectedComponents(m); k = np.unique(np.r_[l[0], l[-1], l[:, 0], l[:, -1]]); out = np.isin(l, k[k > 0]) & (m > 0)
    m = (np.abs(a.astype(int) - c).max(-1) < flat).astype(np.uint8); m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((max(3, h // 260) | 1,) * 2, np.uint8)); n, l, s, _ = cv2.connectedComponentsWithStats(m); return out | np.isin(l, [i for i in range(1, n) if s[i, 4] > big * h * w])


def spread(a, marks, none, tint=1 / 12):
    """絵 a（縦横は marks と同じ）の上で、種 marks（-1 は無し）を、線をまたがずに広げる → 番号の絵（届かない所は -1）。tint は、色の変わり目の重さ"""
    import cv2
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    h, w = marks.shape; s = a.astype(np.float32); g = s @ np.float32([.3, .59, .11]); r = max(3, round(h * .012)) | 1
    line = np.clip((cv2.morphologyEx(g, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r))) - g) / 60, 0, 1.5); lab = cv2.cvtColor((s / 255).astype(np.float32), cv2.COLOR_RGB2LAB); i = np.arange(h * w).reshape(h, w); E = []
    for p, q, d in ((np.s_[:, :-1], np.s_[:, 1:], 1.), (np.s_[:-1], np.s_[1:], 1.), (np.s_[:-1, :-1], np.s_[1:, 1:], 1.414), (np.s_[:-1, 1:], np.s_[1:, :-1], 1.414)):
        c = np.linalg.norm(lab[p] - lab[q], axis=-1); E.append((i[p].ravel(), i[q].ravel(), (d * (.02 + c * tint + 3. * (line[p] + line[q]) / 2)).ravel()))
    A, B, C = (np.concatenate(x) for x in zip(*E)); ok = ~none.ravel()[A] & ~none.ravel()[B]; G = coo_matrix((C[ok], (A[ok], B[ok])), (h * w,) * 2).tocsr(); m = marks.ravel(); src = np.flatnonzero((m >= 0) & ~none.ravel())
    if not len(src): raise ValueError("種が、背景の上にしかありません。部位の中へ打ち直してください")
    d, _, o = dijkstra(G, directed=False, indices=src, min_only=True, return_predecessors=True); return np.where(np.isfinite(d) & ~none.ravel(), m[np.maximum(o, 0)], -1).reshape(h, w)


def solve(a, seeds, names):
    """1コマの絵と種 → 部位の番号（names の順）"""
    import cv2
    H, W = a.shape[:2]; k = min(1., SIDE / H); h, w = round(H * k), round(W * k); none = cv2.resize(ground(a).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0; m = np.full((h, w), -1, int)
    for n, P in seeds.items():
        if n not in names: raise ValueError(f"種の部位「{n}」が分かりません。使えるのは {'・'.join(names)} です")
        t = np.zeros((h, w), np.uint8)
        for q in P:
            q = np.atleast_2d(np.asarray(q, float))
            if q.shape[1] != 2 or q.min() < 0 or q.max() > 100: raise ValueError(f"種「{n}」の点 {np.round(q, 1).tolist()} は、[x, y] か [[x, y], …] を 0〜100 で書いてください")
            q = np.round(q / 100 * [w - 1, h - 1]).astype(int); cv2.polylines(t, [q.reshape(-1, 1, 2)], False, 1, 1); t[q[:, 1], q[:, 0]] = 1
        m[t > 0] = names.index(n)
    z = spread(cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA), m, none); z = np.where(z < 0, names.index("背景"), z); return cv2.resize(z.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)


def parts(art, seeds, views=(0, None, 1, 2), cols=None, rows=None, out=None):
    """絵と種 → 色分けの絵（絵と同じ大きさ）"""
    from PIL import Image
    from . import learn
    Image.MAX_IMAGE_PIXELS = None; seeds = json.loads(Path(seeds).read_text("utf8")) if isinstance(seeds, (str, Path)) else seeds; a = np.asarray(Image.open(art).convert("RGB")); x = set(seeds) - set(VIEWS)
    if x: raise ValueError(f"種のコマの名前「{'、'.join(sorted(x))}」が分かりません。使えるのは {'・'.join(VIEWS)} です")
    names = list(learn.NAMES); col = np.array([learn.rgb({"前髪": "#00FFFF", "横髪": "#0080FF", "後ろ髪": "#008000", "髪留め": "#FFFF00", "肌": "#FF8000", "目": "#FF00FF", "服": "#FFFFFF", "背景": "#000000", "飾り": "#804000"}[n]) for n in names], np.uint8)
    b = np.zeros_like(a); I = np.arange(a.shape[0] * a.shape[1]).reshape(a.shape[:2]); C = learn.cut(a, views, cols, rows); J = learn.cut(I, views, cols, rows)
    for n, c, j in zip(VIEWS, C, J):
        if c is None: continue
        if n not in seeds: raise ValueError(f"「{n}」のコマの種がありません")
        b.reshape(-1, 3)[j.ravel()] = col[solve(c, seeds[n], names)].reshape(-1, 3)
    if out: Image.fromarray(b).save(out)
    return b


def overlay(a, b, k=.45):
    """確かめ用：絵に色分けを薄く重ねる"""
    return (a * (1 - k) + b * k).astype(np.uint8)
