# Copyright (c) 2026 Lida
"""面の傾きを、設定画の法線の絵と3Dで、高さごとの表に並べる。

    python -m halo slope projects/<名前> [--view 0] [--z 100 122] [--at 0 5 8.5] [--across 高さ …] [--only 胴着 Face.Skin] [--step 1]
                                          [--out 図.png]      設定画のグレースケールと、同じ光・同じ灰色の3Dを、正面から真横まで並べた図も書く

輪郭のずれ（halo contour）は、面が輪郭まで回り込んでいるかを見ない。輪郭が3mm以内で重なっていても、丸みが坂になっていることがある。
縦の表だけで決めない。横の表（--across の高さ）で、左右の丸みが外へ回り込んでいるかも見る。リダの胸は縦が合っていても、横は中心から7cmまで平らだった。
傾きは度。縦：＋が上向き、−が下向き。横：＋が外向き。0 の高さが頂点、いちばん大きい所が境目、0 の前後の変わり方が丸みの強さ。
保存した人物（halo notes <作品> --build）を読むので、組み直さずに数十秒で出る。--view はシートのコマの番号、--at は体の中心からの横の位置 cm（真横のコマでは前後の位置）。"""
import numpy as np


def angles(A, along, y, z, at, Z, half=.006, deep=.003):
    """向きの絵 A（右・上・手前）から、横の位置 at の帯の、高さ Z ごとの傾きの中央値（度）。無い所は None"""
    j = np.abs(y - at) < half; q = A[:, j]; ok = np.linalg.norm(q, axis=2) > .5; g = np.degrees(np.arctan2(q[..., along], np.maximum(q[..., 2], .05))); out = []
    for h in Z: m = ok & (np.abs(z - h) < deep)[:, None]; out.append(int(round(float(np.median(g[m])))) if m.sum() > 3 else None)
    return out


def across(A, y, z, h, Y, half=.0028, deep=.0022):
    """向きの絵 A の、高さ h での横の傾き（度、＋が外向き）。中心からの距離 Y ごとの、左右の平均。片側しか無ければその側"""
    i = np.abs(z - h) < deep; q = A[i]; ok = np.linalg.norm(q, axis=2) > .5; g = np.degrees(np.arctan2(q[..., 0], np.maximum(q[..., 2], .05))); out = []
    for c in Y:
        v = [s * float(np.median(g[ok & m[None]])) for s in (1, -1) for m in (np.abs(y - s * c) < half,) if (ok & m[None]).sum() > 3]
        out.append(int(round(np.mean(v))) if v else None)
    return out


def pictures(eyes, sheet, i, only=None, px=700):
    """(設定画の向き, 3Dの向き, 横の位置 m, 高さ m)。どちらも同じカメラの、右・上・手前"""
    import cv2
    from . import maps
    from .core.geom import Tree
    a, c = eyes.panel(sheet, i); q = eyes.cams(sheet); f = eyes.sheets[sheet].with_suffix(".png"); m = maps.load(f, "normal"); b = maps.box(q, i, m.shape[1], m.shape[0]); w = round(px * a.shape[1] / a.shape[0]); an = cv2.resize(m[b[1]:b[3], b[0]:b[2]], (w, px), interpolation=cv2.INTER_AREA).astype(float) / 127.5 - 1; an /= np.maximum(np.linalg.norm(an, axis=2, keepdims=True), 1e-9)
    V, T, I = eyes.shot.V.astype(float), eyes.shot.T, eyes.shot.id
    if only: T = T[np.array([str(n[0] if isinstance(n, (tuple, list)) else n).startswith(tuple(only)) for n in eyes.shot.names])[I]]
    n0 = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); g = np.unique(np.round(V / 2e-5).astype(np.int64), axis=0, return_inverse=True)[1].ravel(); F = np.stack([sum(np.bincount(g[T[:, k]], n0[:, d], g.max() + 1) for k in range(3)) for d in range(3)], 1); N = F[g]; N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-15)
    x = ((np.arange(w) + .5) / px - w / px / 2) * c["h"]; y = (.5 - (np.arange(px) + .5) / px) * c["h"]; X, Y = np.meshgrid(x, y); P = (c["o"] + X[..., None] * c["r"] + Y[..., None] * c["u"] + c["n"] * 2).reshape(-1, 3); d, t = Tree(V, T).ray(P, np.broadcast_to(-c["n"], P.shape) + 0., 5.); on = t >= 0; k = T[t[on]]; Q = P[on] - c["n"] * d[on][:, None]; A, B, C = (V[k[:, j]] for j in range(3)); e = np.cross(B - A, C - A); s = np.maximum((e * e).sum(1), 1e-20); u = (np.cross(C - B, Q - B) * e).sum(1) / s; v = (np.cross(A - C, Q - C) * e).sum(1) / s; n = u[:, None] * N[k[:, 0]] + v[:, None] * N[k[:, 1]] + (1 - u - v)[:, None] * N[k[:, 2]]; n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12); n = n @ np.stack([c["r"], c["u"], c["n"]], 1); n *= np.where(n[:, 2:] < 0, -1, 1); M = np.zeros((px * w, 3)); M[on] = n
    return an, M.reshape(px, w, 3), x + float(c["o"] @ c["r"]), y + float(c["o"][2])


def board(eyes, sheet, z, views=(0, 1, 2), size=(760, 560), at=.5):
    """設定画のグレースケールと、同じ光の3D（どちらも同じカメラ）を、コマごとに横へ並べた絵。at は横の中心（0〜1）"""
    import cv2
    from . import maps
    f = eyes.sheets[sheet].with_suffix(".png"); G, q, R = maps.load(f, "gray"), eyes.cams(sheet), []
    for i in views:
        a, c = keep = eyes.panel(sheet, i); b = maps.box(q, i, G.shape[1], G.shape[0]); zoom = (at, .5 + (c["o"][2] - (z[0] + z[1]) / 200) / c["h"], (z[1] - z[0]) / 100 / c["h"]); eyes.pic[(sheet, i)] = (cv2.resize(G[b[1]:b[3], b[0]:b[2]], a.shape[1::-1], interpolation=cv2.INTER_AREA), c)
        try: A = eyes.art(sheet, i, size, zoom)
        finally: eyes.pic[(sheet, i)] = keep
        R.append(np.concatenate([np.asarray(A)[..., :3], eyes.mold(sheet, i, size, zoom)], 1))
    return np.concatenate(R)


def run(project, sheet="body8", view=0, z=(100., 122.), at=(0., 5., 8.5), only=None, step=1., out=None, lines=None, side=(.4, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10)):
    from .notes import Scene
    from .notes_auto import Eyes
    if z[0] >= z[1] or step <= 0: raise ValueError("--z は 下 上 の順（cm）、--step は正の数")
    eyes = Eyes(Scene(project))
    if sheet not in eyes.sheets: raise ValueError(f"シート {sheet} がありません。使えるシート: {', '.join(eyes.sheets)}")
    an, M, y, h = pictures(eyes, sheet, view, only); Z = np.arange(z[1], z[0] - 1e-9, -step); rows = []; print("縦の傾き（度、＋が上向き）\n高さ cm      " + " ".join(f"{v:5g}" for v in Z)); show = lambda L: " ".join("    -" if v is None else f"{v:5d}" for v in L)
    for a in at:
        A, B = (angles(q, 1, y, h, a / 100, Z / 100) for q in (an, M)); far = [(abs(p - q), k) for k, (p, q) in enumerate(zip(A, B)) if p is not None and q is not None]; print(f"横 {a:4g} 設定画 {show(A)}\n        3D     {show(B)}"); rows.append(dict(横=a, 高さ=[float(v) for v in Z], 設定画=A, 今=B, ずれの中央値=float(np.median([v for v, _ in far])) if far else None, いちばん違う高さ=float(Z[max(far)[1]]) if far else None))
    wide = []; lines = np.round(np.linspace(z[1], z[0], 6)[1:-1], 1) if lines is None else lines
    if len(lines) and abs(float(eyes.cams(sheet)["cams"][view].get("yaw", 0))) % 180 < 1:      # 左右の平均なので、正面・真後ろのコマだけ
        print("横の傾き（度、＋が外向き。左右の平均）\n中心から cm  " + " ".join(f"{v:5g}" for v in side))
        for v in lines:
            A, B = (across(q, y, h, v / 100, np.array(side) / 100) for q in (an, M)); print(f"高さ {v:5g} 設定画 {show(A)}\n           3D     {show(B)}"); d = [abs(p - q) for p, q in zip(A, B) if p is not None and q is not None]; wide.append(dict(高さ=float(v), 横=list(side), 設定画=A, 今=B, ずれの中央値=float(np.median(d)) if d else None))
    if out:
        from PIL import Image
        Image.fromarray(board(eyes, sheet, z, [k for k in (0, 1, 2) if k < len(eyes.cams(sheet)["cams"])])).save(out)
    return dict(コマ=view, 表=rows, 横の表=wide, **(dict(絵=str(out)) if out else {}))
