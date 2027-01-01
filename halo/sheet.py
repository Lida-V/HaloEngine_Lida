# Copyright (c) 2026 Lida
"""原画との差を測る。"""
import json


def compare(m, mm, points, reference, out, landmarks=None):
    """外形を高さでそろえて重ねる。landmarks は {"名前": [x, y]}（原画の画素）で、モデルの同じ目印との差を mm で返す。"""
    import numpy as np
    from PIL import Image, ImageDraw
    src = Image.open(reference); im = src.convert("RGBA"); a = np.asarray(im)
    if (a[..., 3] < 128).mean() > .02: r = a[..., 3] > 127
    else:
        rgb = im.convert("RGB"); key = (255, 0, 255); g = rgb.copy()
        for c in ((0, 0), (im.width - 1, 0), (0, im.height - 1), (im.width - 1, im.height - 1)): ImageDraw.floodfill(g, c, key, thresh=40)
        r = ~(np.asarray(g) == key).all(-1)
    box = lambda b: (lambda y, x: (x[0], y[0], x[-1] + 1, y[-1] + 1))(np.flatnonzero(b.any(1)), np.flatnonzero(b.any(0)))
    if not r.any() or not m.any(): return dict(error="外形が取れませんでした")
    mb, rb = box(m), box(r); s = (mb[3] - mb[1]) / (rb[3] - rb[1]); ox = (mb[0] + mb[2]) / 2 - (rb[0] + rb[2]) / 2 * s; oy = mb[1] - rb[1] * s
    R = Image.fromarray((r * 255).astype("uint8")).transform((m.shape[1], m.shape[0]), Image.AFFINE, (1 / s, 0, -ox / s, 0, 1 / s, -oy / s)); R = np.asarray(R) > 127
    rows = []
    for t in range(5, 100, 10):
        y = int(mb[1] + (mb[3] - mb[1]) * t / 100); q, w = np.flatnonzero(m[y]), np.flatnonzero(R[y])
        if len(q) and len(w): rows.append(dict(height_percent=100 - t, left_mm=round(float(q[0] - w[0]) * mm, 1), right_mm=round(float(q[-1] - w[-1]) * mm, 1)))
    o = np.full(m.shape + (3,), 255, "uint8"); o[m & R] = (205, 205, 210); o[m & ~R] = (235, 110, 90); o[R & ~m] = (80, 140, 235); Image.fromarray(o).save(out)
    res = dict(overlay=str(out), iou=round(float((m & R).sum() / (m | R).sum()), 4), colors="灰=一致 赤=モデルだけ 青=原画だけ", outline=rows)
    if landmarks:
        L = json.loads(landmarks.read_text("utf8")); res["landmarks_mm"] = {k: [round((points[k][0] - (x * s + ox)) * mm, 1), round((points[k][1] - (y * s + oy)) * mm, 1)] for k, (x, y) in L.items() if k in points}
        res["landmark_names"] = list(points)
    return res
