# Copyright (c) 2026 Lida
"""向きだけを伝える下絵。目鼻も髪も持たない卵形の頭に、顔の中心線と目の高さの線だけを引く。

清書の下絵に今の3Dの顔を使うと、3Dの形の癖が絵へ移り、その絵で3Dを採点しても似て当然になる。
設定画から描き起こしてもらうときは、こちらを1枚目に渡す。カメラの json は turn.cams と同じ形なので、照合にそのまま使える。"""
import json
from pathlib import Path
import numpy as np
RING = [(22.5 * i if i <= 8 else 22.5 * i - 360, 0.) for i in range(16)]
PAIR = [(y, 0.) for y in (0., 45., 90., 135., 180., -135., -90., -45., 22.5, 67.5, 112.5, 157.5, -157.5, -112.5, -67.5, -22.5)]      # 45度刻みの8枚と、その間の8枚。22.5度刻みで順に並べると、画像生成が向きをまとめてしまう
TILT = [(y, p) for p in (30., -20.) for y in (0., 45., 90., 135., 180., -135., -90., -45.)]


def draw(base, out, views=RING, cols=4, px=1024, tall=5.2, drop=.55, marks=None):
    """marks: [(前, 左, 上（目からあごまで＝1）, 半径, (R,G,B))] 飾りの位置の印。後ろ姿でも向きが伝わる"""
    import cv2
    from ..core.base import Base
    from .turn import cams, _flat
    L = Base(base).landmarks; e, c = np.asarray(L["head_center"], float), np.asarray(L["chin"], float); h = e[2] - c[2]; C = cams(L, views, tall, drop); o = np.array([e[0], 0, e[2]])
    a, b = np.meshgrid(np.linspace(-np.pi, np.pi, 73), np.linspace(-np.pi / 2, np.pi / 2, 37)); S = np.stack([np.cos(b) * np.cos(a), np.cos(b) * np.sin(a), np.sin(b)], -1).reshape(-1, 3)
    ball = lambda p, r: S * r * h + o + np.array(p) * h
    skull = ball((-.02, 0, .42), (1.08, .90, 1.10)); jaw = np.concatenate([ball((.84, 0, -.94), .09), ball((.2, .52, -.52), .12), ball((.2, -.52, -.52), .12), ball((.80, 0, -.30), .14)]); neck = np.concatenate([ball((-.15, 0, -.7), .33), ball((-.25, 0, -1.9), .36)]); body = np.concatenate([ball((-.25, 1.35, -2.25), .42), ball((-.25, -1.35, -2.25), .42), ball((-.2, 0, -3.6), (.8, 1.7, 1.6))]); tiles = []
    t = np.linspace(-1.25, 1.25, 41); eye = np.stack([1.0 * np.cos(t) - .02, .84 * np.sin(t), 0 * t], 1); z = np.linspace(-.9, 1.3, 41); mid = np.stack([np.where(z < 0, .84 + .16 * (1 + z / .9), 1.08 * np.sqrt(np.clip(1 - ((z - .42) / 1.10) ** 2, 0, 1)) - .02), 0 * z, z], 1)
    for q in C:
        im = np.full((px, px, 3), (238, 234, 232), np.uint8); fill = lambda P, col: (lambda H: (cv2.fillPoly(im, [H], col, cv2.LINE_AA), cv2.polylines(im, [H], True, (110, 110, 110), 3, cv2.LINE_AA)))(cv2.convexHull(_flat(P, q, px).round().astype(np.int32)))
        n = np.array(q["n"]); back = n[0] < -.05; fill(body, (205, 205, 205)); back or fill(neck, (196, 196, 196))
        ears = [ball((-.05, .95 * s, -.08), (.16, .07, .26)) for s in (1, -1)]; near = [np.sign(s * n[1]) > 0 for s in (1, -1)]
        for E, g in zip(ears, near):
            if not g: fill(E, (190, 190, 190))
        fill(np.concatenate([skull, jaw]), (216, 216, 216))
        for E, g in zip(ears, near):
            if g: fill(E, (190, 190, 190))
        if back: fill(neck, (196, 196, 196))      # 後ろからは、首があごより手前
        for P, N, col in ((eye, np.stack([np.cos(t), np.sin(t), 0 * t], 1), (60, 60, 230)), (mid, np.stack([np.ones(41), np.zeros(41), .5 * (z - .2)], 1), (220, 120, 30))):
            vis = N @ n > .02; Q = _flat(P * h + o, q, px).round().astype(int)
            for i in range(len(Q) - 1):
                if vis[i] and vis[i + 1]: cv2.line(im, tuple(map(int, Q[i])), tuple(map(int, Q[i + 1])), col, 5, cv2.LINE_AA)
        for x, y, z_, r_, col in marks or []:
            P = np.array([x, y, z_]); N = np.array([x, y, z_ - .42]) / np.array([1.08, .90, 1.10]) ** 2
            if N @ n > .06 * np.linalg.norm(N): cv2.circle(im, tuple(map(int, _flat((P * h + o)[None], q, px)[0].round())), int(r_ * h / q["h"] * px), tuple(col[::-1]), -1, cv2.LINE_AA)
        tiles.append(im[..., ::-1])
    out = Path(out); g = np.concatenate([np.concatenate(tiles[i:i + cols], 1) for i in range(0, len(tiles), cols)])
    from PIL import Image
    Image.fromarray(g).save(out); out.with_suffix(".json").write_text(json.dumps(dict(base=base, cols=cols, cams=C), ensure_ascii=False, indent=1), "utf8"); return C
