# Copyright (c) 2026 Lida
"""流体の計算の箱の壁に当たって、まっすぐ切れた煙の縁を、もくもくした縁に直す。PyTorch は要らない。

爆発（fireball）は後半で箱の左の壁に届く。端を薄くするだけだと縦の直線が残り、大きく描くと板が見える。
壁に触れた高さだけ、反対側の自然に崩れた縁を写して削る。触れていないコマと高さは変えない。"""
import numpy as np

CELL, SIZE = 256, 512


def unpack(a):
    """(36, 512, 512, 2) → (3組, 48コマ, 256, 256, 2)"""
    return a.reshape(3, 12, 2, CELL, 2, CELL, 2).transpose(0, 1, 2, 4, 3, 5, 6).reshape(3, 48, CELL, CELL, 2)


def join(a):
    return a.reshape(3, 12, 2, 2, CELL, CELL, 2).transpose(0, 1, 2, 4, 3, 5, 6).reshape(36, SIZE, SIZE, 2)


def straight(v, least=40):
    """1コマの濃さ (256, 256) で、同じ列に続く縦の切れ目の長さ（画素）"""
    return int((np.abs(np.diff(v.astype(int), axis=1)) > least).sum(0).max())


def _blur(a, k):
    """最後の軸を、幅 k の山形でならす"""
    w = np.hanning(k+2)[1:-1]; w /= w.sum()
    return np.apply_along_axis(lambda q: np.convolve(np.pad(q, k//2, mode="edge"), w, "valid"), -1, a)


def loosen(rows, wall=14, deep=46):
    """fireball の連番 (36, 512, 512, 2) → 左の縁を直した同じ形。

    縁の形は作らず、同じコマの右側（壁に触れていない、自然に崩れた縁）を左右反転して写す。コマの間も自然に動く"""
    a = unpack(rows).astype(np.float32); v = a[0, ..., 0]
    touch = np.clip((v[:, :, wall:wall+4].mean(2)-60)/120, 0, 1)                  # 壁に濃く触れている高さ
    touch = np.clip(_blur(_blur(touch, 31).T, 9).T*1.7, 0, 1)                     # 高さと時間でなだらかに（縁が急に欠けない）
    x = np.arange(CELL); y = np.arange(CELL)
    over = np.clip((x-wall-12)/deep, 0, 1); over = over*over*(3-2*over)            # 奥ほど元の濃さへ戻す
    near = np.clip(CELL-1-(x-wall+6)*1.5, 0, CELL-1); high = np.clip(8+y*.86, 0, CELL-1)
    i, j = np.floor(high).astype(int), np.floor(near).astype(int); u, w = (high-i)[:, None], near-j
    i1, j1 = np.minimum(i+1, CELL-1), np.minimum(j+1, CELL-1)
    src = ((v[:, i][:, :, j]*(1-w)+v[:, i][:, :, j1]*w)*(1-u)+(v[:, i1][:, :, j]*(1-w)+v[:, i1][:, :, j1]*w)*u)/255
    k = np.maximum(np.clip(src*1.15, 0, 1), over); k = 1-touch[..., None]*(1-k)
    a[0] *= k[..., None]
    out = np.rint(a).astype(np.uint8); out[1:][:, out[0, ..., 0] == 0] = 0
    return join(out)
