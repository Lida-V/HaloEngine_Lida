# Copyright (c) 2026 Lida
"""面の起伏の見方。形を、グレースケール・法線・深度・断面に描き分ける。

    python -m halo relief            見方の参考図を docs/参考/起伏/ に作り直す
設定画と比べるときは `python -m halo see <作品> --ask <シート> --mode normal`（gray・depth も）。
法線の色：赤が強い＝右を向く、弱い＝左／緑が強い＝上、弱い＝下／青紫＝こちらを向く。深度：明るい＝手前。"""
import numpy as np
from .core.geom import ROOT, Tree, unit
FLAT = 246


def shoot(V, T, yaw=0., pitch=0., px=300, at=None, span=1.2):
    """正投影で見た (当たったか, 法線 右・上・手前, 手前の位置 m)。正面 +X、上 +Z"""
    a, p = np.radians([yaw, pitch]); n = np.array([np.cos(a) * np.cos(p), -np.sin(a) * np.cos(p), np.sin(p)]); r = np.array([np.sin(a), np.cos(a), 0.]); u = np.cross(n, r); c = np.zeros(3) if at is None else np.asarray(at, float); g = (np.arange(px) + .5) / px - .5; X, Y = np.meshgrid(g * span, -g * span); O = c + X[..., None] * r + Y[..., None] * u + n * 5; d, t = Tree(V, T).ray(O.reshape(-1, 3), np.broadcast_to(-n, (px * px, 3)), 10.); h = t >= 0; N = np.zeros((px * px, 3)); q = V[T[t[h]]]; f = unit(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])) @ np.stack([r, u, n], 1); N[h] = f * np.where(f[:, 2:] < 0, -1, 1); return h.reshape(px, px), N.reshape(px, px, 3), np.where(h, 5 - d, 0).reshape(px, px)


def normal(h, N): return np.where(h[..., None], (N + 1) * 127.5, FLAT).astype(np.uint8)
def gray(h, N): L = unit(np.array([-.45, .60, .66])); return np.where(h, 34 + 206 * np.clip(N @ L, 0, 1), FLAT)[..., None].repeat(3, 2).astype(np.uint8)
def depth(h, z): a, b = (np.percentile(z[h], q) for q in (1, 99)); return np.where(h, 40 + 205 * np.clip((z - a) / max(b - a, 1e-9), 0, 1), 0)[..., None].repeat(3, 2).astype(np.uint8)


def section(h, z, span, row=.5):
    """横に切った断面。上が手前"""
    import cv2
    px = len(h); im = np.full((px, px, 3), 250, np.uint8); i = int(row * px); x = np.flatnonzero(h[i]); v = z[i, x] / span * px; y = px * .5 + (v.max() + v.min()) / 2 - v; P = np.c_[x, y].astype(np.int32); cv2.fillPoly(im, [np.r_[P, [[x[-1], px - 20], [x[0], px - 20]]]], (222, 228, 240), cv2.LINE_AA); cv2.polylines(im, [P], False, (45, 110, 225), 3, cv2.LINE_AA); return im


def lesson(out=None):
    """見方の参考図：よくある起伏を、4つの絵で並べる"""
    from pathlib import Path
    from PIL import Image
    from .core.geom import tris
    from .flow import text
    from .poly import Poly
    y, z = np.meshgrid(np.linspace(-.5, .5, 181), np.linspace(.5, -.5, 181)); g = lambda a, b, s: np.exp(-((y - a) ** 2 + (z - b) ** 2) / (2 * s * s)); cl = lambda v: np.clip(v, 0, 1); ss = lambda v: cl(v) ** 2 * (3 - 2 * cl(v)); two = lambda k: np.sqrt(np.maximum(.045 - ((np.abs(y) - .20) ** 2 + (z - .02) ** 2) * 1.0, 0)) * k
    fold = lambda n, p: np.abs(np.cos(np.pi * n * y)) ** p; q = two(1.); taut = np.maximum(q, np.where((np.abs(y) < .2), q[:, [int(181 * .7)]] * .97, 0)); K = 25; from scipy.ndimage import gaussian_filter as G
    A = [("丸いふくらみ", "法線：左は緑青、右は桃、上は緑、下は紫へ\nなめらかに一周する。中央が青紫", np.sqrt(np.maximum(.16 - y * y - z * z, 0))), ("くぼみ", "ふくらみと色の並びが逆になる。\nグレーだけだと見分けにくい", .35 - np.sqrt(np.maximum(.16 - y * y - z * z, 0))), ("左右に分かれた丸み", "真ん中で色が急に入れ替わる。\n体に沿う服の胸元・ひざ・肩甲骨", G(two(1.1), 2)), ("ぴんと張った布", "谷間をまたぐと、真ん中が平らで\n1色になる。張りすぎると板に見える", G(taut, 3)),
        ("幅の広いひだ", "太い縦の帯。山の色は広く、\n谷は細い。やわらかく重い布", G(.09 * fold(4, .55), 1.5)), ("細いひだ（プリーツ）", "同じ幅の帯が並ぶ。\n規則的すぎると作り物に見える", .05 * (1 - np.abs((y * 14) % 2 - 1))), ("角のある段", "角で色がはっきり切り替わる。\n鎧・箱・縁飾り", .12 * ss((.22 - np.maximum(np.abs(y), np.abs(z))) / .015 + .5)), ("丸めた段", "角に細い色の帯が入る。\n厚みのある布・面取りした金具", .12 * ss((.27 - np.maximum(np.abs(y), np.abs(z))) / .11))]
    C, px, L = [], 236, [(18, 14, 32, "起伏の見方：同じ形を4つの絵で見る", (30, 34, 44)), (18, 60, 17, "左から グレースケール・法線・深度・まん中の断面（上が手前）", (90, 96, 108))]; W, H = 2 * (4 * px + 60), 100 + 4 * (px + 92); im = np.full((H, W, 3), 255, np.uint8)
    for i, (t, s, x) in enumerate(A):
        R = np.stack([x, y, z], 2); p = Poly.sheet(R); T = tris(np.array(p.F))[0]; h, N, d = shoot(p.V, T, px=px, span=.98, at=(0, 0, 0)); X, Y = 18 + i % 2 * (4 * px + 60), 92 + i // 2 * (px + 92); im[Y:Y + px, X:X + 4 * px + 12] = np.concatenate([np.concatenate([a, np.full((px, 4, 3), 255, np.uint8)], 1) for a in (gray(h, N), normal(h, N), depth(h, d), section(h, d, .98, .48))], 1)[:, :4 * px + 12]; L += [(X + 2, Y + px + 5, 20, t, (30, 34, 44)), (X + 250, Y + px + 6, 15, s, (90, 96, 108))]
    out = Path(out or ROOT / "docs/参考/起伏"); out.mkdir(parents=True, exist_ok=True); Image.fromarray(text(im, L)).save(out / "見方.png"); return str(out / "見方.png")
