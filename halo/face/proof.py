# Copyright (c) 2026 Lida
"""顔の立体を、設定画のシートと同じ向き・同じ枠で並べる確認図。描画エンジンを使わず、光線で無地・法線・網目を描く（形だけを見る）。
    proof.sheet(cage, V, F, out, views=(0, 2, 3, 4, 6, 9), rows=("gray", "clay", "over"))      rows: シートの種類（"" gray normal depth parts）か、3D の clay・nrm・net、over（絵のグレーの上に 3D の外形）"""
import numpy as np
from ..core.geom import Tree, normals, tris, unit
from .calib import PX


def shoot(c, V, T, N, i, box, size):
    """i コマと同じ向きの、点ごとの面の情報。box: (x0, y0, x1, y1) 画素（1コマ 1024）"""
    x0, y0, x1, y1 = box; w, h = size; a = np.radians(c.yaw[i]); r = np.array([np.sin(a), np.cos(a), 0.]); n = np.array([np.cos(a), -np.sin(a), 0.]); u, v = np.meshgrid(x0 + (np.arange(w) + .5) * (x1 - x0) / w, y0 + (np.arange(h) + .5) * (y1 - y0) / h); O = np.array([c.x0, 0, 0]) + c.r(u)[..., None] * r + c.z(v)[..., None] * np.array([0, 0, 1.]) + n * .5; t = Tree(V, T); d, f = t.ray(O, np.broadcast_to(-n, O.shape)); hit = f >= 0; P = O - n * np.where(hit, d, 0)[..., None]; q = T[np.maximum(f, 0)]; A, B_, C = V[q[..., 0]], V[q[..., 1]], V[q[..., 2]]
    m = np.cross(B_ - A, C - A); s = np.maximum((m * m).sum(-1), 1e-18); b = (np.cross(P - A, C - A) * m).sum(-1) / s; g = (np.cross(B_ - A, P - A) * m).sum(-1) / s; W = np.stack([1 - b - g, b, g], -1); K = unit((N[q] * W[..., None]).sum(-2)); K = np.where((K @ n)[..., None] < 0, -K, K); return hit, K, W, f, (r, np.array([0, 0, 1.]), n)


def view(c, V, F, i, kind, box, size, T=None, N=None):
    if T is None: T = tris(F)[0]; N = normals(V, T)
    s = 2; hit, K, W, f, (r, u, n) = shoot(c, V, T, N, i, box, (size[0] * s, size[1] * s)); e = np.stack([K @ r, K @ u, K @ n], -1)
    if kind == "nrm": a = np.where(hit[..., None], (e * [.5, .5, .5] + .5) * 255, [128, 128, 255])
    else:
        L = unit(np.array([-.35, .55, .75])); l = np.clip(e @ L, 0, 1) * .62 + .22 + .16 * np.clip(e[..., 1], 0, 1) + .10 * np.clip(e[..., 2], 0, 1) ** 2; a = np.where(hit[..., None], np.clip(l, 0, 1)[..., None] * [205, 206, 210], [58, 58, 60])
        if kind == "net": q = W.min(-1); k = W.argmin(-1); on = hit & (q < .035) & ~((f % 2 == 0) & (k == 1) | (f % 2 == 1) & (k == 2)); a[on] = [40, 90, 190]
    return a.reshape(size[1], s, size[0], s, 3).mean((1, 3)).astype(np.uint8), hit.reshape(size[1], s, size[0], s).mean((1, 3))


def sheet(c, V, F, out, views=(0, 2, 3, 4, 6, 9), rows=("gray", "clay", "over"), box=(180, 30, 900, 900), px=300):
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image, ImageDraw
    T = tris(F)[0] if F.shape[1] == 4 else F; N = normals(V, T); w, h = px, int(px * (box[3] - box[1]) / (box[2] - box[0])); im = lambda i, k: Image.fromarray(c.V.panel(c.q["sheet"], i, k)).crop(box).resize((w, h), 1); L = []
    for k in rows:
        o = []
        for i in views:
            if k in ("", "gray", "normal", "depth", "parts"): p = np.asarray(im(i, k))
            elif k == "over": p = np.asarray(im(i, "gray")).copy(); _, m = view(c, V, F, i, "clay", box, (w, h), T, N); m = m > .5; e = m ^ (np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1) & m); p[e] = [255, 60, 60]
            else: p = view(c, V, F, i, k, box, (w, h), T, N)[0]
            q = Image.fromarray(p); ImageDraw.Draw(q).text((6, 4), f"{c.yaw[i]:.0f}", fill=(255, 220, 60)); o.append(np.asarray(q))
        L.append(np.concatenate(o, 1))
    Image.fromarray(np.concatenate(L)).save(out); return out
