# Copyright (c) 2026 Lida
"""今と計算後を並べた図と動画"""
import copy
import numpy as np
from .show import parts_of
from .spec import cloths
SIZE = (480, 640)
LOW = ((-30, 10, 3., -.62), (150, 12, 3., -.62))        # 向きを書かないとき [横の角度, 上下, 距離 m, 頭からの高さ m]
HIGH = ((-120, 30, 3., -.62), (165, 24, 3., -.62))      # 脚を高く上げる動き。前から見ると、スカートの中が写る


def lifted(motion):
    """太ももを大きく上げるか"""
    r = motion.base.rig; k = [r.i[n] for n in ("UpperLeg.L", "UpperLeg.R") if n in r.i]; d = [motion.D[i] @ np.array((r.T[i] - r.H[i]) / np.linalg.norm(r.T[i] - r.H[i])) for i in k]; return bool(d) and max(float(x[:, 2].max()) for x in d) > -.6


def angles(g, name, motion): return [tuple(v) for v in g["views"].get(name) or (HIGH if lifted(motion) else g["views"].get("") or LOW)]


class Dress:
    """計算後の表示の点を、人物に着せる。描画は骨で動かすので、骨の変換を戻した差を休止の点へ足す"""
    def __init__(s, person, groups, Y):
        s.p, s.b, s.Y = person, person.base, Y; s.old = {n: s.b.parts[n] for g in groups for n in Y if n in cloths(g) + g["ride"]}; s.new = {}
        for g in groups: s.new.update({n: copy.copy(p) for n, p in parts_of(s.b, g).items() if n in Y})
        s.rest = {n: p.V.copy() for n, p in s.new.items()}

    def wear(s, motion, f):
        """f コマ目の形にする。f が None なら、今の表示へ戻す"""
        s.b.parts.update(s.old if f is None else s.new); s.p.sent = False
        if f is None: return
        for n, p in s.new.items():
            p.V = s.rest[n]; M = np.zeros((len(p.V), 3, 3))
            for a, w in p.W.items(): M += np.asarray(w, "f8")[:, None, None] * motion.D[s.b.rig.i[a], f]
            p.V = (s.rest[n] + np.linalg.solve(M, (s.Y[n][f] - motion.at(p, [f])[0])[..., None])[..., 0]).astype(s.rest[n].dtype)


def draw(person, groups, Y, now, after, views, frames, size=SIZE, look="toon", say=lambda *_: None):
    """→ (コマ, 高さ, 幅×向き×2, 3)。向きごとに、左が今・右が計算後"""
    from ..sew import moves
    d = Dress(person, groups, Y); w = size[0]; out = []
    try:
        d.wear(after, None); old = moves.film(person, now.D, now.P, size, views, frames, look)
        for i, f in enumerate(frames):
            d.wear(after, f); a = moves.film(person, after.D, after.P, size, views, [f], look)[0]; out.append(np.concatenate([x[:, k * w:(k + 1) * w] for k in range(len(views)) for x in (old[i], a)], 1))
            if i % 12 == 11: say(f"描く {i + 1}/{len(frames)}")
    finally: d.wear(after, None)
    return np.stack(out)


def titled(pics, name, views, frames=None):
    """見出しを付ける"""
    from PIL import Image, ImageDraw
    from ..core.fonts import font
    out = []
    for i, a in enumerate(pics):
        im = Image.fromarray(a); d = ImageDraw.Draw(im); w = a.shape[1] // (2 * len(views))
        for k in range(len(views)):
            for j, t in enumerate(("今", "計算後")): d.text(((2 * k + j) * w + 10, 8), f"{name}　{t}" + (f"　{frames[i]}" if frames is not None and j == 0 else ""), font=font(22, True), fill=(20, 24, 60), stroke_width=3, stroke_fill="white")
        out.append(np.asarray(im))
    return np.stack(out)


def picture(path, pics):
    """コマを縦に並べた1枚"""
    from PIL import Image
    Image.fromarray(np.concatenate(list(pics))).save(path, quality=90); return str(path)


def movie(path, pics, fps=24):
    from ..hair.moves import save
    h, w = pics.shape[1:3]; return save(path, pics[:, :h // 2 * 2, :w // 2 * 2], fps)
