# Copyright (c) 2026 Lida
"""飾りだけを、設定画のシートと同じカメラで描いて並べる・重ねる（人物を組み立てないので1〜2秒）。人物ごと見るときは halo/see.py"""
import json
from io import BytesIO
from pathlib import Path
import numpy as np


class Look:
    def __init__(s, folder, parts):
        from .. import spec as S
        from ..core.render import Renderer
        s.dir = Path(folder); s.R = Renderer(); [s.R.add(bare(p)) for p in parts]; s.parts = parts; d = S.normalize(json.loads((s.dir / "project.json").read_text("utf8")) if (s.dir / "project.json").exists() else {}); s.sky = dict(d["world"]["sky"], clouds=0., stars=0., top="#f4f5f8", horizon="#f4f5f8", sun_color="#ffffff"); s.look = dict(d["look"], bloom=0.); s.pic = {}

    def art(s, sheet, i, kind=None, px=900, zoom=(.5, .5, 1.), nearest=False):
        import cv2
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None; k = (sheet, kind); m = json.loads((s.dir / "design" / f"{sheet}.json").read_text("utf8"))
        if k not in s.pic: s.pic[k] = np.asarray(Image.open(s.dir / "design" / f"{sheet}{'_' + kind if kind else ''}.png").convert("RGB"))
        a, n = s.pic[k], m["cols"]; c = m["cams"][i]
        if "box" in c: x, y, w, h = c["box"]
        else: w = h = a.shape[1] / n; x, y = i % n * w, i // n * w
        q = w * zoom[2]; x, y = x + w * zoom[0] - q / 2, y + w * zoom[1] - q / 2; M = np.array([[q / px, 0, x], [0, q / px, y]]); r = q / px
        if nearest:
            M[:, 2] += (r-1)/2
            return cv2.warpAffine(a, M, (px, px), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP), c
        if r > 1: g = max(1, int(r)); a = cv2.blur(a, (g, g))
        return cv2.warpAffine(a, M, (px, px), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=[int(v) for v in np.median(a[3:9].reshape(-1, 3), 0)]), c

    def draw(s, c, px=900, zoom=(.5, .5, 1.), look="toon"):
        from ..core.render import look_at, ortho
        o, r, u, n = (np.array(c[k], float) for k in "orun"); o = o + r * (zoom[0] - .5) * c["h"] + u * (.5 - zoom[1]) * c["h"]; w = lambda v: np.array([v[1], -v[0], v[2]]); return s.R.frame(look_at(w(o + 10 * n), w(o)), ortho(c["h"] * zoom[2], 1, .1, 60.), dict(s.sky, sun_yaw=float((-c["yaw"] - 14 + 180) % 360 - 180)), dict(s.look, preset=look), (px, px), head=w(o), focus=w(o), radius=c["h"] * .6, vignette=0.)[..., :3]

    def solid(s, c, px=500, zoom=(.5, .5, 1.), owners=False):
        """光を使わない3枚：法線・深度・色分け（設定画のシートと同じ塗り方）"""
        from ..core.geom import Tree, unit
        o, r, u, n = (np.array(c[k], float) for k in "orun"); h = c["h"] * zoom[2]; o = o + r * (zoom[0] - .5) * c["h"] + u * (.5 - zoom[1]) * c["h"]; g = (np.arange(px) + .5) / px - .5; x, y = np.meshgrid(g, -g); O = o + 3 * n + (x.reshape(-1, 1) * r + y.reshape(-1, 1) * u) * h; V, T, G, k = [], [], [], 0
        for p in s.parts: V.append(p.V); T.append(np.asarray(p.T) + k); k += len(p.V); G.append(getattr(p, "tag", np.full((len(p.V), 3), 160, np.uint8)))
        V, T, G = np.concatenate(V), np.concatenate(T), np.concatenate(G); d, f = Tree(V, T).ray(O, np.tile(-n + 0., (len(O), 1)), 9.)[:2]; hit = np.isfinite(d); f = np.where(hit, f, 0).astype(int); N = unit(np.cross(V[T[f, 1]] - V[T[f, 0]], V[T[f, 2]] - V[T[f, 0]])); N *= np.where(N @ n < 0, -1, 1)[:, None]; N = np.stack([N @ r, N @ u, N @ n], 1); lo, hi = np.percentile(d[hit], [1, 99]) if hit.any() else (0, 1)
        pic = lambda v, bg: np.where(hit[:, None], v, bg).reshape(px, px, 3).astype(np.uint8)
        if owners:
            owner = np.searchsorted(np.cumsum([len(p.T) for p in s.parts]), f, side="right")
            return dict(parts=pic(G[T[f, 0]], 0), owner=np.where(hit, owner, -1).reshape(px, px))
        return dict(normal=pic((N + 1) * 127.5, [128, 128, 255]), depth=pic(np.repeat(np.clip(255 - (np.where(hit, d, 0) - lo) / max(hi - lo, 1e-6) * 200, 0, 255)[:, None], 3, 1), 0), parts=pic(G[T[f, 0]], 0))

    def pick(s, c, x, y, zoom=(.5, .5, 1.)):
        """図の上の位置 (0〜1) にある物 → dict(部品, 羽根, 点 mm, 右・上の向き) か None"""
        from ..core.geom import Tree
        o, r, u, n = (np.array(c[k], float) for k in "orun"); w = o + r * (zoom[0] - .5 + (x - .5) * zoom[2]) * c["h"] + u * (.5 - zoom[1] - (y - .5) * zoom[2]) * c["h"]; best = None
        for p in s.parts:
            d, f = Tree(p.V, np.asarray(p.T)).ray((w + 3 * n)[None], (-n + 0.)[None], 9.)
            if np.isfinite(d[0]) and (best is None or d[0] < best[0]): best = (d[0], p, int(f[0]))
        if best is None: return None
        d, p, f = best; g = getattr(p, "piece", None); return dict(部品=p.name, 羽根=p.pieces[g[p.T[f][0]]] if g is not None else None, 点=(w + n * (3 - d)) * 1000, 右=r, 上=u)

    def kinds(s, sheet, i, px=500, zoom=(.5, .5, 1.)):
        """5種類（色・グレースケール・法線・深度・色分け）を、上に設定画・下に3Dで並べる"""
        A = [s.art(sheet, i, k, px, zoom) for k in (None, "gray", "normal", "depth", "parts")]; c = A[0][1]; b = s.solid(c, px, zoom); return np.concatenate([np.concatenate([a[0] for a in A], 1), np.concatenate([s.draw(c, px, zoom), s.draw(c, px, zoom, "clay"), b["normal"], b["depth"], b["parts"]], 1)], 0)

    def pair(s, sheet, i, mode="side", px=900, zoom=(.5, .5, 1.)):
        """side 絵・3D・半分ずつ重ねる ／ clay グレースケールの絵と無地 ／ kinds 5種類"""
        if mode == "kinds": return s.kinds(sheet, i, px, zoom)
        if mode == "clay": a, c = s.art(sheet, i, "gray", px, zoom); return np.concatenate([a, s.draw(c, px, zoom, "clay")], 1)
        a, c = s.art(sheet, i, None, px, zoom); b = s.draw(c, px, zoom); d = (a * .5 + b * .5).astype(np.uint8); return np.concatenate([a, b, d], 1)


def bare(p):
    """骨を外した写し。世界の向き（本人の左 +X、正面 −Y）へ直す"""
    from ..core.geom import Part
    t = lambda v: np.stack([v[:, 1], -v[:, 0], v[:, 2]], 1); return Part(p.name, t(p.V), p.T, p.mats, p.mat, uv=p.uv, col=p.col, ink=p.ink, ridge=p.ridge, N=None if p.N is None else t(p.N), weld=p.weld)


class Preview:
    """描画前に出力先を記録し、保存中の別変更や設定画への上書きを防ぐ。"""
    def __init__(self, folder, out):
        from PIL import Image
        from ..diagnostic import image_guard
        from ..portable import _output_state
        self.path = Path(out)
        self.check_destination = image_guard(folder, self.path)
        self.before = _output_state(self.path)
        self.format = Image.registered_extensions().get(self.path.suffix.lower())
        if self.format not in Image.SAVE:
            raise ValueError(f"確認図を保存できる拡張子を指定してください（{self.path}）")

    def save(self, image):
        from PIL import Image
        from ..diagnostic import png_bytes
        from ..portable import save_documents
        if self.format == "PNG":
            raw = png_bytes(image)
        else:
            with BytesIO() as stream:
                image.save(stream, format=self.format)
                stream.seek(0)
                with Image.open(stream) as check:
                    if check.size != image.size or check.format != self.format:
                        raise ValueError("確認図の大きさ・形式が一致しません")
                    check.load()
                raw = stream.getvalue()
        self.check_destination()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        save_documents({self.path: raw}, {self.path: self.before}, {}, check_destination=self.check_destination)
        return str(self.path)


def sheet(folder, parts, name, views, out, mode="side", px=900, zoom=(.5, .5, 1.)):
    from PIL import Image
    preview = out if isinstance(out, Preview) else Preview(folder, out)
    look = Look(folder, parts)
    rows = [look.pair(name, i, mode, px, zoom) for i in views]
    return preview.save(Image.fromarray(np.concatenate(rows, 0)))
