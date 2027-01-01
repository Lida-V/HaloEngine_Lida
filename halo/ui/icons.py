# Copyright (c) 2026 Lida
"""HALO CELESTIAL OBSIDIAN — 精密ベクターラインアイコン（Pillow 2×〜4× SS）。

外部フォントアイコンや画像ファイルに依存せず、どのOS・zipapp内でも
鮮鋭な光学機器風ラインアイコンを生成する。
"""
from functools import lru_cache
import math
from PIL import Image, ImageDraw


def _hex(c, a=255):
    c = c.lstrip("#")
    return (int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16), a)


def _diamond(d, x, y, r, fill=None, outline=None, w=2):
    d.polygon([(x, y - r), (x + r, y), (x, y + r), (x - r, y)], fill=fill, outline=outline, width=w)


@lru_cache(maxsize=512)
def render_icon(name, size=14, color="#EDF0F5"):
    """指定アイコンを RGBA PIL.Image で返す（キャッシュ付き）。"""
    S = 4
    n = size * S
    m = n / 2.0
    w = max(2, int(round(n * 0.09)))
    col = _hex(color)
    im = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    p = n * 0.16
    q = n - p

    if name == "diamond":
        _diamond(d, m, m, n * 0.30, fill=col)
    elif name == "move":
        d.line([(m, p), (m, q)], fill=col, width=w)
        d.line([(p, m), (q, m)], fill=col, width=w)
        a = n * 0.12
        for pts in (
            [(m - a, p + a), (m, p), (m + a, p + a)],
            [(m - a, q - a), (m, q), (m + a, q - a)],
            [(p + a, m - a), (p, m), (p + a, m + a)],
            [(q - a, m - a), (q, m), (q - a, m + a)],
        ):
            d.line(pts, fill=col, width=w)
    elif name == "lift":
        d.line([(m, p), (m, q)], fill=col, width=w)
        a = n * 0.15
        d.line([(m - a, p + a), (m, p), (m + a, p + a)], fill=col, width=w)
        d.line([(m - a, q - a), (m, q), (m + a, q - a)], fill=col, width=w)
        d.line([(p + n * 0.06, m), (q - n * 0.06, m)], fill=col, width=max(1, w - 1))
    elif name == "rotate":
        d.arc((p, p, q, q), start=35, end=315, fill=col, width=w)
        ang = math.radians(315)
        r = (q - p) / 2
        ex, ey = m + r * math.cos(ang), m + r * math.sin(ang)
        a = n * 0.15
        d.polygon([(ex + a * 0.4, ey + a * 0.6), (ex - a * 0.9, ey + a * 0.1), (ex + a * 0.1, ey - a * 0.8)], fill=col)
    elif name == "scale":
        d.rectangle((p, p + n * 0.18, q - n * 0.18, q), outline=col, width=w)
        d.line([(m, m), (q, p)], fill=col, width=w)
        a = n * 0.18
        d.line([(q - a, p), (q, p), (q, p + a)], fill=col, width=w)
    elif name == "play":
        d.polygon([(p + n * 0.10, p + n * 0.02), (q - n * 0.02, m), (p + n * 0.10, q - n * 0.02)], fill=col)
    elif name == "pause":
        bw = n * 0.16
        d.rectangle((p + n * 0.10, p + n * 0.04, p + n * 0.10 + bw, q - n * 0.04), fill=col)
        d.rectangle((q - n * 0.10 - bw, p + n * 0.04, q - n * 0.10, q - n * 0.04), fill=col)
    elif name == "prev":
        d.line([(p + n * 0.08, p + n * 0.08), (p + n * 0.08, q - n * 0.08)], fill=col, width=w)
        d.polygon([(q - n * 0.06, p + n * 0.08), (p + n * 0.22, m), (q - n * 0.06, q - n * 0.08)], fill=col)
    elif name == "next":
        d.line([(q - n * 0.08, p + n * 0.08), (q - n * 0.08, q - n * 0.08)], fill=col, width=w)
        d.polygon([(p + n * 0.06, p + n * 0.08), (q - n * 0.22, m), (p + n * 0.06, q - n * 0.08)], fill=col)
    elif name == "save":
        d.polygon([(p, p), (q - n * 0.16, p), (q, p + n * 0.16), (q, q), (p, q)], outline=col, width=w)
        d.rectangle((p + n * 0.16, p, q - n * 0.22, p + n * 0.24), outline=col, width=max(1, w - 1))
        d.rectangle((p + n * 0.16, m + n * 0.06, q - n * 0.16, q), outline=col, width=max(1, w - 1))
    elif name == "undo":
        d.arc((p + n * 0.04, p + n * 0.14, q, q + n * 0.06), start=195, end=355, fill=col, width=w)
        d.line([(p, p + n * 0.44), (p + n * 0.22, p + n * 0.44)], fill=col, width=w)
        d.line([(p + n * 0.02, p + n * 0.44), (p + n * 0.02, p + n * 0.18)], fill=col, width=w)
    elif name == "redo":
        d.arc((p, p + n * 0.14, q - n * 0.04, q + n * 0.06), start=185, end=345, fill=col, width=w)
        d.line([(q, p + n * 0.44), (q - n * 0.22, p + n * 0.44)], fill=col, width=w)
        d.line([(q - n * 0.02, p + n * 0.44), (q - n * 0.02, p + n * 0.18)], fill=col, width=w)
    elif name in ("open", "folder"):
        d.polygon([(p, p + n * 0.14), (p + n * 0.28, p + n * 0.14), (p + n * 0.38, p + n * 0.26),
                   (q, p + n * 0.26), (q, q - n * 0.06), (p, q - n * 0.06)], outline=col, width=w)
    elif name == "export":
        d.line([(m, q - n * 0.14), (m, p)], fill=col, width=w)
        a = n * 0.16
        d.line([(m - a, p + a), (m, p), (m + a, p + a)], fill=col, width=w)
        d.line([(p, q - n * 0.22), (p, q), (q, q), (q, q - n * 0.22)], fill=col, width=w)
    elif name == "add":
        d.line([(m, p + n * 0.04), (m, q - n * 0.04)], fill=col, width=w)
        d.line([(p + n * 0.04, m), (q - n * 0.04, m)], fill=col, width=w)
    elif name == "remove":
        d.line([(p + n * 0.08, p + n * 0.14), (q - n * 0.08, p + n * 0.14)], fill=col, width=w)
        d.rectangle((p + n * 0.14, p + n * 0.14, q - n * 0.14, q), outline=col, width=w)
        d.line([(m - n * 0.10, p + n * 0.04), (m + n * 0.10, p + n * 0.04)], fill=col, width=w)
    elif name == "copy":
        d.rectangle((p + n * 0.16, p, q, q - n * 0.16), outline=col, width=w)
        d.line([(p, p + n * 0.18), (p, q), (q - n * 0.18, q)], fill=col, width=w)
    elif name in ("cube", "all"):
        pts = [(m, p), (q, p + n * 0.18), (q, q - n * 0.18), (m, q), (p, q - n * 0.18), (p, p + n * 0.18)]
        d.polygon(pts, outline=col, width=w)
        d.line([pts[5], (m, m + n * 0.02), pts[1]], fill=col, width=max(1, w - 1))
        d.line([(m, m + n * 0.02), pts[3]], fill=col, width=max(1, w - 1))
    elif name in ("camera", "focus"):
        d.ellipse((p + n * 0.04, p + n * 0.04, q - n * 0.04, q - n * 0.04), outline=col, width=w)
        d.ellipse((m - n * 0.09, m - n * 0.09, m + n * 0.09, m + n * 0.09), fill=col)
    elif name in ("eye", "clay"):
        d.arc((p, p + n * 0.12, q, q - n * 0.12), start=200, end=340, fill=col, width=w)
        d.arc((p, p + n * 0.12, q, q - n * 0.12), start=20, end=160, fill=col, width=w)
        d.ellipse((m - n * 0.10, m - n * 0.10, m + n * 0.10, m + n * 0.10), fill=col)
    elif name == "pin":
        d.ellipse((m - n * 0.18, p, m + n * 0.18, p + n * 0.36), outline=col, width=w)
        d.line([(m, p + n * 0.36), (m, q)], fill=col, width=w)
    elif name == "trace":
        d.line([(p, q - n * 0.08), (p + n * 0.22, m - n * 0.06), (m + n * 0.12, m + n * 0.12), (q, p + n * 0.08)], fill=col, width=w)
    elif name == "area":
        d.rectangle((p, p, q, q), outline=col, width=w)
        _diamond(d, p, p, n * 0.06, fill=col)
        _diamond(d, q, q, n * 0.06, fill=col)
    elif name == "curve":
        pts = []
        for i in range(17):
            t = i / 16.0
            u = 1 - t
            pts.append((u**2 * p + 2*u*t * m + t**2 * q, u**2 * (q - n * 0.10) + 2*u*t * (p - n * 0.06) + t**2 * (q - n * 0.10)))
        d.line(pts, fill=col, width=w)
        _diamond(d, m, p + n * 0.10, n * 0.08, fill=col)
    elif name in ("sliders", "settings"):
        for i, xk in enumerate((0.35, 0.70, 0.45)):
            y = p + n * (0.08 + i * 0.26)
            d.line([(p, y), (q, y)], fill=col, width=max(1, w - 1))
            _diamond(d, p + (q - p) * xk, y, n * 0.09, fill=col)
    elif name == "refresh":
        d.arc((p, p, q, q), start=40, end=310, fill=col, width=w)
        a = n * 0.14
        d.line([(q - a, p + n * 0.10), (q - n * 0.04, p + n * 0.30), (q - a - n * 0.12, p + n * 0.28)], fill=col, width=w)
    elif name == "bone":
        d.line([(p + n * 0.10, q - n * 0.10), (q - n * 0.10, p + n * 0.10)], fill=col, width=w)
        d.ellipse((p, q - n * 0.22, p + n * 0.22, q), fill=col)
        d.ellipse((q - n * 0.22, p, q, p + n * 0.22), fill=col)
    elif name == "terrain":
        d.polygon([(p, q - n * 0.04), (m - n * 0.06, p + n * 0.10), (m + n * 0.14, m + n * 0.08),
                   (q - n * 0.16, p + n * 0.26), (q, q - n * 0.04)], outline=col, width=w)
    elif name == "lower":
        d.line([(p, p + n * 0.18), (m - n * 0.14, p + n * 0.18), (m, q - n * 0.10),
                (m + n * 0.14, p + n * 0.18), (q, p + n * 0.18)], fill=col, width=w)
    elif name == "level":
        d.line([(p, m), (q, m)], fill=col, width=w)
        d.line([(p + n * 0.08, p + n * 0.22), (q - n * 0.08, p + n * 0.22)], fill=col, width=max(1, w - 1))
        d.line([(p + n * 0.08, q - n * 0.22), (q - n * 0.08, q - n * 0.22)], fill=col, width=max(1, w - 1))
    elif name == "river":
        for dy in (-n * 0.12, n * 0.14):
            d.line([(p, m + dy), (m - n * 0.08, m + dy - n * 0.12), (m + n * 0.08, m + dy + n * 0.12), (q, m + dy)], fill=col, width=w)
    elif name == "road":
        d.line([(p + n * 0.08, q), (m - n * 0.08, p)], fill=col, width=w)
        d.line([(q - n * 0.08, q), (m + n * 0.08, p)], fill=col, width=w)
        for t in (0.2, 0.5, 0.8):
            y = q - (q - p) * t
            d.line([(m, y), (m, y - n * 0.08)], fill=col, width=max(1, w - 1))
    elif name == "check":
        d.line([(p, m + n * 0.02), (m - n * 0.06, q - n * 0.10), (q, p + n * 0.10)], fill=col, width=w)
    elif name == "json":
        d.arc((p + n * 0.06, p, m - n * 0.04, q), start=110, end=250, fill=col, width=w)
        d.arc((m + n * 0.04, p, q - n * 0.06, q), start=290, end=70, fill=col, width=w)
        _diamond(d, m, m, n * 0.08, fill=col)
    elif name in ("spark", "doctor"):
        d.polygon([(m, p), (m + n * 0.08, m - n * 0.08), (q, m), (m + n * 0.08, m + n * 0.08),
                   (m, q), (m - n * 0.08, m + n * 0.08), (p, m), (m - n * 0.08, m - n * 0.08)], fill=col)
    elif name == "key":
        _diamond(d, m, m, n * 0.24, outline=col, w=w)
    elif name == "wiki":
        d.rectangle((p, p + n * 0.06, m - n * 0.02, q - n * 0.06), outline=col, width=w)
        d.rectangle((m + n * 0.02, p + n * 0.06, q, q - n * 0.06), outline=col, width=w)
    elif name == "section":
        d.rectangle((p, p + n * 0.08, q, q - n * 0.08), outline=col, width=max(1, w - 1))
        d.line([(p - n * 0.06, m), (q + n * 0.06, m)], fill=col, width=w)
    elif name == "layers":
        for dy in (-n * 0.16, 0, n * 0.16):
            d.polygon([(m, m + dy - n * 0.11), (q, m + dy), (m, m + dy + n * 0.11), (p, m + dy)], outline=col, width=max(1, w - 1))
    else:
        _diamond(d, m, m, n * 0.22, outline=col, w=w)

    return im.resize((size, size), Image.LANCZOS)
