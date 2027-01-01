# Copyright (c) 2026 Lida
"""マットキャップ：カメラから見た面の向きで引く、丸い絵。つやの塗り（luster.py）の上に重ねる。

内蔵の絵は式で描く（CAPS）。自分の絵も使える：正方形で、円の中がカメラを向いた球の見え方、黒は「何も足さない」。
  luster.json の種類や部品に  "matcap": "leather"            内蔵の名前。使わないときは "none"
                             "matcap": "caps/私の革.png"    作品のフォルダからの場所（png・jpg）
                             "matcap_amount": 1.2           強さ 0〜3
  python -m halo.shade.matcap --out 一覧.png                 内蔵の絵を、暗い球と明るい球に貼って並べる

画像の中身：0.5 が「変えない」。明るい側は光を足し（二乗）、暗い側は元の色に掛けて沈める。1枚で両方を持つので、画像の枠は1つで済む。"""
import functools
from pathlib import Path
import numpy as np

SIZE = 256


def _lin(h): c = np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255.; return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


class Paint:
    """球の見え方を描く。x は右、y は上、r は中心からの遠さ（1 が縁）"""
    def __init__(s, n=SIZE):
        g = (np.arange(n) + .5) / n * 2 - 1; s.x, s.y = np.meshgrid(g / .94, -g / .94); s.r = np.hypot(s.x, s.y); s.add = np.zeros((n, n, 3)); s.mul = np.ones((n, n, 3))

    def spot(s, color, a, x, y, w, h, turn=0., hard=1.):
        """やわらかい光のかたまり。w・h は半分の幅、turn は度、hard が大きいほど縁がはっきりする"""
        t = np.radians(turn); u = (s.x - x) * np.cos(t) + (s.y - y) * np.sin(t); v = -(s.x - x) * np.sin(t) + (s.y - y) * np.cos(t)
        s.add += (a * np.exp(-((u / w) ** 2 + (v / h) ** 2) ** hard))[..., None] * _lin(color); return s

    def edge(s, color, a, start, end=1., side=0.):
        """縁の光。side は度（0 は全周、ほかは、その向きの側だけ）"""
        k = np.clip((s.r - start) / (end - start), 0, 1); k = k * k * (3 - 2 * k)
        if side: t = np.radians(side); k = k * np.clip(.35 + .9 * (s.x * np.cos(t) + s.y * np.sin(t)), 0, 1)
        s.add += (a * k)[..., None] * _lin(color); return s

    def dim(s, color, a, k):
        """沈める。k は 0〜1 の範囲"""
        s.mul *= 1 - (a * np.clip(k, 0, 1))[..., None] * (1 - _lin(color)); return s

    def ramp(s, v, lo, hi): k = np.clip((v - lo) / (hi - lo), 0, 1); return k * k * (3 - 2 * k)

    def code(s): t = np.sqrt(np.clip(s.add, 0, 1)) - (1 - s.mul); return np.uint8(np.round((.5 + .5 * np.clip(t, -1, 1)) * 255))


def _leather(p): return p.dim("#1a1a2c", .62, p.ramp(p.r, .40, .86)).spot("#e9e7f8", .55, -.08, .40, .36, .17).spot("#ffffff", .42, -.10, .42, .17, .07).spot("#5a55c0", .34, .12, -.56, .50, .20).edge("#a893c4", .30, .82)
def _satin(p): return p.dim("#3a3560", .42, p.ramp(p.r, .45, .92)).spot("#cfc6ee", .30, -.30, .10, .15, .60).spot("#a79fe0", .20, .36, .02, .11, .55).spot("#f4f0ff", .34, -.06, .46, .42, .12).spot("#6a62c8", .16, .05, -.62, .5, .2).edge("#c3b0ea", .26, .84)
def _hair(p): return p.dim("#3d3a78", .40, p.ramp(np.abs(p.x), .30, .85)).spot("#b7aeec", .34, -.20, .16, .15, .55).spot("#8f9be6", .20, .40, .05, .09, .60).spot("#8a35c0", .26, .0, -.70, .62, .24).edge("#46b4cc", .42, .72)
def _metal(p): return p.dim("#565878", .75, p.ramp(p.y, .18, -.02) * p.ramp(p.y, -.42, -.10)).dim("#8d90b4", .45, p.ramp(p.r, .62, 1.)).spot("#ffffff", .95, -.05, .42, .75, .12, 0, 2.).spot("#e6ecff", .35, .1, -.55, .6, .12, 0, 2.).edge("#dfe6ff", .5, .86)
def _gold(p): return p.dim("#7a4a18", .80, p.ramp(p.y, .16, -.04) * p.ramp(p.y, -.46, -.12)).dim("#a8702c", .45, p.ramp(p.r, .60, 1.)).spot("#fff3cf", .95, -.05, .42, .75, .12, 0, 2.).spot("#ffd98a", .40, .1, -.55, .6, .12, 0, 2.).edge("#ffe7ad", .45, .86)
def _glass(p): return p.dim("#7f86c8", .30, p.ramp(p.r, .35, .75) * (1 - p.ramp(p.r, .80, .95))).spot("#ffffff", .85, -.34, .44, .16, .10, 38, 2.).spot("#cfe9ff", .42, .30, -.42, .42, .13, 38).edge("#c9ecff", .60, .74)
def _pearl(p): return p.dim("#b3a9d8", .35, p.ramp(p.r, .45, .95)).spot("#ffffff", .75, -.28, .40, .15, .12).spot("#ffd9ea", .20, .35, .10, .30, .45).spot("#c9ecff", .24, -.30, -.42, .45, .20).edge("#f0e6ff", .30, .80)
def _skin(p): return p.spot("#fff1ea", .07, -.15, .40, .45, .30).edge("#ff9f9a", .10, .62)


CAPS = dict(leather=("革", _leather), satin=("サテン", _satin), hair=("髪", _hair), metal=("銀", _metal), gold=("金", _gold), glass=("ガラス", _glass), pearl=("真珠", _pearl), skin=("肌", _skin))


@functools.lru_cache(maxsize=64)
def _cached(name, stamp):
    if name in CAPS: return CAPS[name][1](Paint()).code()
    from PIL import Image
    a = np.asarray(Image.open(name).convert("RGB").resize((SIZE, SIZE), Image.LANCZOS), float) / 255.; a = np.where(a <= .04045, a / 12.92, ((a + .055) / 1.055) ** 2.4)
    return np.uint8(np.round((.5 + .5 * np.sqrt(np.clip(a, 0, 1))) * 255))


@functools.lru_cache(maxsize=256)
def _dyed(name, turn, gain):
    from .tones import lab, unlab
    c = np.asarray(_cached(name, 0), float) / 255 * 2 - 1; d = np.array([np.cos(np.radians(turn)), np.sin(np.radians(turn))])
    def dye(x): q = lab(x); q[..., 1:] = np.hypot(q[..., 1], q[..., 2])[..., None] * gain * d; return np.clip(unlab(q), 0, 1)
    add, mul = dye(np.maximum(c, 0) ** 2), dye(1 + np.minimum(c, 0)); return np.uint8(np.round((.5 + .5 * np.clip(np.sqrt(add) - (1 - mul), -1, 1)) * 255))


def tinted(name, ab, gain=1.):
    """内蔵の絵の色みを、キャラクターの色みへそろえる。明るさの作りは変えない。ab は OKLab の a・b。自分の絵は染めない（load を使う）"""
    return _dyed(name, int(round(np.degrees(np.arctan2(ab[1], ab[0])) / 5) * 5) % 360, round(float(gain), 1))


def load(name, *folders):
    """内蔵の名前か、画像の場所。"none" は None"""
    if not name or name == "none": return None
    if name in CAPS: return _cached(name, 0)
    for f in (*folders, "."):
        p = (Path(f) / name).resolve()
        if p.is_file():
            from PIL import Image
            try: w, h = Image.open(p).size
            except OSError: raise ValueError(f"マットキャップの画像を読めません：{p}") from None
            if w != h: raise ValueError(f"マットキャップの画像は正方形にしてください：{p.name} は {w}×{h}")
            return _cached(str(p), p.stat().st_mtime_ns)
    raise ValueError(f"マットキャップ {name!r} がありません。内蔵は {'・'.join(CAPS)}。画像は作品のフォルダからの場所で書いてください")


def ball(cap, color, amount=1.):
    """球に貼った見え方（一覧用）"""
    t = np.asarray(cap, float) / 255 * 2 - 1; p = Paint(cap.shape[0]); z = np.sqrt(np.clip(1 - p.r ** 2, 0, 1)); b = np.asarray(color, float); c = b * (.45 + .55 * np.clip(.35 * p.y - .25 * p.x + .85 * z, 0, 1))[..., None]; lum = float(b @ (.3, .5, .2))
    c = c * (1 + np.minimum(t, 0) * min(amount, 1) * (1 - .5 * lum)); c = c + np.maximum(t, 0) ** 2 * amount * (1 - np.clip(c, 0, 1)); c = np.where(p.r[..., None] <= 1, c, .10); return np.uint8(np.clip(np.where(c <= .0031308, c * 12.92, 1.055 * np.clip(c, 1e-9, 1) ** (1 / 2.4) - .055), 0, 1) * 255)


def sheet():
    from PIL import Image, ImageDraw
    from ..core.fonts import font
    n = SIZE; o = Image.new("RGB", (len(CAPS) * n, n * 3 + 40), (32, 32, 36)); d = ImageDraw.Draw(o)
    for i, (k, (label, _)) in enumerate(CAPS.items()):
        a = load(k); d.text((i * n + 10, 8), f"{label}  {k}", font=font(20), fill=(235, 235, 240)); [o.paste(Image.fromarray(x), (i * n, 40 + j * n)) for j, x in enumerate((a, ball(a, (.02, .018, .045)), ball(a, (.62, .60, .66))))]
    return o


if __name__ == "__main__":
    import argparse
    q = argparse.ArgumentParser(prog="python -m halo.shade.matcap", description="マットキャップの一覧"); q.add_argument("--out", required=True); a = q.parse_args(); sheet().save(a.out); print(a.out)
