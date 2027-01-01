# Copyright (c) 2026 Lida
"""効果を、役割の違う要素の足し算として扱う。要素ごとの分解図と、足りない役割・埋もれた要素の点検。

作品の "parts" に書く。層は、どれか1つの要素に必ず入れる。
  "parts": [{"role":"主役","name":"三日月の軌跡","layers":["trail_body","trail_edge"]}, …]
役割  予兆（溜め・来る場所）/ 主役（いちばん見せる形）/ 当たり（力が届いた瞬間）/ 余韻（残って消える物）/
     空気（歪み・煙・風。周りへの影響）/ 土台（床の跡・陣。場所を決める）
"""
import json
import math
from pathlib import Path
import numpy as np
from . import ART

ROLES = ("予兆", "主役", "当たり", "余韻", "空気", "土台")
FAINT = .20                         # 【仮】外したとき、いちばん変わる0.1%の画素の差がこれに届かない要素は埋もれている（1＝黒と白の差）


def check(parts, layers):
    if not isinstance(parts, list) or not 1 <= len(parts) <= 8:
        raise ValueError("vfx.parts は1〜8個の要素の配列")
    seen = []
    for i, p in enumerate(parts):
        if not isinstance(p, dict) or set(p) != {"role", "name", "layers"}:
            raise ValueError(f"vfx.parts[{i}] に role・name・layers を指定")
        if p["role"] not in ROLES:
            raise ValueError(f"vfx.parts[{i}].role は {' / '.join(ROLES)}")
        if not isinstance(p["name"], str) or not p["name"].strip():
            raise ValueError(f"vfx.parts[{i}].name に要素の名前が必要です")
        if not isinstance(p["layers"], list) or not p["layers"]:
            raise ValueError(f"vfx.parts[{i}].layers は層名の配列")
        seen += p["layers"]
    names = [q["name"] for q in layers]
    if sorted(map(str, seen)) != sorted(names):
        lack, extra = sorted(set(names)-set(seen)), sorted(set(seen)-set(names))
        twice = sorted({n for n in seen if seen.count(n) > 1})
        raise ValueError(f"vfx.parts と層が合いません。入っていない層 {lack}、無い層 {extra}、2つに入った層 {twice}")


def find(design, name=None):
    """作品に書いてあればそれを、登録済みの見本は presets/art/parts.json を使う"""
    if "parts" in design:
        return design["parts"]
    if all("role" in q for q in design["layers"]):
        from .finish import parts
        return parts(design["layers"])
    table = json.loads((ART/"parts.json").read_text(encoding="utf-8"))
    if name in table:
        check(table[name], design["layers"])
        return table[name]
    raise ValueError("作品に parts がありません。要素ごとに role・name・layers を書いてください")


def _mute(design, hide):
    """粒の散り方は層の番号で決まり、気体は粒を流す。並びも計算もそのままで、描画だけ止める"""
    return {k: v for k, v in design.items() if k != "parts"} | dict(layers=[
        q | dict(muted=True) if hide(q["name"]) else q for q in design["layers"]])


def only(design, part):
    return _mute(design, lambda n: n not in part["layers"])


def without(design, part):
    return _mute(design, lambda n: n in part["layers"])


class View:
    """灰色の部屋で、要素を1つずつ同じカメラで描く。格子は空気の歪みを読むため"""
    def __init__(s, design, tone="#4b4d55", line="#5d6069", top="#4b4d55"):
        from ..core.render import Renderer, orbit, perspective
        from ..core.geom import make, Material, lin
        from ..spec import normalize
        s.R, s.d, spec = Renderer(), design, normalize({})
        h, c = design["height"], np.array(design["target"], float)
        eye, s.V = orbit(design["target"], design["yaw"], design["pitch"], h/(2*math.tan(math.radians(18))))
        s.look = dict(spec["look"], outline_mm=0, contact=0, bounce=0, bloom=.34)
        s.sky = dict(spec["world"]["sky"], clouds=0, top=top, horizon=top, sun_power=1.)
        s.P = lambda size: perspective(36, size[0]/size[1], .03, 200)
        # カメラの正面に格子の壁を1枚
        n = np.asarray(eye, float)-c
        n /= np.linalg.norm(n)
        x = np.cross([0, 0, 1.], n)
        x /= np.linalg.norm(x)
        y, o = np.cross(n, x), c-n*h*.9
        g, wide = 24, h*2.2
        k = np.linspace(-wide, wide, g+1)
        w = wide*2/g*.045
        def quad(a, b, e, f, lift):
            return [o+x*p+y*q+n*lift for p, q in ((a, e), (b, e), (b, f), (a, f))]
        V = [*quad(-wide*2, wide*2, -wide*2, wide*2, 0)]
        for z in k:
            V += quad(z-w, z+w, -wide, wide, .01)+quad(-wide, wide, z-w, z+w, .01)
        F = [[i, i+1, i+2, i+3] for i in range(0, len(V), 4)]
        paint = [Material(f"壁{i}", tuple(lin(q)), role="flat", ink=0) for i, q in enumerate((tone, line))]
        s.R.add(make("分解図の壁", np.array(V), F, paint, mat=np.array([0]+[1]*(len(F)-1))))

    def __call__(s, clip, t, size):
        return s.R.frame(s.V, s.P(size), s.sky, s.look, size, ss=2, time=t, vfx=clip.sample(t, np.zeros(3), 1.))


def inspect(design, name=None, size=(240, 180), steps=24):
    """要素ごとに、いちばん目立つ時刻と、外したときの絵の変わり方を測る。
    peak は広さも含めた目立ち方（全体の最大を1とする）、seen はいちばん変わる画素の濃さの差"""
    from .scene import Clip
    parts = find(design, name)
    base = {k: v for k, v in design.items() if k != "parts"}
    view, T = View(design), design["frames"]/design["fps"]
    times = (np.arange(steps)+.5)*T/steps
    whole = Clip(base)
    empty = view(whole, T*10, size).astype(float)
    full = [view(whole, t, size).astype(float) for t in times]
    power = np.array([np.abs(f-empty).mean() for f in full])
    def strong(a, b):                                   # 面積の平均では、小さくて強い火花を見落とす
        x = np.abs(a-b).max(-1).ravel()
        k = max(1, len(x)//1000)
        return float(np.partition(x, -k)[-k:].mean())/255
    rows = []
    for p in parts:
        solo, rest = Clip(only(design, p)), Clip(without(design, p))
        seen = np.array([np.abs(view(solo, t, size)-empty).mean() for t in times])
        off = [view(rest, t, size).astype(float) for t in times]
        gone = np.array([np.abs(x-f).mean() for x, f in zip(off, full)])
        rows.append(dict(role=p["role"], name=p["name"], layers=len(p["layers"]), at=round(float(times[seen.argmax()]), 3),
                         peak=round(float(gone.max()/max(power.max(), 1e-6)), 3),
                         seen=round(max(strong(x, f) for x, f in zip(off, full)), 3)))
    have = {p["role"] for p in parts}
    notes = [f"{r}の要素がありません"+("（人物の構えで見せるなら不要）" if r == "予兆" else "") for r in ("予兆", "主役", "当たり", "余韻", "空気") if r not in have]
    notes += [f"「{r['name']}」は、外しても画面がほとんど変わりません（濃さの差 {r['seen']:.0%}）" for r in rows if r["seen"] < FAINT]
    lead = [r["peak"] for r in rows if r["role"] == "主役"]
    if lead and max(lead) < max(r["peak"] for r in rows):
        big = max(rows, key=lambda r: r["peak"])
        notes.append(f"主役より「{big['name']}」（{big['role']}）の方が目立っています")
    return dict(parts=rows, peak=round(float(times[power.argmax()]), 3), notes=notes)


def sheet(design, out, name=None, title=None):
    """上段に要素を1つずつ、下段に重ねた絵。それぞれの見せ場の時刻で描く"""
    from PIL import Image, ImageDraw
    from ..film.video import font
    from .scene import Clip
    from .catalog import catalog
    r = inspect(design, name)
    parts, n = find(design, name), len(r["parts"])
    row = catalog().get(name, {})
    title = title or row.get("title") or Path(name or "分解図").stem
    peak = row.get("peak", r["peak"])
    if "clock" in design and "peak" in row:
        x, y = zip(*design["clock"])
        peak = float(np.interp(peak, y, x))
    W, gap = 1440, 14
    w = (W-gap*(n+1))//n
    h = int(min(w*.86, 330))
    big = (W-gap*2, 620)
    a = Image.new("RGB", (W, 64+h+70+gap+big[1]+gap), "#14161c")
    d = ImageDraw.Draw(a)
    d.text((gap+4, 14), f"{title}　要素の分解", font=font(28), fill="#dfe8ff")
    grey = View(design)
    for i, (p, q) in enumerate(zip(parts, r["parts"])):
        x = gap+i*(w+gap)
        a.paste(Image.fromarray(grey(Clip(only(design, p)), q["at"], (w, h))), (x, 64))
        s = 22 if n <= 4 else 18 if n <= 6 else 15
        d.text((x+6, 64+h+8), q["name"], font=font(s), fill="#ffffff")
        d.text((x+6, 64+h+38), f"{q['role']}　{q['at']:.2f}秒", font=font(15), fill="#9db4e6")
    dark = View(design | dict(height=design["height"]*.86), "#1b2233", "#222a3d", "#1b2233")
    a.paste(Image.fromarray(dark(Clip({k: v for k, v in design.items() if k != "parts"}), peak, big)), (gap, 64+h+70+gap))
    d.text((gap+16, 64+h+70+gap+12), "＋".join(p["name"] for p in parts), font=font(17), fill="#c8d4f2")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    a.save(out)
    return r | dict(image=str(out))
