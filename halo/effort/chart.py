# Copyright (c) 2026 Lida
"""全身の筋の働きと、力の推移を測って図にする。

    python -m halo.effort.chart 素体 型の名前 始まり 終わり 出力.png        （秒は型の実際の時刻）
    from halo.effort import chart
    r = chart.of_form(rig, scale, "天翼演武", 20.0, 21.2)                   # 型から
    r = chart.of_plan(stage, plan, カット番号)                              # 場面で解いた動きから。どの動きでもよい
    chart.draw(r, "図.png", marks=[(秒, "突き")])
    chart.compare(r, "fauststoss", {"突き": (始まり, 終わり)})              # 参考の値（reference.json）と並べる

筋の働きは、動きを逆に解いて（creature/human.py）、その姿勢・その縮む速さで出せる力に対する割合で出す。
同じ関節の反対側の筋を同時に固める分（力み）は、動きからは分からないので入らない。"""
import json
import sys
from pathlib import Path

import numpy as np

from ..creature.human import Fit
from ..move.tools import diff, smooth

GROUP = {"脚": ("大殿筋", "中殿筋", "腸腰筋", "内転筋", "もも裏", "大腿四頭筋", "ふくらはぎ", "すね前の筋"), "胴": ("脊柱起立筋", "腹斜筋"),
         "腕": ("三角筋（前）", "三角筋（中）", "三角筋（後ろ）", "大胸筋", "広背筋", "上腕二頭筋", "上腕三頭筋")}
PARTS = {"もも裏": ("もも裏（二関節）", "もも裏（短頭）"), "大腿四頭筋": ("大腿直筋", "広筋"), "ふくらはぎ": ("腓腹筋", "ヒラメ筋"), "腹斜筋": ("外腹斜筋", "内腹斜筋"), "上腕二頭筋": ("上腕二頭筋", "上腕筋")}
AREA = {"脚": ("股", "ひざ", "足首"), "胴": ("腰", "胸", "上胸"), "腕": ("肩", "ひじ")}
SURFACE, INK, SOFT, GRID = "#191919", "#efefef", "#9c9c9c", "#333333"
SERIES = {"脚": "#338ced", "胴": "#e76624", "腕": "#00a888"}
RAMP = np.array([[33, 37, 43], [35, 74, 122], [51, 140, 237], [160, 205, 255], [236, 245, 255]], float)


def reference():
    return json.loads(Path(__file__).with_name("reference.json").read_text("utf8"))


def work(fit, D, P, touch, dt, strong=1., first=0.):
    """D・P: 骨の回転と位置（骨・コマ・…）→ dict(t 秒, use {(筋, 左右): 割合}, power {脚・胴・腕: W/kg}, floor 床の力（体重比）, speed 手足の速さ)"""
    st, r, c = fit.solve(D, P, touch, dt)
    m, F = fit.m, st["O"].shape[1]
    use = {}
    for v, u in zip(m.muscles, c["use"]):
        n, sd = v["id"].rsplit(".", 1) if "." in v["id"] else (v["id"], v["id"][-1])
        n = next((k for k, q in PARTS.items() if n in q), n)
        u = smooth(np.clip(u/strong, 0, 1.5), .012/dt)
        use[n, sd] = np.maximum(use.get((n, sd), 0), u)
    w = np.stack([diff(q, dt) for q in st["q"]])
    P_ = r["tau"]*w
    part = {k: smooth(P_[[j for j, d in enumerate(m.dof) if d[0].split(" ")[0].rstrip("LR.左右") in v or any(d[0].startswith(x) for x in v)]].sum(0), .015/dt)/m.total for k, v in AREA.items()}
    floor = np.linalg.norm(r["load"].sum(0), axis=1)/(m.total*9.81)
    end = {}
    for n in ("Hand.L", "Hand.R", "Foot.L", "Foot.R"):
        i = fit.rig.i[n]
        end[n] = np.linalg.norm(diff(P[i]*fit.k, dt), axis=1)
    return dict(t=first+np.arange(F)*dt, use=use, power=part, floor=floor, speed=end, mass=m.total)


def of_form(rig, scale, name, a, b, fps=72, mass=None, pad=.12):
    from ..dance import form
    t = a-pad+np.arange(int((b-a+2*pad)*fps)+1)/fps
    G, pel, _, on, _ = form.generate(rig, dict(type="dance", form=name), t, fps, scale)
    D, P = rig.fk(G, pel)
    r = work(Fit(rig, scale, mass, hill=True), D, P, on, 1/fps, form.score(name).strong, t[0])
    return cut(r, a, b)


def of_plan(stage, plan, shot=0, mass=None, strong=1.):
    from .. import film
    a, n = [(int(a), int(n)) for a, n in film.shot_frames(plan.shots, plan.fps)][shot]
    s = slice(a, a+n)
    return work(Fit(stage.rig, stage.scale, mass, hill=True), plan.D[:, s], plan.P[:, s], {k: np.asarray(v, bool)[s] for k, v in plan.touch.items()}, 1/plan.fps, strong)


def cut(r, a, b):
    m = (r["t"] >= a-1e-6) & (r["t"] <= b+1e-6)
    pick = lambda d: {k: v[m] for k, v in d.items()}
    return dict(r, t=r["t"][m], use=pick(r["use"]), power=pick(r["power"]), floor=r["floor"][m], speed=pick(r["speed"]))


def compare(r, move, phases, flip=False):
    """参考の値と並べる。phases: {段階の名前: (始まり, 終わり)}、flip: 左右を入れ替える
    → [dict(段階, 一致 順位の相関, rows [(筋, 左右, 計算 %, 参考 %, 実測がもとか)])]"""
    q = reference()["moves"][move]
    out = []
    for name, (a, b) in phases.items():
        ref = q["phases"][name]
        s = cut(r, a, b)
        rows = []
        for (n, sd), u in s["use"].items():
            side = "right" if (sd == "R") != flip else "left"
            if n in ref[side]:
                rows.append((n, "右" if side == "right" else "左", round(100*float(np.percentile(u, 90))), ref[side][n], n in ref["measured"] and side == "right"))
        x, y = (np.argsort(np.argsort([v[k] for v in rows])).astype(float) for k in (2, 3))
        out.append(dict(phase=name, match=round(float(np.corrcoef(x, y)[0, 1]), 2), rows=rows))
    return out


def draw(r, path=None, title="", marks=(), film=None, note=True, width=1280):
    """図。上から、場面の絵（film: [(秒, 画像)]）・筋の働き・部位ごとの仕事の速さ・床の力。path を省くと画像を返す"""
    from PIL import Image, ImageDraw
    from ..core.fonts import font
    names = [(g, n) for g, v in GROUP.items() for n in v if (n, "L") in r["use"]]
    left, right, h = 190, width-150, 15
    top = 58 if title else 18
    tall = 0
    if film:
        tall = 190
    heat = top+tall+(30 if film else 6)
    Hh = len(names)*2*h+(len(GROUP)-1)*10
    p1, p2 = heat+Hh+56, heat+Hh+56+130+46
    im = Image.new("RGB", (width, p2+92+(56 if note else 34)), SURFACE)
    d = ImageDraw.Draw(im)
    f, small, bold = font(13, False), font(12, False), font(19, True)
    t = r["t"]
    X = lambda s: left+(np.asarray(s, float)-t[0])/(t[-1]-t[0])*(right-left)
    if title:
        d.text((left, 18), title, font=bold, fill=INK)
    room = min(np.diff([float(X(s)) for s, _ in film]), default=right-left)-4 if film and len(film) > 1 else right-left
    for s, pic in film or ():                   # となりの絵に重ならない幅まで、左右を同じだけ切る
        pic = pic.convert("RGB")
        w = int(min(pic.width*tall/pic.height, room))
        cut_ = max((pic.width-w*pic.height/tall)/2, 0)
        pic = pic.crop((int(cut_), 0, int(pic.width-cut_), pic.height))
        x = int(np.clip(X(s)-w/2, left, right-w))
        im.paste(pic.resize((w, tall), Image.LANCZOS), (x, top))
        d.line([(int(X(s)), top+tall), (int(X(s)), top+tall+6)], fill=SOFT)
    px = np.arange(left, right)
    ts = t[0]+(px-left)/(right-left)*(t[-1]-t[0])
    y = heat
    last = None
    for g, n in names:
        if last and g != last:
            y += 10
        if g != last:
            d.text((14, y), g, font=font(15, True), fill=INK)
        last = g
        d.text((left-16-d.textlength(n, font=f)-14, y+6), n, font=f, fill=INK)
        for sd, lab in (("R", "右"), ("L", "左")):
            u = np.interp(ts, t, r["use"][n, sd])
            q = np.clip(u, 0, 1)*(len(RAMP)-1)
            k = np.minimum(q.astype(int), len(RAMP)-2)
            c = RAMP[k]+(RAMP[k+1]-RAMP[k])*(q-k)[:, None]
            im.paste(Image.fromarray(np.repeat(c[None].round().astype(np.uint8), h-1, 0)), (left, y))
            d.text((left-17, y-1), lab, font=small, fill=SOFT)
            y += h
    # 目盛り
    for k in range(90):
        c = RAMP[0]
        q = (1-k/89)*(len(RAMP)-1)
        i = min(int(q), len(RAMP)-2)
        c = RAMP[i]+(RAMP[i+1]-RAMP[i])*(q-i)
        d.line([(right+24, heat+18+k), (right+38, heat+18+k)], fill=tuple(int(v) for v in c))
    d.text((right+20, heat-2), "筋の働き", font=small, fill=SOFT)
    d.text((right+44, heat+11), "100%", font=small, fill=SOFT)
    d.text((right+44, heat+101), "0%", font=small, fill=SOFT)

    def plot(y0, hh, series, name, unit, zero):
        hi = max(float(max(v.max() for v in series.values())), 1e-6)
        lo = min(float(min(v.min() for v in series.values())), 0.) if zero else 0.
        step = next(s for s in (.5, 1, 2, 5, 10, 20, 50, 100) if (hi-lo)/s <= 5)
        hi, lo = np.ceil(hi/step)*step, np.floor(lo/step)*step
        Y = lambda v: y0+hh-(np.asarray(v)-lo)/(hi-lo)*hh
        for v in np.arange(lo, hi+step/2, step):
            d.line([(left, Y(v)), (right, Y(v))], fill=SOFT if abs(v) < 1e-9 else GRID)
            s = f"{v:g}"
            d.text((left-10-d.textlength(s, font=small), Y(v)-8), s, font=small, fill=SOFT)
        d.text((14, y0-4), name, font=font(15, True), fill=INK)
        d.text((14, y0+18), unit, font=small, fill=SOFT)
        ends = []
        for n, v in series.items():
            col = SERIES.get(n, SERIES["脚"])
            d.line([(float(a), float(b)) for a, b in zip(X(t), Y(v))], fill=col, width=2, joint="curve")
            ends.append([float(Y(v[-1])), n, col])
        if len(series) > 1:
            ends.sort()
            for i in range(1, len(ends)):
                ends[i][0] = max(ends[i][0], ends[i-1][0]+17)
            for yy, n, col in ends:
                d.line([(right+8, yy), (right+24, yy)], fill=col, width=3)
                d.text((right+30, yy-9), n, font=f, fill=INK)
    plot(p1, 130, r["power"], "仕事率", "W/kg（負は止める側）", True)
    plot(p2, 92, {"床": r["floor"]}, "床を押す力", "体重の何倍か", False)
    bottom = p2+92
    for s, n in marks:
        x = int(X(s))
        for a, b in ((heat, heat+Hh), (p1, p1+130), (p2, p2+92)):
            for yy in range(a, b, 7):
                d.line([(x, yy), (x, yy+3)], fill=INK)
        w = d.textlength(n, font=f)
        d.text((min(max(x-w/2, left), right-w), heat+Hh+4), n, font=f, fill=INK)
    span = t[-1]-t[0]
    step = next(s for s in (.1, .2, .5, 1., 2., 5.) if span/s <= 12)
    for k in range(int(span/step+1e-6)+1):
        s = f"{k*step:.1f}"
        d.text((float(X(t[0]+k*step))-d.textlength(s, font=small)/2, bottom+6), s, font=small, fill=SOFT)
    d.text((right+10, bottom+6), "秒", font=small, fill=SOFT)
    if note:
        d.text((left, bottom+30), "動きから逆に解いた見積もり。反対側の筋を同時に固める力みは入っていない", font=small, fill=SOFT)
    if path is None:
        return im
    im.save(path)
    return im


def main(argv):
    from ..core.base import Base
    from ..move import shape
    base, name, a, b, out = argv[:5]
    q = Base(base)
    q.rig.shape = shape.measure(q.rig, q)
    q.rig.mass = None
    draw(of_form(q.rig, 1.58/q.height, name, float(a), float(b)), out, name)
    print(out)


if __name__ == "__main__":
    main(sys.argv[1:])
