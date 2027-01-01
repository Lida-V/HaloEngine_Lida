# Copyright (c) 2026 Lida
"""骨組み・支えの範囲・重心・押す点・筋腱の確認図。線だけの図で、体の見た目は表さない。"""
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ..core import fonts

from .model import G, hull

SS = 2      # 2倍で描いて縮める
INK, SUB, GRID = "#191919", "#666666", "#e4e4e4"
SIDE = {"L": "#257de0", "R": "#f47230", "": "#8a8f98"}      # 本人の左・右・中央
FIELD, EDGE, PRESS, CORD = "#d9f3ec", "#00b894", "#6a4ce2", "#c0392b"
# 向き: (横に取る軸, 縦に取る軸, 奥行きの軸)。奥から順に描く
VIEWS = {"横（本人の左から）": ([-1, 0, 0], [0, 0, 1], [0, 1, 0]), "前": ([0, 1, 0], [0, 0, 1], [1, 0, 0]),
         "横（進む向きが右）": ([1, 0, 0], [0, 0, 1], [0, -1, 0]),
         "上": ([1, 0, 0], [0, 1, 0], [0, 0, 1]),
         "斜め前": ([-.6, .8, 0], [-.28, -.21, .9367], [.75, .56, .35])}


def font(n):
    try:
        return fonts.font(n*SS, False)
    except (OSError, RuntimeError):
        return ImageFont.load_default(n*SS)


def side(name):
    return name[-1] if name.endswith((".L", ".R")) else ""


class Frame:
    """1つの姿勢を、床の印と一緒に1ますへ描く。ますの外へは出ない。"""
    def __init__(s, image, box, view, centre, scale):
        s.image, s.place = image, (box[0]*SS, box[1]*SS)
        s.box = (0, 0, box[2]-box[0], box[3]-box[1])
        s.cell = Image.new("RGB", (s.box[2]*SS, s.box[3]*SS), "white")
        s.d, s.name = ImageDraw.Draw(s.cell), view
        s.u, s.v, s.w = (np.array(a, float) for a in VIEWS[view])
        s.c, s.k = np.array(centre, float), scale*SS

    def done(s, label):
        s.d.text((8*SS, 6*SS), label, fill=SUB, font=font(12))
        s.d.rectangle([0, 0, s.cell.width-1, s.cell.height-1], outline=GRID, width=SS)
        s.image.paste(s.cell, s.place)

    def xy(s, p):
        p = np.asarray(p, float)-s.c
        x0, y0, x1, y1 = (a*SS for a in s.box)
        return np.stack([(x0+x1)/2+p@s.u*s.k, (y0+y1)/2-p@s.v*s.k], -1)

    def line(s, p, color, width):
        s.d.line([tuple(a) for a in s.xy(p)], fill=color, width=max(1, round(width*SS)))

    def dot(s, p, r, fill, edge=None):
        x, y = s.xy(p)
        r *= SS
        s.d.ellipse([x-r, y-r, x+r, y+r], fill=fill, outline=edge, width=2*SS if edge else 0)


def area(f, p):
    if len(p) > 2:
        f.d.polygon([tuple(a) for a in p], fill=FIELD)
    if len(p) > 1:
        f.d.line([tuple(a) for a in [*p, p[0]]], fill=EDGE, width=2*SS)


def body(f, m, st, r, k, cords=True):
    """k コマ目の体。r は solve.forces の結果。"""
    O, R = st["O"][:, k], st["R"][:, k]
    tip = O+np.einsum("sij,sj->si", R, m.tip)
    on = r["on"][k]
    spot = r["p"][:, k]
    ground = np.zeros((0, 2))
    if f.name in ("上", "斜め前"):
        h = hull(spot[on, :2]) if on.any() else ground
        ground = f.xy(np.c_[h, np.zeros(len(h))])
    else:
        floor = f.c*[1, 1, 0]
        f.line([floor-f.u*9, floor+f.u*9], "#b8b8b8", 1.5)
    if f.name == "斜め前":
        area(f, ground)
    order = np.argsort((O+tip)/2@f.w)
    for n in order:
        color = SIDE[side(m.names[n])]
        a, b = f.xy(O[n]), f.xy(tip[n])
        w = max(3*SS, 2*m.radius[n]*f.k*.8)
        t = Image.new("RGB", (1, 1), color).getpixel((0, 0))
        pale = tuple(int(v+(255-v)*.62) for v in t)
        f.d.line([tuple(a), tuple(b)], fill=pale, width=round(w))
        for p in (a, b):
            f.d.ellipse([p[0]-w/2, p[1]-w/2, p[0]+w/2, p[1]+w/2], fill=pale)
    if f.name == "上":      # 真上では体が支えの範囲を隠すので、体の太さの上に描く
        area(f, ground)
    for n in order:         # 骨の線は太さより手前に描き、重なりで隠さない
        color = SIDE[side(m.names[n])]
        p = m.p[n]
        if p >= 0:          # 親の付け根から関節まで（節の途中に付く関節）
            f.line([O[p]+(tip[p]-O[p])*np.clip((O[n]-O[p])@(tip[p]-O[p])/m.length[p]**2, 0, 1), O[n]], "#b0b4bb", 1.5)
        f.line([O[n], tip[n]], color, 2.5)
        f.dot(O[n], 3.2, "white", color)
    if cords:
        for seg, at in m.lines:
            f.line(O[seg]+np.einsum("pij,pj->pi", R[seg], at), CORD, 1.5)
    for n, p in enumerate(spot):
        f.dot(p, 5 if on[n] else 3.5, EDGE if on[n] else "white", INK if on[n] else EDGE)
    c = r["com"][k]
    if f.name != "上":
        f.line([c, c*[1, 1, 0]], INK, 1)
    f.dot(c, 6.5, "white", INK)
    f.dot(c, 2.5, INK)
    if np.isfinite(r["zmp"][k]).all():
        x, y = f.xy(np.r_[r["zmp"][k], 0])
        e = 6*SS
        f.d.line([x-e, y-e, x+e, y+e], fill=PRESS, width=3*SS)
        f.d.line([x-e, y+e, x+e, y-e], fill=PRESS, width=3*SS)


def legend(d, x, y):
    """印の説明。色だけに頼らず、形も変えてある。"""
    t = font(12)
    for kind, color, text in (("line", SIDE["L"], "本人の左"), ("line", SIDE["R"], "本人の右"), ("line", SIDE[""], "中央"), ("line", CORD, "筋腱"),
                              ("ring", INK, "重心"), ("x", PRESS, "床を押す点"), ("dot", EDGE, "着いている点"), ("box", FIELD, "支えの範囲")):
        a, b = x*SS, (y+8)*SS
        if kind == "line":
            d.line([a, b, a+18*SS, b], fill=color, width=3*SS)
        elif kind == "x":
            d.line([a+3*SS, b-6*SS, a+15*SS, b+6*SS], fill=color, width=3*SS)
            d.line([a+3*SS, b+6*SS, a+15*SS, b-6*SS], fill=color, width=3*SS)
        elif kind == "box":
            d.rectangle([a, b-7*SS, a+18*SS, b+7*SS], fill=color, outline=EDGE, width=2*SS)
        else:
            d.ellipse([a+3*SS, b-6*SS, a+15*SS, b+6*SS], fill=color if kind == "dot" else "white", outline=INK, width=2*SS)
            if kind == "ring":
                d.ellipse([a+7*SS, b-2*SS, a+11*SS, b+2*SS], fill=INK)
        d.text((a+23*SS, b), text, fill=INK, font=t, anchor="lm")
        x += 23+d.textlength(text, font=t)/SS+20


def _span(m, st, r):
    """全コマの体が入る中心と大きさ"""
    tip = st["O"]+np.einsum("sfij,sj->sfi", st["R"], m.tip)
    p = np.concatenate([st["O"].reshape(-1, 3), tip.reshape(-1, 3), r["p"].reshape(-1, 3)])
    lo, hi = p.min(0), p.max(0)
    lo[2] = min(lo[2], 0)
    return (lo+hi)/2, hi-lo


def _canvas(w, h):
    im = Image.new("RGB", (w*SS, h*SS), "white")
    return im, ImageDraw.Draw(im)


def _save(im, path):
    im.resize((im.width//SS, im.height//SS), Image.LANCZOS).save(path)


def stand(m, st, r, title, note, path, cell=(400, 350)):
    """1つの姿勢を4方向から。"""
    W, H = cell
    im, d = _canvas(W*4+20, H+104)
    d.text((14*SS, 10*SS), title, fill=INK, font=font(18))
    d.text((14*SS, 40*SS), note, fill=SUB, font=font(13))
    c, size = _span(m, st, r)
    k = min((W-50)/max(size[0], size[1], .1), (H-60)/max(size[2], size[1], .1))*.92
    for n, v in enumerate(("横（本人の左から）", "前", "上", "斜め前")):
        box = (10+n*W, 66, 10+n*W+W-10, 66+H-10)
        f = Frame(im, box, v, c, k)
        body(f, m, st, r, 0)
        f.done(v)
    legend(d, 14, H+72)
    _save(im, path)


def walk(w, path, shots=6):
    """歩く1周期。上から、横の骨組み・真上の支え・支持ごとの荷重。"""
    m, st, r, F = w.m, w.st, w.r, w.F
    W, H1, H2, H3 = 262, 220, 170, 78
    names = [m.supports[k]["id"] for k in w.land]
    width = W*shots+20
    im, d = _canvas(width, 70+H1+H2+44+H3*len(names)+62)
    d.text((14*SS, 10*SS), f"{m.name}　歩く1周期（{w.g['period']:g}秒・毎秒{w.speed:.2f}m・右へ進む）", fill=INK, font=font(18))
    rep = w.report()
    d.text((14*SS, 40*SS), f"押す点から縁まで 最小{rep['press_margin_mm']['least'] if w.held else '未測定'}mm　着いた足の滑り 最大{slip if (slip := rep['slip_mm']['from_landing']) >= .01 else '0.01未満'}mm　制作上の推定値", fill=SUB, font=font(13))
    # 体と一緒に進む枠で描く。向きは進む向きが右
    go = np.c_[w.speed*w.t, 0*w.t, 0*w.t]
    c, size = _span(m, dict(st, O=st["O"]-go), dict(r, p=r["p"]-go))
    k1, k2 = min((W-24)/size[0], (H1-36)/size[2])*.95, min((W-24)/size[0], (H2-30)/size[1])*.95
    for n in range(shots):
        f = round(n*F/shots)
        x = 10+n*W
        for box, view, k in (((x, 66, x+W-8, 66+H1-8), "横（進む向きが右）", k1), ((x, 66+H1, x+W-8, 66+H1+H2-8), "上", k2)):
            fr = Frame(im, box, view, c+go[f], k)
            body(fr, m, st, r, f, cords=view != "上")
            fr.done(f"{f/F*100:.0f}%" if view != "上" else "真上")
    top = 66+H1+H2+8
    legend(d, 14, top)
    top += 36
    left, right = 150, width-70
    peak = max(1., max((r["load"][m.touch_of == k].sum(0)[:, 2]/(m.total*G)).max() for k in w.land)*1.05)
    px = lambda f: (left+(right-left)*f/F)*SS
    for n, k in enumerate(w.land):
        y0 = top+n*H3
        base, tall = y0+H3-20, H3-30
        v = np.r_[(a := r["load"][m.touch_of == k].sum(0)[:, 2]/(m.total*G)), a[0]]
        color = SIDE[side(names[n])]
        for g in (0, .5, 1):
            y = (base-tall*g/peak)*SS
            d.line([left*SS, y, right*SS, y], fill=GRID if g else "#b8b8b8", width=SS)
            if g != .5:
                d.text(((left-8)*SS, y), f"{g*100:.0f}%", fill=SUB, font=font(11), anchor="rm")
        line = [(px(f), (base-tall*a/peak)*SS) for f, a in enumerate(v)]
        t = Image.new("RGB", (1, 1), color).getpixel((0, 0))
        d.polygon(line+[(px(F), base*SS), (px(0), base*SS)], fill=tuple(int(a+(255-a)*.85) for a in t))
        d.line(line, fill=color, width=2*SS)
        down = np.flatnonzero(w.on[:, m.touch_of == k].any(1))
        for a in np.split(down, np.flatnonzero(np.diff(down) > 1)+1):   # 着いている間の帯
            d.rectangle([px(a[0]), (base+4)*SS, px(a[-1]+1), (base+9)*SS], fill=EDGE)
        d.text((14*SS, (base-tall/2)*SS), names[n], fill=INK, font=font(13), anchor="lm")
        j = int(v.argmax()) % F
        d.text((px(j), (base-tall*v[j]/peak-3)*SS), f"{v[j]*100:.0f}%", fill=INK, font=font(11), anchor="mb")
    y = top+H3*len(names)
    d.text((14*SS, y*SS), "荷重（体重に対する割合）。下の緑の帯は床に着いている間。横軸は1周期 0〜100%", fill=SUB, font=font(12))
    _save(im, path)


# ---- 人物の動きに当てはめた筋 ----
RAMP = ["#e9f2fd", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]      # 0 → 上限
OVER = "#d3222a"


def _tone(v):
    """上限に対する割合 → 色。上限を超えたら別の色にする。"""
    if v > 1:
        return OVER
    return RAMP[min(int(v*len(RAMP)), len(RAMP)-1)]


def _person(f, m, st, r, c, k):
    O, R = st["O"][:, k], st["R"][:, k]
    tip = O+np.einsum("sij,sj->si", R, m.tip)
    base = O[0]*[1, 1, 0]
    on, spot = r["on"][k], r["p"][:, k]
    if f.name == "斜め前":
        h = hull(spot[on, :2]) if on.any() else np.zeros((0, 2))
        area(f, f.xy(np.c_[h, np.zeros(len(h))]))
    else:
        f.line([base-f.u*3, base+f.u*3], "#b8b8b8", 1.5)
    for n in range(len(m.names)):
        if m.p[n] >= 0:
            p = m.p[n]
            f.line([O[p]+(tip[p]-O[p])*np.clip((O[n]-O[p])@(tip[p]-O[p])/m.length[p]**2, 0, 1), O[n]], "#c3c7cd", 1.5)
        f.line([O[n], tip[n]], SIDE[""], 2)
    order = np.argsort(c["held"][:, k])      # 強く使う筋を手前に
    for n in order:
        seg, at = m.lines[n]
        p = O[seg]+np.einsum("pij,pj->pi", R[seg], at)
        f.line(p, _tone(c["held"][n, k]), 2+4*min(c["held"][n, k], 1.2))
    for n, p in enumerate(spot):
        if on[n]:
            f.dot(p, 3.5, EDGE, INK)
    f.dot(r["com"][k], 6, "white", INK)
    f.dot(r["com"][k], 2.2, INK)


def motion(fit, raw, result, path, shown=6):
    """強く使う瞬間の姿勢と、全コマの筋の使われ方。"""
    m, dt = fit.m, 1/result["fps"]
    names = [v["id"][:-2] for v in m.muscles[::2]]      # 左右が隣り合う並び
    cells, H, ROW, left = [], 330, 17, 150
    for (a, st, r, c), shot in zip(raw, result["shots"]):
        want = [(v["worst"]-a, f"{v['where']} {v['kind']}") for v in sorted(shot["notices"], key=lambda v: -v["value"]*(v["kind"] == "筋の上限"))[:2]]
        busy = c["held"][:, 2:-2].max(0) if c["held"].shape[1] > 6 else c["held"].max(0)
        k = int(busy.argmax())+(2 if c["held"].shape[1] > 6 else 0)
        want += [(k, "最も強い瞬間　"+m.muscles[int(c["held"][:, k].argmax())]["id"]+f" {c['held'][:, k].max()*100:.0f}%")]
        grip_frame = None
        if "payload" in st:
            force = np.linalg.norm(st["payload"][2],axis=1)
            peak = int(force.argmax())
            if force[peak]>0:
                grip_frame = peak
                want.append((peak,f"運搬力の最大　{force[peak]:.3f} N"))
        seen = []
        for k, text in want:
            if all(abs(k-x) > 2 for x in seen) or (k==grip_frame and k not in seen):
                seen.append(k)
                cells.append((a+k, k, st, r, c, text))
    step = max(1, int(np.ceil(len(cells)/shown)))
    cells = sorted(cells[::step], key=lambda v: v[0])
    total = sum(v[3]["use"].shape[1] for v in raw)
    W = 1600
    im, d = _canvas(W, 66+H+30+18+ROW*len(names)+60)
    d.text((14*SS, 10*SS), f"人物の動きに当てはめた筋　身長{result['height_m']:.2f}m・{result['mass_kg']:.0f}kg・{len(m.muscles)}本", fill=INK, font=font(18))
    d.text((14*SS, 40*SS), f"注意 {result['notices']}件　制作上の推定値（筋の上限は成人の公開モデルを体重で合わせた値）", fill=SUB, font=font(13))
    if "payload" in result:
        g = result["payload"]
        d.text((620*SS, 12*SS), f"橙の点は握り中心　{g['side']}　{g['mass_kg']:g} kg　最大 {g['peak_N']:.3f} N",
               fill="#ab4c0b", font=font(15))
    w = (W-20)//max(len(cells), 1)
    w = min(w, 400)
    for n, (at, k, st, r, c, text) in enumerate(cells):
        box = (10+n*w, 66, 10+n*w+w-8, 66+H-8)
        tall = result["height_m"]*1.28
        for half, view in enumerate(("横（進む向きが右）", "斜め前")):
            x0 = box[0]+half*(w-8)//2
            f = Frame(im, (x0, box[1], x0+(w-8)//2, box[3]), view, st["O"][0, k]*[1, 1, 0]+[0, 0, result["height_m"]*.52+max(0, st["O"][0, k, 2]-result["height_m"]*.62)], (H-56)/tall)
            _person(f, m, st, r, c, k)
            if "payload" in st and np.any(st["payload"][2][k]):
                f.dot(st["payload"][1][k],4.5,"#f3912e",INK)
            f.done("")
        d.text(((box[0]+6)*SS, (box[1]+4)*SS), f"{at*dt:.2f}秒（{at}コマ）", fill=INK, font=font(12))
        d.text(((box[0]+6)*SS, (box[3]-20)*SS), text, fill=INK, font=font(11))
    # 色の見本
    y = 66+H+4
    for n, color in enumerate(RAMP):
        d.rectangle([(150+n*26)*SS, y*SS, (150+n*26+26)*SS, (y+12)*SS], fill=color)
    d.rectangle([(150+len(RAMP)*26+4)*SS, y*SS, (150+len(RAMP)*26+30)*SS, (y+12)*SS], fill=OVER)
    d.text((144*SS, (y+6)*SS), "上限の 0%", fill=SUB, font=font(11), anchor="rm")
    d.text(((150+len(RAMP)*26+36)*SS, (y+6)*SS), "100%を超える　／　各行の上が本人の左、下が右　／　0.05秒より短い山は低く数える　／　○重心　●着いている点", fill=SUB, font=font(11), anchor="lm")
    y += 26
    gap = 6
    px = (W-left-16-gap*(len(raw)-1))/total
    x = left
    for s, (a, st, r, c) in enumerate(raw):
        F = c["use"].shape[1]
        for n in range(len(names)):
            for side in (0, 1):
                y0 = y+18+n*ROW+side*8
                v = c["held"][2*n+side]
                for k in range(F):
                    d.rectangle([round((x+k*px)*SS), y0*SS, round((x+(k+1)*px)*SS)-1, (y0+7)*SS], fill=_tone(v[k]))
        d.text((x*SS, y*SS), f"カット{s+1}　{a*dt:.1f}秒から", fill=SUB, font=font(11))
        base = y+18+len(names)*ROW+4
        for side in (0, 1):     # 着いている足
            on = r["on"][:, [j for j, q in enumerate(m.touch_of) if m.supports[q]["id"].endswith(".L" if side == 0 else ".R")]].any(1)
            for k in np.flatnonzero(on):
                d.rectangle([round((x+k*px)*SS), (base+side*8)*SS, round((x+(k+1)*px)*SS)-1, (base+side*8+5)*SS], fill=EDGE)
        for at, k, *_ in cells:
            if a <= at < a+F:
                q = round((x+(k+.5)*px)*SS)
                d.line([q, (y+15)*SS, q, (base+16)*SS], fill=INK, width=SS)
        x += F*px+gap
    for n, name in enumerate(names):
        d.text(((left-8)*SS, (y+18+n*ROW+8)*SS), name, fill=INK, font=font(11), anchor="rm")
    d.text(((left-8)*SS, (y+18+len(names)*ROW+11)*SS), "着いている足", fill=INK, font=font(11), anchor="rm")
    d.text((left*SS, (y+18+len(names)*ROW+26)*SS), "縦の線は、上の図に描いた瞬間。各カットの両端2コマは加速度を測れないので、注意に数えない", fill=SUB, font=font(11))
    im = im.crop((0, 0, im.width, min(im.height, (y+18+len(names)*ROW+52)*SS)))
    _save(im, path)


# ---- 直す前と後 ----
def _lines(d, box, rows, limit, title, unit, frames, dt, first, marks):
    """rows: [(名前, 値の列, 色)]。1つの軸に、前と後を重ねる"""
    x0, y0, x1, y1 = box
    top = max(limit or 0, max(float(np.nanmax(v)) for _, v, _ in rows))*1.12 or 1
    low = min(0, min(float(np.nanmin(v)) for _, v, _ in rows)*1.12)
    px = lambda k: (x0+(x1-x0)*k/max(frames-1, 1))*SS
    py = lambda v: (y1-(y1-y0)*(v-low)/(top-low))*SS
    for a, b in marks:
        d.rectangle([px(a-.5), y0*SS, px(b+.5), y1*SS], fill="#fdeceb")
    far = max((float(v[np.abs(v).argmax()]) for _, v, _ in rows), key=abs)
    d.text(((x1+4)*SS, py(far)), f"{far:.2g}", fill=SUB, font=font(11), anchor="lm")
    for g in {0, limit} if limit else {0}:
        d.line([x0*SS, py(g), x1*SS, py(g)], fill="#8a8f98" if g else "#b8b8b8", width=SS)
        d.text(((x0-6)*SS, py(g)), f"{g:g}", fill=SUB, font=font(11), anchor="rm")
    for name, v, color in rows:
        d.line([(px(k), py(a)) for k, a in enumerate(v)], fill=color, width=2*SS, joint="curve")
    d.text((x0*SS, (y0-20)*SS), title, fill=INK, font=font(12))
    x = x0+d.textlength(title, font=font(12))/SS+18
    for name, _, color in rows:
        d.line([x*SS, (y0-12)*SS, (x+16)*SS, (y0-12)*SS], fill=color, width=3*SS)
        d.text(((x+20)*SS, (y0-12)*SS), name, fill=INK, font=font(11), anchor="lm")
        x += 20+d.textlength(name, font=font(11))/SS+14
    for k in np.linspace(0, frames-1, 6).round().astype(int):
        d.text((px(k), (y1+4)*SS), f"{(first+k)*dt:.2f}秒", fill=SUB, font=font(10), anchor="ma")


def mend(fit, v, fps, path):
    """無理のある瞬間の姿勢（灰＝元、青＝直した後）と、筋・床の割合、腰と上体を動かした量。"""
    from . import mend as tool
    m, dt, r, s = fit.m, 1/fps, v.r, tool.Shot(fit, v.D0, v.P0, v.touch, 1/fps, clock=v.clock)
    lo, hi = s.reach(0, s.F)
    old, new = s.solve(v.D0[:, lo:hi], v.P0[:, lo:hi]), s.solve(r.D[:, lo:hi], r.P[:, lo:hi])
    times = []
    for g in r.before["notices"]:
        if all(abs(g["worst"]-k) > 2 for k, _ in times):
            times.append((g["worst"], f"{g['where']} {g['kind']} {g['value']:.2f}"))
    times = sorted(times[:4])
    W, H = 1500, 330
    im, d = _canvas(W, 66+H+3*170+30)
    left = len(r.after["notices"])
    e = tool.amount(r.edit)
    d.text((14*SS, 10*SS), f"カット{v.index+1}の直し　注意 {len(r.before['notices'])}件 → {left}件", fill=INK, font=font(18))
    d.text((14*SS, 40*SS), f"腰を動かした量 最大{e['move_cm']:.1f}cm　上体の傾き 最大{e['tilt_deg']:.1f}度　灰＝元、青＝直した後。赤い帯が注意の区間（0.05秒より短い山は注意に数えない）　制作上の推定値", fill=SUB, font=font(13))
    w = min((W-20)//max(len(times), 1), 480)
    tall = fit.body.sh.top*fit.k
    for n, (k, text) in enumerate(times):
        x0 = 10+n*w
        for half, name in enumerate(("横（進む向きが右）", "前")):
            a = x0+half*(w-8)//2
            O = old[0]["O"][0, k]
            f = Frame(im, (a, 66, a+(w-8)//2, 66+H-8), name, O*[1, 1, 0]+[0, 0, tall*.52+max(0, O[2]-tall*.62)], (H-56)/(tall*1.28))
            f.line([f.c*[1, 1, 0]-f.u*3, f.c*[1, 1, 0]+f.u*3], "#b8b8b8", 1.5)
            for st, color, wide in ((old[0], "#9aa0a8", 5), (new[0], SIDE["L"], 2)):
                tip = st["O"][:, k]+np.einsum("sij,sj->si", st["R"][:, k], m.tip)
                for j in range(len(m.names)):
                    f.line([st["O"][j, k], tip[j]], color, wide)
                    if m.names[j].startswith(("Shoulder", "UpperLeg")):
                        f.line([st["O"][m.p[j], k], st["O"][j, k]], color, wide*.6)
            f.done("")
        d.text(((x0+6)*SS, 70*SS), f"{(v.a+k)*dt:.2f}秒（{v.a+k}コマ）", fill=INK, font=font(12))
        d.text(((x0+6)*SS, (66+H-28)*SS), text, fill=INK, font=font(11))
    marks = [(g["first"], g["last"]) for g in r.before["notices"]]
    weight = m.total*G
    half = fit.body.sh.top*fit.k/2
    y = 66+H+34
    top = int(np.argmax(old[2]["held"][:, 2:-2].max(1)))
    box = lambda n: (60, y+n*170, W-46, y+n*170+112)
    _lines(d, box(0), [("元", old[2]["held"][top], "#9aa0a8"), ("直した後", new[2]["held"][top], SIDE["L"])], 1, f"{m.muscles[top]['id']}（元で最も強い筋）　上限に対する割合", "", s.F, dt, v.a, marks)
    gap = [np.hypot(q[1]["short_N"], q[1]["short_Nm"]/half)/weight for q in (old, new)]
    for g in gap:
        g[[0, 1, -1, -2]] = 0
    _lines(d, box(1), [("元", gap[0], "#9aa0a8"), ("直した後", gap[1], SIDE["L"])], .1, "床が受け持てない力　体重に対する割合", "", s.F, dt, v.a, marks)
    move = r.edit["move"][np.clip(np.rint(s.x).astype(int), 0, s.F-1)]*100
    _lines(d, box(2), [("前後 cm", move[:, 0], SIDE["L"]), ("左右 cm", move[:, 1], SIDE["R"]), ("上下 cm", move[:, 2], EDGE)], None, "腰を動かした量", "", s.F, dt, v.a, marks)
    _save(im, path)


def flap(v, path, shots=6):
    """羽ばたきの1周期。横と前から見た翼と空気の力、下に揚力の時系列。"""
    m, st, F = v.m, v.st, v.F
    W, H1, H2 = 262, 230, 150
    im, d = _canvas(W*shots+20, 70+2*H1+H2+70)
    rep = v.report()
    d.text((14*SS, 10*SS), f"{m.name}　羽ばたきの1周期（{v.g['period']:g}秒・進む速さ 毎秒{v.g.get('speed', 0):g}m）", fill=INK, font=font(18))
    d.text((14*SS, 40*SS), f"平均の揚力は体重の {rep['lift_share']*100:.0f}%　翼の面積 {rep['area_m2']:.3f}m²　準定常の翼素の計算（制作上の推定値）", fill=SUB, font=font(13))
    tip = st["O"]+np.einsum("sfij,sj->sfi", st["R"], m.tip)
    p = np.concatenate([st["O"].reshape(-1, 3), tip.reshape(-1, 3), v.p.reshape(-1, 3)])
    c, size = (p.min(0)+p.max(0))/2, p.max(0)-p.min(0)
    k = [min((W-30)/size[i], (H1-50)/size[2])*.8 for i in (0, 1)]
    big = np.linalg.norm(v.air, axis=-1).max()
    w = v.wings
    for n in range(shots):
        f = round(n*F/shots)
        for row, (view, scale) in enumerate((("横（進む向きが右）", k[0]), ("前", k[1]))):
            fr = Frame(im, (10+n*W, 66+row*H1, 10+n*W+W-8, 66+row*H1+H1-8), view, c, scale)
            for j in range(len(m.names)):
                fr.line([st["O"][j, f], tip[j, f]], INK, 3)
            for j in range(len(w)):
                R, a = st["R"][w.seg[j], f], v.p[j, f]
                half = w.area[j]**.5
                fr.line([a+R@w.front[j]*half*.25, a-R@w.front[j]*half*.75], EDGE, 2)
                fr.line([a, a+v.air[j, f]/big*.35*size.max()], SIDE["L"], 1.5)
            fr.done(f"{f/F*100:.0f}%")
    top, left, right = 66+2*H1+16, 70, W*shots-20
    lift = v.air.sum(0)[:, 2]/(m.total*G)
    lo, hi = min(0, lift.min()), max(1.2, lift.max())
    y = lambda a: (top+(H2-30)*(hi-a)/(hi-lo))*SS
    x = lambda f: (left+(right-left)*f/F)*SS
    for g in (0., 1.):
        d.line([left*SS, y(g), right*SS, y(g)], fill="#b8b8b8" if g else GRID, width=SS)
        d.text(((left-8)*SS, y(g)), f"{g*100:.0f}%", fill=SUB, font=font(11), anchor="rm")
    d.line([(x(f), y(a)) for f, a in enumerate(np.r_[lift, lift[0]])], fill=SIDE["L"], width=2*SS)
    d.text((14*SS, (top+H2-6)*SS), "揚力（体重に対する割合）。青い矢印は、翼の帯ごとに空気から受ける力。横軸は1周期 0〜100%", fill=SUB, font=font(12))
    _save(im, path)
