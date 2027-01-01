# Copyright (c) 2026 Lida
"""弧と粒の材質。模様を流し、削りながら消し、光を足し算で重ねる。
material を書かない層はここを通らない。式は engine/vfx.hlsl の skin と同じ。"""
import re
from functools import lru_cache
import numpy as np
from . import maps
from .sim import arc_shape, orientation, origin, sample, trim

# 名前: (範囲, 既定)。[u,v] は流れの向き・幅の向き
PAIR = dict(tile=((-64, 64), [1., 1.]), scroll=((-64, 64), [0., 0.]),
            detail_tile=((-64, 64), [1., 1.]), detail_scroll=((-64, 64), [0., 0.]))
ONE = dict(mix=((0, 1), 0.), warp=((0, 2), 0.), soft=((.005, 1), .25), edge=((.001, 1), .2),
           edge_gain=((0, 30), 0.), inner=((.1, 8), 1.4), night=((0, 1), 1.), core=((-1, 1), .45), core_width=((.01, 1), .12),
           core_gain=((0, 30), 0.), tail=((0, 3), 0.), thin=((0, 1), 0.), turn=((-3600, 3600), 0.),
           rough=((0, 1), .45), aspect=((.05, 20), 1.), align=((0, 1), 0),
           flip=((-3600, 3600), 0.), pivot=((-1, 1), 0.))
TIMED = dict(erode=((-.5, 2), 0.), gain=((0, 40), 1.), spread=((0, 1.2), 1.))       # 数か [[秒,値],…]
LIFE = dict(size=((0, 20), [[0, 1], [1, 1]]), fade=((0, 1), [[0, 1], [.7, 1], [1, 0]]),
            wear=((-1, 2), [[0, 0], [1, 0]]))                  # 粒の一生を0〜1とした [[割合,値],…]
SHEETS = maps.SHEETS                                          # 流体から焼いた連番。日光と自分の火に照らされる煙と炎
SPRITES = ("puff", "shard", "glow", "flare", "burst", "flame", "petal", "leaf", "crystal", "needle", "star", "bubble", "flake", *SHEETS)
SURFACES = ("ice", "wet", "burn")                              # VX35 地面そのものを変える質感
BANDS = ("streak", "cloud", "wisp", "crack", "rune", "silk")


def check(m, kind, path):
    from . import number, check_curve
    if kind not in ("arc", "particles", "stroke"):
        raise ValueError(f"{path} は arc・stroke・particles に指定できます")
    known = {"map", "detail", "blend", "edge_color", "taper", "scatter", "play", "surface"} | PAIR.keys() | ONE.keys() | TIMED.keys() | LIFE.keys()
    if not isinstance(m, dict) or set(m)-known:
        raise ValueError(f"{path} 項目を確認してください {set(m)-known if isinstance(m, dict) else m}")
    if "surface" in m and not (kind == "arc" and m["surface"] in SURFACES and m.get("blend") == "over"):
        raise ValueError(f"{path}.surface は {' / '.join(SURFACES)}。床の弧（arc）で、blend は over にしてください")
    if "spread" in m and kind != "arc":
        raise ValueError(f"{path}.spread（中心から広がる）は弧で使えます")
    names = SPRITES if kind == "particles" else BANDS
    if m.get("map") not in names:
        raise ValueError(f"{path}.map は {' / '.join(names)}")
    if m.get("detail", "cloud") not in maps.NAMES:
        raise ValueError(f"{path}.detail は {' / '.join(maps.NAMES)}")
    if m.get("blend", "add") not in ("add", "over"):
        raise ValueError(f"{path}.blend は add（光を足す）/ over（上に重ねる）")
    if not re.fullmatch("#[0-9a-fA-F]{6}", str(m.get("edge_color", "#ffffff"))):
        raise ValueError(f"{path}.edge_color は #RRGGBB")
    for key, ((lo, hi), _) in PAIR.items():
        if key in m and not (isinstance(m[key], list) and len(m[key]) == 2 and all(number(x, lo, hi) for x in m[key])):
            raise ValueError(f"{path}.{key} は [流れの向き, 幅の向き]、範囲 {lo}〜{hi}")
    for key, (limit, _) in ONE.items():
        if key in m and not number(m[key], *limit):
            raise ValueError(f"{path}.{key} 範囲 {limit}")
    if "taper" in m and not (isinstance(m["taper"], list) and len(m["taper"]) == 2 and all(number(x, 0, 8) for x in m["taper"])):
        raise ValueError(f"{path}.taper は [尾の細り, 先の細り]、0〜8")
    if "play" in m and not (m["map"] in SHEETS and isinstance(m["play"], list) and len(m["play"]) == 2 and all(number(x, 0, 1) for x in m["play"])):
        raise ValueError(f"{path}.play は連番（{' / '.join(SHEETS)}）のどこからどこまでを使うか [始まり,終わり]、0〜1")
    if m["map"] in SHEETS and m.get("blend") != "over":
        raise ValueError(f"{path}.map が {m['map']} のときは blend を over にしてください（煙は後ろを隠し、火は自分で光ります）")
    if "scatter" in m and not (kind == "particles" and isinstance(m["scatter"], list) and len(m["scatter"]) == 3 and all(number(x, 0, 100) for x in m["scatter"])):
        raise ValueError(f"{path}.scatter は粒を置く範囲 [x,y,z] m")
    for key, (limit, _) in TIMED.items():
        if key in m and not isinstance(m[key], (int, float)):
            check_curve(m[key], limit, f"{path}.{key}")
        elif key in m and not number(m[key], *limit):
            raise ValueError(f"{path}.{key} 範囲 {limit}")
    for key, (limit, _) in LIFE.items():
        if key in m:
            check_curve(m[key], limit, f"{path}.{key}")
            if m[key][-1][0] > 1:
                raise ValueError(f"{path}.{key} の時刻は粒の一生の割合 0〜1")


def value(m, key):
    return m.get(key, (PAIR | ONE | TIMED | LIFE)[key][1])


def timed(m, key, t):
    v = value(m, key)
    return sample(v, t) if isinstance(v, list) else float(v)


def pack(q, t):
    """描画へ渡す8組。t は層が始まってからの秒"""
    from ..core.geom import lin
    m = q["material"]
    s = np.zeros((8, 4), np.float32)
    ratio = 1.
    if q["type"] == "arc" and "draw_in" in q:             # 伸びる途中も、模様は面に貼り付いたまま
        ratio = 1-(1-min(1., t/q["draw_in"]))**2
    one = lambda k: value(m, k)
    flow = m["map"] in SHEETS
    s[0] = float(m["map"] in maps.REAL)*dict(splash=2, plume=3).get(m["map"], 1)-(m["map"] in maps.FLOW)*(1-one("night")) if flow else maps.NAMES.index(m["map"]), maps.NAMES.index(m.get("detail", "cloud")), one("mix"), one("warp")      # 連番の1つ目は、写実の物の印
    for row, a, b in ((1, "tile", "scroll"), (2, "detail_tile", "detail_scroll")):
        tile, move = value(m, a), value(m, b)
        s[row] = tile[0]*ratio, tile[1], (move[0]*t) % 1, (move[1]*t) % 1
    s[3] = timed(m, "erode", t), one("soft"), one("edge"), one("edge_gain")
    s[4] = one("inner"), one("core"), one("core_width"), one("core_gain")
    s[5] = one("tail"), timed(m, "gain", t), m.get("blend", "add") == "add", SURFACES.index(m["surface"])+1+.99*min(one("rough"), .999) if "surface" in m else 0
    s[7, 0] = q["type"] == "stroke"
    s[7, 1] = q["type"] == "arc" and abs(q.get("sweep", 360)) == 360      # 閉じた輪。始まりと終わりで明るさを変えない
    s[7, 2] = m["map"] == "crack"                             # 床の割れ目は、縁に明るい芯を作らない
    s[6, :3] = lin(m.get("edge_color", q["colors"][-1]))
    if "spread" in m:                                         # 中心から広がった割合。0 は使わない印
        s[6, 3] = 1+timed(m, "spread", t)
    if flow:                                                  # 連番の番号＋1、使う範囲、煙の濃さ
        s[7, 3] = len(maps.NAMES)+maps.first(m["map"])+1
        s[1, :2] = m.get("play", [0, 1])
        s[4, 0], s[4, 1] = m.get("inner", 1.), m.get("core", 0.)      # 煙の濃さ、縁のぼかし
        s[6, :3] = lin(m.get("edge_color", "#8a8580"))
    return s


def deep(colors):
    """線形の色の並び → 同じ色みの濃い並び。いちばん鮮やかな色を、白い芯の後ろにも使う"""
    c = np.asarray(colors, float)
    top = c.max(1, keepdims=True)
    vivid = np.argmax((top[:, 0]-c.min(1))*np.sqrt(top[:, 0]))
    hue = c/np.maximum(top, 1e-6)
    hue = hue*.45+hue[vivid]*.55
    hue = np.clip(hue-(hue.min(1, keepdims=True))*.55, 0, 1)         # 白みを抜く
    return hue/np.maximum(hue.max(1, keepdims=True), 1e-6)*np.linspace(.30, .62, len(c))[:, None]


def cover(amount, name):
    """敷く色の濃さ。昼の景色（0.6）でほぼ上限になる。にじみだけの光は、濃くすると汚れに見える"""
    return min(1, amount*1.6)*(.18 if name == "glow" else .85)


def dim(amount):
    """足す光の残し方。白に近い背景（0.6より上）では、足した光が敷いた色まで白へ戻すので弱める"""
    return 1-.68*min(1, max(0, (amount-.6)/.4))


def under(q, amount):
    """behind と同じ物を、透過シート用に層の設計で返す"""
    from ..core.geom import lin
    m = q.get("material")
    if not m or m.get("blend", "add") != "add" or amount <= 0:
        return None
    rgb = np.rint(np.clip(deep([lin(c) for c in q["colors"]]), 0, 1)**(1/2.2)*255).astype(int)
    return dict(q, colors=["#%02x%02x%02x" % tuple(c) for c in rgb], glow=0,
                opacity=min(1, q.get("opacity", 1))*cover(amount, m["map"]),
                material=dict(m, blend="over", gain=1, edge_gain=0, core_gain=0))


def behind(params, amount):
    """VX27 明るい背景用。光の後ろへ敷く、同じ形・同じ模様の濃い色。光を足す層でなければ None"""
    if len(params) != 24 or not params[21, 2] or amount <= 0:
        return None
    p = params.copy()
    n = int(p[1, 0])
    p[4:4+n, :3] = deep(p[4:4+n, :3])
    p[1, 1] = min(1, p[1, 1])*cover(amount, maps.NAMES[int(p[16, 0])])
    p[3, 3] = 0                                                      # 奥行きの並べ替えに入れず、いちばん先に描く
    p[19, 3], p[20, 3], p[21, 1], p[21, 2] = 0, 0, 1, 0
    return p


def brightness(sky):
    """空の色から、背景の明るさ 0（夜）〜0.6（昼）。真っ白な壁などは 1 を直接書く"""
    from ..core.geom import lin
    if not sky:
        return 0.
    v = [float(np.dot(lin(sky[k]), [.2126, .7152, .0722]))**(1/2.2) for k in ("top", "horizon") if k in sky]
    x = np.clip((np.mean(v)-.35)/.35, 0, 1) if v else 0.
    return float(.6*x*x*(3-2*x))


def ribbon(q, t):
    """弧の帯。各点の 向き・半径・内側の幅・外側の幅・尾からの割合。太さは削れて消えるまで保つ"""
    axis, radius, _, _ = arc_shape(q, t)
    m, u = q["material"], t/q.get("life", 1)
    # 細くなる両端ほど細かく割る。等間隔だと、とがった先で模様が階段状にずれる
    n = len(axis)-1
    x = (1-np.cos(np.linspace(0, np.pi, n+1)))/2*n
    axis = np.stack([np.interp(x, np.arange(n+1), c) for c in axis.T], 1)
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    radius = np.interp(x, np.arange(n+1), radius)
    lo, hi = trim(q, t)
    phi = lo+(hi-lo)*x/n
    a, b = m.get("taper", [.9, .55])
    shape = phi**a*(1-phi)**b
    width = q.get("width", .055)*(1-value(m, "thin")*u*u)*shape/((a/(a+b))**a*(b/(a+b))**b if a+b else 1.)
    if "draw_in" in q:                                    # 振り始めの短い帯を、扇のように太らせない
        width = width*min(1., .15+1.2*(1-(1-min(1., t/q["draw_in"]))**2))
    return axis, radius, width, .38*width, phi, min(1., (1-u)*8)


def life(m, key, age):
    x, y = zip(*value(m, key))
    return np.interp(age, x, y)


def angles(m, ids, seconds):
    """粒ごとの回転（ラジアン）。番号から決めるので、巻き戻しても同じ"""
    r = (np.asarray(ids)*.6180339887+.137) % 1
    if value(m, "align"):
        return np.zeros(len(ids))
    if m["map"] in SHEETS:                                    # 上下のある絵。少し傾けるだけにする
        return np.radians(dict(fire=10, blaze=3, fireball=7, plume=3, splash=5).get(m["map"], 34))*(2*r-1)+np.radians(value(m, "turn"))*seconds*(r*1.6-.8)
    return 2*np.pi*r+np.radians(value(m, "turn"))*seconds*(r*1.6-.8)


def ages(m, ids, u):
    """連番の粒へ渡す一生の割合。1を足して、半分の粒は負にして左右を裏返す"""
    side = np.where((np.asarray(ids)*.7548776662+.4) % 1 < .5, -1, 1)
    return side*(1+u) if m["map"] in SHEETS else 0.


def offset(m, ids):
    """粒ごとに置く場所をずらす。番号から決めるので、数を増やしても前の粒は動かない"""
    if "scatter" not in m:
        return 0.
    k = np.asarray(ids)[:, None]*[.7548776662, .5698402910, .8191725134]+[.31, .62, .17]
    return ((k % 1)*2-1)*m["scatter"]


def flat(m, ids, seconds):
    """ひらひら裏返る粒の、見かけの幅。0.12〜1"""
    f = value(m, "flip")
    if not f:
        return np.ones(len(ids))
    r = (np.asarray(ids)*.4142135624+.29) % 1
    return np.maximum(np.abs(np.cos(2*np.pi*r+np.radians(f)*seconds*(.6+.8*r))), .12)


# ---- 透過シート用の計算。hlsl の skin と同じ式
@lru_cache(None)
def _channel(name, channel):
    """1つの模様の1枚を、0〜1の小数で"""
    a = maps.build()[maps.NAMES.index(name), ..., channel].astype(np.float32)/255
    a.flags.writeable = False
    return a


def look(name, u, v, channel=0):
    """つながる模様を双線形で読む"""
    a = _channel(name, channel)
    n = maps.SIZE
    x, y = u*n-.5, v*n-.5
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    x, y = x-i, y-j
    i, j, k, l = i % n, j % n, (i+1) % n, (j+1) % n
    return (a[j, i]*(1-x)+a[j, k]*x)*(1-y)+(a[l, i]*(1-x)+a[l, k]*x)*y


@lru_cache(None)
def _wide():
    """連番の濃さを、16画素ずつまとめた物"""
    return maps.sheets()[..., 0].reshape(-1, 32, 16, 32, 16).mean((2, 4))/255


def coarse(page, x, y):
    i, j = np.clip(x/16-.5, 0, 30.999), np.clip(y/16-.5, 0, 30.999)
    a, c = i.astype(int), j.astype(int)
    i, j, z = i-a, j-c, _wide()[page]
    return (z[c, a]*(1-i)+z[c, a+1]*i)*(1-j)+(z[c+1, a]*(1-i)+z[c+1, a+1]*i)*j


def sheet(q, s, u, v, age, wear, side=(.55, .62, .56), fade=1.):
    """連番の粒（透過シート用）。side は太陽の向き（右、上、手前）。hlsl の flowing と同じ式で、空の色は決まった値"""
    from ..core.geom import lin
    m = q["material"]
    b = look(m.get("detail", "cloud"), u*s[2, 0]+s[2, 2], v*s[2, 1]+s[2, 3])
    hd = s[0, 0] > 0                                          # 写実の連番は 2×2 コマが12枚、ほかは 3×3 コマが4枚
    side_n, cell, pages, last = (2, 256, 12, 46.999) if hd else (3, 170, 4, 34.999)
    x, y = (np.clip(np.clip(z+s[0, 3]*(b-.5), 0, 1), .012, .988)*cell for z in (u, v))
    flip = age < 0
    age = np.clip(abs(age)-1, 0, 1)
    if flip:
        x = cell-x
    f = np.clip(s[1, 0]+(s[1, 1]-s[1, 0])*age, 0, 1)*last
    book, first = maps.sheets(), int(s[7, 3])-1-len(maps.NAMES)
    def read(page, px, py):
        i, j = np.clip(px-.5, 0, 510), np.clip(py-.5, 0, 510)
        a, c = i.astype(int), j.astype(int)
        i, j = (i-a)[:, None], (j-c)[:, None]
        z = book[page].astype(np.float32)/255
        return (z[c, a]*(1-i)+z[c, a+1]*i)*(1-j)+(z[c+1, a]*(1-i)+z[c+1, a+1]*i)*j
    w = wide = 0
    for i, k in ((0, 1-f % 1), (1, f % 1)):
        n = int(f)+i
        page, j = divmod(n, side_n**2)
        px, py = x+j % side_n*cell, y+j//side_n*cell
        z = read(first+page, px, py)
        wide = wide+k*coarse(first+page, px, py)
        w = w+k*np.concatenate([z, z[:, :1]*read(first+pages+page, px, py), z[:, :1]*read(first+2*pages+page, px, py)], 1)
    alpha, heat = w[:, 0], w[:, 1]
    L = w[:, 2:]/np.maximum(alpha, 1e-3)[:, None]
    cut = s[3, 0]+wear
    hole = step(cut, cut+s[3, 1], alpha*(1+s[0, 2]*(.35+1.3*b-1))+(cut <= 0))
    if s[4, 1] > 0:                                           # 縁のぼかし
        alpha = alpha*(1+s[4, 1]*(step(.22, .85, wide)-1))
    alpha, heat = alpha*hole, heat*hole*(1+s[0, 2]*(.55+.9*b-1))*(fade if hd else 1)
    mean = L.mean(1)
    l = np.array(side)*[-1 if flip else 1, 1, 1]
    lit = l[0]**2*L[:, 0 if l[0] > 0 else 1]+l[1]**2*L[:, 2 if l[1] > 0 else 3]+l[2]**2*(.55+.45*mean if l[2] > 0 else .3*(1-alpha)+.1)
    c = np.array([lin(z) for z in q["colors"]])
    k = np.clip(heat*(1 if hd else 1.15), 0, 1)*(len(c)-1)
    ramp = np.stack([np.interp(k, np.arange(len(c)), z) for z in c.T], -1)
    if s[0, 0] == 3:                                          # 写実の煙
        lit = 1.75*np.maximum(lit, 0)**1.2/1.5
    glowing = max(0, 1-1.35*(s[1, 0]+(s[1, 1]-s[1, 0])*age))**2
    smoke = s[6, :3]*((1.5*lit+.8*(.30+.35*L[:, 2]+.20*L[:, 3])*.6+.05)[:, None]+c[-1]*(s[3, 3]*glowing*(.35*L[:, 3]+.65*mean))[:, None])
    fire = ramp*(5.2*heat**1.65*s[5, 1] if hd else heat*s[5, 1]*(.35+1.9*heat*heat))[:, None]
    if s[0, 0] == 2:                                          # 水
        foam, sky = np.clip(heat/max(fade, 1e-4), 0, 1), .8*(.30+.35*L[:, 2]+.20*L[:, 3])
        gleam = np.clip((lit-.58)/.34, 0, 1)**2*s[5, 1]
        clear = s[6, :3]*(sky*(.55+.35*L[:, 2])+.45*lit)[:, None]
        white = .93*(1.25*lit+sky*(.42+.45*L[:, 2]))[:, None]
        t = (.25+.75*foam)[:, None]
        return clear*(1-t)+white*t+.9*gleam[:, None], np.clip(alpha*s[4, 0]*(.34+.66*foam)+.35*alpha*gleam, 0, 1)*fade
    if hd:
        fire = film(fire)
    body = np.clip(alpha*s[4, 0], 0, 1)
    if hd:                                                    # 濃さに fade まで入れて返す
        body = body*fade
        cover = np.maximum(np.maximum(body, .95*step(.03, .30, heat)), .05*np.clip(heat*25, 0, 1))
        return smoke*np.clip(body/np.maximum(cover, 1e-4), 0, 1)[:, None]+fire/np.maximum(cover, .05)[:, None], cover
    cover = np.maximum(body, np.maximum(.04*np.clip(heat*20, 0, 1), .72*step(.12, .75, heat)))
    return smoke*np.clip(body/np.maximum(cover, 1e-4), 0, 1)[:, None]+fire/np.maximum(cover, .04)[:, None], cover


def film(x):
    """明るい所をなだらかに丸める。温度の色が、白く飛ぶ前に橙・黄と見える"""
    x = .8*x
    return .96*x*(2.51*x+.03)/(x*(2.43*x+.59)+.14)


def step(lo, hi, x):
    k = np.clip((x-lo)/np.maximum(hi-lo, 1e-6), 0, 1)
    return k*k*(3-2*k)


def shade(q, s, along, v, kind, uv=None, wear=0.):
    """kind は band（弧）/ line（尾）/ sprite（粒）。返すのは 線形の色 h×3、不透明度 h"""
    from ..core.geom import lin
    m = q["material"]
    woven = kind == "line" and s[7, 0] > 0                  # 模様を流す線
    if uv is None:
        uv = along, v*.5+.5
    if kind == "sprite":
        body, core = np.ones_like(v), np.zeros_like(v)
    elif kind == "line":
        body, core = np.clip(1-v*v, 0, 1)**(s[4, 0] if woven else 2), np.exp(-(v/(s[4, 2] if woven else .35))**2)
    else:
        body = step(-1, s[4, 1], v)**s[4, 0]*(1-step(s[4, 1], min(1, s[4, 1]+.42), v))
        core = np.exp(-((v-s[4, 1])/s[4, 2])**2)*(1-s[7, 2])
    b = look(m.get("detail", "cloud"), uv[0]*s[2, 0]+s[2, 2], uv[1]*s[2, 1]+s[2, 3])
    lit = 1.
    if kind == "line" and not woven:
        n = np.ones_like(v)
    elif kind == "sprite":
        w = s[0, 3]*(b-.5)
        x, y = np.clip(uv[0]+w, .002, .998), np.clip(uv[1]+w, .002, .998)
        n, lit = look(m["map"], x, y), look(m["map"], x, y, 1)
        n = n*(1-s[0, 2]+s[0, 2]*b)
    else:
        a = look(m["map"], uv[0]*s[1, 0]+s[1, 2], uv[1]*s[1, 1]+s[1, 3]+s[0, 3]*(b-.5))
        n = a+(b-a)*s[0, 2]
    trail = np.sqrt(np.clip(along, 0, 1)) if kind == "band" and not s[7, 1] else 1.
    band = kind == "band" or woven
    cut = s[3, 0]+wear+s[5, 0]*(1-along)**2-.22*core if band else s[3, 0]+wear
    f = step(cut, cut+s[3, 1], n)
    rim = f*(1-step(cut+.5*s[3, 1], cut+.5*s[3, 1]+s[3, 2], n))*np.clip(8*cut, 0, 1)
    c = np.array([lin(x) for x in q["colors"]])
    def ramp(k):
        k = np.clip(k, 0, 1)*(len(c)-1)
        return np.stack([np.interp(k, np.arange(len(c)), x) for x in c.T], -1)
    if s[5, 2] > 0:
        power = np.clip(body*(.30+.95*n), 0, 1) if kind != "sprite" else n
        hot = core*trail*(s[4, 3] if band else 1)
        k = power*(.72 if band else 1)+(.55*core*trail if band else 0)
        rgb = ramp(k)*((power+hot)*f)[..., None]+s[6, :3]*(rim*body*s[3, 3])[..., None]
        return rgb*s[5, 1], np.ones_like(v)
    k = lit if kind == "sprite" else n
    rgb = ramp(k)+s[6, :3]*(rim*body*s[3, 3])[..., None]
    return rgb, np.clip(body*f*np.clip(n*1.6, 0, 1)*s[5, 1], 0, 1)
