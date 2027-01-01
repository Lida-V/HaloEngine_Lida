# Copyright (c) 2026 Lida
"""VX30 仕上げ。題材を1つ渡すと、予兆・主役・当たり・余韻・空気・土台までそろった効果を返す。

  make("水晶", grade="必殺技", color="橙", nature="溶岩") → 役割（role）の付いた層の並び

採用した21作の作り方を決まりにした物。
  ・主役は大小3段の大きさで作り、始まりを少しずつずらす
  ・当たりは、主色の細い針・差し色の針・少数の太い針・一瞬の閃光・広がる輪を同時に出す
  ・主色の暗い側は隣の色相へずらし、対になる差し色を1つだけ使う
  ・当たりの後も、破片・粒・床の跡・空気が別々の速さで残る
層は普通の層なので、後から部品（stack.py）で直せる。"""
import colorsys
import math
from contextlib import contextmanager
import numpy as np
from .recipes import r4, tone, dot, arc, line, _hex

GRADES = {"控えめ": 1, "標準": 2, "必殺技": 3}
ROLES = ("土台", "空気", "予兆", "主役", "当たり", "余韻")
# 性質：色、差し色、舞い上がる物の色、飛び散る物、床の跡、残る粒
NATURE = {
    "氷": ("#3f9df0", "#9a6bff", "#8fb6dc", "ice", "crack", "star"), "炎": ("#ff6a12", "#ffd23a", "#4a3f45", "ember", "scorch", "ember"),
    "溶岩": ("#ff5a10", "#ffc030", "#3c3036", "rock", "crack", "ember"), "雷": ("#6a5cff", "#58e0ff", "#6a6c9a", "spark", "crack", "crawl"),
    "水": ("#1f8ff0", "#6ff0e0", "#b9dcf2", "drop", "ripple", "drop"), "風": ("#35d0a0", "#c8ff7a", "#c9d6cf", "leaf", "ripple", "leaf"),
    "光": ("#ffc23a", "#ff8fb0", "#efe2c4", "spark", "rune", "star"), "闇": ("#7a35e8", "#ff3a7a", "#241a38", "shard", "scorch", "wisp"),
    "毒": ("#58c832", "#c05cff", "#4f6a3c", "drop", "ripple", "bubble"), "土": ("#b8793a", "#ffc868", "#a48a6c", "rock", "crack", "dust"),
    "花": ("#ff7fb4", "#ffd98a", "#f3d8e4", "petal", "ripple", "petal"), "血": ("#d81c34", "#ff8a5c", "#3a1620", "drop", "scorch", "wisp"),
    "魔力": ("#4f7bff", "#ff7ad8", "#8a90c4", "shard", "rune", "star")}


def _hls(c):
    return colorsys.rgb_to_hls(*(int(c[i:i+2], 16)/255 for i in (1, 3, 5)))


def rich(color, solid=False):
    """1色 → 暗・主・明・淡・白の5色。暗い側は隣の色相へ寄せて、のっぺりさせない"""
    h, l, s = _hls(tone(color))
    if s < .12 or l > .93 or l < .1:                       # 白・灰・黒
        base = min(max(l, .18), .8)
        return [_hex([base*k*a for a in (.86, .9, 1.)]) for k in (.22, .55, .9)]+["#eef2fb", "#ffffff"]
    s = min(1, s*1.25)
    turn = -.045 if h < .19 or h > .93 else .07 if h < .45 else .05 if h < .68 else -.06
    if h < .15 or h > .97:
        g = h if h < .5 else h-1                           # 赤〜黄。明るい側は黄へ寄せて、桃色に濁らせない
        rows = ((g-.03, .13, .95), (g-.008, .38, 1), (g+.02, .54, 1), (g+.055, .74, 1), (g+.08, .95, 1)) if not solid else \
               ((g-.03, .11, .85), (g-.01, .30, .95), (g+.012, .48, .95), (g+.045, .68, .95), (g+.07, .92, 1))
        return [_hex(colorsys.hls_to_rgb(a % 1, b, s*k)) for a, b, k in rows]
    rows = ((h+turn, .13, .85), (h+turn*.35, .36, 1), (h, .58, 1), (h-turn*.3, .82, 1), (h, .97, 1)) if not solid else \
           ((h+turn, .15, .7), (h+turn*.4, .32, .85), (h, .52, .85), (h-turn*.2, .76, .9), (h, .95, 1))
    return [_hex(colorsys.hls_to_rgb(a % 1, b, s*k)) for a, b, k in rows]


LOOKS = ("トゥーン", "ゲーム", "リアル")                               # 描く素材と重ね方。トゥーンが既定
GAMES = LOOKS[1:]                                         # 連番の煙と炎で描く質感
_look = [None]


@contextmanager
def looking(look=None):
    """この中で作る層の質感を決める"""
    if look is not None and look not in LOOKS:
        raise ValueError(f"質感は {' / '.join(LOOKS)}、指定 {look!r}")
    old, _look[0] = _look[0], look or _look[0]
    try:
        yield
    finally:
        _look[0] = old


def kit(*a):
    """いまの質感の部品一式"""
    if _look[0] == "リアル":
        from .real import Real
        return Real(*a)
    if _look[0] == "ゲーム":
        from .game import Game
        return Game(*a)
    return Kit(*a)


def maker(title):
    """題材の作り方。ゲームの質感に専用の作りがあれば、そちら"""
    if _look[0] == "リアル":
        from .real import MAKE as TRUE, WET
        if title in TRUE or title in WET:
            return lambda k, t: (WET[title] if title in WET and k.nature == "水" else TRUE.get(title) or game_maker(title))(k, t)
    return game_maker(title) if _look[0] in GAMES else HERO[title]["make"]


def game_maker(title):
    from .game import MAKE
    return MAKE.get(title) or HERO[title]["make"]


SHADES = ("黒", "濃い色", "なし")                          # 光の後ろに敷く影。黒は、闇の性質だけの既定
_asked = [None]                                           # いま作っている物の「影」の指定。None なら性質で決める


@contextmanager
def shading(shade=None):
    """この中で作る層の影を決める"""
    if shade is not None and shade not in SHADES:
        raise ValueError(f"影は {' / '.join(SHADES)}、指定 {shade!r}")
    old, _asked[0] = _asked[0], shade
    try:
        yield
    finally:
        _asked[0] = old


def black(color=None, nature=None):
    """影を黒にするか。指定が無ければ、闇の性質か、主色そのものが黒のとき"""
    if _asked[0]:
        return _asked[0] == "黒"
    _, l, s = _hls(tone(color)) if color else (0, 1, 1)
    return nature == "闇" or l < .25 and s < .3


def under(color, nature=None):
    """光の後ろに敷く、不透明な影の4色。形をはっきり見せるための物で、黒でなくてよい。主色の濃く鮮やかな面にする"""
    if black(color, nature):
        return [_mix("#050409", tone(color), v) for v in (.02, .05, .09, .15)]
    h, l, s = _hls(tone(color))
    if s < .12 or l > .9:                                  # 白・灰
        return ["#3f4a66", "#56627f", "#707d9b", "#8f9bb8"]
    if h > .97 or h < .2:                                  # 赤〜黄。暗くすると茶に濁るので、赤みへ寄せて明るめに
        g = h if h < .5 else h-1
        rows = ((g-.06, .22), (g-.05, .30), (g-.035, .38), (g-.015, .46)) if nature in ("炎", "溶岩") else ((g-.035, .30), (g-.025, .37), (g-.015, .44), (g-.005, .52))
    else:
        turn = .06 if h < .68 else -.05
        rows = ((h+turn, .22), (h+turn*.7, .28), (h+turn*.4, .35), (h, .43))
    k = .14 if nature in ("光", "花") else 0               # 明るい性質は、影も明るく
    return [_hex(colorsys.hls_to_rgb(a % 1, b+k, min(1, max(.8, s*1.15)))) for a, b in rows]


def smoke(color, nature=None):
    """煙と煤の4色。黒を選んだときだけ墨、火の煙は茶色がかった灰色、ほかは主色を映した灰色"""
    if black(color, nature):
        return under(color, nature)
    fire = nature in ("炎", "溶岩")
    return [_mix(g, tone(color), .10 if fire else .4) for g in (("#40353a", "#5a4c50", "#766669", "#938286") if fire else ("#6d6878", "#8a8596", "#a8a3b3", "#c9c5d2"))]


class Shade(list):
    """影の色の並び。影＝なし のとき、この色の層を外すための印"""


def shadows(layers):
    """影＝なし のとき、影だけの層を外す"""
    return [q for q in layers if not isinstance(q["colors"], Shade)] if _asked[0] == "なし" else layers


def dusty(color):
    """土ぼこりや岩の4色。いちばん暗い面も、黒にはしない"""
    h, l, s = _hls(tone(color))
    return [_hex(colorsys.hls_to_rgb(h, max(.16+.05*i, min(.95, l*k)), s*.7)) for i, k in enumerate((.35, .7, 1., 1.35))]


def partner(color):
    """差し色を書かないときの、主色と対になる色"""
    h, _, s = _hls(tone(color))
    if s < .12:
        return "#7fa8ff"
    for top, c in ((.045, "#ffb03a"), (.11, "#ffe06a"), (.19, "#ff8a5c"), (.42, "#e8ff6a"), (.53, "#8a7bff"), (.70, "#b06bff"), (.82, "#58d8ff"), (.95, "#8a7bff")):
        if h < top:
            return c
    return "#ffb03a"


class Kit:
    """1つの効果に共通の、色・大きさ・時刻"""
    count = None                                           # 「3本」「5発」のように、数を決められたとき

    def __init__(s, nature, color, accent, size, amount, life, level):
        base = NATURE[nature]
        s.kind, s.s, s.n, s.L, s.g = nature, size, amount, life, level
        s.hue = tone(color or base[0])
        s.c, s.solid, s.light = rich(s.hue), rich(s.hue, True), rich(s.hue)[2:]
        second = tone(accent) if accent else base[1] if color is None else partner(s.hue)
        s.a = rich(second)
        s.dust = dusty(base[2] if color is None or nature in ("炎", "溶岩", "土", "闇") else _mix(base[2], s.hue, .45))
        s.debris, s.floor, s.rest = base[3:]
        if nature == "土" and color is None:
            s.solid = ["#1a1210", "#46301f", "#7a5a3e", "#b39068", "#ecd9b0"]
        if nature == "溶岩" and color is None:               # 冷えた黒い岩の中が光る
            s.solid = ["#1a0e12", "#4a1c14", "#c23a10", "#ff9a30", "#ffe6a8"]
        s.nature, s.black = nature, black(s.hue, nature)
        s.ink, s.smoke = Shade(under(s.hue, nature)), smoke(s.hue, nature)
        if not s.black and nature not in ("溶岩", "土"):     # 物の暗い面も、黒まで落とさない
            s.solid[0] = _mix(s.solid[0], s.solid[1], .55)
        if not s.black and .08 < _hls(s.hue)[0] < .2 and _hls(s.hue)[2] > .12:      # 黄や金の暗い側は、黄土色に濁らせず橙へ寄せる
            s.solid[:2] = s.ink[1], _mix(s.ink[2], s.solid[2], .5)
        s.warm = nature in ("炎", "溶岩") and .03 < _hls(s.hue)[0] < .15      # 赤から黄へ移る、決まった火の色を使う
        s.out = []

    def put(s, role, *layers):
        for q in layers:
            q["role"] = role
            s.out.append(q)

    # ---- 部品
    def glow(s, name, at, t, size, gain=.8, life=.22):
        return dot(name, s.c, 1, size*s.s, life, dict(map="glow", gain=gain, size=[[0, .45], [.25, 1], [1, .7]], fade=[[0, 1], [.3, .9], [1, 0]]), start=t, origin=at)

    def flare(s, name, at, t, size, axis=(1, 0, 0), gain=1.4, life=.2):
        return dot(name, s.light, 1, size*s.s, life, dict(map="flare", align=1, gain=gain, size=[[0, .35], [.22, 1], [1, .35]], fade=[[0, 1], [.55, 1], [1, 0]]), start=t, origin=at, star_axis=list(axis))

    def needles(s, name, colors, at, t, count, width, speed, up=.55, life=.27, aspect=9, gain=1.8):
        """当たりの針。up が 1 で上半分、0 で全方向"""
        speed = min(speed, 95/s.s)
        q = dict(type="cone", radius=r4(.04*s.s), angle=88, speed=[r4(speed*.35*s.s), r4(speed*s.s)]) if up else dict(type="sphere", radius=r4(.04*s.s), shell=1, speed=[r4(speed*.35*s.s), r4(speed*s.s)])
        return dot(name, colors, count*s.n, width*s.s, life, dict(map="needle", align=1, aspect=aspect, gain=gain, size=[[0, .35], [.25, 1], [1, .55]], fade=[[0, 1], [.55, 1], [1, 0]]),
                   start=t, origin=at, shape=q, drag=9., vary=dict(width=[.5, 1.25]))

    def ring(s, name, colors, at, t, radius, width=.16, life=.45, tilt=(0, 0, 0), gain=1., bend=0.):
        q = arc(name, colors, radius*s.s, width*radius*s.s, life, dict(map="wisp", tile=[3, .5], detail="cloud", detail_tile=[4, .6], mix=.35, warp=.2, core=.3, core_width=.35, core_gain=.5, taper=[0, 0],
                erode=[[0, .05], [r4(.4*life), .25], [r4(life), 1.05]], soft=.35, gain=gain), start=t, growth=1, origin=at, tilt=list(tilt))
        return q | dict(refract=dict(bend=bend)) if bend else q

    def lens(s, name, at, t, radius, life=.45, bend=.08):
        return dict(name=name, type="shell", colors=[s.c[2], "#ffffff"], start=t, life=life, origin=at, radius=r4(radius*s.s), growth=1, opacity=0, rim=1, glow=0, refract=dict(bend=bend))

    def puff(s, name, at, t, count, width, life, out=1.2, up=.4, emit=.12, opacity=.5, colors=None, lift=0., drag=2.4, flat=False, grow=1.7, spread=.12):
        shape = dict(type="ring", radius=r4(spread*s.s), toward="out", speed=[r4(out*.45*s.s), r4(out*s.s)]) if flat else dict(type="cone", radius=r4(spread*s.s), angle=46, speed=[r4(out*.3*s.s), r4(out*s.s)])
        return dot(name, colors or s.dust, count*s.n, width*s.s, life, dict(map="puff", blend="over", turn=55, detail="cloud", detail_tile=[1.2, 1.2], mix=.45, warp=.08,
                   size=[[0, .4], [.25, 1.1], [1, grow]], wear=[[0, -.15], [.4, .03], [1, .88]], soft=.5, fade=[[0, 0], [.12, 1], [.55, .8], [1, 0]]),
                   start=t, origin=at, shape=shape, velocity=[0, 0, r4(up*s.s)], gravity=[0, 0, lift], emit=emit, drag=drag, opacity=opacity, glow=0, soft=r4(.2*s.s))

    def ground(s, name, at, t, radius, life, gain=.5):
        """床に落ちる光。主役の色が床へ移って見える"""
        r = min(2.2*radius*s.s, 5)
        return arc(name, s.c[:4], r, r, life, dict(map="cloud", tile=[1, .4], taper=[0, 0], core=-.97, core_gain=0, inner=.2, erode=-.5, gain=[[0, 0], [r4(life*.12), gain], [r4(life*.6), r4(gain*.6)], [r4(life), 0]], soft=.8), start=t, sweep=360, origin=[at[0], at[1], r4(.012*s.s)])

    def scar(s, at, t, radius, life, name="scar"):
        """床に残る跡"""
        at = [at[0], at[1], r4(.016*s.s)]
        if s.floor == "ripple":
            return [s.ring(name, s.c, at, t, radius*1.15, .1, life*.55, gain=.8), s.ring(name+"_b", s.a, at, r4(t+.14), radius*.75, .1, life*.5, gain=.7)]
        if s.floor == "rune":
            g = [[0, 0], [r4(.12*life), 1.4], [r4(.55*life), .9], [r4(life), 0]]
            return [arc(name, s.c, radius*s.s, radius*.32*s.s, life, dict(map="rune", tile=[6, 1], taper=[0, 0], core=.97, core_width=.02, gain=g), start=t, sweep=360, spin=26, origin=at)]
        return [arc(name, s.c, radius*s.s, radius*s.s, life, dict(map="crack", tile=[1, 1], taper=[0, 0], core=.97, core_width=.01, inner=.15, erode=[[0, 0], [r4(.4*life), .1], [r4(life), 1.05]], soft=.3,
                    gain=[[0, 2.2], [r4(.2*life), 1.1], [r4(life), .3]]), start=t, sweep=360, origin=at)]

    def fling(s, at, t, count, speed, life=.95, width=1.):
        """飛び散って落ちる物。性質で形が変わる"""
        up = dict(type="cone", radius=r4(.1*s.s), angle=58, speed=[r4(speed*.35*s.s), r4(speed*s.s)])
        k = dict(start=t, origin=at, shape=up, gravity=[0, 0, -9.], drag=.5)
        if s.debris in ("rock", "leaf", "petal"):
            rock = s.debris == "rock"
            q = dot("debris", dusty("#8a6650") if rock else s.solid[1:4], count*s.n, (.075 if rock else .085)*width*s.s, life*(1. if rock else 1.7), None, **k | dict(vary=dict(width=[.35, 1.35]), glow=0)
                    | (dict(floor=.02, bounce=.35) if rock else dict(gravity=[0, 0, -1.6], drag=1.6, turbulence=dict(power=3.5, span=r4(.6*s.s), rate=.9))))
            del q["material"]
            return [q | dict(model=dict(kind=s.debris, tumble=[.8, 2.4]) if rock else dict(kind=s.debris, flutter=.6))]
        if s.debris in ("ice", "shard"):
            return [dot("debris", s.solid, count*s.n, .07*width*s.s, life, dict(map="shard", blend="over", turn=420, flip=460, aspect=1.4, size=[[0, .8], [.3, 1], [1, .4]], fade=[[0, 1], [.75, 1], [1, 0]]), glow=0, floor=.02, bounce=.3, vary=dict(width=[.5, 1.4]), **k)]
        if s.debris == "drop":
            return [dot("debris", s.light, count*1.6*s.n, .05*width*s.s, life*.8, dict(map="glow", gain=1.1, align=1, aspect=1.7, size=[[0, 1], [1, .5]], fade=[[0, 1], [.75, 1], [1, 0]]), floor=.01, vary=dict(width=[.4, 1.6]), trail=3, **k)]
        return [dot("debris", s.light, count*1.8*s.n, .03*width*s.s, life*.75, dict(map="glow", gain=1.7, size=[[0, 1], [1, .35]], fade=[[0, 1], [.6, 1], [1, 0]]), trail=8, floor=.02, bounce=.4, **k | dict(drag=1.5))]

    def linger(s, at, t, spread, high, life=1.1, count=1.):
        """最後まで残る粒"""
        box = dict(type="box", size=[r4(2*spread*s.s), r4(1.2*spread*s.s), r4(high*s.s)], toward="random", speed=[r4(.1*s.s), r4(.4*s.s)])
        k = dict(start=t, origin=[at[0], at[1], r4(at[2]+high*.55*s.s)], shape=box, emit=r4(.5*life), drag=1.4)
        dust = dot("motes", s.c, 60*count*s.n, .046*s.s**.5, .85*life, dict(map="glow", gain=2.6, size=[[0, .4], [.12, 1], [.6, .7], [.75, 1.1], [1, .1]]), gravity=[0, 0, .25], turbulence=dict(power=2., span=r4(.5*s.s), rate=.8), **k)
        if s.rest == "ember":
            return [dot("motes", s.c, 70*count*s.n, .04*s.s**.5, 1.1*life, dict(map="glow", gain=2.2, size=[[0, .6], [.2, 1], [1, .2]], fade=[[0, 0], [.1, 1], [.7, 1], [1, 0]]), gravity=[0, 0, 1.1], turbulence=dict(power=5., span=r4(.45*s.s), rate=1.1), **k)]
        if s.rest == "bubble":
            return [dust, dot("rest", s.light, 16*count*s.n, .11*s.s, 1.1*life, dict(map="bubble", gain=.9, size=[[0, .3], [.3, 1], [.93, 1.05], [1, 1.3]], fade=[[0, 0], [.15, 1], [.93, 1], [1, 0]]), gravity=[0, 0, .7], vary=dict(width=[.4, 1.4]), turbulence=dict(power=2.5, span=r4(.6*s.s), rate=.8), **k)]
        if s.rest in ("leaf", "petal"):
            return [dust]
        if s.rest == "dust":
            return [dust | dict(colors=s.a)]
        if s.rest == "wisp":
            return [dust, dot("rest", s.c[:4], 14*count*s.n, .3*s.s, .9*life, dict(map="puff", detail="wisp", mix=.55, warp=.18, gain=.5, turn=60, size=[[0, .5], [1, 1.4]], wear=[[0, 0], [1, 1]], fade=[[0, 0], [.25, 1], [1, 0]]), gravity=[0, 0, .8], turbulence=dict(power=3., span=r4(.5*s.s), rate=.9), **k)]
        if s.rest == "drop":
            return [dust]
        if s.rest == "crawl":
            return [dust, *s.crawl(at, t, spread*1.1)]
        return [dust, dot("stars", s.light, 24*count*s.n, .08*s.s**.5, .95*life, dict(map="star", gain=1.8, size=[[0, .4], [.12, 1], [.6, .7], [.75, 1.1], [1, .1]]), gravity=[0, 0, .15], vary=dict(width=[.5, 1.7]), **k),
                dot("stars_b", s.a[2:], 7*count*s.n, .15*s.s**.5, 1.05*life, dict(map="star", gain=1.6, size=[[0, .4], [.12, 1], [.6, .7], [.75, 1.1], [1, .1]]), gravity=[0, 0, .15], **k)]

    def crawl(s, at, t, reach):
        """床を這う電気"""
        g, out = np.random.default_rng(12), []
        for i in range(2+s.g):
            a = i*2.3+.5
            p, q = (np.array([math.cos(a+b), math.sin(a+b), 0])*reach*s.s*k for b, k in ((0, .95), (.5, .3)))
            w = np.linspace(0, 1, 7)[:, None]
            way = p+(q-p)*w+g.normal(0, .06*s.s, (7, 3))*[1, 1, 0]+[at[0], at[1], .05*s.s]+[0, 0, .07*s.s]*np.abs(np.sin(w*9+i))
            out.append(line(f"crawl_{i}", s.c, way, .05*s.s, .16, dict(map="streak", inner=1.4, core_width=.22, core_gain=2., taper=[.4, .4], gain=1.3), start=r4(t+.13*i), jitter=.02, flicker=24, seed=120+i))
        return out

    def soot(s, name, at, t, count, width, life, shape, up=.8, emit=.1, drag=2.2, opacity=.85, grow=1.7, **k):
        """煤。薄くならずに、穴が開いてちぎれて消える"""
        torn = dict(detail="wisp", detail_tile=[1.1, 1.1], mix=.55, wear=[[0, .05], [.35, .22], [1, 1.02]], soft=.28, fade=[[0, 0], [.1, 1], [.8, 1], [1, 0]])
        if not s.black:                                     # 墨でない煙は、ちぎらず、やわらかく薄れる
            torn = dict(detail="cloud", detail_tile=[1., 1.], mix=.4, wear=[[0, .05], [.5, .2], [1, .75]], soft=.6, fade=[[0, 0], [.15, 1], [.45, .7], [1, 0]])
            opacity *= .6 if s.nature in ("炎", "溶岩", "土") else .34
        return dot(name, s.smoke, count*s.n, width*s.s, life, dict(map="puff", blend="over", turn=50, warp=.16, size=[[0, .35], [.25, 1], [1, grow]], **torn),
                   start=t, origin=at, shape=shape, emit=emit, drag=drag, gravity=[0, 0, r4(up*s.s)], opacity=opacity, glow=0, vary=dict(width=[.45, 1.6], life=[.6, 1.2]), soft=r4(.15*s.s)) | k

    def spit(s, name, at, t, count, width, life, shape, over=True, colors=None, aspect=3.4, **k):
        """噴き出す舌。黒い煤の筋（over）にも、火の筋にも使う"""
        m = dict(map="flame", align=1, aspect=aspect, pivot=-.2, detail="cloud", mix=.3, warp=.14, size=[[0, .3], [.2, 1], [1, .75]], wear=[[0, 0], [.35, .16], [1, 1.02]], soft=.2, fade=[[0, 1], [.75, 1], [1, 0]])
        return dot(name, colors or s.ink, count*s.n, width*s.s, life, m | (dict(blend="over") if over else {}), start=t, origin=at, shape=shape, glow=0 if over else .3, vary=dict(width=[.4, 1.8], life=[.55, 1.25]), soft=r4(.28*s.s)) | k

    def cinders(s, name, at, t, count, life, shape, emit=.1, **k):
        """当たりの後も漂う火の粉。大きさをばらつかせ、熱いうちは白く、冷えると暗く沈む"""
        return dot(name, s.c[1:4], count*s.n, .021*s.s**.5, life, dict(map="glow", align=1, aspect=3.2, gain=3., size=[[0, .7], [.15, 1], [1, .25]], fade=[[0, 1], [.7, 1], [1, 0]]), start=t, origin=at, shape=shape, emit=emit,
                   drag=2.4, gravity=[0, 0, r4(.35*s.s)], turbulence=dict(power=3.2, span=r4(.6*s.s), rate=.9), vary=dict(width=[.3, 1.9], life=[.35, 1.2])) | k

    def split(s, name, at, t, radius, life, hot=.55, gain=2.2):
        """床の割れ目。黒いひびの中が光り、主役が消えた後も余熱で光りながら冷えていく"""
        r, z = r4(radius*s.s), max(.03, .045*s.s)
        m = dict(map="crack", tile=[1, 1], taper=[0, 0], core=.97, core_width=.01, inner=.22)
        a = dict(start=t, sweep=360)
        return [arc(name, s.ink, r, r, life, m | dict(blend="over", gain=1.2, erode=[[0, .4], [.07, -.1], [r4(.8*life), -.18], [r4(life), 1.05]], soft=.3), origin=[at[0], at[1], r4(z)], opacity=.92, **a) | dict(glow=0),
                arc(name+"_hot", s.c[:4], r, r, r4(life*.92), m | dict(gain=[[0, 0], [.05, gain], [r4(life*.3), r4(gain*hot)], [r4(life*.6), r4(gain*.22)], [r4(life*.92), 0]], erode=[[0, .22], [r4(.35*life), .3], [r4(.92*life), .75]], soft=.45), origin=[at[0], at[1], r4(z+.006)], **a)]

    def jets(s, name, colors, count, width, r, lo, hi, t, T, wide, high, aspect=5., **m):
        """噴き上がる筋の束。柱の太さ wide・高さ high に対する割合で書く。1本ずつ太さも高さも違い、先がちぎれるので、筒に見えない"""
        return dot(name, colors, count*s.n, width*wide, .42, dict(map="flame", blend="over", align=1, aspect=aspect, pivot=0, detail="streak", detail_tile=[.5, 1.4], mix=.18, warp=.02, size=[[0, .45], [.3, 1], [1, .2]], wear=[[0, -.1], [.45, .14], [.9, 1.04]], soft=.16, erode=[[0, 0], [r4(max(.05, T-.35)), 0], [r4(max(.1, T-.02)), 1.05]], fade=[[0, 1], [.8, 1], [1, 0]]) | m,
                   start=t, shape=dict(type="disc", radius=r4(r*wide), toward="up", speed=[r4(min(lo*high, 90)), r4(min(hi*high, 95))]), emit=r4(max(.05, T-.35)), drag=1.2, glow=.1, soft=r4(min(.3*wide, 1.)), vary=dict(width=[.35, 1.7], life=[.6, 1.15]))

    # ---- まとまり
    def hit(s, at, t, size=1., up=True, axis=(1, 0, 0), tilt=(0, 0, 0), first=True, tag="", calm=False):
        """当たり。first は主役の当たり、違えば小さい当たり。calm は燃える・巻く・昇るもの。針を出さず、風圧の輪で始める"""
        g = s.g if first else max(1, s.g-1)
        n = lambda x: x+tag
        s.put("当たり", s.glow(n("bloom"), at, t, (1.6 if calm else 1.25)*size, .62, .34 if calm else .22))
        if not calm:
            s.put("当たり", s.needles(n("hit_main"), s.c, at, t, 18, .085*size, 11*size, up))
        if first and not calm:
            s.put("当たり", s.flare(n("flare"), at, t, 1.25*size, axis))
        if g > 1 and not calm:
            s.put("当たり", s.needles(n("hit_accent"), s.a, at, t, 11, .075*size, 9*size, up, life=.25), s.needles(n("hit_long"), s.light, at, t, 6, .15*size, 19*size, up, life=.3))
        if g > 2:
            s.put("当たり", dot(n("burst"), s.light, 2, .95*size*s.s, .3, dict(map="burst", gain=.95, size=[[0, .35], [.35, 1], [1, 1.25]], wear=[[0, 0], [.35, .05], [1, .85]], soft=.25, fade=[[0, 1], [.7, .9], [1, 0]]), start=r4(t+.01), origin=at))
        low = [at[0], at[1], r4(.05*s.s)] if up else at
        s.put("空気", s.ring(n("shock"), s.c, low, r4(t+.01), 1.7*size, .17, .48, tilt, bend=.03))
        if g > 1 and first:
            s.put("空気", s.ring(n("shock_in"), s.a, low, r4(t+.05), 1.*size, .11, .38, tilt, .9))
        if g > 2 and first:
            s.put("空気", s.lens(n("lens"), at, t, 1.7*size))

    def before(s, at, t, size=1.):
        """予兆。主役の前に、まわりから光が集まる"""
        if t < .06:
            return
        pull = dict(type="sphere", radius=r4(1.05*size*s.s), shell=1, speed=[r4(max(-95, -1.5*size*s.s/t)), r4(max(-90, -.9*size*s.s/t))])
        s.put("予兆", dot("gather", s.c, 46*s.n, .05*size*s.s, r4(.6*t), dict(map="needle", align=1, aspect=6, gain=1.3, fade=[[0, 0], [.35, 1], [.8, 1], [1, 0]]), origin=at, shape=pull, emit=r4(.4*t), start=0),
              dot("seed", s.light, 1, .55*size*s.s, r4(t+.06), dict(map="glow", gain=[[0, .3], [r4(t), 1.7]], size=[[0, .15], [.9, 1], [1, .4]], fade=[[0, 0], [.2, 1], [.65, 1], [.92, .1], [1, 0]]), origin=at))
        if s.g > 2:
            for i, (r, c) in enumerate(((1.05, s.c), (.8, s.a))):
                T = r4(max(.16, t*.55))
                q = arc(f"draw_{i}", c, r*size*s.s, .16*s.s, T, dict(map="wisp", tile=[2, .6], scroll=[1.5, .6], detail="streak", detail_tile=[3, .5], mix=.4, warp=.25, taper=[0, 0], core=.1, core_width=.4, core_gain=.2, erode=[[0, .9], [r4(T*.45), .28], [T, .5]], soft=.4, gain=.9),
                        start=r4(t*.35*i), origin=at, tilt=[78-40*i, 24*i, 0], curves=dict(radius=[[0, r4(r*size*s.s)], [T, r4(.08*s.s)]], width=[[0, r4(.18*s.s)], [r4(T*.4), r4(.3*s.s)], [T, r4(.05*s.s)]]))
                s.put("予兆", q)


def _mix(a, b, k):
    a, b = tone(a), tone(b)
    return _hex([(int(a[i:i+2], 16)*(1-k)+int(b[i:i+2], 16)*k)/255 for i in (1, 3, 5)])


HERO = {}


def hero(title, nature, wait=(.0, .16, .5)):
    """wait は、仕上げの段ごとの予兆の長さ（秒）"""
    def keep(fn):
        HERO[title] = dict(make=fn, nature=nature, wait=wait)
        return fn
    return keep


# ---- 主役。戻り値は（当たりの時刻、当たりの場所）
@hero("水晶", "氷", (0., .1, .3))
def spikes(k, t):
    """暗い本体に、明るい縁。後ろに濃い影の結晶を重ね、床を割って突き出る。最後は縁から光って削れ、粒になって昇る"""
    s, L = k.s, k.L
    rows = {1: ((.25, .19, 7),), 2: ((-.95, .1, 6), (-.25, .145, 8), (.7, .2, 9)), 3: ((-1.5, .1, 6), (-.85, .13, 8), (-.1, .17, 9), (.85, .22, 10))}[k.g]
    if k.count:                                             # 「3本」なら、大きい物をちょうど3本。足もとに小さい群れを添える
        rows = tuple((r4((i-(k.count-1)/2)*min(.95, 3.6/k.count)), .1, 5) for i in range(k.count))
    a, b, c, d, e = k.solid                                 # 面は濃く、角だけ明るい
    body = [k.ink[1], a, a, _mix(a, b, .6), b, c, e] if k.black else [a, _mix(a, b, .6), b, _mix(b, c, .3), _mix(b, c, .65), d, e]
    grow = lambda T: [[0, 0], [r4(.08/T), 1.15], [r4(.15/T), 1.], [1, 1]]
    end = t+(1.45+.15*k.g)*L+(.1*k.count if k.count else 0)
    melt = lambda T, d=0.: [[0, -.4], [r4(max(.3, 1-(.5+d)/T)), -.3], [1, 1.06]]       # 縮まずに、縁が光りながら削れて消える
    for i, (x, w, n) in enumerate(rows):
        a = r4(t+.15*i)
        T = r4(end-a)
        at, last = [r4(x*s), r4((.05 if i % 2 else -.05)*s), r4(-.35*w*s)], i == len(rows)-1      # 根元の切り口は床に埋める
        base = dict(start=a, origin=at, radius=r4(1.65*w*s), speed=.0105, lift=.01, velocity=[.001, 0, .0055], emit=.05, seed=40+i, vary=dict(life=[1, 1], width=[.55, 1.3]))
        m = dict(map="crystal", align=1, pivot=.93, aspect=3.1, size=grow(T))
        e = r4(min(.2, T*.3))
        cut = dict(blend="over", soft=.1, wear=melt(T), edge=.16, edge_gain=2.6, edge_color=k.c[3], fade=[[0, 1], [1, 1]])
        light = dict(soft=.5, erode=[[0, .2], [e, .5], [r4(T*.5), .6]], gain=[[0, 1.2], [e, .1], [r4(T*.6), .05], [T, 0]])
        k.put("主役", dot(f"spike_{i}", body, n*k.n, w*s, T, m | cut, glow=.12, **base), dot(f"gleam_{i}", k.c, n*k.n, w*s, T, m | light, **base))
        if k.count or last:                                 # いちばん大きい数本で、形の頂点を作る
            big = base | dict(origin=[*at[:2], r4(-.12*(.3, .42, .54)[k.g-1]*s)], radius=.001 if k.count else r4(.17*s), speed=.0025 if k.count else .0045, lift=.004, velocity=[.0016, 0, .01], emit=.0 if k.count else .02, seed=6)
            size = (.3, .42, .54)[k.g-1]*s*((.95 if last else .78) if k.count else 1)
            tag, many = (f"_{i}", 1) if k.count else ("", 3)
            tall = dict(aspect=2.7)
            if not k.count or last:                         # 後ろに広がる濃い影の結晶と、足もとから低く張り出す群れ
                fan = dict(start=r4(a+.02), origin=[*at[:2], r4(-.16*size)], emit=.04, vary=dict(width=[.4, 1.3], life=[1, 1]))
                k.put("主役", dot("spike_ink", Shade([*k.ink, _mix(k.ink[3], k.solid[1], .5)]), (9, 12, 15)[k.g-1]*k.n, size*(.34 if k.count else .56), T, m | cut | dict(aspect=3.2), glow=0, seed=23, **fan | dict(shape=dict(type="cone", radius=r4(.35*size), angle=34, speed=[.004, .008]))))
            k.put("主役", dot("king"+tag, body, many, size, T, m | cut | tall, glow=.12, **big), dot("king_gleam"+tag, k.c, many, size, T, m | light | tall, **big))
            if not k.count or last:                         # 手前の群れが、大きい結晶の根元を隠す
                k.put("主役", dot("spike_low", body, (10, 16, 22)[k.g-1]*k.n, size*.36, T, m | cut | dict(aspect=2.6), glow=.12, seed=31, **fan | dict(shape=dict(type="cone", radius=r4(.55*size), angle=50, speed=[.004, .008]))))
            hit = a
        if not last and k.g > 1 and not (k.count and i % 2):
            k.put("土台", *k.split(f"crack_{i}", at[:2], a, 4.2*w, r4(T+.3*L), .5, 1.5)[:1])
    x = rows[-1][0]*s
    reach = (.8, 1.1, 1.6)[k.g-1]
    k.away = dict(ground=True)
    k.put("土台", *k.split("crack", [r4(x), 0], r4(max(0, hit-.02)), reach, r4(end-hit+.7*L), .5, 1.7))
    k.put("空気", k.puff("cold", [r4(x), 0, r4(.1*s)], r4(hit), 46, .26, 1.4*L, .8, .05, r4(end-hit), .42, flat=True, spread=.4))
    b, high = r4(end-.42*L), (.9, 1.2, 1.6)[k.g-1]*s        # 削れた縁から、粒と欠片が昇る
    box = dict(type="box", size=[r4(high*.9), r4(.35*s), high], toward="up", speed=[r4(.1*s), r4(.9*s)])
    k.put("余韻", dot("dissolve", k.c[2:], 90*k.n, .04*s**.5, 1.*L, dict(map="glow", gain=2.3, size=[[0, .3], [.15, 1], [1, .2]], fade=[[0, 0], [.1, 1], [.7, 1], [1, 0]]), start=b, origin=[r4(x), 0, r4(high*.55)], shape=box, emit=r4(.4*L), drag=.8, gravity=[0, 0, .5], turbulence=dict(power=2.5, span=r4(.5*s), rate=.9), vary=dict(width=[.35, 1.8], life=[.5, 1.2])),
          dot("shatter", body[2:], 40*k.n, .07*s, .9*L, dict(map="shard", blend="over", turn=420, flip=500, aspect=1.5, size=[[0, .5], [.2, 1], [1, .3]], fade=[[0, 1], [.7, 1], [1, 0]]), start=b, origin=[r4(x), 0, r4(high*.5)], shape=box | dict(toward="random", speed=[r4(.2*s), r4(1.2*s)]), gravity=[0, 0, -3.], emit=r4(.35*L), drag=1., glow=0, vary=dict(width=[.4, 1.5])))
    return hit, [r4(x), r4(-.3*s), r4(.45*s)], 1.05


@hero("斬撃", "魔力", (0., .07, .34))
def slash(k, t):
    """黒い墨の筋が刃の形を作り、光は刃先の細い線に絞る。光が消えた後も墨がちぎれながら残る"""
    s = k.s
    w = dict(angle=42, sweep=226, draw_in=.085, growth=.04, origin=[0, 0, r4(1.05*s)])
    flat = dict(detail="wisp", detail_tile=[1.3, .8], detail_scroll=[-.9, 0], mix=.24, warp=.1)
    def cut(tag, t, tilt, r, c, hairs):
        a = lambda name, colors, rr, ww, life, m, start=0., dt=(0, 0), **q: arc(name+tag, colors, r*rr*s, r*ww*s, life, m, start=r4(t+start), tilt=[tilt[0]+dt[0], tilt[1]+dt[1], tilt[2]], **w | q)
        dark = lambda e0, e1, L: dict(blend="over", taper=[1.1, .5], erode=[[0, e0], [r4(.3*L), e1], [r4(L), 1.06]], soft=.12)
        k.put("主役", a("ink", k.ink, .95, .86, .66, dict(map="streak", tile=[.36, .8], scroll=[-.6, 0], inner=.7, core=1, core_gain=0, tail=.35, detail="wisp", detail_tile=[1.1, .9], detail_scroll=[-.4, 0], mix=.4, warp=.24, gain=5) | dark(.2, .36, .66), .0, opacity=.93, glow=0),
              a("ink_out", k.ink, 1.12, .2, .74, dict(map="wisp", tile=[.7, .6], scroll=[-.4, 0], inner=.7, tail=.3, detail="streak", detail_tile=[.7, .4], mix=.4, warp=.3, gain=5) | dark(.16, .3, .74), .035, (-3, 4), sweep=205, opacity=.9, glow=0))
        if k.g > 1:
            k.put("空気", a("veil", c[:4], .95, .8, .4, dict(map="wisp", tile=[.9, .7], scroll=[-.9, .12], detail="cloud", detail_tile=[1.6, 1.], mix=.3, warp=.22, inner=1.7, tail=.7, erode=[[0, .1], [.14, .2], [.4, 1.05]], soft=.4, gain=[[0, .55], [.2, .3], [.4, .1]]), .01, (7, -7)))
        k.put("主役", a("blade", c, 1.01, .34, .34, dict(map="streak", tile=[.62, .4], scroll=[-1.7, 0], inner=1.9, core=.62, core_width=.10, core_gain=.8, tail=.75, taper=[1.4, .3], erode=[[0, .12], [.12, .26], [.34, 1.1]], soft=.22, edge=.2, edge_gain=1.4, edge_color=c[2], gain=[[0, 1.3], [.09, 1.1], [.3, .8]], **flat)),
              a("edge", k.light, 1.02, .05, .24, dict(map="streak", tile=[.5, .2], scroll=[-2, 0], core=.1, core_width=.45, core_gain=1.3, tail=.8, taper=[1.8, .3], erode=[[0, -.1], [.1, 0], [.24, .95]], soft=.4, gain=[[0, 2.2], [.09, 1.7], [.24, .7]])))
        for i in range(hairs):                              # 数本に束ねた細い線。1本ずつ長さと傾きと消える時刻が違う
            rr, L = (1.075, .9, 1.14, .78, .68)[i], (.42, .3, .5, .26, .22)[i]
            k.put("主役", a(f"hair_{i}", (k.a if i == 2 else c)[1:], rr, (.024, .018, .03, .014, .012)[i], L, dict(map="streak", tile=[.8, .5], scroll=[-1.2, 0], inner=.9, core=0, core_width=.5, core_gain=.8, taper=[2., .8], tail=.5, erode=[[0, .05], [r4(.4*L), .3], [L, 1.05]], soft=.25, gain=[[0, 1.7], [L, .7]]), .012*i, ((-4, 5), (3, -2), (-8, 9), (6, -6), (10, 3))[i], angle=(50, 34, 62, 40, 30)[i], sweep=(214, 190, 176, 160, 150)[i], growth=.06+.02*i))
    end = [r4(-.42*s), r4(-.72*s), r4(.12*s)]
    if k.count and k.count > 1:                             # 決められた回数を、向きを変えながら。最後の1太刀を大きく
        turns = ((58, 20, 0), (112, -24, 0), (84, 34, 0), (40, -30, 0), (128, 12, 0))
        full, k.g = k.g, 1
        for i in range(k.count):
            last = i == k.count-1
            k.g = full if last and k.count < 4 else 1
            cut(f"_{i}", r4(t+.21*i), turns[i % 5], 1.4 if last else 1.15, k.a if i % 2 else k.c, 2 if last and k.count < 4 else 0)
            if not last:
                k.hit([r4((-.4+.35*(i % 3))*s), r4(-.7*s), r4((.3+.4*(i % 2))*s)], r4(t+.21*i+.09), .5, False, first=False, tag=f"_{i}")
        k.g = full
        return r4(t+.21*(k.count-1)+.09), [r4(-.2*s), r4(-.8*s), r4(.6*s)], 1.
    if k.g > 2:                                             # 二太刀目を、向きを変えて重ねる
        cut("_a", t, (58, 20, 0), 1.2, k.c, 1)
        cut("_b", r4(t+.24), (112, -24, 0), 1.35, k.c, 3)
        k.hit(end, r4(t+.09), .55, False, first=False, tag="_a")
        return r4(t+.33), [r4(-.3*s), r4(-.8*s), r4(1.*s)], 1.
    cut("", t, (58, 20, 0), 1.3, k.c, (2, 5, 5)[k.g-1])
    return r4(t+.09), end, .75


def _way(g, p, q, n, wild):
    u = np.linspace(0, 1, n)[:, None]
    return np.asarray(p)+(np.asarray(q)-np.asarray(p))*u+g.normal(0, wild, (n, 3))*np.sin(np.pi*u)**.5


@hero("稲妻", "雷", (0., .15, .5))
def bolt(k, t):
    """太い幹 → 黒い稲妻が縁取る → 髪の毛ほどの放電が遅れて残る → 床は割れて余熱で光る"""
    s, foot = k.s, np.array([.1, 0, .02])*k.s
    def strike(tag, t, seed, life, top, forks, fat=1., dark=2, after=0):
        g = np.random.default_rng(seed)
        way = _way(g, np.array(top)*s, foot, 13, .1*s)
        fade = lambda v: [[0, v], [r4(.4*life), r4(.6*v)], [life, 0]]
        q = dict(start=t, flicker=12, seed=seed)
        for j in range(dark):                               # 幹に絡む黒い稲妻。光より少し長く残り、細って切れる
            L = r4(life*1.45+.05*j)
            p = _way(np.random.default_rng(seed+40+j), (np.array(top)+[(.42, -.4, .3)[j], -.12, -.1-.5*j])*s, foot+np.array([(-.06, .08, 0)[j], -.05, .1*j])*s, 17, (.15, .16, .13)[j]*s)
            if not j:                                       # 夜でも黒が沈まないように、主色の濃い縁を付ける
                k.put("主役", line(f"dark{tag}_rim", [k.c[1], k.c[2]], p, .11*s, L, dict(map="streak", blend="over", inner=.6, gain=6, taper=[.7, 1.3], erode=[[0, -.4], [r4(.7*L), -.3], [L, .9]], soft=.1), curves=dict(width=[[0, r4(.11*s)], [r4(.4*L), r4(.09*s)], [L, r4(.012*s)]]), start=t, glow=.25, seed=seed+40))
            k.put("主役", line(f"dark{tag}_{j}", k.ink, p, (.06, .042, .03)[j]*s, L, dict(map="streak", blend="over", inner=.6, gain=6, taper=[.7, 1.3], erode=[[0, -.4], [r4(.7*L), -.3], [L, .9]], soft=.1), curves=dict(width=[[0, r4((.06, .042, .03)[j]*s)], [r4(.4*L), r4((.052, .036, .025)[j]*s)], [L, r4(.008*s)]]), start=r4(t+.015*j), glow=0, seed=seed+40+j))
        k.put("主役", line("trunk_glow"+tag, k.c, way, .26*fat*s, life, dict(map="cloud", tile=[1.5, .5], scroll=[-3, 0], inner=2.4, core_width=.5, core_gain=.2, taper=[.35, 0], gain=fade(.55)), **q),
              line("trunk"+tag, k.light, way, .05*fat*s, life, dict(map="streak", inner=1., core_width=.7, core_gain=1.2, taper=[.25, 0], gain=[[0, 2.4], [r4(.35*life), 1.7], [life, .5]], erode=[[0, -.2], [r4(.5*life), 0], [life, .9]], soft=.3), jitter=.006, **q))
        for j in range(forks):
            at = way[3+2*j]
            side = (-1 if j % 2 else 1)*(1.15-.17*j)
            tip = at+np.array([side, g.normal(0, .25), -.68+.08*j])*s
            k.put("主役", line(f"fork{tag}_{j}", k.c, _way(g, at, tip, 8, .055*s), (.09-.01*j)*fat*s, r4(.77*life), dict(map="streak", inner=1.3, core_width=.24, core_gain=2.2, taper=[0, .5], gain=[[0, 1.7], [r4(.77*life), .5]]), jitter=.006, **q | dict(seed=seed+70+j)))
        for j in range(after):                              # 遅れて残る放電。幹の途中から、あちこちへ短く走る
            i, a = 2+(j*4) % 9, j*2.4+.7
            p = way[i]+np.array([math.cos(a), .3*math.sin(a), .25*math.sin(1.7*a)])*(.12)*s
            e = p+np.array([math.cos(a)*(.75+.2*(j % 3)), .2*math.sin(a), -.45+.3*math.sin(2.1*j)])*s
            L = r4(.17+.04*(j % 3))
            k.put("主役", line(f"after{tag}_{j}", k.light if j % 2 else k.a[2:], _way(g, p, e, 9, .06*s), r4((.024-.003*(j % 3))*s), L, dict(map="streak", inner=1., core_width=.6, core_gain=1., taper=[.5, .9], erode=[[0, -.2], [r4(.6*L), .1], [L, 1.]], soft=.3, gain=1.9), start=r4(t+life*.5+.045*j), jitter=.014, flicker=24, seed=seed+90+j))
        return way
    if k.g > 1:
        g = np.random.default_rng(3)
        k.put("予兆", line("feeler", k.c, _way(g, np.array([-.3, .2, 3.3])*s, foot, 13, .1*s), .028*s, .15, dict(map="streak", core_width=.5, core_gain=1., taper=[0, .2], gain=1.1), start=r4(max(0, t-.15)), draw_in=.14, jitter=.008, flicker=30, seed=3))
    if k.count and k.count > 1:                             # 決められた本数を、場所を変えて次々に
        full, k.g = k.g, 1
        for i in range(k.count):
            a = i*2.4
            foot = np.array([0, 0, .02])*s if i == k.count-1 else np.array([1.05*math.cos(a), .7*math.sin(a), .02])*s
            strike(f"_{i}", r4(t+.16*i), 4+3*i, .26, (foot[0]/s-.3, foot[1]/s+.15, 3.35), 1 if k.count > 3 else 2, 1.4 if i == k.count-1 else .9, 1, 2 if i == k.count-1 else 0)
            if i < k.count-1:
                k.hit([r4(foot[0]), r4(foot[1]), r4(.18*s)], r4(t+.16*i), .5, True, first=False, tag=f"_{i}")
        k.g = full
        k.away = dict(ground=True)
        k.put("土台", *k.split("split", [0, 0], r4(t+.16*(k.count-1)), 1.1, 1.7*k.L))
        return r4(t+.16*(k.count-1)), [0, 0, r4(.22*s)], 1.
    k.away = dict(ground=True)
    at = [r4(foot[0]), r4(foot[1])]
    if k.g < 3:
        strike("", t, 4, r4(.27*k.L), (-.3, .2, 3.35), (2, 4)[k.g-1], after=(2, 5)[k.g-1])
        k.put("土台", *k.split("split", at, t, (.8, 1.05)[k.g-1], 1.7*k.L))
        return t, [r4(.1*s), 0, r4(.22*s)], .95
    strike("", t, 4, r4(.27*k.L), (-.3, .2, 3.35), 2, dark=1)
    strike("2", r4(t+.29), 8, .17, (.35, .1, 3.35), 0, .8, 0)
    strike("3", r4(t+.56), 15, .32, (0, .1, 3.6), 3, 1.7, 1, 3)      # 最後に、いちばん太い一撃
    k.hit([float(x) for x in foot+[0, 0, .2*s]], t, .7, True, first=False, tag="_a")
    k.put("土台", *k.split("split", at, r4(t+.56), 1.6, 2.*k.L))
    return r4(t+.56), [r4(.1*s), 0, r4(.25*s)], 1.2


@hero("電撃", "雷", (0., .12, .4))
def zap(k, t):
    """手元から相手へ走る雷。濃い影で縁取った幹と、絡む細い枝。最後は短い放電だけが残る"""
    s, L = k.s, (.5, .7, .95)[k.g-1]*k.L
    a, b = np.array([-1.6, 0, 1.05])*s, np.array([1.8, 0, 1.05])*s
    A, B = ([r4(x) for x in p] for p in (a, b))
    fade = lambda v, T: [[0, v], [r4(.3*T), r4(.7*v)], [r4(.5*T), v], [r4(T), 0]]
    way = _way(np.random.default_rng(31), a, b, 15, .07*s)
    q = dict(start=t, draw_in=.07, flicker=14)
    T = r4(1.2*L)
    k.put("主役", line("rim", k.ink, way, .13*s, T, dict(map="streak", blend="over", inner=.6, gain=6, taper=[.25, .25], erode=[[0, -.4], [r4(.7*T), -.2], [T, .95]], soft=.1), start=t, draw_in=.07, glow=0, seed=31),
          line("glow", k.c, way, .26*s, r4(L), dict(map="cloud", tile=[1.5, .5], scroll=[-3, 0], inner=2.4, core_width=.5, core_gain=.2, taper=[.15, .15], gain=fade(.5, L)), seed=31, **q),
          line("trunk", k.light, way, .045*s, r4(L), dict(map="streak", inner=1., core_width=.7, core_gain=1.2, taper=[.12, .12], gain=fade(2.2, L), soft=.3), jitter=.008, seed=31, **q))
    for i in range((2, 3, 5)[k.g-1]):
        g = np.random.default_rng(50+i)
        k.put("主役", line(f"twig_{i}", (k.a if i % 2 else k.c)[1:], _way(g, a, b, 13, (.15+.05*i)*s), (.05-.005*i)*s, r4(L*(.95-.08*i)), dict(map="streak", inner=1.3, core_width=.24, core_gain=1.8, taper=[.3, .3], gain=fade(1.5, L*(.95-.08*i))), jitter=.012, branches=2, branch_length=.12, seed=50+i, **q | dict(start=r4(t+.02*i), flicker=18+2*i)))
    for i in range((2, 3, 4)[k.g-1]):
        g = np.random.default_rng(70+i)
        p = a+(b-a)*(.14+.22*i)
        k.put("余韻", line(f"last_{i}", k.light if i % 2 else k.a[2:], _way(g, p, p+np.array([.65, (-.2, .25, -.1, .2)[i], (.18, -.2, .12, -.15)[i]])*s, 8, .06*s), .02*s, .2, dict(map="streak", inner=1., core_width=.6, core_gain=1., taper=[.5, .7], erode=[[0, -.2], [.12, .1], [.2, 1.]], soft=.3, gain=1.8), start=r4(t+L*.75+.05*i), jitter=.02, flicker=24, seed=70+i))
    k.put("当たり", k.glow("grip", A, t, .7, .8, r4(L)) | dict(vary=dict(life=[1, 1], width=[1, 1])))
    k.away = dict(up=False, tilt=(0, 90, 0), axis=(0, 0, 1))
    return r4(t+.07), B, .85


@hero("光線", "光", (.1, .35, .62))
def ray(k, t):
    """根元は細く、先へ太って葉先のようにすぼまる束。黒い帯が巻き付き、真下の床が割れて、消えた後も冷えながら光る"""
    s, L = k.s, k.L*(.7, .85, 1.1)[k.g-1]
    a, b = np.array([-1.6, 0, 1.])*s, np.array([1.8, 0, 1.14])*s
    d, long = (b-a)/np.linalg.norm(b-a), np.linalg.norm(b-a)
    lean = r4(math.degrees(math.acos(d[2])))
    up = np.array([0, 0, 1.])
    w = (.3, .44, .66)[k.g-1]*s
    q = dict(start=t, draw_in=.1)
    A, B = ([r4(x) for x in p] for p in (a, b))
    er = lambda x, e=1.08: [[0, r4(x-.15)], [r4(.5*L), x], [r4(L), e]]
    fat = lambda v: [[0, r4(min(v*1.25, 1.99))], [r4(.12*L), r4(min(v, 1.99))], [r4(.6*L), r4(min(v*.9, 1.99))], [r4(L), r4(min(v*.2, 1.99))]]      # 線の太さの上限は2 m
    u = np.linspace(0, 1, 26)[:, None]
    way = lambda rise, bow, reach: a+d*long*reach*u+up*(rise*u**1.4+bow*np.sin(np.pi*u))*s
    if k.g > 2:                                            # 発射の直前に、細い線を先に通す
        k.put("予兆", line("omen", k.light, way(0, 0, 1.05), r4(.035*s), .13, dict(map="streak", inner=1.6, core_width=.5, core_gain=2., taper=[.1, .6], gain=1.8), start=r4(t-.12), draw_in=.07))
    k.put("空気", line("halo", k.c[:3], way(0, 0, 1.03), r4(min(1.9*w, 1.99)), L, dict(map="cloud", tile=[1.6, .5], scroll=[-3, 0], inner=2.4, taper=[.9, .3], erode=er(-.2), soft=.8, gain=.3), curves=dict(width=fat(1.9*w)), **q))
    # 色の面。gain を大きくして切ると、模様に沿ってちぎれた、はっきりした縁になる
    flat = lambda tone, up=0: [tone, _mix(tone, "#ffffff", up)]
    body = dict(blend="over", map="streak", detail="wisp", mix=.35, warp=.14, soft=.1)
    def coil(i, phase, turns, wide, back):
        """束に巻き付く帯の通り道。back は奥を通る半周ぶんだけ束の後ろへ"""
        v = np.linspace(0, 1, 44)
        ph = 2*np.pi*(turns*v+phase)
        return a+d*long*(.02+1.2*v)[:, None]+np.outer(np.sin(ph)*(.3+.85*v)*w*wide, up)+np.outer(-np.cos(ph)*(.2+.5*v)*w*wide-.1*s, [0, 1, 0])
    dark = lambda T, e=.05: dict(blend="over", map="streak", detail="wisp", mix=.4, warp=.18, tile=[.5, .7], scroll=[-2., 0], detail_tile=[1.2, .6], detail_scroll=[-2.4, 0], inner=.9, gain=6, taper=[1.4, 1.3], erode=[[0, e-.15], [r4(.5*T), e], [r4(T), 1.08]], soft=.1)
    k.put("主役", line("shell", k.ink, way(0, 0, 1.3), r4(min(1.24*w, 1.99)), r4(1.12*L), dark(1.12*L, .3) | dict(inner=1.1, taper=[1.4, 2.6]), glow=0, curves=dict(width=[[0, r4(min(1.5*w, 1.99))], [r4(.12*L), r4(min(1.24*w, 1.99))], [r4(1.12*L), r4(min(.7*w, 1.99))]]), start=t, draw_in=.1))
    for name, colors, size, reach, taper, cut, gain in (("rim", flat(k.solid[1], .12), .92, 1.3, [1.05, 2.4], .08, 7), ("flesh", flat(k.solid[2], .16), .68, 1.24, [1.05, 2.2], .16, 7), ("glare", flat(k.solid[3], .2), .4, 1.16, [.95, 1.2], .2, 6), ("core", flat(_mix(k.solid[4], "#ffffff", .75)), .17, 1.08, [.7, 1.1], .12, 6)):
        k.put("主役", line(name, colors, way(0, 0, reach), r4(size*w), L, body | dict(tile=[.55, .8], scroll=[-2.6, 0], detail_tile=[1.4, .7], detail_scroll=[-3.4, 0], inner=1.3, taper=taper, erode=er(cut), gain=gain), glow=.12, curves=dict(width=fat(size*w)), **q))
    for i, (rise, bow, reach, size) in enumerate(((.62, .1, 1.12, .22), (-.5, -.1, 1., .2), (.3, .34, 1.36, .16))[:(0, 2, 3)[k.g-1]]):      # 束からほどける舌。輪郭が筒に見えない
        k.put("主役", line(f"lick_{i}", flat(k.solid[2 if i % 2 else 3], .15), way(rise, bow, reach), r4(size*w), r4(L*.9), body | dict(tile=[.5, .7], scroll=[-3., 0], detail_tile=[1.2, .6], inner=1.3, taper=[1.1, 1.3], erode=er(0), gain=5), start=r4(t+.02*i), draw_in=.14, glow=.12, curves=dict(width=fat(size*w))))
    for i in range((1, 2, 3)[k.g-1]):                      # 黒い帯。束をまたいで大きくうねり、光が消えた後にほどけて切れる
        T = r4(L*1.25+.05*i)
        k.put("主役", line(f"band_{i}", k.ink, coil(i, .5*i+.08, (1.15, 1.35, 1.7)[i], (1.05, 1.25, .9)[i], 0), r4((.22, .14, .12)[i]*w), T, dark(T, .12), glow=0, start=r4(t+.03+.03*i), draw_in=.15))
    if k.g > 1:                                            # 差し色の細い帯を1本だけ
        T = r4(L*.85)
        k.put("主役", line("ribbon", flat(k.a[3], .1), coil(0, .33, 1.35, 1.12, 0), r4(.1*w), T, dark(T) | dict(gain=6), glow=.25, start=r4(t+.05), draw_in=.16))
    for i in range(k.g):
        k.put("空気", k.ring(f"muzzle_{i}", k.a if i % 2 else k.c, [r4(x) for x in a+(b-a)*(.04+.12*i)], r4(t+.1*i), .55+.32*i, .2, .36, (0, lean, 0), 1.1, .03 if not i else 0))
    k.put("当たり", k.glow("fire", A, r4(t-.02), 1.05, 1., .24), k.flare("fire_star", A, r4(t-.02), 1.5, (0, 0, 1), 1.5, .2))
    for i, (x, r) in enumerate(((.9, .95), (-.35, .7))[:min(k.g, 2)]):      # 真下の床。通った順に割れる
        k.put("土台", *k.split(f"split_{i}", [r4(x*s), r4(-.05*s)], r4(t+.1-.05*i), r*(.75+.2*k.g), r4(L+1.2*k.L), .8, 1.9))
    track = dict(type="box", size=[r4(3.2*s), r4(.3*s), r4(.05*s)], toward="random", speed=[r4(.3*s), r4(1.4*s)])
    k.put("空気", k.soot("scorch", [r4(.2*s), 0, r4(.14*s)], r4(t+.06), 22, .3, 1.2*k.L, track, .9, r4(.6*L), 2.2, .7))
    k.put("余韻", dot("stream", k.light, 60*k.n, .034*s**.5, .5, dict(map="glow", gain=1.6, size=[[0, 1], [1, .3]], fade=[[0, 1], [.6, 1], [1, 0]]), start=t, origin=[r4(x) for x in (a+b)/2], shape=dict(type="box", size=[r4(3.*s), r4(.2*s), r4(.5*s)], toward="random", speed=[r4(.2*s), r4(1.*s)]),
          velocity=[r4(3.4*s), 0, 0], emit=r4(.75*L), trail=6))
    k.away = dict(up=False, tilt=(0, lean, 0), axis=(0, 0, 1))
    return r4(t+.09), B, .85


@hero("爆発", "炎", (0., .12, .5))
def boom(k, t):
    """白い閃き → 赤と橙の火 → 黒い煤が火を割って噴き上がる → 床の割れ目と火の粉が残る"""
    s, at, big = k.s, [0, 0, r4(.5*k.s)], (.8, 1., 1.25)[k.g-1]
    hot = k.warm
    fire = ["#1c0302" if k.black else "#5e0c00", "#8e1600", "#f0480a", "#ffa62c", "#fff0b8"] if hot else k.solid
    ball = dict(turn=70, detail="cloud", detail_tile=[1.2, 1.2], warp=.12)
    def bomb(tag, t, at, z, full=True):
        sp = lambda a, b: dict(type="sphere", radius=r4(.15*z*s), speed=[r4(a*z*s), r4(b*z*s)])
        k.put("主役", dot("ball"+tag, fire, 46*z*k.n, .46*z*s, .62*k.L, dict(map="puff", blend="over", mix=.4, size=[[0, .3], [.22, 1.1], [1, 1.35]], wear=[[0, -.3], [.35, .1], [1, 1.05]], soft=.16, edge=.16, edge_gain=1.6, edge_color=fire[3], fade=[[0, 1], [.85, 1], [1, 0]], **ball), start=t, origin=at, shape=sp(.8, 5.2), velocity=[0, 0, r4(.7*s)], emit=.05, drag=3.6, glow=.35, soft=r4(.45*s), floor=r4(.3*z*s), bounce=0, vary=dict(width=[.4, 1.5], life=[.6, 1.15])))
        if not full:
            return
        up = lambda a, lo, hi, r=.3: dict(type="cone", radius=r4(r*z*s), angle=a, speed=[r4(lo*z*s), r4(hi*z*s)])
        k.put("主役", dot("heat"+tag, k.c[1:], 14*z*k.n, .55*z*s, .34, dict(map="puff", gain=[[0, .7], [.2, .35], [.34, .05]], mix=.45, size=[[0, .35], [.3, 1.1], [1, 1.4]], wear=[[0, 0], [1, .9]], soft=.5, **ball), start=t, origin=at, shape=sp(.3, 2.4), emit=.04, drag=3.2),
              k.soot("soot"+tag, [0, 0, r4(.45*s)], r4(t+.06), 30*z, .4*z, 1.15*k.L, dict(type="cone", radius=r4(.3*z*s), angle=62, speed=[r4(1.*z*s), r4(5.2*z*s)]), .9, .12, 3.2, *(() if k.black else (1.45, 2.1))),
              k.spit("crown"+tag, [0, 0, r4(.22*s)], r4(t+.03), 34*z, .24*z, .62*k.L, up(58, 2.2, 7.5, .45), colors=fire[1:4], aspect=2.6, emit=.09, drag=4.2, gravity=[0, 0, r4(1.2*s)], glow=.35),
              k.spit("jet"+tag, [0, 0, r4(.28*s)], r4(t+.05), 26*z, .3*z, (.85 if k.black else .44)*k.L, up(52, 2.4, 9., .45), colors=None if k.black else [fire[0], fire[1], fire[2], fire[2]], aspect=2.7, emit=.1, drag=4.4, turbulence=dict(power=5., span=r4(.5*s), rate=1.2), gravity=[0, 0, r4(.5*s)]))
    if k.g > 2:                                             # 小さく2つはじけてから、一瞬しぼみ、大きく開く
        for i, (x, z) in enumerate(((-.75, .3), (.7, .6))):
            p = [r4(x*s), r4((.2-.4*i)*s), r4(z*s)]
            bomb(f"_{i}", r4(t+.09*i), p, .5, False)
            k.hit(p, r4(t+.09*i), .45, False, first=False, tag=f"_{i}")
        k.put("予兆", dot("pinch", k.light, 1, 1.5*s, .14, dict(map="flare", gain=2., size=[[0, 1], [.8, .12], [1, 0]], fade=[[0, .4], [.6, 1], [1, 1]]), start=r4(t+.2), origin=at))
        t = r4(t+.34)
        for i, (tilt, r) in enumerate((((13, 9, 0), 2.3),)):                # 火の玉に巻き付く、傾いた光の輪
            k.put("主役", arc(f"orbit_{i}", k.light, r*s, .07*r*s, .5*k.L, dict(map="streak", tile=[2, 1], blend="over", soft=.12, mix=.2, core=.3, core_width=.5, core_gain=.6, taper=[0, 0], gain=[[0, 5.], [r4(.35*k.L), 4.], [r4(.5*k.L), 0]], erode=[[0, 0], [r4(.25*k.L), .15], [r4(.5*k.L), 1.05]]), start=r4(t+.05+.06*i), growth=.55, origin=at, tilt=list(tilt)))
    bomb("", t, at, big)
    if k.debris in ("ice", "rock", "shard") and k.kind != "魔力":      # 固い性質は、突き出る結晶で形を作る
        T = 1.15*k.L
        q = dict(start=r4(t+.03), origin=[0, 0, 0], shape=dict(type="cone", radius=r4(.12*s), angle=74, speed=[.004, .008]), emit=.05, seed=52, vary=dict(width=[.4, 1.35], life=[.85, 1]))
        m = dict(map="crystal", align=1, pivot=.93, aspect=3.4, size=[[0, 0], [.07, 1.15], [.13, 1], [.86, 1], [.94, .9], [1, 0]])
        k.put("主役", dot("burst_spikes", k.solid, 15*k.n, .27*big*s, T, m | dict(blend="over", soft=.06, fade=[[0, 1], [.97, 1], [1, 0]]), glow=0, **q),
              dot("burst_gleam", k.c, 15*k.n, .27*big*s, T, m | dict(soft=.5, erode=[[0, .2], [r4(min(.2, T*.3)), .5], [r4(T*.5), .6]], gain=[[0, 1.1], [r4(min(.2, T*.3)), .18], [r4(T*.5), .1]]), **q))
    k.away = dict(ground=True)
    k.put("土台", *k.split("split", [0, 0], t, 1.5*big, 2.1*k.L))
    k.put("空気", k.soot("plume", [0, 0, r4(.7*s)], r4(t+.2), 16, .5*big, 1.7*k.L, dict(type="disc", radius=r4(.5*big*s), toward="up", speed=[r4(.6*s), r4(2.6*s)]), 1.1, .3, 1.6, .7, 2.), k.puff("skirt", [0, 0, r4(.12*s)], r4(t+.03), 24, .26*big, 1.*k.L, 5.6*big, .1, .05, .34, None, 0., 3.6, True, 2.))
    k.put("余韻", k.cinders("cinder", [0, 0, r4(.4*s)], r4(t+.05), 90+50*k.g, 1.9*k.L, dict(type="cone", radius=r4(.4*s), angle=70, speed=[r4(1.*big*s), r4(8.5*big*s)]), .14))
    return t, at, 1.15*big


@hero("光の柱", "光", (.05, .3, .55))
def pillar(k, t):
    """根元から噴き上がり、先がちぎれる柱。濃い影で縁取り、白は細い芯だけにする。床が割れ、消えた後も光りながら冷える"""
    s, T = k.s, (1.3+.25*k.g)*k.L
    high, wide = (2.6, 3., 3.6)[k.g-1]*s, (.8, 1., 1.4)[k.g-1]*s
    solid = k.kind in ("水", "毒", "血", "闇")
    drop = k.debris == "drop"
    u = np.linspace(0, 1, 26)
    er = lambda x, T=T: [[0, r4(x-.2)], [r4(.62*T), x], [r4(T), 1.08]]
    dark = lambda T, e: dict(blend="over", map="streak", detail="wisp", mix=.4, warp=.18, tile=[.6, .7], scroll=[-1.8, 0], detail_tile=[1.2, .6], detail_scroll=[-2.2, 0], inner=.9, gain=6, taper=[1.2, 1.6], erode=er(e, T), soft=.1)
    w = .43*wide
    q = dict(start=t, draw_in=.12)
    flat = lambda tone, up=0: [tone, _mix(tone, "#ffffff", up)]
    way = lambda reach: [(0, 0, high*reach*x) for x in u]
    fat = lambda v: [[0, r4(min(v*1.6, 1.99))], [r4(.1*T), r4(min(v, 1.99))], [r4(.62*T), r4(min(v*.9, 1.99))], [r4(T), r4(min(v*.12, 1.99))]]
    jets = lambda *a, **m: k.jets(*a, t=t, T=T, wide=wide, high=high, **m)
    if solid:                                               # 水・毒・血・闇。光の芯を持たない、太くうねる柱。暗い側から塗る
        k.put("主役", jets("pillar_ink", k.ink, 90, .22, .44, 1.1, 2.9, aspect=3.6) | dict(glow=0), jets("pillar_back", k.solid[:3], 110, .26, .36, 1.3, 3.3, aspect=3.2, mix=.35, warp=.08), jets("pillar_body", k.solid[1:4], 110, .19, .27, 1.5, 3.7, aspect=3.6, mix=.35, warp=.08),
              jets("pillar_light", [k.solid[2], k.solid[3], k.solid[4]], 60, .075, .3, 1.7, 4., aspect=6.))
    else:
        k.put("空気", line("pillar_glow", k.c[:3], way(1.), r4(min(2.4*w, 1.99)), T, dict(map="cloud", tile=[1.4, .5], scroll=[-2, 0], inner=2.4, taper=[.1, 1.2], erode=er(-.2), soft=.8, gain=.34), curves=dict(width=fat(2.4*w)), **q))
        k.put("主役", jets("pillar_ink", k.ink, 110, .13, .46, 1.2, 3.4) | dict(glow=0), jets("pillar_back", k.solid[:3], 130, .16, .38, 1.4, 4.), jets("pillar_body", k.solid[1:4], 130, .13, .26, 1.6, 4.4),
              line("pillar_veil", k.c, way(1.02), r4(1.1*w), T, dict(map="silk", tile=[.8, 1.2], scroll=[-2.6, 0], inner=1.6, taper=[.05, 1.1], erode=er(.1), soft=.5, gain=.55), curves=dict(width=fat(1.1*w)), **q),
              jets("pillar_light", [k.solid[3], k.solid[4], "#ffffff"], 80, .07, .14, 2., 4.6, aspect=7.),
              line("pillar_core", k.light, way(1.05), r4(.2*w), T, dict(map="streak", tile=[.6, .8], scroll=[-2.4, 0], inner=1., core_width=.6, core_gain=1., taper=[.04, 1.3], erode=er(0), soft=.3, gain=[[0, 2.4], [r4(.15*T), 1.5], [r4(T), .8]]), curves=dict(width=fat(.2*w)), **q))
    def coil(phase, turns, r):
        return [(r*w*(.7+.5*x)*math.cos(6.2832*(turns*x+phase)), r*w*(.7+.5*x)*math.sin(6.2832*(turns*x+phase)), high*(.02+.85*x)) for x in np.linspace(0, 1, 44)]
    for i in range((1, 2, 3)[k.g-1]):                   # 巻き付いて昇る濃い影の帯。光が消えた後にほどけて切れる
        L = r4(1.15*T+.06*i)
        k.put("主役", line(f"band_{i}", k.ink, coil(.5*i+.1, (1.2, 1.5, 1.)[i], (.95, 1.1, 1.25)[i]), r4((.15, .1, .07)[i]*w), L, dark(L, .32) | dict(taper=[2., 2.4]), start=r4(t+.05+.05*i), draw_in=.3, spin=150, glow=0))
    if k.g > 1:
        k.put("主役", line("ribbon", flat(k.a[3], .1), coil(.35, 1.7, 1.2), r4(.035*w), T, dark(T, .24) | dict(taper=[2.4, 3.]), start=r4(t+.1), draw_in=.35, spin=190, glow=.25))
    for i in range((0, 1, 2)[k.g-1]):                       # 柱を抜けて昇る、ちぎれた輪
        k.put("空気", arc(f"coil_{i}", k.a if i % 2 else k.c, (.62-.05*i)*wide*1.25, .1*s, .85, dict(map="streak", tile=[1.2, .5], scroll=[-1.2, 0], detail="wisp", mix=.35, warp=.15, core_width=.2, core_gain=.7, tail=.8, taper=[.9, .5], erode=[[0, .15], [.4, .3], [.85, 1.08]], soft=.3, gain=1.4),
              start=r4(t+.08+.2*i), keys=[[0, 0, 0, r4(high*(.1+.25*i))], [.85, 0, 0, r4(high*(.1+.25*i)+.9*s)]], tilt=[6-3*i, 8-4*i, 0], angle=110*i, sweep=250, spin=260, draw_in=.22))
    ring = lambda lo, hi, r=.4: dict(type="ring", radius=r4(r*wide), toward="up", speed=[r4(lo*s), r4(hi*s)])
    k.put("主役", dot("root", k.c, 3, 1.*wide, r4(T), dict(map="glow", gain=.16 if solid else .4, size=[[0, .5], [.08, 1.1], [.8, 1], [1, .3]], fade=[[0, 1], [.7, 1], [1, 0]]), start=t, origin=[0, 0, r4(.08*s)], vary=dict(life=[1, 1], width=[.7, 1.1])),
          k.spit("root_ink", [0, 0, r4(.05*s)], t, 34, .16*wide/s, .5*k.L, ring(1.2, 4.6, .45), emit=r4(.55*T), drag=3.))
    k.put("余韻", dot("rise", k.light if drop else k.c, 90*k.n, (.06 if drop else .045)*s**.5, .95, dict(map="glow", gain=1.6, fade=[[0, 0], [.12, 1], [.7, 1], [1, 0]]), start=r4(t+.03), shape=ring(1.2, 4.6, .5), emit=r4(.62*T), gravity=[0, 0, -6 if drop else 0], trail=6, vary=dict(width=[.35, 1.7])))
    k.away = dict(ground=True)
    k.put("土台", *k.split("crack", [0, 0], t, (.75, 1., 1.5)[k.g-1], r4(T+.9*k.L), .7, 1.8))
    return t, [0, 0, r4(.3*s)], 1.05


@hero("炎", "炎", (0., .12, .4))
def flames(k, t):
    """黒い煤の舌が火の形を大きく作り、赤 → 橙 → 黄は根元ほど細く明るい"""
    s, T = k.s, (.9, 1.1, 1.3)[k.g-1]*k.L
    z = (1., 1.4, 1.85)[k.g-1]*s
    hot = k.warm
    def tongues(name, colors, count, width, life, radius, rise, high=.2, over=False, wild=3.4, **m):
        """根元は広く、上ほど細く集まる舌。1枚ずつ乱れて、先がちぎれる"""
        return dot(name, colors, count*k.n, width*z, life, dict(map="flame", align=1, aspect=1.5, pivot=-.45, soft=.3, detail="cloud", mix=.34, warp=.14, size=[[0, .35], [.3, 1], [1, .5]], wear=[[0, -.05], [.4, .12], [1, 1.02]], fade=[[0, 0], [.1, 1], [.8, 1], [1, 0]]) | (dict(blend="over") if over else {}) | m,
                   start=t, origin=[0, 0, r4(high*z)], shape=dict(type="disc", radius=r4(radius*z), toward="up", speed=[r4(rise*.3*z), r4(rise*z)]), star_axis=[0, 0, 1], emit=r4(T), gravity=[0, 0, 1.2], vary=dict(width=[.4, 1.6], life=[.6, 1.25]),
                   turbulence=dict(power=wild, span=r4(.45*z), rate=1.5), soft=r4(.16*z), field=dict(center=[0, 0, r4(1.9*z)], pull=1.8, vortex=0))
    red = ["#2a0302" if k.black else "#6a1000", "#9c1500", "#e8380a"] if hot else k.solid[:3]
    k.put("主役", tongues("fire_ink", k.ink, 60, .42, .85, .27, 2.9, high=.5, over=True, wild=3.6, aspect=2.1, wear=[[0, .1], [.35, .24], [1, 1.02]]) | dict(opacity=.95, glow=0),
          tongues("fire_back", red, 58, .46, .8, .4, 2.2, over=True) | dict(glow=.15),
          tongues("fire_body", k.solid[1:4] if not hot else ["#c42600", "#ff6f0c", "#ffb52e"], 64, .32, .6, .3, 1.8, over=True) | dict(glow=.35),
          tongues("fire_core", k.c[2:], 40, .2, .42, .2, 1.4, .14, gain=.8), tongues("fire_low", k.c[1:], 20, .3, .4, .4, .6, .16, gain=.3))
    if k.g > 1:                                             # 先からちぎれて飛ぶ火
        k.put("主役", dot("lick", red[1:]+["#ffb52e" if hot else k.solid[3]], 26*k.n, .15*z, .55, dict(map="flame", blend="over", align=1, pivot=0, aspect=1.9, soft=.2, detail="cloud", mix=.3, size=[[0, .5], [.35, 1], [1, .35]], wear=[[0, .1], [1, 1.05]], fade=[[0, 0], [.15, 1], [.85, 1], [1, 0]]), start=r4(t+.15), origin=[0, 0, r4(.9*z)], shape=dict(type="disc", radius=r4(.3*z), toward="up", speed=[r4(.8*z), r4(2.8*z)]), emit=r4(T), glow=.4, turbulence=dict(power=8., span=r4(.45*z), rate=1.3), vary=dict(width=[.3, 1.7])))
    k.away = dict(calm=True, ground=True)
    k.put("土台", *k.split("scorch", [0, 0], t, .62*z/s, r4(T+1.1*k.L), .9, 1.6))
    k.put("空気", k.soot("smoke", [0, 0, r4(1.25*z)], r4(t+.2), 26, .3*z/s, 1.3, dict(type="disc", radius=r4(.28*z), toward="up", speed=[r4(.5*z), r4(1.7*z)]), .8, r4(T), 1.1, .8, 1.8),
          dot("haze", ["#506080", "#ffffff"], 10, .8*z, .9, dict(map="puff"), start=t, origin=[0, 0, r4(1.2*z)], opacity=0, glow=0, refract=dict(bend=.05, noise=.02, size=.2, flow=[0, 0, 1.2]), shape=dict(type="disc", radius=r4(.35*z), toward="up", speed=[.6, 1.4]), emit=r4(T)))
    return t, [0, 0, r4(.3*s)], .95


@hero("竜巻", "風", (0., .15, .45))
def storm(k, t):
    """途中から始まり途中で切れる帯を、濃い影 → 色 → 細い光の順に重ねて漏斗の形を作る。床にも渦が巻く"""
    s, L = k.s, k.L*(1., 1.15, 1.4)[k.g-1]
    z, T = (.9, 1.05, 1.3)[k.g-1]*s, 1.9*L
    g = np.random.default_rng(9)
    wear = lambda v, T=T: [[0, 1.05], [r4(.14*T), v], [r4(.68*T), v+.05], [r4(T), 1.08]]
    def coil(low, turns, start, wide=1., pitch=.62):
        """low は始まりの高さ（z の倍数）。1巻きで pitch だけ昇り、上ほど広がる"""
        out = []
        for u in np.linspace(0, 1, 40):
            h = low+pitch*turns*u
            r, a = (.13+.62*(h/2.4)**1.3)*wide, start+turns*6.2832*u
            out.append((r*z*math.cos(a)+.05*z*math.sin(2.2*h), r*z*math.sin(a), h*z))
        return out
    cut = dict(blend="over", map="streak", detail="wisp", mix=.2, warp=.07, tile=[.55, .9], scroll=[-1.1, 0], detail_tile=[1.2, .6], detail_scroll=[-1.6, 0], inner=.8, taper=[.9, 1.1], soft=.14, gain=5)
    for i in range((2, 3, 4)[k.g-1]):                       # 濃い影の帯。漏斗の輪郭
        k.put("主役", line(f"gale_ink_{i}", k.ink, coil(.02+.42*i, 1.5, 2.1*i+.5, 1.05, .7), (.2+.05*i)*z, T, cut | dict(erode=wear(.2)), start=r4(t+.04*i), spin=400-20*i, opacity=.92, glow=0))
    tones = [k.solid[1], k.solid[2], _mix(k.solid[1], k.solid[2], .5), k.solid[3], k.solid[2]]
    for i in range((3, 4, 5)[k.g-1]):                       # 色の帯。太さと巻き始めをずらし、ちぎれた縁を見せる
        c = tones[i]
        k.put("主役", line(f"twist_{i}", [_mix(c, k.ink[2], .35), c, _mix(c, "#ffffff", .25)], coil((.0, .35, .12, .6, .9)[i], (1.5, 1.3, 1.9, 1.2, 1.1)[i], 1.7*i, (1., .94, 1.03, .9, 1.)[i], .75), (.12, .17, .1, .2, .22)[i]*z, T, cut | dict(erode=wear((.2, .32, .16, .36, .3)[i])), start=r4(t+.03*i), spin=430+25*i, glow=.15))
    for i in range((3, 5, 6)[k.g-1]):                       # 細い光。長さも高さも別々
        lo = float(g.uniform(.05, 1.5))
        k.put("主役", line(f"streak_{i}", (k.light, k.a[1:])[i % 3 == 2], coil(lo, float(g.uniform(.3, .75)), i*1.9, 1.12+.05*(i % 3), .5), float(g.uniform(.025, .065))*z, T, dict(map="silk", tile=[1.3, .7], scroll=[-2, 0], inner=1.2, core_width=.3, core_gain=.6, taper=[1.2, 1.6], erode=wear(.2), soft=.3, gain=1.3), start=t, spin=600+50*(i % 3)))
    lay = lambda name, c, r, w, m, spin, sweep, a, **q: arc(name, c, r*z, w*z, T, dict(taper=[1.4, .7], tail=.4) | m, start=t, sweep=sweep, angle=a, spin=spin, origin=[0, 0, r4(.035*s)], **q)
    k.put("土台", lay("floor_ink", k.ink, 1.35, .95, dict(map="wisp", blend="over", tile=[1., .8], scroll=[-.5, 0], detail="streak", detail_tile=[1.4, .8], mix=.4, warp=.25, inner=.7, gain=4, erode=wear(.28), soft=.15), 330, 330, 0, opacity=.85) | dict(glow=0),
          lay("floor_rim", k.light, 1.36, .05, dict(map="streak", tile=[1, .4], core=.2, core_width=.4, core_gain=.8, erode=wear(.05), soft=.3, gain=1.6), 420, 250, 40),
          lay("floor_rim_b", k.a[1:], 1.02, .04, dict(map="streak", tile=[1, .4], core=.2, core_width=.4, core_gain=.8, erode=wear(.1), soft=.3, gain=1.4), 520, 190, 200))
    out = dict(type="ring", radius=r4(.5*z), toward="out", speed=[r4(.6*z), r4(2.2*z)])
    k.put("空気", k.puff("skirt", [0, 0, r4(.14*s)], r4(t+.05), 40, .3*z/s, 1.*L, 2.2, .3, r4(1.1*L), .26, flat=True, spread=.4, grow=2.) | dict(swirl=5.),
          k.soot("gale_dust", [0, 0, r4(.15*s)], r4(t+.05), 34, .2*z/s, .8*L, dict(type="ring", radius=r4(.35*z), toward="up", speed=[r4(.6*z), r4(2.4*z)]), 1., r4(1.1*L), 1., .75, swirl=9.))
    solid = k.debris in ("leaf", "petal", "ice", "shard")
    q = k.fling([0, 0, r4(.3*s)], r4(t+.1), 34, 2., 1.5*L)[0] if solid else dot("caught", [k.ink[2], k.ink[3], k.dust[1]] if k.black else dusty("#8a6650")[:3], 30*k.n, .06*s, 1.5*L, None, start=r4(t+.1), origin=[0, 0, r4(.2*s)], vary=dict(width=[.35, 1.5]), glow=0, model=dict(kind="rock", tumble=[.6, 2.]))
    q |= dict(name="caught", gravity=[0, 0, 1.4], swirl=7., drag=.6, emit=r4(.9*L), shape=dict(type="ring", radius=r4(.6*z), toward="up", speed=[r4(.6*s), r4(2.2*s)]))
    for x in ("floor", "bounce")+(() if solid else ("material",)):
        q.pop(x, None)
    k.put("余韻", q, dot("twist_dust", k.c[1:], 120*k.n, .035*s**.5, .9*L, dict(map="glow", gain=2., fade=[[0, 0], [.15, 1], [.7, 1], [1, 0]]), start=t, shape=dict(type="ring", radius=r4(.4*z), toward="up", speed=[r4(.4*z), r4(2.2*z)]), emit=r4(1.3*L), swirl=16, trail=4, vary=dict(width=[.35, 1.6])))
    k.away = dict(calm=True, ground=True)
    return t, [0, 0, r4(.25*s)], 1.1


@hero("弾", "魔力", (.05, .3, .55))
def shot(k, t):
    """1段なら1発。段が上がると、弧を描く数発が時間差で同じ所へ届き、最後の1発で大きくはじける"""
    s, T = k.s, .5*k.L
    n = k.count or (1, 3, 5)[k.g-1]
    goal, start = np.array([1.35, 0, .85])*s, np.array([-1.6, 0, 1.])*s
    for i in range(n):
        a = r4(t+.13*i)
        u = np.linspace(0, 1, 13)[:, None]
        bend = 0 if n == 1 else (i-(n-1)/2)/((n-1)/2)
        p = start+(goal-start)*u+4*u*(1-u)*np.array([0, .7*math.sin(2.1*i), .72*bend+.12])*s
        big = 1.7 if i == n-1 and n > 1 else 1.2 if n > 1 else 1.4
        way = dict(keys=[[r4(x*T), *(r4(c) for c in v)] for x, v in zip(u[:, 0]**.82, p)], start=a)
        c = k.a if n > 1 and i % 2 else k.c
        k.put("主役", dot(f"tail_{i}", c, 48*k.n, .24*big*s, .38, dict(map="puff", detail="wisp", mix=.5, warp=.15, gain=.85, turn=120, size=[[0, 1], [1, .2]], wear=[[0, 0], [1, 1]], fade=[[0, .9], [1, 0]]), emit=r4(T), **way),
              dot(f"core_{i}", c[1:], 1, .52*big*s, r4(T), dict(map="glow", gain=2., size=[[0, .3], [.1, 1], [1, 1]], fade=[[0, 0], [.06, 1], [.85, 1], [1, .05]]), follow=1, **way))
        if i < n-1 and i % 2 == 0:
            q = [r4(c) for c in goal+[0, .1*(i-2)*s, .18*(1-i)*s]]
            k.hit(q, r4(a+T), .5, False, first=False, tag=f"_{i}")
    k.put("余韻", dot("wake", k.light, 60*k.n, .034*s**.5, .5, dict(map="glow", gain=1.5, fade=[[0, 1], [.5, .9], [1, 0]]), start=t, emit=r4(T+.13*(n-1)), shape=dict(type="box", size=[r4(2.4*s), r4(.3*s), r4(1.*s)], toward="random", speed=[r4(.1*s), r4(.7*s)]), origin=[0, 0, r4(1.*s)]))
    k.away = dict(up=False, tilt=(0, 90, 0), axis=(0, 0, 1))
    return r4(t+.13*(n-1)+T), [r4(c) for c in goal], (.95, 1.1, 1.35)[k.g-1]


@hero("噴き上げ", "溶岩", (0., .2, .5))
def geyser(k, t):
    s, z = k.s, (.85, 1.05, 1.35)[k.g-1]*k.s
    up = lambda lo, hi, a: dict(type="cone", radius=r4(.24*z), angle=a, speed=[r4(lo*z), r4(hi*z)])
    earth = k.dust if k.debris != "rock" else dusty("#a07a58")
    k.put("主役", dot("jet_dirt", earth, 52*k.n, .44*z, 1.*k.L, dict(map="puff", blend="over", turn=50, detail="cloud", mix=.4, warp=.1, size=[[0, .3], [.3, 1], [1, 1.75]], wear=[[0, -.2], [.4, .1], [1, 1.05]], soft=.35, fade=[[0, 0], [.08, 1], [.5, .8], [1, 0]]), start=r4(t+.02), shape=up(1.5, 7.4, 15), emit=.14, gravity=[0, 0, -4], drag=2., opacity=.88, glow=0),
          dot("jet_body", k.c[1:], 44*k.n, .3*z, .6*k.L, dict(map="flame", align=1, pivot=.2, aspect=2.4, gain=.6, soft=.4, size=[[0, .5], [.3, 1], [1, .7]], wear=[[0, -.1], [.5, .1], [1, 1.]], fade=[[0, 1], [.7, 1], [1, 0]]), start=t, shape=up(3., 8.2, 11), emit=.16, gravity=[0, 0, -7], drag=1.8),
          dot("jet_light", k.c, 60*k.n, .15*z, .55*k.L, dict(map="needle", align=1, aspect=5.5, gain=1.6, size=[[0, .4], [.3, 1], [1, .4]], fade=[[0, 1], [.6, 1], [1, 0]]), start=t, shape=up(4.5, 12., 12), emit=.16, gravity=[0, 0, -7], drag=1.6))
    if k.g > 1:
        k.put("主役", dot("jet_accent", k.a, 26*k.n, .11*z, .6*k.L, dict(map="needle", align=1, aspect=5, gain=1.7, size=[[0, .4], [.3, 1], [1, .4]], fade=[[0, 1], [.6, 1], [1, 0]]), start=r4(t+.05), shape=up(3., 9., 26), emit=.12, gravity=[0, 0, -9], drag=1.4))
    k.put("空気", k.puff("skirt", [0, 0, r4(.1*s)], r4(t+.04), 26, .28, 1.1, 4.6, .1, .05, .45, None, 0., 3.4, True, 2.1))
    return t, [0, 0, r4(.25*s)], 1.1


@hero("魔法陣", "魔力", (0., .1, .2))
def sigil(k, t):
    """濃い影の円の上に、細い輪・文字・星形が順に描かれ、縁から影と光の舌が立つ。最後は線が燃え尽きるように切れる"""
    s, T, z = k.s, (1.6, 2., 2.4)[k.g-1]*k.L, (.9, 1.1, 1.4)[k.g-1]*k.s
    g = lambda v: [[0, 0], [.16, r4(v*1.7)], [.4, v], [r4(.78*T), v], [r4(T), r4(.5*v)]]
    burn = lambda d=0.: [[0, -.1], [r4(.72*T-d), -.05], [r4(T-d), 1.08]]
    lay = lambda name, c, r, w, m, dt=0., **q: arc(name, c, r*z, w*z, r4(T-dt), dict(taper=[0, 0], erode=burn(dt), soft=.25) | m, sweep=360, origin=[0, 0, r4(.03+q.pop("up", 0.))], start=r4(t+dt), **q)
    k.put("土台", lay("sigil_ink", k.ink, 1.38, .8, dict(map="wisp", blend="over", tile=[2, .7], scroll=[.05, 0], detail="streak", detail_tile=[3, .5], mix=.35, warp=.2, core=.7, core_width=.02, inner=.5, erode=[[0, .8], [.3, .1], [r4(.75*T), .12], [r4(T), 1.05]], soft=.2, gain=3.5), draw_in=.3, opacity=.88) | dict(glow=0))
    k.put("主役", lay("rune_out", k.c, 1.2, .3, dict(map="rune", tile=[6, 1], core=.97, core_width=.02, gain=g(1.9)), .04, spin=24, draw_in=.3, up=.006),
          lay("rune_in", k.a if k.g > 1 else k.c, .5, .17, dict(map="rune", tile=[4, 1], core=.97, core_width=.02, gain=g(1.7)), .14, spin=-38, up=.006),
          lay("rim", k.c[1:], 1.4, .045, dict(map="silk", tile=[2, 1], scroll=[.4, 0], core_width=.4, core_gain=.6, gain=g(1.7)), 0, draw_in=.26, up=.008),
          lay("rim_in", k.c[1:], .86, .035, dict(map="silk", tile=[2, 1], scroll=[-.4, 0], core_width=.4, core_gain=.6, gain=g(1.8)), .08, draw_in=.28, up=.008))
    if k.g > 1:
        k.put("主役", lay("rim_mid", k.a[1:], .3, .03, dict(map="silk", tile=[2, 1], core_width=.4, core_gain=.6, gain=g(1.8)), .2, draw_in=.2, up=.008))
    for i in range(2):                                      # 向かい合う三角。線が走って星形になる
        d = r4(.12+.1*i)
        p = [(.86*z*math.cos(3.1416*(.5+i)+2.0944*(j % 3)), .86*z*math.sin(3.1416*(.5+i)+2.0944*(j % 3)), .045) for j in range(4)]
        way = [[a+(b-a)*x/8 for a, b in zip(p[j], p[j+1])] for j in range(3) for x in range(8)]+[list(p[3])]
        k.put("主役", line(f"star_{i}", (k.c[1:4], k.a[1:4])[i], way, .022*z, r4(T-d), dict(map="silk", tile=[3, 1], scroll=[-.8, 0], inner=1., core_width=.4, core_gain=.5, taper=[0, 0], erode=burn(d), soft=.3, gain=g(1.3)), start=r4(t+d), draw_in=.4, spin=-14))
    edge = lambda lo, hi, r=1.36: dict(type="ring", radius=r4(r*z), toward="up", speed=[r4(lo*z), r4(hi*z)])
    k.put("主役", k.spit("edge_ink", [0, 0, .04], r4(t+.2), 90, .085*z/s, .7*k.L, edge(.3, 1.5), emit=r4(.55*T), drag=1.8, aspect=3.8),
          k.spit("edge_light", [0, 0, .04], r4(t+.2), 80, .07*z/s, .6*k.L, edge(.3, 1.5, 1.38), over=False, colors=k.c, emit=r4(.55*T), drag=1.8, aspect=4.5))
    if k.g > 1:                                             # 内側の輪から、もう1段高い舌
        k.put("空気", k.spit("inner_light", [0, 0, .04], r4(t+.35), 40, .08*z/s, .8*k.L, edge(1., 3.4, .86), over=False, colors=k.a, emit=r4(.45*T), drag=1.8, aspect=6.))
    k.put("余韻", dot("rise", k.c[1:], 90*k.n, .042*s**.5, 1.1, dict(map="glow", gain=2., size=[[0, .5], [.2, 1], [1, .2]], fade=[[0, 0], [.12, 1], [.7, 1], [1, 0]]), start=r4(t+.25), shape=dict(type="disc", radius=r4(1.3*z), toward="up", speed=[r4(.4*s), r4(2.4*s)]), emit=r4(.7*T), trail=4, turbulence=dict(power=1.5, span=r4(.5*s), rate=.8), vary=dict(width=[.35, 1.8])))
    k.away = dict(calm=True, ground=True)
    if k.g > 2:                                             # 描き終わると、中心から細い柱が抜ける
        H, a, high = r4(.5*T), r4(t+.45*T), 3.4*z
        jet = lambda *x, **m: k.jets(*x, t=a, T=H, wide=.62*z, high=high, **m)
        fat = lambda v: [[0, r4(min(v*1.6, 1.99))], [r4(.15*H), r4(min(v, 1.99))], [r4(.6*H), r4(min(v*.9, 1.99))], [H, r4(min(v*.1, 1.99))]]
        up, q = [(0, 0, high*x/12) for x in range(13)], dict(start=a, draw_in=.1)
        k.put("主役", jet("shaft_ink", k.ink, 80, .16, .5, 1.2, 3.4) | dict(glow=0), jet("shaft_body", k.solid[1:4], 110, .15, .36, 1.5, 4.2), jet("shaft_light", [k.solid[3], k.solid[4], "#ffffff"], 60, .09, .16, 2., 4.6, aspect=7.),
              line("shaft", k.c, up, min(.5*z, 1.99), H, dict(map="silk", tile=[.8, 1.2], scroll=[-2.6, 0], inner=1.6, taper=[.05, 1.1], erode=[[0, -.1], [r4(.6*H), .1], [H, 1.08]], soft=.5, gain=.6), curves=dict(width=fat(.5*z)), **q),
              line("shaft_core", k.light, up, .1*z, H, dict(map="streak", tile=[.6, .8], scroll=[-2.4, 0], inner=1., core_width=.6, core_gain=1., taper=[.04, 1.3], erode=[[0, -.2], [r4(.6*H), 0], [H, 1.08]], soft=.3, gain=[[0, 2.4], [r4(.3*H), 1.5], [H, .8]]), curves=dict(width=fat(.1*z)), **q))
        return a, [0, 0, r4(.3*s)], 1.
    return r4(t+.3), [0, 0, r4(.2*s)], .75


COUNTED = {"水晶": 6, "斬撃": 6, "稲妻": 6, "弾": 7}                 # 数を決められる題材と、その上限


def make(title, grade="標準", nature=None, color=None, accent=None, size=1., amount=1., life=1., count=None):
    """題材1つ → (層の並び, 当たりの時刻, 当たりの場所)"""
    if grade not in GRADES:
        raise ValueError(f"仕上げは {' / '.join(GRADES)}、指定 {grade!r}")
    if title not in HERO:
        raise ValueError(f"{title} は脇役のひな形です。仕上げを付けられるのは {' / '.join(HERO)}")
    h = HERO[title]
    if nature and nature not in NATURE:
        raise ValueError(f"性質は {' / '.join(NATURE)}、指定 {nature!r}")
    g = GRADES[grade]
    k = kit(nature or h["nature"], color, accent, float(size), float(amount), float(life), g)
    k.away = {}
    if count is not None:
        if title not in COUNTED or not 1 <= count <= COUNTED[title]:
            raise ValueError(f"数を決められるのは {' / '.join(f'{t}（{n}まで）' for t, n in COUNTED.items())}、指定 {title} {count}")
        k.count = count
    wait = h["wait"][g-1]
    t, at, z = maker(title)(k, wait)
    up = k.away.get("up", True)
    if wait >= .06 and title not in ("稲妻", "魔法陣"):
        first = {"光線": [r4(-1.55*size), 0, r4(1.*size)], "弾": [r4(-1.6*size), 0, r4(1.*size)], "電撃": [r4(-1.6*size), 0, r4(1.05*size)], "斬撃": [r4(.9*size), r4(-.3*size), r4(1.5*size)]}.get(title, [at[0]*(0 if title == "水晶" else 1), at[1], at[2]])
        k.before(first, wait, .7 if title in ("斬撃", "水晶") else 1.)
    own = k.away.pop("ground", False)                       # 主役の側で、床の跡まで作ってある
    k.hit(at, t, z, **k.away)
    foot = [at[0], at[1], 0]
    if up or title == "斬撃":
        k.put("土台", k.ground("floor_light", foot, max(0, r4(t-.05)), (.8 if title == "斬撃" else 1.5)*z, 1.2*life, .6 if own else 1.1))
    if up and not own and title not in ("魔法陣", "斬撃"):
        k.put("土台", *k.scar(foot, r4(t+.01), 1.15*z, 1.5*life))
    k.put("余韻", *k.fling(at if not up else [at[0], at[1], r4(.12*size)], r4(t+.02), 16+8*g, 5.4*z, width=.8+.2*g))
    if g > 1:
        k.put("余韻", *k.linger([at[0]*.6, at[1], 0 if up else r4(at[2]-.5*size)], r4(t+.1), .95*z, 1.5*z, 1.05*life, .7*g/2))
    if own:                                                 # 大きな火や床の跡は、弱く照らす。床が白く飛ぶと、割れ目の色が消える
        for q in k.out:
            if q["role"] in ("主役", "土台") and q.get("light") is not False:
                q["light"] = dict(power=.13)
    if _look[0] in GAMES and not getattr(k, "wet", False):
        from .game import rework
        k.out = rework(k.out, title)
    out = sorted(shadows(k.out), key=lambda q: ("土台", "空気", "主役", "予兆", "当たり", "余韻").index(q["role"]))
    if len(out) > 32:                                       # 1作品の上限。目立たない物から外す
        for name in ("stars_b", "motes", "hit_accent_0", "hit_accent_1", "hit_accent_a", "shock_in", "strand_a", "draw_1", "skirt", "motes"):
            if len(out) > 32:
                out = [q for q in out if q["name"] != name]
        for role in ("空気", "余韻", "当たり"):
            while len(out) > 32 and sum(q["role"] == role for q in out) > 3:
                out.remove([q for q in out if q["role"] == role][-1])
    return out, t, at


LIGHT = dict(power=.28, block=True)                      # 仕上げた効果は、床と人物も照らす


def parts(layers):
    """役割ごとのまとまり。分解図（--parts）に使う"""
    names = dict(土台="床の光と跡", 空気="風圧と煙", 予兆="集まる光", 主役="主役の形", 当たり="当たりの光", 余韻="残る粒と破片")
    return [dict(role=r, name=names[r], layers=[q["name"] for q in layers if q.get("role") == r]) for r in ROLES if any(q.get("role") == r for q in layers)]


ACCENTS = ("impact", "rush", "kanada")      # 当たりに合わせて重ねられる作画演出（halo/film/sakuga.py）
LEAD = 4/24                         # 金田光りが出てから、技が放たれるまで 秒（小さな光2コマ、暗転して貫く光2コマ）
RUSH_AFTER = 1/6                    # インパクトフレームが終わってから、放射ぶれを始める


def moment(d, name=""):
    """設計 → 当たりの (秒, 場所)。当たりの役の層のうち、いちばん大きい閃きの始まり。役の無い登録作は、カタログの見せ場と写す中心"""
    from .sim import play_time
    real = lambda t: next((k/240 for k in range(int(240*d["frames"]/d["fps"])+1) if play_time(d, k/240) >= t-1e-6), t) if "clock" in d else t
    rows = [q for q in d["layers"] if q.get("role") == "当たり" and not q.get("muted") and q.get("enabled", True)]
    if rows:
        q = max(rows, key=lambda q: (q["name"] in ("hit_main", "bloom", "flash"), max(q["size"]) if isinstance(q.get("size"), list) else 0))
        return real(float(q.get("start", 0))), [float(x) for x in q.get("origin", d.get("target", [0, 0, 1]))]
    from .catalog import catalog
    if name not in catalog():
        raise ValueError("vfx.accent: この設計には role が「当たり」の層が無く、時刻を決められません。層に role を書くか、カットの fx に impact・kanada を時刻と場所つきで書いてください")
    return real(float(catalog()[name]["peak"])), [float(x) for x in d.get("target", [0, 0, 1])]


def tones(d):
    """技の色から、金田光りの主の色と差し色を選ぶ。主役のいちばん鮮やかな色と、それと色相の離れた鮮やかな色"""
    from colorsys import hsv_to_rgb, rgb_to_hsv
    rows = []
    for q in d["layers"]:
        if q.get("muted") or not q.get("enabled", True) or q.get("role") in ("土台", "空気"): continue
        for c in q["colors"]:
            h, s, v = rgb_to_hsv(*(int(c[i:i+2], 16)/255 for i in (1, 3, 5)))
            if v > .3: rows.append((s*v*(1.4 if q.get("role") == "主役" else 1), h, s))
    vivid = lambda h, s, v: "#%02x%02x%02x" % tuple(round(255*x) for x in hsv_to_rgb(h % 1, s, v))
    if not rows or max(rows)[2] < .25: return "#5b4dff", "#ff4fc8"
    h = max(rows)[1]
    gap = lambda r: min(abs(r[1]-h), 1-abs(r[1]-h))
    far = [r for r in rows if gap(r) > .09 and r[2] > .3]
    other = max(far)[1] if far else h+(.13 if h < .2 else .24)
    return vivid(h, .80, 1.), vivid(.14 if .14 < other < .25 else other, .68, 1.)      # 黄緑は濁って見えるので黄へ


def release(d, name=""):
    """設計 → 技が放たれる (秒, 場所)。光線や弾のように、撃つ所と当たる所が離れた技では、撃つ側と、撃ち出す時刻。ほかは当たりと同じ"""
    t, at = moment(d, name)
    use = lambda role: [q for q in d["layers"] if q.get("role") == role and not q.get("muted") and q.get("enabled", True)]
    lead = use("主役")
    if lead:
        seed = next((q for q in use("予兆") if q["name"].rsplit(".", 1)[-1] == "seed" and "origin" in q), None)
        if seed and sum((a-b)**2 for a, b in zip(seed["origin"], at)) > .6**2:
            t, at = min(float(q.get("start", 0)) for q in lead), [float(x) for x in seed["origin"]]
    return t, at


def accents(item, folder="."):
    """カットの vfx の1項目 → 作画演出の指定。金田光りは、技が放たれる直前の一瞬に出る。インパクトフレームと放射ぶれは当たりに合わせる"""
    from pathlib import Path
    from . import PRESETS, read
    d = read(item["source"] if item["source"] in PRESETS else Path(folder)/item["source"])
    z, t0 = item.get("scale", 1), item.get("t", 0)
    put = lambda at: [round(a+b*z, 4) for a, b in zip(item.get("at", [0, 0, 0]), at)]
    out = []
    t, at = moment(d, item["source"])
    for k in ("impact", "rush"):
        if k in item["accent"]: out.append(dict(type=k, t=round(t0+t+(RUSH_AFTER if k == "rush" and out else 0), 4), at=put(at), **(dict(keep=tones(d)[0]) if k == "impact" else {})))
    if "kanada" in item["accent"]:
        hit = put(at)
        t, at = release(d, item["source"])
        if t0+t < LEAD-1e-6: raise ValueError(f"vfx.accent: 技が放たれるまで {t0+t:.2f} 秒しかなく、直前の金田光り（{LEAD:.2f} 秒）が入りません。この効果の t を {LEAD-t:.2f} 以上にするか、fx に kanada を直接書いてください")
        color, color2 = tones(d)
        q = dict(type="kanada", t=round(t0+t-LEAD, 4), at=put(at), color=color, color2=color2, layers=2)
        if sum((a-b)**2 for a, b in zip(q["at"], hit)) > (.6*z)**2: q["toward"] = hit      # 撃つ所と当たる所が離れた技は、3本の光線から始まる
        out.insert(0, q)                             # 先に描く。当たりの原画に変わる間は、原画が上に来る
    return out
