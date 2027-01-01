# Copyright (c) 2026 Lida
"""VX29 放出源のひな形。21作を作るときに使った部品を、色・大きさ・量・時刻・場所で呼べる形にした物。

  make("火花", color="#4ad06a", size=1.4, amount=2, start=.2, at=[0,0,1]) → 層の並び（1〜3層）
  new([("霧", dict(color="#4ad06a")), ("泡", {})]) → 作品の設計
足した後は普通の層なので、部品（stack.py）で自由に直せる。"""
import colorsys
import math
import re
from unicodedata import normalize
import numpy as np
from . import FIELDS, validate

r4 = lambda x: round(float(x), 4)
HUES = {"赤": "#e0363a", "橙": "#ff8a1e", "金": "#ffc24a", "黄": "#ffe45c", "黄緑": "#a8e04a", "緑": "#3ecf6a", "青緑": "#22d3bd", "水色": "#7fd8ff",
        "青": "#3b7bff", "紺": "#2a45b8", "紫": "#9a5cff", "桃": "#ff8fc4", "白": "#e8f0ff", "灰": "#8d93a3", "黒": "#2c2a3a", "茶": "#9a6a44"}


def tone(color):
    """色の名前か #RRGGBB → #RRGGBB"""
    if color in HUES:
        return HUES[color]
    if isinstance(color, str) and re.fullmatch("#[0-9a-fA-F]{6}", color):
        return color.lower()
    raise ValueError(f"色 {color!r} は #RRGGBB か、{'・'.join(HUES)}")


def _hex(rgb):
    return "#%02x%02x%02x" % tuple(round(255*min(max(c, 0), 1)) for c in rgb)


def ramp(color, light=True):
    """1色 → 暗い所から明るい所への4色。光は白い芯まで、煙や水は同じ色みの中で濃淡だけ"""
    if isinstance(color, (list, tuple)):
        return [tone(c) for c in color]
    h, l, s = colorsys.rgb_to_hls(*(int(tone(color)[i:i+2], 16)/255 for i in (1, 3, 5)))
    s *= min(1, 1.7*(1-abs(2*l-1))+.12)                  # 白・黒に近い色は、計算上の鮮やかさほど色を持たない
    if light:                                            # 暗い側は色みを少しずらすと、のっぺりしない
        steps = ((h-.03, .17, min(1, s*1.05)), (h, .46, s), (h+.012, .72, s), (h+.02, .95, min(1, s)))
    else:
        steps = ((h-.02, l*.38, s*.8), (h, l*.72, s*.9), (h, l+(1-l)*.12, s*.85), (h+.01, l+(1-l)*.55, s*.7))
    return [_hex(colorsys.hls_to_rgb(a % 1, min(b, 1), c)) for a, b, c in steps]


def dot(name, colors, count, width, life, m, **k):
    return dict(name=name, type="particles", colors=colors, start=0, life=r4(life), count=max(1, round(count)), width=r4(width),
                speed=0, lift=0, gravity=[0, 0, 0], glow=.4, origin=[0, 0, 0]) | k | dict(material=m)


def arc(name, colors, radius, width, life, m, **k):
    return dict(name=name, type="arc", colors=colors, start=0, life=r4(life), radius=r4(radius), width=r4(width), growth=0, glow=.4, origin=[0, 0, 0]) | k | dict(material=m)


def line(name, colors, points, width, life, m, **k):
    return dict(name=name, type="stroke", colors=colors, start=0, life=r4(life), points=[[r4(c) for c in p] for p in points], width=r4(width), glow=.4, origin=[0, 0, 0]) | k | dict(material=m)


SPIKE = lambda gain: dict(map="glow", gain=gain, size=[[0, .45], [.25, 1], [1, .7]], fade=[[0, 1], [.3, .9], [1, 0]])
COOL = [[0, "#ffffff"], [.35, "#ffffff"], [.7, "#a8867c"], [1, "#4c3e44"]]     # 燃え尽きるほど暗く沈む
BOOK = {}


def recipe(title, color, note, *tags, at=(0, 0, 0), hit=(.55, None)):
    """at は場所を書かないときの置き場所。宙の物は 1 m、床の物は 0。
    hit は「そのあと」が始まる所：長さに対する割合と、次の物を置く場所のずれ（None なら次の物の決まりの場所）"""
    def keep(fn):
        BOOK[title] = dict(title=title, id=fn.__name__, at=at, hit=hit, color=color, note=note, tags=tags, make=fn)
        return fn
    return keep


DROP = {"斬撃": 1.05, "弾": 1.}                                                # 題材ごとの、仕上げの側が測っている高さ


def core(title, c, s, n, life, level=2, drop=0., count=None, roles=("主役",)):
    """仕上げつきの題材から、主役の形を取り出す（roles を足せば、床の跡や空気も）。ひな形を単体で置いても、同じ質の形になる。
    drop は、仕上げの側が足もとから測っている高さ。ひな形は置いた所を中心にする"""
    from . import finish
    h = finish.HERO[title]
    k = finish.kit(h["nature"], c, None, s, n, life, level)
    k.away, k.count = {}, count
    finish.maker(title)(k, 0.)
    out = []
    if finish._look[0] in finish.GAMES:
        from .game import rework
        k.out = rework(k.out, title)
    for q in sorted(k.out, key=lambda q: roles.index(q["role"]) if q["role"] in roles else 9):
        if q["role"] in roles:
            q = {a: b for a, b in q.items() if a != "role"}
            if drop and "keys" in q:
                q["keys"] = [[a, x, y, r4(z-drop*s)] for a, x, y, z in q["keys"]]
            elif drop:
                q["origin"] = [q["origin"][0], q["origin"][1], r4(q["origin"][2]-drop*s)]
            out.append(q)
    return out


def deep(c):
    from .finish import rich
    return rich(tone(c))


def solid(c):
    from .finish import rich
    return rich(tone(c), True)


def pair(c):
    """差し色"""
    from .finish import rich, partner
    return rich(partner(tone(c)))


def haze_of(c, k=.35):
    """煙・ほこりの色。主役の色を少しだけ移す"""
    from .finish import dusty, _mix
    return dusty(_mix("#9aa3b4", tone(c), k))


def puffs(name, colors, count, width, life, shape, opacity, grow=1.6, **k):
    return dot(name, colors, count, width, life, dict(map="puff", blend="over", turn=40, detail="cloud", detail_tile=[1.2, 1.2], mix=.45, warp=.1, size=[[0, .4], [.3, .95], [1, grow]],
               wear=[[0, -.15], [.4, .04], [1, .9]], soft=.55, fade=[[0, 0], [.14, 1], [.55, .8], [1, 0]]), shape=shape, opacity=opacity, glow=0, **k)


def flat(q):
    """縁を溶かした薄いもや。煙のような塊に見せない"""
    return q | dict(width=r4(1.6*q["width"]), opacity=r4(.8*q["opacity"]), material=q["material"] | dict(soft=.95, warp=.18, mix=.3, wear=[[0, -.1], [.4, -.12], [1, .55]]))


def clods(name, count, width, life, angle, lo, hi, color="茶"):
    """飛び散る立体の土くれ。平らな絵の煙だけでは出ない重さを足す"""
    q = dot(name, ramp(color, False)[:3], count, width, life, None, shape=dict(type="cone", radius=r4(1.6*width), angle=angle, speed=[r4(lo), r4(hi)]), emit=.06, gravity=[0, 0, -9.8], floor=.02, bounce=.24, drag=.25, glow=0, vary=dict(width=[.4, 1.5]))
    del q["material"]
    return q | dict(model=dict(kind="rock", tumble=[.6, 1.6], shrink=.2))


# ---- 当たり
@recipe("閃光", "白", "一瞬の光。当たりや発射の出だし", "光", "フラッシュ", at=(0, 0, 1))
def flash(c, s, n, life):
    flare = lambda name, w, axis, gain, col: dot(name, col, 1, w*s, .2*life, dict(map="flare", align=1, gain=gain, size=[[0, .3], [.2, 1], [1, .25]], fade=[[0, 1], [.5, 1], [1, 0]]), star_axis=axis)
    return [dot("flash_halo", deep(c), 1, 1.9*s, .26*life, dict(map="glow", gain=.42, size=[[0, .5], [.25, 1], [1, .85]], fade=[[0, 1], [.35, .8], [1, 0]])),
            flare("flash_wide", 2.3, [1, 0, 0], 1.3, deep(c)[1:]), flare("flash_tall", 1.5, [0, 0, 1], 1.3, deep(c)[2:]),
            dot("flash_ray", deep(c)[1:], 16*n, .085*s, .2*life, dict(map="needle", align=1, aspect=8, gain=1.5, size=[[0, .3], [.3, 1], [1, .5]], fade=[[0, 1], [.5, 1], [1, 0]]),
                shape=dict(type="sphere", radius=r4(.05*s), shell=1, speed=[r4(3*s), r4(9*s)]), drag=11, vary=dict(width=[.5, 1.5])),
            dot("flash_core", deep(c)[3:], 1, .62*s, .15*life, SPIKE(1.9))]


@recipe("火花", "金", "はじけて落ちる粒", "スパーク", "飛び散る")
def sparks(c, s, n, life):
    k = dict(shape=dict(type="cone", radius=r4(.04*s), angle=78, speed=[r4(1.2*s), r4(6.2*s)]), emit=.03, gravity=[0, 0, -8.5], floor=.015, bounce=.42, tint=[[0, "#ffffff"], [.45, "#ffffff"], [1, "#d0704a"]])
    m = dict(map="glow", gain=1.1, size=[[0, 1], [.6, .8], [1, .25]], fade=[[0, 1], [.65, 1], [1, 0]])
    return [dot("sparks", deep(c), 110*n, .042*s**.5, .75*life, m, trail=11, drag=1.2, vary=dict(width=[.4, 1.3]), **k),
            dot("sparks_big", deep(c)[2:], 16*n, .085*s**.5, .95*life, m | dict(gain=2.4), trail=16, drag=.8, **k | dict(shape=dict(type="cone", radius=r4(.04*s), angle=62, speed=[r4(3.4*s), r4(7.4*s)]))),
            dot("sparks_glow", deep(c), 1, .95*s, .22*life, dict(map="glow", gain=.8, size=[[0, .5], [.3, 1], [1, .6]], fade=[[0, 1], [1, 0]]))]


@recipe("針の光", "白", "中心から伸びる鋭い光の束", "放射", "ヒット", at=(0, 0, 1))
def needles(c, s, n, life):
    def fan(name, col, count, w, lo, hi, T, asp, gain):
        return dot(name, col, count*n, w*s, T*life, dict(map="needle", align=1, aspect=asp, gain=gain, size=[[0, .3], [.25, 1], [1, .5]], fade=[[0, 1], [.5, 1], [1, 0]]),
                   shape=dict(type="sphere", radius=r4(.05*s), shell=1, speed=[r4(lo*s), r4(hi*s)]), drag=9, vary=dict(width=[.45, 1.4]))
    return [fan("needles", deep(c), 26, .1, 4, 13, .28, 9, 1.9), fan("needles_accent", pair(c), 12, .08, 3, 10, .25, 9, 1.8), fan("needles_long", deep(c)[2:], 7, .2, 10, 20, .32, 10, 1.9),
            dot("needles_core", deep(c)[2:], 1, .85*s, .2*life, SPIKE(1.1))]


@recipe("破片", "灰", "飛び散って床ではねる欠片", "かけら", "砕ける")
def shards(c, s, n, life):
    m = dict(map="shard", blend="over", turn=420, flip=460, aspect=1.5, size=[[0, .8], [.25, 1], [.8, .9], [1, .3]], fade=[[0, 1], [.85, 1], [1, 0]])
    k = lambda lo, hi, a: dict(shape=dict(type="cone", radius=r4(.12*s), angle=a, speed=[r4(lo*s), r4(hi*s)]), gravity=[0, 0, -9.8], floor=.02, bounce=.36, glow=0)
    return [puffs("shards_dust", haze_of(c), 14*n, .34*s, .8*life, dict(type="ring", radius=r4(.1*s), speed=[r4(.5*s), r4(1.8*s)]), .4, emit=.05, drag=2.5, origin=[0, 0, r4(.12*s)]),
            dot("shards", solid(c), 26*n, .16*s, 1.2*life, m, drag=.4, vary=dict(width=[.45, 1.7]), **k(1.8, 5.4, 55)), dot("shards_chip", solid(c)[1:], 60*n, .055*s, 1.*life, m, drag=.8, vary=dict(width=[.4, 1.4]), **k(1.6, 7., 72)),
            dot("shards_glint", deep(c)[2:], 18*n, .07*s, .8*life, dict(map="star", gain=1.9, size=[[0, .2], [.3, 1], [.5, .2], [.7, 1], [1, 0]]), drag=.6, **k(2., 5.6, 60) | dict(glow=.4))]


def chunks(c, s, n, life, a=60, lo=1.6, hi=5.2):
    """飛び散って床ではねる、小さな岩"""
    q = dot("chunks", ramp(c, False)[:3], 26*n, .075*s, 1.15*life, None, shape=dict(type="cone", radius=r4(.12*s), angle=a, speed=[r4(lo*s), r4(hi*s)]), vary=dict(width=[.35, 1.3]),
            gravity=[0, 0, -9.8], drag=.4, floor=.02, bounce=.35, glow=0)
    del q["material"]
    return [q | dict(model=dict(kind="rock", tumble=[.8, 2.4]))]


@recipe("衝撃の輪", "白", "細い光の輪が影を引いて広がり、ちぎれて消える", "リング", "衝撃波")
def ring(c, s, n, life):
    from .finish import Kit
    k = Kit("光", c, None, s, n, life, 2)
    def hoop(name, col, r, w, T, m, t=0., up=.05, **q):
        T *= life
        e = m.pop("e", (.05, .3))
        return arc(name, col, r*s, w*s, T, dict(tile=[3, .5], detail="streak", detail_tile=[4, .6], mix=.35, warp=.22, taper=[0, 0], erode=[[0, r4(e[0])], [r4(.45*T), r4(e[1])], [r4(T), 1.08]], soft=.22) | m, growth=1, sweep=360, **q) | dict(origin=[0, 0, up], start=r4(t*life))
    out = lambda lo, hi, r=.3: dict(type="ring", radius=r4(r*s), toward="out", speed=[r4(lo*s), r4(hi*s)])
    return [k.split("ring_split", [0, 0], 0, .7, 1.4*life)[0],
            hoop("ring_ink", k.ink, 1.5, .62, .7, dict(map="wisp", blend="over", inner=.55, core=.95, core_width=.02, gain=5, soft=.12, e=(.12, .34)), up=.045, opacity=.9) | dict(glow=0),
            hoop("ring_glow", deep(c)[:4], 1.5, .4, .5, dict(map="wisp", inner=.6, gain=.55, soft=.4), refract=dict(bend=.05)),
            hoop("ring", deep(c)[1:], 1.55, .1, .62, dict(map="streak", core=.35, core_width=.45, core_gain=1.2, gain=1.9, e=(-.1, .22)), up=.055),
            hoop("ring_in", pair(c)[1:], 1.05, .05, .5, dict(map="streak", core=.35, core_width=.45, core_gain=1., gain=1.6, e=(-.1, .25)), .06, up=.055),
            hoop("ring_far", deep(c)[1:], 2.05, .03, .56, dict(map="streak", core=.35, core_width=.5, core_gain=.8, gain=1.4, e=(.1, .38)), .03, up=.055),
            k.spit("ring_spike", [0, 0, r4(.08*s)], 0, 26, .1, .3*life, out(3., 9.), aspect=6., drag=7., emit=.02),
            dot("ring_ray", deep(c)[1:], 30*n, .055*s, .3*life, dict(map="needle", align=1, aspect=8, gain=1.7, size=[[0, .4], [.25, 1], [1, .5]], fade=[[0, 1], [.5, .9], [1, 0]]), shape=out(3.6, 11., .2), drag=8, origin=[0, 0, r4(.07*s)], vary=dict(width=[.4, 1.7])),
            puffs("ring_dust", haze_of(c), 40*n, .26*s, .9*life, out(2.2, 4.6, .4), .5, emit=.05, drag=3.2, origin=[0, 0, r4(.12*s)], soft=r4(.2*s), vary=dict(width=[.5, 1.5])),
            clods("ring_rock", 14*n, .045*s, .9*life, 70, 1.2*s, 4.2*s) | (dict(colors=["#17131a", "#2b2530", "#4a4049"]) if k.black else {}),
            k.cinders("ring_spark", [0, 0, r4(.08*s)], r4(.03*life), 50, .9*life, out(1.2, 5.), .06)]


# ---- 主役
@recipe("斬撃", "水色", "弧を描く刃の光と、ちぎれて残る墨", "剣", "刀", "軌跡", at=(0, 0, 1))
def slash(c, s, n, life):
    from .finish import Kit
    k = Kit("魔力", c, None, s, n, life, 2)
    end = [r4(-.42*s), r4(-.72*s), r4(-.75*s)]
    return [*core("斬撃", c, s, n, life, drop=1.05),
            k.cinders("cut_spark", end, r4(.07*life), 60, .55*life, dict(type="cone", radius=r4(.12*s), angle=70, speed=[r4(1.*s), r4(6.*s)]), .05, gravity=[0, 0, -3.])]


@recipe("光線", "桃", "まっすぐ伸びる太い光。黒い帯が巻き付き、真下の床が割れる", "ビーム", "レーザー", at=(0, 0, 1))
def beam(c, s, n, life):
    from .finish import Kit
    body, k = core("光線", c, s, n, life, drop=1.07), Kit("光", c, None, s, n, life, 2)
    a, b = body[0]["points"][0], body[0]["points"][-1]
    def wire(i):
        """光の肉の外をうねって走る細い線。強い光の中でも細部が残る"""
        t, L = [x/30 for x in range(31)], .62*life
        w = lambda x, k: (.04+(.13+.04*(i % 4))*x)*s*math.sin(k*x*6.2832+1.7*i)
        pts = [(a[0]+(b[0]-a[0])*(.03+.9*x), a[1]+w(x, .7+.23*(i % 3)), a[2]+(b[2]-a[2])*x+w(x, .9+.31*(i % 4)+.1)) for x in t]
        return line(f"wire_{i}", (deep(c)[1:], pair(c)[1:])[i % 3 == 2], pts, (.03+.018*(i % 3))*s, L, dict(map="silk", tile=[2.5, .5], scroll=[-3.5, 0], inner=1.6, core_width=.4, core_gain=.6, taper=[.8, 1.2], erode=[[0, .5], [r4(.12*life), .05], [r4(.4*life), .2], [r4(L), 1.05]], soft=.3, gain=1.5), start=r4(.035*i*life), draw_in=r4(.1*life), origin=list(body[0]["origin"]))
    low = [r4(.2*s), 0, r4(-1.*s+.12)]
    ground = [q | dict(origin=[*q["origin"][:2], r4(q["origin"][2]-1.)]) for i, (x, r) in enumerate(((.95, 1.1), (-.35, .8))) for q in k.split(f"beam_split_{i}", [r4(x*s), 0], r4((.1-.05*i)*life), r, 2.*life, .8, 1.9)]
    track = dict(type="box", size=[r4(3.*s), r4(.3*s), .05], toward="random", speed=[r4(.3*s), r4(1.3*s)])
    return [*ground, *body, *[wire(i) for i in range(4)],
            k.soot("beam_soot", low, r4(.06*life), 22, .3, 1.2*life, track, .9, r4(.5*life), 2.2, .7),
            k.cinders("beam_ember", low, r4(.05*life), 80, 1.3*life, track | dict(toward="up", speed=[r4(.5*s), r4(4.*s)]), r4(.5*life))]


@recipe("光の柱", "金", "床を割って噴き上がる柱。影の帯が巻き付き、先がちぎれる", "柱", "ピラー")
def pillar(c, s, n, life):
    return core("光の柱", c, s, n, life, roles=("土台", "空気", "主役", "余韻"))


@recipe("稲妻", "紫", "枝分かれしてちらつく電気と、割れて光る床", "雷", "落雷")
def lightning(c, s, n, life):
    from .finish import kit as Kit
    many, out = max(1, round(n)), []
    for i in range(many):                                # 量は本数。場所と始まりをずらして並べる
        for q in core("稲妻", c, s, 1, life, 2):
            if i and q["name"].startswith("after"):
                continue
            a = i*2.4
            out.append(q | dict(name=q["name"]+(f"_{i}" if i else ""), seed=q.get("seed", 1)+13*i, start=r4(q.get("start", 0)+.09*i), origin=[r4(.8*s*math.cos(a)), r4(.6*s*math.sin(a)), 0] if i else [0, 0, 0]))
    foot, k = [r4(.1*s), 0, r4(.06*s)], Kit("雷", c, None, s, n, life, 2)
    return [*k.split("bolt_split", foot, 0, .95, 1.6*life), *out[:25],
            dot("bolt_foot", deep(c), 1, 1.3*s, .3*life, dict(map="glow", gain=1., size=[[0, .5], [.2, 1], [1, .7]], fade=[[0, 1], [.4, .8], [1, 0]]), origin=foot),
            k.spit("bolt_soot", foot, r4(.02*life), 16, .1, .5*life, dict(type="cone", radius=r4(.08*s), angle=62, speed=[r4(1.*s), r4(3.8*s)]), drag=4., gravity=[0, 0, r4(.5*s)]),
            k.cinders("bolt_spit", foot, 0, 60, .8*life, dict(type="cone", radius=r4(.04*s), angle=74, speed=[r4(1.*s), r4(5.6*s)]), .04, gravity=[0, 0, -6.], floor=.015, bounce=.4)]


@recipe("水晶", "水色", "床を割って突き出る、縁の光る結晶。最後は粒になって昇る", "氷", "つらら", "槍")
def crystals(c, s, n, life):
    return core("水晶", c, s, n, life, 2, roles=("土台", "主役", "余韻"))


@recipe("魔法陣", "紫", "影の円に輪・文字・星形が描かれ、縁から光の舌が立つ", "陣", "ルーン")
def circle(c, s, n, life):
    return core("魔法陣", c, s, n, life, roles=("土台", "主役", "空気", "余韻"))


@recipe("竜巻", "水色", "濃い影と光の帯が巻いて昇る漏斗。床にも渦が巻く", "渦", "トルネード", "旋風")
def whirl(c, s, n, life):
    return core("竜巻", c, s, n, life, 2, roles=("土台", "主役", "空気", "余韻"))


BOOK["竜巻"]["id"] = "tornado"


# ---- 炎・煙・水
@recipe("炎", "橙", "黒い煤を巻いて燃え上がる舌と、焦げて光る床", "火", "燃える", "ファイア")
def fire(c, s, n, life):
    from .finish import Kit
    k, z = Kit("炎", c, None, s, n, life, 2), .85*s
    return [*k.split("flame_scorch", [0, 0], 0, .8, 2.3*life, .95, 1.5),
            dot("flame_bed", deep(c)[:4], 1, 1.7*s, 1.8*life, dict(map="glow", gain=.3, size=[[0, .7], [.2, 1], [1, .9]], fade=[[0, 0], [.1, 1], [.7, .9], [1, 0]]), origin=[0, 0, r4(.25*s)]), *core("炎", c, z, n, life),
            k.soot("flame_smoke", [0, 0, r4(1.5*z)], r4(.2*life), 24, .36, 1.3*life, dict(type="disc", radius=r4(.3*s), toward="up", speed=[r4(.6*s), r4(2.2*s)]), .9, r4(1.1*life), 1.1, .75, 1.9),
            k.cinders("flame_ember", [0, 0, r4(.3*s)], 0, 110, 1.5*life, dict(type="disc", radius=r4(.4*s), toward="up", speed=[r4(.6*s), r4(3.4*s)]), r4(1.2*life), drag=1.2)]


@recipe("火の粉", "橙", "ゆらゆら昇る小さな光", "残り火", "蛍")
def embers(c, s, n, life):
    k = lambda lo, hi, r: dict(shape=dict(type="disc", radius=r4(r*s), toward="up", speed=[r4(lo*s), r4(hi*s)]), gravity=[0, 0, .6], drag=.8, turbulence=dict(power=3.2, span=r4(.45*s), rate=1.1), tint=[[0, "#ffffff"], [.5, "#ffffff"], [1, "#b8503a"]])
    f = dict(size=[[0, .5], [.15, 1], [.5, .7], [.62, 1.1], [1, .1]], fade=[[0, 0], [.08, 1], [.75, 1], [1, 0]])
    return [dot("embers", deep(c)[1:], 110*n, .05*s**.5, 1.6*life, dict(map="glow", gain=2.3) | f, emit=r4(1.3*life), trail=5, vary=dict(width=[.35, 1.3]), **k(.5, 2., .45)),
            dot("embers_big", deep(c)[1:], 16*n, .12*s**.5, 1.9*life, dict(map="glow", gain=1.7) | f, emit=r4(1.2*life), vary=dict(width=[.5, 1.3]), **k(.4, 1.3, .35)),
            dot("embers_base", deep(c)[:4], 1, 1.5*s, 2.4*life, dict(map="glow", gain=.15, size=[[0, .7], [.2, 1], [1, .8]], fade=[[0, 0], [.12, 1], [.6, .8], [1, 0]]), origin=[0, 0, r4(.1*s)])]


@recipe("煙", "灰", "ふくらんで薄れるかたまり", "スモーク", "土煙", "砂ぼこり")
def smoke(c, s, n, life):
    col, k = ramp(c, False), dict(gravity=[0, 0, .55], drag=1.1, soft=r4(.3*s), turbulence=dict(power=1.5, span=r4(.8*s), rate=.6))
    return [puffs("smoke_deep", col[:3], 46*n, .52*s, 1.9*life, dict(type="cone", radius=r4(.2*s), angle=26, speed=[r4(.8*s), r4(3.2*s)]), .5, 2.1, emit=r4(.9*life), origin=[0, 0, r4(.22*s)], vary=dict(width=[.55, 1.3]), **k),
            puffs("smoke", col[1:], 34*n, .36*s, 1.7*life, dict(type="cone", radius=r4(.16*s), angle=34, speed=[r4(.9*s), r4(3.6*s)]), .38, 2.2, emit=r4(.9*life), origin=[0, 0, r4(.34*s)], vary=dict(width=[.5, 1.4]), **k),
            puffs("smoke_foot", col[:3], 20*n, .36*s, 1.3*life, dict(type="ring", radius=r4(.15*s), speed=[r4(.4*s), r4(1.5*s)]), .42, emit=r4(.5*life), drag=2.2, origin=[0, 0, r4(.14*s)], soft=r4(.2*s))]


@recipe("霧", "水色", "床の近くにただよう薄い層", "もや", "ガス", "毒")
def mist(c, s, n, life):
    col = [haze_of(c, .75)[i] for i in (1, 2, 3)]
    k = dict(drag=.6, soft=r4(.5*s), emit=r4(.9*life), turbulence=dict(power=.8, span=r4(1.2*s), rate=.4))
    return [flat(puffs("mist", col, 60*n, .62*s, 2.6*life, dict(type="disc", radius=r4(1.45*s), speed=[r4(.05*s), r4(.4*s)]), .17, 1.4, origin=[0, 0, r4(.24*s)], vary=dict(width=[.6, 1.4]), **k)),
            flat(puffs("mist_low", ramp(c, False)[1:], 60*n, .36*s, 2.2*life, dict(type="disc", radius=r4(1.7*s), speed=[r4(.1*s), r4(.5*s)]), .14, 1.5, origin=[0, 0, r4(.14*s)], vary=dict(width=[.6, 1.5]), **k)),
            arc("mist_sheet", col, 1.9*s, 1.9*s, 2.8*life, dict(map="cloud", tile=[2, .8], scroll=[.05, .04], detail="wisp", detail_tile=[1.4, .7], mix=.5, warp=.3, blend="over", taper=[0, 0], core=-.97, core_gain=0, inner=.5, erode=[[0, .9], [r4(.7*life), .3], [r4(1.7*life), .35], [r4(2.8*life), 1.05]], soft=.6), sweep=360, opacity=.5, glow=0, origin=[0, 0, r4(.1*s)])]


@recipe("しぶき", "水色", "跳ね上がって落ちる水", "水", "飛沫", "スプラッシュ")
def splash(c, s, n, life):
    k = lambda lo, hi, a, shell: dict(shape=dict(type="cone", radius=r4(.16*s), angle=a, shell=shell, speed=[r4(lo*s), r4(hi*s)]), gravity=[0, 0, -9.8], floor=.015, bounce=.1, friction=.6)
    m = dict(map="glow", align=1, aspect=1.9, gain=1.3, size=[[0, 1], [1, .5]], fade=[[0, 1], [.82, 1], [1, 0]])
    rip = lambda name, r, t, gain: arc(name, deep(c)[1:], r*s, .16*r*s, .8*life, dict(map="silk", tile=[3, .6], warp=.1, taper=[0, 0], core=.3, core_width=.3, core_gain=.6, erode=[[0, 0], [r4(.4*life), .2], [r4(.8*life), 1.05]], gain=gain), growth=1, sweep=360, start=r4(t), origin=[0, 0, r4(.03*s)])
    return [dot("splash_crown", deep(c)[1:], 60*n, .11*s, .7*life, dict(map="needle", align=1, aspect=4, gain=.9, size=[[0, .5], [.3, 1], [1, .3]], fade=[[0, 1], [.5, .8], [1, 0]]), emit=.06, drag=.6, **k(3., 5.2, 30, .9)),
            dot("splash", deep(c)[2:], 150*n, .05*s**.7, 1.*life, m, emit=.07, drag=.3, trail=4, vary=dict(width=[.35, 1.5]), **k(2.2, 6., 36, .5)),
            dot("splash_drop", deep(c)[1:], 22*n, .11*s**.7, 1.05*life, m, emit=.05, drag=.2, vary=dict(width=[.5, 1.3]), **k(3., 5.6, 26, .4)),
            puffs("spray", [*haze_of(c, .7)[1:], "#ffffff"], 22*n, .36*s, .8*life, dict(type="cone", radius=r4(.12*s), angle=34, speed=[r4(1.*s), r4(3.4*s)]), .34, gravity=[0, 0, -2], drag=1.6, emit=.06),
            rip("ripple", 1.1, 0, 1.2), rip("ripple_b", .75, .16*life, .9)]


@recipe("泡", "白", "ふわっと昇ってはじける玉", "バブル", "シャボン玉")
def bubbles(c, s, n, life):
    m = dict(map="bubble", gain=1.5, size=[[0, .2], [.15, 1], [.93, 1.05], [1, 1.5]], fade=[[0, 0], [.08, 1], [.93, 1], [1, 0]])
    k = dict(emit=r4(1.4*life), drag=.4, turbulence=dict(power=2.2, span=r4(.55*s), rate=.8))
    rise = lambda r, lo, hi: dict(type="disc", radius=r4(r*s), toward="up", speed=[r4(lo*s), r4(hi*s)])
    return [dot("bubbles", deep(c)[1:], 40*n, .13*s, 1.9*life, m, shape=rise(.75, .5, 1.3), vary=dict(width=[.35, 1.5]), **k), dot("bubbles_big", deep(c)[1:], 7*n, .27*s, 2.2*life, m | dict(gain=1.2), shape=rise(.55, .4, .8), vary=dict(width=[.7, 1.2]), **k),
            dot("bubbles_fizz", deep(c)[2:], 70*n, .035*s**.5, 1.3*life, dict(map="glow", gain=1.3, fade=[[0, 0], [.15, 1], [.8, 1], [1, 0]]), shape=rise(.8, .4, 1.6), vary=dict(width=[.4, 1.4]), **k),
            dot("bubbles_glint", pair(c)[2:], 12*n, .12*s, 1.6*life, dict(map="star", gain=1.6, size=[[0, 0], [.3, .9], [.5, .1], [.7, 1], [1, 0]]), shape=rise(.7, .4, 1.1), **k)]


# ---- 余韻と空気
@recipe("きらめき", "金", "漂う塵と星の光", "星", "キラキラ", "魔法の粉", at=(0, 0, 1))
def glitter(c, s, n, life):
    k = dict(shape=dict(type="sphere", radius=r4(.9*s), toward="random", speed=[r4(.05*s), r4(.5*s)]), emit=r4(.6*life), gravity=[0, 0, .14], drag=1.2, swirl=.7)
    f = [[0, .2], [.12, 1], [.3, .45], [.48, 1.1], [.66, .35], [.82, .9], [1, 0]]
    return [dot("dust", deep(c)[1:], 130*n, .042*s**.5, 1.4*life, dict(map="glow", gain=2.4, size=f), vary=dict(width=[.35, 1.4]), **k), dot("stars", deep(c)[2:], 34*n, .17*s**.7, 1.5*life, dict(map="star", gain=2.3, size=f), vary=dict(width=[.35, 1.5]), **k),
            dot("stars_accent", pair(c)[2:], 10*n, .26*s**.7, 1.6*life, dict(map="star", gain=1.8, size=f), vary=dict(width=[.5, 1.3]), **k)]


@recipe("ゆがみ", "白", "熱や風で景色がゆらぐ", "陽炎", "熱気")
def haze(c, s, n, life):
    return [arc("haze", ramp(c), .5*s, 1.*s, 1.6*life, dict(map="wisp", taper=[0, 0], erode=.2), sweep=360, origin=[0, 0, r4(.6*s)], tilt=[90, 0, 0], opacity=0, glow=0, refract=dict(noise=.022, size=.16, flow=[0, 0, .8], keys=[[0, 0], [r4(.3*life), 1], [r4(1.6*life), 0]]))]


@recipe("ひび割れ", "橙", "床に走る割れ目と光", "亀裂", "地割れ")
def cracks(c, s, n, life):
    g = [[0, 0], [r4(.06*life), 2.6], [r4(.3*life), 1.5], [r4(1.*life), .9], [r4(1.8*life), 0]]
    flat = dict(sweep=360, origin=[0, 0, .025])
    return [arc("cracks", deep(c), .95*s, .95*s, 1.8*life, dict(map="crack", tile=[1, 1], taper=[0, 0], inner=.25, gain=g), **flat),
            dot("cracks_ember", deep(c)[1:], 34*n, .034*s**.5, 1.2*life, dict(map="glow", gain=2., size=[[0, .6], [.2, 1], [1, .2]], fade=[[0, 0], [.1, 1], [.7, 1], [1, 0]]), shape=dict(type="disc", radius=r4(.75*s), toward="up", speed=[r4(.3*s), r4(1.4*s)]), emit=r4(.8*life), drag=1., turbulence=dict(power=4., span=r4(.45*s), rate=1.))]


def _soil(name, kind, colors, r, life, spread, m, **k):
    """床そのものを変える面。中心から r まで"""
    return arc(name, colors, .7246*r, .7246*r, life, dict(map="cloud", blend="over", surface=kind, taper=[0, 0], spread=[[r4(t*life), v] for t, v in spread]) | m,
               sweep=360, origin=[0, 0, .02], glow=0, drape=dict(height=.5)) | k


def _over(life, a=.72, b=1., top=1.):
    """現れて、保って、消える濃さ"""
    return dict(curves=dict(opacity=[[0, top], [r4(a*life), top], [r4(b*life), 0]]))


@recipe("凍る床", "水色", "床が中心から凍り、割れ目の入った氷が残って溶ける", "氷の床", "凍結", "アイスフィールド")
def freeze(c, s, n, life):
    d, T = deep(c), 3.4*life
    grow = [[0, .04], [.10, .55], [.26, .92], [.40, 1.], [1, 1.02]]
    return [_soil("ice", "ice", [d[0], d[1], d[2], "#f2fbff"], 2.4*s, T, grow, dict(edge_color="#e8fbff", gain=[[0, 2.2], [r4(.3*T), 1.2], [r4(.5*T), 0]], rough=.5)) | _over(T, .74),
            dot("ice_star", d[2:], 46*n, .05*s**.5, .55*life, dict(map="flare", gain=1.7, size=[[0, .1], [.3, 1], [1, .1]], fade=[[0, 0], [.3, 1], [1, 0]]), shape=dict(type="disc", radius=r4(2.1*s), toward="up", speed=[0, r4(.25*s)]), emit=r4(1.6*life), vary=dict(width=[.4, 1.5])),
            dot("ice_chip", d[1:], 34*n, .055*s**.5, .7*life, dict(map="crystal", gain=1.6, turn=200, fade=[[0, 1], [.6, 1], [1, 0]]), shape=dict(type="disc", radius=r4(1.5*s), toward="out", speed=[r4(.5*s), r4(2.2*s)]), velocity=[0, 0, r4(1.7*s)], gravity=[0, 0, -5], emit=r4(.7*life), vary=dict(width=[.4, 1.5])),
            dot("ice_mist", ["#cfe6f7", "#ffffff"], 30*n, .5*s, 1.7*life, dict(map="puff", blend="over", turn=30, detail="cloud", detail_tile=[1.2, 1.2], mix=.5, size=[[0, .5], [1, 1.7]], wear=[[0, 0], [1, .8]], soft=.6, fade=[[0, 0], [.25, 1], [1, 0]]), shape=dict(type="disc", radius=r4(1.9*s), toward="out", speed=[r4(.1*s), r4(.5*s)]), emit=r4(1.5*life), origin=[0, 0, r4(.12*s)], opacity=.26, glow=0, soft=r4(.2*s), drag=1.)]


@recipe("濡れる床", "水色", "水が広がって床が濡れ、空を映して乾く", "水たまり", "水浸し")
def soak(c, s, n, life):
    d, T = deep(c), 3.2*life
    rings = [arc(f"soak_ring_{i}", d[2:], .5*s, .10*s, .9*life, dict(map="silk", tile=[2, .5], core=.2, core_gain=.7, taper=[0, 0], erode=[[0, .1], [r4(.9*life), 1.05]], gain=.8), start=r4(t*life), growth=1, origin=[r4(x*s), r4(y*s), .03]) for i, (t, x, y) in enumerate(((.05, 0, 0), (.5, .7, -.4), (.95, -.6, .5), (1.4, .2, .9)))]
    return [_soil("wet", "wet", ["#141c26", d[1], "#ffffff"], 2.3*s, T, [[0, .05], [.12, .6], [.3, .95], [.45, 1.], [1, 1.]], dict(edge_color=d[2], gain=[[0, .9], [r4(.35*T), .25], [r4(.6*T), 0]], rough=.38)) | _over(T, .7), *rings,
            dot("soak_drop", d[1:], 50*n, .035*s**.5, .6*life, dict(map="bubble", gain=1.6, fade=[[0, 1], [.7, 1], [1, 0]]), shape=dict(type="cone", radius=r4(.2*s), angle=62, speed=[r4(1.2*s), r4(4.2*s)]), gravity=[0, 0, -9.8], emit=.08, vary=dict(width=[.4, 1.5]))]


@recipe("燃え広がる床", "橙", "火が床を走って広がり、焦げと熾火が残る", "焦げる床", "延焼", "焼け野原")
def scorch(c, s, n, life):
    d, T, r = deep(c), 3.4*life, 2.4*s
    run = [[0, .04], [.14, .45], [.34, .85], [.48, 1.], [1, 1.]]
    from .finish import Kit
    k = Kit("炎", c, None, s, n, life, 2)
    red, body = (["#8a1500", "#b81e00", "#f04a10"], ["#d23800", "#ff7a14", "#ffc23c"]) if k.warm else (k.solid[:3], k.solid[1:4])
    def fire(i, a, b, t):
        """縁を追って外へ走る火。暗い大きな舌の前に、明るい舌を重ねる"""
        out = [(b-a)*r/(.55*life)*z for z in (.2, .7)]
        tongue = lambda name, colors, count, wide, top, high, glow: dot(f"burn_{name}_{i}", colors, count*n, wide*s, .62*life, dict(map="flame", blend="over", align=1, aspect=1.5, pivot=-.45, soft=.3, detail="cloud", mix=.34, warp=.14, size=[[0, .35], [.3, 1], [1, .45]], wear=[[0, -.05], [.4, .12], [1, 1.02]], fade=[[0, 0], [.1, 1], [.8, 1], [1, 0]]),
                   start=r4(t*T), star_axis=[0, 0, 1], origin=[0, 0, r4(high*s)], shape=dict(type="ring", radius=r4(a*r), toward="out", speed=[r4(v) for v in out]), velocity=[0, 0, r4(top*s)], emit=r4(.12*T), vary=dict(width=[.4, 1.5], life=[.6, 1.2]),
                   turbulence=dict(power=3., span=r4(.45*s), rate=1.4), glow=glow, soft=r4(.12*s))
        return [tongue("back", red, 40, .40, .55, .12, .12), tongue("body", body, 44, .27, .4, .08, .4)]
    return [_soil("burn", "burn", ["#17100f", "#5a2a18", d[1], d[2], d[-1]], r, T, run, dict(edge_color=d[2], gain=[[0, 1.5], [r4(.36*T), 1.2], [r4(.58*T), .45], [r4(T), .1]], rough=.42)) | _over(T, .8),
            *fire(0, .08, .4, 0), *fire(1, .34, .6, .11), *fire(2, .52, .74, .21), *fire(3, .66, .84, .32),
            dot("burn_ember", d[1:], 110*n, .03*s**.5, 1.3*life, dict(map="glow", gain=2., size=[[0, .6], [.2, 1], [1, .2]], fade=[[0, 0], [.1, 1], [.7, 1], [1, 0]]), shape=dict(type="disc", radius=r4(.85*r), toward="up", speed=[r4(.4*s), r4(1.8*s)]), emit=r4(1.8*life), drag=.8, turbulence=dict(power=4., span=r4(.5*s), rate=1.), vary=dict(width=[.4, 1.5]))]


@recipe("風圧", "白", "当たりから外へ走る風。まわりの草を倒す", "衝撃波の風", "剣圧", "突風の輪")
def gale_ring(c, s, n, life):
    d = deep(c)
    ring = lambda name, r, w, t, g: arc(name, d[1:], r*s, w*s, .6*life, dict(map="wisp", tile=[7, .4], detail="cloud", detail_tile=[9, 1], mix=.5, warp=.2, taper=[0, 0], core=.3, core_gain=.25, soft=.6, erode=[[0, .1], [r4(.6*life), 1.05]], gain=g), start=r4(t*life), growth=1, origin=[0, 0, r4(.05*s)])
    leaf = dot("gale_leaf", ["#4f8f3a", "#8fc85a", "#d9f0a0"], 26*n, .05*s**.5, 1.5*life, None, shape=dict(type="ring", radius=r4(.6*s), toward="out", speed=[r4(2.*s), r4(6.*s)]), velocity=[0, 0, r4(1.6*s)], emit=.1, drag=1.6, gravity=[0, 0, -1.6], turbulence=dict(power=5., span=r4(.6*s), rate=1.), model=dict(kind="leaf", tumble=[.8, 2.4]), origin=[0, 0, r4(.12*s)])
    del leaf["material"]
    return [ring("gale_ring", 3.4, .9, 0, .5), ring("gale_ring_b", 2.2, .6, .07, .35),
            dot("gale_dust", ["#d9d4c4", "#ffffff"], 44*n, .42*s, .8*life, dict(map="puff", blend="over", turn=60, detail="cloud", detail_tile=[1.2, 1.2], mix=.5, size=[[0, .4], [1, 1.8]], wear=[[0, -.1], [1, .9]], soft=.5, fade=[[0, 0], [.1, 1], [1, 0]]), shape=dict(type="ring", radius=r4(.3*s), toward="out", speed=[r4(3.5*s), r4(8.*s)]), emit=.05, drag=3., origin=[0, 0, r4(.1*s)], opacity=.38, glow=0, soft=r4(.2*s)),
            leaf]


@recipe("雨", "水色", "上から降る筋", "レイン")
def rain(c, s, n, life):
    fall = lambda lo, hi: dict(type="box", size=[r4(3.*s), r4(3.*s), .1], toward="up", speed=[r4(-hi*s), r4(-lo*s)])
    k = dict(origin=[0, 0, r4(2.9*s)], emit=r4(1.7*life))
    col = [*haze_of(c, .6)[1:], "#ffffff"]
    m = lambda asp, gain: dict(map="needle", align=1, aspect=asp, gain=gain, fade=[[0, 0], [.06, 1], [.94, 1], [1, 0]])
    floor = dict(shape=dict(type="disc", radius=r4(1.6*s), speed=[0, .001]), emit=r4(1.7*life), start=r4(.35*life), origin=[0, 0, r4(.03*s)])
    return [dot("rain", col, 300*n, .034*s, .5*life, m(17, 1.1), shape=fall(6.2, 7.6), vary=dict(width=[.6, 1.3], life=[.9, 1]), **k), dot("rain_near", col, 46*n, .06*s, .44*life, m(18, .8), shape=fall(7.4, 8.6), vary=dict(life=[.9, 1]), **k),
            dot("rain_hit", col, 130*n, .024*s**.5, .28*life, dict(map="glow", gain=1.6, size=[[0, 1], [1, .4]]), trail=3, gravity=[0, 0, -7], **floor | dict(shape=dict(type="disc", radius=r4(1.6*s), toward="up", speed=[r4(.5*s), r4(1.4*s)])))]


@recipe("雪", "白", "ゆっくり舞い降りる粒", "スノー")
def snow(c, s, n, life):
    k = lambda z, T: dict(shape=dict(type="box", size=[r4(3.2*s), r4(3.2*s), r4(z*s)], toward="up", speed=[r4(-.95*s), r4(-.45*s)]), origin=[0, 0, r4(1.7*s)], emit=r4(T*life), drag=.1, turbulence=dict(power=1.8, span=r4(.8*s), rate=.5))
    f = [[0, 0], [.14, 1], [.85, 1], [1, 0]]
    white = ["#8fa6cc", "#cfdcf2", "#ffffff"] if tone(c) == tone("白") else deep(c)[1:]
    return [dot("snow", white, 190*n, .05*s, 2.8*life, dict(map="glow", gain=1.7, fade=f), vary=dict(width=[.35, 1.5]), **k(2.2, 1.4)), dot("snow_flake", white, 46*n, .12*s, 3.*life, dict(map="flake", gain=1.9, turn=70, fade=f), vary=dict(width=[.5, 1.4]), **k(2., 1.4)),
            dot("snow_near", white, 9*n, .26*s, 2.6*life, dict(map="glow", gain=.45, fade=f), vary=dict(width=[.7, 1.3]), **k(1.8, 1.2))]


def _leafy(name, colors, count, width, kind, s, life, **k):
    q = dot(name, colors, count, width, 2.2*life, None, shape=dict(type="box", size=[r4(2.4*s), r4(1.8*s), r4(1.6*s)], toward="random", speed=[r4(.2*s), r4(1.*s)]), origin=[0, 0, r4(1.5*s)], emit=r4(1.1*life),
            gravity=[0, 0, -1.1], drag=1.1, turbulence=dict(power=3.2, span=r4(.6*s), rate=.8), glow=0, **k)
    del q["material"]
    return q | dict(model=dict(kind=kind, flutter=.6))


@recipe("花びら", "桃", "一枚ずつ舞う立体の花びら", "桜", "花")
def petals(c, s, n, life):
    col = ramp(c, False)
    return [_leafy("petals", [col[1], col[2], col[3]], 40*n, .085*s, "petal", s, life), _leafy("blossoms", [col[1], col[2], col[3]], 6*n, .13*s, "blossom", s, life)]


@recipe("木の葉", "緑", "風に舞う立体の葉", "葉", "落ち葉")
def leaves(c, s, n, life):
    return [_leafy("leaves", ramp(c, False)[:3], 34*n, .11*s, "leaf", s, life), _leafy("leaves_broad", ramp(c, False)[1:], 10*n, .13*s, "broadleaf", s, life)]


# ---- 組み合わせ済みの技の土台
@recipe("爆発", "橙", "閃光、火、黒い煤、割れた床、火の粉まで", "爆炎", "バースト", "破裂", at=(0, 0, .5))
def blast(c, s, n, life):
    from .finish import Kit
    k = Kit("炎", c, None, s, n, life, 2)
    low = [0, 0, r4(-.42*s)]
    return [*[q | dict(origin=[0, 0, r4(q["origin"][2]-.5)]) for q in k.split("blast_split", [0, 0], 0, 1.45, 2.*life)], *core("爆発", c, .95*s, n, life, drop=.5), *flash(c, 1.5*s, n, life),
            clods("blast_rock", 26*n, .085*s, 1.3*life, 58, 2.*s, 7.5*s) | dict(origin=low, model=dict(kind="rock", tumble=[.6, 2.])) | (dict(colors=["#17131a", "#2b2530", "#4a4049"]) if k.black else {}),
            k.cinders("blast_ember", low, r4(.04*life), 150, 1.8*life, dict(type="cone", radius=r4(.35*s), angle=68, speed=[r4(1.*s), r4(8.*s)]), .12),
            dot("blast_needle", deep(c)[2:], 16*n, .06*s, .24*life, dict(map="needle", align=1, aspect=11, gain=1.8, size=[[0, .3], [.25, 1], [1, .5]], fade=[[0, 1], [.5, 1], [1, 0]]), shape=dict(type="cone", radius=r4(.05*s), angle=85, speed=[r4(min(6.*s, 30)), r4(min(20.*s, 100))]), drag=9., origin=[0, 0, r4(-.3*s)], vary=dict(width=[.4, 1.7]))]


@recipe("噴き上げ", "橙", "床が割れて、光と土が上へ吹き出す", "地面爆発", "噴出", "突き上げ")
def eruption(c, s, n, life):
    return [*cracks(c, 1.1*s, n, .8*life)[:1], *[q | dict(start=r4(q["start"]+.06*life)) for q in ring(c, s, n, life)[:3]], *core("噴き上げ", c, s, n, life, 2),
            clods("jet_clod", 26*n, .11*s, 1.1*life, 34, 2.6*s, 6.2*s), clods("jet_crumb", 70*n, .04*s, 1.*life, 48, 2.*s, 7.*s)]           # 立体の土くれを、絵の煙に重ねる


@recipe("溜め", "水色", "まわりの光が中心へ集まり、玉がふくらむ", "チャージ", "集束", "詠唱", at=(0, 0, 1), hit=(.9, (0, 0, 0)))
def charge(c, s, n, life):
    T = 1.2*life
    pull = lambda r, lo, hi: dict(type="sphere", radius=r4(r*s), shell=1, speed=[r4(-hi*s/life), r4(-lo*s/life)])
    def draw(name, col, r, t, tilt):
        L = r4(.62*life)
        return arc(name, col, r*s, .16*s, L, dict(map="wisp", tile=[2, .6], scroll=[1.5, .6], detail="streak", detail_tile=[3, .5], mix=.4, warp=.25, taper=[0, 0], core=.1, core_width=.4, core_gain=.4, erode=[[0, .9], [r4(L*.45), .25], [L, .5]], soft=.4, gain=1.1),
                   start=r4(t*life), sweep=360, tilt=tilt, curves=dict(radius=[[0, r4(r*s)], [L, r4(.06*s)]], width=[[0, r4(.16*s)], [r4(L*.4), r4(.3*s)], [L, r4(.04*s)]]))
    return [draw("charge_ring_a", deep(c), 1.25, .05, [78, 0, 0]), draw("charge_ring_b", pair(c), 1.05, .28, [42, 26, 0]), draw("charge_ring_c", deep(c), 1.15, .5, [96, -30, 0]),
            dot("charge_in", deep(c)[1:], 110*n, .045*s**.5, .6*life, dict(map="glow", gain=1.9, size=[[0, .5], [.5, 1], [1, .3]], fade=[[0, 0], [.3, 1], [.85, 1], [1, 0]]), shape=pull(1.25, 1.5, 2.3), emit=r4(.6*life), trail=9, swirl=1.8, vary=dict(width=[.4, 1.4])),
            dot("charge_needle", deep(c), 30*n, .085*s, .5*life, dict(map="needle", align=1, aspect=7, gain=1.2, fade=[[0, 0], [.35, 1], [.8, 1], [1, 0]]), shape=pull(1.35, 1.5, 2.3), emit=r4(.65*life), vary=dict(width=[.5, 1.4])),
            dot("charge_halo", deep(c)[:4], 1, 1.7*s, T, dict(map="glow", gain=.6, size=[[0, .1], [.75, .75], [.93, 1.05], [1, .1]], fade=[[0, 0], [.2, .5], [.9, 1], [1, 0]])),
            dot("charge_core", deep(c)[2:], 1, .95*s, T, dict(map="flare", gain=1.7, turn=40, size=[[0, .05], [.7, .6], [.93, 1.15], [1, .1]], fade=[[0, 0], [.2, .7], [.95, 1], [1, 0]]))]


@recipe("動いた跡", "水色", "手や剣の通った所に残る光の帯と粒。配置に anchor と leave を書く", "トレイル", "残像", "尾", at=(0, 0, 0))
def wake(c, s, n, life):
    from .finish import rich
    r, T = rich(c), 2.4*life
    m = dict(map="silk", tile=[1.2, 1.2], detail="wisp", detail_tile=[2, 1], mix=.4, warp=.1, inner=1.4, soft=.4)
    trail = lambda name, w, back, gain, **k: line(name, r[1:], [(0, 0, 0), (0, 0, 1)], w*s, T, m | dict(taper=[1.6, .1], gain=[[0, 0], [.1, gain], [r4(T-.3), gain], [r4(T), 0]]) | k, trace=back)
    return [trail("trail_wide", .16, .42, .55), trail("trail_core", .035, .3, 2.2, map="streak", core_width=.5, core_gain=1.2),
            dot("trail_dust", r[2:], 260*n, .016*s**.5, .9*life, dict(map="glow", gain=2.4, size=[[0, 1], [1, .2]], fade=[[0, 1], [.6, .9], [1, 0]]), shape=dict(type="sphere", radius=r4(.05*s), speed=[0, r4(.35*s)]), emit=r4(T-.4), gravity=[0, 0, -.5], drag=1.2, turbulence=dict(power=2., span=r4(.4*s), rate=.8), vary=dict(width=[.4, 1.8], life=[.4, 1.2]))]


@recipe("電撃", "水色", "手元から相手へ走る雷。2点を結ぶ（配置の from・to でつなぐ）", "放電", "チェインライトニング", "雷撃", hit=(.4, (1.8, 0, 1.05)))
def zap(c, s, n, life):
    return core("電撃", c, s, n, life, 2)


@recipe("弾", "水色", "尾を引いて飛ぶ光の玉", "飛翔体", "火球", "ショット", at=(0, 0, 1), hit=(.62, (1.7, 0, 0)))
def bullet(c, s, n, life):
    rows = core("弾", c, s, n, life, 1, 1.)
    for q in rows:
        if q["name"].startswith("core"):                 # 当たりが無いので、終わりは薄くして消す
            q["material"] = q["material"] | dict(fade=[[0, 0], [.06, 1], [.72, 1], [1, 0]])
    return rows


@recipe("岩", "茶", "ごつごつした不透明の塊。隕石や投石に。道を付けて飛ばす", "隕石", "石", "投石", "メテオ", at=(0, 0, 1), hit=(.9, (0, 0, 0)))
def rock(c, s, n, life):
    q = dot("rock", ramp(c, False)[:3], round(n), .34*s, .9*life, None, shape=dict(type="sphere", radius=0 if n < 1.5 else r4(.6*s), speed=[0, 0]), glow=0)
    del q["material"]
    return [q | dict(model=dict(kind="rock", tumble=[.5, .9], shrink=.22))]


# ---- VX34 自作モデルを使う。立体=名前（assets/models）か、モデルの設計 JSON のパス
_solid = [None]                                           # いま作っている物の「立体」の指定


def _shape(default):
    """使うモデルと、細長いか、とがった端は上か下か"""
    from . import solid as own
    kind = _solid[0] or default
    if own.find(kind) is None:
        raise ValueError(f"立体 {kind!r} がありません。{' / '.join(own.names())} か、モデルの設計 JSON のパス")
    f = own.form(dict(kind=kind))
    x, y, z = f.hi-f.lo
    p = f.A[..., :3].reshape(-1, 3)
    wide = lambda a: np.ptp(p[a], axis=0)[:2].max() if a.any() else 9.
    up = wide(p[:, 2] > f.hi[2]-.12*z) <= wide(p[:, 2] < f.lo[2]+.12*z)
    return kind, z > 2.2*max(x, y), 1 if up else -1, z/2


def _thing(name, c, count, width, life, m, **k):
    return dict(name=name, type="particles", colors=deep(c)[:4], start=0, life=r4(life), count=max(1, round(count)), width=r4(min(width, 2)), glow=0, gravity=[0, 0, 0], origin=[0, 0, 0],
                shape=dict(type="sphere", radius=0, speed=[0, 0]), vary=dict(life=[1, 1], width=[1, 1])) | k | dict(model=m)


def _birth(name, c, w, T, gain=.9):
    return dot(name, deep(c), 1, w, T, dict(map="flare", gain=gain, size=[[0, .3], [.2, 1], [1, .2]], fade=[[0, 1], [.3, .9], [1, 0]]), vary=dict(width=[.8, 1.2]))


@recipe("降る立体", "金", "光から現れた立体が降り注ぎ、床に刺さるか砕ける。立体=長剣", "剣の雨", "降り注ぐ", hit=(.3, (0, 0, 0)))
def falling(c, s, n, life):
    kind, long, tip, _ = _shape("長剣")
    w, count = (.62*s, 20*n) if long else (.36*s, 9*n)
    m = dict(kind=kind, flash=.3, appear="melt", appear_time=.16, vanish="melt", vanish_time=r4(.5*life))
    m |= dict(aim="path", point=[0, 0, tip], pivot=[0, 0, r4(.8*tip)], spin=[0, 0]) if long else {"spin": [.4, 1.2], "break": dict(at="floor", pieces=16, speed=[r4(1.*s), r4(3.6*s)], push=[0, 0, r4(1.4*s)], wave=0., inherit=.1)}
    T, drop = 2.3*life, dict(emit=r4(1.1*life), gravity=[0, 0, r4(-9*s)], velocity=[r4(1.3*s), 0, r4(-7.5*s)], floor=0. if long else r4(.3*w), bounce=0, friction=1, seed=11,
                             shape=dict(type="disc", radius=r4(1.45*s), toward="up", speed=[0, 0], even=True), origin=[r4(-.4*s), 0, r4(3.2*s)], vary=dict(life=[1, 1], width=[.8, 1.15]))
    return [_thing("fall", c, count, w, T, m, **drop | dict(children=[dict(on="birth", layer="fall_glow", count=1), dict(on="floor", layer="fall_spark", count=9), dict(on="floor", layer="fall_dust", count=3), dict(on="floor", layer="fall_flash", count=1)]), shadow=.6),
            dot("fall_trail", deep(c)[1:], count, .085*s, .62*life, dict(map="glow", gain=1.3, size=[[0, .3], [.3, 1], [1, .4]], fade=[[0, 0], [.2, 1], [.7, 1], [1, 0]]), trail=22, **drop),
            _birth("fall_glow", c, .55*s, .3*life) | dict(count=round(count)), _birth("fall_flash", c, .7*s, .2*life, 1.3) | dict(count=round(count)),
            dot("fall_spark", deep(c)[1:], 9*count, .035*s**.5, .55*life, dict(map="glow", gain=1.9, size=[[0, 1], [1, .3]], fade=[[0, 1], [.6, 1], [1, 0]]), trail=7, shape=dict(type="cone", radius=.02, angle=66, speed=[r4(1.4*s), r4(4.8*s)]), gravity=[0, 0, -9.], floor=.01, bounce=.4, drag=1.),
            puffs("fall_dust", haze_of(c), 3*count, .38*s, .8*life, dict(type="ring", radius=r4(.08*s), speed=[r4(.4*s), r4(1.3*s)]), .34, drag=2.6, floor=r4(.1*s), gravity=[0, 0, .2])]


@recipe("せり上がる立体", "金", "床を割って立体がせり上がり、立った後に崩れ落ちる。立体=石柱", "突き出す立体", hit=(.25, (0, 0, 0)))
def rising(c, s, n, life):
    kind, _, _, half = _shape("石柱")
    T, many = 3.4*life, max(1, round(n))
    far = 0. if many == 1 else 1.35*s
    w = min((1.2 if many == 1 else .95)/max(half, .45), 1.5)*s
    m = {"kind": kind, "aim": "up", "pivot": "base", "spin": [0, 0], "appear": "rise", "appear_time": r4(.42*life), "vanish": "melt", "vanish_time": r4(.5*life), "flash": r4(.5*life),
         "break": dict(at=r4(1.75*life), pieces=46, speed=[r4(.5*s), r4(1.9*s)], push=[0, 0, r4(.5*s)], source=[0, 0, r4(half)], wave=r4(.28*life), bounce=.22)}
    spot = dict(shape=dict(type="ring", radius=r4(far), speed=[0, 0], even=True)) if far else {}
    t, wide = r4(1.95*life), far+.32*s
    floor_ = dict(type="ring", radius=r4(wide), speed=[r4(.6*s), r4(2.4*s)])
    return [*cracks(c, s*(1 if not far else 1.7), min(n, 2), life),
            _thing("rise", c, many, w, T, m, floor=0., shadow=.8, **spot) | dict(start=r4(.12*life)),
            puffs("rise_dust", haze_of(c), 34*min(n, 3), .36*s, 1.1*life, floor_, .5, emit=r4(.3*life), drag=2.4, origin=[0, 0, r4(.14*s)], soft=r4(.2*s), vary=dict(width=[.5, 1.4])) | dict(start=r4(.1*life)),
            clods("rise_clod", 26*min(n, 3), .06*s, 1.1*life, 42, 1.8*s, 5.2*s) | dict(start=r4(.12*life), shape=dict(type="cone", radius=r4(wide), angle=36, speed=[r4(1.8*s), r4(5.*s)])),
            dot("rise_light", deep(c)[1:], 44*min(n, 3), .06*s, .42*life, dict(map="needle", align=1, aspect=9, gain=1.7, size=[[0, .3], [.3, 1], [1, .4]], fade=[[0, 1], [.5, .9], [1, 0]]), shape=dict(type="ring", radius=r4(wide), toward="up", speed=[r4(3*s), r4(9*s)]), emit=r4(.22*life), drag=5., vary=dict(width=[.5, 1.6])) | dict(start=r4(.12*life)),
            puffs("fall_dust", haze_of(c), 40*min(n, 3), .42*s, 1.1*life, floor_, .46, emit=r4(.45*life), drag=2.2, origin=[0, 0, r4(.16*s)], soft=r4(.2*s), vary=dict(width=[.5, 1.5])) | dict(start=t)]


@recipe("砕ける立体", "橙", "置いてある立体に一撃が入り、断面を光らせて砕け散る。立体=宝箱", "粉砕", "破壊", hit=(.2, (0, 0, .6)))
def shattering(c, s, n, life):
    kind, long, _, half = _shape("石柱")
    t, w = .4*life, (1.05 if long else .72)*s
    up = r4(half*w*.95)
    m = {"kind": kind, "aim": "up", "pivot": "base", "yaw": [25, 25], "spin": [0, 0], "appear": "none", "vanish": "melt", "vanish_time": r4(.6*life),
         "break": dict(at=r4(t), pieces=min(160, round(54*n)), speed=[r4(1.6*s), r4(6.2*s)], push=[r4(1.6*s), 0, r4(1.8*s)], source=[-.12, -.12, r4(half)], wave=.05, heat=.9, bounce=.32)}
    at = dict(origin=[r4(-.12*w), r4(-.12*w), up])
    hit = [q | at | dict(start=r4(t)) for q in needles(c, .8*s, n, life)]
    return [_thing("whole", c, 1, w, 2.7*life, m, floor=0., shadow=.8), *hit,
            dot("burst_spark", deep(c)[1:], 90*n, .04*s**.5, .9*life, dict(map="glow", gain=2., size=[[0, 1], [1, .25]], fade=[[0, 1], [.7, 1], [1, 0]]), trail=9, shape=dict(type="sphere", radius=r4(.2*s), speed=[r4(1.5*s), r4(7*s)]), velocity=[r4(1.4*s), 0, r4(1.*s)], gravity=[0, 0, -8.], floor=.01, bounce=.4, drag=1.1) | at | dict(start=r4(t)),
            puffs("burst_dust", haze_of(c), 34*n, .44*s, 1.2*life, dict(type="sphere", radius=r4(.35*s), speed=[r4(.4*s), r4(2.6*s)]), .42, emit=.08, drag=2.8, velocity=[r4(.6*s), 0, 0], vary=dict(width=[.5, 1.4])) | at | dict(start=r4(t+.02)),
            puffs("floor_dust", haze_of(c), 26*n, .36*s, 1.1*life, dict(type="ring", radius=r4(.4*s), speed=[r4(.5*s), r4(1.9*s)]), .4, emit=r4(.4*life), drag=2.4, origin=[0, 0, r4(.14*s)], soft=r4(.2*s)) | dict(start=r4(t+.35*life))]


@recipe("並ぶ立体", "水色", "光から現れた立体が輪に並び、順に撃ち出される。立体=長剣", "展開", "剣の輪", at=(0, 0, 1.3), hit=(.6, (0, 0, 0)))
def array(c, s, n, life):
    kind, long, tip, _ = _shape("長剣")
    count, T = max(3, round(10*n)), 1.7*life
    m = dict(kind=kind, flash=r4(.7*life), appear="melt", appear_time=r4(.3*life), vanish="melt", vanish_time=.12, orbit=.06, rim=.6)
    m |= dict(aim="out", point=[0, 0, tip], spin=[0, 0], yaw=[0, 0]) if long else dict(aim="up", spin=[.3, .3])
    go = dict(emit=r4(.7*life), seed=5, shape=dict(type="ring", radius=r4(1.05*s), speed=[r4(17*s), r4(17*s)], tilt=[90, 0, 0], even=True), motion=dict(speed=[[0, 0], [.6, 0], [.66, -.03], [.72, 1], [1, 1.2]]), vary=dict(life=[1, 1], width=[1, 1]), gravity=[0, 0, 0])
    hoop = lambda name, r, w, gain, spin, **x: arc(name, deep(c)[1:], r*s, w*s, 2.2*life, dict(map="streak", tile=[4, .5], core_width=.4, core_gain=.8, taper=[0, 0], gain=[[0, 0], [r4(.2*life), gain], [r4(1.6*life), gain], [r4(2.2*life), 0]]) | x, sweep=360, tilt=[90, 0, 0], spin=spin, draw_in=r4(.6*life))
    return [_thing("line", c, count, (.5 if long else .28)*s, T, m, **go | dict(children=[dict(on="birth", layer="line_glow", count=1)])),
            _birth("line_glow", c, .75*s, .4*life, 1.1) | dict(count=count),
            dot("line_trail", deep(c)[1:], count, .06*s, T, dict(map="glow", gain=1.5, fade=[[0, 0], [.7, 0], [.74, 1], [1, .6]]), trail=20, **go),
            hoop("hoop", .62, .05, 1.5, 40), hoop("hoop_in", .36, .02, 1.2, -60), hoop("hoop_rune", .5, .16, 1.1, -26, map="rune", tile=[6, 1], core=.97, core_width=.02),
            dot("line_mote", deep(c)[2:], 70*n, .022*s**.5, 1.3*life, dict(map="glow", gain=2., size=[[0, .3], [.3, 1], [1, .2]], fade=[[0, 0], [.2, 1], [.7, 1], [1, 0]]), shape=dict(type="ring", radius=r4(1.05*s), toward="random", speed=[r4(.1*s), r4(.6*s)], tilt=[90, 0, 0]), emit=r4(1.1*life), gravity=[0, 0, .2], drag=1., turbulence=dict(power=1.6, span=r4(.5*s), rate=.7))]


@recipe("障壁", "水色", "体を包む半透明の球と、足もとの輪", "バリア", "シールド", "結界の球", at=(0, 0, .95))
def barrier(c, s, n, life):
    T = r4(1.5*life)
    keep = [[0, 0], [r4(.12*life), 1], [r4(1.2*life), 1], [T, 0]]
    wall = dict(type="shell", start=0, life=T, growth=0, origin=[0, 0, 0], warp=.0, scroll=.3)
    g = lambda v: [[a, r4(b*v)] for a, b in keep]
    def band(name, col, tilt, w, gain, spin, m="wisp"):
        return arc(name, col, 1.03*s, w*s, T, dict(map=m, tile=[2.4, .6], scroll=[.5, .1], detail="streak", detail_tile=[3, .5], mix=.35, warp=.2, taper=[0, 0], core=.1, core_width=.12, core_gain=.8, erode=[[0, .95], [r4(.2*life), .35], [r4(1.15*life), .4], [T, 1.05]], soft=.35, gain=gain), sweep=360, tilt=tilt, spin=spin)
    return [wall | dict(name="wall_rim", colors=deep(c), radius=r4(1.05*s), rim=.985, glow=.5, opacity=.9, curves=dict(opacity=g(.8))), wall | dict(name="wall_veil", colors=deep(c)[:3], radius=r4(1.03*s), rim=.75, glow=.05, opacity=.03, curves=dict(opacity=g(.035))),
            band("wall_flow_a", deep(c), [70, 20, 0], .34, .8, 40), band("wall_flow_b", pair(c), [100, -35, 0], .26, .6, -55), band("wall_flow_c", deep(c), [18, 60, 0], .22, .55, 70),
            arc("wall_foot", deep(c), 1.*s, .26*s, T, dict(map="rune", tile=[8, 1], taper=[0, 0], core=.97, core_width=.03, gain=g(1.5)), sweep=360, spin=30, origin=[0, 0, r4(-.92*s)]),
            *[q | dict(name="wall_stars", count=max(1, round(24*n))) for q in glitter(c, 1.1*s, n, life)[1:2]]]


# ---- 人物の体。人物のいる場面でだけ見える（body.py・skin.py）
def _worn(name, colors, life, **k):
    return dict(name=name, type="body", start=0, life=r4(life), origin=[0, 0, 0], colors=colors) | k


def _on(p, where=None, **k):
    """粒を、動いている体の面から出す"""
    return p | dict(skin=(dict(where=where) if where else {}) | k)


def _ball(r, a, b, shell=1, toward="random"):
    return dict(type="sphere", radius=r4(r), shell=shell, speed=[r4(a), r4(b)], **({} if toward == "random" else dict(toward=toward)))


def _hoop(name, col, r, w, life, m, **k):
    """床や体のまわりの輪"""
    return arc(name, col, r, w, life, dict(taper=[0, 0]) | m, sweep=360, **k)


def _ink(c):
    """光の後ろに敷く影"""
    from .finish import Shade, under
    return Shade(under(c))


@recipe("消滅", "紫", "体が光へ変わり、足もとからほどけて昇り、消える", "消える粒", "瞬間移動", "ディゾルブ", hit=(.62, None))
def vanish(c, s, n, life):
    """光が体の縁をなぞる 0.3 秒 → 足もとから光に変わって砕ける → 最後のひとつの光 → 余韻。破片と粒は、溶けていく縁から生まれる"""
    A, B, T, D, C = .30*life, 1.30*life, 2.5*life, deep(c), pair(c)
    q = lambda t: r4(t*life)
    u = lambda t, a=0., e=T/life: r4((t-a)/(e-a))
    hot = dict(order="front", layer="vanish_body")
    air = dict(turbulence=dict(power=2.6, span=r4(.55*s), rate=.9), gravity=[0, 0, 2.1], drag=1.0)
    def strand(i):                                       # 体のまわりを昇る帯
        a, r = i*2.1+.5, (.62+.08*(i % 2))*s
        p = [(r*(1-.78*x**1.4)*math.cos(a+7.2*x), r*(1-.78*x**1.4)*math.sin(a+7.2*x), (.05+1.75*x**.9)*s) for x in (j/35 for j in range(36))]
        return line(f"vanish_strand_{i}", (D, C, D)[i], p, .085*s, .95*life, dict(map="wisp", tile=[2.4, .7], scroll=[1.8, 0], inner=1.4, core_width=.10, core_gain=.35, taper=[1.8, 1.2], erode=[[0, .35], [q(.45), .2], [q(.95), 1.05]], soft=.5, gain=.8), start=q(.36+.16*i), draw_in=q(.5))
    I = _ink(c)
    def shade(i):                                        # 帯のすぐ後ろを追う、太い墨の筋
        w = strand(i)
        return w | dict(name=f"vanish_shade_{i}", colors=I, width=r4(2.6*w["width"]), start=r4(w["start"]+.05*life), glow=0, opacity=.85, material=dict(map="streak", blend="over", tile=[2., .6], scroll=[1.5, 0], detail="wisp", detail_tile=[2, .6], mix=.35, taper=[1.8, 1.2], erode=[[0, .4], [q(.45), .28], [q(.95), 1.05]], soft=.3))
    feather = _on(dot("vanish_feather", [D[1], D[3], "#f6faff"], 26*n, .085*s, 1.7*life, None, shape=_ball(.02*s, .05*s, .5*s, 0), emit=r4(B-A), start=r4(A), gravity=[0, 0, .35], drag=1.4, turbulence=dict(power=1.8, span=r4(.8*s), rate=.6), vary=dict(width=[.5, 1.3])), dict(wing=1), out=r4(.7*s), **hot)
    del feather["material"]
    feather["model"] = dict(kind="feather")
    return [
        _worn("vanish_dusk", D, T, dim=dict(amount=[[0, 0], [u(.3), .97], [u(1.6), .97], [1, 0]], color=D[1])),
        _worn("vanish_body", D, B, melt=dict(amount=[[0, 0], [r4(A/B), 0], [1, 1]], size=r4(.15*s), lean=.90, edge=.022, heat=.50, gain=2.6), toward="up", light=dict(power=.5, range=2.4)),
        _worn("vanish_rim", C, B, outline=dict(amount=[[0, 0], [r4(.8*A/B), 1], [1, .8]], power=2.8, gain=1.5), where=dict(hair=1., wing=.7, cloth=.7, trim=.8, metal=.8, gem=1., skin=.5, flower=.6)),
        _hoop("vanish_floor", D, .74*s, .08*s, 1.9*life, dict(map="silk", tile=[2, .18], scroll=[.5, 0], inner=.9, core_width=.5, core_gain=.6, soft=.35, erode=[[0, .95], [q(.25), .08], [q(1.2), .15], [q(1.9), 1.05]], gain=1.2), growth=.04, spin=26, origin=[0, 0, .03]),
        _hoop("vanish_pool", D[:4], .35*s, .70*s, 1.9*life, dict(map="silk", tile=[2, .3], core=0, soft=.95, gain=[[0, 0], [q(.3), .5], [q(1.3), .4], [q(1.9), 0]]), origin=[0, 0, .02]),
        *[shade(i) for i in range(3)],
        *[strand(i) for i in range(3)],
        # 光が抜けた後の灰と、足もとに沈む墨
        _on(dot("vanish_ash", I, 150*n, .072*s, 1.35*life, dict(map="shard", blend="over", turn=160, flip=220, aspect=1.6, size=[[0, .3], [.2, 1], [1, .3]], fade=[[0, 0], [.12, 1], [.65, .9], [1, 0]]), shape=_ball(.01*s, .05*s, .4*s, 0), emit=r4(B-A), start=r4(A+.10*life), glow=0, vary=dict(width=[.3, 1.5], life=[.5, 1.2]), **air), out=r4(.8*s), **hot),
        puffs("vanish_soot", I, 26*n, .46*s, 1.7*life, dict(type="ring", radius=r4(.30*s), toward="out", speed=[r4(.15*s), r4(.7*s)]), .34, emit=q(.8), drag=1.6, origin=[0, 0, r4(.12*s)], soft=r4(.25*s), start=r4(A)),
        _on(dot("vanish_shard", [D[1], D[2], D[3]], 170*n, .066*s, .95*life, dict(map="shard", turn=200, flip=260, gain=1.7, size=[[0, .35], [.12, 1], [1, .15]], fade=[[0, 1], [.55, 1], [1, 0]]), shape=_ball(.01*s, .05*s, .45*s, 0), emit=r4(B-A), start=r4(A), vary=dict(width=[.3, 1.5], life=[.5, 1.2]), **air), out=r4(1.1*s), **hot),
        _on(dot("vanish_ember", D[1:], 420*n, .026*s, 1.25*life, dict(map="glow", gain=2.4, size=[[0, .6], [.15, 1], [1, .15]], fade=[[0, 1], [.6, 1], [1, 0]]), shape=_ball(.01*s, .02*s, .3*s, 0), emit=r4(B-A), start=r4(A), vary=dict(width=[.35, 1.9], life=[.4, 1.3]), **air), out=r4(.6*s), **hot),
        _on(dot("vanish_glow", D[:4], 70*n, .30*s, .34*life, dict(map="glow", gain=.42, size=[[0, .5], [.3, 1], [1, .6]], fade=[[0, 0], [.25, 1], [1, 0]]), shape=_ball(.001, 0, .001, 0), emit=r4(B-A), start=r4(A), gravity=[0, 0, 0]), lift=r4(.05*s), **hot),
        feather,
        # 最後のひとつの光
        dot("vanish_last", D, 1, .95*s, .5*life, dict(map="glow", gain=[[0, 0], [q(.12), 1.5], [q(.5), 0]], size=[[0, .3], [.24, 1], [1, .25]]), start=q(1.02), origin=[0, 0, r4(1.62*s)]),
        dot("vanish_star", D[3:], 1, 1.15*s, .42*life, dict(map="flare", gain=1.6, size=[[0, 0], [.3, 1], [1, 0]]), start=q(1.05), origin=[0, 0, r4(1.62*s)]),
        _hoop("vanish_ring", D[1:], .95*s, .05*s, .55*life, dict(map="silk", tile=[3, .6], core_width=.4, core_gain=.6, erode=[[0, .1], [q(.55), 1.05]], soft=.35, gain=1.1), growth=1, start=q(1.10), origin=[0, 0, r4(1.62*s)]),
        dot("vanish_mote", D[2:], 60*n, .03*s, 1.4*life, dict(map="glow", gain=1.7, size=[[0, .3], [.3, 1], [1, .2]], fade=[[0, 0], [.2, 1], [.6, 1], [1, 0]]), shape=dict(type="box", size=[r4(.7*s), r4(.6*s), r4(1.3*s)], toward="up", speed=[r4(.15*s), r4(.6*s)]), emit=q(.9), start=q(.95), origin=[0, 0, r4(1.1*s)], turbulence=dict(power=1.4, span=r4(.5*s), rate=.8), vary=dict(width=[.4, 1.5]))]


@recipe("体が現れる", "水色", "床の光から、光の姿が組み上がり、色を取り戻す", "登場", "出現", "実体化", hit=(.6, None))
def emerge(c, s, n, life):
    """床に陣が開く 0.35 秒 → まわりの光が集まって足もとから光の姿ができる → 弾けて色が戻る → 余韻。粒は、できていく縁へ吸い寄せられる"""
    A, B, T, D, C = .35*life, 1.55*life, 2.9*life, deep(c), pair(c)
    q = lambda t: r4(t*life)
    u = lambda t: r4(t*life/T)
    E, F = r4(B-A), r4(B-.17*life)                       # F：頭の先まで組み上がる時刻
    hot = dict(order="front", layer="emerge_body")
    rise = lambda name, col, r, w, m, up, **k: _hoop(name, col, r*s, w*s, B-.75*A, m, keys=[[0, 0, 0, r4(.06*s)], [r4(.25*A), 0, 0, r4(.06*s)], [r4(B-.75*A), 0, 0, r4(up*s)]], start=r4(.75*A), **k)
    return [
        _worn("emerge_dusk", D, T, dim=dict(amount=[[0, 0], [u(.3), .96], [u(1.55), .98], [u(1.75), .9], [1, 0]], color=D[1])),
        _worn("emerge_body", D, B, melt=dict(amount=[[0, 1], [r4(A/B), 1], [1, 0]], size=r4(.15*s), lean=.84, edge=.026, heat=.62, gain=2.4), toward="down", light=dict(power=.6, range=2.4)),
        _worn("emerge_flash", D, .75*life, wash=dict(amount=[[0, .8], [.15, .62], [1, 0]], form=.9, gain=.95, color=D[2]), outline=dict(amount=[[0, 1], [.5, .7], [1, 0]], power=2.2, gain=2.), light=dict(power=.6, range=2.8)) | dict(start=F),
        # 床の陣
        _hoop("emerge_seal", D, .92*s, .075*s, 2.3*life, dict(map="silk", tile=[2, .18], scroll=[.5, 0], inner=.9, core_width=.5, core_gain=.6, soft=.35, erode=[[0, .95], [q(.3), .08], [q(1.6), .15], [q(2.3), 1.05]], gain=1.2), origin=[0, 0, .03], spin=26),
        _hoop("emerge_rune", C[1:], .77*s, .13*s, 2.2*life, dict(map="rune", tile=[12, 1], core_width=.2, core_gain=.2, soft=.2, erode=[[0, .95], [q(.4), .12], [q(1.5), .2], [q(2.2), 1.05]], gain=.9), origin=[0, 0, .035], spin=-20, start=q(.08)),
        _hoop("emerge_pool", D[:4], .40*s, .80*s, 2.1*life, dict(map="silk", tile=[2, .3], core=0, soft=.95, gain=[[0, 0], [q(.35), .5], [q(1.5), .4], [q(2.1), 0]]), origin=[0, 0, .02]),
        puffs("emerge_soot", _ink(c), 26*n, .44*s, 1.5*life, dict(type="ring", radius=r4(.85*s), toward="out", speed=[r4(-.7*s), r4(-.2*s)]), .32, emit=q(1.), drag=1.2, origin=[0, 0, r4(.14*s)], soft=r4(.25*s), start=q(.05)),
        # できていく高さを昇る輪
        rise("emerge_ring", D, .60, .05, dict(map="silk", tile=[3, .6], scroll=[.8, 0], core_width=.4, core_gain=.8, soft=.3, gain=[[0, 0], [q(.12), 1.3], [q(1.1), 1.2], [r4(B-.75*A), 0]]), 1.72, spin=60),
        rise("emerge_veil", D[:4], .60, .34, dict(map="silk", tile=[5, .4], scroll=[.6, 0], core=0, soft=.9, gain=[[0, 0], [q(.12), .4], [q(1.1), .35], [r4(B-.75*A), 0]]), 1.60),
        # 集まる光。縁が届く少し前に生まれ、体の面へ着く
        _on(dot("emerge_gather", D[1:], 420*n, .026*s, .46*life, dict(map="glow", gain=2.3, size=[[0, .3], [.5, 1], [1, .5]], fade=[[0, 0], [.3, 1], [1, 1]]), emit=r4(E-.40*life), start=r4(.45*A), trail=9, turbulence=dict(power=1.2, span=r4(.5*s), rate=.8), vary=dict(width=[.35, 1.7], life=[.7, 1.])), lead=q(.40), lift=r4(.62*s), out=r4(-2.1*s), **hot),
        _on(dot("emerge_chip", D[2:], 150*n, .055*s, .40*life, dict(map="shard", turn=160, flip=200, gain=1.6, size=[[0, .3], [.5, 1], [1, .2]], fade=[[0, 0], [.3, 1], [1, .6]]), emit=r4(E-.34*life), start=r4(.5*A), vary=dict(width=[.4, 1.4])), lead=q(.34), lift=r4(.42*s), out=r4(-1.7*s), **hot),
        _on(dot("emerge_glow", D[:4], 80*n, .30*s, .32*life, dict(map="glow", gain=.42, size=[[0, .5], [.3, 1], [1, .6]], fade=[[0, 0], [.25, 1], [1, 0]]), emit=E, start=r4(A)), lift=r4(.05*s), **hot),
        # 弾けて色が戻る
        _on(dot("emerge_star", D[3:], 1, 1.25*s, .42*life, dict(map="flare", gain=1.4, size=[[0, .2], [.18, 1], [1, 0]]), start=r4(F-.04*life)), spot=True, stick=True, lift=r4(.14*s)),
        dot("emerge_needle", D[1:], 26*n, .042*s, .32*life, dict(map="needle", align=1, aspect=10, gain=1.6, size=[[0, .3], [.25, 1], [1, .5]], fade=[[0, 1], [.5, 1], [1, 0]]), shape=_ball(.3*s, 3.*s/life, 9.*s/life), drag=7, start=F, origin=[0, 0, r4(1.05*s)], vary=dict(width=[.4, 1.5])),
        _hoop("emerge_wave", D, 1.9*s, .36*s, .6*life, dict(map="wisp", tile=[3, .5], detail="streak", detail_tile=[4, .6], mix=.35, warp=.2, core=.3, core_width=.3, core_gain=.8, erode=[[0, .05], [q(.6), 1.05]], soft=.35, gain=1.2), growth=1, refract=dict(bend=.02), origin=[0, 0, .05], start=F),
        _on(dot("emerge_shed", D[1:], 190*n, .028*s, 1.1*life, dict(map="glow", gain=2.1, size=[[0, .4], [.15, 1], [1, .1]], fade=[[0, 1], [.6, 1], [1, 0]]), shape=_ball(.01*s, .05*s, .4*s, 0), emit=q(.12), start=F, drag=2., gravity=[0, 0, .2], turbulence=dict(power=1.6, span=r4(.5*s), rate=.8), vary=dict(width=[.35, 1.8], life=[.5, 1.2])), out=r4(2.2*s)),
        _on(dot("emerge_glint", D[3:], 16*n, .17*s, .34*life, dict(map="star", gain=1.8, turn=40, size=[[0, 0], [.35, 1], [1, 0]]), emit=q(.9), start=r4(B+.1*life), vary=dict(width=[.4, 1.4])), dict(metal=1., gem=4., trim=.3), stick=True)]


@recipe("体の光", "水色", "光が胸へ集まり、飾りと羽が灯って解き放たれる", "覚醒", "強化", "強化の光", "覚醒の光", hit=(.28, None))
def surge(c, s, n, life):
    """溜め 1.0 秒 → 解放 → 余韻。銀の飾り・石・羽など、衣装の作りに沿って胸から外へ灯し、まわりを落として、体の光で顔と床を照らす"""
    R, T, D, C = 1.*life, 3.75*life, deep(c), pair(c)
    u = lambda t: r4(t*life/T)                           # 秒 → 体の効果の、一生の割合
    q = lambda t: r4(t*life)
    chest = [0, 0, r4(1.16*s)]
    def body(name, colors=D, **k):
        return dict(name=name, type="body", start=0, life=r4(T), origin=[0, 0, 0], colors=colors) | k
    def on(p, where=None, **k):                          # 粒を、動いている体の面から出す
        return p | dict(skin=(dict(where=where) if where else {}) | k)
    def hoop(name, col, r, w, m, t, grow, wear, z, **k):   # 背の光輪
        return arc(name, col, r*s, w*s, T-R-.35*life, dict(taper=[0, 0], erode=[[q(a), b] for a, b in wear]) | m, growth=grow, sweep=360, tilt=[90, 0, 0], origin=[0, r4(z*s), r4(1.42*s)], start=r4(R+t*life), **k)
    ball = lambda r, a, b, shell=1: dict(type="sphere", radius=r4(r*s), shell=shell, speed=[r4(a*s/life), r4(b*s/life)])
    pop = [[0, .3], [.25, 1], [1, .5]]
    plume = on(dot("feather", [D[1], D[3], "#f6faff"], 30*n, .095*s, 2.3*life, None, shape=ball(.02, .05, .5, 0), emit=q(.7), gravity=[0, 0, -.55], drag=1.9, turbulence=dict(power=1.6, span=r4(.8*s), rate=.6), start=r4(R+.06*life), vary=dict(width=[.55, 1.3]), glow=.25),
               dict(wing=1), order="out", out=r4(2.1*s))
    del plume["material"]
    plume["model"] = dict(kind="feather")
    return [
        body("dusk", dim=dict(amount=[[0, 0], [u(.5), .82], [u(1), .985], [u(1.12), .955], [u(2.7), .94], [1, 0]], color=D[1])),
        body("ignite", where=dict(metal=1., gem=1.5, trim=.9, wing=.62, flower=.35, eye=.38, hair=.1), light=dict(power=.55, range=2.3),
             ignite=dict(amount=[[0, 0], [u(.15), .8], [u(1.06), 1], [u(2.6), .85], [1, 0]], reach=[[0, .02], [u(.75), .16], [u(1), .2], [u(1.42), 1.9], [1, 2.]], width=.13, speed=r4(.75/life), pulse=1.7, gain=1.5)),
        body("rim", C, where=dict(hair=1., wing=.55, cloth=.55, flower=.5, skin=.3, trim=.3, metal=.2), outline=dict(amount=[[0, 0], [u(1), .12], [u(1.1), 1], [u(2.5), .7], [1, 0]], power=3., gain=1.5)),
        # 溜め：光が胸へ集まる
        dot("gather", D[1:], 110*n, .02*s, .62*life, dict(map="glow", gain=2.2, size=[[0, .4], [.6, 1], [1, .3]], fade=[[0, 0], [.25, 1], [1, 1]]), shape=ball(1.25, -1.9, -1.4, .6), emit=q(.5), trail=11, swirl=.7, origin=chest, vary=dict(width=[.35, 1.5], life=[.9, 1])),
        dot("gather_mote", D[2:], 26*n, .05*s, .9*life, dict(map="star", gain=1.5, size=[[0, 0], [.4, 1], [1, .1]]), shape=ball(.9, -.8, -.5, .6), emit=q(.2), origin=chest, vary=dict(width=[.4, 1.4])),
        on(dot("seed", D, 1, .62*s, 1.2*life, dict(map="glow", gain=[[0, 0], [q(.5), .5], [q(1), 1.5], [q(1.2), 0]], size=[[0, .25], [.7, .6], [1, 1]])), spot=True, stick=True, lift=r4(.12*s)),
        on(dot("seed_star", D[3:], 1, .85*s, .42*life, dict(map="flare", gain=1.7, size=[[0, 0], [.55, .5], [.8, 1], [1, .2]]), start=q(.7)), spot=True, stick=True, lift=r4(.12*s)),
        # 解放
        on(dot("burst", D, 1, min(2, 2*s), .4*life, dict(map="glow", gain=.55, size=[[0, .35], [.12, 1], [1, 1.15]], fade=[[0, 1], [.2, .8], [1, 0]]), start=r4(R)), spot=True, stick=True, lift=r4(.15*s)),
        on(dot("burst_core", D[3:], 1, .62*s, .17*life, dict(map="glow", gain=2.2, size=[[0, .6], [.2, 1], [1, .5]], fade=[[0, 1], [.3, 1], [1, 0]]), start=r4(R)), spot=True, stick=True, lift=r4(.15*s)),
        dot("needle", D[1:], 34*n, .048*s, .3*life, dict(map="needle", align=1, aspect=11, gain=1.7, size=pop, fade=[[0, 1], [.5, 1], [1, 0]]), shape=ball(.25, 4, 13), drag=7, start=r4(R), origin=chest, vary=dict(width=[.4, 1.5])),
        arc("wave", D, 2.3*s, .5*s, .62*life, dict(map="wisp", tile=[3, .5], detail="streak", detail_tile=[4, .6], mix=.35, warp=.22, core=.3, core_width=.3, core_gain=.9, taper=[0, 0], erode=[[0, .02], [q(.2), .2], [q(.62), 1.05]], soft=.35, gain=1.4),
            growth=1, sweep=360, refract=dict(bend=.03), origin=[0, 0, .05], start=r4(R)),
        arc("wave_in", C, 1.5*s, .18*s, .5*life, dict(map="silk", tile=[4, .5], core=.3, core_width=.3, core_gain=.8, taper=[0, 0], erode=[[0, .05], [q(.5), 1.05]], soft=.35, gain=1.2), growth=1, sweep=360, origin=[0, 0, .04], start=q(1.07)),
        puffs("dust", D[:3], 34*n, .42*s, 1.1*life, dict(type="ring", radius=r4(.45*s), toward="out", speed=[r4(1.6*s), r4(3.6*s)]), .2, emit=.05, drag=3., origin=[0, 0, r4(.14*s)], soft=r4(.25*s), start=r4(R)),
        # 背の光輪。解放で開き、ゆっくり回る
        hoop("halo", D, .70, .075, dict(map="silk", tile=[3, .6], scroll=[.5, 0], inner=.9, core_width=.35, core_gain=.6, soft=.35, gain=1.2), .05, .22, [[0, .9], [.16, .1], [1.6, .22], [2.4, 1.05]], .34, spin=24),
        hoop("halo_glow", D[:4], .70, .55, dict(map="silk", tile=[1, .2], core=0, soft=.95, gain=.26), .05, .22, [[0, .9], [.16, 0], [1.6, 0], [2.4, 1.05]], .37),
        hoop("halo_out", D[1:], .96, .035, dict(map="silk", tile=[2, 1], scroll=[-.6, 0], core_width=.5, core_gain=.5, soft=.3, gain=1.), .14, .40, [[0, .95], [.3, .25], [1.5, .35], [2.3, 1.05]], .36, spin=-30),
        hoop("halo_rune", C[1:], .83, .12, dict(map="rune", tile=[10, 1], core_width=.2, core_gain=.2, soft=.2, gain=.8), .12, .32, [[0, .9], [.35, .15], [1.5, .3], [2.3, 1.05]], .35, spin=14),
        dot("back", D[:4], 1, min(2, 2*s), T-R, dict(map="glow", gain=[[0, 0], [q(.08), .55], [q(.5), .26], [q(1.7), .2], [q(2.7), 0]], size=[[0, .6], [.08, 1], [1, 1]]), start=r4(R), origin=[0, r4(.55*s), r4(1.25*s)]),
        # 余韻：床を渡る輪、昇る粒、羽から舞う光と羽根、飾りのきらめき
        *[arc(f"pulse_{i}", D[:4], (1.25+.25*i)*s, .16*s, 1.1*life, dict(map="silk", tile=[5, .6], scroll=[.4, 0], taper=[0, 0], inner=.8, core_width=.3, core_gain=.3, erode=[[0, .9], [q(.2), .25], [q(1.1), 1.05]], soft=.4, gain=.8), growth=1, sweep=360, origin=[0, 0, r4(.035+.004*i)], start=q(1.35+.55*i)) for i in range(3)],
        dot("rise", D[1:], 70*n, .026*s, 1.5*life, dict(map="glow", gain=1.5, size=[[0, .3], [.3, 1], [1, .2]], fade=[[0, 0], [.2, 1], [.6, 1], [1, 0]]), shape=dict(type="ring", radius=r4(.75*s), shell=.7, toward="up", speed=[r4(.35*s), r4(1.5*s)]), emit=q(1.7),
            turbulence=dict(power=1.6, span=r4(.5*s), rate=.8), start=r4(R), origin=[0, 0, .05], vary=dict(width=[.3, 1.4])),
        on(dot("wing_dust", D[1:], 230*n, .03*s, 1.5*life, dict(map="glow", gain=2.3, size=[[0, .3], [.15, 1], [.6, .7], [1, .1]], fade=[[0, 0], [.08, 1], [.7, 1], [1, 0]]), shape=ball(.02, .02, .2, 0), emit=q(1.9), gravity=[0, 0, .28], drag=1.2, turbulence=dict(power=2.2, span=r4(.5*s), rate=.9), start=q(1.1), vary=dict(width=[.3, 1.6])),
           dict(wing=1., hair=.12, cloth=.12), order="out", out=r4(.55*s)),
        plume,
        on(dot("glint", D[3:], 30*n, .2*s, .34*life, dict(map="star", gain=1.9, turn=40, size=[[0, 0], [.35, 1], [1, 0]]), shape=ball(.001, 0, .001, 0), emit=q(2.), start=q(1.05), vary=dict(width=[.4, 1.4])), dict(metal=1., gem=4., trim=.3), stick=True)]


@recipe("体の閃光", "赤", "当たった瞬間、体が光の影になり、色が胸から抜けていく", "被弾", "変身", "被弾の閃光", "変身の閃光", hit=(.12, None))
def struck(c, s, n, life):
    """白い影 2 コマ → 色の影 → 胸から外へ色が抜ける。当たった所の光と火花、体から剥がれる粒、床の波、短い暗転までそろえる"""
    D, C, I = deep(c), pair(c), _ink(c)
    q = lambda t: r4(t*life)
    chest = dict(spot=True, stick=True, lift=r4(.15*s))
    return [
        _worn("struck_dusk", D, 1.05*life, dim=dict(amount=[[0, .98], [.45, .93], [1, 0]], color=D[1])),
        _worn("struck_white", D, .085*life, wash=dict(amount=1., form=.10, gain=1.5, color="#ffffff"), light=dict(power=1.1, range=3.)),
        _worn("struck_body", D, .42*life, wash=dict(amount=[[0, .96], [.25, .8], [1, 0]], form=.85, gain=1.05, color=D[2]), outline=dict(amount=[[0, 1], [.5, .9], [1, 0]], power=1.9, gain=2.4, color=D[3]), light=dict(power=.9, range=3.)) | dict(start=q(.085)),
        _worn("struck_ripple", D, .62*life, ignite=dict(amount=[[0, 1], [.55, .8], [1, 0]], reach=[[0, .1], [.75, 1.9]], width=.16, pulse=.6, gain=1.2)) | dict(start=q(.10)),
        dot("struck_ink", I, 30*n, .062*s, .34*life, dict(map="flame", blend="over", align=1, aspect=7, turn=6, size=[[0, .3], [.2, 1], [1, .7]], wear=[[0, 0], [.35, .2], [1, 1.]], soft=.2, fade=[[0, 1], [.6, 1], [1, 0]]), shape=_ball(.42*s, 4.*s/life, 11.*s/life), drag=8, glow=0, opacity=.95, origin=[0, 0, r4(1.12*s)], start=q(.02), vary=dict(width=[.35, 1.9], life=[.6, 1.2])),
        _on(dot("struck_core", D[3:], 1, .85*s, .15*life, dict(map="glow", gain=2.3, size=[[0, .7], [.25, 1], [1, .5]], fade=[[0, 1], [.35, 1], [1, 0]])), **chest),
        _on(dot("struck_halo", D, 1, 1.9*s, .36*life, dict(map="glow", gain=.7, size=[[0, .5], [.15, 1], [1, 1.1]], fade=[[0, 1], [.2, .8], [1, 0]])), **chest),
        _on(dot("struck_star", D[3:], 1, 2.1*s, .24*life, dict(map="flare", gain=1.8, turn=0, size=[[0, .5], [.2, 1], [1, .1]])), **chest),
        dot("struck_needle", D[1:], 30*n, .05*s, .26*life, dict(map="needle", align=1, aspect=11, gain=1.8, size=[[0, .35], [.25, 1], [1, .5]], fade=[[0, 1], [.5, 1], [1, 0]]), shape=_ball(.15*s, 5.*s/life, 15.*s/life), drag=8, origin=[0, 0, r4(1.18*s)], vary=dict(width=[.4, 1.6])),
        # 床に残るひび
        _hoop("struck_scar", I, .85*s, .85*s, 1.35*life, dict(map="crack", blend="over", tile=[1, 1], inner=.25, gain=1., erode=[[0, .3], [q(.06), -.25], [q(1.), -.2], [q(1.35), 1.05]], soft=.3), origin=[0, 0, .05], glow=0, opacity=.9),
        _hoop("struck_scar_glow", D, .85*s, .85*s, .8*life, dict(map="crack", tile=[1, 1], inner=.25, gain=[[0, 0], [q(.05), 2.2], [q(.3), 1.6], [q(.8), 0]]), origin=[0, 0, .055]),
        dot("struck_spark", [D[1], D[3], "#ffffff"], 90*n, .03*s, .55*life, dict(map="glow", align=1, aspect=3.2, gain=2.6, size=[[0, 1], [1, .2]], fade=[[0, 1], [.6, 1], [1, 0]]), shape=_ball(.12*s, 1.5*s/life, 7.*s/life), drag=2.6, gravity=[0, 0, -5.], origin=[0, 0, r4(1.18*s)], vary=dict(width=[.35, 1.6], life=[.4, 1.2])),
        _hoop("struck_ring", D, 1.15*s, .16*s, .34*life, dict(map="wisp", tile=[3, .5], core=.3, core_width=.3, core_gain=.9, erode=[[0, .02], [q(.34), 1.05]], soft=.35, gain=1.4), growth=1, tilt=[90, 0, 0], refract=dict(bend=.018), origin=[0, r4(-.18*s), r4(1.18*s)]),
        _hoop("struck_wave", D, 1.7*s, .34*s, .5*life, dict(map="wisp", tile=[3, .5], detail="streak", detail_tile=[4, .6], mix=.35, core=.3, core_width=.3, core_gain=.8, erode=[[0, .06], [q(.5), 1.05]], soft=.35, gain=1.1), growth=1, origin=[0, 0, .05], start=q(.04)),
        puffs("struck_dust", D[:3], 22*n, .34*s, .8*life, dict(type="ring", radius=r4(.35*s), toward="out", speed=[r4(1.2*s), r4(2.8*s)]), .16, emit=.04, drag=3., origin=[0, 0, r4(.12*s)], soft=r4(.25*s), start=q(.03)),
        _on(dot("struck_shed", D[1:], 260*n, .026*s, .8*life, dict(map="glow", gain=2.3, size=[[0, .5], [.12, 1], [1, .1]], fade=[[0, 1], [.5, 1], [1, 0]]), shape=_ball(.01*s, .1*s, .6*s, 0), emit=q(.34), start=q(.10), drag=2.2, gravity=[0, 0, .25], turbulence=dict(power=2., span=r4(.45*s), rate=.9), vary=dict(width=[.3, 1.8], life=[.4, 1.2])), order="front", layer="struck_ripple", out=r4(1.8*s))]


@recipe("体の走査", "緑", "やわらかい光の輪が足もとから昇り、通った所がきらめく", "スキャン", "回復の光", hit=(.7, None))
def sweep(c, s, n, life):
    """床の陣 → 光の線が体の形に沿って昇る（1.3 秒）→ 胸で灯って静まる。粒ときらめきは、線が通った所から生まれる"""
    A, B, T, D, C = .30*life, 1.30*life, 2.7*life, deep(c), pair(c)
    q = lambda t: r4(t*life)
    u = lambda t: r4(t*life/T)
    hot = dict(order="front", layer="sweep_body")
    top = 1.66*s
    def rise(name, col, r, w, m, dz=0., **k):
        return _hoop(name, col, r*s, w*s, B, m, keys=[[0, 0, 0, r4(.03+dz*s)], [r4(B), 0, 0, r4(top+dz*s)]], start=r4(A), **k)
    span = [[0, 0], [q(.12), 1], [q(1.12), 1], [r4(B), 0]]
    lit = lambda g: [[t, r4(g*v)] for t, v in span]
    return [
        _worn("sweep_dusk", D, T, dim=dict(amount=[[0, 0], [u(.3), .96], [u(1.75), .95], [1, 0]], color="#0c1830")),
        _worn("sweep_body", D, 1.3*B, lines=dict(amount=[[0, 0], [.05, 1], [.76, 1], [1, 0]], kind="scan", speed=r4(.6667/B), cover=.42, gain=2.1), where=dict(cloth=.85, trim=1.3, metal=1.3, gem=1.6, hair=.8, wing=.9, flower=.9, skin=.4), toward="up", light=dict(power=.20, range=2.2)) | dict(start=r4(A)),
        _worn("sweep_bloom", D, 1.1*life, ignite=dict(amount=[[0, 0], [.2, 1], [.5, .8], [1, 0]], reach=[[0, .1], [.6, 1.9]], width=.14, pulse=.8, gain=.9), outline=dict(amount=[[0, 0], [.25, .8], [1, 0]], power=3., gain=1.1), where=dict(metal=1., gem=1.6, trim=.8, wing=.5, hair=.4, flower=.6), light=dict(power=.24, range=2.4)) | dict(start=r4(A+B-.12*life)),
        _hoop("sweep_seal", D, .86*s, .08*s, 2.4*life, dict(map="silk", tile=[2, .18], scroll=[.4, 0], inner=.9, core_width=.5, core_gain=.5, soft=.35, erode=[[0, .95], [q(.3), .08], [q(1.7), .15], [q(2.4), 1.05]], gain=1.2), origin=[0, 0, .03], spin=18),
        _hoop("sweep_rune", C[1:], .72*s, .11*s, 2.3*life, dict(map="rune", tile=[12, 1], core_width=.2, core_gain=.2, soft=.2, erode=[[0, .95], [q(.4), .15], [q(1.6), .25], [q(2.3), 1.05]], gain=.75), origin=[0, 0, .035], spin=-14, start=q(.06)),
        _hoop("sweep_pool", D[:4], .40*s, .80*s, 2.3*life, dict(map="silk", tile=[2, .3], core=0, soft=.95, gain=[[0, 0], [q(.35), .26], [q(1.7), .2], [q(2.3), 0]]), origin=[0, 0, .02]),
        rise("sweep_ring", D, .56, .07, dict(map="silk", tile=[3, .6], scroll=[.8, 0], core_width=.45, core_gain=.8, soft=.3, gain=lit(1.7)), spin=50),
        rise("sweep_ring_out", D[1:], .70, .018, dict(map="silk", tile=[2, 1], scroll=[-.6, 0], core_width=.5, core_gain=.5, soft=.3, gain=lit(1.1)), -.07, spin=-36),
        rise("sweep_veil", D[:4], .56, .42, dict(map="silk", tile=[5, .4], scroll=[.5, 0], core=0, soft=.9, gain=lit(.9)), -.04),
        _on(dot("sweep_star", D[1:], 1, .72*s, .7*life, dict(map="flare", gain=.8, size=[[0, 0], [.3, 1], [1, 0]]), start=r4(A+B-.1*life)), spot=True, stick=True, lift=r4(.14*s)),
        _on(dot("sweep_halo", D, 1, 1.5*s, .9*life, dict(map="glow", gain=.30, size=[[0, .5], [.3, 1], [1, 1.1]], fade=[[0, 0], [.25, 1], [1, 0]]), start=r4(A+B-.12*life)), spot=True, stick=True, lift=r4(.1*s)),
        _hoop("sweep_wave", D, 1.6*s, .20*s, .9*life, dict(map="silk", tile=[4, .6], core_width=.3, core_gain=.4, erode=[[0, .0], [q(.9), 1.05]], soft=.45, gain=1.), growth=1, origin=[0, 0, .04], start=r4(A+B-.05*life)),
        _on(dot("sweep_mote", D[1:], 420*n, .032*s, 1.2*life, dict(map="glow", gain=1.9, size=[[0, .3], [.2, 1], [1, .15]], fade=[[0, 0], [.12, 1], [.6, 1], [1, 0]]), shape=_ball(.01*s, .02*s, .15*s, 0), emit=r4(B), start=r4(A), gravity=[0, 0, .45], drag=1.3, turbulence=dict(power=1.2, span=r4(.5*s), rate=.7), vary=dict(width=[.35, 1.8], life=[.5, 1.2])), out=r4(.5*s), **hot),
        _on(dot("sweep_glint", D[3:], 34*n, .15*s, .36*life, dict(map="star", gain=1.8, turn=30, size=[[0, 0], [.35, 1], [1, 0]]), emit=r4(B), start=r4(A), vary=dict(width=[.4, 1.5])), dict(metal=1., gem=4., trim=.8, wing=.08, hair=.1), stick=True, lift=r4(.02*s), **hot),
        dot("sweep_streak", D[1:4], 44*n, .030*s, .8*life, dict(map="needle", align=1, aspect=16, gain=.9, size=[[0, .3], [.3, 1], [1, .6]], fade=[[0, 0], [.25, 1], [1, 0]]), shape=dict(type="ring", radius=r4(.66*s), shell=.25, toward="up", speed=[r4(.9*s), r4(2.4*s)]), emit=q(1.5), start=q(.25), origin=[0, 0, .05], vary=dict(width=[.4, 1.4], life=[.5, 1.2])),
        dot("sweep_rise", D[1:], 40*n, .075*s, 1.5*life, dict(map="star", gain=1.3, size=[[0, .2], [.3, 1], [1, .1]], fade=[[0, 0], [.2, 1], [.6, 1], [1, 0]]), shape=dict(type="ring", radius=r4(.72*s), shell=.6, toward="up", speed=[r4(.35*s), r4(1.2*s)]), emit=q(1.4), start=q(.2), origin=[0, 0, .05], turbulence=dict(power=1., span=r4(.5*s), rate=.7), vary=dict(width=[.35, 1.4]))]


def find(name):
    name = normalize("NFC", name)
    for title, r in BOOK.items():
        if name in (title, r["id"]) or name in r["tags"]:
            return r
    raise ValueError(f"ひな形 {name} がありません。あるのは {' / '.join(BOOK)}")


def listing():
    from .finish import HERO, NATURE
    return [dict(name=t, id=r["id"], note=r["note"], tags=list(r["tags"]), layers=[q["name"] for q in make(t)], seconds=r4(length(make(t))), at=list(r["at"]), color=r["color"], grade=t in HERO, natures=list(NATURE) if t in HERO else []) for t, r in BOOK.items()]


def _clean(q):
    """放出の形を持つ層では、速さを形の側だけに書く"""
    if "shape" in q:
        for k in ("speed", "lift", "radius"):
            q.pop(k, None)
    return q


def accented(colors, accent):
    """暗い側だけを別の色みへ寄せる。主役の明るい色はそのまま"""
    dark, n = ramp(accent, False), len(colors)
    def mix(a, b, k):
        return _hex([(int(a[i:i+2], 16)*(1-k)+int(b[i:i+2], 16)*k)/255 for i in (1, 3, 5)])
    return [mix(c, dark[min(i+1, 3)], max(0., .95-1.5*i/(n-1))) for i, c in enumerate(colors)]


def make(name, *a, shade=None, look=None, solid=None, stuff=None, **k):
    """ひな形1つ → 層の並び。shade は光の後ろに敷く影：黒 / 濃い色 / なし（省くと、闇の性質だけ黒）。
    look は質感：トゥーン（既定）/ ゲーム（日光で陰影の付く煙と炎、足し算の光の筋。game.py）
    solid は「〜立体」のひな形で使う自作モデル、stuff はその素材（solid.FINISH。結晶・ガラス・氷・水・磨いた金属など）"""
    if (solid or stuff) and not find(name)["title"].endswith("立体"):
        raise ValueError(f"立体と素材を選べるのは {' / '.join(t for t in BOOK if t.endswith('立体'))}、指定 {find(name)['title']}")
    old, _solid[0] = _solid[0], solid or _solid[0]
    try:
        return dressed(grounded(_looked(name, *a, shade=shade, look=look, **k)), stuff)
    finally:
        _solid[0] = old


def dressed(rows, stuff):
    """自作モデルの素材を替える（VX38）。透ける素材では、金属の部品も透かす"""
    from .solid import FINISH, own
    if stuff:
        if stuff not in FINISH:
            raise ValueError(f"素材は {' / '.join(FINISH)}、指定 {stuff!r}")
        for q in rows:
            if "model" in q and own(q["model"]) and q["model"]["kind"] != "blob":
                q["model"]["finish"] = stuff
                if FINISH[stuff].get("clear"):
                    q["model"]["metal"] = 0
    return rows


def grounded(rows):
    """床に置く層へ、坂や段差に沿う印を付ける（VX35）。平らな所での見え方は変わらない"""
    from .tie import ground
    for q in rows:
        if "drape" not in q and (q["type"] == "arc" and ground(q) or q["type"] == "particles" and q["origin"][2] < .35 and "skin" not in q) or q["type"] == "stroke" and "keys" not in q and max(p[2] for p in q["points"])+q["origin"][2] < .3:
            q["drape"] = {}
            if q["type"] == "stroke" and not {"jitter", "branches", "rays"} & q.keys():      # 長い線は、坂に沿えるよう細かく折る
                q["points"] = _fine(q["points"])
    return rows


def _fine(points, step=.3):
    out = [points[0]]
    for a, b in zip(points, points[1:]):
        n = max(1, min(math.ceil(math.dist(a, b)/step), 126//max(1, len(points)-1)))
        out += [[r4(x+(y-x)*k/n) for x, y in zip(a, b)] for k in range(1, n+1)]
    return out


# 技が起こす風：強さ、届く距離 m、速さ m/秒、倒れたまま残る割合、残る秒、渦。大きさを掛ける
BREEZE = {"爆発": (1.9, 5., 12., .6, .5, 0), "衝撃の輪": (1.5, 4., 9., .35, .3, 0), "噴き上げ": (1.4, 3.6, 9., .4, .4, 0), "斬撃": (1.2, 3.2, 12., .2, .1, 0),
          "光の柱": (1.1, 3.4, 7., .3, .8, 0), "竜巻": (.7, 3.6, 6., .55, 1.3, 1.6), "風圧": (2.2, 6., 13., .75, .7, 0)}


def breeze(rows, title, size=1., life=1., at=0.):
    """技の始まりの層へ、草をなびかせる風を付ける。at は当たりの時刻"""
    if title in BREEZE and rows:
        power, reach, speed, lay, hold, swirl = BREEZE[title]
        q = min((q for q in rows if q["type"] != "body"), key=lambda q: q["start"])
        q["gust"] = dict(power=power, reach=r4(min(reach*size, 40)), speed=r4(min(speed*size**.5, 80)), width=r4(min(.9*size**.5, 10)), lay=lay, hold=r4(min(hold*life, 60)))
        if swirl:
            q["gust"]["swirl"] = swirl
        if at > q["start"]:
            q["gust"]["delay"] = r4(at-q["start"])
    return rows


def _looked(name, *a, shade=None, look=None, **k):
    from .finish import shading, looking
    with shading(shade), looking(look):
        return _make(name, *a, **k)


def _make(name, color=None, size=1., amount=1., start=0., at=None, life=1., accent=None, path=None, grade=None, nature=None, count=None):
    from . import number, route, finish, game
    from .finish import shadows
    r = find(name)
    points = route.read(re.sub("[;；]", ":", path, count=1).replace(";", ",")) if isinstance(path, str) else path
    if isinstance(life, str):                              # 「0.7秒」
        try:
            life = float(life.removesuffix("秒"))/length(_make(name))
        except ValueError:
            raise ValueError(f"長さ {life!r} は 倍率か、0.7秒 の形") from None
    for label, v, lo, hi in (("大きさ", size, .05, 10), ("量", amount, .05, 8), ("開始", start, 0, 60), ("長さ", life, .1, 8)):
        if not number(v, lo, hi):
            raise ValueError(f"{r['title']} の{label}は {lo}〜{hi}、指定 {v}")
    if grade and grade != "なし":
        return _finished(r, dict(color=color, accent=accent, size=float(size), amount=float(amount), life=float(life), grade=grade, nature=nature, count=count), start, at, points)[0]
    if nature:
        raise ValueError("性質 は、仕上げ と一緒に使います。例 水晶:仕上げ=標準,性質=溶岩")
    at, out = r["at"] if at is None else at, []
    if count:
        from .finish import COUNTED
        if r["title"] not in COUNTED or not 1 <= count <= COUNTED[r["title"]]:
            raise ValueError(f"本数を決められるのは {' / '.join(f'{t}（{n}まで）' for t, n in COUNTED.items())}、指定 {r['title']} {count}")
        rows = core(r["title"], color or r["color"], float(size), float(amount), float(life), 1, DROP.get(r["title"], 0.), count)
    else:
        from . import real
        if finish._look[0] == "リアル" and r["title"] in real.MAKE:                    # 写実は、床や煙まで一式で組む
            rows = core(r["title"], color or r["color"], float(size), float(amount), float(life), 2, roles=("土台", "空気", "主役", "当たり", "余韻"))
        elif finish._look[0] == "リアル" and r["title"] in real.SOLO:
            rows = real.SOLO[r["title"]](color or r["color"], float(size), float(amount), float(life))
        else:
            rows = r["make"](color or r["color"], float(size), float(amount), float(life))
    breeze(rows, r["title"], size, life)
    rows = shadows(rows)
    if finish._look[0] in finish.GAMES and r["title"] not in finish.HERO and not (finish._look[0] == "リアル" and r["title"] in real.SOLO):
        rows = game.rework(rows)
    born = {x["layer"] for q in rows for x in q.get("children", [])}
    for q in rows:
        q = _clean(q)
        q["start"] = r4(q["start"]+start)
        if q["name"] not in born:                          # 子の粒の場所は、親からのずれ
            q["origin"] = [r4(a+b) for a, b in zip(q["origin"], at)]
        if accent:
            q["colors"] = accented(q["colors"], accent)
        for f, (_, top) in ((f, v) for f, v in FIELDS[q["type"]].items() if f in ("width", "radius") and f in q):
            q[f] = min(q[f], widest(q) if q["type"] == "particles" and f == "width" else top)                          # とても大きくしたときは、1層で描ける広さで止める
        if q["type"] == "particles":
            q["count"] = min(q["count"], 4096)
            q["width"] = min(q["width"], widest(q))
            if q["count"] == 1:                            # 1粒だけの物は、寿命と大きさを散らさない。途中で消えてしまう
                q["vary"] = dict(life=[1, 1], width=[1, 1]) | q.get("vary", {})
        q["group"] = r["title"]
        out.append(q)
    if points:                                             # 尾は、動きが終わった後も寿命の分だけ残る
        moved = route.lay(BLANK | dict(layers=out, frames=2, columns=2), [q["name"] for q in out], points)
        out = moved["layers"]
    return out


def widest(q):
    """1粒の絵の幅の上限 m。写実の連番は、1枚で技の全体を描くので広い"""
    m = q.get("material")
    return 16 if isinstance(m, dict) and m.get("map") in REAL else 2


def _finished(r, k, start=0., at=None, points=None):
    """仕上げ付き。場所は足もとの位置 → (層, 当たりの時刻, 当たりの場所)"""
    from . import finish
    if points:
        raise ValueError("道 と 仕上げ は一緒に使えません。弾は、仕上げが道も決めます")
    with finish.shading(k.pop("shade", None) or finish._asked[0]), finish.looking(k.pop("look", None)):
        layers, t, spot = finish.make(r["title"], **k)
    at = at or [0, 0, 0]
    for q in layers:
        q["start"], q["origin"], q["group"] = r4(q.get("start", 0)+start), [r4(a+b) for a, b in zip(q["origin"], at)], r["title"]
        for f, (_, top) in ((f, v) for f, v in FIELDS[q["type"]].items() if f in ("width", "radius") and f in q):
            q[f] = min(q[f], widest(q) if q["type"] == "particles" and f == "width" else top)                          # とても大きくしたときは、1層で描ける広さで止める
        if q["type"] == "particles":
            q["count"], q["width"] = min(q["count"], 4096), min(q["width"], widest(q))
            if q["count"] == 1:
                q["vary"] = dict(life=[1, 1], width=[1, 1]) | q.get("vary", {})
    breeze(layers, r["title"], k.get("size", 1.), k.get("life", 1.), t+start)
    return layers, t+start, [a+b for a, b in zip(spot, at)]


def graded(name, k, grade):
    """命令全体の --grade を、主役のひな形にだけ効かせる"""
    from .finish import HERO, GRADES
    if grade and grade != "なし" and grade not in GRADES:
        raise ValueError(f"--grade は {' / '.join(GRADES)} / なし")
    return name, k if not grade or grade == "なし" or "grade" in k or name not in HERO else k | dict(grade=grade)


def length(layers):
    """最後の層が消える時刻"""
    return max(q.get("start", 0)+q.get("life", 1)+(q.get("emit", 0) if q["type"] == "particles" else 0) for q in layers if q.get("enabled", True))


def fit(d, spare=.1):
    """最後の層が消えるまでの長さと、格子に空きが出ない列数にする。今より短くはしない"""
    n = max(d["frames"], math.ceil((length(d["layers"])+spare)*d["fps"]))
    return d if n == d["frames"] else grid(d, n)


def grid(d, n):
    """n コマ以上で、空きの出ない正方形に近い格子"""
    limit = 32*1024**2
    for size in (d["size"], 192, 128, 96, 64):
        fits = [(abs(c-math.sqrt(k))+(k-n)*.15, k, c) for k in range(n, min(512, n+24)+1) for c in range(1, 65)
                if k % c == 0 and max(c, k//c)*size <= 8192 and k*size*size <= limit]
        if fits and size <= d["size"]:                   # 正方形に近い格子を選ぶ
            _, k, c = min(fits)
            return d | dict(frames=k, columns=c, size=size)
    raise ValueError(f"全体が {n/d['fps']:.1f} 秒になり、1枚のシートに入りません。長さを短くするか fps を下げてください")


from .maps import HOT, REAL
BLANK = dict(seed=7, fps=30, frames=30, columns=6, size=256, target=[0, 0, 1], height=3.6, yaw=0, pitch=12)


BODY = {"消滅": 5.8, "体が現れる": 5.4, "体の光": 6.8, "体の閃光": 6.8, "体の走査": 4.4}       # 体の外へ舞う粒と輪まで入る高さ m


def tall(rows):
    """人物の体に掛けるひな形を写す高さ m。無ければ 0"""
    sizes = ((normalize("NFC", name), k.get("size", 1.)) for name, k in rows)
    return r4(max((BODY[name] * size for name, size in sizes if name in BODY), default=0.))


def new(rows, **top):
    """[(ひな形, 指定), …] から作品を1つ作る"""
    from .stack import insert
    if not rows:
        raise ValueError("ひな形を1つ以上選んでください")
    if "height" not in top and (h := tall(rows)):
        top = dict(height=h, target=[0, 0, r4(h*.36)]) | top
    d = BLANK | top | dict(layers=[])
    for name, k in rows:
        layers = make(name, **k)
        if d["layers"]:
            d, _ = insert(d, layers)
        else:
            own = {q["seed"] for q in layers if "seed" in q and q["type"] == "particles"}
            free = (i for i in range(999) if i not in own)
            for q in layers:                               # 同じ乱数を書いた層どうし（形と、その光）は、そろえたまま
                if q["type"] == "particles":
                    q.setdefault("seed", next(free))
            d["layers"] = layers
        d = fit(d)
    if any("role" in q for q in d["layers"]) and "light" not in d:
        from .finish import LIGHT
        d["light"] = dict(LIGHT)
        from .material import SHEETS
        if any(q.get("material", {}).get("map") in SHEETS for q in d["layers"]):      # ゲームの質感は、広く強く照らす
            from .game import LIGHT as WIDE
            d["light"] = dict(WIDE)
        if any(q.get("material", {}).get("map") in HOT for q in d["layers"]):
            from .real import LIGHT as FIRE
            d["light"] = dict(FIRE)
        d.setdefault("backdrop", "auto")                    # 昼の背景では、光の後ろに濃い下地を敷く
    if "light" not in d and any(q.get("material", {}).get("map") in HOT for q in d["layers"]):       # 本物の火は、仕上げが無くてもまわりを照らす
        from .real import LIGHT as FIRE
        d["light"] = dict(FIRE)
    return validate(d)


USAGE = {"仕上げ": "控えめ / 標準 / 必殺技 / なし。主役のひな形に、予兆・当たり・余韻・空気までそろえて付ける。既定なし（compose は標準）", "性質": "氷 炎 溶岩 雷 水 風 光 闇 毒 土 花 血 魔力。差し色・破片・床の跡・残る粒が変わる。既定はひな形ごと",
         "質感": "トゥーン / ゲーム / リアル。ゲームは、日光で陰影の付く煙と炎、細い光の筋、広い照り返しで描く。リアルは、爆発・炎・煙・霧・しぶきと、性質が水の 光の柱・噴き上げ・爆発を、計算で作った写実の連番で描く（ほかの題材はゲームと同じ）。既定はトゥーン",
         "影": "光の後ろに敷く影。黒 / 濃い色（主色の濃い面）/ なし。省くと、闇の性質だけ黒で、ほかは濃い色",
         "立体": "「〜立体」のひな形で使う自作モデル。assets/models の名前か、モデルの設計 JSON のパス",
         "素材": "立体の質感。そのまま / なめらか / 結晶 / ガラス / すりガラス / 氷 / 水 / 光の結晶 / 磨いた金属。透け具合や映り込みは、後から1つずつ変えられる",
         "本数": "仕上げた 水晶・斬撃・稲妻・弾 の数", "色": "色の名前か #RRGGBB。既定はひな形ごと", "差し色": "暗い側に混ぜる色。既定なし", "大きさ": "倍率 0.05〜10。既定1",
         "量": "粒の数の倍率 0.05〜8。既定1（数 と書いても同じ）", "開始": "秒 0〜60。既定0", "長さ": "倍率 0.1〜8。既定1。「0.7秒」と書くと全体がその秒数になる",
         "場所": "x/y/z（m、z が上）。既定はひな形ごと", "道": "動かす。書き方は path を見る。例 弾:道=直線;始点=-2/0/3;終点=0.6/0/0;秒=0.7"}
WORDS = {"立体": "solid", "素材": "stuff", "仕上げ": "grade", "性質": "nature", "影": "shade", "質感": "look", "本数": "count", "道": "path", "色": "color", "差し色": "accent", "大きさ": "size", "量": "amount", "数": "amount", "開始": "start", "場所": "at", "長さ": "life"}


def read_row(text):
    """命令の書き方「霧:色=緑,大きさ=1.4,開始=0.2,場所=0/0/1」"""
    name, _, rest = normalize("NFC", text).partition(":")
    k = {}
    for item in filter(None, (x.strip() for x in rest.split(","))):
        key, eq, value = item.partition("=")
        if not eq or key.strip() not in WORDS:
            raise ValueError(f"{item!r} は 項目=値。項目は {' / '.join(WORDS)}")
        key, value = WORDS[key.strip()], value.strip()
        try:
            k[key] = value if key in ("color", "accent", "path", "grade", "nature", "shade", "look", "solid", "stuff") else int(value) if key == "count" else value if key == "life" and value.endswith("秒") else [float(x) for x in value.split("/")] if key == "at" else float(value)
        except ValueError:
            raise ValueError(f"{item!r} の値を読めません") from None
        if key == "at" and len(k[key]) != 3:
            raise ValueError("場所は x/y/z。例 場所=0/0/1")
    return find(name.strip())["title"], k


def recolor(d, color, names=None):
    """選んだ層（省くと全部）を1色から塗り直す。段の数と、光か物かの別は保つ"""
    from copy import deepcopy
    d = deepcopy(d)
    for q in d["layers"]:
        if names is None or q["name"] in names:
            solid = q.get("model") or q.get("material", {}).get("blend") == "over" or q["type"] == "gas"
            c, n = ramp(color, not solid), len(q["colors"])
            q["colors"] = [c[round(i*3/(n-1))] for i in range(n)]
    return validate(d)


STYLES = {"リアル": "ゲームの作りに加えて、爆発と炎を写実の連番へ。火は温度で色が変わり、煙は黒いすすで厚みが出る", "セル": "色を3段の面に塗り分け、縁をはっきり切る", "ソフト": "色をなめらかにつなぎ、縁をやわらかくする", "ゲーム": "煙と炎を、日光で陰影の付く連番へ。平らな面を、細い光の筋へ"}


def style(d, name, names=None):
    """画風を替える。色みと動きは変えない。粒の形を持つ立体（model）には触らない"""
    from copy import deepcopy
    if name not in STYLES:
        raise ValueError(f"画風は {' / '.join(STYLES)}、指定 {name!r}")
    d = deepcopy(d)
    if name in ("ゲーム", "リアル"):
        from .game import LIGHT
        from . import game, real
        convert = game.convert if name == "ゲーム" else real.convert
        rows = [q if names is not None and q["name"] not in names else convert(q) for q in d["layers"]]
        d["layers"] = [q for q in rows if q is not None]
        gone = {q["name"] for q in d["layers"]}
        if "parts" in d:                                   # 外した影の層を、分解図の表からも外す
            d["parts"] = [p | dict(layers=[n for n in p["layers"] if n in gone]) for p in d["parts"]]
            d["parts"] = [p for p in d["parts"] if p["layers"]]
        if d.get("light") and names is None:
            d["light"] = d["light"] | {k: max(v, d["light"].get(k, 0)) for k, v in LIGHT.items() if k in ("power", "range")}
        return validate(d)
    for q in d["layers"]:
        if names is not None and q["name"] not in names or "model" in q:
            continue
        flat = [c for i, c in enumerate(q["colors"]) if i == 0 or c != q["colors"][i-1]]
        m = q.get("material")
        if name == "セル":
            top = max((v for _, v in m["gain"]), default=1.) if m and isinstance(m.get("gain"), list) else (m or {}).get("gain", 1.)
            if m and m.get("blend") != "over" and (q["type"] == "stroke" and max(q["width"], (q.get("curves", {}).get("width") or [[0, 0]])[0][1]) < .3 or q["type"] == "stroke" and top < .55):
                continue                                                         # 細い光の芯と、まわりのにじみは、光のまま残す
            pick = [flat[round(i*(len(flat)-1)/2)] for i in range(3)] if len(flat) > 2 else flat
            q["colors"] = [c for c in pick for _ in range(12//len(pick))]          # 同じ色を並べて、色の段を作る
            if m and m.get("map") not in ("glow", "flare", "star", "needle", "bubble", "crack", "rune") and not q.get("refract"):
                m["soft"] = .08
                if q["type"] != "gas" and type(m.get("erode", 0)) in (int, float, list):      # 光の足し算をやめ、不透明の面を濃く切る
                    m["blend"], m["core_gain"], m["edge_gain"] = "over", 0, 0
                    k = m.get("gain", 1.)
                    m["gain"] = [[t, round(min(v*5, 12), 3)] for t, v in k] if isinstance(k, list) else round(min(max(k, .8)*5, 12), 3)
            q["glow"] = min(q.get("glow", .75), .25)
        else:
            q["colors"] = flat if len(flat) > 1 else q["colors"]
            if m and m.get("soft", .25) < .3:
                m["soft"] = .35
    return validate(d)


from . import craft  # noqa: E402  VX38 動きや形を式で決めるひな形を BOOK へ足す
