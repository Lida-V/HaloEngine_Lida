# Copyright (c) 2026 Lida
"""VX33 ゲーム寄りの質感。同じひな形・仕上げ・性質のまま、描く素材と重ね方だけを替える（画風=ゲーム）。

トゥーン・スタイライズの作りは、濃い色の面を切り抜いて重ねる。こちらは
  ・煙と火の玉は、流体から焼いた連番（material の blast・smoke・fire）。太陽と空と自分の火に照らされる
  ・光は、細い筋を何本も足し算で重ねる。太い面で塗らない。白は芯と一瞬だけ
  ・火花は細く、数が多く、重さで落ちる。床と人物へ、広く照り返す
  ・固い物は立体の岩。熱い所は後ろの景色がゆらぐ
題材ごとに書いた物（MAKE）と、共通の部品だけを替える物がある。"""
import math
import numpy as np
from .recipes import r4, dot, arc, line, tone
from .finish import Kit, _mix, _hls, _way

# 性質ごとの煙の色（日光の下での色）。火の煙は茶色がかった暗い灰色
SMOKE = {"炎": "#857a74", "溶岩": "#80736b", "氷": "#c6d8e8", "水": "#c4dbe6", "雷": "#8c8ba0", "風": "#b9c6bd", "光": "#cfc4ae", "闇": "#241c30", "毒": "#6b7850", "土": "#94806a", "花": "#e2c4cf", "血": "#4a2a2c", "魔力": "#767b98"}
DUST = "#8d8073"
FIRE = ["#1f0502", "#8f1703", "#ff5a0a", "#ffb23a", "#fff0c4"]
LIGHT = dict(power=.5, range=5.5, block=True)


def heat(k):
    """自分で光る所の色。暗い → 白熱"""
    if k.warm:
        return FIRE
    c = k.c
    return [_mix("#000000", c[1], .22), _mix("#000000", c[1], .8), c[2], c[3], c[4]]


class Game(Kit):
    """部品の描き方だけを替えた Kit。題材の側の呼び方は同じ"""
    look = "ゲーム"

    def __init__(s, *a):
        super().__init__(*a)
        s.fog = "#120e18" if s.black else SMOKE[s.nature]
        s.hot = heat(s)

    # ---- 素材
    def cloud(s, name, at, t, count, width, life, shape, color=None, opacity=.8, grow=1.7, dense=1., emit=.05, up=0., drag=2.6, **k):
        """日光で陰影の付く煙"""
        return dot(name, s.hot, count, width*s.s, life, dict(map="smoke", blend="over", edge_color=color or s.fog, gain=0, inner=.95*dense, core=1., turn=14, detail="cloud", detail_tile=[1.1, 1.1], mix=.3, warp=.05, soft=.4,
                   size=[[0, .5], [.2, 1], [1, grow]], fade=[[0, 0], [.08, 1], [.35, .8], [1, 0]]), start=t, origin=at, shape=shape, emit=emit, drag=drag, gravity=[0, 0, r4(up*s.s)], opacity=opacity, glow=0,
                   vary=dict(width=[.6, 1.35], life=[.7, 1.15]), soft=r4(.3*s.s)) | k

    def blast(s, name, at, t, count, width, life, shape, gain=2.6, opacity=.96, emit=.03, up=.5, drag=4.2, **k):
        """火が先に消えて煙が残る、ふくらむ玉。火でない性質では、裂けて消える光のもや"""
        if not s.warm:
            return dot(name, s.hot, count*1.3, width*1.15*s.s, life*.72, dict(map="puff", detail="wisp", detail_tile=[1.3, 1.3], mix=.6, warp=.3, turn=60, soft=.45, gain=[[0, .55*gain], [r4(.25*life), .3*gain], [r4(.72*life), .1*gain]],
                       size=[[0, .35], [.2, 1], [1, 1.5]], erode=[[0, .05], [r4(.2*life), .28], [r4(.72*life), 1.]], fade=[[0, 1], [.6, .9], [1, 0]]), start=t, origin=at, shape=shape, emit=emit, drag=drag, gravity=[0, 0, r4(up*s.s)], glow=.45,
                       vary=dict(width=[.55, 1.3], life=[.7, 1.15]), soft=r4(.3*s.s)) | k
        return dot(name, s.hot, count, width*s.s, life, dict(map="blast", blend="over", edge_color=s.fog, gain=gain, edge_gain=.55, inner=1.1, core=.55, turn=10, detail="cloud", detail_tile=[1.6, 1.6], mix=.2, warp=.03, soft=.3,
                   size=[[0, .5], [.12, 1], [1, 1.35]], fade=[[0, 1], [.4, .9], [.6, .55], [1, 0]]), start=t, origin=at, shape=shape, emit=emit, drag=drag, gravity=[0, 0, r4(up*s.s)], opacity=opacity, glow=.2,
                   vary=dict(width=[.55, 1.3], life=[.7, 1.15]), soft=r4(.35*s.s)) | k

    def fires(s, name, at, t, count, width, life, shape, gain=2.4, emit=.5, aspect=1.35, up=1.2, **k):
        """燃え上がる舌"""
        return dot(name, s.hot, count, width*s.s, life, dict(map="fire", blend="over", edge_color=s.fog, gain=gain, inner=.12, aspect=aspect, pivot=0, turn=0, detail="wisp", detail_tile=[1., 1.6], mix=.3, warp=.07, soft=.3,
                   size=[[0, .5], [.25, 1], [1, .9]], fade=[[0, 0], [.08, 1], [.7, 1], [1, 0]]), start=t, origin=at, shape=shape, emit=emit, drag=1.2, gravity=[0, 0, r4(up*s.s)], glow=.45,
                   vary=dict(width=[.5, 1.4], life=[.65, 1.2]), soft=r4(.25*s.s)) | k

    def sparks(s, name, at, t, count, speed, life=.8, up=60, colors=None, width=.011, fall=-7., drag=3., trail=5, gain=3.4, **k):
        """細い火花。重さで落ち、床ではねる"""
        return dot(name, colors or s.light, count*s.n, width*s.s**.5, life, dict(map="glow", gain=gain, size=[[0, 1], [.5, .8], [1, .2]], fade=[[0, 1], [.65, 1], [1, 0]]), start=t, origin=at,
                   shape=dict(type="cone", radius=r4(.08*s.s), angle=up, speed=[r4(speed*.12*s.s), r4(min(speed*s.s, 95))]), gravity=[0, 0, r4(fall*s.s**.5)], drag=drag, trail=trail, floor=.015, bounce=.35, glow=.5,
                   vary=dict(width=[.45, 1.9], life=[.3, 1.25]), turbulence=dict(power=2.5, span=r4(.5*s.s), rate=1.2)) | k

    def rocks(s, name, at, t, count, speed, width=.07, life=1.5, **k):
        return dict(name=name, type="particles", colors=["#2b2622", "#4a423b", "#756a5e", "#a3978a"], start=t, life=r4(life), count=max(1, round(count*s.n)), width=r4(width*s.s), speed=0, lift=0, gravity=[0, 0, -9.8], drag=.4, glow=0, origin=at,
                    shape=dict(type="cone", radius=r4(.15*s.s), angle=62, speed=[r4(speed*.25*s.s), r4(speed*s.s)]), floor=.02, bounce=.3, friction=.5, vary=dict(width=[.3, 1.7], life=[.7, 1.1]), model=dict(kind="rock", tumble=[1., 3.]), shadow=.5) | k

    def shake(s, name, at, t, radius, life=.4, bend=.09):
        """景色だけがずれる、見えない衝撃波"""
        return s.lens(name, at, t, radius, life, bend)

    # ---- 共通の部品を、この質感で描き直す
    def puff(s, name, at, t, count, width, life, out=1.2, up=.4, emit=.12, opacity=.5, colors=None, lift=0., drag=2.4, flat=False, grow=1.7, spread=.12):
        shape = dict(type="ring", radius=r4(spread*s.s), toward="out", speed=[r4(out*.45*s.s), r4(out*s.s)]) if flat else dict(type="cone", radius=r4(spread*s.s), angle=46, speed=[r4(out*.3*s.s), r4(out*s.s)])
        return s.cloud(name, at, t, max(4, count*.42*s.n), width*1.35, life*1.25, shape, None, min(1, opacity*1.15), grow, .8, emit, lift/s.s, drag, velocity=[0, 0, r4(up*s.s)])

    def soot(s, name, at, t, count, width, life, shape, up=.8, emit=.1, drag=2.2, opacity=.85, grow=1.7, **k):
        k.pop("turbulence", None)
        return s.cloud(name, at, t, max(4, count*.4*s.n), width*1.35, life*1.2, shape, None, opacity*.85, grow, .9, emit, up*.6, drag, **k)

    def spit(s, name, at, t, count, width, life, shape, over=True, colors=None, aspect=3.4, **k):
        k = {a: b for a, b in k.items() if a in ("emit", "drag", "gravity")}
        if colors is None:                                 # 影の舌は、細い煙の筋にする
            return s.cloud(name, at, t, max(3, count*.25*s.n), width*1.2, life*1.3, shape, None, .45, 1.6, .7, k.get("emit", .06), .4, k.get("drag", 3.))
        return s.fires(name, at, t, count*.5*s.n, width*1.25, life*1.1, shape, emit=k.get("emit", .08), aspect=min(aspect, 2.2)) | dict(drag=k.get("drag", 3.))

    def needles(s, name, colors, at, t, count, width, speed, up=.55, life=.27, aspect=9, gain=1.8):
        """針の代わりに、細い火花の束"""
        return s.sparks(name, at, t, count*2.4, speed*1.05, life*2.6, 88 if up else 180, colors, min(.02, width*.16), -5.5, 2.4, 6, gain*1.7)

    def ring(s, name, colors, at, t, radius, width=.16, life=.45, tilt=(0, 0, 0), gain=1., bend=0.):
        q = arc(name, colors[:3], radius*s.s, 1.5*width*radius*s.s, life, dict(map="silk", tile=[3, .6], detail="cloud", detail_tile=[4, .7], mix=.6, warp=.25, inner=1.4, core=.6, core_width=.2, core_gain=.25, taper=[0, 0],
                erode=[[0, .15], [r4(.4*life), .42], [r4(life), 1.05]], soft=.6, gain=[[0, r4(.7*gain)], [r4(life), r4(.15*gain)]]), start=t, growth=1, origin=at, tilt=list(tilt))
        return q | dict(refract=dict(bend=r4(max(bend, .03)*1.6)))

    def fling(s, at, t, count, speed, life=.95, width=1.):
        if s.debris in ("rock", "ice"):
            q = s.rocks("debris", at, t, count, speed, .06*width, life*1.5)
            if s.debris != "rock":                         # 氷や結晶のかけら
                q = q | dict(colors=[_mix("#101420", s.hue, .4), _mix("#5a6478", s.hue, .5), _mix("#aab4c8", s.hue, .35), "#f4f8ff"])
            return [q]
        if s.debris in ("leaf", "petal"):
            return super().fling(at, t, count, speed, life, width)
        if s.debris == "drop":
            return [s.sparks("debris", at, t, count*2.2, speed, life, 58, s.light, .022*width, -9., .5, 3, 1.3)]
        return [s.sparks("debris", at, t, count*3., speed*1.1, life, 62)]



# ---- 題材
def boom(k, t):
    """閃光 → 重なる火の玉が煙へ変わる → 岩と火花が降り、煙が立ちこめる"""
    s, at, big = k.s, [0, 0, r4(.42*k.s)], (.8, 1., 1.3)[k.g-1]
    ball = lambda r, lo, hi, a=78: dict(type="cone", radius=r4(r*big*s), angle=a, speed=[r4(lo*big*s), r4(hi*big*s)])
    if k.g > 2:                                            # 一度しぼんでから開く
        k.put("予兆", k.blast("fuse", at, t, 3, .42, .5, dict(type="sphere", radius=r4(.2*s), speed=[r4(.1*s), r4(.7*s)]), 2.2), k.shake("suck", at, r4(t+.12), 1.6, .2, -.12))
        t = r4(t+.3)
    k.put("当たり", k.glow("flash", at, t, 3.4*big, 1.5, .16))
    k.put("主役", k.blast("ball", at, t, 9*k.n, .86*big, 1.35*k.L, ball(.22, .6, 3.4), 3.),
          k.blast("ball_low", [0, 0, r4(.25*s)], r4(t+.03), 8*k.n, .6*big, 1.05*k.L, dict(type="ring", radius=r4(.3*big*s), toward="out", speed=[r4(1.4*big*s), r4(3.8*big*s)]), 2.4, up=.7),
          k.blast("tower", [0, 0, r4(.6*s)], r4(t+.06), 5*k.n, .7*big, 1.6*k.L, dict(type="cone", radius=r4(.15*s), angle=22, speed=[r4(2.*big*s), r4(5.4*big*s)]), 2.2, up=.9))
    k.put("余韻", k.sparks("spark_a", at, t, 150, 11*big, 1.15*k.L, 82, k.hot[2:]), k.sparks("spark_b", at, r4(t+.02), 60, 6*big, 1.6*k.L, 70, k.hot[2:], .018, -4.5, 3., 4),
          k.rocks("rocks", [0, 0, r4(.1*s)], t, 34, 5.*big, .062))
    k.put("空気", k.cloud("dust", [0, 0, r4(.12*s)], r4(t+.02), 16*k.n, .55*big, 1.7*k.L, dict(type="ring", radius=r4(.35*big*s), toward="out", speed=[r4(2.4*big*s), r4(5.4*big*s)]), _mix(DUST, k.fog, .35), .62, 2.1, .8, .04, .12, 3.),
          k.cloud("smoke", [0, 0, r4(.8*s)], r4(t+.3*k.L), 8*k.n, .85*big, 2.3*k.L, dict(type="disc", radius=r4(.5*big*s), toward="up", speed=[r4(.4*s), r4(1.5*s)]), None, .7, 1.8, .9, .3, .5, 1.),
          k.shake("wave", at, t, 2.7*big))
    k.away = dict(ground=True)
    k.put("土台", *k.split("split", [0, 0], t, 1.5*big, 2.2*k.L))
    return t, at, .8*big


def flames(k, t):
    """根元で白く、先へ赤くちぎれる炎。火の粉と陽炎と薄い煙"""
    s, T = k.s, (1.1, 1.3, 1.5)[k.g-1]*k.L
    z = (1., 1.35, 1.8)[k.g-1]
    disc = lambda r, lo, hi: dict(type="disc", radius=r4(r*z*s), toward="up", speed=[r4(lo*z*s), r4(hi*z*s)])
    k.put("主役", k.fires("fire_back", [0, 0, r4(.62*z*s)], t, 26*k.n, .62*z, .95, disc(.34, .3, 1.1), 1.7, T, 1.25, .7),
          k.fires("fire_body", [0, 0, r4(.46*z*s)], t, 30*k.n, .44*z, .75, disc(.28, .3, 1.2), 2.6, T, 1.3, .7),
          k.fires("fire_low", [0, 0, r4(.2*z*s)], t, 22*k.n, .3*z, .55, disc(.42, .1, .5), 2.8, T, 1.1, .4))
    k.put("空気", k.cloud("smoke", [0, 0, r4(1.7*z*s)], r4(t+.25), 12*k.n, .42*z, 1.7, disc(.2, .5, 1.5), None, .42, 2., .55, T, .5, .8),
          dot("haze", ["#506080", "#ffffff"], 10, .8*z*s, .9, dict(map="puff"), start=t, origin=[0, 0, r4(1.2*z*s)], opacity=0, glow=0, refract=dict(bend=.06, noise=.03, size=.16, flow=[0, 0, 1.4]), shape=dict(type="disc", radius=r4(.35*z*s), toward="up", speed=[.6, 1.4]), emit=r4(T)))
    k.put("余韻", k.sparks("ember", [0, 0, r4(.3*s)], t, 110, 3.6*z, 1.3, 26, k.hot[2:], .012, 1.2, 1.4, 4, 3.) | dict(emit=r4(T), turbulence=dict(power=6., span=r4(.55*s), rate=1.4)))
    k.away = dict(calm=True, ground=True)
    k.put("土台", *k.split("scorch", [0, 0], t, .62*z, r4(T+1.1*k.L), .9, 1.6))
    return t, [0, 0, r4(.3*s)], .8


def slash(k, t):
    """細い光の刃と、絹のように流れる筋。刃の通った所から火花が離れ、景色がわずかに切れてずれる"""
    s = k.s
    w = dict(angle=42, sweep=226, draw_in=.1, growth=.04, origin=[0, 0, r4(1.05*s)])
    def cut(tag, t, tilt, r, c, a_, full):
        a = lambda name, colors, rr, ww, life, m, start=0., dt=(0, 0), **q: arc(name+tag, colors, r*rr*s, r*ww*s, life, m, start=r4(t+start), tilt=[tilt[0]+dt[0], tilt[1]+dt[1], tilt[2]], **w | q)
        k.put("空気", a("bend", c[2:], .96, .5, .3, dict(map="streak", gain=1), 0, opacity=0, glow=0, refract=dict(bend=.07, noise=.02, size=.1, flow=[0, 0, 0])))
        k.put("主役",
              a("veil", [_mix("#000000", c[1], .5), c[1], c[2], c[3]], .97, .62, .5, dict(map="silk", tile=[.7, 1.5], scroll=[-1.1, 0], detail="wisp", detail_tile=[1.5, 1.3], detail_scroll=[-1.6, 0], mix=.42, warp=.12, inner=2.2, core=.8, core_width=.1, core_gain=0, tail=.8, taper=[1.2, .35], erode=[[0, .12], [.16, .3], [.5, 1.08]], soft=.45, gain=[[0, 1.05], [.2, .7], [.5, .3]]), 0, glow=.3),
              a("thread", c[1:], 1., .4, .4, dict(map="streak", tile=[.5, 1.4], scroll=[-2.2, 0], detail="streak", detail_tile=[.9, 2.2], detail_scroll=[-2.8, 0], mix=.5, inner=1.6, core=.7, core_width=.06, core_gain=0, tail=.9, taper=[1.5, .3], erode=[[0, .3], [.14, .42], [.4, 1.05]], soft=.18, gain=[[0, 2.1], [.14, 1.4], [.4, .7]]), 0),
              a("edge", k.light if c is k.c else c[2:], 1.03, .035, .26, dict(map="streak", tile=[.5, .2], scroll=[-2, 0], core=.1, core_width=.4, core_gain=2.2, tail=.8, taper=[1.8, .3], erode=[[0, -.1], [.1, 0], [.26, .95]], soft=.4, gain=[[0, 3.], [.09, 2.2], [.26, .7]]), 0))
        for i in range((1, 3, 4)[full-1]):
            rr, L = (1.09, .86, 1.17, .72)[i], (.46, .34, .55, .3)[i]
            k.put("主役", a(f"hair_{i}", (a_ if i % 2 else c)[1:], rr, (.012, .01, .009, .008)[i], L, dict(map="streak", tile=[.8, .5], scroll=[-1.2, 0], inner=.8, core=0, core_width=.5, core_gain=1.4, taper=[2., .8], tail=.5, erode=[[0, .05], [r4(.4*L), .3], [L, 1.05]], soft=.25, gain=[[0, 2.6], [L, .9]]), .014*i, ((-4, 5), (6, -5), (-9, 9), (8, -9))[i], angle=(50, 38, 64, 34)[i], sweep=(214, 180, 168, 150)[i]))
        k.put("余韻", dot("shed"+tag, c[2:], (50, 80, 130)[full-1]*k.n, .011*s**.5, .75, dict(map="glow", gain=3.2, size=[[0, 1], [1, .2]], fade=[[0, 1], [.6, 1], [1, 0]]), start=t, origin=[0, 0, r4(1.05*s)], emit=.12,
              shape=dict(type="sweep", radius=r4(r*.98*s), begin=42, turn=226, tilt=[tilt[0], tilt[1], tilt[2]], toward="out", speed=[r4(.3*s), r4(4.6*s)]), gravity=[0, 0, -5.], drag=2.2, trail=5, floor=.015, bounce=.3, vary=dict(width=[.4, 1.9], life=[.3, 1.3]), turbulence=dict(power=4., span=r4(.4*s), rate=1.2)))
    end = [r4(-.42*s), r4(-.72*s), r4(.12*s)]
    if k.count and k.count > 1:
        turns = ((58, 20, 0), (112, -24, 0), (84, 34, 0), (40, -30, 0), (128, 12, 0))
        for i in range(k.count):
            cut(f"_{i}", r4(t+.21*i), turns[i % 5], 1.4 if i == k.count-1 else 1.15, k.a if i % 2 else k.c, k.c, 2 if i == k.count-1 and k.count < 4 else 1)
        return r4(t+.21*(k.count-1)+.09), [r4(-.2*s), r4(-.8*s), r4(.6*s)], 1.
    if k.g > 2:
        cut("_a", t, (58, 20, 0), 1.25, k.c, k.a, 2)
        cut("_b", r4(t+.26), (112, -24, 0), 1.4, k.c, k.a, 3)
        return r4(t+.35), [r4(-.3*s), r4(-.8*s), r4(1.*s)], .9
    cut("", t, (58, 20, 0), 1.3, k.c, k.a, k.g)
    return r4(t+.09), end, .65


def beam(k, a, b, t, L, w, tag=""):
    """2点を結ぶ光の束。白い芯、速く流れる筋、巻き付く細い線、外側のにじみ"""
    s = k.s
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = (b-a)/np.linalg.norm(b-a)
    e1 = np.cross(d, [0, 1., 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    u = np.linspace(0, 1, 26)[:, None]
    q = dict(start=t, draw_in=.09)
    er = lambda x: [[0, r4(x-.1)], [r4(.6*L), x], [r4(L), 1.06]]
    thick = lambda v: dict(width=[[0, r4(min(v*1.7, 1.99))], [r4(.1*L), r4(min(v, 1.99))], [r4(.3*L), r4(min(v*1.1, 1.99))], [r4(.65*L), r4(min(v, 1.99))], [r4(L), r4(min(v*.1, 1.99))]])
    way = a+(b-a)*u
    c = k.c
    k.put("主役", line("halo"+tag, [_mix("#000000", c[1], .6), c[1], c[2]], way, 1.9*w, L, dict(map="cloud", tile=[1.4, .5], scroll=[-3, 0], inner=2.8, taper=[.2, .12], erode=er(-.2), soft=.9, gain=.3), curves=thick(1.9*w), **q),
          line("stream"+tag, c, way, 1.05*w, L, dict(map="streak", tile=[.55, 1.3], scroll=[-4.6, 0], detail="wisp", detail_tile=[1.3, 1.1], detail_scroll=[-6., 0], mix=.45, warp=.1, inner=1.5, taper=[.22, .1], erode=er(.36), soft=.3, gain=1.35), curves=thick(1.05*w), **q),
          line("silk"+tag, c[1:], way, .7*w, L, dict(map="silk", tile=[.8, 1.6], scroll=[-5.2, 0], detail="streak", detail_tile=[.7, 1.8], detail_scroll=[-7., 0], mix=.4, inner=1.2, taper=[.16, .08], erode=er(.3), soft=.3, gain=1.3), curves=thick(.7*w), **q),
          line("core"+tag, k.light, way, .27*w, L, dict(map="streak", tile=[.6, .8], scroll=[-5, 0], mix=.2, inner=.9, core_width=.55, core_gain=1.7, taper=[.1, .05], erode=er(.08), soft=.3, gain=2.2), curves=thick(.2*w), **q))
    for i in range((1, 2, 3)[k.g-1]):                      # 巻き付く細い線
        v = np.linspace(0, 1, 60)
        ph = 6.2832*((2.2+.7*i)*v+.37*i)
        p = a+np.outer(v, b-a)+np.outer(np.cos(ph)*(.55+.18*i)*w, e1)+np.outer(np.sin(ph)*(.55+.18*i)*w, e2)
        k.put("主役", line(f"twine{tag}_{i}", (k.a if i % 2 else c)[1:], p, .035*w, r4(L*.95), dict(map="streak", tile=[1.2, .5], scroll=[-3., 0], inner=.8, core_width=.6, core_gain=1.6, taper=[.4, .4], erode=er(.12), soft=.3, gain=2.), start=r4(t+.03*i), draw_in=.13, spin=0))
    if k.g > 1:                                            # 表面を走る細い放電
        g = np.random.default_rng(5)
        k.put("主役", line("arcs"+tag, k.light, _way(g, a, b, 20, .34*w), .022*w, r4(L*.9), dict(map="streak", inner=.8, core_width=.6, core_gain=1.4, taper=[.2, .2], gain=1.5), start=t, draw_in=.09, jitter=r4(min(.12*w, 1)), flicker=22, seed=5))
    return d


def ray(k, t):
    """手元に光が集まり、細く通ってから一気に太くなる。当たった所は火花と煙。床が長く照らされる"""
    s, L = k.s, k.L*(.8, .95, 1.2)[k.g-1]
    a, b = np.array([-1.6, 0, 1.])*s, np.array([1.8, 0, 1.14])*s
    A, B = ([r4(x) for x in p] for p in (a, b))
    w = (.2, .28, .42)[k.g-1]*s
    lean = r4(math.degrees(math.acos(((b-a)/np.linalg.norm(b-a))[2])))
    if k.g > 1:
        k.put("予兆", line("omen", k.light, a+(b-a)*np.linspace(0, 1, 8)[:, None], .016*s, .13, dict(map="streak", inner=1.4, core_width=.5, core_gain=2., taper=[.1, .1], gain=1.6), start=r4(t-.12), draw_in=.05))
    beam(k, a, b, t, L, w)
    k.put("当たり", k.glow("fire", A, r4(t-.02), 1.1, 1.2, r4(L*.5)), k.flare("fire_star", A, r4(t-.02), 1.5, (1, 0, 0), 1.8, .3),
          k.glow("burn", B, t, 1.25, .8, r4(L)) | dict(vary=dict(life=[1, 1], width=[1, 1])))
    k.put("空気", k.ring("muzzle", k.c, A, t, .75, .2, .35, (0, lean, 0), 1.2, .04), k.shake("wave", B, t, 1.5, .4))
    back = dict(type="cone", radius=r4(.1*s), angle=72, tilt=[0, -90, 0])
    k.put("余韻", k.sparks("splash", B, t, 170, 9., .75, 75, k.c[2:], .012, -7., 1.6, 6) | dict(shape=back | dict(speed=[r4(1.*s), r4(9.*s)]), emit=r4(L*.75)))
    k.put("空気", k.cloud("fume", B, r4(t+.04), 14*k.n, .34, 1.2, back | dict(speed=[r4(.5*s), r4(2.6*s)]), None, .5, 2.2, .7, r4(L*.7), .5, 2.),
          k.cloud("dust", [r4(.1*s), 0, r4(.1*s)], r4(t+.05), 14*k.n, .36, 1.5, dict(type="box", size=[r4(3.*s), r4(.35*s), r4(.05*s)], toward="random", speed=[r4(.3*s), r4(1.2*s)]), _mix(DUST, k.fog, .4), .34, 2., .6, r4(L*.7), .25, 1.6))
    k.away = dict(up=False, tilt=(0, lean, 0), axis=(0, 0, 1), ground=False)
    return r4(t+.07), B, .7


def bolt(k, t):
    """白く細い幹と、髪の毛ほどの枝。2〜3度またたき、当たった所から煙と火花が上がる"""
    s, foot = k.s, np.array([.1, 0, .02])*k.s
    def strike(tag, t, seed, life, top, at, forks, fat=1.):
        g = np.random.default_rng(seed)
        way = _way(g, np.array(top)*s, at, 19, .085*s)
        fade = lambda v: [[0, v], [r4(.18*life), r4(.35*v)], [r4(.3*life), r4(.9*v)], [r4(.6*life), r4(.4*v)], [life, 0]]
        q = dict(start=t, flicker=18, seed=seed)
        k.put("主役", line("glow"+tag, [_mix("#000000", k.c[1], .5), k.c[1], k.c[2]], way, .3*fat*s, life, dict(map="cloud", tile=[1.5, .5], scroll=[-3, 0], inner=3., taper=[.15, 0], soft=.8, gain=fade(.42)), **q),
              line("trunk"+tag, k.light, way, .02*fat*s, life, dict(map="streak", inner=.7, core_width=.8, core_gain=2.4, taper=[.12, 0], gain=fade(3.4)), jitter=.004, **q),
              line("sheath"+tag, k.c[2:], way, .05*fat*s, life, dict(map="streak", inner=1.3, core_width=.4, core_gain=.8, taper=[.2, 0], gain=fade(1.5)), jitter=.004, **q))
        for i in range(min(4, forks//3+1)):                  # 途中から分かれ、下へ向かって空を探る枝
            j = 3+int(g.integers(0, 11))
            reach = (.35+.55*g.random())*s
            side = g.normal(0, 1, 3)*[1, .6, 0]
            side = side/np.linalg.norm(side)*reach*.75+np.array([0, 0, -reach])
            k.put("主役", line(f"fork{tag}_{i}", k.c[2:], _way(g, way[j], way[j]+side, 11, .035*s), .016*fat*s, r4(life*(.6+.4*g.random())), dict(map="streak", inner=.8, core_width=.7, core_gain=1.8, taper=[.05, .9], gain=fade(2.2)), start=r4(t+.01*i), draw_in=.05, flicker=22, jitter=.01, seed=seed+i))
        return way
    k.away = dict(ground=True)
    n = k.count or 1
    if n > 1:
        for i in range(n):
            a = i*2.4
            at = np.array([0, 0, .02])*s if i == n-1 else np.array([1.05*math.cos(a), .7*math.sin(a), .02])*s
            strike(f"_{i}", r4(t+.16*i), 4+3*i, .34, (at[0]/s-.3, at[1]/s+.15, 3.4), at, 5)
            if i < n-1:
                k.put("余韻", k.sparks(f"hop_{i}", [r4(x) for x in at], r4(t+.16*i), 26, 6., .6))
        t = r4(t+.16*(n-1))
        foot = np.array([0, 0, .02])*s
    else:
        strike("", t, 4, r4(.42*k.L), (-.3, .2, 3.4), foot, (5, 8, 9)[k.g-1])
        if k.g > 2:
            strike("2", r4(t+.34), 8, .24, (.35, .1, 3.4), foot, 4, .8)
            strike("3", r4(t+.6), 15, .5, (0, .1, 3.6), foot, 12, 1.8)
            t = r4(t+.6)
    at = [r4(foot[0]), r4(foot[1])]
    k.put("土台", *k.split("split", at, t, (.7, .95, 1.5)[k.g-1], 1.9*k.L))
    k.put("空気", k.cloud("fume", [*at, r4(.12*s)], r4(t+.05), 9*k.n, .32*(1+.25*k.g), 1.5, dict(type="cone", radius=r4(.15*s), angle=66, speed=[r4(.4*s), r4(2.4*s)]), None, .5, 2., .7, .15, .5))
    k.put("余韻", *(q | dict(name="arc_"+q["name"]) for q in k.crawl([*at, 0], r4(t+.06), .9)))
    return t, [at[0], at[1], r4(.2*s)], (.7, .8, 1.1)[k.g-1]


def zap(k, t):
    """手元から相手へ走る電撃。枝が空を探りながら伸び、つながった瞬間に太く光る。最後は細い放電だけが残る"""
    s, L = k.s, (.55, .75, 1.)[k.g-1]*k.L
    a, b = np.array([-1.6, 0, 1.05])*s, np.array([1.8, 0, 1.05])*s
    A, B = ([r4(x) for x in p] for p in (a, b))
    pulse = lambda v, T: [[0, v], [r4(.12*T), r4(.45*v)], [r4(.22*T), v], [r4(.45*T), r4(.5*v)], [r4(.6*T), r4(.85*v)], [r4(T), 0]]
    for i in range((2, 3, 4)[k.g-1]):
        g = np.random.default_rng(20+i)
        way = _way(g, a, b, 17, (.05, .1, .15, .2)[i]*s)
        T, fat = r4(L*(1-.1*i)), (1., .5, .34, .3)[i]
        q = dict(start=r4(t+.02*i), draw_in=.07, flicker=(16, 20, 24, 24)[i], seed=20+i)
        if not i:
            k.put("主役", line("glow", [_mix("#000000", k.c[1], .5), k.c[1], k.c[2]], way, .3*s, T, dict(map="cloud", tile=[1.4, .5], scroll=[-3, 0], inner=2.8, taper=[.1, .1], soft=.8, gain=pulse(.5, T)), **q))
        k.put("主役", line(f"sheath_{i}", (k.a if i == 2 else k.c)[2:], way, .055*fat*s, T, dict(map="streak", inner=1.2, core_width=.4, core_gain=1., taper=[.15, .15], gain=pulse(1.7, T)), jitter=.012, branches=(5, 3, 2, 2)[i], branch_length=.22, **q),
              line(f"trunk_{i}", k.light, way, .02*fat*s, T, dict(map="streak", inner=.7, core_width=.8, core_gain=2.2, taper=[.1, .1], gain=pulse(3., T)), jitter=.012, **q))
    for i in range(k.g):                                    # 遅れて残る、短い放電
        g = np.random.default_rng(40+i)
        p = a+(b-a)*(.2+.28*i)
        k.put("余韻", line(f"last_{i}", k.light, _way(g, p, p+np.array([.7, (-.2, .25, -.1)[i], (.18, -.2, .1)[i]])*s, 8, .06*s), .011*s, .2, dict(map="streak", inner=.8, core_width=.7, core_gain=1.4, taper=[.4, .5], gain=1.6), start=r4(t+L*.8+.06*i), jitter=.03, flicker=24, seed=40+i))
    k.put("当たり", k.glow("grip", A, t, .7, 1., r4(L)) | dict(vary=dict(life=[1, 1], width=[1, 1])), k.glow("strike", B, r4(t+.06), 1.2, .9, r4(L*.8)) | dict(vary=dict(life=[1, 1], width=[1, 1])))
    k.put("余韻", k.sparks("splash", B, r4(t+.06), 90, 7., .7, 100, k.c[2:], .012, -7., 1.6, 5) | dict(emit=r4(L*.6)))
    k.away = dict(up=False, tilt=(0, 90, 0), axis=(0, 0, 1))
    return r4(t+.07), B, .75


def shot(k, t):
    """火の尾を引いて飛び、煙の筋を残す弾"""
    s, T = k.s, .5*k.L
    n = k.count or (1, 3, 5)[k.g-1]
    goal, start = np.array([1.35, 0, .85])*s, np.array([-1.6, 0, 1.])*s
    for i in range(n):
        a = r4(t+.13*i)
        u = np.linspace(0, 1, 13)[:, None]
        bend = 0 if n == 1 else (i-(n-1)/2)/((n-1)/2)
        p = start+(goal-start)*u+4*u*(1-u)*np.array([0, .7*math.sin(2.1*i), .72*bend+.12])*s
        big = 1.3 if i == n-1 and n > 1 else 1.
        way = dict(keys=[[r4(x*T), *(r4(c) for c in v)] for x, v in zip(u[:, 0]**.82, p)], start=a)
        still = dict(type="sphere", radius=r4(.03*s), speed=[r4(.05*s), r4(.35*s)])
        if not k.warm:
            k.put("主役", dot(f"glow_{i}", k.c, 60*k.n, .11*big*s, .34, dict(map="glow", gain=[[0, 1.6], [.34, .5]], size=[[0, 1], [1, .15]], fade=[[0, 1], [1, 0]]), shape=still, emit=r4(T), drag=1., gravity=[0, 0, 0], **way))
        else: k.put("主役", k.blast(f"tail_{i}", [0, 0, 0], a, 30*k.n, .13*big, .42, still, 3.4, .95, r4(T), .1) | way)
        k.put("主役", k.glow(f"core_{i}", [0, 0, 0], a, .42*big, 1.6, r4(T)) | dict(follow=1, vary=dict(life=[1, 1], width=[1, 1])) | way)
        if n < 4 or i == n-1:
            k.put("空気", k.cloud(f"trail_{i}", [0, 0, 0], r4(a+.04), 18*k.n, .15*big, 1.1, still, None, .42, 2.2, .6, r4(T), .15, 1.) | way | dict(start=r4(a+.04)))
        if i < n-1 and i % 2 == 0:
            q = [r4(c) for c in goal+[0, .1*(i-2)*s, .18*(1-i)*s]]
            k.put("当たり", k.blast(f"pop_{i}", q, r4(a+T), 3, .3, .6, dict(type="sphere", radius=r4(.08*s), speed=[r4(.1*s), r4(1.2*s)]), 2.4), k.sparks(f"pop_s_{i}", q, r4(a+T), 30, 6., .5, 180, k.hot[2:]))
    end = r4(t+.13*(n-1)+T)
    at = [r4(c) for c in goal]
    k.put("主役", k.blast("ball", at, end, 7*k.n, .5*(.8+.25*k.g), 1.1*k.L, dict(type="sphere", radius=r4(.16*s), speed=[r4(.3*s), r4(2.6*s)]), 2.8))
    k.put("余韻", k.sparks("spark", at, end, 90, 8., .9, 180, k.hot[2:]))
    k.away = dict(up=False, tilt=(0, 90, 0), axis=(0, 0, 1))
    return end, at, (.7, .85, 1.1)[k.g-1]


MAKE = {"爆発": boom, "炎": flames, "斬撃": slash, "光線": ray, "稲妻": bolt, "電撃": zap, "弾": shot}


# ---- 作ってある設計の描き替え（画風を替える、脇役のひな形）
def _light(c):
    return sum(int(c[i:i+2], 16)*w for i, w in ((1, .3), (3, .59), (5, .11)))/255


def convert(q):
    """層1つを、この質感へ。形と動きは変えない。影だけの層は、黒（闇）でなければ None"""
    from .finish import Shade
    m = q.get("material")
    if not m or "surface" in m or q.get("refract") and not q.get("opacity", 1):      # 地面の質感は、どちらの見た目でも同じ面
        return q
    q, m, over = dict(q), dict(m), m.get("blend") == "over"
    tones = sorted(q["colors"], key=_light)
    dark = _light(tones[-1]) < .13
    if q["type"] == "particles" and m["map"] == "puff" and over:
        keep = {k: m[k] for k in ("size", "fade", "turn", "align", "scatter") if k in m}
        q["material"] = dict(map="smoke", blend="over", edge_color=tones[round((len(tones)-1)*.6)], gain=0, inner=.95, core=1., detail="cloud", detail_tile=[1.1, 1.1], mix=.3, warp=.05, soft=.4) | keep
        q["material"]["turn"] = max(-20, min(20, m.get("turn", 0)))
        q["width"], q["count"], q["glow"] = r4(min(2, q["width"]*1.35)), max(1, round(q["count"]*.5)), 0
        return q
    if q["type"] == "particles" and m["map"] == "flame" and m.get("aspect", 1.4) <= 3 and (over or q["width"] > .05) and not dark:
        hot = [_mix("#000000", tones[0], .4), tones[len(tones)//3], tones[-1], _mix(tones[-1], "#ffffff", .35), _mix(tones[-1], "#ffffff", .85)]
        keep = {k: m[k] for k in ("size", "fade", "align", "scatter", "erode") if k in m}
        q["colors"] = hot
        q["material"] = dict(map="fire", blend="over", edge_color=tones[0], gain=2.3, inner=.12, aspect=min(2.4, m.get("aspect", 1.4)), pivot=max(-.3, min(0, m.get("pivot", 0))), detail="wisp", detail_tile=[1., 1.6], mix=.3, warp=.07, soft=.3) | keep
        q["width"], q["count"], q["glow"] = r4(min(2, q["width"]*1.35)), max(1, round(q["count"]*.6)), .4
        return q
    if q["type"] in ("arc", "stroke") and over and m["map"] not in ("crack", "rune"):
        if dark or isinstance(q["colors"], Shade):
            return q if dark else None
        g = m.get("gain", 1.)
        soft = lambda v: r4(max(.5, min(1.7, v*.24)))
        m.update(blend="add", soft=max(.3, m.get("soft", .25)), core_gain=max(.5, m.get("core_gain", 0)), core_width=m.get("core_width", .12), detail=m.get("detail", "wisp"), mix=max(.35, m.get("mix", 0)),
                 gain=[[t, soft(v)] for t, v in g] if isinstance(g, list) else soft(g))
        q["colors"] = [_mix("#000000", tones[0], .5), *tones, _mix(tones[-1], "#ffffff", .5)][:12]
        q["material"], q["glow"] = m, .4
        return q
    if q["type"] == "particles" and over and m["map"] in ("needle", "glow", "shard", "burst", "flame") and "model" not in q:      # 平らな筋の束は、光の筋へ
        if isinstance(q["colors"], Shade) and not dark:
            return None
        g = m.get("gain", 1.)
        soft = lambda v: r4(max(.35, min(1.1, v*.3)))
        m.update(blend="add", soft=max(.35, m.get("soft", .25)), gain=[[t, soft(v)] for t, v in g] if isinstance(g, list) else soft(g))
        q["material"], q["width"], q["glow"] = m, r4(q["width"]*.8), .4
        return q
    if q["type"] == "particles" and m["map"] in ("needle", "glow") and q["width"] < .05:
        q["material"] = m | dict(gain=[[t, r4(min(40, v*1.5))] for t, v in m["gain"]] if isinstance(m.get("gain"), list) else r4(min(40, m.get("gain", 1.)*1.5)))
    return q


def rework(layers, title=None):
    """専用の作り（MAKE）の無い題材とひな形を描き替える"""
    return list(layers) if title in MAKE else [x for x in map(convert, layers) if x is not None]
