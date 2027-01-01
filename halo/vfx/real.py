# Copyright (c) 2026 Lida
"""VX36・37 写実寄りの質感（質感=リアル）。ゲームの質感を土台に、爆発と炎を写実の連番（combust.py）で組む。

  ・火は、明るさでなく温度で色が決まる。冷めた縁は暗い赤、芯だけが黄〜白
  ・すすの黒い煙が、中の火を部分的に隠す。割れ目から光が漏れて、厚みに見える
  ・1つの連番に爆発の全体（ふくらむ・巻く・冷める）が入っている。小さい玉を重ねて作らない
  ・水（VX37）は、筋になって飛び、ちぎれて滴になる連番。砕けた所は白く、まとまった所は透ける。光の輪やきらめきは付けない
  ・煙（VX37）は、地面から湧いて巻きながら昇る柱の連番。夜に、ひとりでに明るく見せない
連番の無い題材は、ゲームの質感の作りをそのまま使う。"""
from .recipes import r4, dot, tone, _soil, _over
from .maps import HOT
from .finish import _mix
from .game import Game, DUST, convert as gamed

# 1800〜6000度あたりの見え方。暗い → 白熱
FLAME = ["#000000", "#ff3c00", "#ff6e08", "#ff9824", "#ffba4a", "#ffd47c", "#ffefc4"]
SOOT = {"炎": "#857a72", "溶岩": "#7a706a", "土": "#8a7660"}
TALL = dict(fireball=1.036, blaze=1.3, plume=1.475, splash=1.25)                       # 絵の縦横比（高さ÷幅）


def heat(k):
    """温度の色。火でない性質は、同じ明るさの並びをその色で"""
    c = k.c
    return FLAME if k.warm else ["#000000", _mix("#000000", c[1], .7), c[1], _mix(c[1], c[2], .6), c[2], c[3], _mix(c[4], "#ffffff", .4)]


class Real(Game):
    look = "リアル"
    wet = False                                              # 水の柱と水の爆発。光の輪・きらめき・光る床を付けない

    def __init__(s, *a):
        super().__init__(*a)
        s.soot_color = "#120e18" if s.black else SOOT.get(s.nature, _mix(s.fog, "#404040", .3))
        s.fire_colors = heat(s)

    def vapor(s, *a, **k):
        """霧と、水のまわりの湿った空気。夜の暗い場面で、ひとりでに明るく見せない"""
        q = s.cloud(*a, **k)
        return q | dict(material=q["material"] | dict(night=.3))

    def before(s, at, t, size=1.):
        if not s.wet:
            return super().before(at, t, size)
        s.put("予兆", surf(s, "well", [0, 0, 0], 0., 9*s.n, .34, .42, .22, vary=.4, emit=r4(max(.05, t-.1)), play=(0, .75)))

    def hit(s, *a, **k):
        if not s.wet:
            super().hit(*a, **k)

    def fling(s, *a, **k):
        return [] if s.wet else super().fling(*a, **k)

    def linger(s, *a, **k):
        return [] if s.wet else super().linger(*a, **k)

    def ground(s, *a, **k):
        return None if s.wet else super().ground(*a, **k)

    def put(s, role, *layers):
        super().put(role, *(q for q in layers if q is not None))

    def char(s, name, t, radius, life):
        """焦げた床と熾火。光る割れ目の代わり"""
        if not s.warm:
            return s.scar([0, 0], t, radius, life)
        return [_soil(name, "burn", ["#0b0908", "#14100e", "#1c1512", "#7a2408", "#ff7a14"], r4(radius*1.25*s.s), r4(life*1.6), [[0, .25], [.10, .9], [.3, 1.], [1, 1.]],
                      dict(edge_color="#ff5a10", gain=[[0, .34], [r4(.4*life), .26], [r4(1.3*life), .05]], rough=1.), start=t) | _over(r4(life*1.6), .7, top=.8)]

    def whole(s, name, at, t, count, width, life, spread=.0, gain=1., kind="fireball", play=(0, 1), emit=0., opacity=1., vary=.12, fade=None, color=None, **k):
        """写実の連番を1枚の大きな面として置く。at は底の高さ"""
        tall = TALL[kind]
        return dot(name, s.fire_colors, count, width*s.s, life, dict(map=kind, blend="over", edge_color=color or s.soot_color, gain=gain, edge_gain=.16, inner=dict(fireball=1.15, blaze=.8, plume=1.15, splash=1.)[kind], core=0, aspect=tall, pivot=0, turn=0,
                   detail="cloud", detail_tile=[2.2, 2.2], mix=.10, warp=.012, soft=.25, play=list(play), size=[[0, 1], [1, 1.06]], fade=fade or [[0, 1], [.62, 1], [1, 0]]), start=t,
                   origin=[at[0], at[1], r4(at[2]+width*s.s*(tall+(.09 if kind == "blaze" else 0)))], shape=dict(type="disc", radius=r4(max(.001, spread*s.s)), toward="up", speed=[0, r4(.06*s.s)]), emit=r4(emit), drag=1., gravity=[0, 0, 0], opacity=opacity, glow=.35 if kind in HOT else 0,
                   vary=dict(width=[1-vary, 1+vary], life=[1-vary*.6, 1+vary*.6]), soft=r4(.35*s.s)) | ({} if kind in HOT else dict(light=False)) | k


def boom(k, t):
    """一瞬の白い閃光 → 火の玉がふくらみ、すすに包まれて黒い煙へ → 岩と火花が降り、地面を土煙が走る"""
    s, big = k.s, (.8, 1., 1.3)[k.g-1]
    at = [0, 0, r4(.42*s)]
    k.put("当たり", k.glow("flash", at, t, 3.8*big, 1.8, .12))
    k.put("主役", k.whole("ball", [0, 0, r4(-.12*s)], t, 1, 1.95*big, 2.5*k.L, gain=1.15, vary=0),
          k.whole("ball_side", [0, 0, r4(-.10*s)], r4(t+.05), 4*k.n, .95*big, 1.9*k.L, .85*big, gain=1., play=(.02, 1), vary=.3, emit=.10),
          k.whole("ball_top", [0, 0, r4(.75*big*s)], r4(t+.10), 2, 1.05*big, 2.2*k.L, .4*big, gain=.9, play=(.05, 1), vary=.2, emit=.08))
    k.put("余韻", k.sparks("spark_a", at, t, 190, 13*big, 1.3*k.L, 80, k.fire_colors[2:6], .011, -8., 2.6, 6), k.sparks("spark_b", at, r4(t+.03), 60, 6*big, 1.8*k.L, 66, k.fire_colors[1:4], .015, -5., 2.4, 4),
          k.rocks("rocks", [0, 0, r4(.1*s)], t, 46, 6.*big, .05))
    dust = _mix(DUST, "#5a5048", .5)
    k.put("空気", k.cloud("dust", [0, 0, r4(.10*s)], r4(t+.03), 22*k.n, .5*big, 2.*k.L, dict(type="ring", radius=r4(.5*big*s), toward="out", speed=[r4(3.*big*s), r4(7.5*big*s)]), dust, .5, 2.4, .7, .05, .05, 3.2),
          k.shake("wave", at, t, 3.*big))
    k.put("土台", *k.char("char", r4(t+.02), 1.1*big, 2.4*k.L))
    k.away = dict(calm=True, ground=True)
    return t, at, .5*big


def flames(k, t):
    """透ける炎の膜が立ち上がり、先でちぎれる。火の粉と陽炎と、薄い黒煙"""
    s, T = k.s, (1.5, 1.8, 2.1)[k.g-1]*k.L
    z = (1., 1.35, 1.8)[k.g-1]
    soft = [[0, 0], [.16, 1], [.72, 1], [1, 0]]
    k.put("主役", k.whole("fire_first", [0, 0, 0], t, 3, .62*z, 1.25, .10*z, 1., "blaze", emit=.34, vary=.2, fade=[[0, 0], [.06, 1], [.7, 1], [1, 0]]),
          k.whole("fire_back", [0, r4(.10*s), 0], t, 3*k.n, 1.0*z, 1.5, .06*z, .8, "blaze", emit=T, vary=.12, fade=soft),
          k.whole("fire_body", [0, 0, 0], t, 3*k.n, .80*z, 1.35, .10*z, 1.1, "blaze", emit=T, vary=.15, fade=soft),
          k.whole("fire_low", [0, r4(-.05*s), 0], t, 7*k.n, .36*z, 1.1, .36*z, .95, "blaze", emit=T, vary=.3, fade=soft))
    k.put("空気", k.cloud("smoke", [0, 0, r4(1.9*z*s)], r4(t+.35), 14*k.n, .5*z, 2.2, dict(type="disc", radius=r4(.22*z*s), toward="up", speed=[r4(.7*z*s), r4(1.8*z*s)]), "#4a4441" if k.warm else k.soot_color, .5, 2.4, .8, T, .5, .7),
          dot("haze", ["#506080", "#ffffff"], 10, .8*z*s, .9, dict(map="puff"), start=t, origin=[0, 0, r4(1.4*z*s)], opacity=0, glow=0, refract=dict(bend=.05, noise=.03, size=.12, flow=[0, 0, 1.8]), shape=dict(type="disc", radius=r4(.35*z*s), toward="up", speed=[r4(.8*s), r4(1.6*s)]), emit=r4(T)))
    k.put("余韻", k.sparks("ember", [0, 0, r4(.4*s)], t, 90, 3.4*z, 1.6, 22, k.fire_colors[2:5], .011, 1.4, 1.2, 4, 3.4) | dict(emit=r4(T), turbulence=dict(power=7., span=r4(.55*s), rate=1.6)))
    k.away = dict(calm=True, ground=True)
    k.put("土台", *k.char("char", t, .55*z, r4(T+.6*k.L)))
    return t, [0, 0, r4(.3*s)], .8


def tint(color, base, keep):
    """煙と水の色。選んだ色を、日光の下にある物の色まで落ち着かせる"""
    return _mix(base, tone(color), keep)


def smoke(c, s, n, life):
    """地面から湧き、巻きながら昇る煙。柱は1つの連番で、根元の薄い煙だけを粒で足す"""
    k, T = Real("土", c, None, s, n, life, 2), 2.2*life
    col = tint(c, "#a39d97", .3)
    k.put("主役", k.whole("smoke", [0, 0, r4(-.04*s)], 0., 1, 1.7, r4(3.4*life), kind="plume", play=(0, 1), color=col, vary=0, fade=[[0, 1], [.66, 1], [1, 0]]),
          k.whole("smoke_side", [0, r4(.06*s), r4(-.04*s)], r4(.25*life), 3*n, 1.15, r4(2.8*life), .34, kind="plume", play=(0, 1), color=_mix(col, "#ffffff", .08), emit=r4(.7*life), vary=.2, fade=[[0, 1], [.6, 1], [1, 0]]),
          k.whole("smoke_late", [0, r4(.02*s), r4(-.04*s)], r4(1.5*life), 2, 1.55, r4(2.7*life), .1, kind="plume", play=(.42, 1), color=col, emit=r4(.9*life), vary=.1, fade=[[0, 0], [.22, 1], [.6, 1], [1, 0]]))
    k.put("土台", k.vapor("smoke_foot", [0, 0, r4(.10*s)], 0., 34*n, .42, 1.9*life, dict(type="disc", radius=r4(.42*s), toward="out", speed=[r4(.2*s), r4(1.2*s)]), _mix(col, "#ffffff", .06), .5, 2.1, .8, r4(1.3*T), .04, 2.2, soft=r4(.12*s)))
    return k.out


def mist(c, s, n, life):
    """床をはう霧。輪郭の分かる玉を作らず、薄い幕を何枚も重ねて奥行きを出す"""
    k = Real("水", c, None, s, n, life, 2)
    col = tint(c, "#e2e6e8", .12)
    way = lambda r, lo, hi: dict(type="disc", radius=r4(r*s), speed=[r4(lo*s), r4(hi*s)])
    q = dict(turbulence=dict(power=.5, span=r4(1.6*s), rate=.3), soft=r4(.7*s))
    thin = lambda m: m | dict(material=m["material"] | dict(fade=[[0, 0], [.28, 1], [.62, .9], [1, 0]], size=[[0, .8], [1, 1.35]], soft=.85, mix=.45, turn=5, aspect=.55))
    k.put("空気", thin(k.vapor("mist_low", [0, 0, r4(.16*s)], 0., 46*n, 1.15, 3.4*life, way(1.7, .06, .32), col, .17, 1.4, .7, r4(1.2*life), 0, .5) | q),
          thin(k.vapor("mist", [0, r4(.2*s), r4(.42*s)], r4(.15*life), 24*n, 1.7, 3.2*life, way(1.3, .05, .26), _mix(col, "#ffffff", .2), .10, 1.4, .6, r4(1.1*life), .02, .5) | q))
    return k.out


def wetted(k, t, r, life):
    """落ちた水で濡れた床"""
    d = [_mix(tone(k.hue), x, y) for x, y in (("#101820", .75), ("#5d7280", .7))]
    return _soil("wet", "wet", ["#0f151c", d[0], "#3c4a55"], r4(r*k.s), r4(life), [[0, .05], [.16, .55], [.35, .95], [.5, 1.], [1, 1.]], dict(edge_color=d[1], gain=0, rough=.3), start=r4(t+.22*k.L)) | _over(r4(life), .42) | dict(light=False)


def scatter(k, name, at, t, count, speed, life, angle, width=.8, emit=.06):
    """外へ飛び散る滴の群れ。1枚に何十粒も入っていて、日の光で明暗が付く"""
    s = k.s
    q = surf(k, name, at, t, count*k.n, width, life, vary=.3, emit=emit, play=(.40, .86))
    return q | dict(material=q["material"] | dict(fade=[[0, 0], [.12, 1], [.75, 1], [1, 0]], size=[[0, .45], [.3, 1], [1, 1.25]]), origin=at,
                    shape=dict(type="cone", radius=r4(.15*s), angle=angle, speed=[r4(.4*speed*s**.6), r4(speed*s**.6)]), gravity=[0, 0, -6.5], drag=.5)


def water(k):
    """透けて見える側の水の色。白い泡は、どの色でも白い"""
    return tint(k.hue, "#86a3b0", .30)


def surf(k, name, at, t, count, width, life, spread=0., **q):
    return k.whole(name, at, t, count, width, life, spread, kind="splash", color=water(k), fade=[[0, 1], [.8, 1], [1, 0]], **q)


def splash(c, s, n, life):
    """水面を打った一撃。水の冠と柱が立ち、ちぎれて滴と霧になって落ちる"""
    k = Real("水", c, None, s, n, life, 2)
    L = r4(1.15*life)
    k.put("主役", surf(k, "splash_back", [0, r4(.14*s), 0], .02, 1, 1.75, L, vary=0, opacity=.8), surf(k, "splash", [0, 0, 0], 0., 1, 1.9, L, vary=0),
          surf(k, "splash_side", [0, r4(-.04*s), 0], .03, 3*n, .95, r4(.95*L), .30, vary=.25, emit=.06))
    k.put("余韻", scatter(k, "drop", [0, 0, r4(.35*s)], .10, 9, 4.2, 1.05*life, 46, .75),
          surf(k, "patter", [0, 0, 0], r4(.55*life), 30*n, .13, r4(.42*life), 1.0, vary=.45, emit=r4(.45*life), play=(0, .8)))
    k.put("空気", k.vapor("spray", [0, 0, r4(.35*s)], .08, 16*n, .55, 1.5*life, dict(type="cone", radius=r4(.35*s), angle=44, speed=[r4(.3*s), r4(3.4*s)]), _mix(water(k), "#ffffff", .75), .08, 2.2, .6, .2, -.4, 1.5))
    k.put("土台", wetted(k, .02, 1.35, 3.4*life))
    return k.out


def geyser(k, t):
    """噴き上がり続ける水の柱。次々に跳ね上がる水を重ね、まわりに霧と雨を降らせる"""
    s, T = k.s, (1.2, 1.5, 1.8)[k.g-1]*k.L
    z = (1., 1.3, 1.7)[k.g-1]
    tall = lambda q, a: q | dict(material=q["material"] | dict(aspect=a), origin=[*q["origin"][:2], r4(q["origin"][2]+q["width"]*(a-TALL["splash"]))])
    k.put("主役", tall(surf(k, "jet_back", [0, r4(.12*s), 0], t, 10*k.n, .95*z, r4(1.*k.L), .10*z, emit=T, vary=.12), 1.85), tall(surf(k, "jet", [0, 0, 0], t, 15*k.n, .72*z, r4(.95*k.L), .06*z, emit=T, vary=.14), 1.99),
          surf(k, "jet_foot", [0, r4(-.05*s), 0], t, 14*k.n, .7*z, r4(.7*k.L), .34*z, emit=T, vary=.3))
    k.put("余韻", scatter(k, "rain", [0, 0, r4(1.1*z*s)], r4(t+.22), 16, 2.8*z, 1.2*k.L, 70, .8*z, r4(T)), surf(k, "patter", [0, 0, 0], r4(t+.35), 48*k.n, .14, r4(.42*k.L), 1.2*z, vary=.45, emit=r4(T+.4), play=(0, .8)))
    k.put("空気", k.vapor("spray", [0, 0, r4(.6*z*s)], t, 26*k.n, .8*z, 1.6*k.L, dict(type="cone", radius=r4(.3*z*s), angle=48, speed=[r4(.6*z*s), r4(2.4*z*s)]), _mix(water(k), "#ffffff", .75), .15, 1.9, .6, r4(T), -.2, 1.5))
    k.away, k.wet = dict(calm=True, ground=True), True
    k.put("土台", wetted(k, t, 1.5*z, T+2.4*k.L))
    return t, [0, 0, r4(.3*s)], .7


def gush(k, t):
    """水の爆発。大きな水の壁が一度に跳ね上がり、滝のように落ちる"""
    s, z = k.s, (.9, 1.15, 1.5)[k.g-1]
    L = r4(1.35*k.L)
    k.put("主役", surf(k, "wall_back", [0, r4(.3*s), 0], t, 3, 1.9*z, L, .5*z, vary=.15, emit=.05, opacity=.85), surf(k, "wall", [0, 0, 0], r4(t+.02), 5*k.n, 1.35*z, r4(1.15*k.L), .55*z, vary=.25, emit=.10),
          surf(k, "wall_low", [0, r4(-.1*s), 0], r4(t+.05), 10*k.n, .75*z, r4(.95*k.L), .95*z, vary=.3, emit=.14))
    k.put("余韻", scatter(k, "rain", [0, 0, r4(.3*s)], r4(t+.10), 18, 6.4*z, 1.3*k.L, 55, .95*z), surf(k, "patter", [0, 0, 0], r4(t+.6*k.L), 60*k.n, .15, r4(.45*k.L), 1.7*z, vary=.45, emit=r4(.7*k.L), play=(0, .8)))
    k.put("空気", k.vapor("spray", [0, 0, r4(.6*z*s)], r4(t+.05), 30*k.n, 1.*z, 2.1*k.L, dict(type="cone", radius=r4(.6*z*s), angle=60, speed=[r4(1.*z*s), r4(3.6*z*s)]), _mix(water(k), "#ffffff", .75), .20, 2., .6, .15, -.2, 1.8), k.shake("wave", [0, 0, r4(.3*s)], t, 3.*z))
    k.away, k.wet = dict(calm=True, ground=True), True
    k.put("土台", wetted(k, t, 2.1*z, 3.6*k.L))
    return t, [0, 0, r4(.5*s)], 1.


LIGHT = dict(power=.32, range=5.5, block=True)              # まわりへの照り返し。昼の草や石を白く飛ばさない強さ
MAKE = {"爆発": boom, "炎": flames}
WET = {"光の柱": geyser, "噴き上げ": geyser, "爆発": gush}    # 性質が水のとき
SOLO = {"煙": smoke, "霧": mist, "しぶき": splash}         # 1つで完結する物


def convert(q):
    """作ってある設計の層を、この質感へ。ゲームの連番に替わる火と爆発を、写実の連番へ差し替える"""
    q = gamed(q)
    m = q and q.get("material")
    if m and m["map"] in ("blast", "fire"):
        kind = "fireball" if m["map"] == "blast" else "blaze"
        m = dict(m, map=kind, core=0, mix=.1, warp=.012, gain=1., edge_gain=.35, edge_color=SOOT["炎"], aspect=TALL[kind])
        q = q | dict(material=m, colors=FLAME)
    return q
