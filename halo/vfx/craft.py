# Copyright (c) 2026 Lida
"""VX38 動きや形を式で決めるひな形。渦を巻いて集まる光・描き上がる紋様・的を追う弾・跳ねる火花・もくもくの塊・体から立ちのぼる炎。"""
import numpy as np
from . import figure
from .chase import way
from .recipes import recipe, dot, arc, line, deep, r4, _shape, _thing, _on, _ball, ramp, tone, puffs, haze_of
Z = [0, 0, 0]


@recipe("渦を巻く光", "紫", "まわりの粒が渦を描いて一点へ吸い込まれ、中心が育つ", "対数螺旋", "吸い込む", "集まる光", "渦の溜め", at=(0, 0, 1.2), hit=(.86, (0, 0, 0)))
def vortex(c, s, n, life):
    T, D = 1.5*life, deep(c)
    swirl = lambda t, e, ease=1.5: dict(axis=[0, 1, 0], turns=t, end=e, ease=ease)
    ring = lambda r, wide: dict(type="ring", radius=r4(r*s), shell=wide, speed=[0, 0], tilt=[90, 0, 0])
    m = lambda g: dict(map="glow", gain=g, size=[[0, .35], [.3, 1], [1, .35]], fade=[[0, 0], [.18, 1], [.9, 1], [1, 0]])
    return [dot("vortex_mote", D[1:], 300*n, .036*s**.6, .95*life, m(2.1), shape=ring(1.35, .7), spiral=swirl(1.15, .05), emit=r4(.55*T), trail=9, vary=dict(width=[.35, 1.6], life=[.8, 1.1])),
            dot("vortex_star", D[2:], 34*n, .075*s**.8, 1.05*life, dict(map="star", gain=1.7, size=[[0, 0], [.4, 1], [1, .25]]), shape=ring(1.2, .6), spiral=swirl(.85, .06), emit=r4(.5*T), vary=dict(width=[.5, 1.5])),
            dot("vortex_streak", D[1:], 52*n, .058*s**.8, .8*life, m(1.7), shape=ring(1.6, .4), spiral=swirl(1.35, .04, 1.8), emit=r4(.55*T), trail=22, vary=dict(width=[.5, 1.4])),
            dot("vortex_glow", D[:4], 1, 1.95*s, T, dict(map="glow", gain=[[0, 0], [r4(.6*T), .5], [r4(.92*T), .95], [r4(T), 0]], size=[[0, .3], [.85, 1], [1, .5]])),
            dot("vortex_core", D[2:], 1, .62*s, T, dict(map="flare", gain=[[0, 0], [r4(.3*T), .8], [r4(.9*T), 2.1], [r4(T), 0]], turn=30, size=[[0, .15], [.8, .85], [.93, 1.15], [1, .1]]))]


@recipe("描き上がる紋様", "紫", "光のペン先が一筆で紋様を描き、輪が囲む。背中や足もとに", "内トロコイド", "トロコイド", "スピログラフ", "紋章", at=(0, 0, 1.3), hit=(.45, (0, 0, 0)))
def emblem(c, s, n, life):
    T, D, draw = 2.4*life, deep(c), .85*life
    big, small = figure.trochoid(7, 3, 4.6, .98*s), figure.trochoid(12, 5, 6.2, .52*s)
    keep = lambda g, t=T: [[0, g], [r4(.7*t), g], [r4(t), 0]]
    ink = lambda name, P, w, g, t=0., **k: line(name, D[1:], P, w*s, T-t, dict(map="streak", inner=1.4, core_width=.5, core_gain=1.2, taper=[0, 0], gain=keep(g, T-t)), start=r4(t), draw_in=r4(draw), smooth=True, **k)
    head = lambda name, P, t=0.: dot(name, D[2:], 1, .34*s, draw, dict(map="flare", gain=1.8, fade=[[0, 1], [.9, 1], [1, 0]]), start=r4(t), keys=figure.pen(P, r4(draw)), follow=1)
    dust = dot("emblem_dust", D[1:], 90*n, .022*s**.6, .6*life, dict(map="glow", gain=2., size=[[0, 1], [1, .2]], fade=[[0, 1], [1, 0]]), keys=figure.pen(big, r4(draw)), emit=r4(draw), shape=_ball(.02*s, .05*s, .4*s), gravity=[0, 0, r4(-.4*s)])
    hoop = lambda name, r, w, g, spin, **k: arc(name, D[1:], r*s, w*s, T, dict(map="streak", tile=[4, .5], core_width=.4, core_gain=.8, taper=[0, 0], gain=keep(g)) | k, sweep=360, tilt=[90, 0, 0], spin=spin, draw_in=r4(.9*draw))
    return [ink("emblem_glow", big, .10, .32), ink("emblem", big, .026, 1.9), head("emblem_pen", big), ink("emblem_in", small, .014, 1.5, .25*life), head("emblem_pen_in", small, .25*life), dust,
            hoop("emblem_ring", 1.08, .035, 1.5, 24), hoop("emblem_ring_out", 1.32, .018, 1.2, -36), hoop("emblem_rune", 1.2, .17, .9, -16, map="rune", tile=[9, 1], core=.97, core_width=.02),
            dot("emblem_back", D[:3], 1, 1.7*s, T, dict(map="glow", gain=[[0, 0], [r4(draw), .28], [r4(.7*T), .28], [r4(T), 0]], size=[[0, .8], [1, 1]]), origin=[0, r4(.05*s), 0])]


def _swarm(c, s, n, life, count, own=None, launch=(0, 0, 0), target=(3.4, 0, .1)):
    """count 本が扇に散り、比例航法で的へ集まる。1本は、本体・太い尾・細い芯"""
    D, fly, far = deep(c), .78*life, np.asarray(target, float)*s
    rng, rows, last = np.random.default_rng(17), [], 0.
    for i in range(count):
        a = np.pi*(.08+.84*((i*5) % count+.5)/count)       # 左右へ交互に、上半分の扇
        t = r4(.42*life*i/count)
        kick = rng.uniform(7.5, 11.5)*s/life
        go = way(launch, [rng.uniform(-.9, .5)*s/life, np.cos(a)*kick, np.sin(a)*kick*.8+.5*s/life], far+rng.normal(0, .06, 3)*s, fly, wobble=.05*s, phase=rng.random())
        w, on = rng.uniform(.8, 1.2)*s, dict(keys=go, start=t)
        pal = D if i % 3 else [D[0], *D[2:]]
        if own:
            rows.append(_thing(f"chase_{i}", c, 1, own["width"]*w, fly, own["model"], follow=1, **on))
        else:
            rows.append(dot(f"chase_{i}", pal[2:], 1, .32*w, fly, dict(map="glow", gain=2., size=[[0, .5], [.2, 1], [1, .9]], fade=[[0, 0], [.06, 1], [1, 1]]), follow=1, **on))
        end = r4(fly+.28*life)
        rows += [line(f"chase_tail_{i}", pal[:4], [Z, [0, 0, 1]], .20*w, end, dict(map="silk", detail="streak", detail_tile=[5, 1], mix=.4, tile=[3, 1], scroll=[-3, 0], inner=1.2, taper=[1.25, .42], soft=.4, gain=[[0, .85], [r4(fly), .85], [end, 0]]), trace=r4(.30*life), glow=.25, **on),
                 line(f"chase_core_{i}", pal[2:], [Z, [0, 0, 1]], .036*w, end, dict(map="streak", inner=1.6, core_width=.5, core_gain=1.3, taper=[1.4, .3], gain=[[0, 1.8], [r4(fly), 1.8], [end, 0]]), trace=r4(.24*life), **on)]
        last = max(last, t+fly)
    hits = dict(origin=[r4(v) for v in far], start=r4(fly), emit=r4(last-fly))
    return rows+[dot("chase_hit", D[1:], count, .62*s, .24*life, dict(map="flare", gain=1.5, size=[[0, .3], [.2, 1], [1, .2]], fade=[[0, 1], [.3, .9], [1, 0]]), shape=_ball(.12*s, 0, 0), vary=dict(width=[.7, 1.3]), **hits),
                 dot("chase_spark", D[1:], 9*count*n, .032*s**.6, .5*life, dict(map="glow", gain=1.9, size=[[0, 1], [1, .3]], fade=[[0, 1], [.6, 1], [1, 0]]), shape=_ball(.05*s, 1.2*s, 5.2*s), trail=8, drag=2.2, gravity=[0, 0, r4(-5*s)], vary=dict(width=[.4, 1.5]), **hits),
                 dot("chase_muzzle", D[1:], 1, .8*s, .5*life, dict(map="flare", gain=1.2, size=[[0, .2], [.2, 1], [1, .3]], fade=[[0, 1], [.7, .8], [1, 0]]))]


@recipe("追う弾", "緑", "扇に散った光の弾が、曲がりながら的へ集まる", "比例航法", "ホーミング", "追尾弾", "誘導弾", at=(0, 0, 1.2), hit=(.62, (3.4, 0, .1)))
def homing(c, s, n, life):
    return _swarm(c, s, 1, life, int(np.clip(round(9*n), 2, 18)))


@recipe("追う立体", "水色", "並んだ立体が扇に散り、向きを変えながら的へ突き刺さるように集まる。立体=長剣", "ファンネル", "飛ぶ剣", at=(0, 0, 1.3), hit=(.62, (3.4, 0, .1)))
def homing_solid(c, s, n, life):
    kind, long, tip, _ = _shape("長剣")
    m = dict(kind=kind, flash=r4(.25*life), appear="melt", appear_time=.08, vanish="none", rim=.6)
    m |= dict(aim="path", point=[0, 0, tip], spin=[.6, 1.1]) if long else dict(spin=[.8, 1.6])
    return _swarm(c, s, 1, life, int(np.clip(round(7*n), 2, 18)), dict(width=.62 if long else .28, model=m))


@recipe("跳ねる火花", "金", "床で何度も跳ね、そのたびに勢いが落ちる火花", "反発係数", "バウンド", "跳ね返り", at=(0, 0, .5))
def bouncing(c, s, n, life):
    hot = [[0, "#ffffff"], [.4, "#ffe2a8"], [1, "#b8502c"]]
    k = dict(gravity=[0, 0, r4(-9.8*s)], floor=.012, bounce=.5, friction=.14, tint=hot, emit=.05)
    m = lambda g: dict(map="glow", gain=g, size=[[0, 1], [.7, .85], [1, .3]], fade=[[0, 1], [.75, 1], [1, 0]])
    fan = lambda a, lo, hi: dict(type="cone", radius=r4(.03*s), angle=a, speed=[r4(lo*s), r4(hi*s)])
    return [dot("hop", deep(c)[1:], 90*n, .055*s**.6, 1.9*life, m(1.8), shape=fan(46, 2.6, 6.4), trail=12, vary=dict(width=[.5, 1.4], life=[.6, 1.1]), **k),
            dot("hop_big", deep(c)[2:], 16*n, .11*s**.6, 2.2*life, m(2.2), shape=fan(34, 3.4, 6.6), trail=18, vary=dict(width=[.7, 1.3], life=[.8, 1.1]), **k),
            dot("hop_dust", deep(c), 90*n, .022*s**.6, 1.1*life, m(2.), shape=fan(80, .8, 3.6), trail=4, **k),
            dot("hop_flash", deep(c)[1:], 1, .9*s, .2*life, dict(map="flare", gain=1.5, size=[[0, .4], [.25, 1], [1, .3]], fade=[[0, 1], [.4, .9], [1, 0]]))]


@recipe("もくもく", "橙", "丸い塊がくっつき合ってふくらみ、千切れて消えるアニメ調の爆煙", "メタボール", "爆煙", "アニメの爆発", "もくもくの煙", "もくもくした煙", "もくもくの爆発", at=(0, 0, .7), hit=(.12, (0, 0, 0)))
def billow(c, s, n, life):
    T, hot = 1.5*life, ramp(c)
    cloud = [hot[3], hot[2], hot[1], "#e9b9b0", "#cbb7d6", "#b3a9cf"]
    ball = lambda name, count, w, lo, hi, t, seed, r: dict(
        dot(name, cloud, count, w*s, T-t, None, shape=dict(type="sphere", radius=r4(r*s), shell=.7, speed=[r4(lo*s/life), r4(hi*s/life)]), start=r4(t), drag=r4(4.6/life), gravity=[0, 0, r4(.45*s)], floor=r4(-.35*s), seed=seed,
            vary=dict(width=[.55, 1.25], life=[.62, 1.]), glow=0), model=dict(kind="blob", merge=.85, grow=.24, shrink=.5, detail=44, ink=1.1, rim=.2))
    rows = [ball("billow", min(46, round(28*n)), .40, 2.2, 6.6, .03*life, 5, .16), ball("billow_bit", min(30, round(14*n)), .17, 6., 11., .05*life, 9, .1)]
    for q in rows:
        q.pop("material", None)
    return rows+[dot("billow_flash", deep(c)[1:], 1, 1.9*s, .16*life, dict(map="glow", gain=1.7, size=[[0, .5], [.3, 1], [1, .8]], fade=[[0, 1], [.5, .9], [1, 0]])),
                 dot("billow_ray", deep(c)[1:], 20*n, .15*s, .3*life, dict(map="needle", align=1, aspect=8, gain=1.6, size=[[0, .3], [.3, 1], [1, .5]], fade=[[0, 1], [.5, .9], [1, 0]]), shape=_ball(.3*s, 5*s/life, 11*s/life), drag=6., vary=dict(width=[.5, 1.4])),
                 dot("billow_spark", deep(c)[1:], 46*n, .04*s**.6, .8*life, dict(map="glow", gain=1.9, size=[[0, 1], [1, .3]], fade=[[0, 1], [.7, 1], [1, 0]]), shape=_ball(.2*s, 2.5*s, 7*s), trail=8, gravity=[0, 0, r4(-7*s)], drag=1., floor=r4(-.68*s), bounce=.45, vary=dict(width=[.4, 1.4]))]


@recipe("体から炎", "橙", "体の輪郭から炎が揺らぎながら立ちのぼる。人物へ付けて使う", "カールノイズ", "炎のオーラ", "闘気", hit=(.3, None))
def burning(c, s, n, life):
    T, D = 2.6*life, deep(c)
    curl = lambda p: dict(power=p, span=r4(.34*s), rate=1.1)
    up = lambda v: [0, 0, r4(v*s)]
    lick = dict(map="flame", align=1, pivot=-.35, detail="cloud", mix=.34, warp=.16, size=[[0, .35], [.3, 1], [1, .4]], wear=[[0, -.05], [.4, .14], [1, 1.]], soft=.3, aspect=1.8)
    body = dict(name="burn_rim", type="body", start=0, life=r4(T), origin=Z, colors=D, light=dict(power=.5, range=2.), where=dict(hair=1., cloth=.8, wing=.7, skin=.4, trim=.6),
                outline=dict(amount=[[0, 0], [.12, 1], [.8, .9], [1, 0]], power=2.6, gain=1.5))
    return [body,
            _on(dot("burn", D, 300*n, .20*s, .7*life, lick | dict(gain=.7), shape=_ball(.02*s, .02*s, .2*s), velocity=up(.7), gravity=up(1.7), drag=.6, turbulence=curl(3.4), emit=r4(T-.65*life), vary=dict(width=[.5, 1.5], life=[.6, 1.1]))),
            _on(dot("burn_spark", D[2:], 130*n, .016*s, 1.1*life, dict(map="glow", gain=2.3, size=[[0, 1], [1, .3]], fade=[[0, 0], [.1, 1], [.7, 1], [1, 0]]), shape=_ball(.02*s, .05*s, .5*s), velocity=up(.6), gravity=up(1.1), drag=.7, turbulence=curl(5.), trail=5, emit=r4(T-1.1*life), vary=dict(width=[.5, 1.6])))]
