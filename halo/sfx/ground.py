# Copyright (c) 2026 Lida
"""足音。足が床を押す力の移り変わり（かかと → 足裏 → つま先の蹴り）を作り、床の材質ごとの鳴り方へ渡す。

固い床　かかとの当たり（ヘルツ接触の短い力）で、靴底・床板・床の奥が鳴る。足裏が転がる間は、砂粒を噛む細かい音
粒の床　押される力が増えるほど粒が動き、1つずつぶつかる・こすれる・つぶれる。粒の大きさと固さで高さが決まる
"""
import numpy as np
from .common import SR, put, rings, rng, shaped, silence
from .shoe import SHOES, derive

# 固い床：床の鳴り Hz・減り・強さ、固さ（当たる時間に掛ける）、砂粒の量
SOLID = {"石": dict(hz=(118, 205), rate=(70, 95), gain=(.07, .08), soft=1., grit=1.),
         "タイル": dict(hz=(240, 1320, 2650), rate=(60, 150, 230), gain=(.13, .24, .16), soft=.8, grit=.35),
         "木の床": dict(hz=(92, 148, 236, 372, 610), rate=(42, 48, 58, 78, 110), gain=(.26, .34, .38, .30, .2), soft=1.7, grit=.3),
         "鉄板": dict(hz=(176, 341, 612, 1080, 1890, 3120), rate=(7, 9, 12, 17, 25, 38), gain=(.6, .7, .6, .45, .32, .2), soft=.75, grit=.5),
         }
# 粒の床：1歩で動く粒の数、粒の高さ Hz（中央・広がり）、1粒の長さ ミリ秒、低いつぶれる音、しゃりっとした面の音、沈み（鈍さ）
GRAINS = {"土": dict(count=170, hz=(1500, .55), ms=2.2, crush=.55, brush=.25, soft=4.),
          "草": dict(count=240, hz=(3600, .50), ms=1.6, crush=.35, brush=1.1, soft=6.),
          "砂": dict(count=900, hz=(4300, .45), ms=.8, crush=.5, brush=1.0, soft=7.),
          "砂利": dict(count=260, hz=(2700, .50), ms=3.4, crush=.8, brush=.2, soft=3.),
          "雪": dict(count=620, hz=(1250, .60), ms=3.0, crush=1.3, brush=.55, soft=8.),
          "落ち葉": dict(count=330, hz=(3300, .70), ms=2.6, crush=.35, brush=.9, soft=6.)}
ALIAS = {"grass": "草", "dirt": "土", "stone": "石", "sand": "砂", "snow": "雪"}
FLOORS = tuple(dict.fromkeys([*SOLID, *GRAINS]))


def tick(r, hz):
    """粒が1つぶつかる音。圧力が1回押して戻るだけで、音程は残らない。
    （減っていく正弦波で作ると、水の中の泡と同じ形になり、水音に聞こえる）"""
    w = 1/hz*r.uniform(.8, 1.3)
    n = max(6, int(w*2.2*SR))
    t = np.linspace(-1.6, 2.6, n)
    x = np.where(t < 0, np.exp(-(t/.45)**2), np.exp(-(t/.62)**2))
    x = x-np.exp(-((t-1.05)/.62)**2)*r.uniform(.5, .95)
    x *= 1+.55*r.standard_normal(n)*np.exp(-t*t)                        # 面のざらつき
    x -= np.hanning(n)*x.sum()/np.hanning(n).sum()                      # 押した分だけ戻る。低い「ボフッ」を残さない
    return x*r.choice((-1., 1.))


def press(q, n):
    """床を押す力（体重に対する割合）と、当たりの時刻・強さ [(秒, 割合, 場所)]。歩きは2つ山、走りは1つ山"""
    t = np.arange(n)/SR
    T, run = q["contact"], q["run"]
    u = np.clip(t/T, 0, 1)
    walk = 1.10*np.exp(-((u-.17)/.10)**2)+.95*np.exp(-((u-.76)/.13)**2)+.62*np.exp(-((u-.46)/.24)**2)
    fast = 2.3*np.sin(np.pi*u)**1.3
    F = ((1-run)*walk+run*fast)*np.minimum(1, u/.04)*np.minimum(1, (1-u)/.05)
    heel = 1-.55*run                                                   # 走るほど、かかとより足裏の全体で着く
    ball = T*(.21-.10*run)
    return F, [(0., heel, "かかと"), (ball, (.36+.5*run), "足裏")]


def footstep(q):
    r = rng(q["seed"], 51)
    sec = q["seconds"]
    out = silence(sec)
    n = len(out)
    floor, shoe = ALIAS.get(q["floor"], q["floor"]), derive(q["shoe"])
    F, hits = press(q, n)
    t = np.arange(n)/SR
    kg, v = q["mass"]/60, q["speed"]
    hard, loose = SOLID.get(floor), GRAINS.get(floor)
    soft = (hard or loose)["soft"]
    side = r.normal(0, .05)
    top = 0.
    for at, share, where in hits:
        share *= r.lognormal(0, .10)
        level = share*v*kg**.5*(1 if where == "かかと" else shoe["slap"])
        touch = shoe["touch"]["heel" if where == "かかと" and q["run"] < .7 else "ball"]*soft*(1.2/max(v, .2))**.2        # 速いほど短く固い当たり
        touch = float(np.clip(touch, .00012, .030))
        top = max(top, 1/touch)
        cut = lambda f: 1/(1+(1.7*np.asarray(f)*touch)**2)
        m = max(8, int(touch*1.8*SR))                                  # 足が止まる瞬間の押し出し
        w = np.sin(2*np.pi*np.arange(m)/m)*np.hanning(m)
        put(out, w, at, side, .55*level*min(1., .0018/touch)**.5)
        f = shoe["hz"]*np.exp(r.normal(0, .06, len(shoe["hz"])))
        put(out, rings(f, shoe["rate"]*(1+.25*(soft-1)), shoe["gain"]*cut(f), .06, r.uniform(0, .6, len(f))), at, side, 1.9*level)
        # かかとの角の「カッ」。固い床と固い靴ほど強い
        k = int(.010*SR)
        click = shaped(r, k, lambda h: (h/1500)**2/(1+(h/1500)**2)/(1+(1.1*h*touch)**4))*np.exp(-np.arange(k)/SR/(.0012+.6*touch))
        put(out, click*np.minimum(1, np.arange(k)/12), at, side, (.35+1.1*shoe["hard"])*level/soft**.7)
        if hard:
            f = np.array(hard["hz"])*np.exp(r.normal(0, .04, len(hard["hz"])))
            put(out, rings(f, np.array(hard["rate"]), np.array(hard["gain"])*cut(f), .55, r.uniform(0, .6, len(f))), at, side*.5, 1.5*level)
        body = np.array([58., 86.])*np.exp(r.normal(0, .05, 2))          # 体重が乗る、体と床の奥の低い音
        put(out, rings(body, [46, 60], [1, .7], .13)*np.minimum(1, np.arange(int(.13*SR))/90), at, 0, (.20*(1-.65*shoe["hard"]) if hard else .34)*level*kg**.5)
    slip = v*.10+q["slide"]
    if hard and hard["grit"]:
        # 靴底と床の間の砂粒。数が少ないので、連続した雑音でなく、まばらな粒の音になる
        count = r.poisson(260*hard["grit"]*shoe["bite"]*(.4+slip)*kg)
        p = np.maximum(F, 0)*(.05+np.abs(np.gradient(F))*SR*.05)     # 力が大きく動くときに噛む
        for a in _times(r, p, count):
            f = r.uniform(1800, 8500)
            put(out, tick(r, f), a, side+r.normal(0, .1), .032*r.lognormal(0, .8)*v**.5)
    if loose:
        lo, wide = loose["hz"]
        # 押す力が増える間によく動く。蹴り出しでも、もう一度動く
        rise = np.maximum(np.gradient(F), 0)*SR
        p = (rise/max(rise.max(), 1e-9))**1.2+.05*F/max(F.max(), 1e-9)+.26*np.exp(-((t-q["contact"]*.88)/(q["contact"]*.09))**2)*(.5+slip)
        count = int(loose["count"]*(.55+.45*kg)*(.6+.4*v)*(1+.6*q["slide"]))
        for a in _times(r, p, count):
            f = min(15000, lo*np.exp(r.normal(0, wide)))
            ms = loose["ms"]*(lo/f)**.4/1000
            size = (lo/f)**.7                                           # 低く鳴る粒は大きく、強く鳴る
            pan = np.clip(side+r.normal(0, .16), -.8, .8)
            for k in range(1+r.poisson(.7)):                            # 隣の粒へ続けて当たる
                put(out, tick(r, f*r.uniform(.8, 1.3)), a+k*r.exponential(ms), pan, .62**k*.24*size*r.lognormal(0, .75)*v**.5*(300/loose["count"])**.35)
        env = np.maximum(F, 0)/max(F.max(), 1e-9)
        move = np.convolve(rise/max(rise.max(), 1e-9), np.hanning(960)/480, "same")
        crush = shaped(r, n, lambda h: (h/120)**2/(1+(h/120)**2)/(1+(h/620)**3))
        if floor == "雪":                                                # 固まるときの、きしむ途切れ途切れの音
            crush = crush*(.35+1.1*np.maximum(0, np.sin(2*np.pi*np.cumsum(150+90*env+18*shaped(r, n, lambda h: 1/(1+(h/30)**4)))/SR))**3)
        brush = shaped(r, n, lambda h: 1/(1+(1500/h)**4)/(1+(h/7500)**3))
        out += (v**.5*kg**.5*(.30*loose["crush"]*crush*(move+.05*env)+.13*loose["brush"]*brush*(move+.06*env)))[:, None]
    if q["slide"] > 0:                                                  # 踏み込んで足が滑る「ザッ」
        T = np.clip(q["slide"]/max(v, .5), .05, .35)
        e = np.minimum(1, t/.006)*np.exp(-t/(T*.5))
        lo = 900 if hard else 600
        rub = shaped(r, n, lambda h: 1/(1+(lo/h)**3)/(1+(h/5200)**3))
        chop = 1+.6*shaped(r, n, lambda h: 1/(1+(h/70)**4))
        out += (.95*min(1.8, v**.5)*min(1., q["slide"]/.12)*shoe["bite"]*e*rub*chop)[:, None]
    return dict(x=out*2.4, mark=0., floor=floor, contact_hz=float(top), shoe_hz=[round(float(h)) for h in shoe["hz"]])


def _times(r, density, count):
    """密度に沿って、粒の動く時刻を選ぶ"""
    c = np.cumsum(np.maximum(density, 0))
    if count < 1 or c[-1] <= 0:
        return np.zeros(0)
    return np.sort(np.interp(r.random(count)*c[-1], c, np.arange(len(c))/SR))
