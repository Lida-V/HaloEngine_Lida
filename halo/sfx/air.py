# Copyright (c) 2026 Lida
"""空気・火・電気・水の音。風切り、突風、炎、雷と放電、爆発、水しぶき、集まる光。"""
import numpy as np
from scipy.signal import fftconvolve, lfilter
from .common import C, RHO, SR, put, rng, shaped, silence, warped

STROUHAL = .2


def shed(r, speed, thick, span, dist, pan, tone, wide=1.):
    """速さ speed(t) で動く、厚み thick の区間の音。後ろに渦が並んではがれ、その回数が高さになる。
    高さ＝0.2×速さ÷厚み。音圧は速さの3乗（渦が押す力の変化から出る、双極子の音）"""
    n = len(speed)
    f = np.clip(STROUHAL*speed/thick, 1, SR*.45)
    x = warped_(r, f, tone)
    p = STROUHAL*RHO*speed**3*span*.5/(4*dist*C)
    y = p*x
    hiss = shaped(r, n, lambda h: 1/(1+(900/h)**2)/(1+(h/7000)**2))
    y = y+.16*wide*p*hiss*np.minimum(1, speed/25)
    g = np.stack([np.sqrt(1-pan), np.sqrt(1+pan)], 1)
    return y[:, None]*g


def warped_(r, f, q):
    return warped(r, np.cumsum(f)/SR, q)


def against(form, c, move, axis, flat, q):
    """武器の c の所の断面が、空気に当たる形 → (渦の幅 m, 音程のはっきりさ, 大きさ)。
    刃が立っていれば厚み、寝ていれば幅が当たる。渦の幅が広いほど低く、渦が長くそろうので大きい。薄く流れる形は渦が弱い"""
    wide, thick = (float(np.interp(c, form["at"], form[k])) for k in ("wide", "thick"))
    go = move-(move*axis).sum(1, keepdims=True)*axis
    go /= np.maximum(np.linalg.norm(go, axis=1), 1e-6)[:, None]
    lay = np.abs((go*flat).sum(1)) if flat is not None else np.full(len(go), np.sin(np.radians(q["lean"])))
    lay = np.convolve(np.pad(lay, 240, "edge"), np.ones(481)/481, "valid")
    up = np.sqrt(np.maximum(0, 1-lay**2))
    face, chord = thick*up+wide*lay, wide*up+thick*lay
    blunt = np.clip(.4+.75*face/np.maximum(chord, 1e-6), 0, 1)         # 丸い棒なら1、薄い刃なら0.5ほど
    face = face*q["swell"]
    return face, q["tone"]*(.55+.6*float(blunt.mean())), (blunt*np.clip(np.sqrt(face/q["swell"]/.006), .5, 3))[:, None]


def swing(q):
    """武器を振る。path（時刻・根元・先の位置）があればその動きを、無ければ弧の角度と秒数から速さを作る"""
    r = rng(q["seed"], 21)
    if q.get("path"):
        P = q["path"]
        t = np.asarray(P["t"], float)
        a, b, ear = np.asarray(P["root"], float), np.asarray(P["tip"], float), np.asarray(P["ear"], float)
        n = int(np.ceil((t[-1]-t[0])*SR))
        s = t[0]+np.arange(n)/SR
        from scipy.interpolate import CubicSpline
        A, B = (CubicSpline(t, v)(s) for v in (a, b))
        right = np.asarray(P.get("right", [1, 0, 0]), float)
    else:
        T, n = q["duration"], int((q["duration"]*1.25)*SR)
        s = np.arange(n)/SR
        u = np.clip(s/T, 0, 1)
        u = u**1.7/(u**1.7+(1-u)**1.25+1e-12)                          # ため → 抜き。山は中ほどより後ろ
        th = np.radians(q["arc"])*(u-.5)
        way = np.stack([np.sin(th), np.cos(th), .12*np.sin(th*2)], 1)
        A, B = way*q["reach"], way*(q["reach"]+q["length"])
        ear, right = np.array([0, 2.6, .3]), np.array([1., 0, 0])
    k = q["pieces"]
    form, flat = q.get("blade"), None
    if form:
        axis = (B-A)/np.maximum(np.linalg.norm(B-A, axis=1), 1e-9)[:, None]
        if q.get("path") and q["path"].get("flat") is not None:
            flat = np.stack([np.interp(s, t, v) for v in np.asarray(q["path"]["flat"], float).T], 1)
    out = np.zeros((n, 2))
    top, high = 0., 0.
    for i in range(k):
        c = (i+.5)/k
        X = A+(B-A)*c
        v = np.linalg.norm(np.gradient(X, 1/SR, axis=0), axis=1)
        d = X-ear
        dist = np.linalg.norm(d, axis=1)
        pan = np.clip(d@right/np.maximum(dist, .1), -.9, .9)
        dop = 1/(1+np.clip(np.gradient(dist, 1/SR)/C, -.4, .4))         # 近づくと高く、離れると低く
        thick, tone, more = q["thick"]*(1+.5*(1-c)), q["tone"], 1.
        if form:
            thick, tone, more = against(form, c, np.gradient(X, 1/SR, axis=0), axis, flat, q)
        out += shed(rng(q["seed"], 22, i), v*dop, thick, q["length"]/k*2, np.maximum(dist, .4), pan, tone)*more
        j = int(v.argmax())
        if v[j] > top:
            top = float(v[j])
            high = STROUHAL*top/(float(thick[j]) if form else q["thick"])
    e = np.convolve((out**2).sum(1), np.ones(480)/480, "same")
    return dict(x=np.r_[out, np.zeros((int(.05*SR), 2))], mark=float(e.argmax()/SR), top_speed=top, pitch=high)


def gust(q):
    """突風。大きな渦の速さの揺れを、近くの物の縁がいくつもの高さで鳴らす"""
    r = rng(q["seed"], 23)
    n = int(q["seconds"]*SR)
    t = np.arange(n)/SR
    u = t/q["seconds"]
    env = np.ones(n) if q["loop"] else np.sin(np.pi*np.clip(u, 0, 1)**.7)**1.6
    out = np.zeros((n, 2))
    for i, d in enumerate(np.geomspace(.012, .22, 7)*q["scale"]):
        lump = np.exp(.32*np.interp(t, np.linspace(0, q["seconds"], max(6, int(q["seconds"]*5))), r.standard_normal(max(6, int(q["seconds"]*5)))))
        v = q["speed"]*env*lump
        pan = .7*np.sin(q["whirl"]*2*np.pi*u+i)
        out += shed(rng(q["seed"], 24, i), v, d, .3+2*d, 1.6, pan, 2.2+.5*i % 2, 1.4)
    return dict(x=out, mark=0. if q["loop"] else float(q["seconds"]*.45), top_speed=float(q["speed"]))


def fire(q):
    """炎。燃える勢いのゆらぎが空気をふくらませる音（低い唸り）と、着火の「ボッ」、はぜる粒"""
    r = rng(q["seed"], 25)
    sec, D = q["seconds"], q["width"]
    n = int(sec*SR)
    t = np.arange(n)/SR
    rise = 1-np.exp(-t/q["ignite"]) if q["ignite"] > 0 else np.minimum(1, t/.02)
    env = np.ones(n) if q["loop"] else rise*np.clip((sec-t)/(sec*.45), 0, 1)**1.3
    puff = 1.5/np.sqrt(D)                                             # 炎が脈打つ回数 Hz（幅だけで決まる）
    beat = 1+.45*np.sin(2*np.pi*np.cumsum(puff*(1+.25*shaped(r, n, lambda f: 1/(1+(f/3)**4))))/SR)
    peak = 55/D**.45
    out = np.zeros((n, 2))
    power = 1100e3*np.pi*(D/2)**2*q["fierce"]                         # 燃える面から出る熱 W
    level = .0019*np.sqrt(power)
    core = shaped(r, n, lambda f: (f/peak)**2/(1+(f/peak)**2)/(1+(f/(peak*3.2))**2.6))
    flutter = shaped(r, n, lambda f: 1/(1+(9/f)**2)/(1+(f/28)**4))
    for k in range(2):                                                # 左右で少し違う乱れにして広がりを出す
        side = shaped(rng(q["seed"], 26, k), n, lambda f: (f/peak)**2/(1+(f/peak)**2)/(1+(f/(peak*4))**2.3))
        rush = shaped(rng(q["seed"], 27, k), n, lambda f: 1/(1+(700/f)**2)/(1+(f/3800)**2.5))
        out[:, k] = level*env*beat*(.8*core+.6*side+.30*rush*env)*(1+.38*flutter)
    if q["ignite"] > 0:                                               # 着火。体積の増え方の2階の変化が音圧
        w = q["ignite"]*.55
        k = np.minimum(t/w, 6)
        bump = (k*(2-k)*np.exp(-k)+.25*k*np.exp(-2*k))*np.minimum(1, t/.003)
        out += (level*7.5*bump*(1+.35*core))[:, None]
    for _ in range(r.poisson(q["crackle"]*22*sec)):
        a = min(6., r.pareto(1.5)+.2)
        at = r.random()*sec
        f = r.uniform(900, 5200)
        x = np.exp(-np.arange(500)/SR*r.uniform(500, 1500))*np.sin(2*np.pi*f*np.arange(500)/SR)
        x[:24] += np.hanning(24)*1.6
        put(out, x, at, r.uniform(-.6, .6), level*1.6*a*np.interp(at, t, env))
    return dict(x=out, mark=float(q["ignite"]*.35), puff_hz=float(puff), watts=float(power))


def n_wave(ms):
    """電気の通り道が急に熱くなって出る衝撃波。圧力が立ち、まっすぐ下がり、戻る"""
    m = max(6, int(ms/1000*SR))
    return np.r_[np.linspace(1, -1, m), np.linspace(-1, 0, max(3, m//5))]


def thunder(q):
    """雷と放電。折れ曲がった通り道の、すべての場所から同時に衝撃波が出て、近い所から順に届く。
    path（点の列）があればその形、無ければ高さと曲がり具合から作る。repeat は撃ち直しの回数"""
    r = rng(q["seed"], 28)
    sec = q["seconds"]
    out = silence(sec)
    n = len(out)
    gaps = np.r_[0, np.cumsum(r.exponential(q["gap"], max(0, q["repeat"]-1)))]
    for k, t0 in enumerate(gaps):
        if q.get("path") is not None:
            base = np.asarray(q["path"], float)
            u = np.linspace(0, len(base)-1, 260)
            P = np.stack([np.interp(u, np.arange(len(base)), base[:, i]) for i in range(3)], 1)
            P += np.cumsum(r.normal(0, q["length"]*.0035, P.shape), 0)*np.sin(np.pi*np.linspace(0, 1, len(P)))[:, None]
        else:
            m = 420
            z = np.linspace(0, q["length"], m)
            walk = sum(np.interp(np.linspace(0, j, m), np.arange(j+1), r.normal(0, q["length"]*.55/j**.8, j+1)) for j in (3, 9, 27, 81))
            deep = sum(np.interp(np.linspace(0, j, m), np.arange(j+1), r.normal(0, q["length"]*.55/j**.8, j+1)) for j in (3, 9, 27, 81))
            P = np.stack([walk-walk[0], deep-deep[0], z], 1)
        ear = np.array([0, -q["distance"], min(1.5, q["length"]*.5)])
        d = np.linalg.norm(P-ear, axis=1)
        seg = np.linalg.norm(np.diff(P, axis=0, append=P[-1:]), axis=1)
        way = np.gradient(P, axis=0)
        way /= np.maximum(np.linalg.norm(way, axis=1), 1e-9)[:, None]
        across = 1-.75*np.abs(((P-ear)/d[:, None]*way).sum(1))          # 通り道の横向きに強く出る
        at = (d-d.min())/C+t0
        amp = q["power"]*(.75**k)*np.sqrt(seg/seg.max())*across/np.maximum(d/max(1., d.min()), .3)*np.exp(r.normal(0, .35, len(d)))
        side = np.clip((P-ear)[:, 0]/d, -.9, .9)
        i = (at*SR).astype(int)
        ok = i < n
        for c, g in enumerate((np.sqrt(1-side), np.sqrt(1+side))):
            np.add.at(out[:, c], i[ok], (amp*g)[ok])
    wave = n_wave(q["pulse"])
    # 遠いほど高い音が空気に吸われる。届くのが遅い分ほど遠い
    far = np.clip(9000/(1+(d.min()/90)), 260, 20000)
    a = np.exp(-2*np.pi*far/SR)
    m = (np.clip(np.linspace(0, 1, n)*sec*C/(d.min()+q["length"]*.5+1), 0, 1)*min(1., d.min()/60))[:, None]
    out = np.stack([fftconvolve(out[:, c], wave)[:n] for c in range(2)], 1)
    out = lfilter([1-a], [1, -a], out, axis=0)
    out = out*(1-m)+lfilter([1-.985], [1, -.985], out, axis=0)*m*1.6
    return dict(x=out, mark=0., strokes=len(gaps), first=float(np.min(d)/C))


def blast(q):
    """爆発。火薬の重さと距離から、衝撃波の高さと長さを決める（フリードランダーの波）。床の跳ね返り、火の玉の唸りを足す"""
    r = rng(q["seed"], 29)
    sec = q["seconds"]
    n = int(sec*SR)
    t = np.arange(n)/SR
    W, R = q["tnt"], max(q["distance"], 1.2)
    z = R/W**(1/3)
    top = 101325*808*(1+(z/4.5)**2)/np.sqrt((1+(z/.048)**2)*(1+(z/.32)**2)*(1+(z/1.35)**2))
    last = W**(1/3)*.980*(1+(z/.54)**10)/((1+(z/.02)**3)*(1+(z/.74)**6)*np.sqrt(1+(z/6.9)**2))
    x = top*(1-t/last)*np.exp(-1.3*t/last)
    out = np.zeros((n, 2))
    grit = 1+.25*shaped(r, n, lambda f: 1/(1+(f/3000)**2))
    x = x*grit
    late = int((np.hypot(R, 2*q["height"])-R)/C*SR)+int(.0004*SR)
    y = x.copy()
    y[late:] += .72*x[:n-late]
    size = 2.3*W**(1/3)                                               # 火の玉の直径 m
    peak = 26/size**.5
    env = np.minimum(1, t/.012)*np.exp(-t/(.24+.30*size))
    for k in range(2):
        roar = shaped(rng(q["seed"], 30, k), n, lambda f: (f/peak)**2/(1+(f/peak)**2)/(1+(f/(peak*5))**2))
        sand = shaped(rng(q["seed"], 31, k), n, lambda f: 1/(1+(400/f)**2)/(1+(f/5000)**2))
        out[:, k] = y+top*.10*env*(roar+.20*sand*np.exp(-t/.25))
    return dict(x=out, mark=0., over_pa=float(top), positive_ms=float(last*1e3))


def splash(q):
    """水しぶき。水面をたたく音と、水に閉じ込められた泡の響き。泡の高さは半径だけで決まる（3.26÷半径 m）"""
    r = rng(q["seed"], 32)
    sec = q["seconds"]
    out = silence(sec)
    want = 500*q["litres"]**.6
    n = int(np.clip(want, 40, 2600))
    more = np.sqrt(want/n)                                              # 数を抑えた分は、1つを強くして合わせる
    a = np.clip(.00035*(1-r.random(n))**(-1/1.7), .0004, .0065*q["litres"]**.2)     # 小さい泡ほど多い
    fall = .10+.35*q["speed"]/5
    at = np.where(r.random(n) < .45, r.gamma(1.6, .035, n), fall+r.gamma(3, .11, n))
    f = 3.26/a
    for i in range(n):
        if at[i] >= sec:
            continue
        rate = np.pi*f[i]*(.014+1.1e-5*f[i])*2
        m = min(int(6/rate*SR), int(.25*SR))+8
        t = np.arange(m)/SR
        up = 1+.10*rate*t*r.random()                                    # 水面へ近づくと少し高くなる
        x = np.sin(2*np.pi*f[i]*t*up)*np.exp(-rate*t)*np.minimum(1, t*f[i])
        put(out, x, at[i], r.uniform(-.7, .7), .067*q["speed"]*more*a[i]/.004*r.lognormal(0, .6))
    m = int(.18*SR)
    t = np.arange(m)/SR
    slap = shaped(r, m, lambda h: 1/(1+(160/h)**2)/(1+(h/2600)**2))*np.exp(-t/.022)*np.minimum(1, t/.0012)
    put(out, slap, 0, 0, .10*q["speed"]**2*q["litres"]**.4)
    m = int((sec-.02)*SR)
    t = np.arange(m)/SR
    spray = shaped(r, m, lambda h: 1/(1+(1800/h)**2)/(1+(h/9000)**2))
    put(out, spray*(np.exp(-t/.09)+.5*np.exp(-((t-fall-.15)/.16)**2)), 0, 0, .012*q["speed"]**1.5*q["litres"]**.4)
    return dict(x=out, mark=0., bubbles=n)


def swarm(q):
    """集まる（または広がる）光の粒。中心へ巻き込まれる粒は、回る半径が縮むほど速く回る（角運動量が変わらない）。
    その回る速さを高さとして鳴らすので、溜めの音が自然にせり上がる"""
    r = rng(q["seed"], 33)
    sec = q["seconds"]
    n = int(sec*SR)
    t = np.arange(n)/SR
    u = t/q["gather"]
    out = np.zeros((n, 2))
    scale = np.array([0, 2, 4, 7, 9, 12, 14, 16, 19, 21, 24])
    for i in range(q["grains"]):
        start = r.random()*.55
        k = np.clip((u-start)/(1-start), 0, 1)
        radius = (1-k)**.8*(1-q["core"])+q["core"]
        note = q["pitch"]*2**(scale[r.integers(len(scale))]/12)*np.exp(r.normal(0, .004))
        turns = (radius**-q["pull"])                                   # 半径が縮むと速く回る
        turns /= q["core"]**-q["pull"]
        f = note*(.35+.65*turns)
        ph = 2*np.pi*np.cumsum(f)/SR
        spin = 2*np.pi*np.cumsum(1.2+7*turns)/SR+r.uniform(0, 6)
        env = np.sin(np.pi*np.clip(k, 0, 1)*.5)**1.5*np.where(u <= 1, 1, np.exp(-(t-q["gather"])/q["release"]))
        env = env*(.55+.45*np.sin(spin))
        x = (np.sin(ph)+.28*np.sin(2.003*ph)+.10*np.sin(4.01*ph))*env/(1+note/2500)
        pan = np.clip(radius*np.cos(spin), -.9, .9)
        out += x[:, None]*np.stack([np.sqrt(1-pan), np.sqrt(1+pan)], 1)
    f = np.clip(300+4200*np.clip(u, 0, 1)**2.2, 20, None)
    wind = warped_(r, f, 2.2)*np.clip(u, 0, 1)**2*np.where(u <= 1, 1, np.exp(-(t-q["gather"])/.05))
    out = .06*out/np.sqrt(q["grains"])+.05*wind[:, None]
    return dict(x=out*q["power"]*8, mark=float(q["gather"]), grains=q["grains"])
