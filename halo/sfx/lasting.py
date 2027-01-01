# Copyright (c) 2026 Lida
"""鳴り続ける音。雨・漂う物（雪・煙・霧・葉）と、こすれて鳴り続ける物（撫でて鳴る結晶・きしみ）。

摩擦は、くっつく⇄すべるを1刻みずつ解く。解き方と材料の値は、魔法のバイオリン（弓と弦の松脂の摩擦）と
魔法のオルゴール（固有振動の和、内部の損失・熱弾性・放射による減り）で確かめた物を使う。
"""
import math
import numpy as np
from .common import C, RHO, SR, put, rng, shaped


def edges(n, loop, up=.3, down=.6):
    """出だしと終わり。loop の輪は、つなぐ側（halo.sfx.endless）で重ねるので平らのまま"""
    if loop:
        return np.ones(n)
    t = np.arange(n)/SR
    T = n/SR
    return np.clip(t/min(up, T*.3), 0, 1)**.7*np.clip((T-t)/min(down, T*.4), 0, 1)**1.2


def rain(q):
    """雨。粒の大きさの分布（マーシャル・パルマー）から、粒ごとの落ちる速さ・当たる力を出す。
    水面では、小さい粒だけが泡を閉じ込めて高く鳴る"""
    r = rng(q["seed"], 61)
    sec, mm, on = q["seconds"], q["rain"], q["onto"]
    n = int(sec*SR)
    d = np.linspace(.5, 6, 120)
    fall = 9.65-10.3*np.exp(-.6*d)                                     # 落ちる速さ m/秒
    rate = 8000*np.exp(-4.1*mm**-.21*d)*fall*(d[1]-d[0])               # 1 m² に1秒で落ちる数
    whole = rate.sum()*q["area"]*sec
    count = int(min(whole, 700*sec))                                    # 近くの粒。残りは遠くの音としてまとめる
    D = r.choice(d, count, p=rate/rate.sum())*r.uniform(.95, 1.05, count)
    v = 9.65-10.3*np.exp(-.6*D)
    dist = np.sqrt(1.4+r.random(count)*min(q["area"], count/max(rate.sum()*sec, 1e-9))/np.pi)
    out = np.zeros((n, 2))
    for i in range(count):
        w = max(6, int(D[i]/1000/v[i]*(5 if on == "葉" else 3.2)*SR))   # 当たっている時間
        t = np.linspace(0, 1, w)
        hit = np.sin(np.pi*t)**2*np.cos(1.5*np.pi*t)+.22*r.standard_normal(w)*np.hanning(w)
        hit -= np.hanning(w)*hit.sum()/max(np.hanning(w).sum(), 1e-9)
        if on == "水" and .8 < D[i] < 1.9:
            s = np.arange(int(.006*SR))/SR
            tail = 1.1*np.sin(2*np.pi*min(15000., 3.26/(D[i]*.21e-3))*s)*np.exp(-900*s)
            tail[:min(w, len(s))] += hit[:len(s)]
            hit = tail
        put(out, hit, r.random()*sec, r.uniform(-.85, .85), .020*(D[i]/2)**2*(v[i]/6)**2/dist[i])
    lo, hi, k = {"地面": (900, 6500, 2.4), "水": (1800, 11000, 3), "葉": (1300, 5200, 3)}[on]
    for side in range(2):                                              # 遠くの無数の粒
        far = shaped(rng(q["seed"], 62, side), n, lambda f: 1/(1+(lo/f)**2)/(1+(f/hi)**k))
        out[:, side] += .010*(mm/20)**.55*far*(1+.12*shaped(rng(q["seed"], 63, side), n, lambda f: 1/(1+(f/2)**6)))
    return dict(x=out*edges(n, q["loop"])[:, None], mark=0., drops_per_m2=float(rate.sum()), mean_mm=float((d*rate).sum()/rate.sum()))


def drift(q):
    """漂う物。流れの速さと厚みが唸りの高さを、粒（葉・花びら・雪）の触れ合う回数がさらさらを決める。
    dull より上は吸われて消える（雪・霧）"""
    r = rng(q["seed"], 65)
    sec, v, L = q["seconds"], q["speed"], q["size"]
    n = int(sec*SR)
    wave = np.exp(.38*shaped(r, n, lambda f: 1/(1+(f/.7)**4)))
    peak = float(np.clip(.9*v/L, 25, 900))                             # 渦の回る回数
    out = np.zeros((n, 2))
    for k in range(2):
        s = shaped(rng(q["seed"], 66, k), n, lambda f: (f/peak)**1.5/(1+(f/peak)**2)**1.6/(1+(f/q["dull"])**3))
        out[:, k] = .0105*(v/4)**1.6*L**.4*s*wave
    for _ in range(int(q["touch"]*sec)):
        at = r.random()*sec
        w = max(8, int(q["grain_ms"]/1000*SR*r.lognormal(0, .4)))
        x = np.diff(np.convolve(r.standard_normal(w+12), np.hanning(13)[1:-1]/3, "same")[6:w+6], prepend=0)*np.hanning(w)**.8
        put(out, x, at, r.uniform(-.8, .8), .016*r.lognormal(0, .8)*(v/4)**.7*wave[int(at*SR)])
    return dict(x=out*edges(n, q["loop"], .5, .9)[:, None], mark=0. if q["loop"] else float(sec*.4), eddy_hz=peak)


# ヤング率 Pa、密度、内部の損失、熱膨張、体積あたりの比熱、温度の広がりやすさ。天晶は架空の結晶（オルゴールの櫛の設定）
RUBBED = {"天晶": (1.05e11, 2650, 1.2e-5, .6e-6, 1.9e6, .9e-6), "ガラス": (7e10, 2500, 1e-3, 8e-6, 2.1e6, .45e-6),
          "鋼": (2.06e11, 7850, 2e-4, 12e-6, 3.6e6, 1.2e-5), "真鍮": (1.05e11, 8500, 1e-3, 19e-6, 3.2e6, 3.4e-5),
          "木": (1.1e10, 620, 1.6e-2, 5e-6, 1e6, 1.5e-7)}
# 高さの並び（いちばん低い振動に対する倍率）
BODIES = {"器": (1, 2.32, 4.25, 6.63, 9.38), "棒": (1, 2.756, 5.404, 8.933), "板": (1, 1.62, 2.31, 3.4, 4.7, 6.3)}


def losses(material, thick, hz):
    """振動ごとの減り（1秒あたり）：内部の損失、熱弾性（薄い板の表と裏の温度差で失う分）、空気へ出る分"""
    E, rho, eta, alpha, cp, spread = RUBBED[material]
    hz = np.asarray(hz, float)
    w = 2*np.pi*hz
    tau = thick**2/(np.pi**2*spread)
    heat = E*alpha**2*293/cp*w*tau/(1+(w*tau)**2)
    edge = C**2/(1.8*thick*math.sqrt(E/rho))                            # これより高いと、板から空気へよく出る
    return .5*w*(eta+heat)+RHO*C/(rho*thick)*np.minimum(1, (hz/edge)**2)+.0019*np.sqrt(hz)/(rho*thick)


def friction(hz, rate, shape, mass, speed, press, still=.8, moving=.3, v0=.1, fine=2, going=0.):
    """こする速さ speed(t)・押す力 press(t) で、固有振動の和を動かす → 振動ごとの速さ (刻み, 振動)、摩擦の力、くっついている割合。
    くっつくのに要る力が 静止摩擦×押す力 より小さければくっつき、大きければすべる（すべる速さで弱まる摩擦との交点を解く）"""
    dt = 1/(SR*fine)
    w = 2*np.pi*np.asarray(hz)
    a = np.exp(-np.asarray(rate)*dt)
    co, si = (a*np.cos(w*dt)).tolist(), (a*np.sin(w*dt)).tolist()
    kick = (np.asarray(shape)*dt/mass).tolist()
    phi, m = list(map(float, shape)), len(w)
    U, V = [0.]*m, [going]+[0.]*(m-1)                                  # 位置×ω と速さ。going はすでに鳴っている強さ
    Y = sum(p*k for p, k in zip(phi, kick))
    out, force = np.zeros((len(speed), m)), np.zeros(len(speed))
    modes, stuck = range(m), 0
    for i, (vb, N) in enumerate(zip(speed.tolist(), press.tolist())):
        vc = 0.
        for j in modes:
            u = U[j]
            U[j] = co[j]*u+si[j]*V[j]
            V[j] = co[j]*V[j]-si[j]*u
            vc += phi[j]*V[j]
        gap = vc-vb
        F = -gap/Y
        if abs(F) <= still*N:
            stuck += 1
        else:
            s, D = (1., gap) if gap > 0 else (-1., -gap)
            b = Y*N*moving+v0-D
            c = Y*N*still*v0-D*v0
            e = b*b-4*c
            x = max(0., (-b+math.sqrt(e))/2) if e > 0 else 0.
            F = -s*N*(moving+(still-moving)/(1+x/v0))
        force[i] = F
        for j in modes:
            V[j] += kick[j]*F
            out[i, j] = V[j]
    return out, force, stuck/max(1, len(speed))


def lock(x, hz, sec, lead):
    """輪にしたとき波の山がそろうよう、高さをごくわずかに（千分の1以下）動かす"""
    lap, w, i = sec-.8, int(.6*SR), lead
    j = i+int(lap*SR)
    y = x[:, 0]
    turn = np.exp(-2j*np.pi*hz*np.arange(w)/SR)*np.hanning(w)
    a, b = (y[i:i+w]*turn).sum(), (y[j:j+w]*turn).sum()
    slip = np.angle(b/a) if abs(a) > 0 else 0.                          # 1周して戻ったときの、波のずれ。これを0にする
    t = np.arange(len(x))*(1-slip/(2*np.pi*hz*lap))
    return np.stack([np.interp(t, np.arange(len(x)), c) for c in x.T], 1)


def rub(q):
    """こすって鳴らす。軽く速くこすると澄んだ高さで鳴り続け、重くゆっくりだと、くっついてはすべる「ギギ…」になる"""
    chord = [1, 1.5, 2, 3, 4][:q["voices"]]                  # 何個かの器を、違う高さで同時に鳴らす
    if len(chord) > 1:
        got = [rub(dict(q, voices=0, pitch=q["pitch"]*c, mass=q["mass"]/c, seed=q["seed"]+97*i)) for i, c in enumerate(chord)]
        x = sum(g["x"][:, ::(-1)**i]*.8**i/max(1e-9, np.sqrt(np.mean(g["x"]**2))) for i, g in enumerate(got))
        return dict(got[0], x=x*np.sqrt(np.mean(got[0]["x"]**2))*.6)
    r = rng(q["seed"], 71)
    sec, fine = q["seconds"], 1 if q["voices"] == 0 else 2                # 重ねる器は、低い3つの振動だけを48 kHzで解く
    lead = int(SR*1.5) if q["loop"] else 0                               # 輪は、鳴り始めが落ち着いてからを使う
    n = int(sec*SR)+lead
    m = n*fine
    hz = q["pitch"]*np.array(BODIES[q["body"]])
    hz = hz[hz < 15000][:3 if q["voices"] == 0 else None]
    rate = losses(q["material"], q["thick"], hz)+q["damp"]
    shape = np.cos(np.arange(len(hz))*.9)*.9+.1
    def slow(per, amount):
        k = max(4, int(n/SR*per))
        return np.exp(amount*np.interp(np.arange(m), np.linspace(0, m, k), r.standard_normal(k)))
    u = np.arange(m)/m
    way = np.ones(m) if q["loop"] else np.interp(u, [0, .15, .5, .85, 1], [0, .8, 1, .7, 0])
    vb = q["speed"]*way*slow(3, .12)
    N = q["press"]*slow(60, q["rough"])
    v, F, stuck = friction(hz, rate, shape, q["mass"], vb, N, fine=fine, going=q["speed"] if q["loop"] else 0.)
    E, rho = RUBBED[q["material"]][:2]
    area = q["mass"]/(rho*q["thick"])
    ka = 2*np.pi*hz/C*math.sqrt(area)
    x = (v*(RHO*C*math.sqrt(area/(2*np.pi))*np.sqrt(ka**2/(1+ka**2)))).reshape(n, fine, -1).mean(1)
    if q["loop"]:
        x = lock(x, hz[0], sec, lead)
    pan = .45*np.linspace(-1, 1, len(hz)) if len(hz) > 1 else np.zeros(1)
    out = np.stack([x@np.sqrt(1-pan), x@np.sqrt(1+pan)], 1)
    # 急にすべる瞬間の力の変化も、軸や縁から直接出る（こすれの荒い成分）
    snap = np.diff(F.reshape(n, fine).mean(1), prepend=F[0])*SR/(4*np.pi*C)*.02
    out = (out+snap[:, None])[lead:]
    return dict(x=out*edges(len(out), q["loop"], .1, .3)[:, None], mark=0. if q["loop"] else float(sec*.4), stuck=round(stuck, 3), ring_seconds=round(float(6.9/rate[0]), 2))
