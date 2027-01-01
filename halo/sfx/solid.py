# Copyright (c) 2026 Lida
"""固い物の音。刃の打ち合い・体への打撃・割れて散る破片を、接触と振動の計算から作る。"""
import numpy as np
from scipy.signal import lfilter
from .common import C, MATERIALS, RHO, SR, put, rings, rng, shaped, silence

FINE = 4*SR              # 接触の計算の刻み


def bar(material, length, width, thick, at, hold=1.):
    """両端の自由な細い板の振動 → 高さ Hz・減り・接触点の振れ・音の出やすさ、重さ kg。
    曲げ（オイラー梁の厳密解）、幅の向きの曲げ、ねじれを持つ"""
    E, rho, eta, _ = MATERIALS[material]
    mass, c = rho*length*width*thick, np.sqrt(E/rho)
    hz, shape, face = [], [], []
    for h, side in ((thick, 1.), (width, .25)):
        for n in range(1, 60):
            lam = (4.730041, 7.853205, 10.995608)[n-1] if n < 4 else (n+.5)*np.pi
            f = lam**2/(2*np.pi*length**2)*c*h/np.sqrt(12)
            if f > 19000 or 6*h*(n+1) > 2*length and side < 1:
                break
            y, s = lam*at, np.exp(-lam)
            d = (1-s*s)/2-s*np.sin(lam)                                # sinh−sin を e^λ で割った物
            low = (-s-np.sin(lam)+np.cos(lam))/d                       # (1−σ)e^λ
            sg = 1-low*s
            hz.append(f)
            shape.append(np.cos(y)-sg*np.sin(y)+np.exp(-y)*(1+sg)/2+np.exp(y-lam)*low/2)
            face.append(side)
    for n in range(1, 60):
        f = n/(2*length)*c/np.sqrt(2.6)*2*thick/width
        if f > 19000:
            break
        hz.append(f)
        shape.append(.8*np.cos(n*np.pi*at))
        face.append(.5)
    hz, shape, face = map(np.array, (hz, shape, face))
    crit = C**2/(1.8*thick*c)
    ka = 2*np.pi*hz/C*width
    sigma = ka**2/(1+ka**2)/(1+(crit/hz)**2)
    rate = np.pi*hz*eta+RHO*C*sigma/(rho*thick)+hold*38/(1+(hz/500)**2)+1.2
    return dict(hz=hz, rate=rate, shape=shape, loud=RHO*C*np.sqrt(length*width*sigma/(2*np.pi))*face, mass=mass)


def contact(a, b, speed, stiff, push, seconds=.05, loss=.12):
    """2つの振動する物をぶつける。へこみの1.5乗の力（ヘルツ接触）を細かい刻みで解く → 接触の力 N。
    押し付ける力があると、細かく何度も当たる「びびり」が自然に出る"""
    dt, n = 1/FINE, int(seconds*FINE)
    w = 2*np.pi*np.r_[a["hz"], b["hz"]]
    turn = np.exp((1j*w-np.r_[a["rate"], b["rate"]])*dt)
    phi = np.r_[a["shape"], -b["shape"]]
    kick = phi/np.r_[np.full(len(a["hz"]), a["mass"]), np.full(len(b["hz"]), b["mass"])]*dt
    read = phi/w
    z = np.zeros(len(w), complex)
    heavy = 1/(1/(a["mass"]*.45+.25)+1/(b["mass"]*.45+.25))       # 手と腕の分を足した、体ごと動く重さ
    gap, v = 0., -float(speed)
    force = np.zeros(n)
    for i in range(n):
        z *= turn
        x = gap+z.imag@read
        F = 0.
        if x < 0:
            rate = v+z.real@phi
            F = stiff*(-x)**1.5*max(0., 1-loss*rate)
            z += kick*F
            v += F/heavy*dt
            force[i] = F
        v -= push/heavy*dt
        gap += v*dt
    return force


def radiate(body, force, seconds):
    """接触の力 → 離れた所の音圧。振動ごとに共振の計算を通す"""
    n = int(seconds*SR)
    f = np.zeros(n)
    k = force[:len(force)//4*4].reshape(-1, 4).mean(1)
    f[:len(k)] = k[:n]
    out = np.zeros(n)
    for hz, rate, s, loud in zip(body["hz"], body["rate"], body["shape"], body["loud"]):
        g = loud*s/body["mass"]/SR
        r, th = np.exp(-rate/SR), 2*np.pi*hz/SR
        out += lfilter([g, -g*r*np.cos(th)], [1, -2*r*np.cos(th), r*r], f)
    return out


def scrape(r, seconds, speed, grain, press):
    """刃を滑らせたときの力。面のざらつきを、進んだ距離で読む"""
    n = int(seconds*SR)
    t = np.arange(n)/SR
    v = speed*np.maximum(0, 1-t/seconds)**.6
    x = np.cumsum(v)/SR/grain
    rough = rng(int(r.integers(1 << 30))).standard_normal(int(x[-1])+4)
    y = np.interp(x, np.arange(len(rough)), rough)
    return press*y*(v/max(speed, 1e-6))*np.minimum(1, t/.004)


def struck(p, r, hold):
    """打ち合う物 → 振動。寸法で書いた角材か、3Dモデルから解いた形（form）"""
    if "form" not in p:
        return dict(bar(p["material"], p["length"], p["width"], p["thick"], np.clip(p["at"]+r.normal(0, .012), .03, .97), hold), material=p["material"])
    body, at = p["form"], p["at"]
    at = float(np.clip(at+r.normal(0, .012), 0, 1)) if np.ndim(at) == 0 else np.asarray(at, float)+r.normal(0, .004, 3)
    return dict(body.strike(at, p.get("way"), hold), material=body.material)


def inside(body, x):
    """器の中の空気の響きを足す。壁を通って出てくるこもった音"""
    y = x.copy()
    for hz, rate, g in body.get("air", ()):
        a, th = np.exp(-rate/SR), 2*np.pi*hz/SR
        y += lfilter([g*rate/SR, 0, -g*rate/SR], [1, -2*a*np.cos(th), a*a], x)
    return y


def clash(q):
    """刃と刃。q: a, b（材料・長さ・幅・厚み・当たる所）、speed、slide（滑る速さ）、push"""
    r = rng(q["seed"], 11)
    a, b = (struck(p, r, q["hold"]) for p in (q["a"], q["b"]))
    E = [MATERIALS[x["material"]][0] for x in (a, b)]
    stiff = 4/3/(sum(.91/e for e in E))*np.sqrt(.0012)
    F = contact(a, b, q["speed"], stiff, q["push"])
    if q["slide"] > 0:
        s = scrape(r, q["slide_seconds"], q["slide"], .00028, 6*q["push"]/60)
        F = np.r_[F, np.zeros(max(0, len(s)*4-len(F)))]
        F[:len(s)*4] += np.repeat(s, 4)
    sec = q["seconds"]
    x, y = inside(a, radiate(a, F, sec)), inside(b, radiate(b, F, sec))
    out = silence(sec)
    put(out, x, 0, -.3)
    put(out, y, 0, .3)
    hits = int(np.count_nonzero((F[1:] > 0) & (F[:-1] <= 0)))
    return dict(x=out/np.sqrt(2), mark=0., force=float(F.max()), touches=hits, bodies=(a, b))


def blow(q):
    """体への打撃。こぶし（または柄・足）の重さと、相手の肉のやわらかさから力を解き、体の鈍い響きと、皮膚と布がたたかれる音へ分ける"""
    r = rng(q["seed"], 12)
    dt = 1/SR
    m = 1/(1/q["mass"]+1/q["body"])
    n = int(.2*SR)
    x, v, F = 0., q["speed"], np.zeros(n)
    k, c = q["stiff"]*1.1e6*(m/3)**.5, q["stiff"]*260.*(m/3)**.5
    for i in range(n):
        if x >= 0 and (v > 0 or x > 0):
            F[i] = max(0., k*x**1.4+c*v*min(1, x/.006))
            v -= F[i]/m*dt
            x += v*dt
        else:
            break
    sec = q["seconds"]
    f = np.zeros(max(int(sec*SR), n))
    f[:n] = np.gradient(F, dt)                                         # 音になるのは力の変化
    out = silence(sec)
    low = np.array([74, 112, 168, 255, 390, 610])*(70/q["body"])**.25*np.exp(r.normal(0, .04, 6))
    for i, h in enumerate(low):                                       # 胸と腹の、よく減る響き
        rate, g = 24+h*.15, .0045*(62/q["body"])**.5/(1+.22*i)
        a, th = np.exp(-rate/SR), 2*np.pi*h/SR
        put(out, lfilter([g/SR, -g/SR*a*np.cos(th)], [1, -2*a*np.cos(th), a*a], f), 0, .2*(-1)**i)
    jerk = np.gradient(F, dt)
    hard = float(np.abs(jerk).max())
    slap = shaped(r, int(.05*SR), lambda h: (h/900)**2/(1+(h/900)**2)/(1+(h/(1500+1700*q["stiff"]))**4))
    t = np.arange(len(slap))/SR
    slap *= np.exp(-t/(.0035+.004/q["stiff"]))*np.minimum(1, t/.0004)
    put(out, slap, 0, 0, hard*5e-6*(1-.6*q["cloth"]))
    rustle = shaped(r, int(.16*SR), lambda h: 1/(1+(700/h)**4)/(1+(h/4200)**3))
    t = np.arange(len(rustle))/SR
    put(out, rustle*np.minimum(1, t/.008)*np.exp(-t/.035), .002, .1, hard*1.3e-6*q["cloth"])
    return dict(x=out, mark=0., force=float(F.max()), pulse_ms=float(1e3*np.count_nonzero(F > .05*F.max())/SR))


def shatter(q):
    """割れて散る。割るエネルギーで破片の数が決まり、破片は放物線で飛んで床で何度もはねる。
    1つ1つの当たりを、その破片の大きさで決まる高さで鳴らす"""
    r = rng(q["seed"], 13)
    E, rho, eta, tough = MATERIALS[q["material"]]
    c, h, sec = np.sqrt(E/rho), q["thick"], q["seconds"]
    area = q["size"]**2
    crack = q["energy"]/tough                                        # 新しくできる面の広さ m²
    want = np.clip(crack**2/(4*h*h*area)*.35, 12, q["most"])
    n = int(want)
    size = r.weibull(1.15, n)+.12
    size *= np.sqrt(area/np.sum(size**2))                            # 面積の合計は元の板と同じ
    size = np.clip(size, .004, q["size"])
    mass = rho*size**2*h
    out = silence(sec)
    # 割れ目が走る音。先端が止まるたびに、短い音が出る
    run = q["size"]/(.38*c)*q["spread"]
    steps = int(np.clip(n*.8, 12, 160))
    t0 = np.sort(run*r.random(steps)**(1.6 if q["grow"] <= 0 else .55))
    if q["grow"] > 0:                                                # 少しずつ割れが育つ（凍る・ひびが広がる）
        t0 = np.sort(q["grow"]*r.random(steps)**.6)
    for t in t0:
        a = .02+.10*r.random()**2
        f = min(17000, .9*c*h/a**2*.29)*np.array([1, 1.73, 2.81, 4.07])
        x = rings(f, np.pi*f*eta*2.2+130, r.random(4)+.3, .05, r.uniform(0, 6, 4))
        put(out, x, t, r.uniform(-.7, .7), .6*q["energy"]**.4/np.sqrt(steps)*3*r.lognormal(0, .5))
    burst = shaped(r, int(.04*SR), lambda f: 1/(1+(500/f)**2)/(1+(f/9000)**2))
    if q["grow"] <= 0:
        put(out, burst*np.exp(-np.arange(len(burst))/SR/.006), 0, 0, .55*q["energy"]**.4)
    # 飛んで、はねる
    v0 = np.sqrt(2*q["energy"]*.10/mass.sum())
    away = r.uniform(0, 2*np.pi, n)
    vz = v0*r.normal(.35, .55, n)
    vx = v0*np.cos(away)*r.random(n)
    z = q["height"]*np.ones(n)+r.uniform(-.4, .4, n)*q["size"]
    z = np.maximum(z*np.where(r.random(n) < .55, r.random(n)**1.5, 1), .02)    # 低い所から落ちる破片もある
    born = r.random(n)*run if q["grow"] <= 0 else q["grow"]*(.6+.4*r.random(n))
    g, bounce, count = 9.81, q["bounce"], 0
    # 薄い板は曲げで、塊は全体の伸び縮みで鳴る。低い方がその破片の高さ
    base = np.minimum(.48*c*h/size**2, .45*c/size)*np.exp(r.normal(0, .12, n))
    rough = {"石": 5., "木": 7., "陶器": 1.6}.get(q["material"], 1.)      # 角や面がつぶれて、当たっている時間が延びる
    for i in range(n):
        f = base[i]*np.array([1, 1.59, 2.42, 3.36])
        rate = np.pi*f*eta+RHO*C/(rho*h)+22+r.random(4)*20
        touch = 2.9*(mass[i]**2/(size[i]/2*(E/1.8)**2*2.))**.2*rough       # 床に触れている時間 秒（ヘルツ接触）
        soft = 1/(1+(2.2*f*touch)**2)                                    # 触れている時間より速い振動は起きない
        ping = rings(f, rate, np.array([1, .8, .55, .4])*soft, min(.6, 7/rate.min()), r.uniform(0, 6, 4))
        m = max(6, int(touch*1.6*SR))                                    # 塊そのものが急に止まるときに出る音
        w = np.sin(2*np.pi*np.arange(m)/m)*np.hanning(m)
        knock = 1.1*RHO*size[i]**3/(C*max(touch, 2e-5)**2)*1.6
        floor = rings([88, 141, 236], [38, 46, 60], [1, .7, .5], .12)*min(mass[i], 6.)*.012
        # 同じ破片でも当たり所で強さが変わるので、はねるたびに乱数を掛ける
        loud = RHO*C*np.sqrt(size[i]**2/(2*np.pi)*(2*np.pi*f[0]/C*size[i])**2/(1+(2*np.pi*f[0]/C*size[i])**2))
        t, u, p = born[i], vz[i], z[i]
        x = 0.
        if q["grow"] <= 0:                                            # 割れた直後は、まだ密集していて破片どうしがぶつかり合う
            crowd = r.poisson(3.2)
            for w0 in np.cumsum(r.exponential(.016+.030*r.random(), crowd)):
                k = r.lognormal(0, .5)*v0*.55*np.exp(-w0/.12)
                pan = np.clip(r.normal(0, .35), -.85, .85)
                put(out, ping, born[i]+w0, pan, loud*k)
                put(out, w, born[i]+w0, pan, knock*k*.6)
        for _ in range(14):
            fall = (u+np.sqrt(u*u+2*g*p))/g
            t, x = t+fall, x+vx[i]*fall
            hit = np.sqrt(u*u+2*g*p)
            if t > sec or hit < .10:
                break
            put(out, ping, t, np.clip(x/2.2, -.85, .85), loud*hit*(k := r.lognormal(0, .45)))
            put(out, w, t, np.clip(x/2.2, -.85, .85), knock*hit*k)
            if mass[i] > .02:
                put(out, floor, t, 0, hit)
            count += 1
            u, p = hit*bounce*r.uniform(.6, 1.1), 0.
            vx[i] *= .7
    return dict(x=out, mark=0. if q["grow"] <= 0 else float(t0[-1]), pieces=n, landings=count, pitch=float(np.median(base)), size_mm=float(np.median(size)*1000))
