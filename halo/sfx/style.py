# Copyright (c) 2026 Lida
"""演出の層。計算した音から、溜め・重み・切れ・きらめき・余韻を作って重ねる。
どの層も元の音の高さ・強さ・当たりの時刻から決めるので、同じ動きなら同じ性格の音になる。"""
import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt
from .common import SR, put, rng, shaped, warped

LAYERS = ("charge", "weight", "edge", "shine", "tail")


def band(x, lo, hi, order=2):
    return sosfilt(butter(order, [lo, min(hi, SR*.47)], "band", fs=SR, output="sos"), x, axis=0)


def tones_of(x, mark, count=7, lo=500, hi=9000):
    """音の中でよく鳴っている高さ → [(Hz, 強さ)]。きらめきの材料にする"""
    a = int(mark*SR)
    y = x[a:a+SR//3].mean(1)
    if len(y) < 512:
        return []
    m = 32768
    s = np.abs(np.fft.rfft(y*np.hanning(len(y)), m))
    f = np.fft.rfftfreq(m, 1/SR)
    s[(f < lo) | (f > hi)] = 0
    out, top = [], s.max()
    while len(out) < count and s.max() > .03*top > 0:
        i = int(s.argmax())
        out.append((float(f[i]), float(s[i]/top)))
        s[np.abs(f-f[i]) < .09*f[i]] = 0
    return out


def level(x):
    """10ミリ秒の実効値の最大"""
    m = x.mean(1)
    k = SR//100
    return float(np.sqrt((np.pad(m, (0, -len(m) % k)).reshape(-1, k)**2).mean(1).max()))


def room(r, x, seconds, bright, amount):
    """広がる余韻。高い音ほど早く消える、左右が別々の響き"""
    n = int(seconds*1.15*SR)
    t = np.arange(n)/SR
    ir = np.zeros((n, 2))
    for lo, hi, k, g in ((120, 500, 1., .8), (500, 2200, .82, 1.), (2200, 9500, .38+.4*bright, .75)):
        for c in range(2):
            ir[:, c] += g*band(r.standard_normal(n), lo, hi)*np.exp(-6.9*t/(seconds*k))
    ir *= np.minimum(1, t/.018)[:, None]
    ir /= np.sqrt((ir**2).sum(0))
    y = np.concatenate([x, np.zeros((n, 2))])
    wet = np.stack([fftconvolve(x[:, c], ir[:, c]) for c in range(2)], 1)[:len(y)]
    y[:len(wet)] += amount*wet
    return y


def saturate(x, drive):
    """大きい所をつぶして厚みを出す"""
    if drive <= 0:
        return x
    p = max(1e-12, np.abs(x).max())
    k = 1+3.5*drive
    return np.tanh(x/p*k)/np.tanh(k)*p


def dress(got, q, look):
    """→ (音, 当たりの時刻)。溜めを付けると、当たりはその分だけ後ろへずれる"""
    x, mark, how = got["x"], got["mark"], look["amount"]
    if how <= 0:
        return x, mark
    r = rng(q["seed"], 41)
    ref = max(level(x), 1e-9)
    low = look["pitch"]
    tones = tones_of(x, mark)
    lead = look["charge_seconds"] if look["charge"] > 0 else 0.
    n = len(x)+int((lead+look["weight_seconds"]+.05)*SR)
    y = np.zeros((n, 2))
    at = lead+mark
    # 元の音。演出を強めるほど、立ち上がりを立てて厚くする
    body = saturate(x, .55*how)
    put(y, body, lead)
    if look["edge"] > 0:                       # 切れ：当たりの瞬間の高い成分を倍音で足す
        a = int(max(0, mark-.004)*SR)
        z = x[a:a+int(.09*SR)]
        if len(z) > 64:
            high = band(z, 1800, 12000)
            p = np.abs(high).max()+1e-12
            z = band(np.tanh(high/p*5), 2500, 14000)*np.exp(-np.arange(len(z))/SR/.022)[:, None]
            put(y, z/max(level(z), 1e-9)*ref, at-min(mark, .004), 0, .62*look["edge"]*how)
        snap = shaped(r, int(.012*SR), lambda f: 1/(1+(1500/f)**4))*np.exp(-np.arange(int(.012*SR))/SR/.0016)
        put(y, snap*ref, at, 0, .75*look["edge"]*how)
    if look["weight"] > 0:                     # 重み：高さの落ちる低い音
        m = int(look["weight_seconds"]*SR)
        t = np.arange(m)/SR
        f = low*(1+1.7*np.exp(-t/.016)+.22*np.exp(-t/.08))
        w = np.sin(2*np.pi*np.cumsum(f)/SR)*np.exp(-t/(look["weight_seconds"]*.5))*(1-t/t[-1])**1.2*np.minimum(1, t/.0015)
        w = np.tanh(w*(1+1.2*how))
        put(y, w*ref, at, 0, 2.1*look["weight"]*how)
        knock = np.sin(2*np.pi*(low*3.1)*t[:3000])*np.exp(-t[:3000]/.014)
        put(y, knock*ref, at, 0, .4*look["weight"]*how)
    if look["shine"] > 0:                      # きらめき：元の音の高さを、ゆっくりうなる長い響きにする
        m = int((.55+1.1*look["shine"])*SR)
        t = np.arange(m)/SR
        glass = np.zeros((m, 2))
        base = tones or [(look["shine_hz"]*k, 1/k) for k in (1, 1.5, 2, 3, 4.02)]
        for f, g in base:
            while f < look["shine_hz"]*.75:
                f *= 2
            for c, d in enumerate((-1, 1)):
                h = f*(1+d*r.uniform(.0006, .0022))
                if h < SR*.45:
                    glass[:, c] += g*np.sin(2*np.pi*h*t+r.uniform(0, 6))*np.exp(-t*(5.2+h/1500)/(.5+look["shine"]))
        glass *= np.minimum(1, t/.004)[:, None]
        put(y, glass/max(level(glass), 1e-9)*ref, at, 0, .34*look["shine"]*how)
    if lead > 0:                               # 溜め：当たりへ向かって吸い込まれ、直前で切れる
        m = int((lead+mark)*SR)-int(.014*SR)
        if m > 200:
            u = np.arange(m)/m
            f = 240+3600*u**2.4
            for c in range(2):
                s = warped(rng(q["seed"], 42, c), np.cumsum(f*(1+.01*c))/SR, 2.4)*u**3.2
                y[:m, c] += .55*ref*look["charge"]*how*s*np.minimum(1, (m-np.arange(m))/200)
            rise = np.sin(2*np.pi*np.cumsum(low*(1.2+3*u**2))/SR)*u**2.6*np.minimum(1, (m-np.arange(m))/200)
            y[:m] += (.30*ref*look["charge"]*how*rise)[:, None]
    if look["tail"] > 0:
        y = room(r, y, look["tail_seconds"], look["shine"], .22*look["tail"]*how)
    return saturate(y, .30*how), at
