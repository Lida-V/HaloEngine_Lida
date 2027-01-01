# Copyright (c) 2026 Lida
"""衣ずれ。布の動きから、3つの音を計算して足す（録音は使わない）。

こすれ　触れ合う布どうしがずれるときだけ鳴る。触れる所が替わり続けるので、細かく途切れた音になる。
折れ　　布の曲がりが変わると、しわが続けて折れて、短い音がひとかたまりで出る。張りのある布ほど多く高い。
あおり　広い布が空気を押す低い音。速さの3乗で急に強くなる（ばさっ）。
"""
from functools import lru_cache
import numpy as np
from scipy.signal import butter, sosfilt
from .common import SR, put, rng, shaped

# こすれの明るさ（綿=1）、こすれの強さ、折れの多さ、折れの高さ（綿=1）、あおり。布の種類どうしの差が出るように置いた値で、実物の測定値ではない
FABRICS = {"綿": (1., 1., .55, 1., 1.), "絹": (1.6, .75, 1.1, 1.35, .85), "化繊": (1.95, 1.25, 1.6, 1.5, 1.), "毛": (.6, .7, .12, .55, .8),
           "革": (.4, .55, .7, .42, 1.1), "レース": (.85, .55, .35, 1.2, .35), "羽": (1.25, .45, .3, 1.15, .3)}
STICK = .05           # これより遅いずれでは鳴らない m/秒
SLIP = .35            # 単体で作るとき、重なった布どうしのずれは、布の動く速さのこの割合とみなす


def smooth(t, v, n):
    """映像の刻みの値 → 音の刻み。角を立てない"""
    v = np.asarray(v, float)
    if len(v) > 2:
        v = np.convolve(np.pad(v, 1, "edge"), (.25, .5, .25), "valid")
    step = 48                                                            # 1ミリ秒ごとに求めて、間は直線でつなぐ
    m = n//step+2
    x = np.pad(np.interp(np.arange(m)*step/SR, t, v), 12, "edge")
    w = np.hanning(27)[1:-1]
    return np.interp(np.arange(n), np.arange(m)*step, np.maximum(0, np.convolve(x, w/w.sum(), "valid")))


@lru_cache(4)
def grain(seed, fabric, n):
    """こすれの途切れ方・鈍い音・明るい音・あおりの、もとになる雑音。同じ布の場所どうしは、これを時間でずらして使う"""
    r, grit = rng(seed, 83), FABRICS[fabric][0]
    n = 2**int(np.ceil(np.log2(max(n, 256))))                            # この長さなら、終わりと始まりが切れ目なくつながる
    catch = np.exp(.9*shaped(r, n, lambda f: 1/(1+(f/28)**2))-.4)*np.exp(.7*shaped(r, n, lambda f: (f/60)/(1+(f/140)**2))-.25)
    dull = shaped(r, n, lambda f: (f/300)**1.5/(1+(f/300)**1.5)/(1+(f/(1000*grit))**2.2))
    keen = shaped(r, n, lambda f: (f/900)**2/(1+(f/900)**2)/(1+(f/(3300*grit))**3))
    return catch*dull, catch*keen, shaped(r, n, lambda f: (f/110)**2/(1+(f/110)**2)/(1+(f/420)**2.4))


def cut(x, at, n):
    """輪になった雑音の at から n 標本"""
    at %= len(x)
    return x[at:at+n] if at+n <= len(x) else np.concatenate([x[at:], x[:at+n-len(x)]])


def patch(seed, fabric, area, slide, bend, air, pan=0., noise=None):
    """布の1か所。slide 触れ合う布がずれる速さ m/秒、bend 隣の面との曲がりの変わる速さ rad/秒、air 空気を押す速さ m/秒
    （どれも音の刻み）→ 1 m での音圧 (n,2)"""
    _, rub, crisp, high, flap = FABRICS[fabric]
    r = rng(seed, 81)
    n = len(slide)
    slip = np.maximum(0, slide-STICK)                                    # ゆっくりなら、布どうしは貼り付いたまま動く
    # こすれ：触れる所が次々に替わるので、細かく途切れる。高さは布で決まり、速さでは明るさだけが少し変わる
    noise = noise or grain(seed, fabric, n)
    at = int(r.integers(len(noise[0])))
    dull, keen, low = (cut(q, at, n) for q in noise)
    fast = slip/(slip+1.2)
    x = .0034*rub*np.sqrt(area)*slip**1.3*(np.sqrt(1-fast)*dull+np.sqrt(fast)*keen)
    # しわ：1つ折れると、つられて近くが続けて折れる。小さい音が多く、大きい音はまれ
    rate = 34*crisp*area**.7*np.maximum(0, bend-.25)
    first = r.poisson(min(rate.sum()/SR, 1500))
    if first:
        at = np.searchsorted(np.cumsum(rate), r.random(first)*rate.sum()).clip(0, n-1)
        many = 1+r.geometric(.16, first).clip(0, 40)
        at = np.repeat(at, many)+(r.exponential(.022, many.sum())*SR).astype(int)
        size = np.repeat(r.pareto(2.2, first).clip(0, 2.5)+.4, many)*(r.pareto(2.6, many.sum()).clip(0, 1.5)+.15)
        at, size = at[at < n], size[at < n]
        kind = r.integers(0, 4, len(at))
        g = .0011*size*np.sqrt(np.minimum(bend[at], 8)/2)*r.choice((-1, 1), len(at))
        for k, f in enumerate((900, 1700, 3000, 5000)):
            p = np.zeros(n)
            np.add.at(p, at[kind == k], g[kind == k])
            f = min(f*high, 9000)
            x += 7*sosfilt(butter(1, (f*.55, f*1.8), "band", fs=SR, output="sos"), p)
    x += .00026*flap*area*np.minimum(air, 9)**2.6*low
    out = np.zeros((n, 2))
    put(out, x, 0, pan)
    return out


def rustle(q):
    """1回の身ごなし。または track（measured の1か所）どおりの動き"""
    n = int(q["seconds"]*SR)
    if "track" in q:
        k = q["track"]
        v = [smooth(k["t"], k[name], n) for name in ("slide", "bend", "air")]
        x = patch(q["seed"], q["fabric"], k["area"], *v)
        return dict(x=x, mark=0., fabric=q["fabric"], area=round(k["area"], 2))
    t = np.arange(n)/n
    r = rng(q["seed"], 80)
    go = np.zeros(n)                                                     # 大きい振りと、遅れて戻る小さい揺れ
    for c, w, g in ((.26, .15, 1.), (.55, .13, .45), (.77, .11, .2)):
        go += g*np.exp(-.5*((t-c-r.uniform(-.02, .02))/w)**2)
    go *= np.clip(t/.06, 0, 1)*np.clip((1-t)/.1, 0, 1)
    x = patch(q["seed"], q["fabric"], q["area"], SLIP*q["speed"]*go, q["bend"]*np.abs(np.gradient(go)*n*.16)+q["bend"]*.25*go, q["speed"]*go**1.6)
    return dict(x=x, mark=float(q["seconds"]*.26), fabric=q["fabric"])
