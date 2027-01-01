# Copyright (c) 2026 Lida
"""効果音の計算で共通に使う物。音圧は 1 m 離れた所の Pa、時刻は秒、長さは m。"""
import numpy as np
from ..sound import SR

RHO, C = 1.204, 343.                   # 空気の密度と音速
# ヤング率 Pa、密度 kg/m³、内部の損失、割れるときのエネルギー J/m²
MATERIALS = {"鋼": (2.05e11, 7850, .0008, 2e4), "青銅": (1.1e11, 8700, .0006, 2e4), "木": (1.1e10, 620, .016, 1e4),
             "ガラス": (7e10, 2500, .0012, 8.), "氷": (9e9, 917, .008, 2.), "石": (5e10, 2600, .007, 60.),
             "水晶": (8e10, 2650, .0004, 6.), "天晶": (1.05e11, 2650, 1.2e-5, 6.), "真鍮": (1.05e11, 8500, .001, 2e4), "陶器": (6e10, 2300, .004, 20.)}


def rng(seed, *more):
    return np.random.default_rng([int(seed), *map(int, more)])


def silence(seconds):
    return np.zeros((max(1, int(np.ceil(seconds*SR))), 2))


def put(out, x, t, pan=0., gain=1.):
    """out の t 秒へ足す。pan は −1（左）〜1（右）"""
    i = int(round(t*SR))
    a, b = max(0, i), min(len(out), i+len(x))
    if a < b:
        g = gain*np.sqrt([1-pan, 1+pan])
        out[a:b] += x[a-i:b-i, None]*g if x.ndim == 1 else x[a-i:b-i]*g


def shaped(r, n, spectrum):
    """パワーの形 spectrum(f) を持つ雑音。実効値は1"""
    m = int(2**np.ceil(np.log2(max(n, 256))))
    f = np.fft.rfftfreq(m, 1/SR)
    a = np.sqrt(np.maximum(spectrum(np.maximum(f, 1.)), 0))
    a[0] = 0
    x = np.fft.irfft(a*np.exp(2j*np.pi*r.random(len(f))), m)
    return x[:n]/max(1e-12, np.sqrt(np.mean(x*x)))


def warped(r, phase, q):
    """高さが phase（周期の数）に沿って動く雑音。幅は高さの 1/q。q が大きいほど音程がはっきりする"""
    per = 16
    n = int(2**np.ceil(np.log2((phase[-1]-phase[0]+8)*per+64)))
    f = np.fft.rfftfreq(n, 1/per)
    a = np.exp(-.5*((f-1)*2.355*q)**2)+.02*np.exp(-.5*((f-2)*q)**2)
    x = np.fft.irfft(a*np.exp(2j*np.pi*r.random(len(f))), n)
    x /= np.sqrt(np.mean(x*x))
    return np.interp((phase-phase[0]+4)*per, np.arange(n), x)


def rings(hz, rate, gain, seconds, phase=None):
    """減衰する振動の和。高さ hz、1秒あたりの減り rate"""
    hz, rate, gain = np.broadcast_arrays(*map(np.atleast_1d, (hz, rate, gain)))
    keep = (hz > 15) & (hz < SR*.46)
    n = max(8, int(seconds*SR))
    t = np.arange(n)/SR
    x = np.zeros(n)
    for i in np.flatnonzero(keep):
        m = min(n, int(9/max(rate[i], 1e-3)*SR)+8)
        x[:m] += gain[i]*np.sin(2*np.pi*hz[i]*t[:m]+(0 if phase is None else phase[i]))*np.exp(-rate[i]*t[:m])
    return x


def spl(x):
    """いちばん大きい所の音の大きさ dB（20 µPa 基準、10ミリ秒の実効値）"""
    m = np.asarray(x).mean(1) if np.ndim(x) == 2 else np.asarray(x)
    k = SR//100
    e = np.sqrt((np.pad(m, (0, -len(m) % k)).reshape(-1, k)**2).mean(1).max())
    return float(20*np.log10(max(e, 1e-9)/2e-5))
