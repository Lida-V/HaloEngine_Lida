"""音量のそろえ（ITU-R BS.1770 の LUFS）、真のピークの制限、小音量向けの圧縮。"""
import numpy as np
from scipy.ndimage import minimum_filter1d
from scipy.signal import firwin, lfilter, sosfilt
from ...sound import SR

# 規格にある 48 kHz 用の係数（高域の棚、低域の切り捨て）
WEIGHT = np.array([[1.53512485958697, -2.69169618940638, 1.19839281085285, 1., -1.69065929318241, .73248077421585],
                   [1., -2., 1., 1., -1.99004745483398, .99007225036621]])


def _blocks(x, seconds, hop):
    y = sosfilt(WEIGHT, np.asarray(x, float), axis=0)
    total = np.concatenate([[0.], np.cumsum((y*y).sum(1) if y.ndim == 2 else y*y)])
    n, h = round(seconds*SR), round(hop*SR)
    i = np.arange(0, len(y)-n+1, h)
    return (total[i+n]-total[i])/n


def _db(power):
    return -.691+10*np.log10(np.maximum(power, 1e-20))


def integrated(x):
    """番組全体の音量 LUFS。0.4秒ごと・75%重ね、-70 と相対-10 の2段で静かな所を除く。測れないときは None。"""
    p = _blocks(x, .4, .1)
    if not len(p):
        return None
    p = p[_db(p) > -70]
    if not len(p):
        return None
    p = p[_db(p) > _db(p.mean())-10]
    return float(_db(p.mean()))


def spread(x):
    """音量の幅 LU（EBU Tech 3342：3秒ごと、-70 と相対-20、10〜95%）。"""
    p = _blocks(x, 3., .1)
    p = p[_db(p) > -70]
    if not len(p):
        return 0.
    v = _db(p[_db(p) > _db(p.mean())-20])
    return float(np.percentile(v, 95)-np.percentile(v, 10))


UP = 4
_FIR = (firwin(UP*16+1, 1/UP, window=("kaiser", 7.))*UP)[:-1].reshape(16, UP).T     # 4つの位相×16
_FIR = _FIR/_FIR.sum(1, keepdims=True)


def _oversampled(x):
    """4倍の細かさで見た最大。x (n+15,ch) → (n,)。出力は8標本遅れ。"""
    top = np.zeros(len(x)-15)
    for c in range(x.shape[1]):
        view = np.lib.stride_tricks.sliding_window_view(x[:, c], 16)[:, ::-1]
        top = np.maximum(top, np.abs(view@_FIR.T).max(1))
    return top


def true_peak(x):
    """標本の間も含めたピーク（振幅）。"""
    x = np.atleast_2d(np.asarray(x, float).T).T
    if not len(x): return 0.
    pad = np.concatenate([np.zeros((15, x.shape[1])), x, np.zeros((15, x.shape[1]))])
    return float(max(np.abs(x).max(), _oversampled(pad).max()))


class Limiter:
    """先読み付きの真のピーク制限。区切り方によらず同じ結果になる。出力は delay 標本遅れる。"""
    LOOK, HALF = 64, 8
    delay = LOOK+HALF

    def __init__(s, ceiling_db=-1., release=.12):
        s.top = 10**((ceiling_db-.35)/20)         # 測り方による差の余裕 0.35 dB
        s.slope = 10/(release*SR)                       # 10 dB戻るまでの秒数
        s.past = np.zeros((s.delay+15, 2))
        s.need = np.zeros(s.LOOK-1)                     # 必要な下げ幅 dB（負）
        s.last = 0.
        s.tail = np.zeros(s.LOOK-1)
        s.deepest = 0.

    def process(s, y):
        n = len(y)
        if not n: return y.astype(np.float32)
        x = np.concatenate([s.past, y])
        peak = np.maximum(_oversampled(x[-(n+15):]), np.abs(x[-n-s.HALF:-s.HALF]).max(1))
        need = np.concatenate([s.need, np.minimum(0, 20*np.log10(s.top/np.maximum(peak, 1e-9)))])
        # 直近 LOOK 標本で最も深い値 → 一定の速さで戻す → 同じ長さで平均。山の所では必ず必要な深さに届く。
        low = minimum_filter1d(need, s.LOOK, origin=s.LOOK//2-1 if s.LOOK % 2 == 0 else s.LOOK//2, mode="nearest")[s.LOOK-1:]
        ramp = s.slope*np.arange(1, n+1)
        held = np.minimum(np.minimum.accumulate(low-ramp), s.last)+ramp
        both = np.concatenate([s.tail, held])
        total = np.concatenate([[0.], np.cumsum(both)])
        gain = 10**((total[s.LOOK:]-total[:-s.LOOK])/s.LOOK/20)
        s.past, s.need, s.last, s.tail = x[n:].copy(), need[n:].copy(), float(held[-1]), both[n:].copy()
        s.deepest = min(s.deepest, float(held.min()))
        out = x[15:15+n]*gain[:, None]
        return np.clip(out, -1, 1).astype(np.float32)


class Night:
    """小さい音を持ち上げ、大きい音を抑える。120分の1秒ごとの音量で決め、間はなめらかにつなぐ。"""
    def __init__(s, amount, target=-20.):
        s.amount, s.target = amount, target
        s.level, s.gain = None, 1.
        s.z = np.zeros((2, 2, 2))

    def process(s, y):
        n = len(y)
        if not n or not s.amount: return y
        w, s.z = sosfilt(WEIGHT, y, axis=0, zi=s.z)
        p = float((w*w).sum()/n)
        if s.level is None: s.level = p
        s.level += (p-s.level)*(1-np.exp(-n/SR/(.015 if p > s.level else .4)))
        away = s.target-_db(s.level)
        db = 0. if s.level < 1e-7 else np.clip(.6*away, -18, 14)*s.amount       # -70より静かな所は触らない
        g = 10**(db/20)
        out = y*np.linspace(s.gain, g, n, endpoint=False)[:, None]
        s.gain = g
        return out


def normalize(y, target, ceiling, most=18., deep=6.):
    """目標の音量へそろえてから真のピークを制限する。

    静かなだけの場面を持ち上げ過ぎず（最大 most dB）、打撃の頭を deep dB より深く削らない。目標より小さく終わることがある。"""
    before = integrated(y)
    gain = 0. if target is None or before is None else float(np.clip(target-before, -40, most))
    for _ in range(3):
        lim = Limiter(ceiling)
        out = lim.process(np.concatenate([y*10**(gain/20), np.zeros((lim.delay, 2))]))[lim.delay:]
        after = integrated(out)
        if target is not None and lim.deepest < -deep-.05:
            gain, target = gain+lim.deepest+deep, None        # 削り過ぎた分だけ下げて、そこで終える
            continue
        if target is None or after is None or abs(target-after) < .1 or gain+target-after > most: break
        gain += target-after
    return out, dict(before_lufs=before, gain_db=round(gain, 3), lufs=after, range_lu=round(spread(out), 2),
                     true_peak_db=round(20*np.log10(max(true_peak(out), 1e-9)), 3), limited_db=round(lim.deepest, 2))
