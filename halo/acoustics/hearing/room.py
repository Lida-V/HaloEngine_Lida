"""部屋の寸法と材質から、残響時間・響きの強さ・初期反射を決める。"""
import numpy as np
from ...sound import SR
from .air import absorption, speed
from .presets import FACES, MATERIALS

BANDS = np.array([250., 1000., 4000.])


class Room:
    """場所1つ。rt は低・中・高の残響時間、level は基準距離2 m・振幅1の音が作る後期残響の振幅。"""
    def __init__(self, p, h, ref=2.):
        self.key = p["key"]
        self.faces = tuple(p.get("faces", FACES))
        self.size = np.array(p.get("size", (20, 20, 20)), float)
        self.box = np.array(p["box"], float) if "box" in p else None
        self.c = speed(h["temperature"])
        mats = [p.get("walls", "stone")]*4+[p.get("floor", "stone"), p.get("ceiling", "stone")]
        alpha = np.array([MATERIALS[m] for m in mats])
        self.reflect = np.where([f in self.faces for f in FACES], np.sqrt(1-alpha[:, 1]), 0.)*h["early"]
        used = alpha[[f in self.faces for f in FACES]]
        # 反射の明るさ：1 kHz に対する 4 kHz の残り方
        self.bright = float(np.sqrt((1-used[:, 2]).mean()/max(1e-3, (1-used[:, 1]).mean()))) if len(used) and (used[:, 1] < .99).any() else 1.
        w, l, hh = self.size
        self.volume = w*l*hh
        area = np.array([l*hh, l*hh, w*hh, w*hh, w*l, w*l])
        self.surface = area.sum()
        self.path = 4*self.volume/self.surface                     # 平均自由行程 m
        rt = p.get("rt", "room")
        self.late = rt is not None and h["wet"] > 0
        self.distance = None                                       # 直接音と響きが同じ強さになる距離 m
        if rt is None:
            self.rt, self.level, self.wait = np.zeros(3), 0., 0.
        elif rt == "room":
            m = absorption(BANDS, h["temperature"], h["humidity"])/4.343          # 強さの減り 1/m
            mean = np.minimum(.999, area@alpha/self.surface)
            taken = -self.surface*np.log(1-mean)+np.array(p.get("extra", (0, 0, 0)))+4*m*self.volume
            self.rt = np.clip(24*np.log(10)/self.c*self.volume/taken, .08, 12.)          # Eyring
            self.distance = float(np.sqrt(taken[1]/(16*np.pi)))
            self.wait = min(.08, self.path/self.c)
            # 待ち時間より後ろに残る分だけを後期残響に受け持たせる（Barron）。
            self.level = ref/self.distance*np.exp(-6.9*self.wait/self.rt[1])
        else:
            self.rt, self.level, self.wait = np.array(rt, float), p["level"], p["wait"]
        self.energy = self.level**2                                # 物理どおりの強さ。全体の音量合わせに使う
        self.level *= h["wet"]
        self.rt = self.rt*h["rt"]
        self.outdoor = rt not in (None, "room")

    def sends(self, d):
        """距離 d の音から後期残響へ送る振幅。囲まれた場所ではほぼ一定、屋外では距離とともに弱まる。"""
        if not self.late: return np.zeros_like(d)
        if self.outdoor: return self.level*np.minimum(1, (2/np.maximum(d, 1e-3))**.5)
        far = np.linalg.norm(self.size)
        near = np.minimum(d, far)
        return self.level*np.exp(-.02*near/max(.1, self.rt[1]))*np.minimum(1, far/np.maximum(d, 1e-3))

    def images(self, eye, diff):
        """面ごとの鏡像。→ 聞く位置からの向き (V,6,3)、直接音に対する道のりの差 m (V,6)、振幅の比 (V,6)"""
        if self.box is not None:
            ear = np.clip(eye, self.box[0]+.05, self.box[1]-.05)-self.box[0]
        else:       # 部屋の位置が無いときは、聞く人が中央から少し外れた所にいるとみなす
            ear = np.array([.42*self.size[0], .45*self.size[1], min(1.6, .5*self.size[2])])
        src = np.clip(ear+diff, .05, self.size-.05)
        base = np.linalg.norm(src-ear, axis=1)
        out = np.repeat((src-ear)[:, None], 6, 1)
        for k in range(3):
            out[:, 2*k, k] = -src[:, k]-ear[k]
            out[:, 2*k+1, k] = 2*self.size[k]-src[:, k]-ear[k]
        far = np.linalg.norm(out, axis=2)
        return out, far-base[:, None], self.reflect*np.maximum(.12, base)[:, None]/far


LINES = 32
SIGN = np.array([[1-2*(bin(i & j).count("1") & 1) for j in range(LINES)] for i in range(LINES)], np.float32)


def _primes(limit):
    s = np.ones(limit, bool)
    s[:2] = False
    for i in range(2, int(limit**.5)+1):
        if s[i]: s[i*i::i] = False
    return np.flatnonzero(s)


def network(room, seed=1):
    """フィードバック遅延網の値。線の長さは部屋の大きさから、線ごとの減りは帯域別の残響時間から決める。"""
    low = float(np.clip(room.path/room.c*SR, 431, 4200))
    primes = _primes(13000)
    lengths, last = [], 0
    for x in low*2.9**(np.arange(LINES)/(LINES-1)):
        n = int(primes[max(primes.searchsorted(x), last)])
        last = int(primes.searchsorted(n))+1
        lengths.append(n)
    lengths = np.array(lengths, np.int32)
    g = 10**(-3*lengths[:, None]/(SR*np.maximum(.03, room.rt)))      # 1周での残り（低・中・高）
    filters = np.array([_fit(row) for row in g])
    rng = np.random.default_rng(seed+977)
    # 入口で細かく散らす。同じ符号・等間隔だと金属的な響きになるので、間隔と符号を乱数で決める。
    span = np.clip(room.path/room.c, .012, .035)*SR
    cells = 48
    at = np.sort(((np.arange(cells)+rng.random(cells))/cells*span)).astype(np.int32)
    taps = (at+int(room.wait*SR)).astype(np.int32)
    amps = np.where(rng.random(cells) < .5, -1., 1.)*np.exp(-2.*np.arange(cells)/cells)
    amps /= np.linalg.norm(amps)
    return dict(lengths=lengths, filters=filters.astype(np.float32), taps=taps, amps=amps.astype(np.float32),
                rate=(2*np.pi*rng.uniform(.23, .71, LINES)/SR).astype(np.float64), phase=2*np.pi*rng.random(LINES))


def _fit(goal):
    """棚の傾きはなだらかなので、3つの帯域でちょうど目標になるよう棚の値を合わせ直す。"""
    z = np.exp(-2j*np.pi*BANDS/SR)
    want = np.log(goal)
    x = want.copy()
    for _ in range(12):
        b0, b1, b2, a1, a2 = _shelves(*np.exp(x))
        x = np.clip(x+want-np.log(np.abs((b0+b1*z+b2*z*z)/(1+a1*z+a2*z*z))), -9., -1e-5)
    return _shelves(*np.exp(x))


def _shelves(low, mid, high):
    """低音棚・高音棚の1次2段 → 2次フィルタの係数 [b0,b1,b2,a1,a2]"""
    def low_shelf(G, f):
        w = np.tan(np.pi*f/SR)
        q = np.sqrt(G)
        return np.array([1+w*q, w*q-1])/(1+w/q), np.array([1, (w/q-1)/(1+w/q)])
    def high_shelf(G, f):
        w = np.tan(np.pi*f/SR)*np.sqrt(G)
        return np.array([G+w, w-G])/(1+w), np.array([1, (w-1)/(1+w)])
    (b, a), (d, c) = low_shelf(low/mid, 500), high_shelf(high/mid, 2000)
    return np.r_[mid*np.convolve(b, d), np.convolve(a, c)[1:]]


def decorrelators(seed=1):
    """広がりを持つ音源用。左右で違う短い散らし（音色を変えにくい疎な並び）。→ (2,24) 遅れ, 振幅"""
    rng = np.random.default_rng(seed+311)
    k = 24
    at = ((np.arange(k)+rng.random((2, k)))/k*.022*SR).astype(np.int32)
    at[:, 0] = 0
    amp = np.where(rng.random((2, k)) < .5, -1., 1.)*np.exp(-2.5*np.arange(k)/k)
    return np.ascontiguousarray(at), np.ascontiguousarray(amp/np.linalg.norm(amp, axis=1, keepdims=True)).astype(np.float32)
