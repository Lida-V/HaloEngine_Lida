# Copyright (c) 2027 Lida
"""両眼の涙点、涙小管、涙嚢、鼻涙管。追加の水量 mg、時刻 s。根拠は docs/涙道モデル.md。"""
import math

import numpy as np


# 片眼の上下の涙小管は合算。解剖学的な内腔体積ではなく可動水の上限。
CAPACITY = (4.5, 50., 65.)
_UPPER_SHARE = 26.8 / 49.5
_HALF = 1.5


def _eyes(value, limit, name):
    a = np.asarray(value, dtype=float)
    if a.ndim == 0:
        x = y = float(a)
    elif a.shape == (2,):
        x, y = float(a[0]), float(a[1])
    else:
        raise ValueError(name + " は単一の値または左右2要素")
    if not (0 <= x <= limit and 0 <= y <= limit and math.isfinite(x) and math.isfinite(y)):
        raise ValueError(name + " が範囲外です")
    return x, y


def _aspirate(v, stroke):
    # dV/ds = -V²/(K²+V²) を、開く動きと受動流の合計ストローク s で積分。
    # 引いた量の小さい根を有理化して、小流量でも V - V' の桁落ちを防ぐ。
    if v > _HALF:
        u, t = _HALF/v, stroke/v
        return 2*stroke / (1 + t + u*u + math.hypot(1 - t - u*u, 2*u))
    k2 = _HALF**2
    a = v*v + v*stroke + k2
    return 2*v*v*stroke / (a + math.hypot(v*v - v*stroke - k2, 2*v*_HALF))


class Lacrimal:
    """初期追加量はゼロ。reflux は逆流のしやすさ、pressure は鼻側の逆圧 cmH₂O。"""

    def __init__(self, patency=1., pump=1., flow=1., reflux=0., pressure=0.):
        self.patency = _eyes(patency, 1., "patency")
        self.reflux = _eyes(reflux, 1., "reflux")
        self.pressure = _eyes(pressure, 30., "pressure")
        self.pump = float(pump)
        if not 0 <= self.pump <= 2:
            raise ValueError("pump は0〜2")
        self.flow = float(flow)
        if not 0 <= self.flow <= 25:
            raise ValueError("flow は0〜25")
        self.canaliculi = np.zeros(2)
        self.sac = np.zeros(2)
        self.duct = np.zeros(2)
        self.outflow = np.zeros(2)
        self.returned = np.zeros(2)
        self._blink = (0., 0.)

    @property
    def mass(self):
        """左右別の涙道内残量。累積鼻腔排出量 outflow を含まない。"""
        return self.canaliculi + self.sac + self.duct

    def step(self, dt, blink, available, *, pressure=None):
        """左右の正味取り込み量を返す。負は涙点からの戻り。pressure の上書きは今回限り。"""
        dt = float(dt)
        if not (dt >= 0 and math.isfinite(dt)):
            raise ValueError("dt は0以上の有限値")
        lid = _eyes(blink, 1., "blink")
        pool = _eyes(available, math.inf, "available")
        nose = self.pressure if pressure is None else _eyes(pressure, 30., "pressure")
        taken = np.zeros(2)
        old = self._blink
        self._blink = lid
        if dt == 0:
            return taken

        # 内部流は下流→上流、取り込み、上流→下流の対称分割。
        # 遅い時間送りでも有限容量の空きを順次使えるようにする。
        cmax, smax, dmax = CAPACITY
        for i, p in enumerate(self.patency):
            if p == 0:
                continue
            # 上下の直列抵抗。下部の通水性を p 倍にすると上流の流量も落ちる。
            g = p / (_UPPER_SHARE*p + (1 - _UPPER_SHARE))
            leak = self.reflux[i]
            back = leak * (nose[i]/30.)**2
            # 強い逆圧や急な閉眼では送り側の切替と満水境界を細かく解く。
            steps = math.ceil(min(dt, 1024.) * 4)
            if leak:
                steps = max(steps, math.ceil(min(dt, 30.)*120 - 1.e-9),
                            math.ceil(abs(lid[i] - old[i])*12))
            h = dt / steps
            delta = (lid[i] - old[i]) / steps
            close = self.pump * max(delta, 0.)
            # 各境界の向きは正味の駆動で決める。鼻は圧力境界のみで水源にはしない。
            xc = g * (h/12 + 3*close - 1.2*back*h)
            xs = p * (h/36 + .10*close - back*h)
            xd = p * max(0., h/72 + .02*close - .5*back*h)
            fc = -math.expm1(-.5 * abs(xc))
            fs = -math.expm1(-.5 * abs(xs))
            fd = -math.expm1(-.5 * xd)
            c, s, d = float(self.canaliculi[i]), float(self.sac[i]), float(self.duct[i])
            v, uptake, nasal, returned = pool[i], 0., 0., 0.
            for j in range(steps):
                out = d*fd
                d -= out
                sd = min(s*fs, dmax - d) if xs >= 0 else -min(d*fs, smax - s)
                s -= sd
                d += sd
                cs = min(c*fc, smax - s) if xc >= 0 else -min(s*fc, cmax - c)
                c -= cs
                s += cs

                # 涙点では閉眼時の局所的な漏れと鼻側の持続圧を別々に扱う。
                stroke = 0.
                if delta <= 0:
                    openness = 1 - (old[i] + (j+.5)*delta)
                    stroke = g * (.02*h*openness - 2*self.pump*delta)
                stroke -= 2*g*back*h + 2*leak*close
                if stroke < 0:
                    q = c * math.expm1(stroke/_HALF)
                    returned -= q
                elif v > 0 and stroke > 0:
                    q = min(_aspirate(v, self.flow*stroke), cmax - c, v)
                else:
                    q = 0.
                c += q
                v -= q
                uptake += q

                cs = min(c*fc, smax - s) if xc >= 0 else -min(s*fc, cmax - c)
                c -= cs
                s += cs
                sd = min(s*fs, dmax - d) if xs >= 0 else -min(d*fs, smax - s)
                s -= sd
                d += sd
                exit_mass = d*fd
                nasal += out + exit_mass
                d -= exit_mass
            self.canaliculi[i], self.sac[i], self.duct[i] = c, s, d
            self.outflow[i] += nasal
            self.returned[i] += returned
            taken[i] = uptake
        return taken
