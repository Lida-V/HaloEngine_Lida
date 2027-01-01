# Copyright (c) 2026 Lida
"""VX24 粒を1つずつ別々に流す。軌道に乗る流れと、場所で向きの変わる風の乱れ。

"stream": {"speed":[.3,.85], "radius":.4, "turns":[-1.2,1.2], "grip":7, "release":[.35,.9], "back":.2}
"turbulence": {"power":4, "span":.6, "rate":.8}

stream は層の keys（[秒,x,y,z]）を道として使う。粒は生まれた時の発生源の場所から、自分の速さで道を進み、
道のまわりの自分の筋を回りながら、寿命の決まった割合で道を離れる。follow のように全部の粒へ同じ移動を足さない。"""
import numpy as np

STREAM = dict(speed=[.3, .85], radius=.35, turns=[-1., 1.], grip=7., release=[.4, .9], back=.15)
WIND = dict(power=3., span=.6, rate=.8)
RANGE = dict(speed=(0, 3), turns=(-20, 20), release=(0, 1))


def check(q, name):
    from . import fields, number
    if "stream" in q:
        m = q["stream"]
        fields(m, dict(radius=(0, 10), grip=(.1, 60), back=(0, 10)), RANGE, name+".stream")
        for k, limit in RANGE.items():
            v = m.get(k, STREAM[k])
            if not isinstance(v, list) or len(v) != 2 or not all(number(x, *limit) for x in v) or v[0] > v[1]:
                raise ValueError(f"{name}.stream.{k} は [最小,最大]、範囲は {limit}")
        if len(q.get("keys", [])) < 2:
            raise ValueError(f"{name}.stream には道になる keys が2点以上必要です")
        if q.get("follow"):
            raise ValueError(f"{name}.stream と follow は併用できません。follow は全部の粒を同じだけ動かします")
    if "turbulence" in q:
        fields(q["turbulence"], dict(power=(0, 100), span=(.01, 20), rate=(0, 20)), [], name+".turbulence")


class Drift:
    def __init__(self, q, n, seed, birth, life):
        k = np.random.default_rng([*np.atleast_1d(seed).tolist(), 24]).random((n, 8))
        self.birth, self.life = birth/120, life/120
        self.lane = None
        pick = lambda v, u: v[0]+(v[1]-v[0])*u
        if "stream" in q:
            m = STREAM | q["stream"]
            self.path = np.asarray(q["keys"], float)+[0, *q.get("origin", [0, 0, 0])]
            self.begin = np.clip(self.birth-q.get("start", 0), 0, None)-m["back"]*k[:, 6]
            self.speed, self.turn = pick(m["speed"], k[:, 0]), 2*np.pi*pick(m["turns"], k[:, 1])
            self.lane, self.phase = m["radius"]*np.sqrt(k[:, 2]), 2*np.pi*k[:, 3]
            self.release, self.grip = pick(m["release"], k[:, 4]), m["grip"]*(.55+.9*k[:, 5])
            self.table()
        self.wind = WIND | q["turbulence"] if "turbulence" in q else None
        self.light = .55+.9*k[:, 7]                          # 風の受けやすさ
        self.shift = np.random.default_rng(24).uniform(0, 2*np.pi, (2, 3))

    def table(self):
        """道の位置・速さ・横と縦の向きを、細かい時刻の表にする。両端の外へは端の向きのまま進める"""
        time, xyz = self.path[:, 0], self.path[:, 1:]
        lo = min(time[0], self.begin.min())-.05
        hi = max(time[-1], (self.begin+self.speed*self.life).max())+.1
        self.first, self.rate = lo, 240.
        t = np.arange(int((hi-lo)*self.rate)+3)/self.rate+lo
        p = np.stack([np.interp(t, time, c) for c in xyz.T], 1)
        head, tail = (xyz[1]-xyz[0])/(time[1]-time[0]), (xyz[-1]-xyz[-2])/(time[-1]-time[-2])
        p += head*np.minimum(t-time[0], 0)[:, None]+tail*np.maximum(t-time[-1], 0)[:, None]
        speed = np.gradient(p, 1/self.rate, axis=0)
        n = 9                                                # 折れ線の角で向きが跳ばないようにならす
        pad = np.pad(speed, ((n, n), (0, 0)), "edge")
        speed = np.stack([np.convolve(c, np.ones(2*n+1)/(2*n+1), "valid") for c in pad.T], 1)
        way = speed/np.maximum(np.linalg.norm(speed, axis=1, keepdims=True), 1e-9)
        side = np.cross(way, [0, 0, 1.])
        side[np.linalg.norm(side, axis=1) < 1e-6] = [1., 0, 0]   # 真上・真下へ向かう道にも、広がる向きを持たせる
        side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-9)
        self.lanes = np.concatenate([p, speed, side, np.cross(side, way)], 1)

    def along(self, ids, age):
        """粒ごとの道の上の行き先と、そこでの速さ"""
        x = (self.begin[ids]+self.speed[ids]*age-self.first)*self.rate
        i = np.clip(x.astype(int), 0, len(self.lanes)-2)
        m = self.lanes[i]+(self.lanes[i+1]-self.lanes[i])*(x-i)[:, None]
        w, wide = self.turn[ids], .45+1.1*age                # 進むほど筋が広がる
        a, r = self.phase[ids]+w*age, self.lane[ids]*np.minimum(1.35, wide)
        grow = self.lane[ids]*1.1*(wide < 1.35)
        c, s = np.cos(a), np.sin(a)
        side, up = m[:, 6:9], m[:, 9:]
        return (m[:, :3]+side*(r*c)[:, None]+up*(r*s)[:, None],
                m[:, 3:6]*self.speed[ids][:, None]+side*(grow*c-r*w*s)[:, None]+up*(grow*s+r*w*c)[:, None])

    def place(self, p):
        """生まれる場所を、自分の筋の上へ置く"""
        if self.lane is not None:
            ids = np.arange(len(p))
            p[:] = self.along(ids, np.zeros(len(p)))[0]

    def push(self, ids, p, v, tick, dt):
        age = tick*dt-self.birth[ids]
        if self.lane is not None:
            u = age/self.life[ids]
            hold = 1-np.clip((u-self.release[ids])/.18, 0, 1)
            hold = hold*hold*(3-2*hold)*self.grip[ids]
            on = hold > 1e-3
            if on.any():
                a, b = self.along(ids[on], age[on])
                goal = b+(a-p[on])*5
                v[on] += (goal-v[on])*(-np.expm1(-hold[on]*dt))[:, None]
        if self.wind:
            v += eddy(p, tick*dt, self.wind, self.shift)*(self.light[ids]*dt)[:, None]


def eddy(p, t, m, shift):
    """大小2つの渦の重ね合わせ。場所と時刻で向きが変わる"""
    out = np.zeros_like(p)
    for i, (k, gain) in enumerate(((1., .7), (2.3, .45))):
        q = p*(2*np.pi*k/(m["span"]*4))+shift[i]+m["rate"]*t*np.array([1.3, -.9, 1.1])*(1+i)
        s, c = np.sin(q), np.cos(q)
        out += gain*np.stack([s[:, 2]+c[:, 1], s[:, 0]+c[:, 2], s[:, 1]+c[:, 0]], 1)
    out[:, 2] *= .45                                     # 上下は弱く。上昇に乗り続けて、1枚だけ高く飛び去るのを防ぐ
    return out*m["power"]
