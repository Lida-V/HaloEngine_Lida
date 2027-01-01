# Copyright (c) 2026 Lida
"""着地と踏み切り。重心の高さを、脚の力から前へ解く。

着いた時の落ちる速さはそのまま引き継ぐ（空中は放物線なので、着く瞬間に速さは変わらない）。脚の力は立ち上がりに少し遅れ、
落ちる勢いを消し終えたら、次に書いてある立ち方の高さへ、ゆっくり落ち着く。"""
import numpy as np

from .muscle import HOLD, shorten

G = 9.81
READY = .022                    # 着く前から脚に力を入れておくので、立ち上がりは普段より早い（秒）
CALM = 9.                       # 受け止めた後に、立ち方の高さへ戻る速さ（1/秒）


def absorb(z0, v0, stance, dt, most, weight, depth):
    """z0・v0: 着いた時の高さ m・速さ m/秒。stance: その後の立ち方の重心の高さ（列、dt ごと）。most(高さ): 脚で押せる力 N
    depth: 受け止めるのに使ってよい沈み m。力の上限で足りない時は、もっと沈む → (高さの列, dict(深さ・秒・床の力・足りないか))"""
    cap = np.array([HOLD*float(most(z0-d)) for d in np.linspace(0, 1.2*max(depth, .05)+.3, 60)])
    grid = np.linspace(0, 1.2*max(depth, .05)+.3, 60)
    limit = lambda z: np.interp(z0-z, grid, cap)
    m = weight/G

    def fall(level, h=.001):
        """一定の強さで受けた時の、止まるまでの沈み"""
        z, v, t = float(z0), float(v0), 0.
        while v < -.02 and t < .8 and z0-z < grid[-1]:
            v += ((1-np.exp(-t/READY))*min(level, limit(z))/m-G)*h
            z += v*h
            t += h
        return z0-z
    lo, hi = 1.1*weight, 9.*weight
    for _ in range(14):
        mid = (lo+hi)/2
        lo, hi = (mid, hi) if fall(mid) > depth else (lo, mid)
    level = hi
    n, sub = len(stance), max(int(np.ceil(dt/.0015)), 4)
    h = dt/sub
    z, v, t = float(z0), float(v0), 0.
    low = stop = None
    out, load = np.empty(n), np.empty(n)
    for i in range(n):
        out[i], f = z, 0.
        j, b = min(i+1, n-1), max(i-1, 0)
        go = (stance[j]-stance[b])/(dt*max(j-b, 1))
        for k in range(sub):
            if stop is None:
                f = (1-np.exp(-t/READY))*min(level, limit(z))
            else:                                       # 止めた後は、力を抜きながら立ち方の高さへ。強く受けた時ほど早く抜く（跳ね返らない）
                goal = stance[i]+(stance[j]-stance[i])*k/sub
                want = m*(G+CALM**2*(goal-z)+2*CALM*(go-v))
                f = last+(min(max(want, .4*weight), limit(z))-last)*(1-np.exp(-(t-stop)/min(.05, 1.2/(max(last/m-G, .1)))))
            v += (f/m-G)*h
            z += v*h
            t += h
            if stop is None and v > -.02:
                stop, low, last = t, z, f
        load[i] = f/weight
    return out, dict(depth=float(z0-(low if low is not None else out.min())), seconds=float(stop if stop is not None else t),
                     force=float(load.max()), short=bool(level > .97*8.9*weight or fall(level) > depth*1.15))


def takeoff(st, speed, travel, thigh, shin, foot):
    """踏み切り：travel m 押す間に speed m/秒 へ上げるのに要る力と、出せる力の比（1 を越えると、その高さは跳べない）"""
    need = st.mass*(G+speed**2/(2*max(travel, .02)))
    full = thigh+shin
    L = np.clip(full-np.linspace(travel, .01, 20), .45*full, .998*full)
    bend = np.pi-np.arccos(np.clip((thigh**2+shin**2-L**2)/(2*thigh*shin), -1, 1))
    w = np.linspace(.2, 1., 20)*speed/np.maximum(full*.5*np.sin(bend/2), .05)
    can = st.leg(bend, thigh, shin, foot)*shorten(.5*w, 20.)
    return dict(need=float(need), can=float(can.mean()), ratio=float(need/can.mean()))
