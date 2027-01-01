# Copyright (c) 2026 Lida
"""VX38 的を追って曲がる道。斜めに撃ち出した弾が、向きを変えながら決まった時刻に的へ着く。

    keys = way([0,0,1], [2,0,4], [0,-8,1], .9)

比例航法を、残り時間で書いた形。今の速さのまま進んだときの外れ（ZEM）を、残り時間の2乗で割って曲げる。
撃ち出しが横を向いているほど、大きくふくらんで回り込む。結果は keys（[秒,x,y,z]）なので、
粒は "follow":1、線は "trace" を足すと、同じ道を通る。"""
import numpy as np


def way(start, launch, target, seconds, gain=3., wobble=0., phase=0., n=40):
    """start から launch（m/秒）で撃ち出し、seconds 秒後に target へ着く keys。target は [x,y,z] か、秒から位置を返す関数"""
    if not seconds > 0 or gain < 2:
        raise ValueError("way：seconds は正、gain は 2 以上（小さいほど、終わり際に急に曲がる）")
    aim = target if callable(target) else lambda t: np.asarray(target, float)
    p, v, m = np.asarray(start, float).copy(), np.asarray(launch, float).copy(), n*24
    dt, out = seconds/m, [p.copy()]
    for i in range(m):
        t = i*dt
        left = seconds-t
        x = min(dt, .002)
        drift = (np.asarray(aim(t+x), float)-aim(t))/x if callable(target) else 0.
        miss = aim(t)+drift*left-p-v*left                      # このまま進んだときの外れ
        old = v.copy()
        v += gain*miss/max(left, 3*dt)**2*dt
        p += (old+v)*.5*dt
        out.append(p.copy())
    out = np.array(out)
    end = np.asarray(aim(seconds), float)
    u = np.linspace(0, 1, m+1)[:, None]
    out += (end-out[-1])*u**8                                  # 刻みの丸めで残る数 mm を、終わりだけで合わせる
    if wobble:                                                 # 道のまわりを巻く。両端では0
        w = np.gradient(out, axis=0)
        w /= np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-9)
        side = np.cross(w, [0, 0, 1.])
        side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-9)
        a = 2*np.pi*(1.4*u+phase)
        out += wobble*np.sin(np.pi*u)*(side*np.cos(a)+np.cross(side, w)*np.sin(a))
    pick = np.rint(np.linspace(0, m, n+1)).astype(int)
    return [[round(float(seconds*i/m), 4), *(round(float(c), 4) for c in out[i])] for i in pick]
