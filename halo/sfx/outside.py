# Copyright (c) 2026 Lida
"""操作中のゲームの環境音。動画（ambience.py）と同じ計算で、風と葉ずれの継ぎ目の無い輪を起動時にメモリーへ作る。

輪はその場面の平均の風で作る。操作中は、髪と布を揺らしている風の強さと、視点から木までの近さで大きさだけを変える。
"""
import numpy as np
from . import ambience
from .common import SR

FADE = int(.6*SR)
LONG = 2**19-FADE       # 約10秒。重ねるぶんを足して2のべき乗にすると、計算が半分で済む


def ring(x):
    """終わりを始まりへ重ねて、継ぎ目を無くす"""
    u = np.arange(FADE)/FADE*np.pi/2
    y = x[:LONG].copy()
    y[:FADE] = x[:FADE]*np.sin(u)[:, None]+x[LONG:LONG+FADE]*np.cos(u)[:, None]
    return y


class Outside:
    def __init__(s, world, spec, place=None, eye=(0., 0.), seed=1):
        (speed, gust), kinds = ambience.AROUND.get(place, ((0., .5), ()))
        s.trees = [dict(pos=(o["x"], o["y"]), leaf=ambience.TREES[o["type"]][0], height=ambience.TREES[o["type"]][1]*o.get("scale", 1.))
                   for o in getattr(world, "objects", ()) if o.get("type") in ambience.TREES]
        s.eye = np.asarray(eye, float)[:2]
        near = [dict(p, pos=(p["pos"][0]+s.eye[0], p["pos"][1]+s.eye[1])) for p in ambience.scatter(seed+1, "草", 24, 2, 18, .5)]
        s.plants = s.trees+(near if getattr(getattr(world, "ground", None), "type", None) == "grass" else [])
        if not s.plants:
            for i, (leaf, count, a, b, h) in enumerate(kinds):
                s.plants += [dict(p, pos=(p["pos"][0]+s.eye[0], p["pos"][1]+s.eye[1])) for p in ambience.scatter(seed+2+i, leaf, count, a, b, h)]
        given = (spec or {}).get("wind")
        s.given = bool(given and given.get("speed"))                     # 場面に風があれば、ゲームが渡すその刻みの風を使う
        s.wind = given if s.given else dict(speed=speed, gust=gust, yaw=60) if speed else None
        s.seed = seed
        if s.wind:
            s.mean = max(.5, float(np.mean(s._speed(np.arange(0, 60, .1)))))
        s.home = s._near(s.eye)

    def __bool__(s): return s.wind is not None

    def _speed(s, t):
        from ..move.sway import wind_at
        return np.linalg.norm(wind_at(s.wind, np.atleast_1d(np.asarray(t, float))), axis=1)

    def _near(s, eye):
        """木がどれだけ近いか（音の力の和）。木の無い所は、まわりの草木が一緒に付いて来るとみなす"""
        if not s.trees:
            return 1.
        if not hasattr(s, "_at"):
            s._at = np.array([(*p["pos"], .45*p["height"], p["height"]/8) for p in s.trees], float)
        d = ((s._at[:, :2]-eye)**2).sum(1)+s._at[:, 2]**2
        return float((s._at[:, 3]/d).sum())+.004                         # .004 は遠くの草木のぶん

    def waves(s):
        """→ (wind, leaves) の輪。ゲームの輪は1本なので左右をまとめ、片側の大きさを動画とそろえる"""
        n = LONG+FADE
        t = np.arange(0, n/SR+10, .1)
        v = np.full(len(t), s.mean)
        air = ring(ambience.breeze(s.seed, n, np.full(n//ambience.STEP+2, s.mean)))
        far = lambda q: (s.eye, np.array([1., 0.]))
        leaves = ring(ambience.bed(s.seed, n/SR, t, v, s.plants, far, air=False))
        beat = [s.gains(q, float(s._speed(q)[0])) for q in np.arange(0, 30, .1)]            # 強弱も含めた大きさを、動画とそろえる
        swell = {c: np.mean([b[c]**2 for b in beat]) for c in ("wind", "leaves")}
        both = np.sqrt(swell["wind"]*(air**2).mean()+swell["leaves"]*(leaves**2).mean())
        k = float(ambience.level(np.full(8, both)).max())/max(both, 1e-12)
        one = lambda x: np.ascontiguousarray(x.mean(1)*k*np.sqrt(2*(x**2).mean())/max(np.sqrt((x.mean(1)**2).mean()), 1e-12), np.float32)
        return dict(wind=one(air), leaves=one(leaves))

    def gains(s, t, speed, eye=None):
        """その刻みの風（m/秒）と視点から、輪の大きさ"""
        w = speed if s.given else float(s._speed(t)[0])
        close = 1. if eye is None or not s.trees else (s._near(np.asarray(eye, float)[:2])/s.home)**.5
        blow = max(0., w-ambience.CALM)/max(.15, s.mean-ambience.CALM)
        return dict(wind=min(4., (w/s.mean)**2), leaves=min(4., blow**2.1*close))
