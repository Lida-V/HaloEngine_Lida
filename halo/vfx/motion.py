# Copyright (c) 2026 Lida
"""VX29 粒の一生に沿った、速さと色の変化。

"motion": {"speed": [[0,1],[1,.2]], "limit": 4, "inherit": .5}
  speed 進む速さの倍率（横軸は一生の割合）。limit いちばん速い時の上限 m/秒。inherit 動く発生源や親の粒の速度を、生まれた時に受け継ぐ割合
"tint": [[0,"#ffffff"],[.5,"#ff9a4a"],[1,"#402a2a"]]
  粒の色に掛ける色。白は元の色のまま。同じ層の中で、若い粒と古い粒の色が変わる"""
import re
import numpy as np

BINS = 10                                                  # 色の変化を、一生の10区切りで描き分ける


def check(q, name):
    from . import check_curve, fields
    if "motion" in q:
        m = q["motion"]
        fields(m, dict(limit=(.01, 1000), inherit=(-2, 2)), ["speed"], name+".motion")
        if "speed" in m:
            check_curve(m["speed"], (-10, 10), name+".motion.speed")
            if m["speed"][-1][0] > 1:
                raise ValueError(f"{name}.motion.speed の時刻は一生の割合 0〜1")
    if "tint" in q:
        t = q["tint"]
        if (not isinstance(t, list) or not 2 <= len(t) <= 8 or not all(isinstance(k, list) and len(k) == 2 and type(k[0]) in (int, float) and 0 <= k[0] <= 1
                and isinstance(k[1], str) and re.fullmatch("#[0-9a-fA-F]{6}", k[1]) for k in t) or any(a[0] >= b[0] for a, b in zip(t, t[1:]))):
            raise ValueError(f'{name}.tint は [一生の割合, "#RRGGBB"] を2〜8個、割合の順に')
        if "model" in q or q.get("petal"):
            raise ValueError(f"{name}.tint は立体の粒（model）と併用できません。model.vary で色を散らせます")


def begin(c, q, delay):
    """生まれる瞬間の、動く発生源の速度を足す"""
    k = q["motion"].get("inherit", 0)
    if k and "keys" in q:
        from .sim import origin
        c.v += (origin(q, np.asarray(delay)+.02)-origin(q, np.maximum(np.asarray(delay)-.02, 0)))/np.maximum(np.minimum(np.asarray(delay), .02)+.02, 1e-6)[:, None]*k


def pace(c, q, live, v, tick):
    """今の刻みの速さの倍率。v は上限で抑える"""
    m = q["motion"]
    if "limit" in m:
        size = np.linalg.norm(v, axis=1, keepdims=True)
        v *= np.minimum(1, m["limit"]/np.maximum(size, 1e-9))
    if "speed" not in m:
        return 1.
    t, k = np.asarray(m["speed"], float).T
    return np.interp((tick-c.birth[live])/c.lifetime[live], t, k)[:, None]


def _rgb(h):
    return np.array([int(h[i:i+2], 16) for i in (1, 3, 5)])/255


def tints(q):
    """区切りごとの、色を掛けた層の色"""
    t, c = [k[0] for k in q["tint"]], np.array([_rgb(k[1]) for k in q["tint"]])
    out = []
    for i in range(BINS):
        m = np.array([np.interp((i+.5)/BINS, t, c[:, a]) for a in range(3)])
        out.append(["#%02x%02x%02x" % tuple(np.rint(_rgb(x)*m*255).astype(int)) for x in q["colors"]])
    return out


def split(cloud, tick):
    """生きている粒の区切りの番号。並びは描画へ渡す行と同じ"""
    u = (tick-cloud.birth)/cloud.lifetime
    u = u[(u >= 0) & (u < 1)]
    return np.minimum((u*BINS).astype(int), BINS-1)
