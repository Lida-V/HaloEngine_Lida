# Copyright (c) 2026 Lida
"""VX35 効果を地形になじませる。

層の項目
  drape: {"height": m}   地面に沿わせる。床の弧（魔法陣・ひび・跡）は、描き終えた地面の奥行きへ模様を貼る。height は貼る厚み。
                         ほかの層は、地面の高さの差だけ上下へずらす。height は、ずれが消える高さ
  gust:  {power,reach,speed,width,lay,hold,recover,swirl,dir,delay}
                         層の始まりから外へ走る風。草がなびき、lay の分だけ倒れて残り、recover 秒で起きる
配置の "ground": true で全部の層、false でどの層も地面に沿わせない。書かなければ drape のある層だけ。
時刻だけで決まるので、巻き戻しても同じ絵になる。地面の高さは場面（world.height）から読む。"""
import ctypes
import numpy as np
from .sim import origin, play_time

THICK, FADE = .35, 1.2                      # height の既定（床の弧、ほか）
STEP, MOST = .30, 15                        # 床の弧を幅の向きに割る長さ m と、上限の本数
AIR = 1.                                    # 地面からこれより高い所に置いた効果は、地面とみなさない m
GUSTS = 6                                   # 1コマに効く風の数。hlsl の gust と同じ
GUST = dict(power=((0, 6), 1.5), reach=((.1, 40), 4.), speed=((.1, 80), 9.), width=((.05, 10), .9), lay=((0, 1), 0.),
            hold=((0, 60), 1.), recover=((.01, 60), 2.5), swirl=((-3, 3), 0.), delay=((0, 30), 0.))


def check(q, path):
    from . import number, fields
    if "drape" in q:
        if not isinstance(q["drape"], dict):
            raise ValueError(f'{path}.drape は {{"height": m}}')
        fields(q["drape"], dict(height=(.02, 20)), [], path+".drape")
    if "gust" in q:
        g = q["gust"]
        if not isinstance(g, dict):
            raise ValueError(f"{path}.gust は {' / '.join(GUST)} / dir の組")
        fields(g, {k: v for k, (v, _) in GUST.items()}, ["dir"], path+".gust")
        d = g.get("dir")
        if d is not None and not (isinstance(d, list) and len(d) == 2 and all(number(x, -1, 1) for x in d)):
            raise ValueError(f"{path}.gust.dir は風の向き [x,y]、それぞれ -1〜1（省くと外向き）")


class Land:
    """1つの場面の地面。height は x,y（配列）→ 高さ m"""
    def __init__(s, height):
        s.read, s.kept = height, {}

    def height(s, x, y):
        """同じ場所を続けて聞かれたら、前の答えを返す（止まっている魔法陣は毎コマ同じ所を読む）"""
        a = np.stack([np.asarray(x, float).ravel(), np.asarray(y, float).ravel()])
        key = a.tobytes()
        got = s.kept.pop(key, None)
        if got is None:
            got = np.broadcast_to(np.asarray(s.read(a[0], a[1]), float), a.shape[1:]).copy()
            while len(s.kept) >= 48:
                s.kept.pop(next(iter(s.kept)))
        s.kept[key] = got
        return got.reshape(np.shape(x))

    def wants(s, q, ground, at, scale):
        """この層を沿わせるか"""
        if ground is False or q["type"] in ("gas", "body", "shell") or ("drape" not in q and not ground):
            return False
        o = origin(q, 0)
        o = o if o.ndim == 1 else o[0]
        p = np.asarray(at, float)+o*scale
        return abs(p[2]-float(s.height(p[0], p[1]))) < AIR

    def fit(s, q, params, data, ground=None):
        """描く直前の層を地面へ沿わせる → (params, data)"""
        from .tie import ground as floor
        at, scale = params[0, :3].astype(float), float(params[0, 3])
        if params[1, 3] or not s.wants(q, ground, at, scale):
            return params, data
        deep = q.get("drape", {}).get("height")
        if q["type"] == "arc" and floor(q) and params[11, 3] <= 0:      # 歪ませる層は、面のまま浮かせる
            return s.paint(params, data, at, scale, deep or THICK)
        return params, s.lift(params, data, at, scale, deep or FADE)

    def paint(s, params, data, at, scale, thick):
        """床の弧を、地面へ貼る升へ割る"""
        wide = np.linalg.norm(data[:, 2:, :3]-data[:, :2, :3], axis=2).max(1)
        x = data[wide > 1e-6]
        if not len(x):
            return params, data
        K = int(np.clip(np.ceil(wide.max()*scale/STEP), 1, min(MOST, max(1, 90000//len(x)))))
        n = len(x)
        out = np.repeat(x, K, 0)
        k = np.tile(np.arange(K), n)[:, None, None]
        a, c = np.repeat(x[:, :2, :3], K, 0), np.repeat(x[:, 2:, :3], K, 0)
        out[:, :2, :3], out[:, 2:, :3] = a+(c-a)*(k/K), a+(c-a)*((k+1)/K)
        xy = at[:2]+out[..., :2].astype(float)*scale
        out[..., 2] = (s.height(xy[..., 0], xy[..., 1])-at[2])/scale
        out[:, 2, 3] = -(4+k[:, 0, 0]+16*K)
        params = params.copy()
        params[4, 3] = -thick/scale                                  # 負は「地面へ貼る」の印。厚み m
        return params, np.ascontiguousarray(out, np.float32)

    def lift(s, params, data, at, scale, fade):
        """粒・線・立った弧を、地面の高さの差だけ動かす。高い所ほど動かさない"""
        out = data.copy()
        mode = out[:, 2, 3]
        rows = [np.ones(len(out), bool)]+[np.zeros(len(out), bool)]*3
        if len(params) not in (20, 23):                                          # 立体の粒は、置く点だけ
            rows[1] = (mode > 2.5) | (mode < 0)
            rows[2] = rows[3] = mode < 0
        base = float(s.height(at[0], at[1]))
        for i, take in enumerate(rows):
            if not take.any():
                continue
            p = at+out[take, i, :3].astype(float)*scale
            d = s.height(p[:, 0], p[:, 1])-base
            z = p[:, 2]-base
            k = np.clip(z/fade, 0, 1)
            new = np.maximum(z+d*(1-k*k*(3-2*k)), d+np.minimum(z, .25*np.abs(z)))      # 坂の上側でも、地面の下へは入れない
            out[take, i, 2] = (base+new-at[2])/scale
        return np.ascontiguousarray(out)


def value(g, k):
    return g.get(k, GUST[k][1])


def last(design):
    """風が草に効き終わる時刻（秒）。効果が消えたあとも、倒れた草はゆっくり起きる"""
    end = 0.
    for q in design["layers"]:
        g = q.get("gust")
        if g and q.get("enabled", True) and not q.get("muted"):
            v = lambda k: value(g, k)
            end = max(end, q.get("start", 0)+v("delay")+max((v("reach")+7*v("width"))/v("speed"), v("hold")+v("recover") if v("lay") else 0))
    return end


def gusts(design, t, spot, scale=1.):
    """この瞬間の風 → 12個ずつの並び。spot は層の原点 → 世界の点"""
    out = []
    length = design["frames"]/design["fps"]
    now = play_time(design, min(t, length))+max(0., t-length)
    for q in design["layers"]:
        g = q.get("gust")
        if not g or not q.get("enabled", True) or q.get("muted"):
            continue
        v = lambda k: value(g, k)
        u = now-q.get("start", 0)-v("delay")
        if u < 0:
            continue
        reach, width = v("reach")*scale, v("width")*scale
        front = v("speed")*scale*u
        x = np.clip((u-v("hold"))/v("recover"), 0, 1)
        lay = v("lay")*(1-x*x*(3-2*x))
        if front > reach+7*width and lay <= 0:
            continue
        o = origin(q, max(0., now-q.get("start", 0)))
        c = spot(o if np.ndim(o) == 1 else o[-1])
        out.append([*c, reach, front, v("power"), lay, width, *(g.get("dir") or [0, 0]), v("swirl"), .8+.6*reach])
    return out


def bind(renderer, rows):
    """このコマの風を、草の揺れへ渡す。無ければ外す"""
    d = renderer.d
    rows = sorted(rows, key=lambda r: -(r[5]*np.exp(-max(0., r[4]-r[3])/r[7])+r[6]))[:GUSTS]
    if not rows and not getattr(renderer, "_gusty", False):
        return
    if not hasattr(d, "hr_gust"):
        from ..core.gpu import lack
        raise RuntimeError(lack("草をなびかせる風", "engine/build.cmd で更新したDLLが必要です"))
    a = np.zeros((1+3*GUSTS, 4), np.float32)
    a[0, 0] = len(rows)
    if rows:
        a[1:1+3*len(rows)] = np.reshape(rows, (-1, 4))
    d.hr_gust.argtypes = [ctypes.c_void_p]
    if not d.hr_gust(a.ctypes.data):
        raise RuntimeError(renderer._err())
    renderer._gusty = bool(rows)
