"""撮影時の木の投影と遮蔽。揺れの上限は風のむらの計算誤差に依存させない。"""
from copy import copy
import math

import numpy as np

from .. import spec


def check(world,kinds):
    """編集前の原文と正規化後のどちらでも、木が岩を隠す場合を含めて調べる。"""
    wind = spec.table("world.wind",spec.WIND,world.get("wind"))
    return wind if wind["speed"]>0 else None


def settings(stage,motion):
    """Stage.draw と同じく、撮影の風を優先。追従は1カット。"""
    shots = getattr(motion,"shots",None) or [{}]
    if len(shots)!=1:
        raise ValueError("木や岩の画角には1カットを指定してください")
    shot = shots[0]
    world = getattr(stage,"spec",{}).get("world",{})
    return check(shot if shot.get("wind") else world,("tree","rock"))


def _constants(wind):
    # core.render.Renderer.frame と同じ浮動小数点定数。
    a = math.radians(wind["yaw"])
    d = np.array([-math.sin(a),math.cos(a)],np.float32)
    z = np.float32(min((wind["speed"]/8)**1.3,2.6))
    return d,np.array([-d[1],d[0]]),z,np.float32(wind["gust"])


def _packed(part,ids):
    data = part.wind[ids]
    if data.shape!=(len(data),4) or not np.isfinite(data).all():
        raise ValueError("草木の頂点ごとの風の係数を確認してください "+part.name)
    return np.rint(np.clip(data,0,1)*255).astype(np.float32).T


def _smooth(t):
    t = np.clip(t,0,1)
    return t*t*(3-2*t)


def envelope(part,ids,wind):
    """指定した木の全時刻に対する外接箱の下端・上端。配置自体は変えない。"""
    v = part.V[ids]
    if not wind or part.wind is None or part.W:
        return v
    x,y,phase,_ = _packed(part,ids)
    if np.any((phase<128)&(x>0)):
        raise ValueError("足元で倒れる草木を大木として検査できません")
    d,e,z,g = _constants(wind)
    # vn は0〜1、sin は−1〜1。最も強い荷重と葉のはためきを各軸に見込む。
    load = z*(1+1.1*g)
    bend = -1.25*math.expm1(-1.55*load/1.25)
    leaf = (y/255)*(.008+.030*min(load,1.6))*_smooth(z/.12)
    delta = (x[:,None]/510)*(abs(d)*bend+abs(e)*.22*load)
    pad = np.column_stack((delta,np.zeros(len(x))))+leaf[:,None]
    pad += 4*np.finfo("f").eps*(1+np.abs(v))
    lo = v-pad
    lo[:,2] -= (x/510)*bend*bend*.42
    return np.stack((lo.min(0),(v+pad).max(0)))


def vertices(part,wind,f,fps,*,source=None,ids=None):
    """engine/shaders.hlsl の blowAt の風成分。f は準備を含む元のコマ。"""
    points = part.V if source is None else source
    if ids is not None:
        points = points[ids]
    if not wind or part.wind is None or part.W:
        return points
    from ..vfx.body import _value_noise
    v = np.array(points,dtype=np.float32,copy=True)
    d,e,z,g = _constants(wind)
    t = np.float32(f/fps)
    x,y,phase,w = _packed(part,slice(None) if ids is None else ids)
    ph = (phase%128)*.0495
    freq = np.where(phase>127,np.float32(1.5),np.float32(4.6))
    b = x/510
    load = z
    if g:
        xyz = np.empty_like(v)
        xyz[:,:2] = v[:,:2]*.09-d*t*(.35+.55*z)
        xyz[:,2] = t*.12
        load = z*(1+g*(2.2*_value_noise(xyz)-1.1))
    q = load*(1+.38*np.sin(t*freq+ph)+.17*np.sin(t*freq*1.71+ph*2.3))
    q = 1.25*(1-np.exp(-np.maximum(q,0)/1.25))
    side = b*load*.22*np.sin(t*freq*.83+ph*3)
    v[:,:2] += d*(b*q)[:,None]+e*side[:,None]
    v[:,2] -= b*q*q*.42
    if y.any():
        lp = w*.02464
        leaf = np.column_stack((np.sin(t*6.7+lp),np.sin(t*7.9+lp*1.7),np.sin(t*5.9+lp*2.9)))
        v += leaf*((y/255)*(.008+.030*np.minimum(load,1.6))*_smooth(z/.12))[:,None]
    if not np.isfinite(v).all():
        raise ValueError("風で動く頂点の座標を確認してください "+part.name)
    return v


def scene(om,stage,motion):
    """静物用の光線検査に元の木を残さず、対象と遮る側で同じ頂点を使う。"""
    frames = om.Frames(stage,motion)
    wind = settings(stage,motion)
    if wind:
        parts = [p for p in frames.still+frames.moving if p.wind is not None and not p.W]
        names = {p.name for p in parts}
        if len(names)!=len(parts):
            raise ValueError("風で動く背景の部品名が重複しています")
        frames.moving.extend(p for p in frames.still if p.name in names)
        frames.still = [p for p in frames.still if p.name not in names]

        def moved(t):
            result = dict(stage.world.update(t))
            f = round(t*motion.fps)
            for p in parts:
                result[p.name] = vertices(p,wind,f,motion.fps,source=result.get(p.name))
            return result

        frames.stage = copy(stage)
        frames.stage.world = copy(stage.world)
        frames.stage.world.update = moved
    return om.Scene(frames)
