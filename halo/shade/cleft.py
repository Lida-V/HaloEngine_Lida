# Copyright (c) 2027 Lida
"""向かい合う肌の近接陰影を surface シェーダーの線形頂点色に渡す。"""
import numpy as np
from ..core.geom import Tree


def occlusion(x,tri,ids,scale):
    """胸郭座標で左右の地平線を標本化。遠い面、後ろの面は陰を作らない。"""
    if not len(ids): return np.empty(0)
    p = x[ids]
    # 実際の対向面への距離と仰角。左右2方向、4仰角に上下の散らしを入れる。
    a = np.radians([9,22,37,55])
    directions = np.array([[np.sin(t),s*np.cos(t),z] for s in (-1,1)
                           for t in a for z in (-.22,0.,.22)])
    directions /= np.linalg.norm(directions,axis=1,keepdims=True)
    origin = p[:,None]+[.000065*scale,0.,0.]
    length,index = Tree(x,tri).ray(origin,directions,maxd=.038*scale)
    # 同じ側の斜面を拾うと、開いたときにも広い赤黒い影が残る。
    side = origin[:,:,1]
    end = side+directions[:,1]*np.minimum(length,.04*scale)
    across = np.clip(.5-side*directions[:,1]/(.002*scale),0.,1.)
    opposite = np.clip(.5+end*np.sign(directions[:,1])/(.002*scale),0.,1.)
    visibility = np.where(index>=0,np.exp(-length/(.018*scale)),0.)*across*opposite
    return np.clip(visibility.sum(1)/12.,0.,1.)


def apply(rgb,amount,style):
    # トゥーンでも境界は補間。赤より緑・青の減衰を大きくする。
    u = np.clip(amount,0.,1.)
    soft = u*u*(3.-2.*u)
    return rgb*np.exp(-(u+(soft-u)*style*.25)[:,None]*[.90,1.57,1.38])
