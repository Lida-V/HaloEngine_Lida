# Copyright (c) 2026 Lida
"""河口と上流の水位境界、沖から来るうねり。静止した地形から係数を一度だけ作る。"""
import math
import numpy as np
from .landform import level
from ..core.geom import ss


class Boundary:
    def __init__(self,sim,profile,river=None):
        x,y=sim.x,sim.y
        z=level(profile,y)-sim.base
        if river is not None:
            surface,edge=river.flow(x,y,sim.bounds)
            z=np.where(river.project(x,y)[2]<.6,surface-sim.base,-1.)
        sim.initial[:]=np.maximum(z,0.)
        d=(y-sim.bounds[1])/sim.bounds[2]
        # 端の数セルを貯水域として使う。川は上流から補給し、下流の流出を許す。
        relax=.31*(1-ss(0,.09,np.minimum(d,1-d))) if profile!="coast" else .26*ss(.81,.99,d)
        if river is not None:relax=edge
        if profile=="coast":
            # 斜めの2つの周期を合成。沖から浅くなるにつれ波速と波長は浅水計算側で変わる。
            phase=.36*x+.39*np.sin(.73*x+sim.seed)
            wave=phase+1.04*y
            sim.initial[:]=np.maximum(0.,z+ss(-.09,.29,z)*(.145*np.sin(wave)+.062*np.cos(1.71*y-.52*x)))
            a=.153*np.sin(phase)
            b=.153*np.cos(phase)
            c=.059*np.cos(.82*x+sim.seed)
        else:
            a=b=c=np.zeros_like(z)
        self.field=np.ascontiguousarray(np.stack((relax,z,a,b,c),2))

    @staticmethod
    def weights(t):
        return math.cos(t*2.73),math.sin(t*2.73),math.sin(t*4.13+.8)

    def force(self,s,t):
        r,z,a,b,c=np.moveaxis(self.field,2,0)
        p,q,w=self.weights(t)
        target=np.maximum(0.,z+a*p+b*q+c*w)
        s.h+=r*(target-s.h)


def advect(s,dx):
    """急流と浅瀬の白泡。水深に対する速度と、流量が集中する場所で被覆率を求める。"""
    u,v=s.qx,s.qy
    a,b=u[:,:-1],u[:,1:]
    c,d=v[:-1],v[1:]
    h=np.maximum(s.h,.022)
    vx,vy=(a+b)*(.5/h),(c+d)*(.5/h)
    froude2=(vx*vx+vy*vy)/(9.80665*h)
    squeeze=np.maximum(0.,a-b+c-d)/(dx*h)
    from scipy.ndimage import map_coordinates
    y,x=np.ogrid[:h.shape[0],:h.shape[1]]
    upstream=map_coordinates(s.suds,[y-vy/(60*dx),x-vx/(60*dx)],order=1,mode="nearest")
    source=np.clip(.36*froude2+.21*squeeze-.023,0.,.94)
    s.suds=ss(.003,.032,s.h)*np.maximum(.973*upstream,source)
