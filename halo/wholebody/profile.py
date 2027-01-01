# Copyright (c) 2027 Lida
"""柄の断面と、手の肌の頂点・辺の最近点。手首基準、m。"""
import numpy as np
from .contact import dot
from ..core.plane import cross2
from ..move.tools import unit


class Profile:
    """円、または原点を内部に含む凸多角形。辺を順に指定する。"""
    def __init__(self,radius,outline):
        self.vertices = None
        if outline is None:
            if not np.isscalar(radius) or not 0 < radius < np.inf:
                raise ValueError("柄の半径は正の有限値です")
            self.depth = self.radius = float(radius)
            return
        p = np.asarray(outline,float)
        if radius is not None or p.ndim!=2 or p.shape[1]!=2 or len(p)<3 or not np.isfinite(p).all():
            raise ValueError("半径または断面の頂点列の一方を指定してください")
        if cross2(p,np.roll(p,-1,axis=0)).sum()<0:
            p = p[::-1]
        v = np.roll(p,-1,axis=0)-p
        n = unit(np.stack([v[:,1],-v[:,0]],axis=1))
        wall = dot(p,n)
        if (len(np.unique(p,axis=0))!=len(p) or np.any(wall<=1.e-7) or np.any(p@n.T>wall+1.e-10)
                or np.any(cross2(v,np.roll(v,-1,axis=0))<=1.e-12)):
            raise ValueError("断面は原点を囲む凸多角形を一周、重複なしで指定してください")
        self.vertices,self.v,self.n,self.wall = p,v,n,wall
        self.depth = float(-p[:,1].min())
        self.radius = None

    def nearest(self,x,a,b):
        """断面の点と線分から外周までの距離、各線分の最近点の比率。"""
        u = x[:,a]
        v = x[:,b]-u
        vv = np.maximum(dot(v,v),1.e-20)
        if self.vertices is None:
            t = np.clip(-dot(u,v)/vv,0.,1.)
            y = u+t[...,None]*v
            return np.sqrt(dot(x,x))-self.radius,np.sqrt(dot(y,y))-self.radius,t

        # 非交差なら最短距離は肌の頂点対柄の辺、または柄の角対肌の辺。
        # 両端が外にある辺の通り抜けは、各半平面へ入る・出る比率で調べる。
        d = np.full(x.shape[:2],np.inf)
        e = np.full(u.shape[:2],np.inf)
        t = np.zeros_like(e)
        inside = np.full_like(d,-np.inf)
        lo,hi = np.zeros_like(e),np.ones_like(e)
        for corner,edge,n,c in zip(self.vertices,self.v,self.n,self.wall):
            w = x-corner
            k = np.clip((w@edge)/(edge@edge),0.,1.)
            y = w-k[...,None]*edge
            d = np.minimum(d,dot(y,y))
            k = np.clip(dot(corner-u,v)/vv,0.,1.)
            y = u+k[...,None]*v-corner
            r = dot(y,y)
            t = np.where(r<e,k,t)
            e = np.minimum(e,r)
            h = x@n-c
            inside = np.maximum(inside,h)
            p = h[:,a]
            slope = h[:,b]-p
            cut = -p/np.where(abs(slope)>1.e-15,slope,1.)
            lo = np.where(slope< -1.e-15,np.maximum(lo,cut),lo)
            hi = np.where(slope>1.e-15,np.minimum(hi,cut),hi)
            hi[(abs(slope)<=1.e-15)&(p>0.)] = -1.
        through = (hi>=lo)&(inside[:,a]>0.)&(inside[:,b]>0.)
        t = np.where(through,(lo+hi)*.5,t)
        e = np.sqrt(e)
        if through.any():
            y = u[through]+t[through,None]*v[through]
            e[through] = (y@self.n.T-self.wall).max(1)
        return np.where(inside<0.,inside,np.sqrt(d)),e,t

    def normal(self,x):
        if self.vertices is None:
            return unit(x)
        w = x[...,None,:]-self.vertices
        k = np.clip(dot(w,self.v)/dot(self.v,self.v),0.,1.)
        diff = w-k[...,None]*self.v
        i = dot(diff,diff).argmin(-1)
        near = np.take_along_axis(diff,i[...,None,None],axis=-2)[...,0,:]
        return np.where((dot(near,near)<1.e-20)[...,None],self.n[i],unit(near))
