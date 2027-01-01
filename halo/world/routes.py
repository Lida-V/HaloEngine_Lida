# Copyright (c) 2026 Lida
"""世界座標の通過点を川と道で共有。河川は上流からの実距離で水位を決める。"""
import math
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree
from ..spec import SpecError
from .mesh import unit,ss


def points(value,where):
    def valid(p):
        return (isinstance(p,(list,tuple)) and len(p)==2 and
                all(type(v) in (float,int) and -600<=v<=600 for v in p))
    if not isinstance(value,list) or not 2<=len(value)<=64 or not all(map(valid,value)):
        raise SpecError(f"{where}: ±600 m 内の [x,y] を2〜64点指定してください")
    d=np.linalg.norm(np.diff(np.array(value,float),axis=0),axis=1)
    if min(d)<.5 or d.sum()>400:
        raise SpecError(f"{where}: 隣の点まで0.5 m以上、全長400 m以内にしてください")
    return [list(p) for p in value]


def sample(nodes,step,width,where):
    """各点を通る自然スプラインを弧長で引き直し、折り返して岸が裏返る経路を除く。"""
    p=np.array(nodes,float)
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    spline=CubicSpline(arc,p,bc_type='natural')
    t=np.linspace(0,arc[-1],max(16,math.ceil(arc[-1]/step)*4+1))
    q=spline(t)
    length=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(q,axis=0),axis=1))]
    u=np.interp(np.linspace(0,length[-1],max(4,math.ceil(length[-1]/step)+1)),length,t)
    path=spline(u)
    tangent=unit(spline(u,1))
    d=np.linalg.norm(np.diff(path,axis=0),axis=1)
    if np.any(d<1.e-6) or np.any(np.linalg.norm(np.diff(tangent,axis=0),axis=1)*(width*.5+.45)>=d):
        raise SpecError(f"{where}: 曲がりが急です。幅を狭めるか通過点を離してください")
    return path


def river_cfg(value):
    from ..spec import table,N,E
    if not isinstance(value,dict):raise SpecError("world.river はオブジェクトで指定してください")
    rules=dict(width=N(1.,12.,3.4,"川幅 m"),grade=N(0,.06,.018,"下り勾配"),
               level=N(-40,40,0.,"中央の水位 m"),wall=E(["none","left","right","both"],"none","下流を向いた岸"),
               height=N(.38,2.4,.98,"護岸高 m"))
    cfg=table("world.river",rules,{k:v for k,v in value.items() if k!="points"})
    cfg["points"]=points(value.get("points"),"world.river.points")
    return cfg


class River:
    def __init__(self,cfg):
        self.cfg=cfg
        self.radius=cfg["width"]*.5
        self.P=sample(cfg["points"],.2,cfg["width"]+.6,"world.river.points")
        self.S=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(self.P,axis=0),axis=1))]
        self.L=self.S[-1]
        self.T=unit(np.gradient(self.P,axis=0))
        self.N=np.c_[-self.T[:,1],self.T[:,0]]  # 左岸
        self.tree=cKDTree(self.P)
        # 下流が上流の隣に戻る場合、同じ地点に別の水位を割り当てない。
        for i,group in enumerate(self.tree.query_ball_point(self.P,cfg["width"]+.6)):
            if np.max(abs(self.S[group]-self.S[i]))>1.7*(cfg["width"]+.6):
                raise SpecError("world.river.points: 川が交差、または両岸が重なっています")
        self.sides=[s for s,key in ((1,'left'),(-1,'right')) if cfg['wall'] in (key,'both')]

    def level(self,s):
        return self.cfg["level"]+(.5*self.L-s)*self.cfg["grade"]

    def at(self,s,offset=0.):
        s,offset=np.broadcast_arrays(s,offset)
        def lerp(v):return np.stack([np.interp(s,self.S,a) for a in v.T],axis=-1)
        return lerp(self.P)+offset[...,None]*unit(lerp(self.N))

    def project(self,x,y):
        xy=np.stack(np.broadcast_arrays(x,y),axis=-1)
        i=self.tree.query(xy)[1]
        r=xy-self.P[i]
        u=(r*self.T[i]).sum(-1)
        s=self.S[i]+u
        side=(r*self.N[i]).sum(-1)
        d=np.hypot(side,s-np.clip(s,0,self.L))
        return np.clip(s,0,self.L),side,d-self.radius

    def mesh_points(self):
        w=self.radius+1.
        lateral=np.linspace(-w,w,math.ceil(2*w/.19)+1)
        return self.at(self.S[:,None],lateral).reshape(-1,2)

    def carve(self,x,y,h,seed):
        from .mesh import noise
        s,side,b=self.project(x,y)
        level=self.level(s)
        bed=-.32+.054*noise(x*1.8,y*1.8,seed)+.09*np.sin(1.16*s+.61*side)
        raised=np.zeros_like(b,dtype=bool)
        for sign in self.sides:raised|=side*sign>=0
        raised&=(s>0)&(s<self.L)
        rise=np.where(raised,self.cfg['height'],.39+.08*noise(x,y,seed+3))
        top=level+rise+.075*np.maximum(0,b-1)
        wall=np.where(raised,ss(.01,.46,b),ss(-.28,1.28,b))
        valley=level+bed+(top-level-bed)*wall
        return valley+ss(1.2,9,b)*(np.maximum(h,level+.25)-valley)

    def flow(self,x,y,bounds):
        s,side,b=self.project(x,y)
        x0,y0,size,_=bounds
        edge=np.minimum.reduce((x-x0,y-y0,x0+size-x,y0+size-y))
        end=np.minimum(s,self.L-s)
        # 格子内で始まる水路と東西方向の横断の両方に給排水を設ける。
        mask=(1-ss(.1,min(1.4,size*.09),np.minimum(edge,end)))*(1-ss(0,.6,b))
        return self.level(s),.31*mask

