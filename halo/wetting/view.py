# Copyright (c) 2027 Lida
"""共通描画器に接触面付きの滴を送る。キャッシュと動的計算で共用。"""
import numpy as np
from ..core.geom import Material,Part,normals
from .runtime import unit
from .contact import shape


def sphere(rings,sides):
    a = np.arange(sides)*2*np.pi/sides
    b = np.linspace(.0,np.pi,rings+1)[:,None]
    base = np.stack(np.broadcast_arrays(np.sin(b)*np.cos(a),np.sin(b)*np.sin(a),np.cos(b)),2)
    i = np.arange(rings*sides)
    j = i+1-(i%sides==sides-1)*sides
    return base.reshape(-1,3),np.concatenate([np.stack((i,i+sides,j),1),
                                             np.stack((j,i+sides,j+sides),1)])


def geometry(frame,ids,base):
    """世界座標、上向きと流れの向きで各滴の接触線を回す。"""
    normal = frame.normal[ids].astype(float)
    down = frame.down[ids]
    right = np.cross(normal,down)
    fallback = np.where((abs(normal[:,2:])>.98),[0.,1.,0.],[0.,0.,1.])
    right = unit(np.where((right**2).sum(1,keepdims=True)>1e-14,right,np.cross(fallback,normal)))
    up = np.cross(normal,right)
    x,y,z = base.T
    a,h = frame.radius[ids,None],frame.height[ids,None]
    X,Y,Z = shape(x,y,z,a,h,frame.front[ids,None],frame.back[ids,None],frame.stretch[ids,None])
    flying = frame.air[ids]>0
    X[flying],Y[flying],Z[flying] = x*a[flying],y*a[flying],z*a[flying]
    q = np.clip(1.+frame.oscillation[ids,None],.63,1.45)
    v = np.stack((X/np.sqrt(q),Y/np.sqrt(q),Z*q),2)
    return frame.center[ids,None]+v@np.stack((right,up,normal),1)


def upload(R,name,v,t,col,alpha=1.):
    mat = Material(name,(1,1,1),role="flat",vcol=True,shadow=False,ink=0.,alpha=alpha,double=False)
    part = Part(name,v,t,[mat])
    part.col = col
    if name in R.mesh: R.mesh[name][1]["c"][:,:3] = col
    R.add(part,skip_weld=True,recalc_normals=False)
    R.show(name,True)


def revolve(section,sides=32):
    """軸方向の断面列を閉じた回転面へ。半径0の両端では頂点を共有する。"""
    axis = unit(section[-1,:3]-section[0,:3])
    ref = [0.,0.,1.] if abs(axis[2])<.95 else [1.,0.,0.]
    x = unit(np.cross(ref,axis))
    y = np.cross(axis,x)
    a = np.arange(sides)*2*np.pi/sides
    wheel = np.cos(a[:,None])*x+np.sin(a[:,None])*y
    v = section[:,None,:3]+section[:,None,3:]*wheel
    i = np.arange(sides*(len(section)-1))
    j = i+1-(i%sides==sides-1)*sides
    t = np.vstack((np.stack((i,j,i+sides),1),np.stack((j,j+sides,i+sides),1)))
    last = v.size//3-sides
    t[t<sides] = 0
    t[t>=last] = last
    t = t[(np.diff(np.sort(t,axis=1),axis=1)>0).all(1)]
    return v.reshape(-1,3),t.astype(np.int32)


def reflection(n,v,eye):
    direction = unit(np.asarray(eye)-v)
    cosine = np.clip((n*direction).sum(1),0,1)
    refl = 2*cosine[:,None]*n-direction
    fresnel = .02+.98*(1.-cosine)**5
    glint = np.maximum(0,refl@unit([-.61,-.46,.64]))**14
    light = np.maximum(0,refl@unit([.24,.91,.39]))**8
    edge = np.maximum(0,refl@unit([.62,.49,-.61]))**4
    color = np.array([.023,.095,.129])*(.55+.45*cosine[:,None])
    color += (fresnel+.54*edge+.16*light)[:,None]*[.39,.76,.93]
    return color+glint[:,None]*[2.5,2.55,2.62]


class Overlay:
    """既存の Renderer の draw 前にも使用できる。上限を超えた場合は大滴優先。"""
    def __init__(self,capacity=64,detail=False,name="wetting.drops"):
        self.capacity,self.name = capacity,name
        self.sides = 64 if detail else 32
        self.base,t = sphere(32,56) if detail else sphere(10,16)
        self.t = (t+len(self.base)*np.arange(capacity)[:,None,None]).reshape(-1,3).astype(np.int32)
        self.v = np.zeros((capacity*len(self.base),3))
        self.col = self.v.copy()
        self.necks = set()

    def update(self,R,frame,eye):
        for name in self.necks: R.show(name,False)
        self.necks.clear()
        if frame.bridges is not None:
            for k,section in enumerate(frame.bridges[:self.capacity]):
                name = f"{self.name}.neck.{len(section)}.{k}"
                v,t = revolve(section,self.sides)
                upload(R,name,v,t,reflection(normals(v,t),v,eye),.90)
                self.necks.add(name)
        ids = np.flatnonzero((frame.mass>0)&(frame.radius>1.e-6))
        if len(ids)>self.capacity: ids = ids[np.argsort(-frame.mass[ids])[:self.capacity]]
        if not len(ids):
            R.show(self.name,False)
            return 0
        v = geometry(frame,ids,self.base).reshape(-1,3)
        n = normals(v,self.t[:len(ids)*len(self.t)//self.capacity])
        self.col[:len(v)] = reflection(n,v,eye)
        self.v[:len(v)] = v
        self.v[len(v):] = v[0]
        upload(R,self.name,self.v,self.t,self.col,.90)
        return len(ids)


class View:
    def __init__(self,tri,size=(720,720),detail=False,capacity=64):
        from ..core.render import Renderer
        from .. import spec
        self.tri,self.size = tri,size
        self.R = Renderer()
        self.cfg = spec.normalize({})
        self.overlay = Overlay(capacity,detail)
        self.scale = None

    def draw(self,f,angle=0.,magnify=1.):
        from ..core.render import orbit,perspective
        if self.scale is None:
            pts = f.center[f.mass>0]
            if len(f.vertices) and np.ptp(f.vertices,axis=0).max()<.15:
                pts = f.vertices
            elif not len(pts): pts = f.vertices
            if not len(pts): raise ValueError("描画対象がありません")
            self.focus = (pts.min(0)+pts.max(0))*.5
            self.scale = max(.036 if len(f.vertices) else .008,float(np.ptp(pts,axis=0).max()))
            self.panel = len(f.vertices) and np.ptp(f.vertices,axis=0).max()<.15
        if self.panel:
            eye,view = orbit(self.focus,angle,65.,self.scale*1.90)
        else:
            eye,view = orbit(self.focus,angle,12.,self.scale*2.2)
        if len(self.tri):
            v = f.vertices
            wet = np.zeros(len(v))
            # 膜厚に応じた濡れ色。カメラの奥行きに沿う落ち着いた地色。
            a,b,c = v[self.tri].transpose(1,0,2)
            area = np.linalg.norm(np.cross(b-a,c-a),axis=1)*.5
            depth = f.film/np.maximum(1.e-18,997.*area)
            # 面で集計した膜厚を頂点に写す。
            np.maximum.at(wet,self.tri.ravel(),np.repeat(depth,3))
            coord = (v-self.focus)/self.scale
            k = (.85+.37*coord[:,1]-.32*coord[:,0])*(1.-.58*np.sqrt(np.clip(wet/.000025,0,1)))
            if not self.panel: k *= .57+.43*np.maximum(0,normals(v,self.tri)@unit([-.4,-.72,.58]))
            upload(self.R,"wetting.surface",v,self.tri,k[:,None]*[.17,.33,.40])
        if magnify!=1.:
            from dataclasses import replace
            f = replace(f,radius=f.radius*magnify,height=f.height*magnify)
        self.overlay.update(self.R,f,eye)
        near = min(.03,self.scale*.1)
        return self.R.frame(view,perspective(32,self.size[0]/self.size[1],near=near),self.cfg["world"]["sky"],
                            dict(self.cfg["look"],preset="toon"),self.size,ss=1,focus=self.focus,radius=1.)
