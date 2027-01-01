# Copyright (c) 2026 Lida
"""歩行用の地形。原形のBVH・分割後の面と頂点は描画器が所有する。"""
import ctypes as ct
import numpy as np
from ..core.geom import ptr
from .deformation import Deformation


class Tracks:
    def __init__(self,world,renderer):
        self.world=world
        self.renderer=renderer
        self.tree=world.ground.tri
        self.part=next(p for p in world.parts if p.name=="world.ground")
        # hr_item は材質番号順に並んだ、実際に使う材質だけを登録する。
        self.mat=np.unique(self.part.mat,return_inverse=True)[1].astype(np.uint32)
        self.size=np.zeros(2,np.uint32)
        self.last=np.empty((0,8),np.float32)
        self.active=False
        self.fallback=None
        self.handle=None
        self.split=renderer.d.hr_split_ground
        self.split.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p]
        self.split.restype=ct.c_int
        self.probe=renderer.d.hr_ground_contacts
        self.probe.argtypes=[ct.c_int,ct.c_int,ct.c_void_p]
        self.probe.restype=ct.c_int
        self.few=getattr(renderer.d,"ht_ground_few",None)
        if self.few:
            self.few.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p]
            self.few.restype=ct.c_int
        self.control=np.zeros(6,np.float32)

    def update(self,prints,*,prepare=False):
        if self.fallback is not None:
            self.fallback.update(prints)
            self.active=self.fallback.active
            return
        renderer=self.renderer
        mesh,handle=renderer.mesh[self.part.name]
        changed=prepare or handle is not self.handle or not np.array_equal(self.last[:,:6],prints[:,:6])
        if not changed and np.array_equal(self.last[:,7],prints[:,7]):return
        n=len(prints)
        data=np.zeros(6+8*n,np.float32)
        if n:
            rows=data[6:].reshape(n,8)
            rows[:,:2]=prints[:,:2]
            rows[:,2]=np.sin(prints[:,2])
            rows[:,3]=np.cos(prints[:,2])
            rows[:,4:6]=prints[:,3:5]
            rows[:,6]=prints[:,5]*prints[:,7]
            data[0]=np.hypot(prints[:,3]/6,.6*prints[:,4]).max()
            data[1]=max(.003,.19*prints[:,4].min())
            span=abs(rows[:,2:4])*rows[:,4:5]/3
            data[2:4]=(rows[:,:2]-span).min(0)
            data[4:6]=(rows[:,:2]+span).max(0)
            self.bounds=data[2:6]+np.array([-1,-1,1,1])*data[0]
        renderer._bind()
        if not self.split(mesh,self.tree.h,ptr(self.mat),int(prepare or (changed and n>0)),n,ptr(data),ptr(self.size)):
            msg=renderer._err()
            if "分割範囲を超え" not in msg: raise RuntimeError(msg)
            # 容量超過時には面を欠落させず従来の分割に切り替える。
            self.fallback=Deformation(self.world)
            self.world.notes.append(msg)
            self.update(prints)
            return
        self.active=bool(n)
        self.control=data
        self.ready=prepare or self.active
        self.handle=handle
        self.last=prints.copy()
        renderer._cube=None

    def upload(self,renderer):
        if self.fallback is not None:self.fallback.upload(renderer)

    def surface(self,x,y,force=False,*,gpu_only=False):
        """16点までは足元の子面を再現する。大量照会ではGPUの分割結果を直接引く。"""
        g=self.world.ground
        x,y=np.asarray(x,float),np.asarray(y,float)
        if x.shape!=y.shape:x,y=np.broadcast_arrays(x,y)
        if self.few and self.fallback is None and 0<x.size<=16 and not gpu_only:
            xy=np.empty((x.size,2))
            xy[:,0],xy[:,1]=x.ravel(),y.ravel()
            out=np.empty(x.shape)
            if self.few(self.tree.h,len(self.last),ptr(self.control),x.size,ptr(xy),ptr(out)):
                return out
        if not self.active:
            if not force or self.fallback is not None:return g.original_surface(x,y)
            if not getattr(self,"ready",False) or self.handle is not self.renderer.mesh[self.part.name][1]:
                self.update(self.last,prepare=True)
        if self.fallback is not None:
            return g.original_surface(x,y)-self.fallback.offset(x,y)
        if not force and not gpu_only and x.size<16:
            l,b,r,t=self.bounds
            if not ((x>=l)&(x<=r)&(y>=b)&(y<=t)).any():
                return g.original_surface(x,y)
        renderer=self.renderer
        renderer._bind()
        mesh=renderer.mesh[self.part.name][0]
        result=np.empty(x.size)
        for start in range(0,x.size,65536):
            z=result[start:start+65536]
            q=np.zeros((len(z),4),np.float32)
            q[:,0],q[:,1]=x.flat[start:start+len(z)],y.flat[start:start+len(z)]
            if not self.probe(mesh,len(z),ptr(q)): raise RuntimeError(renderer._err())
            z[:]=q[:,2]
            missing=q[:,3]==0
            if missing.any():
                z[missing]=g.original_surface(*q[missing,:2].T)
        return result.reshape(x.shape)
