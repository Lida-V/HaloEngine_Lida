"""実時間用の音線判定。Tree本体とDLLの関数の寿命を確保してアドレスを渡す。"""
import ctypes as ct
import math
import numpy as np
from scipy.special import fresnel
from functools import lru_cache
from ..world import tracks
from ..sound import SR


@lru_cache(maxsize=1)
def diffraction_table():
    # 経路差0の付近では平方根で滑らかに変化する。負側の1点は補間用。
    t=np.expm1(np.arange(-1,4099)[:,None]/2048)
    f=np.fft.rfftfreq(128,1/SR)
    s,c=fresnel(t*np.sqrt(4.*f/343.))
    gain=np.hypot(.5-c,.5-s)/np.sqrt(2.)
    h=np.roll(np.fft.irfft(gain,axis=1),64,axis=1)*np.hanning(128)
    return np.ascontiguousarray(h,np.float32)


def boundary(tree):
    # 各辺を共有する全三角形を一度だけまとめ、同一平面内の対角線を除外。
    tri=tree.T
    ends=np.stack((tri,np.roll(tri,-1,axis=1)),axis=-1).reshape(-1,2)
    _,first,index,count=np.unique(np.sort(ends,axis=1),axis=0,return_index=True,
                                  return_inverse=True,return_counts=True)
    index=index.ravel()
    normals=tree.normal(np.arange(len(tri)))
    same=abs(np.einsum("ij,ij->i",normals[first[index]//3],np.repeat(normals,3,axis=0)))>.9999
    keep=count==1
    np.logical_or.at(keep,index,~same)
    return keep[index].astype(np.uint8)


class Obstacles:
    def __init__(self,space,capacity=32):
        from ..core.geom import dll
        self.items=[(None,space.tree)] if space.tree is not None else []
        self.items.extend(space.moving)
        n=len(self.items)
        self.ray=dll().ht_ray if n else None
        self.edges=[boundary(tree) if space.s["mesh_edges"] else None for _,tree in self.items]
        self.tables=np.empty((n,5),np.uintp)
        self.bounds=np.empty((n,6),np.float64)
        for i,((obj,tree),edge) in enumerate(zip(self.items,self.edges)):
            self.bounds[i,:3]=tree.V.min(axis=0)-1.e-7
            self.bounds[i,3:]=tree.V.max(axis=0)+1.e-7
            self.tables[i]=(tree.h,tree.V.ctypes.data,tree.T.ctypes.data,
                            0 if edge is None else edge.ctypes.data,self.bounds[i].ctypes.data)
        self.poses=np.zeros((capacity,n,9),np.float64)
        self.poses[:,:,6]=1.
        self.poses[:,:,8]=1.
        self.extra=np.empty(capacity,np.float64)
        self.table=diffraction_table() if space.s["mesh_edges"] else None
        self.args=[n,ct.cast(self.ray,ct.c_void_p) if n else None,self.tables.ctypes.data,
                   self.poses.ctypes.data,self.extra.ctypes.data,self.table.ctypes.data if self.table is not None else None]
        self.occluded_edges=0

    def update(self,times):
        if not self.items: return
        # CameraMeshes.split は登録位置を既に引いた頂点で木を作る。
        lookup={}
        for k,t in enumerate(times):
            if k==1 and np.all(times==times[0]):
                self.poses[1:len(times)]=self.poses[0]
                break
            if t in lookup:
                self.poses[k]=self.poses[lookup[t]]
                continue
            lookup[t]=k
            for i,(obj,_) in enumerate(self.items):
                if obj is None: continue
                x,y,z,angle,size=tracks.sample(obj,t)
                a=math.radians(angle-obj["turn"])
                self.poses[k,i,:3]=x,y,z
                self.poses[k,i,6:]=math.cos(a),math.sin(a),obj["scale"]/size if size>0 else 0.
