"""LT24 三角形の光線照会。起動・構築失敗はautoのみ既存のCPU照会へ戻す。"""
import ctypes as ct
import numpy as np
from ..core.geom import ROOT,Tree,ptr

DX=ROOT/'work/lighting/trace'
class Rays:
    def __init__(self,V,T,backend="auto",library=DX):
        if backend not in ("auto","cpu","dxr"):raise ValueError("backend")
        self.handle=None
        self.request=backend
        self.reason=None
        self.backend="cpu"
        if backend!="cpu":
            try:
                self.d=lib=ct.CDLL(str(library/'halo_trace.dll'))
                lib.dx_open.restype=ct.c_void_p
                lib.dx_open.argtypes=[ct.c_void_p,ct.c_int]
                lib.dx_error.restype=ct.c_char_p
                lib.dx_close.argtypes=[ct.c_void_p]
                lib.dx_close.restype=None
                lib.dx_scene.argtypes=[ct.c_void_p,ct.c_uint,ct.c_void_p,ct.c_uint,ct.c_void_p]
                lib.dx_rays.argtypes=[ct.c_void_p,ct.c_uint,ct.c_void_p,ct.c_void_p]
                shader=(library/'rays.dxil').read_bytes()
                self.handle=lib.dx_open(shader,len(shader))
                if not self.handle:raise RuntimeError(lib.dx_error().decode())
                self.backend="dxr"
            except (OSError,AttributeError,RuntimeError) as e:
                self.reason=str(e)
                if backend=="dxr":raise RuntimeError(f"DXR初期化失敗。engine/build_trace.cmd を確認してください。{e}") from e
        self.update(V,T)
    def close(self):
        if getattr(self,'handle',None):
            self.d.dx_close(self.handle)
            self.handle=None
    def __del__(self):self.close()
    def fallback(self):
        self.reason=self.d.dx_error().decode()
        self.close()
        if self.request=="dxr":raise RuntimeError(self.reason)
        self.backend="cpu"
        self.tree=Tree(self.V,self.T)
    def update(self,V,T):
        v=np.ascontiguousarray(V,np.float32)
        t=np.asarray(T)
        if v.ndim!=2 or v.shape[1]!=3 or not np.isfinite(v).all() or t.ndim!=2 or t.shape[1]!=3 or not len(t) or t.dtype.kind not in "iu" or t.min()<0 or t.max()>=len(v):
            raise ValueError("頂点または三角形が不正です")
        self.V,self.T=v,np.ascontiguousarray(t,np.int32)
        if self.backend=="dxr":
            if not self.handle:raise RuntimeError("DXR終了済み")
            if not self.d.dx_scene(self.handle,len(v),ptr(v),len(t),ptr(self.T)):self.fallback()
        else:self.tree=Tree(v,t)
    def ray(self,O,D,limit=1.e6):
        O,D=np.broadcast_arrays(np.asarray(O,float),np.asarray(D,float))
        if O.shape[-1]!=3:raise ValueError("光線は3成分です")
        shape=O.shape[:-1]
        a=np.empty((O.size//3,8),np.float32)
        a[:,:3]=O.reshape(-1,3)
        a[:,3]=0
        a[:,4:7]=D.reshape(-1,3)
        a[:,7]=np.broadcast_to(limit,shape).reshape(-1)
        if not np.isfinite(a).all() or np.any(a[:,7]<0):raise ValueError("光線の値が不正です")
        if self.backend=="dxr":
            if not self.handle:raise RuntimeError("DXR終了済み")
            pair=np.empty((len(a),2),np.float32)
            for start in range(0,len(a),262144):
                rays=a[start:start+262144]
                if not self.d.dx_rays(self.handle,len(rays),ptr(rays),ptr(pair[start:])):
                    self.fallback()
                    break
            else:return pair[:,0].reshape(shape).astype(float),pair.view(np.int32)[:,1].reshape(shape)
        dist,ids=self.tree.ray(a[:,:3],a[:,4:7])
        far=dist>a[:,7]
        dist[far],ids[far]=np.inf,-1
        return dist.reshape(shape),ids.reshape(shape)
