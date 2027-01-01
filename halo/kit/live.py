# Copyright (c) 2026 Lida
"""MC36。任意のCPU描画器。ライブラリが無ければNumPy版を使う。"""
import ctypes as ct
from functools import lru_cache
from threading import local

import numpy as np
from PIL import Image

from .compression import LIB


# 量子化の境界だけを逆算する。線形値を一度整数に丸めると暗部で色がずれる。
BREAKS = ((np.arange(255)+.5)/255.)**2.2
TABLE = np.searchsorted(BREAKS,np.arange(4097)/4096.).astype(np.uint8)


LINEAR = (np.arange(256)/255.)**2.2


class Map(ct.Structure):
    _fields_ = [("uv",ct.c_void_p),("image",ct.c_void_p),
                ("width",ct.c_int),("height",ct.c_int),("wrap_s",ct.c_int),("wrap_t",ct.c_int)]


class Blend(ct.Structure):
    _fields_ = [("mode",ct.c_void_p),("opacity",ct.c_void_p),("alpha",ct.c_void_p),
                ("pool",ct.c_void_p),("capacity",ct.c_int)]


class Live:
    def __init__(self, view):
        self.draw = self.layers = None
        path = LIB.with_name("modelkit_live"+LIB.suffix)
        if not path.is_file():
            return
        try:
            draw = ct.CDLL(str(path)).mk_live_v3
        except (OSError, AttributeError):
            return
        draw.argtypes = [ct.c_int]*4+[ct.c_void_p]*12
        draw.restype = ct.c_int
        mats = view.g.j["materials"]
        if (len(view.tri) >= 2**31 or len(view.colors) >= 2**31 or len(mats) >= 2**31
                or view.tri.shape != (len(view.material),3) or view.material.ndim != 1
                or view.tri.min()<0 or view.tri.max()>=len(view.colors)):
            return
        self.faces = np.ascontiguousarray(view.tri,np.int32)
        self.slots = np.ascontiguousarray(view.material,np.int32)
        self.count = len(view.colors)
        self.colors = None
        if any("COLOR_0" in a for a,_ in view.parts.values()):
            self.colors = np.ascontiguousarray(view.colors,np.float64)
            if self.colors.shape!=(self.count,3):
                return
        self.opaque = all(m.get("alphaMode","OPAQUE")=="OPAQUE" and not m.get("extensions") for m in mats)
        # 生ポインタを渡す配列は描画器と同じ寿命にする。
        self.uv = []
        self.images = [np.ascontiguousarray(im,np.uint8) for im in view.images]
        self.maps = (Map*(len(mats)*5))() if self.images else None
        self.simple = self.maps is None and self.colors is None and self.opaque
        colors, clay, modes = [], [], []
        self.alphas = [np.ascontiguousarray(im,np.uint8) for im in view.alphas]
        self.alpha = (ct.c_void_p*len(mats))()
        self.opacity = np.ascontiguousarray(view.opacity,np.float64)
        if self.opacity.shape!=(self.count,1):
            return
        for i,m in enumerate(mats):
            p = m["pbrMetallicRoughness"]
            normal = m.get("normalTexture",{})
            ao = m.get("occlusionTexture",{})
            refs = (p.get("baseColorTexture"),m.get("emissiveTexture"),normal,
                    p.get("metallicRoughnessTexture"),ao)
            for j,ref in enumerate(refs):
                if not ref:
                    continue
                tex = view.g.j["textures"][ref["index"]]
                sampler = view.g.j["samplers"][tex["sampler"]] if "sampler" in tex else {}
                uv = np.ascontiguousarray(view.coords(ref),np.float64)
                self.uv.append(uv)
                im = self.images[tex["source"]]
                if (uv.shape!=(self.count,2) or im.ndim!=3 or im.shape[2]!=3
                        or min(im.shape)<1 or max(im.shape)>=2**31):
                    return
                self.maps[5*i+j] = Map(uv.ctypes.data,im.ctypes.data,im.shape[1],im.shape[0],
                                       sampler.get("wrapS",10497),sampler.get("wrapT",10497))
                if j==0:
                    alpha = self.alphas[tex["source"]]
                    if alpha.shape!=im.shape[:2]:
                        return
                    self.alpha[i] = alpha.ctypes.data
            modes.append([{"OPAQUE":0,"MASK":1,"BLEND":2}[m.get("alphaMode","OPAQUE")],
                          p["baseColorFactor"][3],m.get("alphaCutoff",.5)])
            both = m.get("doubleSided",False)
            colors.append([*p["baseColorFactor"][:3],*m.get("emissiveFactor",[0]*3),both,
                           normal.get("scale",1.),p.get("metallicFactor",1.),p.get("roughnessFactor",1.),
                           ao.get("strength",1.)])
            clay.append([.67,.71,.76,0,0,0,both,0,0,0,0])
        self.palettes = np.array([colors,clay],np.float64)
        if self.palettes.shape == (2,len(mats),11):
            self.draw = draw
            if not self.opaque and not any(m.get("extensions") for m in mats):
                try:
                    layers = ct.CDLL(str(path)).mk_layers_v1
                except (OSError,AttributeError):
                    return
                layers.argtypes = draw.argtypes+[ct.POINTER(Blend)]
                layers.restype = ct.c_int
                self.modes = np.array(modes,np.float64)
                self.layers = layers
                self.temp = local()

    def render(self, xyz, size, clay):
        if not self.draw or not (clay or self.opaque or self.layers) or not 0<size<=4096:
            return None
        pos = np.ascontiguousarray(xyz,np.float64)
        if pos.shape!=(self.count,3) or not np.isfinite(pos).all():
            raise ValueError("投影座標を確認してください")
        palette = self.palettes[int(bool(clay))]
        depth = np.empty((size,size))
        owner = np.empty((size,size),np.int32)
        rgb = np.empty((size,size,3),np.uint8)
        buffers = (pos,self.faces,self.slots,palette,depth,owner,rgb,BREAKS,TABLE)
        colors = None if clay or self.colors is None else self.colors.ctypes.data
        args = (size,len(pos),len(self.faces),len(palette),*(a.ctypes.data for a in buffers),
                None if clay else self.maps,colors,LINEAR.ctypes.data)
        if self.layers and not clay:
            # 2層を目安に確保。多層の重なりは既存の全層合成へ戻す。
            capacity = min(4000000,2*size*size)
            pool = getattr(self.temp,"pool",None)
            if pool is None or len(pool)!=capacity:
                pool = np.empty((capacity,6),np.float64)
                if size<=512:
                    self.temp.pool = pool
            blend = Blend(self.modes.ctypes.data,self.opacity.ctypes.data,ct.addressof(self.alpha),
                          pool.ctypes.data,len(pool))
            ok = self.layers(*args,ct.byref(blend))
            if ok<0:
                return None
        else:
            ok = self.draw(*args)
        if not ok:
            raise ValueError("再生用の面・材質番号を確認してください")
        return Image.fromarray(rgb),owner


@lru_cache(maxsize=1)
def accelerators():
    try:
        lib = ct.CDLL(str(LIB.with_name("modelkit_live"+LIB.suffix)))
        skin,collect = lib.mk_skin_v1,lib.mk_samples_v1
    except (OSError,AttributeError):
        return None,None
    skin.argtypes = [ct.c_int]*2+[ct.c_void_p]*5
    collect.argtypes = [ct.c_int]*2+[ct.c_void_p]*5+[ct.c_int,ct.c_void_p]
    skin.restype = collect.restype = ct.c_int
    return skin,collect


@lru_cache(maxsize=1)
def frame_deformer():
    try:
        fn = ct.CDLL(str(LIB.with_name("modelkit_live"+LIB.suffix))).mk_skin_frame_v1
    except (OSError,AttributeError):
        return None
    fn.argtypes = [ct.c_int]*2+[ct.c_void_p]*8
    fn.restype = ct.c_int
    return fn


def deform(v,a,skin,normal=None,tangent=None,sign=None):
    fn = accelerators()[0]
    extra = []
    if normal is not None and fn is not None:
        fn = frame_deformer()
        if (tangent is None)!=(sign is None):
            return None
        for b,shape in ((normal,(len(v),3)),(tangent,(len(v),3)),(sign,(len(v),))):
            if b is not None and (b.shape!=shape or b.dtype!=np.float64 or
                                  not b.flags.c_contiguous or not b.flags.writeable):
                return None
            extra.append(None if b is None else b.ctypes.data)
    if fn is None:
        return None
    x = np.ascontiguousarray(v,np.float64)
    j = np.ascontiguousarray(a["JOINTS_0"],np.uint16)
    w = np.ascontiguousarray(a["WEIGHTS_0"],np.float32)
    m = np.ascontiguousarray(skin,np.float64)
    if (x.shape!=(len(v),3) or j.shape!=(len(v),4) or w.shape!=j.shape or m.shape!=(len(m),4,4)
            or len(m)>65536 or len(v)>=2**31 or a["JOINTS_0"].dtype.itemsize>2):
        return None
    out = np.empty_like(x)
    if len(x)>=32768:
        # 頂点の区間は互いに独立。行列だけを共有し、法線と接線も同じ区間に制限する。
        from .fine import WORKERS, parallel
        if WORKERS>1:
            step = max(8192,(len(x)+WORKERS-1)//WORKERS)
            def tasks():
                for i in range(0,len(x),step):
                    directions = [b[i:].ctypes.data if b is not None else None
                                  for b in (normal,tangent,sign)] if extra else []
                    yield (min(step,len(x)-i),len(m),x[i:].ctypes.data,j[i:].ctypes.data,
                           w[i:].ctypes.data,m.ctypes.data,out[i:].ctypes.data,*directions)
            if not parallel(fn,tasks()):
                raise ValueError("骨番号が範囲外です")
            return out
    if not fn(len(x),len(m),*(b.ctypes.data for b in (x,j,w,m,out)),*extra):
        raise ValueError("骨番号が範囲外です")
    return out


def samples(fn,a,b,c,use,size):
    points = [np.ascontiguousarray(x,np.float64) for x in (a,b,c)]
    flags = np.ascontiguousarray(use,np.uint8)
    if (len(a)>=2**31 or flags.shape!=(len(a),) or
            any(x.shape!=(len(a),3) or not np.isfinite(x).all() for x in points)):
        raise ValueError("投影位置が不正です")
    cursor = ct.c_int()
    out = np.empty((max(65536,size*size),5))
    while cursor.value<len(a):
        n = fn(size,len(a),*(x.ctypes.data for x in points),flags.ctypes.data,
               ct.byref(cursor),len(out),out.ctypes.data)
        if n<0:
            raise ValueError("描画範囲が不正です")
        if n:
            idx,f,s,t,z = out[:n].copy().T
            y,x = np.divmod(idx.astype(int),size)
            yield x,y,z,f.astype(int),s,t
