# Copyright (c) 2026 Lida
"""MC37。精密表示の材質を一度準備し、色の計算を画素ごとに分担する。"""
from concurrent.futures import ThreadPoolExecutor, wait
from copy import deepcopy
import ctypes as ct
from functools import lru_cache
import os
from threading import local

import numpy as np
from PIL import Image

from .compression import LIB
from .exchange import UNLIT, IOR, STRENGTH
from .light import LIGHT, mip
from .maps import linear

WORKERS = min(8, max(1, (os.cpu_count() or 2)//2))
POOL = ThreadPoolExecutor(max_workers=WORKERS, thread_name_prefix="model")
EDGES = linear((np.arange(255)+.5)/255.)
TABLE = np.searchsorted(EDGES,np.arange(4097)/4096.).astype(np.uint8)
HALF = LIGHT+[0,0,1]
HALF /= np.linalg.norm(HALF)
D3 = ct.c_double*3


def fields(t, names):
    return [(key,t) for key in names.split()]


class Texture(ct.Structure):
    _fields_ = [("uv",ct.c_void_p),("level",ct.c_void_p*16)] + fields(
        ct.c_int,"w h wrap_s wrap_t minify magnify levels channels")


class Material(ct.Structure):
    _fields_ = (fields(D3,"base emit")+fields(ct.c_double,"alpha cutoff metal rough ao scale ior")
                +fields(ct.c_int,"mode both unlit")+[("maps",Texture*6)])


class Frame(ct.Structure):
    _fields_ = (fields(ct.c_int,"n nv nf nm side capacity")
                +fields(ct.c_void_p,"pos projected colors smooth tangent opacity faces slots mats depth pool head rgb edges table")
                +fields(D3,"light halfway background"))


@lru_cache(maxsize=1)
def library():
    try:
        fn = ct.CDLL(str(LIB.with_name("modelkit_live"+LIB.suffix))).mk_fine_v1
    except (OSError,AttributeError):
        return None
    fn.argtypes = [ct.POINTER(Frame),ct.c_int,ct.c_int]
    fn.restype = ct.c_int
    return fn


@lru_cache(maxsize=1)
def band_raster():
    try:
        fn = ct.CDLL(str(LIB.with_name("modelkit_live"+LIB.suffix))).mk_fine_bands_v1
    except (OSError,AttributeError):
        return None
    fn.argtypes = [ct.POINTER(Frame),ct.c_int,ct.c_int,ct.c_int,ct.c_void_p]
    fn.restype = ct.c_int
    return fn


def parallel(fn,args):
    # 引数の生ポインタが指す配列を全ジョブの終了まで保持する。
    jobs = []
    try:
        for row in args:
            jobs.append(POOL.submit(fn,*row))
    finally:
        wait(jobs)
    return all(job.result()==1 for job in jobs)


def ptr(x):
    return x.ctypes.data if x is not None else None


class Fine:
    @staticmethod
    def settings(view):
        return tuple(view.g.j.get(k,[]) for k in ("materials","textures","samplers"))

    def __init__(self,view):
        self.source = deepcopy(self.settings(view))
        self.ready = self.used = False
        self.fn = library()
        self.bands = band_raster()
        mats = view.g.j["materials"]
        self.count = len(view.colors)
        if (self.fn is None or not 0<self.count<2**31 or not 0<len(mats)<2**31
                or not 0<len(view.tri)<2**31 or view.tri.shape!=(len(view.material),3)
                or view.material.ndim!=1 or view.tri.max()>=self.count or view.tri.min()<0
                or view.material.min()<0 or view.material.max()>=len(mats)):
            return
        self.faces = np.ascontiguousarray(view.tri,np.int32)
        self.slots = np.ascontiguousarray(view.material,np.int32)
        self.colors = np.ascontiguousarray(view.colors,np.float64)
        self.opacity = np.ascontiguousarray(view.opacity,np.float64)
        if self.colors.shape!=(self.count,3) or self.opacity.shape!=(self.count,1):
            return
        self.mats = (Material*len(mats))()
        self.keep = []
        self.temp = local()
        for m,row in zip(mats,self.mats):
            p = m["pbrMetallicRoughness"]
            ext = m.get("extensions",{})
            c = p["baseColorFactor"]
            row.base = D3(*c[:3])
            row.alpha = c[3]
            row.emit = D3(*(np.array(m.get("emissiveFactor",[0,0,0]))*
                            ext.get(STRENGTH,{}).get("emissiveStrength",1.)))
            row.cutoff = m.get("alphaCutoff",.5)
            row.metal,row.rough = p.get("metallicFactor",1.),p.get("roughnessFactor",1.)
            row.ao = m.get("occlusionTexture",{}).get("strength",1.)
            row.scale = m.get("normalTexture",{}).get("scale",1.)
            row.ior = ext.get(IOR,{}).get("ior",1.5)
            row.mode = {"OPAQUE":0,"MASK":1,"BLEND":2}[m.get("alphaMode","OPAQUE")]
            row.both,row.unlit = m.get("doubleSided",False),UNLIT in ext
            base = p.get("baseColorTexture")
            refs = [base,m.get("emissiveTexture"),m.get("normalTexture"),p.get("metallicRoughnessTexture"),
                    m.get("occlusionTexture"),base if row.mode else None]
            for i,ref in enumerate(refs):
                if ref and not self.texture(view,row.maps[i],ref,i):
                    return
        self.casts = any(self.mats[i].mode!=2 for i in np.unique(self.slots))
        self.ready = True

    def texture(self,view,t,ref,i):
        tex = view.g.j["textures"][ref["index"]]
        samp = view.g.j["samplers"][tex["sampler"]] if "sampler" in tex else {}
        images = view.alphas if i==5 else view.images
        image = images[tex["source"]]
        h,w = image.shape[:2]
        uv = np.ascontiguousarray(view.coords(ref),np.float64)
        if (not 0<min(w,h) or max(w,h)>=65536 or uv.shape!=(self.count,2)
                or not np.isfinite(uv).all() or np.max(abs(uv))*max(w,h)>1.e9):
            return False
        self.keep.append(uv)
        t.uv,t.w,t.h = ptr(uv),w,h
        t.wrap_s,t.wrap_t = samp.get("wrapS",10497),samp.get("wrapT",10497)
        t.minify,t.magnify = samp.get("minFilter",9987),samp.get("magFilter",0)
        t.channels = 1 if i==5 else 3
        # 単色画像はどの段・座標も同じ。法線の接線計算には元のUVを保持する。
        if w*h<=65536 and (image==image[0,0]).all():
            t.w=t.h=1
        t.levels = max(t.w,t.h).bit_length() if t.minify>=9984 else 1
        for k in range(t.levels):
            data = np.ascontiguousarray(mip(view,ref,images,i<2,k),np.float32)
            if data.shape!=(max(1,h>>k),max(1,w>>k))+(() if i==5 else (3,)):
                return False
            self.keep.append(data)
            t.level[k] = ptr(data)
        return True

    def raster(self,job):
        if self.bands and WORKERS>1 and job.n>=128 and job.nf>=16384:
            # 各面につき最大8帯のビットを記録。帯別の面リストを複製しない。
            layers = 2 if job.side else 1
            if not hasattr(self.temp,"masks"):
                self.temp.masks = np.empty((layers,job.nf),np.uint8)
            masks = [ptr(row) for row in self.temp.masks]
            count = min(WORKERS,8)
            def tasks(bands):
                for band in bands:
                    for shadow in reversed(range(layers)):
                        yield job,shadow,band,count,masks[shadow]
            if parallel(self.bands,tasks([-1])) and parallel(self.bands,tasks(range(count))):
                return True
            # 透過が特定の帯に集中して領域を使い切った場合は、全域を使って再試行。
        return self.fn(job,-1,0)==1

    def render(self,pose,basis,xyz,n):
        self.used = False
        if not self.ready or xyz.shape!=(self.count,3):
            return None
        pos = np.ascontiguousarray(xyz,np.float64)
        if not np.isfinite(pos).all() or abs(pos).max()>1.e16:
            return None
        smooth,tangent = None,None
        if getattr(pose,"normals",None):
            smooth = np.vstack([pose.normals[k] if k in pose.normals else np.zeros_like(v)
                                for k,v in pose.items()])@basis
            if smooth.shape!=pos.shape:
                return None
        if getattr(pose,"tangents",None):
            tangent = np.ascontiguousarray(np.vstack([pose.tangents[k] if k in pose.tangents else np.zeros((len(v),4))
                                                       for k,v in pose.items()]),np.float64)
            if tangent.shape!=(self.count,4):
                return None
            tangent[:,:3] = tangent[:,:3]@basis
        side = min(1024,n*2) if self.casts else 0
        shadow = None
        if side:
            x = np.cross(LIGHT,[0,1,0])
            x /= np.linalg.norm(x)
            # 光源の各軸を連続して読み、最小値と最大値を1次元で求める。
            axes = np.stack([x,np.cross(x,LIGHT),LIGHT])@pos.T
            lo = axes.min(1)
            span = max(1.e-9,(axes[:2].max(1)-lo[:2]).max())
            axes -= lo[:,None]
            axes *= (side-3)/span
            axes += 1
            shadow = np.ascontiguousarray(axes.T)
        size = max(65536,2*n*n)
        if getattr(self.temp,"size",None)!=size:
            self.temp.hits = np.empty((size,4),np.float64)
            self.temp.depth = np.empty(side*side,np.float64)
            self.temp.size = size
        if len(self.temp.depth)<side*side:
            self.temp.depth = np.empty(side*side,np.float64)
        head = np.empty((n,n),np.int32)
        rgb = np.empty((n,n,3),np.uint8)
        job = Frame(n,self.count,len(self.faces),len(self.mats),side,size,ptr(pos),ptr(shadow),
                    ptr(self.colors),ptr(smooth),ptr(tangent),ptr(self.opacity),ptr(self.faces),ptr(self.slots),
                    ct.addressof(self.mats),ptr(self.temp.depth),ptr(self.temp.hits),ptr(head),ptr(rgb),
                    ptr(EDGES),ptr(TABLE),D3(*LIGHT),D3(*HALF),D3(*linear(np.array([238,241,244])/255.)))
        if not self.raster(job):
            return None
        if n<128 or WORKERS==1:
            if not self.fn(job,0,n*n):
                return None
        else:
            step = (n*n+WORKERS*3-1)//(WORKERS*3)
            if not parallel(self.fn,((job,i,min(n*n,i+step)) for i in range(0,n*n,step))):
                return None
        self.used = True
        return Image.fromarray(rgb),head
