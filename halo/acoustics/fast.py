"""実時間用の任意DLL。未導入なら既存のSciPy経路で動作する。"""
import ctypes as ct
from functools import lru_cache
import numpy as np
from ..sound import SR


@lru_cache(maxsize=1)
def library():
    from ..core.native import load
    try:
        d=load("audio_mix")
        d.ha_mix_v1.argtypes=[ct.c_int]+[ct.c_void_p]*7
        d.ha_late_v1.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*3
        d.ha_late_v1.restype=None
        return d
    except (OSError,AttributeError):
        return None


class Direct:
    """1声ごとの位相・前回応答と余韻はVoiceが所有。並び替え後も持ち越す。"""
    def __init__(self):
        from .batch import degrees
        self.table=np.ascontiguousarray(degrees(),np.float32)
        if self.table.shape!=(14,181,140,2): raise ValueError("KEMARの測定配列が異なります")
        self.pointers=np.empty(32,np.uintp)
        self.meta=np.empty((32,10),np.float64)
        self.ear=np.empty(14,np.float64)
        self.ir=np.empty((32,140,2),np.float32)
        self.tail=np.empty((32,139,2),np.float32)
        self.out=np.empty((400,2),np.float32)
        self.addresses=tuple(x.ctypes.data for x in (self.pointers,self.meta,self.ear,self.table,self.ir,self.tail,self.out))
        self.fn=library().ha_mix_v1
        self.adaptive=getattr(library(),"ha_mix_v2",None)
        if self.adaptive: self.adaptive.argtypes=self.fn.argtypes+[ct.c_uint]

    def mix(self,voices,listener):
        count=len(voices)
        if not 1<=count<=32: raise ValueError("同時音数は1〜32")
        for i,v in enumerate(voices):
            if v.x.dtype!=np.float32 or v.x.ndim!=1 or not v.x.flags.c_contiguous:
                raise ValueError("音源は連続したfloat32のモノラル配列が必要です")
            self.pointers[i]=v.x.ctypes.data
            self.meta[i,:4]=len(v.x),v.cursor,v.last_ratio or 0.,v.clock
            self.meta[i,4:7]=v.position
            self.meta[i,7:]=v.velocity
            if v.last_ir is not None:
                if len(v.last_ir)<140: self.ir[i].fill(0.)
                self.ir[i,:len(v.last_ir)]=v.last_ir
            if len(v.tail)<139: self.tail[i].fill(0.)
            if len(v.tail): self.tail[i,:len(v.tail)]=v.tail
        self.ear[:12].reshape(4,3)[:]=listener
        s=voices[0].space.s
        self.ear[12:]=s["ref"],s["doppler"]
        mask=sum(1<<i for i,v in enumerate(voices) if getattr(v,"simple",False))
        ok=self.adaptive(count,*self.addresses,mask) if mask and self.adaptive else self.fn(count,*self.addresses)
        if not ok: raise ValueError("実時間音源の値を確認してください")
        for i,v in enumerate(voices):
            v.cursor=float(self.meta[i,1])
            v.last_ratio=float(self.meta[i,2])
            v.clock+=400/SR
            v.previous=None
            v.last_ir=self.ir[i].copy()
            v.tail=self.tail[i].copy()
        return self.out
