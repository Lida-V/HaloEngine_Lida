# Copyright (c) 2026 Lida
"""浅水と砕波の連続更新。GPUで詰めた粒と泡の配列を切り出し、再配置は行わない。"""
import ctypes as ct
import numpy as np
from ..core.geom import dll
from .fluid import G

# engine/crest_compute.inl のdouble単位の配置。先頭16語の後は水塊・発生番号・泡。
KEYS=16+8192*8
FOAM=KEYS+8192
WORDS=FOAM+4096*5
SPREAD_INV=1./np.sqrt(2*((.39*.84)**2/12+.32**2/4))


def compute(sim,dt,steps):
    s=sim.flow
    c=s.foam
    air,bubbles=len(c.parcels),len(c.bubbles)
    if not hasattr(sim,"_crest_buffer"):
        d=dll()
        solve=getattr(d,"hr_crest_particles",None)
        if solve is None: raise RuntimeError("砕波の粒のGPU生成にはDLLの更新が必要です")
        solve.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*5
        solve.restype=ct.c_int
        sim._crest_run=solve
        sim._crest_buffer=np.empty(WORDS+sim.n**2,np.float64)
    data=sim._crest_buffer
    # 巻き戻した時は履歴の配列を入力領域に戻す。通常は前回の出力がそのまま入力になる。
    ticket=getattr(c,"_ticket",0)
    if (not ticket or c.parcels.base is not data or c.bubbles.base is not data):
        if air>8192 or bubbles>4096 or len(c.sources)!=air:
            raise ValueError("砕波の粒数・波頭の番号を確認してください")
        data[16:16+air*8]=c.parcels.ravel()
        data[KEYS:KEYS+air]=c.sources
        data[FOAM:FOAM+5*bubbles]=c.bubbles.ravel()
        ticket=0
    density=getattr(sim,"_display_tick",None)==s.tick and air+bubbles>0
    data[:16]=[s.tick,sim.n,dt,sim.dx,*sim.bounds[:2],air,bubbles,sim.seed&0xffffffff,
               1./sim.dx,sim.breakers,G,sim.seed%71,SPREAD_INV,ticket,int(density)]
    args=s.h,s.qx,s.qy,s.surface
    if any(a.dtype!=np.float64 or not a.flags.c_contiguous for a in args):
        raise ValueError("浅水と砕波の格子には連続した倍精度配列が必要です")
    if not sim._crest_run(len(data),steps,*(a.ctypes.data for a in args),data.ctypes.data):
        c._ticket=0
        raise RuntimeError(dll().hc_error().decode("utf8","replace"))
    kept,foam,skip,count,strong,candidates,landed=map(int,data[:7])
    end=kept+3*count
    c.parcels=data[16:16+end*8].reshape(end,8)
    c.sources=data[KEYS:KEYS+end].astype(np.int64)
    c.bubbles=data[FOAM:FOAM+(foam+landed-skip)*5].reshape(-1,5)
    c._ticket=int(data[14])
    c._coverage=-np.expm1(data[WORDS:].reshape(sim.n,sim.n)) if density else None
    sim.crest_transfer=(int(data[7]),int(data[8]),int(data[10]))
    sim.crest_reused=bool(data[9])
    sim.crest_candidates=candidates
    # 表示用の累計。水深の更新と着水の集計はすでにGPU内で完了。
    if landed: c.landed=c.emitted-float(c.parcels[:kept,3].sum())
    if count: c.emitted+=float(c.parcels[kept:,3].sum())
