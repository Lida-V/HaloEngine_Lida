# Copyright (c) 2026 Lida
"""描画用のGPU常駐状態。明示的な Simulation.seek は独立の参照経路。"""
import ctypes as ct
from itertools import count
import numpy as np
from ..core.geom import ptr
from ..core.gpu import lack


_serial=count(1)


def bind(renderer,sim,t,frame):
    if not getattr(sim,"resident",False): return False
    if sim.steps is not None or sim.rain or sim.breakers:
        return effects(renderer,sim,t,frame)
    dispatch=getattr(renderer.d,"hr_resident_flow",None)
    if dispatch is None: raise RuntimeError(lack("水面", "水面のGPU常駐には engine/build.cmd の実行が必要です"))
    if dispatch.argtypes is None:
        dispatch.argtypes=[ct.c_uint64,ct.c_int,ct.c_int,ct.c_int,ct.c_double]+[ct.c_void_p]*4
        dispatch.restype=ct.c_int
    # キャッシュから復元した別個体も区別する。場面間のコピーでは必ず再初期化。
    token=getattr(renderer,"_water_owner",None)
    if token is not sim or getattr(renderer,"_water_generation",None)!=getattr(sim,"_generation",0):
        renderer._water_owner=sim
        renderer._water_generation=getattr(sim,"_generation",0)
        renderer._water_serial=next(_serial)
    stats=np.empty(3,np.int32)
    target=sim.tick_at(t)
    if target>2147483647: raise ValueError("流体の時刻が長すぎます")
    source=ptr(sim.boundary.field) if sim.boundary is not None else None
    if not dispatch(renderer._water_serial,sim.n,target,sim.substeps,sim.dx,
                    ptr(sim.initial),ptr(sim.base),source,ptr(stats)):
        raise RuntimeError(renderer._err())
    sim.resident_stats=dict(ticks=int(stats[0]),initial_bytes=int(stats[1]),constants=int(stats[2]))
    frame[148:154]=[*sim.bounds,sim.n,0]
    frame[162]=float(sim.boundary is not None)
    return True


def effects(renderer,sim,t,frame):
    from .fluid import DT,G
    from .crest_compute import SPREAD_INV
    from .rain_compute import _prepare
    dispatch=getattr(renderer.d,"hr_resident_effects",None)
    if dispatch is None: raise RuntimeError(lack("雨・足跡・砕波", "雨・足跡・砕波のGPU常駐には engine/build.cmd の実行が必要です"))
    if dispatch.argtypes is None:
        dispatch.argtypes=[ct.c_uint64,ct.c_int,ct.c_int,ct.c_int,ct.c_double]+[ct.c_void_p]*7
        dispatch.restype=ct.c_int
    target=sim.tick_at(t)
    if target>2147483647: raise ValueError("流体の時刻が長すぎます")
    first=min(sim._saved)
    if target<first:
        sim._reset()
        first=0
    generation=getattr(sim,"_generation",0)
    reset=(getattr(renderer,"_water_owner",None) is not sim or
           getattr(renderer,"_water_generation",None)!=generation or
           target<getattr(renderer,"_water_tick",first))
    if reset:
        renderer._water_serial=next(_serial)
        renderer._water_owner=sim
        renderer._water_generation=generation
        renderer._water_tick=first
    source=ptr(sim.boundary.field) if sim.boundary is not None else None
    info=np.zeros(4,np.int32)
    total=np.zeros(4,np.int64)
    varying=sim.steps is not None or (sim.rain and (sim.actor or sim.moving.entries))
    ticks=range(min(target,renderer._water_tick+1),target+1) if varying else (target,)
    marks=np.zeros((64,8),np.float32) if sim.steps is not None else None
    data=None
    for tick in ticks:
        if len(sim._saved[first].rain):
            data,_=_prepare(sim,tick=tick,initial=reset)
        if marks is not None:
            rows=sim.steps.at(tick*DT)
            marks.fill(0)
            if len(rows):
                a=marks[:len(rows)]
                a[:,:2]=rows[:,:2]
                a[:,2],a[:,3]=np.sin(rows[:,2]),np.cos(rows[:,2])
                a[:,4:6]=rows[:,3:5]
                a[:,6]=rows[:,5]*rows[:,7]
        cfg=np.array([first+1,sim.n,DT,sim.dx,*sim.bounds[:2],0,0,sim.seed&0xffffffff,
                      1./sim.dx,sim.breakers,G,sim.seed%71,SPREAD_INV,0,1,
                      0 if data is None else len(data),sim.splash,marks is not None],np.float64)
        if not dispatch(renderer._water_serial,sim.n,tick-first,sim.substeps,sim.dx,
                        ptr(sim.initial),ptr(sim.base),source,ptr(info),ptr(cfg),
                        ptr(data) if data is not None else None,ptr(marks) if marks is not None else None):
            renderer._water_owner=None
            raise RuntimeError(renderer._err())
        renderer._water_tick=tick
        reset=False
        total+=info
    count=0 if data is None else int(data[0])
    sim.resident_stats=dict(zip(("ticks","initial_bytes","constants","effects_bytes"),map(int,total)))
    frame[148:154]=[*sim.bounds,sim.n,count]
    if sim.breakers: frame[160]=sim.n**2+2*(count+8192)
    frame[162]=float(sim.boundary is not None or sim.breakers>0)
    return True


def _history(renderer, sim, tick, saved=None):
    fn = getattr(renderer.d, "hr_resident_history", None)
    if fn is None:
        raise RuntimeError("GPU水面の保存には engine/build.cmd で描画DLLを更新してください")
    fn.argtypes = [ct.c_uint64, ct.c_int, ct.c_int, ct.c_void_p, ct.c_uint]
    fn.restype = ct.c_int
    args = (renderer._water_serial, tick, int(saved is not None))
    size = fn(*args, None, 0)
    if size <= 0:
        raise ValueError("保存対象の水面がありません")
    if saved is None:
        raw = np.empty(size, np.uint8)
    else:
        if (not isinstance(saved, np.ndarray) or saved.dtype != np.uint8
                or saved.shape != (size,)):
            raise ValueError("GPU水面の保存サイズが違います")
        raw = np.require(saved, requirements=["C", "A", "O"])
        n = sim.n
        end = 4*n*n+2*n
        words = raw.view(np.float64)
        foam = n*n if sim.boundary is not None or sim.breakers else 0
        if (not np.isfinite(words[:end]).all() or np.any(words[:n*n] < 0)
                or not np.isfinite(words[end:end+foam].view(np.float32)).all()
                or not np.isfinite(words[end+foam:]).all()):
            raise ValueError("GPU水面の保存値が不正です")
    if fn(*args, ptr(raw), size) != size:
        raise ValueError("GPU水面の転送に失敗しました")
    return raw


def snapshot(renderer, sim, t):
    from hashlib import sha256
    renderer._bind()
    bind(renderer, sim, t, np.zeros(192, np.float32))
    first = min(sim._saved) if sim.steps is not None or sim.rain or sim.breakers else 0
    tick = sim.tick_at(t)
    raw = _history(renderer, sim, tick-first)
    return dict(version=1, first=first, tick=tick, n=sim.n, raw=raw, digest=sha256(raw).hexdigest())


def resume(renderer, sim, t, data):
    from hashlib import sha256
    from .fluid import DT
    first, tick, raw = data["first"], data["tick"], data["raw"]
    if (data["version"] != 1 or sim.n != data["n"] or type(first) is not int
            or type(tick) is not int or not 0 <= first <= tick <= 2147483647
            or tick != sim.tick_at(t) or not isinstance(raw, np.ndarray)
            or raw.dtype != np.uint8 or raw.ndim != 1 or sha256(raw).hexdigest() != data["digest"]):
        raise ValueError("GPU水面の時刻またはデータが一致しません")
    sim._reset(first)
    renderer._bind()
    bind(renderer, sim, first*DT, np.zeros(192, np.float32))
    _history(renderer, sim, tick-first, raw)
    renderer._water_tick = tick
