"""接触の計算。動画は5反復で全候補、120Hzは2反復で優先32件まで。"""
import ctypes as ct
import numpy as np
from .layers import native

I,F,A = ct.c_int,ct.c_double,ct.c_void_p

# 呼出元が明示した優先度を保つ。実時間補正の区間だけ現在の通常スレッドを一段上げる。
if hasattr(ct,"WinDLL"):
    _api = ct.WinDLL("kernel32",use_last_error=True)
    _thread = A(-2)  # GetCurrentThread の擬似ハンドル。呼び出したスレッドを指す。
    _get = _api.GetThreadPriority
    _set = _api.SetThreadPriority
    _get.argtypes = [A]
    _set.argtypes = [A,I]

    def begin_tick():
        return _get(_thread)==0 and _set(_thread,1)

    def end_tick():
        if not _set(_thread,0):
            raise ct.WinError(ct.get_last_error())
else:
    def begin_tick():
        return False

    def end_tick():
        pass


class Batch(ct.Structure):
    _fields_ = [(k,I) for k in "nb ng nj ns np nk".split()]+[
        (k,A) for k in "roots parent bones chain joint si sj slot row col a0 b0 angle val rad".split()]


class Fast:
    begin_tick = staticmethod(begin_tick)
    end_tick = staticmethod(end_tick)

    def __init__(self,g,nb,live=True):
        lib = self.lib = native()
        lib.body_new.argtypes = [ct.POINTER(Batch)]
        lib.body_new.restype = A
        lib.body_reset.argtypes = lib.body_free.argtypes = [A]
        lib.body_reset.restype = lib.body_free.restype = None
        lib.body_start.argtypes = [A,A,A,F,A,A]
        lib.body_end.argtypes = [A,A,A,F,I,A,A,A]
        mat = g.A
        self.arrays = [np.ascontiguousarray(v,np.int32) for v in (
            g.root,g.parent,g.bones,g.chain,g.joints,g.i,g.j,g.slot,mat.indptr,mat.indices)]
        self.angle = np.zeros((len(g.root),3))
        self.arrays += [np.ascontiguousarray(v,np.float64) for v in (g.a0,g.b0,self.angle,mat.data,g.rad)]
        self.nb = nb
        self.batch = Batch(nb,len(g.root),len(g.joints),len(g.group),len(g.i),len(g.bones),
                           *(v.ctypes.data for v in self.arrays))
        self.h = lib.body_new(ct.byref(self.batch))
        if not self.h:
            raise MemoryError("接触計算の作業領域を確保できません")
        self.candidates = np.empty((len(g.i),20))
        self.selected = np.empty(len(g.i),np.int32)
        self.capacity = 32 if live else len(g.i)
        if not live:
            lib.body_movie.argtypes = [A]
            lib.body_movie.restype = None
            lib.body_movie(self.h)
        self.hit,self.time = np.empty(self.capacity,np.int32),np.empty(self.capacity)
        self.stats = np.empty(2)
        self.out = self.candidates.ctypes.data,self.selected.ctypes.data
        self.result = self.hit.ctypes.data,self.time.ctypes.data,self.stats.ctypes.data

    def __del__(self):
        if getattr(self,"h",None):
            self.lib.body_free(self.h)

    def reset(self):
        self.lib.body_reset(self.h)
        self.angle.fill(0.)

    def apply(self,g,D,P,dt):
        if D.shape!=(self.nb,3,3) or P.shape!=(self.nb,3) or not D.flags.writeable or not P.flags.writeable:
            raise ValueError("骨数または姿勢の書き込み先が不正です")
        d,p = np.ascontiguousarray(D,np.float64),np.ascontiguousarray(P,np.float64)
        args = self.h,d.ctypes.data,p.ctypes.data,dt
        count = self.lib.body_start(*args,*self.out)
        stats = g.stats
        if count>self.capacity:
            stats["ccd_deferred"] += count-self.capacity
            candidates = np.sort(np.argpartition(-self.candidates[:count,19],self.capacity-1)[:self.capacity])
        else:
            candidates = range(count)
        hits = 0
        for i in candidates:
            a = self.candidates[i]
            yes,t = g.ccd.point_edge_ccd(a[:3],a[3:6],a[6:9],a[9:12],a[12:15],a[15:18],a[18])
            if yes:
                self.hit[hits],self.time[hits] = self.selected[i],t
                hits += 1
        changed = self.lib.body_end(*args,hits,*self.result)
        if changed:
            if d is not D: D[:] = d
            if p is not P: P[:] = p
        stats["steps"] += 1
        stats["ccd_tests"] += min(count,self.capacity)
        stats["ccd_hits"] += hits
        stats["corrected"] += changed
        stats["peak_mm"] = max(stats["peak_mm"],float(self.stats[0])*1000*g.scale)
        stats["remaining_mm"] = max(stats["remaining_mm"],float(self.stats[1])*1000*g.scale)
        g.prev = True
