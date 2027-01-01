"""EI16. 前もって用意するのは静止形状と接合だけ。入力時に破断して120 Hzを同期実行。"""
import ctypes as ct
import weakref
import sys
from contextlib import contextmanager, ExitStack
from threading import get_ident
from time import perf_counter_ns
import numpy as np
from ..physics.rapier import ShardWorld, load, P, D
from ..vfx import fields
from ..vfx.fracture import Structure
from .rubble import ContactFrames


class _ContactBuffer:
    """View of native doubles, valid only up to the next call on this wall."""
    __slots__=('__array_interface__',)

    def __init__(self,ptr,count,width):
        if count<=0 or not ptr.value:
            raise ValueError('接触データの件数かアドレスが不正です')
        # Avoid generating and caching a different ctypes array type for each contact count.
        self.__array_interface__=dict(version=3,shape=(count,width),typestr=np.dtype(np.float64).str,
                                      data=(ptr.value,True))


class ImpactWall:
    """One wall on a floor. step(hit) reads the current input, advancing exactly one tick.

    boxes uses VX13 box contacts. rapier requires a complete release on the first hit.
    Further hits affect released pieces and can break remaining bonds in boxes mode.
    """
    def __init__(self, design, *, solver='boxes', workers=0, iterations=3, rest=False):
        if solver not in ('rapier','boxes') or type(iterations)!=int or not 1<=iterations<=10:
            raise ValueError("破片の計算方式または反復回数が不正です")
        if 'vault' in design or design.get('hits'):
            raise ValueError("地上の壁を指定し、打撃はstepの時点で渡してください")
        if solver=='boxes' and workers not in (0,1):
            raise ValueError("箱専用の計算は1スレッドです")
        if type(workers)!=int or (solver=='rapier' and iterations!=3):
            raise ValueError("スレッド数は整数、反復数の変更は箱専用です")
        self.wall=w=Structure(dict(design,hits=[]),release_only=True)
        self.count=w.n
        if type(rest)!=bool or (rest and solver!='boxes'):
            raise ValueError("床上の休止は箱専用です")
        self.rest=rest
        self.asleep=np.zeros(w.n,bool)
        self.events=ContactFrames()
        self.iterations=iterations
        self.tick=0
        self.divisions=0
        self.peak_depth=0.
        self.closed=False
        self._owner=None
        self.world=None
        if solver=='rapier':
            world=self.world=ShardWorld(workers=workers)
            try:
                for i,r in enumerate(w.a):
                    world.add_box(r[18:21],pos=r[:3],mass=w.mass[i] if i<w.n else 0.,
                                  friction=w.q['friction'],restitution=w.q['bounce'])
                world.prepare()
                self.lib=world.lib
                self.lib.ei_velocities.argtypes=[P,D,ct.c_size_t]
                self.lib.ei_velocities.restype=ct.c_int
            except BaseException:
                world.close()
                raise
        else:
            lib=self.lib=load()
            lib.ei_boxes_new.argtypes=[ct.c_int]
            lib.ei_boxes_new.restype=P
            lib.ei_boxes_free.argtypes=[P]
            lib.ei_boxes_free.restype=None
            lib.ei_boxes_step.argtypes=[P,D,ct.c_int,ct.c_double,ct.c_double,ct.c_int,
                                        ct.POINTER(P),ct.POINTER(ct.c_int)]
            lib.ei_boxes_step.restype=ct.c_int
            lib.ei_boxes_events.argtypes=[P,D,ct.c_int,ct.c_int,P,ct.POINTER(P)]
            lib.ei_boxes_events.restype=ct.c_int
            self.handle=lib.ei_boxes_new(w.n)
            if not self.handle:raise RuntimeError("箱専用の計算を初期化できません")
            self._release=weakref.finalize(self,lib.ei_boxes_free,self.handle)

    def __enter__(self):return self

    def __exit__(self,*args):self.close()

    def close(self):
        if self._owner not in (None,get_ident()):raise RuntimeError("描画の終了後に閉じてください")
        if not self.closed:
            if self.world is None:self._release()
            else:self.world.close()
            self.closed=True

    def poses(self):
        if self._owner not in (None,get_ident()):raise RuntimeError("描画中は引数の姿勢を使ってください")
        if self.world is not None:return self.world.transforms(self.count)
        body=self.wall.a[:self.count]
        return np.concatenate([body[:,:3],body[:,9:18].reshape(-1,3,3).transpose(0,2,1).reshape(-1,9)],axis=1)

    def _hit(self,hit):
        fields(hit,dict(at=3,radius=(.01,100),impulse=(0,50000)),[],"hit")
        if len(hit)!=3:raise ValueError("打撃にはat、radius、impulseが必要です")
        w=self.wall
        body=w.a[:self.count]
        if self.world is not None and self.tick:
            pose=self.poses()
            body[:,:3]=pose[:,:3]
            body[:,9:18]=pose[:,3:].reshape(-1,3,3).transpose(0,2,1).reshape(-1,9)
            body[:,3:9]=self.world._state[:self.count,7:13]
        w.hit(hit)
        # Structure.hit restores inverse mass for every released body before applying input.
        self.asleep.fill(False)
        body[:,3:9]=np.round(body[:,3:9],12)
        if self.world is not None:
            if not w.broken.all():
                w.reset()
                raise ValueError("Rapierの即時入力は初撃で全接合が外れる設定に対応します")
            motion=np.ascontiguousarray(body[:,3:9])
            if self.lib.ei_velocities(self.world.handle,motion,self.count):
                self.close()
                raise RuntimeError("初速の反映に失敗しました")
            self.world._state[:self.count,7:13]=motion

    def step(self,hit=None):
        if self._owner not in (None,get_ident()):raise RuntimeError("描画中に刻みを追加できません")
        if self.closed:raise RuntimeError("終了した壁です")
        if not self.tick and hit is None:raise ValueError("初回の打撃を指定してください")
        start=perf_counter_ns()
        if hit is not None:self._hit(hit)
        if self.world is None:
            a=self.wall.a
            ptr=P()
            size=ct.c_int()
            self.divisions=self.lib.ei_boxes_step(self.handle,a,len(a),self.wall.q['bounce'],
                         self.wall.q['friction'],self.iterations,ct.byref(ptr),ct.byref(size))
            if self.divisions<=0 or not np.isfinite(a).all():
                self.close()
                raise RuntimeError("箱の速度または分割数が計算範囲を超えました")
            # C++ buffer is valid only until the next call. Read the raw depths before fetching merged events.
            rows=(np.asarray(_ContactBuffer(ptr,size.value,11))
                  if size.value else np.empty((0,11)))
            if len(rows):self.peak_depth=max(self.peak_depth,float(rows[:,8].max()))
            count=self.lib.ei_boxes_events(self.handle,a,self.count,hit is not None,
                    self.asleep.ctypes.data if self.rest else None,ct.byref(ptr))
            if count<0:
                self.close()
                raise RuntimeError("接触の集約に失敗しました")
            events=(np.array(_ContactBuffer(ptr,count,12),copy=True)
                    if count else np.empty((0,12)))
        else:
            self.world.step()
            self.divisions=self.world.divisions
            rows=self.world.contact_rows
            self.peak_depth=self.world.max_penetration
            events=self.events.update(rows)
        pose=self.poses()
        self.tick+=1
        return self.tick-1,pose,events,(perf_counter_ns()-start)/1e6


@contextmanager
def frame_priority(enabled):
    """Windows限定。呼び出したスレッドだけ通常より1段上げて終了時に戻す。"""
    if not enabled:
        yield
        return
    if sys.platform!="win32":raise ValueError("スレッド優先度の選択はWindows専用です")
    lib=ct.WinDLL('kernel32',use_last_error=True)
    lib.GetCurrentThread.restype=ct.c_void_p
    lib.GetThreadPriority.argtypes=[ct.c_void_p]
    lib.SetThreadPriority.argtypes=[ct.c_void_p,ct.c_int]
    thread=lib.GetCurrentThread()
    old=lib.GetThreadPriority(thread)
    if old==0x7fffffff or not lib.SetThreadPriority(thread,max(old,1)):
        raise ct.WinError(ct.get_last_error())
    try:yield
    finally:
        if not lib.SetThreadPriority(thread,old):raise ct.WinError(ct.get_last_error())

class Frame60:
    """1入力ごとに2刻み。中間時点の絵と後半の物理が両方終わるまで戻らない。"""
    def __init__(self,wall,*,foreground=False):
        self.foreground=foreground
        self.wall=wall
        self.pool=None

    def __enter__(self):
        from concurrent.futures import ThreadPoolExecutor
        if self.pool is not None or self.wall.closed or self.wall._owner is not None:
            raise RuntimeError("使用中または終了済みの壁です")
        with ExitStack() as setup:
            setup.enter_context(frame_priority(self.foreground))
            pool=setup.enter_context(ThreadPoolExecutor(max_workers=1))
            self.worker=pool.submit(get_ident).result()
            if self.foreground:
                # The priority must be restored on the same OS thread before shutdown.
                priority=frame_priority(True)
                pool.submit(priority.__enter__).result()
                setup.callback(lambda:pool.submit(priority.__exit__,None,None,None).result())
            self.pool=pool
            self._setup=setup.pop_all()
        return self

    def __exit__(self,*args):
        try:self._setup.close()
        finally:self.pool=None

    def step(self,draw,hit=None):
        if self.pool is None or not callable(draw) or self.wall._owner is not None:
            raise RuntimeError("描画関数と実行状態を確認してください")
        first=self.wall.step(hit)
        self.wall._owner=self.worker
        try:
            pending=self.pool.submit(self.wall.step)
            try:
                image=draw(first[1])
            finally:
                last=pending.result()
        finally:
            self.wall._owner=None
        return first,last,image
