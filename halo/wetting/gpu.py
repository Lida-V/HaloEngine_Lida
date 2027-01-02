# Copyright (c) 2027 Lida
"""濡れ面の倍精度OpenCL経路。標準は実入力の転送込みでCPUと比較してから選ぶ。"""
from contextlib import ExitStack
import ctypes as ct
import os
import threading
import time
import numpy as np
from ..core import compute
from ..core.opencl import P,U,S,I,check

_mode = os.environ.get("HALO_WET_GPU","auto").lower()
if _mode not in ("auto","cpu","gpu"): _mode = "auto"
_guard = threading.Lock()
_engine = None
_failed = False
_comparisons = {}
_cpu_cost = {}
_retry = {}
_stats = dict(used=0,fallback=0,cpu=0,trials=0,backoffs=0,error=None,device=None)
MIN_FACES = 8192


def configure(mode="auto"):
    """現在のプロセスに対する設定。HALO_COMPUTE=cpu を優先する。"""
    if mode not in ("auto","cpu","gpu"): raise ValueError("auto, cpu, gpu")
    global _mode
    _mode = mode


def status():
    return dict(_stats,mode=_mode)


class FilmGPU:
    sequence = (
        ("geometry","faces props area params centers coeff"),
        ("widths","vertices centers edges props params conductance edge_data moved"),
        ("pressure","ptr edges edge_data mass props area coeff p mobility params"),
        ("flux","edges edge_data conductance p mobility params dm"),
        ("limit_out","ptr dm mass factor params"),
        ("apply_flux","ptr edges dm factor mass moved params"))

    def __init__(self,dev):
        from .gpu_kernels import SOURCE
        self.dev = dev
        d = dev.d
        write = d.clEnqueueWriteBuffer
        write.restype,write.argtypes = I,[P,P,U,S,S,P,U,P,P]
        self.memory = ExitStack()
        self.key = None
        self.mapping = None
        with ExitStack() as stack:
            prog = dev.create(stack,"ProgramWithSource",dev.ctx,1,ct.byref(ct.c_char_p(SOURCE)),None)
            check(d.clBuildProgram(prog,1,ct.byref(dev.id),b"",None,None))
            self.kernels = [dev.create(stack,"Kernel",prog,k.encode()) for k,_ in self.sequence]
            dev.stack.enter_context(stack.pop_all())
        dev.stack.callback(self.memory.close)

    def _allocate(self,n,m,v):
        if self.key==(n,m,v): return
        self.memory.close()
        self.key,self.mapping = None,None
        dev = self.dev
        sizes = dict(vertices=v*24,faces=n*72,props=24*n,area=n*8,params=56,conductance=8*m,
                     centers=n*24,coeff=16*n,edges=16*m,ptr=16*n,mass=8*n,edge_data=16*m,
                     p=8*n,mobility=8*n,dm=8*m,factor=8*n,moved=8*m)
        self.buffers = {}
        for name,size in sizes.items():
            self.buffers[name] = dev.create(self.memory,"Buffer",dev.ctx,1,size,None)
        for kernel,(_,names) in zip(self.kernels,self.sequence):
            for index,name in enumerate(names.split()):
                check(dev.d.clSetKernelArg(kernel,index,ct.sizeof(P),ct.byref(self.buffers[name])))
        self.key = n,m,v
        self.sizes = sizes

    def _topology(self,n,v,indices):
        if self.mapping and all(np.array_equal(a,b) for a,b in zip(indices,self.mapping)):
            return None
        if any(t.ndim!=1 or t.dtype.kind not in "iu" or len(t)!=len(indices[0])
               or t.min()<0 or t.max()>=limit for t,limit in zip(indices,(n,n,v,v))):
            raise ValueError("面や共有辺の番号が範囲外です")
        edges = np.column_stack(indices).astype(np.int32)
        if np.any(edges[:,0]==edges[:,1]): raise ValueError("同一面への接続")
        ids = edges[:,:2].ravel()
        degree = np.bincount(ids,minlength=n)
        if degree.max()>3: raise NotImplementedError("分岐面は CPU 計算")
        order = np.argsort(ids,kind="stable")
        pos = np.arange(len(ids)) - np.repeat(np.cumsum(degree)-degree,degree)
        ptr = np.zeros((n,4),np.int32)
        ptr[ids[order],pos] = (order//2+1)*((order%2)*2-1)
        return edges,ptr

    def solve(self,kg,vertices,faces,area,props,indices,c,params,steps):
        n,m,v = len(kg),len(indices[0]),len(vertices)
        self._allocate(n,m,v)
        new = self._topology(n,v,indices)
        d,queue = self.dev.d,self.dev.queue
        # 非同期転送元を最後の読戻しまで保持する。
        refs = []
        def send(key,a,dtype=np.float64):
            src = np.ascontiguousarray(a,dtype)
            if src.nbytes!=self.sizes[key]: raise ValueError("水分配列の大きさを確認してください")
            refs.append(src)
            check(d.clEnqueueWriteBuffer(queue,self.buffers[key],0,0,src.nbytes,src.ctypes.data,
                                         0,None,None))
        def launch(k,size):
            # 素数の辺数でも十分な作業グループが組めるよう切り上げる。
            check(d.clEnqueueNDRangeKernel(queue,self.kernels[k],1,None,ct.byref(S((size+127)//128*128)),
                                          None,0,None,None))
        try:
            if new is not None:
                self.mapping = None
                send("edges",new[0],np.int32)
                send("ptr",new[1],np.int32)
            send("params",params)
            send("mass",kg)
            send("area",area)
            send("props",props)
            send("vertices",vertices)
            send("faces",faces)
            send("conductance",c)
            launch(0,n)
            launch(1,m)
            for _ in range(steps):
                launch(2,n)
                launch(3,m)
                launch(4,n)
                launch(5,n)
            mass,moved = np.empty(n),np.empty(m)
            for key,dst,block in (("mass",mass,0),("moved",moved,1)):
                check(d.clEnqueueReadBuffer(queue,self.buffers[key],block,0,dst.nbytes,dst.ctypes.data,
                                            0,None,None))
            if new is not None: self.mapping = tuple(x.copy() for x in indices)
        except BaseException:
            d.clFinish(queue)
            raise
        total = moved.sum()
        if (not np.isfinite(total+mass.sum()) or mass.min()<0 or
                not np.isclose(mass.sum(),kg.sum(),rtol=5.e-13,atol=1.e-18)):
            raise RuntimeError("GPU の水量収支")
        return mass,total


def _prepare(dev):
    global _engine,_failed
    try:
        _engine = FilmGPU(dev)
        _stats["device"] = dev.name
    except (RuntimeError,MemoryError,OSError,AttributeError) as e:
        _failed = True
        _stats["error"] = str(e)


def _optimize():
    global _failed
    if _failed or not compute.start(wait=True):
        _failed = True
        _stats["error"] = "OpenCL FP64 device unavailable"
        return
    dev = max(compute._devices,key=lambda d:(not d.shared,d.total))
    _prepare(dev)


_thread = None


def start(wait=False):
    global _thread
    if _mode=="cpu" or os.environ.get("HALO_COMPUTE","").lower()=="cpu": return False
    if _thread is None:
        with _guard:
            if _thread is None:
                worker = threading.Thread(target=_optimize,name="wetting-opencl",daemon=True)
                try:
                    worker.start()
                except RuntimeError as e:
                    _stats["error"] = str(e)
                    return False
                _thread = worker
    if wait: _thread.join()
    return _engine is not None and not _failed


def dispatch(kg,vertices,faces,area,props,dt,indices,quality,gravity,c,resolution,cpu):
    """cpu() は呼出元の kg を更新する。GPUの候補はコピー上で検証後に反映。"""
    global _failed
    mode = _mode
    n,m,v = len(kg),len(indices[0]),len(vertices)
    if mode=="cpu" or (mode=="auto" and n<MIN_FACES):
        _stats["cpu"] += 1
        return cpu()
    if not start(wait=mode=="gpu") or not _guard.acquire(False):
        _stats["fallback"] += 1
        return cpu()
    try:
        steps = max(1,int(np.ceil(dt*(240 if quality=="bake" else 60))))
        key = (n.bit_length(),m.bit_length(),steps.bit_length(),quality)
        if mode=="auto" and key in _retry:
            if time.perf_counter()<_retry[key]:
                _stats["cpu"] += 1
                return cpu()
            del _retry[key]
            _comparisons.pop(key,None)
        tests = _comparisons.setdefault(key,[])
        if mode=="auto" and len(tests)==3 and np.median(tests)>=.9:
            _stats["cpu"] += 1
            return cpu()
        if (not compute._fits(_engine.dev,n*256+m*80+v*32+40,max(72*n,16*m,24*v,40),compute.budget())
                or steps>512):
            _stats["fallback"] += 1
            return cpu()
        t = time.perf_counter()
        params = (*gravity,resolution,dt/steps,n,m)
        try:
            mass,moved = _engine.solve(kg,vertices,faces,area,props,indices,c,params,steps)
        except NotImplementedError:
            _stats["fallback"] += 1
            return cpu()
        except (RuntimeError,MemoryError,OSError) as e:
            _stats["error"] = str(e)
            _stats["fallback"] += 1
            _failed = True
            return cpu()
        elapsed = time.perf_counter()-t
        if mode=="auto" and len(tests)<3:
            t = time.perf_counter()
            reference = cpu()
            cost = max(1.e-10,time.perf_counter()-t)
            _cpu_cost[key] = cost
            tests.append(elapsed/cost)
            _stats["trials"] += 1
            if (not np.allclose(mass,kg,rtol=1.e-9,atol=1.e-18) or
                    not np.isclose(moved,reference[0],rtol=1.e-9,atol=1.e-18)):
                _stats["error"] = "CPU comparison mismatch"
                _failed = True
            if elapsed>max(.05,4*cost):
                _retry[key] = time.perf_counter()+5.
                _stats["backoffs"] += 1
            return reference
        # 他の描画処理などで転送込みの時間が急増した場合は、次の数秒をCPUへ。
        if mode=="auto" and elapsed>max(.05,4*_cpu_cost.get(key,elapsed)):
            _retry[key] = time.perf_counter()+5.
            _stats["backoffs"] += 1
        kg[:] = mass
        _stats["used"] += 1
        return moved,kg/(props[0]*area)
    finally:
        _guard.release()
