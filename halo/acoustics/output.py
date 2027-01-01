"""操作スレッドから独立した追跡音声の実行。送信待ちはここだけで行う。"""
from collections import deque
import ctypes as ct
import sys
from threading import Condition,Thread
from time import perf_counter_ns


def realtime(period_ms=1000/120,work_ms=3.5):
    """呼んだスレッドを、macOS の音の処理と同じ「決まった間隔で必ず動かす」扱いにする。変えられたら True。

    普通の扱いだと、CPU が空いていても起こすのが遅れ、128音の計算が締切を越えることがある。
    権限は要らず、このスレッドだけに効く。ほかの OS では何もしない。"""
    if sys.platform!="darwin": return False
    class Base(ct.Structure): _fields_=[("numer",ct.c_uint32),("denom",ct.c_uint32)]
    try:
        lib,base=ct.CDLL(None),Base()
        lib.pthread_self.restype=ct.c_void_p
        lib.pthread_mach_thread_np.argtypes,lib.pthread_mach_thread_np.restype=[ct.c_void_p],ct.c_uint32
        lib.thread_policy_set.argtypes=[ct.c_uint32,ct.c_int,ct.c_void_p,ct.c_uint32]
        if lib.mach_timebase_info(ct.byref(base)) or not base.numer: return False
        ticks=[int(ms*1e6*base.denom/base.numer) for ms in (period_ms,work_ms,period_ms)]
        policy=(ct.c_uint32*4)(*ticks,1)          # 間隔、計算、締切、途中で譲ってよい
        return lib.thread_policy_set(lib.pthread_mach_thread_np(lib.pthread_self()),2,policy,4)==0
    except (AttributeError,OSError):
        return False


class Output:
    def __init__(self,render,limit,drain=None):
        self.render=render
        self.drain=drain
        self.draining=False
        self.pending=False
        self.trace=None
        self.limit=limit
        self.condition=Condition()
        self.jobs=deque()
        self.running=False
        self.closed=False
        self.error=None
        self.realtime=False
        self.clear()
        self.thread=Thread(target=self.run,name="HaloOutput",daemon=True)
        self.thread.start()

    def clear(self):
        self.accepted=self.finished=self.full=self.events_lost=self.depth=0
        self.max_wait_ns=self.max_end_ns=self.end_late=0
        self.pending=self.draining=False

    def check(self):
        if self.error is not None:
            raise RuntimeError("音響スレッドが停止しました") from self.error

    def push(self,block,period):
        # 先頭の打撃を押し出さない。満杯のときもゲーム側で待ち合わせない。
        with self.condition:
            self.check()
            if self.closed: raise RuntimeError("音響の終了後は送信できません")
            if len(self.jobs)>=self.limit:
                self.full+=1
                self.events_lost+=len(block[4])
                return False
            self.jobs.append((perf_counter_ns(),period,block))
            self.accepted+=1
            self.depth=max(self.depth,len(self.jobs))
            self.condition.notify()
            return True

    def run(self):
        self.realtime=realtime()
        while True:
            with self.condition:
                # 短音の途中で操作が止まっても、準備済みの音は送り切る。
                self.condition.wait_for(lambda:self.closed or self.jobs or self.draining,
                                        timeout=.025 if self.pending else None)
                sending=not self.jobs
                if sending:
                    if not self.pending:
                        if self.closed: return
                        self.draining=False
                        self.condition.notify_all()
                        continue
                else:
                    stamp,period,block=self.jobs.popleft()
                self.running=True
            try:
                if sending:
                    self.drain()
                    self.pending=False
                    continue
                wait=perf_counter_ns()-stamp
                self.max_wait_ns=max(self.max_wait_ns,wait)
                self.pending=bool(self.render(*block))
                total=perf_counter_ns()-stamp
                if self.trace is not None: self.trace.append((wait,total-wait,total))
                self.max_end_ns=max(self.max_end_ns,total)
                self.end_late+=int(total>period)
                self.finished+=1
            except BaseException as exc:
                with self.condition:
                    self.error=exc
                    self.jobs.clear()
                    self.closed=True
                return
            finally:
                with self.condition:
                    self.running=False
                    self.condition.notify_all()

    def flush(self,discard=False):
        with self.condition:
            if discard: self.jobs.clear()
            self.condition.wait_for(lambda:not self.running and not self.jobs)
            self.check()
            if discard: self.clear()
            elif self.pending:
                self.draining=True
                self.condition.notify_all()
                self.condition.wait_for(lambda:not self.draining or self.error)
                self.check()

    def close(self):
        with self.condition:
            self.closed=True
            self.condition.notify_all()
        self.thread.join()
        self.check()

    def timing(self):
        return dict(queued=self.accepted,finished=self.finished,full=self.full,
                    events_lost=self.events_lost,peak_depth=self.depth,late=self.end_late,
                    max_wait_ms=self.max_wait_ns/1e6,max_finish_ms=self.max_end_ns/1e6)
