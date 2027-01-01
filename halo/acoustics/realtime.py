"""先読みと実時間の品質制御。速度不足でも高優先度の応答は維持する。"""
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from . import fields,num


def settings(cfg):
    opts=cfg.get("realtime",{})
    fields(opts,("voices","ahead","far_m","adaptive","priority","workers","pipeline","reflect_voices","other_order",
                 "independent","queue_blocks","response_stride","prebuffer"),"realtime")
    if "prebuffer" in opts and (not opts.get("independent") or type(opts["prebuffer"])!=int
                                 or not 1<=opts["prebuffer"]<=12):
        raise ValueError("prebuffer は独立再生で1〜12を指定してください")
    if type(opts.get("response_stride",1))!=int or opts.get("response_stride",1) not in (1,2,4):
        raise ValueError("response_stride は1、2、4のいずれか")
    if type(opts.get("independent",False))!=bool: raise ValueError("independent は真偽値")
    if opts.get("independent") and opts.get("pipeline"): raise ValueError("独立再生と1刻み遅延の同時指定はできません")
    if "queue_blocks" in opts and (not opts.get("independent") or type(opts["queue_blocks"])!=int
                                  or not 1<=opts["queue_blocks"]<=120):
        raise ValueError("queue_blocks は独立再生で1〜120を指定してください")
    if type(opts.get("other_order",1))!=int or opts.get("other_order",1) not in (0,1):
        raise ValueError("other_order は0か1")
    if type(opts.get("workers",1))!=int or not 1<=opts.get("workers",1)<=4:
        raise ValueError("workers は1〜4")
    if type(opts.get("pipeline",False))!=bool: raise ValueError("pipeline は真偽値")
    cap=opts.get("reflect_voices",32)
    if type(cap)!=int or cap not in (32,64,96,128) or type(opts.get("voices",32))!=int or cap>opts.get("voices",32):
        raise ValueError("reflect_voices は同時音数以下の32の倍数")
    if type(opts.get("voices",32))!=int or opts.get("voices",32) not in (32,64,128):
        raise ValueError("同時音数は32、64、128")
    if opts and not cfg["space"]["tracking"]: raise ValueError("realtime には tracking が必要です")
    num(opts.get("ahead",0),"ahead",0,5)
    num(opts.get("far_m",0),"far_m",0,1e5)
    num(opts.get("priority",1),"priority",0,9)
    if type(opts.get("adaptive",False))!=bool: raise ValueError("adaptive は真偽値")


class Scheduler:
    def __init__(self,cfg,synth):
        self.opts=cfg.get("realtime",{})
        self.limit=self.opts.get("voices",32)
        self.synth=synth
        self.ahead=self.opts.get("ahead",0)
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix="HaloAudio") if self.ahead else None
        extra=min(self.opts.get("workers",1),self.limit//32)-1
        self.echo_pool=ThreadPoolExecutor(max_workers=extra,thread_name_prefix="HaloEcho") if extra else None
        self.mixer=ThreadPoolExecutor(max_workers=1,thread_name_prefix="HaloMix") if self.opts.get("pipeline") else None
        self.finish=None
        self.pending={}
        self.reset()

    def reset(self):
        for f in self.pending.values(): f.cancel()
        self.pending.clear()
        self.ready=self.missed=self.simple=self.changes=0
        self.reduced=False
        self.load=0.

    def close(self):
        try:
            if self.finish: self.finish()
        finally:
            self.finish=None
            for name in ("mixer","echo_pool","pool"):
                pool=getattr(self,name)
                if pool: pool.shutdown(wait=True,cancel_futures=True)
                setattr(self,name,None)

    def reflections(self,groups,voices,n,listener,out):
        if groups[0].wide:
            out+=groups[0].mix(voices,n,listener)
            return
        cap=self.opts.get("reflect_voices",self.limit)
        if len(voices)>cap:
            voices.sort(key=lambda v:v.priority,reverse=True)
        tasks=[]
        for i in range(0,len(voices),32):
            group=groups[i//32]
            order=group.order if i<cap else self.opts.get("other_order",1)
            tasks.append((group,voices[i:i+32],order))
        pool=self.echo_pool
        if not pool or len(tasks)<2:
            for g,b,o in tasks: out+=g.mix(b,n,listener,order=o)
            return
        # 組ごとに専用の応答履歴を使う。完了順に依存せず、直列版と同順に加算。
        def worker(g,b,o):
            raised=g.priority and g.priority(1)
            try: return g.mix(b,n,listener,order=o)
            finally:
                if raised: g.priority(0)
        jobs=[pool.submit(worker,g,b,o) for g,b,o in tasks[1:]]
        try:
            g,b,o=tasks[0]
            out+=g.mix(b,n,listener,order=o)
            for f in jobs: out+=f.result()
        finally:
            for f in jobs:
                if not f.done(): f.exception()

    def plan(self,t,queue,prepared):
        if not self.pool: return
        for e in queue:
            if e["t"]>t+self.ahead or len(self.pending)>=12: break
            if id(e) in prepared or id(e) in self.pending or self.synth.shared_clip(e) is not None: continue
            self.pending[id(e)]=self.pool.submit(self.synth.render,e)

    def fetch(self,e):
        f=self.pending.pop(id(e),None)
        if f:
            if f.done():
                self.ready+=1
                return f.result()
            self.missed+=1
            f.cancel()
        return self.synth.render(e)

    def observe(self,ratio):
        if not self.opts.get("adaptive"): return
        self.load=.875*self.load+.125*min(3.,ratio)
        if self.load>(.45 if self.reduced else .82):
            state=True
        else: state=False
        if state!=self.reduced: self.changes+=1
        self.reduced=state

    def simplify(self,v,eye,adaptive=True):
        far=self.opts.get("far_m",0)
        reduced=adaptive and self.reduced
        if not (far or reduced) or v.priority>self.opts.get("priority",1): return False
        if not reduced and np.linalg.norm(v.position+v.velocity*v.clock-eye)<far: return False
        self.simple+=1
        return True
