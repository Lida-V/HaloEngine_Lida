"""操作中の発音。物理の固定刻みで更新し、描画回数に依存させない。"""
import ctypes
from time import perf_counter_ns, sleep
from collections import deque
import numpy as np
from .contact import Capture
from .synth import Synth
from .space import Space
from .scene import group, flow_level


class LiveAudio:
    def __init__(self,game):
        self.cfg=cfg=game.bank.design
        self.synth=Synth(cfg,game.path.parent,game.bank,live=True)
        self.space=Space(cfg,game.st.world)
        self.ears=None
        if self.space.measured or "hearing" in cfg:
            from ..film.camera import direction
            self.direction=direction
        self.heard=deque(maxlen=2000)
        self.stream=cfg["space"]["tracking"]
        if self.stream:
            from .tracking import Voice
            self.voice_type=Voice
        from .realtime import Scheduler
        self.scheduler=Scheduler(cfg,self.synth)
        if "hearing" in cfg:
            from .hearing.live import Ears
            from .hearing import prepare
            probes=prepare(cfg,game.path.parent,game.st.world,game.st.spec)
            self.ears=Ears(cfg,self.space,self.scheduler.limit,game.bank,probes)
        self.pending_mix=None
        self.output=None
        from .pace import Pace
        self.pace=Pace()
        self.commands=[]
        self.preroll=[]
        self.prebuffer=self.scheduler.opts.get("prebuffer",1)
        self.scheduled={id(e) for e in cfg["events"]}
        self.extended=bool(self.space.s.get("zones") or self.space.s.get("surfaces") or self.space.s.get("edge_paths",1)>1)
        self.batch=self.stream and self.space.measured and not (self.space.walls or self.space.tree or self.space.moving)
        self.direct=None
        if self.batch:
            from .batch import degrees
            from .fast import library,Direct
            degrees()
            if library() is not None: self.direct=Direct()
        self.backend="native" if self.direct else "scipy"
        self.echo=None
        if self.stream and self.space.measured and (self.space.tree is not None or self.space.moving
                or (self.space.s["paths"] and self.space.walls)):
            from .echo import prepare,Echo
            opts=self.scheduler.opts
            limit=self.scheduler.limit
            wide=(limit==128 and opts.get("independent",False) and opts.get("workers",1)==1
                  and opts.get("response_stride",1)==1 and opts.get("reflect_voices",limit)==limit)
            self.echo=prepare(self.space,wide=wide)
            if self.echo:
                self.backend="native_echo"
                self.groups=[self.echo]+[Echo(self.space,self.echo.fn,self.echo)
                                         for _ in range(1,limit//self.echo.capacity)]
                for index,mixer in enumerate(self.groups):
                    mixer.stride=opts.get("response_stride",1)
                    mixer.phase=index%mixer.stride
                if opts.get("other_order",1)==0:
                    for mixer in self.groups[opts.get("reflect_voices",self.scheduler.limit)//32:]:
                        mixer.prepare_direct()
        self.stage=game.st
        self.bank=game.bank
        self.river=None
        from .river import RiverLoop,spatial
        if cfg["environment"] and spatial(self.stage.world):
            self.river=RiverLoop(cfg["seed"],self.stage.world)
        # 先頭の予約音をロード中に合成し、再開時にも使う。合計約4秒まで。
        self.prepared={}
        if self.stream:
            from ..sound import SR
            remaining=4*SR
            for e in sorted(cfg["events"],key=lambda e:e["t"]):
                if remaining<=0 or e["t"]>1: break
                if self.synth.shared_clip(e) is not None: continue
                x=self.synth.render(e)
                if len(x)>remaining: break
                self.prepared[id(e)]=x
                remaining-=len(x)
        if game.bank.d: self.attach(game.bank)
        self.reset(game.time)

    def attach(self,bank):
        if self.output:
            if self.bank is bank and not self.output.closed: return
            self.output.close()
            self.output=None
            self.bank.audio_scheduler=None
        self.bank=self.synth.bank=bank
        if self.ears: self.ears.bank=bank
        if bank.d and getattr(self, "unplayed", None) is not None:
            from .device_state import restore
            restore(self, self.unplayed)
        s=self.scheduler
        if s.opts.get("independent") and bank.d:
            from .output import Output
            if self.echo and self.echo.wide: self.echo.open_fft()
            self.output=Output(self._output_block,s.opts.get("queue_blocks",8),self._drain)
        if self.output or s.pool or s.mixer or s.echo_pool:
            bank.audio_scheduler=s
            s.finish=self._close_output if self.output else self.flush

    def _close_output(self):
        try:
            self.output.close()
        finally:
            if self.echo and self.echo.wide: self.echo.close_fft()

    def reset(self,t):
        self.flush(discard=True)
        self.commands.clear()
        self.deferred=[]
        self.recovered=0
        self.preroll.clear()
        self.unplayed=None
        self.unsent=None
        self.pace.reset()
        self.coalesced=0
        self.sizes_in_flight=deque(maxlen=24)
        self.cold=True
        self.sent=self.max_preroll_ns=0
        self.levels={}
        self.output_end=0
        for g in getattr(self,"groups",[]):
            g.clear_blocks=g.continued=g.fallback=g.reused=0
            g.step=0
        self.mix_wait=self.mix_max=self.mixed=self.mix_late=0
        self.scheduler.reset()
        from .wardrobe import Wardrobe
        self.cloth=Wardrobe(self.stage,self.cfg)
        self.start=t
        self.voices=[]
        if self.ears: self.ears.reset()
        self.overflow=self.replaced=self.send_failures=self.dropped=0
        self.retries=0
        self.wait_ns=self.compute_late=0
        self.peak_voices=0
        self.ticks=self.late_ticks=self.max_tick_ns=0
        self.reverb=None
        if self.stream and self.cfg["space"]["wet"]:
            from .tracking import Late
            from ..sound import SR
            self.reverb=Late(self.space,SR//120)
        self.block_start=0
        if self.river:self.river.reset()
        if (self.stream or self.river) and self.bank.d:self.bank.d.ha_stream_reset()
        if self.bank.d and hasattr(self.bank.d, "ha_shots_reset"):
            self.bank.d.ha_shots_reset()
        self.queue=deque(sorted(self.cfg["events"],key=lambda e:e["t"]))
        self.capture=Capture(self.cfg) if "rigid" in self.cfg else None
        self.heard.clear()
        self.water=0.
        self.raw_water=0.
        self.hydro=None
        surf=self.stage.spec["world"].get("surfaces",{})
        if self.cfg["environment"] and self.cfg["water_detail"] and (surf.get("rain") or surf.get("fluid")):
            from .water import simulation
            self.hydro=simulation(self.stage,self.cfg["water_detail"],self.cfg["bubble_energy"])
        self.refresh=-1.
        self.old_eye=None

    def emit(self,bank,e,listener):
        if self.pending_mix is not None: self.flush()
        mix=self.cfg["mix"]
        gain=mix.get("master",1.)*mix.get(group(e),1.)
        self.heard.append((e["t"],e["kind"],gain))
        if not gain or not bank.d: return
        if self.output:
            if id(e) not in self.scheduled:
                from copy import deepcopy
                e=deepcopy(e)
            self.commands.append((e,gain))
            return
        if self.stream:
            self._voice(e,gain)
            return
        y=self.space.direct(self.synth.render(e),e,listener)
        y=np.ascontiguousarray(self.space.room(y,tail=True)*gain,np.float32)
        np.clip(y,-.98,.98,out=y)
        if not bank.d.ha_stereo(ctypes.c_void_p(y.ctypes.data),len(y)): self.dropped+=1

    def _voice(self,e,gain,skip=None):
        priority=e.get("priority",0 if e["kind"] in ("drop","bubble") else 1)
        victim=None
        if len(self.voices)>=self.scheduler.limit:
            victim=min(self.voices,key=lambda v:v.priority)
            if victim.priority>=priority:
                self.overflow+=1
                self.dropped+=1
                return
        x=self.prepared.get(id(e))
        if x is None: x=self.scheduler.fetch(e)
        if skip is not None and skip>=len(x): return
        if victim is not None:
            self.voices.remove(victim)
            if self.ears: victim.release()
            self.replaced+=1
        if self.ears:
            voice=self.ears.engine.add(x if gain==1 else x*gain,e,skip is not None)
            self.recovered+=int(skip is not None)
        else: voice=self.voice_type(x if gain==1 else x*gain,e,self.space)
        if skip is not None and not self.ears:
            from ..sound import SR
            voice.cursor=float(skip)
            voice.clock=skip/SR
            self.recovered+=1
        voice.priority=priority
        voice.custom=self.extended or "directivity" in e or "range" in e
        self.voices.append(voice)
        self.peak_voices=max(len(self.voices),self.peak_voices)

    def tick(self,g,foot,pan,w,dt):
        # 音響以外の描画や物理計算に優先度を持ち越さない。
        start=perf_counter_ns()
        waited=self.wait_ns
        priority=self.echo.priority if self.echo and g.bank.d and not self.output else None
        raised=priority and priority(1)
        try:
            if self.output: self.output.check()
            else: self.flush()
            return self._tick(g,foot,pan,w,dt)
        finally:
            if raised: priority(0)
            if dt>0:
                elapsed=perf_counter_ns()-start
                self.ticks+=1
                self.late_ticks+=int(elapsed>dt*1.e9)
                self.max_tick_ns=max(self.max_tick_ns,elapsed)
                # 出力待ちで品質を下げると、さらにキューを詰めてしまう。
                compute=elapsed if self.output else elapsed-(self.wait_ns-waited)
                self.compute_late+=int(compute>dt*1.e9)
                if not self.scheduler.mixer and not self.output: self.scheduler.observe(compute/(dt*1.e9))

    def timing(self):
        s=self.scheduler
        return dict(ticks=self.ticks,over_budget=self.late_ticks,max_ms=self.max_tick_ns/1.e6,
                    output=self.output.timing() if self.output else None,
                    sent=self.sent,prebuffer_ms=self.max_preroll_ns/1e6,
                    recovered_events=self.recovered,
                    stretched=self.pace.added,
                    coalesced=self.coalesced,
                    echo_capacity=self.echo.capacity if self.echo else 0,
                    continued=sum(x.continued for x in getattr(self,"groups",[])),
                    reused=sum(x.reused for x in getattr(self,"groups",[])),
                    fallback=sum(x.fallback for x in getattr(self,"groups",[])),
                    clear_blocks=sum(x.clear_blocks for x in getattr(self,"groups",[])),
                    prepared=s.ready,missed=s.missed,simplified=s.simple,quality_changes=s.changes,
                    mixed_async=self.mixed,async_over_budget=self.mix_late,
                    async_max_ms=self.mix_max/1.e6,wait_mix_ms=self.mix_wait/1.e6,
                    retried_blocks=self.retries,retry_ms=self.wait_ns/1.e6,
                    excluding_retry_over_budget=self.compute_late,send_failures=self.send_failures,
                    peak_voices=self.peak_voices,backend=self.backend)

    def _post(self,device,y):
        z=self.pace.fit(device,y)
        data=ctypes.c_void_p(z.ctypes.data)
        if device.ha_stream(data,len(z)):
            self.sent+=len(z)
            self.pace.sent(y,len(z))
            if self.output: self.sizes_in_flight.append(len(z))
            return True
        return False

    def submit(self,device,y):
        if self._post(device,y): return
        # 大きなPCMが先頭なら再生が終わるまで機器の枠が空かない。
        # 通常の上限30msに、独立再生だけ直近24枠の最長分（最大100ms）を加える。
        if self.scheduler.opts and 0<len(y)<=4800:
            self.retries+=1
            from ..sound import SR
            budget=30_000_000
            if self.output:
                budget+=max(self.sizes_in_flight,default=0)*1_000_000_000//SR
            start=perf_counter_ns()
            try:
                while perf_counter_ns()-start<budget:
                    sleep(.0008)
                    if self._post(device,y): return
            finally:
                self.wait_ns+=perf_counter_ns()-start
        self.send_failures+=1
        self.dropped+=1

    def _mix(self,n,block_start,listener,river):
        from ..sound import SR
        start_ns=perf_counter_ns()
        if self.ears:
            y=self.ears.mix(n,block_start,listener,river)
            self.voices=[v for v in self.voices if not v.done]
            return y,perf_counter_ns()-start_ns
        eye=listener[0]
        y=np.zeros((n,2),np.float32)
        direct=[]
        for voice in self.voices:
            offset=max(0,round(voice.e["t"]*SR)-block_start)
            native_quality=self.direct and self.direct.adaptive and not voice.custom
            simple=self.scheduler.simplify(voice,eye,adaptive=bool(native_quality))
            if simple!=getattr(voice,"simple",False):
                voice.simple=simple
                voice.previous=None
            if ((self.batch or self.echo) and not voice.custom and not offset and voice.cursor<len(voice.x)
                    and (not simple or (native_quality and n==400))):
                direct.append(voice)
            elif offset<n: y[offset:]+=voice.pull(n-offset,listener)
        if self.echo and direct:
            self.scheduler.reflections(self.groups,direct,n,listener,y)
            direct=[]
        for start in range(0,len(direct),32):
            batch=direct[start:start+32]
            if self.direct and n==400:
                y+=self.direct.mix(batch,listener)
            elif len(batch)>=8 and (np.any(listener[2]) or any(not v.static for v in batch)):
                from .batch import moving_group
                y+=moving_group(batch,n,listener)
            else:
                for voice in batch: y+=voice.pull(n,listener)
        self.voices=[v for v in self.voices if not v.done]
        if self.reverb: y=self.reverb.process(y)
        if river is not None: y+=river
        np.clip(y,-.98,.98,out=y)
        return y,perf_counter_ns()-start_ns

    def flush(self,discard=False):
        if self.output: self.output.flush(discard)
        if self.pending_mix is None: return
        job,device,started,period=self.pending_mix
        self.pending_mix=None
        before=perf_counter_ns()
        y,work,finished=job.result()
        self.mix_wait+=perf_counter_ns()-before
        if discard: return
        self.mixed+=1
        self.mix_late+=int(finished-started>period)
        self.mix_max=max(self.mix_max,finished-started)
        self.scheduler.observe(work/period)
        self.submit(device,y)

    def _background(self,*args):
        priority=self.echo.priority if self.echo else None
        raised=priority and priority(1)
        try:
            y,work=self._mix(*args)
            return y,work,perf_counter_ns()
        finally:
            if raised: priority(0)

    def _drain(self):
        if self.unsent is not None:
            self.submit(self.bank.d,self.unsent)
            self.unsent=None
        # 先頭だけ実際のPCMをまとめる。無音の水増しや標本の間引きはしない。
        if not self.preroll: return
        self.max_preroll_ns=max(self.max_preroll_ns,perf_counter_ns()-self.prime_time)
        self.submit(self.bank.d,np.concatenate(self.preroll))
        self.preroll.clear()
        self.cold=False

    def _output_block(self,n,start,ear,river,commands,future,device,levels,deferred):
        from ..sound import SR
        begin=perf_counter_ns()
        gap=start-self.output_end
        self.output_end=start+n
        if self.ears: self.ears.levels=dict(levels)
        else:
            for name,gain in levels: self.bank.loop(name,gain)
        if gap>0 and self.ears: self.ears.skip(gap,start)
        elif gap>0:
            # 欠けた区間は遅れて再生しない。位相は直前の速度で進める。
            for v in self.voices:
                v.cursor+=gap*(v.last_ratio or 1.)
                v.clock+=gap/SR
                v.tail=v.tail[gap:]
                v.last_ir=v.previous=None
            self.voices=[v for v in self.voices if not v.done]
            if self.reverb:
                self.reverb.history.fill(0)
                self.reverb.overlap.fill(0)
                self.reverb.left=0
        if future: self.scheduler.plan(self.output_end/SR,future,self.prepared)
        # 満杯で逃した音のうち、まだ鳴っている部分だけ現在時刻から再開する。
        for e,gain in deferred: self._voice(e,gain,max(0,start-round(e["t"]*SR)))
        for e,gain in commands: self._voice(e,gain)
        if river is not None:
            axis,wind,water,volume=river
            river=self.river.pull(start,n,ear[0],axis,wind,water)*volume
        if river is None and not self.voices and not (self.reverb and self.reverb.left) and not (self.ears and self.ears.active):
            self._drain()
            self.cold=True
            return
        y,_,end=self._background(n,start,ear,river)
        period=n*1.e9/SR
        self.mixed+=1
        self.mix_late+=int(end-begin>period)
        self.mix_max=max(self.mix_max,end-begin)
        self.scheduler.observe((end-begin)/period)
        if self.cold and self.prebuffer>1 and n<=400:
            if not self.preroll: self.prime_time=perf_counter_ns()
            self.preroll.append(y)
            if len(self.preroll)<self.prebuffer: return True
            self._drain()
            return
        if self.cold: self._drain()
        self.cold=False
        # 機器が満杯でも次の刻みを計算する。未送信PCMは最大4800標本まで。
        if self.unsent is not None:
            if len(self.unsent)+len(y)>4800:
                self._drain()
            else:
                y=np.concatenate((self.unsent,y))
                self.unsent=None
                self.coalesced+=1
        if len(y)>=4800:
            self.submit(device,y)
        elif not self._post(device,y):
            self.unsent=y
            return True

    def _tick(self,g,foot,pan,w,dt):
        b=g.bank
        t=g.time-self.start
        if not self.output: self.scheduler.plan(t,self.queue,self.prepared)
        yaw=np.radians(g.cam["yaw"])
        right=np.array([np.cos(yaw),np.sin(yaw),0])
        origin=np.array([*g.pos,g.floor_height() if hasattr(g,"floor_height") else g.st.height(*g.pos)])
        eye=getattr(g,"cam_eye",origin+[0,-g.cam["dist"],1.5])
        if self.old_eye is None:
            self.old_eye=eye.copy()
            self.eye_time=t
            self.velocity=np.zeros(3)
        elif t-self.eye_time>=1/30:
            self.velocity=(eye-self.old_eye)/(t-self.eye_time)
            self.old_eye,self.eye_time=eye.copy(),t
        listener=eye,right,self.velocity
        if self.space.measured or self.ears:
            listener=(*listener,-self.direction(g.cam["yaw"],g.cam.get("pitch",0)))
        if self.capture:
            for e in self.capture.until(t): self.emit(b,e,listener)
        while self.queue and self.queue[0]["t"]<=t: self.emit(b,self.queue.popleft(),listener)
        if foot and self.cfg["actor"]:
            kind,ground,gain=foot
            pos=origin+right*pan
            if g.rider: pos[2]=g.rider.z
            if any(l.q(*pos[:2])<1 and l.level>pos[2] for l in g.st.world.lakes): kind="splash"
            e=dict(kind=kind,t=t,pos=pos.tolist(),ground=ground,gain=gain)
            self.emit(b,e,listener)
            if not (self.cfg["cloth_motion"] or self.cfg["contacts"]):
                if b.wearing is None: self.emit(b,dict(e,kind="cloth",gain=.28*gain),listener)
                if self.cfg["gear"]: self.emit(b,dict(e,kind="gear",gain=gain*self.cfg["gear"]),listener)
        if self.cloth.probes:
            for e in self.cloth.tick(t,g.D[:,0],g.P[:,0],g.actor_transform()@g.st.root):
                self.emit(b,e,listener)
        if self.hydro is not None:
            from .water import advance
            self.hydro.actor=g._rain_actor
            self.hydro.steps=g.footsteps if getattr(g.footsteps,"deformation",None) is not None else None
            for e in advance(self.hydro,t): self.emit(b,e,listener)
        job=None
        if (self.stream or self.river) and b.d:
            from ..sound import SR
            end=round(t*SR)
            n=end-self.block_start
            if n>0 and (self.output or self.river or self.voices or (self.reverb and self.reverb.left) or (self.ears and self.ears.active)):
                river=None
                if self.river:
                    axis=getattr(g,"cam_right",right)
                    if self.output:
                        river=(np.array(axis,copy=True),12*w,self.water,b.volume("water"))
                    else:
                        river=self.river.pull(self.block_start,n,eye,axis,12*w,self.water)*b.volume("water")
                if self.output:
                    from itertools import islice
                    ear=tuple(np.array(x,copy=True) for x in listener)
                    future=tuple(islice(self.queue,12)) if self.scheduler.pool else ()
                    job=(n,self.block_start,ear,river,self.commands,future,b.d)
                    self.commands=[]
                elif self.scheduler.mixer:
                    ear=tuple(np.array(x,copy=True) for x in listener)
                    stamp=perf_counter_ns()
                    job=self.scheduler.mixer.submit(self._background,n,self.block_start,ear,river)
                    self.pending_mix=job,b.d,stamp,n*1.e9/SR
                else:
                    y,_=self._mix(n,self.block_start,listener,river)
                    self.submit(b.d,y)
            self.block_start=end
        loop=self.levels.__setitem__ if self.output or self.ears else b.loop
        if self.ears and not self.output: self.ears.levels=self.levels
        if b.wearing:
            root=g.actor_transform()@g.st.root
            b.rustle(t,g.D[:,0],g.P[:,0],root,loop,min(1.,3.4/max(.1,float(np.linalg.norm(eye-root[:3,3])))))
        if self.cfg["environment"]:
            if not b.around(t,12*w,eye,loop):
                loop("wind",.9*w**.8)
                loop("leaves",.55*w if g.st.world.ground.type=="grass" and (not self.river or "leaves" in b.own) else 0.)
            surf=g.st.spec["world"].get("surfaces",{})
            loop("rain",surf.get("rain",0)**.6*(.35 if self.hydro else 1.))
            sim=getattr(g.st.world,"fluid",None)
            if sim is not None and t>=self.refresh:
                from .scene import accent
                current=self.raw_water
                self.refresh=t+.05
                if sim.resident:
                    from .water import poll_level
                    measured=poll_level(g.st.R,sim)
                    if measured is not None: current=measured
                    elif self.hydro and not current: current=flow_level(self.hydro.flow)
                else: current=flow_level(self.hydro.flow if self.hydro else sim.flow)
                self.water=accent(current,self.raw_water,self.cfg.get("flow_accent",0))
                self.raw_water=current
                if not self.river or "water" in b.own: loop("water",self.water)
        loop("bgm",.5)
        if self.output and job is not None:
            if self.output.push((*job,tuple(self.levels.items()),self.deferred),n*1.e9/SR):
                self.deferred=[]
            else:
                self.dropped+=1
                if self.echo and self.echo.wide and job[4]:
                    pending=self.deferred+job[4]
                    if len(pending)>self.scheduler.limit:
                        pending.sort(key=lambda item:item[0].get("priority",1),reverse=True)
                    self.deferred=pending[:self.scheduler.limit]
