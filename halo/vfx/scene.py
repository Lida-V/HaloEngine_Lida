# Copyright (c) 2026 Lida
"""実時間窓とカットで共通の立体レイヤー。カメラに依存しない位置と密度だけ先に解ける。"""
from functools import lru_cache
from collections import OrderedDict
from pathlib import Path
import sys
import numpy as np
from . import PRESETS, read, cues
from .sim import Simulation, HZ, animated, play_time, origin
from . import native
from . import light
from . import refract
from . import material
from . import model
from . import solid
from . import motion
from . import body
from . import skin
from . import tie
from . import land
from ..core.geom import lin
from ..core import cache, film_bake


def density(gas):
    if hasattr(gas, "pixels"):
        return gas.pixels()
    return _pixels(gas.d)


def _pixels(field):
    return np.rint(np.clip(field,0,1)*255).astype(np.uint8)


class _Film:
    """配置と照明を掛ける前の計算結果。流体は実際に描く時刻だけを控える。"""
    def __init__(self, sim, stats):
        self.stats = stats
        self.history = OrderedDict()
        self.tick = 0
        self.size = self.limit = 0
        files = ("scene", "sim", "shape", "figure", "motion", "drift", "emit", "__init__")
        self.version = film_bake.signature("vfx", sim.design,
                    [Path(__file__).with_name(f+".py") for f in files])

    def count(self, action):
        key = "vfx_" + action
        self.stats[key] = self.stats.get(key, 0) + 1

    def sample(self, sim, tick):
        self.tick = tick
        if tick in self.history:
            self.count("memory_hits")
            self.history.move_to_end(tick)
            return self.history[tick]
        d = sim.gas.d
        layout = [(d.shape, d.dtype.str)]
        for c in sim.clouds.values():
            n = 1 + min(tick, c.q.get("trail", 0))
            layout.append(((n, *c.p.shape), "<f4"))
        size = sum(int(np.prod(s))*np.dtype(t).itemsize for s,t in layout)
        if size > self.limit:
            return None
        while self.size + size > self.limit:
            self.size -= sum(a.nbytes for a in self.history.popitem(last=False)[1])
        name = film_bake.key(self.version, tick, layout)
        arrays = film_bake.load(name, layout)
        if arrays is None:
            # 既存の解法をそのまま進める。保存した密度から物理を再開しない。
            sim.seek(tick/HZ)
            arrays = [sim.gas.d.copy(), *(np.stack(c.history).astype(np.float32) for c in sim.clouds.values())]
            film_bake.save(name, arrays)
            self.count("misses")
        else:
            self.count("disk_hits")
        self.history[tick] = arrays
        self.size += size
        return arrays


@lru_cache
def _no_cuda():
    print("CUDAはMacに無いので、CPUで計算します", file=sys.stderr)


def cuda(design, key, policy=None):
    """設計のCUDA指定に従うか。設計はOSの間で使い回すので、CUDAが存在しないMacでは書き換えずにCPUで計算する"""
    mode = design.get(key, "auto" if policy else "cpu")
    if mode == "auto" and policy is not None:
        return (sys.platform != "darwin" and policy["mode"] == "live"
                and policy.get(key) == "cuda")
    if mode == "auto":
        if sys.platform == "darwin":
            return False
        try:
            from ..core import profile
            return profile.load(save=False)["tools"]["vfx"].get(key) == "cuda"
        except Exception:
            return False
    if mode != "cuda":
        return False
    if sys.platform == "darwin":
        _no_cuda()
        return False
    return True


class Clip:
    def __init__(self, design):
        self.sim = Simulation(design)
        self.duration = design["frames"]/design["fps"]
        self.ticks = round(self.duration*HZ)+1
        self.settings = {i:native.settings(q) for i,q in enumerate(design["layers"]) if q.get("enabled",True)}
        self.paths = {}
        self.heads = {}                                      # VX34 自作モデルが向く、飛ぶ向き
        self.fields = None
        self.cached = False
        self.backend = "cpu"
        self.film = None

    def prepare(self, available, *, sim_mode=None, distance_m=None, visible=True, policy=None):
        # 長尺や大きな格子でメモリを使い切らない。上限を超えた場合は逐次計算。
        self.fallback = None
        if policy is not None:
            sim_mode = policy["mode"]
        eff_mode = None
        if sim_mode is not None or distance_m is not None or not visible:
            from ..core import sim_policy
            base_mode = sim_mode if sim_mode in sim_policy.CONCRETE_MODES else "hybrid"
            eff_mode = sim_policy.lod_for_distance(
                distance_m, visible=visible, base_mode=base_mode, purpose="game"
            )["mode"]
            if eff_mode == "off":
                self.backend = "off"
                self.cached = False
                return 0
        s, n = self.sim, self.ticks
        # 子の誕生・軌跡と立体花びらは現在の粒子状態を使う。
        if s.cascade or any(q.get("petal") for q in s.design["layers"]):
            return 0
        if eff_mode != "bake" and s.gas and cuda(s.design,"fluid_backend",policy):
            try:
                self.sim = Simulation(s.design,live_cuda=True)
            except (ImportError, OSError, RuntimeError) as exc:
                if s.design.get("fluid_backend") == "cuda":
                    raise
                self.fallback = str(exc)
            else:
                self.backend = "cuda-fluid"
                return 0
        size = sum(c.p.size*4*n*(1+hasattr(c,"head")) for c in s.clouds.values())
        if s.gas:
            size += s.gas.d.size*((n+3)//4+1)
        if size>available or n>3600:
            return 0
        if eff_mode != "bake" and s.clouds and not s.gas and cuda(s.design,"particle_backend",policy) and not any(hasattr(c,"head") or hasattr(c,"broke") for c in s.clouds.values()):
            from .gpu import trajectory
            try:
                self.paths = {i:trajectory(c,n) for i,c in s.clouds.items()}
            except (ImportError, OSError, RuntimeError) as exc:
                if s.design.get("particle_backend") == "cuda":
                    raise
                self.fallback = str(exc)
            else:
                self.backend = "cuda"
                self.cached = True
                return size
        layout = [((n,*c.p.shape), "<f4") for c in s.clouds.values()]
        name = film_bake.key(self.film.version, "paths", layout) if self.film else None
        paths = film_bake.load(name, layout)
        if paths is not None:
            self.film.count("disk_hits")
            self.paths = dict(zip(s.clouds, paths))
            self.cached = True
            if eff_mode == "bake":
                self.backend = "bake"
            return size
        self.paths = {i:np.empty((n,*c.p.shape),np.float32) for i,c in s.clouds.items()}
        self.heads = {i:np.empty((n,*c.p.shape),np.float32) for i,c in s.clouds.items() if solid.needs_heading(c.q)}
        if s.gas:
            self.fields = [density(s.gas)]
        for k in range(n):
            s.seek(k/HZ)
            for i, c in s.clouds.items():
                self.paths[i][k] = c.p
                if i in self.heads:
                    self.heads[i][k] = c.head
            if s.gas and k%4==1:
                self.fields.append(density(s.gas))
        if name:
            self.film.count("misses")
            film_bake.save(name, self.paths.values())
        if eff_mode == "bake":
            self.backend = "bake"
        self.cached = True
        return size

    def gust(self,velocity):
        """次の流体刻みから短い風を加える。再生を戻すと消える試作用。"""
        gas = self.sim.gas
        if not gas or self.cached:
            return False
        if self.film:
            # 風を操作した後は、それまでの映像用の記録と混ぜない。
            self.sim.seek(self.film.tick/HZ)
            self.film = None
            gas = self.sim.gas
        start = ((self.sim.tick+3)//4)*4/HZ-gas.q.get("start",0)
        if not 0<=start<gas.q.get("life",1):
            return False
        span = gas.q.get("span",2.)
        gas.pulses[:] = [j for j in gas.pulses if j["t"]+j["duration"]>start][-7:]
        gas.pulses.append(dict(t=start,duration=.2,at=[0,0,-.1*span],
                               radius=.3*span,velocity=velocity,dye=0))
        return True

    def parts(self,t,at,scale,actor=None,hold=None):
        """hold は動く物へのつなぎ（tie.Hold）"""
        if self.backend == "off":
            return
        s = self.sim
        real = t
        t = play_time(s.design,t)
        tick = round(t*HZ)
        snapshot = self.film.sample(s,tick) if self.film and s.gas and not self.cached else None
        if snapshot is not None:
            histories = dict(zip(s.clouds, snapshot[1:]))
        elif not self.cached:
            s.seek(t)
        for i, template in self.settings.items():
            q = s.design["layers"][i]
            local = t-q.get("start",0)
            if local<0 or q.get("muted") or q["type"]=="body":
                continue
            if q.get("curves") or q.get("sequence"):
                q = animated(q,local)
                template = native.settings(q)
            if template[1,1]<=0 and not q.get("refract"):
                continue
            gain = 1.
            if "trace" in q:                                 # VX33 動いた跡を線にする
                q = tie.traced(q,t if "keys" in q else real,at,scale,hold)
                if q is None:
                    continue
            swept = hold.ribbon(i,q,local,real,scale) if hold is not None and q["type"]=="arc" else None
            if swept is False:                               # 刃がまだ来ていない
                continue
            if q["type"]=="particles":
                c = s.clouds[i]
                path = (self.paths[i][max(0,tick-q.get("trail",0)):tick+1]
                        if self.cached else histories[i] if snapshot is not None else np.stack(c.history).astype(np.float32))
                raw = path
                if "skin" in q and actor is not None:
                    body_, key, t0 = actor
                    found = body_.birth((*key,i),q["skin"],c.birth/HZ,i,t0,tick/HZ,next((x for x in s.design["layers"] if x["name"]==q["skin"].get("layer")),None))
                    if found is None:
                        continue
                    spot, face = found
                    path = skin.moved(c,path,tick,spot,face,at,scale,q["skin"].get("out",0))
                if hold is not None and hold.leave:
                    path = path+hold.left(i,c.birth/HZ,at,scale)
                if hold is not None and hold.sweep is not None:
                    path = hold.sweep.carry(q,c,path,tick,HZ)
                velocity = None
                if self.cached and q.get("star_velocity"):
                    track = self.paths[i]
                    velocity = track[tick]-track[tick-1] if tick else track[1]-track[0]
                if "model" in q and solid.own(q["model"]):          # VX34 そのままの物と、砕けた物を、別の形として渡す
                    for number,pieces,data in solid.instances(c,tick,path,self.heads[i][tick] if i in self.heads else None,raw):
                        params = template.copy()
                        params[0] = *at,scale
                        params = np.concatenate((params,solid.pack(q["model"],number,pieces,len(data))))
                        yield (i,*hold.place(i,q,params,data,at,scale,real)) if hold is not None else (i,params,data)
                    continue
                if "model" in q:
                    data = model.instances(c,tick,path)
                else:
                    data = native.particles(c,tick,path,velocity) if "material" not in q else native.sprites(c,tick,path,velocity)
                if data is None:
                    continue
            elif local>=q.get("life",1):
                continue
            elif swept is not None:
                data,gain,ratio = swept
            elif "material" in q:
                data,gain = (native.strand if q["type"]=="stroke" else native.ribbon)(q,local)
                if not len(data):
                    continue
            elif q["type"]=="arc":
                data,gain = native.arc(q,local)
            elif q["type"] in ("stroke","shell"):
                data,gain = native.shape(q,local)
                if not len(data):
                    continue
            else:
                data = (_pixels(snapshot[0]) if snapshot is not None else
                        self.fields[(tick+3)//4] if self.cached else density(s.gas))
                gain = min(1,4*(1-local/q.get("life",1)))
            params = template.copy()
            params[0] = *at,scale
            if s.design.get("depth_sort"):
                params[2,:3] = origin(q,local)
                params[3,3] = s.design.get("depth_slices",1)
            params[1,1] *= gain
            refract.apply(params,q,local,gain)
            if "material" in q:
                params = np.concatenate((params,material.pack(q,local)))
            elif "model" in q:
                params = np.concatenate((params,model.pack(q["model"])))
            if swept is not None:                            # 模様は、伸びる途中も面に貼り付いたまま
                params[0,:3] = 0
                if "material" in q:
                    params[17:19,0] *= ratio/max(1-(1-min(1.,local/q["draw_in"]))**2,1e-6) if "draw_in" in q else ratio
            elif hold is not None:
                params,data = hold.place(i,q,params,data,at,scale,real)
            if "tint" in q:                              # 古い粒から順に、区切りごとの色で描く
                part = motion.split(s.clouds[i],tick)
                part = np.tile(part,len(data)//len(part))
                for k,colors in reversed(list(enumerate(motion.tints(q)))):
                    if (part==k).any():
                        look = params.copy()
                        for j,color in enumerate(colors):
                            look[4+j,:3] = lin(color)
                        yield i,look,np.ascontiguousarray(data[part==k])
                continue
            yield i,params,data

    def sample(self,t,at,scale,gain=None,backdrop=None,sky=None,shade=None,actor=None,dark=0.,hold=None,land=None,ground=None):      # shade は配置の shadow（VX28）
        """描く層と、その面が放つ灯り。gain は配置の light（設計に無くても点ける倍率）、
        backdrop は背景の明るさ（無ければ設計の値。auto は sky から決める）"""
        result = light.Layers()
        design = self.sim.design
        rows, back = [], []
        bright = design.get("backdrop",0) if backdrop is None else backdrop
        if bright=="auto":
            bright = material.brightness(sky)*(1-dark)
        for i,params,data in self.parts(t,at,scale,actor,hold):
            if "model" in design["layers"][i]:                 # VX28 立体の粒が落とす影の濃さ
                params[3,0] = design["layers"][i].get("shadow",0) if shade is None else shade
            flat = params,data
            if land is not None:                               # VX35 坂や段差へ沿わせる
                params,data = land.fit(design["layers"][i],params,data,ground)
            result.append((params,data))
            if bright:
                dark = material.behind(params,bright)
                if dark is not None:
                    back.append((dark,data))
                    params[21,1] *= material.dim(bright)
            q = None if "model" in design["layers"][i] else light.spec(design,design["layers"][i],gain)   # 立体の花びらや葉は光を出さない
            if q:
                rows += light.lamps(*flat,q)
        result[:0] = back
        result.lamps = rows
        return result


class Timeline:
    land = None                                              # on() が地面を渡すまでは平らな面

    def __init__(self, items, folder, live=False, *, plan=None):
        policy = plan["vfx"] if plan else None
        stats = plan.get("film_cache", {}) if plan else {}
        reuse = (not live and plan and plan.get("purpose") == "film" and
                 stats.get("reuse_physics_bake") and cache.enabled())
        self.disabled = bool(policy and policy["mode"] == "off")
        # 同じ場面の配置と動作合図は上限を共有。映像はカットごとに解放。
        limit = (policy["cache_mb"] if policy else 128) * 1024**2
        self.items = cues(items)
        self.tracked = any(q.get("anchor") or "from" in q for q in items)
        self.world = self.holds = None                       # つなぐ相手。shot_layers が渡す。操作画面では、通った所を覚えて作る
        self.past = tie.Past() if live else None
        self.clips = {}
        self.instances = []
        self.cache_bytes = 0
        for q in items:
            name = q["source"]
            if name not in self.clips:
                clip = Clip(read(name if name in PRESETS else Path(folder)/name))
                if self.disabled:
                    clip.backend = "off"
                elif live or policy:
                    used = policy.get("reserved_bytes", 0) if live and policy else self.cache_bytes
                    sim = clip.sim
                    # 分裂・向き・衝突など、軌跡以外の内部状態を読んで描く層は従来どおり。
                    if (reuse and (sim.clouds or sim.gas) and not sim.cascade and
                        not any(any(k in c.q for k in ("petal","model","skin","star_velocity"))
                                for c in sim.clouds.values())):
                        clip.film = _Film(sim,stats)
                    # 映像の気体はゲーム用の8ビット先読みを使わない。
                    available = 0 if not live and clip.sim.gas else max(0, limit-used)
                    allocated = clip.prepare(available, policy=policy)
                    if clip.backend.startswith("cuda"):
                        clip.film = None
                    self.cache_bytes += allocated
                    if live and policy:
                        policy["reserved_bytes"] = used + allocated
                self.clips[name] = clip
            clip = self.clips[name]
            # 同一素材の時差再生で、先行する流体を毎コマ巻き戻さない。
            if clip.backend=="cuda-fluid" and clip in self.instances:
                clip = Clip(clip.sim.design)
                clip.prepare(0, policy=policy)
            self.instances.append(clip)
        gases = [c.film for c in self.clips.values() if c.film and c.sim.gas]
        for film in gases:
            film.limit = max(0, limit-self.cache_bytes)//len(gases)
        if live and any("on" in q for q in items):
            raise ValueError("vfx.on（剣の通った面）は、動画と静止画で使えます。操作画面では from・to か anchor を使ってください")

    def tied(self, seconds, anchors):
        """つなぐ相手をそろえる。剣に合わせた配置は、ここで時刻が決まる"""
        world = self.world
        if self.past is not None:
            world = self.past.note(seconds,anchors)
        if self.holds is None or self.past is not None:
            pairs = [tie.hold(q,c.sim.design,world) for q,c in zip(self.items,self.instances)]
            self.items = [q for q,_ in pairs]
            self.holds = [h for _,h in pairs]

    def on(self, height):
        """場面の地面の高さ（x,y → m）を渡す。drape のある層が坂や段差に沿う（land.py）"""
        self.land = land.Land(height)

    def spot(self, number, q, seconds, anchors, frame):
        """配置の中の点 → 世界の点。つないだ相手が動いていれば、いまの場所"""
        at, hold, k = np.array(q.get("at",[0,0,0]),float), self.holds[number], q.get("scale",1)
        if hold is not None and hold.line is not None:
            return lambda o: hold.span(seconds-q.get("t",0),k)(np.asarray(o,float)[None]*k)[0]
        if hold is not None and hold.sweep is not None:
            return lambda o: at+np.asarray(hold.sweep.spot(dict(hold.design["layers"][0],origin=list(map(float,o)))),float)
        name = q.get("anchor")
        if name in tie.BLADE:
            at += (hold.world if hold is not None else self.world).at(name,seconds)[0]
        elif name:
            at += np.asarray(anchors[name])[frame]
        return lambda o: at+k*np.asarray(o,float)

    def layers(self, seconds, anchors=None, frame=0, sky=None, actor=None):
        """sky は今の空。backdrop が auto の配置で、背景の明るさを決める"""
        result = light.Layers()
        rows, result.gusts = [], []
        if self.disabled:
            return result
        self.tied(seconds,anchors)
        result.body = body.gather(self.items,self.instances,seconds,anchors,frame)      # 人物の体に掛ける分
        dark = float(body.dark(result.body).mean())
        for number,(q,clip) in enumerate(zip(self.items,self.instances)):
            t = seconds-q.get("t",0)
            if t < -1e-9:
                continue
            if any("gust" in x for x in clip.sim.design["layers"]):
                result.gusts += land.gusts(clip.sim.design,t%clip.duration if q.get("loop") else t,self.spot(number,q,seconds,anchors,frame),q.get("scale",1))
            t = max(t,0)
            if self.holds[number] is not None and self.holds[number].sweep is not None:      # 弧は、剣と同じ速さで進む
                t = self.holds[number].sweep.clock(t)
            # seconds は続ける長さ。効果自身の長さより先に終わらせるときに使う。
            if t >= q.get("seconds",np.inf)-1e-6:
                continue
            if q.get("loop"):
                t %= clip.duration
                if clip.duration-t < 1e-9:
                    t = 0.
            if t >= clip.duration:
                continue
            at = np.array(q.get("at",[0,0,0]), float)
            name = q.get("anchor")
            if name in tie.BLADE and self.holds[number] is None and self.world is not None:      # 剣の点
                at += self.world.at(name,seconds)[0]
            elif name in tie.BLADE and self.holds[number] is not None:
                at += self.holds[number].world.at(name,seconds)[0]
            elif name:
                points = (anchors or {}).get(name)
                if np.ndim(points)!=2 or np.shape(points)[1]!=3 or frame>=len(points):
                    raise ValueError(f"vfx.anchor が使えません {name}")
                at += points[frame]
            group = clip.sample(t,at,q.get("scale",1),q.get("light"),q.get("backdrop"),sky,shade=q.get("shadow"),actor=None if actor is None else (actor,(number,),q.get("t",0)),dark=dark,hold=self.holds[number],land=self.land,ground=q.get("ground"))
            result.extend(group)
            rows += group.lamps
        result.lamps = light.limit(rows+body.lamps(result.body,anchors,frame))
        return result


def shot_layers(plan, frame, start, items, folder, sky=None, base=None, world=None):
    if getattr(plan,"_vfx_start",None)!=start:
        plan._vfx = Timeline(items,folder,plan=getattr(plan, "sim_plan", None))
        if world is not None:
            plan._vfx.on(world.height)
        plan._vfx_skin = None
        if base is not None and any("skin" in q for c in plan._vfx.instances for q in c.sim.design["layers"]):
            end = next((c.start+c.n for c in getattr(plan,"cams",()) if c.start==start),len(plan.root))
            plan._vfx_skin = skin.Skin(base,plan,start,end)
        cams = list(getattr(plan,"cams",()))
        cut = next((k for k,c in enumerate(cams) if c.start==start),0)
        frames = cams[cut].n if cams else len(plan.root)
        plan._vfx.world = tie.World(plan,cut,start,frames,plan.fps,items=None if world is None else tie.items(world))
        plan._vfx_start = start
    halt = getattr(plan,"halt",{}).get(start)          # インパクトフレームの間は、技も止める（halo/drawn.py）
    local = frame-start if halt is None else float(halt[frame-start])
    return plan._vfx.layers(local/plan.fps,plan.A,frame,sky,actor=plan._vfx_skin)
