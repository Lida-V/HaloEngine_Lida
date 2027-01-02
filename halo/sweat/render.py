# Copyright (c) 2027 Lida
"""エンジンの描画用頂点を読み、汗と反射点を奥行き付きで描く。"""
import numpy as np
from scipy.spatial import ConvexHull
from ..core.geom import Material, Part
from ..core.render import perspective
from .surface import sample, unit, dot
from .optics import liquid, gloss
from .art import Track
from .filmflow import area_of
from .glands import Glands, Detail
from .contact import Contact, pose
from .free_surface import Surfaces
import csv


def sphere(n):
    i = np.arange(n)
    z = (i+.5)*2/n-1
    a = i*2.399963
    r = np.sqrt(1-z*z)
    v = np.stack([r*np.cos(a),r*np.sin(a),z],1)
    t = ConvexHull(v).simplices.copy()
    x,y,b = v[t].transpose(1,0,2)
    flip = dot(x,np.cross(y-x,b-x))<0
    t[flip] = t[flip,::-1]
    return v,t


def mesh(name, count, n, mat):
    v,t = sphere(n)
    faces = (t[None,:,:]+n*np.arange(count)[:,None,None]).reshape(-1,3)
    return v, Part(name,np.zeros((count*n,3)),faces,[mat])


def intervals(hz,fps):
    if hz and (hz<fps or not np.isclose(hz/fps,round(hz/fps),rtol=1.e-10)):
        raise ValueError(f"水の計算Hz は映像の {fps} fps の整数倍を指定してください")
    return round(hz/fps) if hz else 1


class Acceleration:
    """姿勢コマ列の後方窓に二次式を最小二乗で当て、二階微分を求める。"""
    def __init__(self,hz,ms):
        from collections import deque
        self.hz = hz
        self.samples = deque(maxlen=max(3,1+round(hz*ms*.001)))

    def push(self,v):
        self.samples.append(v)
        n = len(self.samples)
        if n<3: return np.zeros_like(v)
        t = np.arange(n)-(n-1)*.5
        q = t*t
        q -= q.mean()
        weights = q*(2*self.hz**2/(q@q))
        # 同じ位置を引いてから計算し、世界座標の大きさに依存する桁落ちを抑える。
        acc = np.zeros_like(v,dtype=float)
        for w,p in zip(weights,self.samples):
            acc += w*(p-v)
        return acc


class Layer:
    def __init__(self, s, plan, track, seed, physics, symbol=False, detail=None, materials=None,hz=0,
                 wetting="legacy",tears=None):
        self.wetting = wetting
        self.steps = intervals(hz,plan.fps)
        self.materials = materials
        self.s, self.plan, self.track = s, plan, track
        self.symbol, self.seed = symbol,seed
        parts = [p for p in s.base.parts.values() if p.W and p.name in s.R.mesh
                 and p.name not in getattr(s.base,"helpers",())
                 and any(m.visible and m.role=="skin" for m in p.mats)]
        if not parts: raise ValueError("描画できる肌がありません")
        self.part = max(parts,key=lambda p:sum(np.count_nonzero(p.mat==i)
                        for i,m in enumerate(p.mats) if m.role=="skin" and m.visible))
        self.drops = sample(self.part,seed,s.marks,tears=bool(tears))
        self.tears = self.water = self.chest = self.bridge = None
        self.tears_only = False
        self.drops.law = physics
        self.coat = Part("sweat.coat",self.part.V.copy(),self.drops.tri,
                         [Material("Film",(1.,1.,1.),role="flat",vcol=True,
                                   alpha=.18,ink=0.,shadow=False,double=False)])
        n = len(self.drops.face)
        mat = Material("Sweat",(1.,1.,1.),role="flat",vcol=True,
                       alpha=.88,ink=0.,shadow=False,double=False)
        light = Material("Glint",(1.,1.,1.),role="flat",shadow=False,ink=0.,emit=.35)
        self.bead = mesh("sweat.bead",n,162,mat)
        self.light = mesh("sweat.glint",n,18,light)

        self.detail = detail or Detail()
        self.free_mat = mat
        self.track_outlets = False
        self.drip_view = None
        self.reset()
        if tears:
            from .tears import Tears
            from .tear_view import TearView
            self.tears = Tears(self,tears)
            self.tear_view = TearView(self.tears,s.R)

    def reset(self):
        self.drops.couple(self.wetting)
        self.previous = self.older = None
        self.accel = Acceleration(self.plan.fps,self.detail.accel_ms) if self.detail.accel_ms else None
        self.glands = None
        if self.detail.density:
            self.glands = Glands(area_of(self.part.V[self.drops.tri]),
                                 self.drops.film.regions,self.seed,self.detail.density)
            self.glands.anchor(self.drops)
        if self.detail.catchment:
            self.drops.film.catchments(self.part.V,self.drops.original,self.detail.catchment)
        self.free = Surfaces(self.detail.free,self.free_mat,self.detail.resolution)
        self.contact = Contact(self.s,self.detail,self.drops.law,self.materials)

    def draw(self,f,wet,temp,flux=None,fabric=None,emit=True):
        if not self.chest or (not self.bridge and not emit):
            return self._draw(f,wet,temp,flux,fabric,emit)
        from ..film import frame_of
        s,P = self.s,self.plan
        s._ensure_scene()
        s.R.pose(s.base,P.D,P.P,f,P.root[f],frame_of(P.w,f))
        restore = []
        try:
            self.chest.update(s,f/P.fps,self.track.points[0].style,restore,emit)
            return self._draw(f,wet,temp,flux,fabric,emit)
        finally:
            for part,original in reversed(restore): s.R.replace(part,original)

    def _draw(self,f,wet,temp,flux=None,fabric=None,emit=True):
        s,P = self.s,self.plan
        for _,part in (self.bead,self.light):
            s.R.show(part.name,False)
        s.R.show(self.coat.name,False)
        if self.free.part: s.R.show(self.free.part.name,False)
        if self.drip_view: self.drip_view.hide()
        if self.tears: self.tear_view.hide()
        if self.water: self.water_view.hide()
        tracking = self.drip_view and self.drip_view.shot!="face"
        if emit and not tracking:
            dry = s._picture(P,f,None,None,True)
        else:
            # 下見の中間刻みでは人物のみを同じ時刻で解き、画素の読み戻しを省く。
            from ..film import frame_of
            s.R.pose(s.base,P.D,P.P,f,P.root[f],frame_of(P.w,f))
            dry = None
        M = s.R._shade_pose
        a = s.R.mesh[self.part.name][1]
        v,_ = pose(a,M,slice(None))
        g = self.glands
        if f and any(c.start==f for c in P.cams):
            # 別カットへの位置の飛びを物理加速度に含めない。
            self.drops.last = self.drops.prev = None
            self.drops.expire(self.drops.free>0)
            self.contact.impacts.previous.clear()
            if self.accel: self.accel.samples.clear()
            self.previous = self.older = None
        flux = np.zeros(17) if flux is None else flux
        fabric = np.zeros(17) if fabric is None else fabric
        positions = self.contact.geometry(s.R,M)
        dt = 1/(P.fps*self.steps)
        count = self.steps if self.previous is not None else 1
        if f and self.drops.ground and count<self.steps:
            # カット切替では人物の中間姿勢を解かない。床と二次飛沫の時計は進める。
            self.drops.ground.tick((self.steps-count)*dt)
        acc = None
        if self.accel:
            acc = self.accel.push(v)
        elif self.steps>1:
            # 肌の位置を細分してから2階差分を取ると、コマ境界で加速度が跳ぶ。
            acc = np.zeros_like(v) if self.older is None else (
                  v-2*self.previous[0]+self.older)*P.fps**2
        restore = []
        try:
            for j in range(1,count+1):
                last = j==count
                time = (f*self.steps-count+j)*dt
                if last:
                    skin,objects,w,T,q,cloth = v,positions,wet,temp,flux,fabric
                else:
                    old,coords,level,C,rate,prior = self.previous
                    t = j/count
                    def mix(x,y): return x+(y-x)*t
                    skin,w,T,q = mix(old,v),mix(level,wet),mix(C,temp),mix(rate,flux)
                    cloth = mix(prior,fabric)
                    objects = [(part,model,a,mix(before,xyz),A)
                               for before,(part,model,a,xyz,A) in zip(coords,positions,strict=True)]
                if g:
                    self.drops.film.fractions = g.secrete(q,time)
                    if self.detail.pulse or self.track_outlets:
                        budget,weights = g.discharge(time,dt,self.detail)
                    if self.detail.pulse:
                        self.drops.film.budget,self.drops.film.outlets = budget,weights
                    else:
                        self.drops.film.budget = np.bincount(g.group,g.rate,17)*.001*dt
                art,directed = self.track.evaluate(time,w)
                hidden = (self.track.factor==0) | (art.amount==art.minimum==0)
                if self.tears:
                    if self.tears_only:
                        directed[:] = 0.
                        hidden[:] = False  # 再着水した涙は肌に残す
                        cloth = np.zeros(17)
                    hidden[[0,7,10]] = False
                if self.water:
                    hidden[:] = False
                    if self.water.opt.water_only:
                        directed[:] = 0.
                        cloth = np.zeros(17)
                if self.bridge and self.bridge.opt.water: hidden[2] = False
                self.drops.mask(hidden)
                if self.tears:
                    blink = np.array([sum(P.w[key+side][f] for key in ("eyeBlink","eyeBlinkSmile")
                                         if key+side in P.w) for side in ("Left","Right")])
                    # 頭の右（画面右）・上・正面に投影した重力。縮尺を除く。
                    head = M[s.rig.i["Head"]]
                    self.tears.right,self.tears.up = unit(head[:,1]),unit(head[:,2])
                    self.tears.ocular.film.gravity = -unit(head[2,[1,2,0]])
                    self.tears.supply(self.drops,time,self.tears.prev_blink+(blink-self.tears.prev_blink)*j/count,
                                      M[s.rig.i["Head"],:,0])
                    if last: self.tears.prev_blink = blink
                if self.water: self.water.advance(self.drops,skin,objects,time,dt)
                if self.bridge: self.bridge.step(self.drops,self.chest,dt)
                tip = self.drops.pendant
                if tip:
                    forward = M[s.rig.i["Head"],:,0]
                    tip.locate(skin,forward,dt,self.drops.last is None)
                p,n,r = self.drops.advance(skin,directed,dt,T,art.flow,
                                           collisions=True,acceleration=acc)
                extra = self.contact.update(s.R,objects,skin,self.drops,dt,
                        cloth*.001*np.clip(art.amount*self.track.factor,0,1),
                        restore if last and emit else None,p,r)
            if self.steps>1:
                self.older = None if self.previous is None else self.previous[0]
                self.previous = (v,[o[3] for o in positions],wet,temp,flux,fabric)
            self.stats = dict(frame=f,head_physical=wet[0],head_shown=directed[0],
                              glands=len(g.rate) if g else 0,active=int(np.count_nonzero(g.rate)) if g else 0,
                              gland_g_s=g.rate.sum() if g else 0.,solver_hz=P.fps*self.steps,
                              **vars(art),**extra,**self.drops.film.balance(self.drops.mass))
            self.centers,self.normals,self.radii = p,n,r
            if self.water: self.stats.update(self.water.report())
            if self.bridge: self.stats.update(self.bridge.report(self.drops,self.chest))
            if self.tears:
                self.tears.record(self.drops,p,time)
                self.stats.update(self.tears.report())
            if self.drops.interface is not None:
                self.stats.update(self.drops.interface_stats())
            if tip:
                self.stats.update(head_pitch=tip.angle,drip_nose=int(tip.site=="nose"),releases=tip.released,
                                  tip_g=1000*self.drops.mass[tip.j],tip_air=int(self.drops.free[tip.j]>0),
                                  tip_x=p[tip.j,0],tip_y=p[tip.j,1],tip_z=p[tip.j,2])
            if hasattr(tip,"summary"): self.stats.update(tip.summary(self.drops))
            if self.drops.ground: self.stats.update(self.drops.ground.ledger())
            if tracking and emit:
                self.drip_view.camera(P,f,p)
                dry = s._picture(P,f,None,None,True)
            if g and emit and (self.detail.pulse or self.track_outlets):
                self.stats.update(g.ledger())
            self.drops.film.thickness = self.drops.film.kg/(
                area_of(v[self.drops.tri])*self.drops.rho)
            return self.paint(f,directed,art,p,n,r,v,dry)
        finally:
            for part,original in restore: s.R.replace(part,original)

    def paint(self,f,directed,art,p,n,r,v,dry):
        s,P = self.s,self.plan
        c = next(c for c in P.cams if c.start<=f<c.start+c.n)
        i = f-c.start
        up = np.cross(n,np.cross([0,0,1],n))
        up[np.linalg.norm(up,axis=1)<1.e-7] = [1.,0.,0.]
        up = unit(up)
        right = np.cross(up,n)
        if self.drops.interface is not None:
            from .meniscus import frame,caps
            up,right = frame(self.drops,n,up)
        k = art.style
        active = (directed[self.drops.region]>0) | bool(self.water)
        radius = (r*art.gain*(1+.55*k)*active)[:,None,None]
        if self.bridge:
            front = self.drops.region==2
            radius[front,0,0] = r[front]*art.gain*(1+.55*k)
        if self.tears:
            ids = self.tears.ids
            radius[ids,0,0] = r[ids]*self.tears.opt.gain*art.gain*(1+.55*k)
        if self.water and self.water.level is not None: radius[p[:,2]<=self.water.level] = 0.
        tip = self.drops.pendant
        if tip:
            tip_radius = radius[:,0,0].copy()
            radius[tip.j] = 0.
        if dry is None:
            self.free.update(self.drops,p,n,right,up,radius.ravel(),1/P.fps,art,False)
            return
        aspect = np.divide(self.drops.height,r,out=np.ones_like(r),where=r>0)[:,None,None]
        stretch = self.drops.stretch[:,None,None]
        vp = perspective(c.fov(i),P.size[0]/P.size[1])@c.view[i]
        sky = s.climate.sky(f/P.fps,s.sky,s.look) if s.climate else s.sky
        if self.drip_view:
            self.drip_view.paint(p,tip_radius if tip else None,vp,c.eye[i],sky,dry,art)
        visible = (directed[self.drops.film.regions]>0) | bool(self.water)
        if self.bridge: visible |= self.drops.film.regions==2
        if self.tears:
            self.tear_view.draw(self.drops,v,c.eye[i],art)
            visible |= self.tears_only | np.isin(self.drops.film.regions,(0,7,10))
        shown = self.drops.film.thickness*visible
        if art.shine and np.any(shown):
            gloss(self.coat,v,shown,vp,c.eye[i],sky,dry,art.shine)
            if self.coat.name in s.R.mesh:
                s.R.mesh[self.coat.name][1]["c"][:,:3] = self.coat.col
            s.R.add(self.coat,skip_weld=True)
            s.R.show(self.coat.name,True)
        ids,chunks,info = self.free.update(self.drops,p,n,right,up,radius.ravel(),1/P.fps,art)
        self.stats.update(info)
        self.free.draw(s.R,ids,chunks,p,n,radius.ravel(),vp,c.eye[i],sky,dry,art)
        radius[ids] = 0
        for (base,part),highlight in [(self.bead,False),(self.light,True)]:
            if not np.any(radius>=.00006) or (highlight and not art.shine): continue
            if self.drops.interface is not None:
                if highlight: continue  # 実際に変形した表面法線で面光源を描く。
                vertices = caps(self.drops,base,p,n,right,up,r,radius.ravel(),art)
            else:
                vertices = legacy_bead(base,k,stretch,right,up,n,aspect,p,radius,highlight)
            part.V = vertices.reshape(-1,3)
            if not highlight:
                part.col = liquid(part,p,n,radius.ravel(),vp,c.eye[i],sky,dry,art,
                                  contact=self.drops.interface is not None)
                if part.name in s.R.mesh:
                    s.R.mesh[part.name][1]["c"][:,:3] = part.col
            s.R.add(part,skip_weld=True)
            s.R.show(part.name,True)
        if self.water: self.water_view.draw(c.eye[i],art.style)
        image = s.draw(P,f)
        if self.symbol:
            from ..film.manga import Paper, symbol
            w,h = P.size
            proj = perspective(c.fov(i),w/h)
            q = proj@c.view[i]@np.r_[s.point(P,f,"head_center"),1]
            if q[3]>.03:
                center = (1+q[:2]/q[3]*[1,-1])*[w/2,h/2]
                paper = Paper(image)
                symbol(paper,"sweat",center,.105*s.scale*proj[1,1]*h/(2*q[3]),
                       (0,-1),.18+i/P.fps,.36+c.n/P.fps,self.seed,offset=(.85,-.32),size=.67)
                image = paper.image()
        return image


def legacy_bead(base,k,stretch,right,up,n,aspect,p,radius,highlight):
    x,y,z = base.T
    if highlight:
        x,y,z = x*.16-.36, y*.22+.37,z*.09+.86
    taper = 1-(k*.30+.27*stretch)*y[None,:,None]
    d = (right[:,None,:]*x[None,:,None]*taper/(1+.22*stretch) +
         up[:,None,:]*y[None,:,None]*(1.09+.46*k+.58*stretch) +
         n[:,None,:]*aspect*(.05+z*.95)[None,:,None]/(1+.17*stretch))
    vertices = p[:,None,:]+radius*d
    vertices[radius[:,0,0]<.00006] = [0.,0.,-100.]
    return vertices


def render(args,body,out):
    from ..cli import load
    from ..stage import Stage
    from ..film.video import write, movie_size
    from ..core.geom import ROOT
    from PIL import Image
    folder,spec = load(args.project)
    if not spec["character"]: raise ValueError("人物のある作品を指定してください")
    spec["look"]["preset"] = args.look or ("real" if args.style<.35 else "toon")
    # 簡略化で左右の間をまたぐ三角ができると、接触幅を過大評価する。
    s = Stage(spec,folder,world=args.scene,detail="元" if args.chest.press else None)
    credit = None
    if s.actor.resolve()==(ROOT/"projects/lida").resolve():
        credit = "Lida / LidaHaloEngine"
    elif str(spec["character"].get("base","")).startswith("elyse") or s.actor.name=="elyse":
        credit = "Elyse / LidaHaloEngine"
    if args.scene:
        movie = spec.get("movie")
        if not movie: raise ValueError("--scene は movie のある作品用です")
        shots,fps,size = movie["shots"],movie["fps"],movie_size(movie,1.)
    else:
        fps,size = args.fps or 24,(args.size,args.size)
        camera = dict(target="face",size=args.framing,yaw=args.yaw)
        if args.video: camera["to"] = dict(yaw=-args.yaw)
        shots = [dict(name="sweat",seconds=args.seconds,camera=camera)]
        if args.motion: shots[0]["motion"] = dict(type=args.motion)
        if args.tears!="off" and args.tear_expression!="neutral":
            shots[0]["expression"] = [{args.tear_expression:.62}]
    # 下見の高精度設定は姿勢も水も同じ時間軸。出力fpsは記録するコマだけを選ぶ。
    # 本編のシーンはカット・VFXや演出キーを元の時刻で維持する。
    stride = 1 if args.scene else intervals(args.hz,fps)
    plan = s.plan(shots,fps*stride,size)
    frames_out = (plan.F if stride==1 else round(args.seconds*fps)) if args.video else 1
    hz = plan.fps*args.scene_steps if args.scene_steps else args.hz
    tears = None
    if args.tears!="off":
        from .tears import Settings
        tears = Settings.read(args)
        if tears.blink>=0:
            pulse = np.clip(1.-abs(np.arange(plan.F)/plan.fps-tears.blink)/.105,0.,1.)
            for side in ("Left","Right"):
                key = "eyeBlink"+side
                plan.w[key] = np.maximum(plan.w.get(key,0.),pulse)
    layer = Layer(s,plan,body.track,args.seed,body.physics,args.symbol,body.detail,body.materials,hz,
                  args.wetting,tears)
    layer.tears_only = args.tears_only
    if args.bow:
        from .drip import bend
        bend(s,plan,args.bow)
    if tears and args.tear_wipe!="off":
        from .wipe_motion import stroke
        stroke(s,plan,args.tear_wipe,tears.wipe_time)
    if args.sources.enabled:
        from .sources import Sources
        from .water_view import WaterView
        layer.water = Sources(args.sources,s.point(plan,0,"head_center"),args.seed,args.floor_z)
        layer.water_view = WaterView(layer.water,s.R,args.seed)
    if (layer.water or (args.chest.press and not tears)) and not args.scene:
        from ..core.render import orbit
        shower = bool(args.sources.shower)
        for cam in plan.cams:
            for i in range(cam.n):
                f = cam.start+i
                focus = s.point(plan,f,"head_center")+[0.,0.,-.055 if shower else -.20]
                height = (.84 if shower else .68)*s.scale/args.framing
                dist = .5*height/np.tan(np.radians(.5*cam.fov(i)))
                yaw = args.yaw*(1.-2*f/max(1,plan.F-1)) if args.video else args.yaw
                cam.eye[i],cam.view[i] = orbit(focus,yaw,9.,dist)
                cam.point[i] = focus
    elif tears and not args.scene:
        # 涙の下見では瞳から顎を中心に。作品側のカメラは変更しない。
        from ..core.render import orbit
        for cam in plan.cams:
            for i in range(cam.n):
                f = cam.start+i
                focus = s.point(plan,f,"nose")
                height = .245*s.scale/args.framing
                dist = .5*height/np.tan(np.radians(.5*cam.fov(i)))
                yaw = args.yaw*(1.-2*f/max(1,plan.F-1)) if args.video else args.yaw
                cam.eye[i],cam.view[i] = orbit(focus,yaw,-.72*args.bow,dist)
                cam.point[i] = focus
    if args.drip!="off":
        from .drip import Pendant
        values = (layer.drops,layer.part,s.base.landmarks,args.drip,args.drop_mm,args.fill)
        if args.pinch:
            from .pinch import Pinching
            layer.drops.pendant = Pinching(*values,slow=args.neck_slow,satellites=not args.no_satellite)
        else:
            layer.drops.pendant = Pendant(*values)
    if args.floor!="off":
        from .floor import Ground
        layer.drops.ground = Ground(args.floor,args.floor_z,args.splash)
    if layer.drops.pendant or layer.drops.ground:
        from .drip_view import View
        layer.drip_view = View(layer,args)
    if args.chest.press or args.chest.shadow:
        from ..softbody.cleft import Patch
        from .cleft import Bridge
        opt = args.chest
        if "UpperChest" in s.rig.i:
            patch = Patch(s,layer.part,layer.drops.tri,opt.press,opt.release,opt.shadow)
            if patch.valid:
                layer.chest = patch
                if opt.press:
                    layer.bridge = Bridge(opt)
                    if not args.video:
                        # 静止画は寄せ切った形。動画は外力を加える前の自然な形から始める。
                        patch.servo.x = opt.press
        if opt.press and not layer.chest:
            raise ValueError("胸の左右面が見つかりません。接触部分の肌を含むモデルを指定してください")
    layer.track_outlets = bool(args.pore or args.save_glands)
    watch = list(dict.fromkeys(args.pore))
    if args.save_glands and not watch:
        _,indices = np.unique(layer.glands.group,return_index=True)
        watch = [int(i) for i in indices]
    if watch and max(watch)>=len(layer.glands.face):
        raise ValueError(f"汗腺ID は 0〜{len(layer.glands.face)-1}")
    times = np.array([0.]+[row["seconds"] for row in body.history])
    values = np.vstack([np.zeros(17)]+[row["wet"] for row in body.history])
    woven = np.vstack([np.zeros(17)]+[row["fabric_g"] for row in body.history])
    temperatures = np.vstack([body.history[0]["skin_C"]]+[row["skin_C"] for row in body.history])
    cornea = None
    if tears and (args.save_state or args.wet_cache):
        cornea = layer.tears.ocular.save(out,frames_out,fps)
    snapshots = []
    def frames(file,probe):
        writer = None
        for tick in range(1+(frames_out-1)*stride):
            f,phase = divmod(tick,stride)
            t = body.time if args.timeline is None else args.timeline+tick*args.rate/plan.fps
            wet = np.array([np.interp(t,times,col) for col in values.T])
            temp = np.array([np.interp(t,times,col) for col in temperatures.T])
            j = min(len(body.history)-1,max(0,np.searchsorted(times,t)-1))
            row = body.history[j]
            flux = (row["thermal_g"]+row["directed_g"])/(body.area*(times[j+1]-times[j]))
            fabric = np.array([np.interp(t,times,col) for col in woven.T])
            image = layer.draw(tick,wet,temp,flux if t>0 else np.zeros(17),fabric,phase==0)
            if phase: continue
            layer.stats["frame"] = f
            if recorder: recorder.sweat(layer)
            if cornea is not None:
                for key,grid in cornea.items(): grid[f] = getattr(layer.tears.ocular.film,key)
            record = dict(time_s=f/fps,thermal_s=min(t,body.time),**layer.stats)
            if writer is None:
                writer = csv.DictWriter(file,fieldnames=list(record))
                writer.writeheader()
            writer.writerow(record)
            if probe:
                g = layer.glands
                from . import PARTS
                for idx in watch:
                    probe.writerow([f,f/fps,idx,PARTS[g.group[idx]],g.face[idx],*g.uv[idx],
                                    g.rate[idx],g.gross[idx],g.stored[idx],g.released[idx]])
            if f%fps==0: file.flush()
            if f==0 or (args.video and f in (frames_out//2,frames_out-1)):
                Image.fromarray(image).save(out/("preview.png" if f==0 else f"frame_{f}.png"))
                if args.wetmap:
                    from .diagnostic import capture
                    snapshots.append(capture(layer,tick,f))
            yield image
    from contextlib import ExitStack
    with ExitStack() as stack:
        file = stack.enter_context((out/"surface.csv").open("x",newline="",encoding="utf-8-sig"))
        recorder = None
        if args.wet_cache:
            from ..wetting.cache import Recorder
            recorder = stack.enter_context(Recorder(out/"wet.hwc",fps,credit))
        probe = None
        if watch:
            trace = stack.enter_context((out/"pores.csv").open("x",newline="",encoding="utf-8-sig"))
            probe = csv.writer(trace)
            probe.writerow(["frame","time_s","id","region","face","u","v","rate_g_s",
                            "secreted_g","held_g","released_g"])
        if args.video:
            write(out/"sweat.mp4",frames(file,probe),fps,new=True)
        else:
            next(frames(file,probe))
    if cornea is not None:
        for grid in cornea.values(): grid.flush()
        from .ocular_chart import chart
        chart(out,credit)
    layer.contact.save(out,layer.drops,layer.free,args.save_state)
    if layer.drops.ground: layer.drops.ground.save(out)
    if snapshots:
        # 本編の連続描画と時系列の履歴に診断描画を混ぜない。
        from .diagnostic import save
        for snapshot in snapshots: save(layer,snapshot,out,credit)
    if args.save_glands and layer.glands:
        g = layer.glands
        np.savez(out/"glands.npz",tri=layer.drops.tri,face=g.face,uv=g.uv,region=g.group,
                 threshold=g.threshold,capacity=g.capacity,phase=g.phase,g_s=g.rate,
                 secreted_g=g.gross,held_g=g.stored,released_g=g.released)
    return dict(part=layer.part.name,frames=frames_out,credit=credit,pose_hz=plan.fps,
                look=s.look["preset"],surface=layer.drops.film.balance(layer.drops.mass),
                final_frame=layer.stats,**layer.drops.count)
