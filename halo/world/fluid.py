# Copyright (c) 2026 Lida
"""局所浅水。水深をセル中心、隣への流量を面で持つ。単位は世界 m・秒。"""
from copy import deepcopy
from dataclasses import dataclass
import math
import numpy as np

from ..core.coords import mm_to_m
from ..core.geom import Tree
from ..core.gpu import wanted as software

HZ = 60
DT = 1./HZ
G = 9.80665
MAX_RAIN, MAX_SPRAY = 3072, 1024


@dataclass
class State:
    grid: np.ndarray     # 標高、水深、水面法線のX,Y。行は +Y、列は +X
    drops: np.ndarray    # 世界xyz、半径、速度xyz、種類 0雨 1しぶき
    bounds: tuple        # 左下角x,y、幅、高さ。セル中心で評価
    time: float
    crests: np.ndarray | None = None
    sheet: np.ndarray | None = None
    aeration: np.ndarray | None = None


@dataclass
class _Water:
    tick: int
    h: np.ndarray
    qx: np.ndarray
    qy: np.ndarray
    rain: np.ndarray
    spray: np.ndarray
    rng: np.random.Generator
    spray_rng: np.random.Generator
    surface: np.ndarray
    counts: dict
    added: float = 0.
    foam: object = None
    suds: np.ndarray | None = None
    moving_mask: np.ndarray | None = None


def _tops(world, bounds, n, *, floor=False, meshes=None, rocks=False):
    """静止物を上から見た面。石段や石畳（rocks なら岩も）は床、屋根などは雨を遮る物として別々に測る。"""
    x,y,w,h = bounds
    verts, tris, offset = [], [], 0
    for p in world.parts:
        if (p.name in ("world.path","world.stairs","world.paving") or (rocks and p.name=="world.rock"))!=floor:
            continue
        if p.name in ("world.ground","world.grass","world.lawn","world.flowers","world.woods",
                      "world.petals","world.foam") or p.name.startswith("world.water"):
            continue
        # 初期位置が範囲外の物も後で入ってくる。範囲を絞る前に移動物の面を分ける。
        if meshes is not None:
            p = meshes.geometry(p)
        faces = meshes.split(p,p.T) if meshes is not None else p.T
        if not len(faces):
            continue
        a,b = p.V[:,:2].min(0), p.V[:,:2].max(0)
        if b[0]<x or a[0]>x+w or b[1]<y or a[1]>y+h:
            continue
        xy = p.V[faces,:2]
        keep = ((xy.max(1)>=(x,y)) & (xy.min(1)<=(x+w,y+h))).all(1)
        if not keep.any():
            continue
        rows, remap = np.unique(faces[keep].ravel(),return_inverse=True)
        verts.append(p.V[rows])
        tris.append(remap.reshape(-1,3)+offset)
        offset += len(rows)
    if not verts:
        return None
    v = np.concatenate(verts)
    tree = Tree(v,np.concatenate(tris))
    px = (np.arange(n)+.5)/n
    X,Y = np.meshgrid(x+w*px,y+h*px)
    z = v[:,2].max()+1.
    d,_ = tree.ray(np.stack((X,Y,np.full_like(X,z)),-1),[0.,0.,-1.])
    return z-d


def _advance(h, qx, qy, bed, dx, dt, drag=1.65):
    """面の静水圧差で流量を進める。隣への流出の合計が水深を超えるときだけ制限。"""
    eta = bed+h
    ratio = dt/dx
    friction = math.exp(-drag*dt)
    def flux(a,b,za,zb,q):
        # 高い方の床より上にある部分だけ連通し、空のセルや静止した池に流れを作らない。
        depth = np.maximum(0.,np.maximum(a,b)-np.maximum(za,zb))
        q *= friction
        q += G*ratio*depth*(a-b)
        q[depth<=0.] = 0.
    u,v = qx[:,1:-1],qy[1:-1,:]
    flux(eta[:,:-1],eta[:,1:],bed[:,:-1],bed[:,1:],u)
    flux(eta[:-1,:],eta[1:,:],bed[:-1,:],bed[1:,:],v)
    outgoing = (np.maximum(qx[:,1:],0)-np.minimum(qx[:,:-1],0)
                +np.maximum(qy[1:,:],0)-np.minimum(qy[:-1,:],0))*ratio
    if np.any(outgoing>h):
        scale = np.minimum(1., h/np.maximum(outgoing,1e-30))
        u *= np.where(u>0,scale[:,:-1],scale[:,1:])
        v *= np.where(v>0,scale[:-1,:],scale[1:,:])
    # 外周の流束は常に0。各面の量は一方から引いて他方に同量加える。
    h += ratio*(qx[:,:-1]-qx[:,1:]+qy[:-1,:]-qy[1:,:])
    np.maximum(h,0.,out=h)


class Simulation:
    """組立時の地面・池・上方遮蔽から初期化。状態は場面ごとに分け、描画時の順序に依存しない。"""
    def __init__(self, world, cfg):
        self.seed = cfg["seed"]
        self.gpu = cfg.get("fluid_gpu",False) and not software()     # 倍精度のGPU計算は Direct3D 版だけ
        self.breakers = cfg.get("breakers",0.)
        self.rain = cfg["rain"]
        self.splash = cfg["splash"]
        self.n = n = cfg["fluid_cells"]
        w = float(cfg["fluid_size"])
        self.dx = w/n
        self.bounds = (float(cfg["fluid_x"])-w*.5,float(cfg["fluid_y"])-w*.5,w,w)
        axis = (np.arange(n)+.5)*self.dx
        self.x,self.y = np.meshgrid(self.bounds[0]+axis,self.bounds[1]+axis)
        ground = world.ground
        self.base = np.asarray(getattr(ground,"original_surface",ground.surface)(self.x,self.y),float)
        from .contacts import CameraMeshes
        meshes = CameraMeshes(world)
        profile=getattr(ground,"profile","default")
        flowing=profile in ("stream","coast","kibune")
        self.profile=profile
        floor = _tops(world,self.bounds,n,floor=True,meshes=meshes,rocks=True)
        self.floor = floor
        self.damage = None
        self.lake = np.zeros((n,n),bool)
        self.initial = np.full((n,n),mm_to_m(cfg["fluid_depth_mm"]),float)
        rise = None
        if floor is not None:
            # 岩は水をせき止める。水面の高さは岩の無い時と同じにし、水から出た頂上には水を置かない（石畳の上には、これまでどおり水がたまる）。
            flat = _tops(world,self.bounds,n,floor=True,meshes=meshes) if any(p.name=="world.rock" for p in world.parts) else floor
            still = self.base if flat is None else np.maximum(self.base,flat)
            self.base = np.maximum(self.base,floor)
            if not flowing and flat is not floor:
                rise = self.base-still
        from .current import Boundary
        self.boundary=Boundary(self,profile,getattr(ground,"river",None)) if flowing else None
        self.drag=.32 if flowing and not self.breakers else 1.65
        self.resident=cfg.get("fluid_resident",False) and self.gpu
        for lake in world.lakes:
            inside = lake.q(self.x,self.y)<1.
            self.lake |= inside
            self.initial[inside] = np.maximum(0.,lake.level-self.base[inside])
        if cfg.get("wave_mm",0):
            # 初期水塊。前縁の位置をわずかに揺らし、面ごとの流量は静止から解く。
            v = (self.y-self.bounds[1])/w
            crest = .20 + .024*np.cos(8.*v)+.011*np.sin(22.*v+self.seed)
            u = ((self.x-self.bounds[0])/w-crest)/.048
            self.initial += mm_to_m(cfg["wave_mm"])*np.exp(-u*u)*np.sin(np.pi*v)**.4
        if rise is not None:
            # 池の中は、上で岩の高さを引いた水深になっている。
            self.initial = np.where(self.lake,self.initial,np.maximum(0.,self.initial-rise))
        self.refresh_obstacles(world,meshes)
        self.actor = None
        # 常駐版は最大水深を毎刻読み戻さず、初期水頭と床の高低差から安全側に細分。
        head=float(self.initial.max())+.24
        if flowing or self.resident:
            wet=self.initial>0
            if wet.any(): head=max(head,float((self.base+self.initial)[wet].max()-self.base.min())+.25)
        self.substeps=max(1,math.ceil(math.sqrt(G*head)*DT/(.58*self.dx)))
        self.steps = None
        self._base_rain = float(self.rain)
        self._climate = None
        self._rain_scale = 1.0
        self._reset()

    def set_climate(self, climate):
        """R25 Climate を接続する（None で解除）。"""
        self._climate = climate

    def set_rain_scale(self, scale):
        """雨量倍率 [0.0, 1.0] を手動設定する（Climate 未接続時に有効）。"""
        if isinstance(scale, bool) or not isinstance(scale, (int, float)):
            raise ValueError(f"rain_scale は数値が必要です: {scale!r}")
        val = float(scale)
        if not math.isfinite(val) or val < 0.0 or val > 1.0:
            raise ValueError(f"rain_scale は 0.0〜1.0 の有限数値が必要です: {scale!r}")
        self._rain_scale = val

    def _current_rain_scale(self):
        if self._climate is not None:
            return float(np.clip(self._climate.at(self.flow.tick * DT)["rain"], 0.0, 1.0))
        return self._rain_scale

    def refresh_obstacles(self, world, meshes=None):
        """制作履歴を適用後、静止物の高さと移動物の局所面を同じ形から作る。"""
        from .contacts import CameraMeshes
        from .rain_contact import Moving
        if meshes is None:
            meshes = CameraMeshes(world)
        self.obstacle = _tops(world,self.bounds,max(128,self.n*3),meshes=meshes) if self.rain else None
        self.moving = Moving(world,meshes)
        from .fluid_moving import ShallowMoving
        self.shallow_moving = ShallowMoving(world,self.bounds,self.n,meshes)

    def set_actor(self, actor, tick=0):
        if self.actor is not actor:
            self.actor = actor
            self._reset(tick)

    def set_footprints(self, steps):
        """静止画と動画は時刻指定の足跡履歴、Liveは現在の記録を参照。"""
        if steps is not self.steps:
            self.steps = steps
            self._reset()

    def _bed(self,t):
        cut = self.damage.water_depth(t) if self.damage is not None else None
        if self.steps is not None:
            marks = self.steps.at(t)
            if len(marks):
                from .deformation import depth
                marks_depth = depth(self.x,self.y,marks)
                cut = marks_depth if cut is None else np.maximum(cut,marks_depth)
        if cut is None:
            return self.base
        bed = self.base-cut
        return np.maximum(bed,self.floor) if self.damage is not None and self.floor is not None else bed

    def _reset(self, tick=0):
        self._generation=getattr(self,"_generation",0)+1
        n = self.n
        count = min(MAX_RAIN,round(self.bounds[2]**2 * self.rain * 24))
        self.flow = _Water(tick,self.initial.copy(),np.zeros((n,n+1)),np.zeros((n+1,n)),
                           np.zeros((count,8)),np.zeros((0,8)),np.random.default_rng([self.seed,417]),
                           np.random.default_rng([self.seed,418]),
                           self._bed(tick*DT),dict(ground=0,water=0,obstacle=0,splash=0))
        self._spawn(np.arange(count),True)
        if self.boundary is not None: self.flow.suds=np.zeros_like(self.initial)
        self._saved = {tick:deepcopy(self.flow)}

    def _contact(self, p, falling=False):
        """雨は真下へ落下。水位が変わるため衝突は毎ステップ解き直す。"""
        s = self.flow
        uv = (p[:,:2]-self.bounds[:2])/self.bounds[2]
        i,j = np.clip((uv*self.n).astype(int),0,self.n-1).T
        top = s.surface[j,i]+s.h[j,i]
        kind = np.zeros(len(p),np.uint8)
        if self.obstacle is not None:
            m = len(self.obstacle)
            ox,oy = np.clip((uv*m).astype(int),0,m-1).T
            roof = self.obstacle[oy,ox]
            kind[roof>top] = 1
            top = np.maximum(top,roof)
        if self.moving.entries or self.actor is not None:
            t = s.tick*DT
            ceiling = (t-DT,p[:,2]-p[:,6]*DT-p[:,3]) if falling else None
            self.moving.apply(t,p[:,:2],top,kind,ceiling)
            if self.actor is not None:
                self.actor.apply(t,p[:,:2],top,kind,ceiling)
        return top,kind,j,i

    def _spawn(self, rows, initial=False):
        if not len(rows):
            return
        s = self.flow
        p = s.rain[rows]
        if not initial and self.resident:
            # 常駐版の検査時はGPUと同じ粒番号・相対刻みのカウンタを使う。
            tick=s.tick-min(self._saved)
            key=np.uint32((self.seed+tick*0x9e3779b9)&0xffffffff)
            k=key+np.asarray(rows,np.uint32)[:,None]*16+np.arange(4,dtype=np.uint32)
            k=k*747796405+2891336453
            k=((k>>((k>>28)+4))^k)*277803737
            r=(((k^(k>>22))>>8)*2.**-24)
        else:
            r = s.rng.random((len(rows),5))
        p[:,:2] = self.bounds[:2]+r[:,:2]*self.bounds[2]
        p[:,3] = .00075+.00155*r[:,2]
        if self.gpu and not initial:
            from .rain_compute import heights
            top = heights(self,p,updated=True)
        else:
            # 組み立て時は描画デバイスの初期化より前に初期位置が必要。
            top = self._contact(p)[0]
        p[:,2] = top+p[:,3]+(5.+r[:,3]*2.)*(r[:,4] if initial else 1.)
        p[:,6] = -4.-r[:,2]*3.
        s.rain[rows] = p

    def _impact(self, j, i, radii):
        if not len(i):
            return
        s = self.flow
        volume = (4.*np.pi/3.)*radii**3
        s.added += float(volume.sum())
        np.add.at(s.h,(j,i),volume/self.dx**2)
        # 雨の衝撃で中心の水を隣へ押す。戻りは流量の式に任せる。
        push = np.zeros_like(s.h)
        np.add.at(push,(j,i),radii*.16)
        push = np.minimum(push,s.h*.12)
        for p,h in ((push,s.h),(push.T,s.h.T)):
            outward = (p[:,:-1]-p[:,1:])*((h[:,1:]>0)&(h[:,:-1]>0))
            h[:,:-1] -= outward
            h[:,1:] += outward

    def _step_particles_cpu(self, active=None):
        s = self.flow
        if len(s.spray):
            p = s.spray
            p[:,:3] += p[:,4:7]*DT
            p[:,2] -= G*DT*DT*.5
            p[:,6] -= G*DT
            xy = p[:,:2]-self.bounds[:2]
            inside = ((xy>=0)&(xy<self.bounds[2])).all(1)
            s.spray = p[inside & (p[:,2]-p[:,3]>self._contact(p)[0])]
        p = s.rain if active is None else s.rain[:active]
        if not len(p):
            return np.zeros(0,np.float64),np.zeros(0,np.uint8),np.zeros(0,int),np.zeros(0,int),np.zeros(0,int)
        p[:,6] = np.maximum(-9.,p[:,6]-G*DT)
        p[:,2] += p[:,6]*DT
        top,kind,j,i = self._contact(p,falling=True)
        hit = np.flatnonzero(p[:,2]-p[:,3]<=top)
        return top,kind,j,i,hit

    def _collect_cpu(self, active=None):
        s = self.flow
        top,kind,j,i,hit = self._step_particles_cpu(active=active)
        if not len(hit):
            return top,hit
        wet = self.lake[j[hit],i[hit]] | (s.h[j[hit],i[hit]]>.0001)
        if getattr(self,"audio",None) is not None:
            self.audio.rain(s.tick*DT,s.rain[hit],top[hit],kind[hit],wet,s.h[j[hit],i[hit]])
        ground = kind[hit]==0
        for code,name in ((2,"moving"),(3,"actor"),(4,"hair"),(5,"hem"),(6,"ornament")):
            n = int((kind[hit]==code).sum())
            if n:
                s.counts[name] = s.counts.get(name,0)+n
        s.counts["obstacle"] += int((~ground).sum())
        s.counts["water"] += int((wet & ground).sum())
        s.counts["ground"] += int((~wet & ground).sum())
        landing = hit[ground]
        self._impact(j[landing],i[landing],s.rain[landing,3])
        return top,hit

    def _particles(self):
        s = self.flow
        p = s.rain
        if not len(p) and not len(s.spray):
            return
        use_default = (self._climate is None and self._rain_scale == 1.0)
        if use_default:
            if self.gpu:
                from .rain_compute import advance
                top,hit = advance(self,apply=True)
            else:
                top,hit = self._collect_cpu()
        else:
            active = int(round(len(p) * self._current_rain_scale()))
            if active == 0 and not len(s.spray):
                return
            top,hit = self._collect_cpu(active=active)
        if not len(hit):
            return
        # しぶきは移動する飛沫の表示。着水時に同じ体積を再度足さない。
        if self.splash:
            ids = hit[s.spray_rng.random(len(hit))<self.splash][:MAX_SPRAY-len(s.spray)]
            if len(ids):
                q = p[ids]
                angle, speed, lift = s.spray_rng.uniform(size=(3,len(ids)))
                angle *= 2.*np.pi
                q[:,3] *= .6
                q[:,2] = top[ids]+q[:,3]+.001
                q[:,4:6] = np.c_[np.cos(angle),np.sin(angle)]*(.25+speed[:,None]*.65)
                q[:,6] = -q[:,6]*(.07+.14*lift)
                q[:,7] = 1.
                s.spray = np.concatenate((s.spray,q))
                s.counts["splash"] += len(q)
        self._spawn(hit)

    def _tick(self):
        s = self.flow
        s.tick += 1
        s.surface = self._bed(s.tick*DT)
        self._particles()
        sm = getattr(self,"shallow_moving",None)
        mask = None
        bed_step = s.surface
        if sm is not None and sm.active:
            from .fluid_moving import apply_displacement
            mask,vx,vy = sm.footprint_at(s.tick*DT,s.surface,s.h)
            if mask.any():
                apply_displacement(s.h,s.qx,s.qy,mask,s.moving_mask,vx,vy,self.dx,DT)
                wall_z = float(np.max(s.surface+s.h))+10.
                bed_step = np.where(mask,wall_z,s.surface)
            else:
                mask = None
        # 固定の60Hzの内側で、深い池では波速に応じて流量更新だけを細分。
        steps = max(1,math.ceil(math.sqrt(G*s.h.max())*DT/(.58*self.dx)))
        if self.boundary is not None or self.resident: steps=max(steps,self.substeps)
        if self.gpu and self.breakers:
            from .breakers import advance as surf
            surf(self,DT,steps)
        elif self.gpu:
            from .flow_compute import advance
            advance(s.h,s.qx,s.qy,bed_step,self.dx,DT/steps,steps,self.drag)
        else:
            for _ in range(steps):
                _advance(s.h,s.qx,s.qy,bed_step,self.dx,DT/steps,self.drag)
        if sm is not None and sm.active:
            if mask is not None:
                apply_displacement(s.h,s.qx,s.qy,mask,s.moving_mask,0.,0.,self.dx,DT,impulse=False)
            s.moving_mask = mask
        if not self.gpu and self.breakers:
            from .breakers import advance as surf
            surf(self,DT)
        if self.boundary is not None:
            from .current import advect
            self.boundary.force(s,s.tick*DT)
            advect(s,self.dx)
        if s.tick%HZ==0:
            self._saved[s.tick] = deepcopy(s)
            if len(self._saved)>7:
                del self._saved[min(k for k in self._saved if k)]

    @staticmethod
    def tick_at(t):
        if not math.isfinite(t):
            raise ValueError("流体の時刻は有限の秒数です")
        return max(0,math.floor(t*HZ+1e-6))

    def advance(self,t):
        target = self.tick_at(t)
        if target<min(self._saved):
            self._reset()
        best = max(k for k in self._saved if k<=target)
        if target<self.flow.tick or self.flow.tick<best:
            self.flow = deepcopy(self._saved[best])
        try:
            while self.flow.tick<target:
                self._tick()
        except RuntimeError:
            # 未初期化のデバイス等で計算できなかった刻みを完了扱いにしない。
            self.flow=deepcopy(self._saved[max(k for k in self._saved if k<=target)])
            raise

    def seek(self,t):
        """秒を60Hzの直前の時刻へ。計算を戻す時は保存済み状態から同じ手順で進める。"""
        self._display_tick=self.tick_at(t)
        try:
            self.advance(t)
        finally:
            self._display_tick=None
        s = self.flow
        grid = np.empty((self.n,self.n,4),np.float32)
        level = s.surface+s.h
        gy,gx = np.gradient(level,self.dx)
        inv = -1./np.sqrt(1.+gx*gx+gy*gy)
        grid[:,:,0],grid[:,:,1] = level,s.h
        grid[:,:,2],grid[:,:,3] = gx*inv,gy*inv
        if self._climate is None and self._rain_scale == 1.0:
            drops = np.concatenate((s.rain,s.spray)).astype(np.float32)
        else:
            active = int(round(len(s.rain) * self._current_rain_scale()))
            drops = np.concatenate((s.rain[:active],s.spray)).astype(np.float32)
        crests,sheet=s.foam.geometry(self.dx) if s.foam else (None,None)
        foam=None
        if s.foam and (len(s.foam.bubbles) or len(s.foam.parcels)):
            foam=getattr(s.foam,"_coverage",None) if self.gpu else None
            if foam is None: foam=s.foam.aeration(self)
        if self.boundary is not None:
            foam=s.suds if foam is None else np.maximum(foam,s.suds)
        return State(grid,drops,self.bounds,s.tick*DT,crests,sheet,foam)
