# Copyright (c) 2027 Lida
"""雨・散水・浸水から、姿勢を反映した面へ水を渡す。長さ m、時間 s、内部質量 kg。"""
from dataclasses import dataclass
import numpy as np

from ..core.geom import Tree
from .filmflow import area_of
from .surface import unit


@dataclass(frozen=True)
class Water:
    rain: float = 0.
    water_wind: float = 0.
    shower: float = 0.
    shower_x: float = 0.
    shower_y: float = -.13
    shower_angle: float = 17.
    pool: float | None = None
    pool_end: float | None = None
    water_start: float = 0.
    water_seconds: float = 0.
    water_only: bool = False

    def __post_init__(self):
        for name,(lo,hi,_) in OPTIONS.items():
            x = getattr(self,name)
            if x is None and name in ("pool","pool_end"): continue
            if type(x) not in (float,int) or not lo<=x<=hi:
                raise ValueError(f"{name} の範囲は {lo} 〜 {hi}")
        if type(self.water_only)!=bool: raise ValueError("water_only は true / false")
        if self.pool_end is not None and (self.pool is None or not self.water_seconds):
            raise ValueError("水位変化には --pool と正の --water-seconds が必要です")
        if self.water_only and not self.enabled: raise ValueError("雨量・流量または水位を指定してください")

    @property
    def enabled(self):
        return bool(self.rain or self.shower or self.pool is not None)

    def level(self,t):
        if self.pool_end is None: return self.pool
        u = np.clip((t-self.water_start)/self.water_seconds,0.,1.)
        return self.pool+(self.pool_end-self.pool)*u*u*(3-2*u)


OPTIONS = dict(rain=(0,500,"雨量 mm/h"),water_wind=(-8,8,"雨の横速度 m/s"),
               shower=(0,30,"シャワー L/min"),shower_x=(-3,3,"ノズル左右 m"),
               shower_y=(-3,3,"ノズル前後 m"),shower_angle=(1,55,"噴射の半角 °"),
               pool=(-100,100,"水位 Z m"),pool_end=(-100,100,"最終水位 Z m"),
               water_start=(0,3600,"散水開始・水位変化開始 s"),
               water_seconds=(0,3600,"散水・水位変化の秒数（0で連続散水）"))


def arguments(p):
    for k,(_,_,label) in OPTIONS.items():
        p.add_argument("--"+k.replace("_","-"),type=float,help=label)
    p.add_argument("--water-only",action="store_true",default=None,help="水源を使い演出用の発汗を止める")


def settings(p,args,config):
    raw = config.pop("water",{})
    if not isinstance(raw,dict): p.error("water は設定オブジェクトです")
    raw.update({k:getattr(args,k) for k in Water.__annotations__ if getattr(args,k) is not None})
    try: opt = Water(**raw)
    except (ValueError,TypeError) as e: p.error(str(e))
    if opt.enabled:
        if not args.project or args.swatch: p.error("雨・シャワー・プールには人物の作品を指定してください")
        if opt.water_only: args.symbol = False
        if args.wetting=="legacy": args.wetting = "live"
    return opt


def submerged(z,h):
    """水平面で切った三角形の水中面積比。高低差ゼロの辺も扱う。"""
    a,b,c = np.sort(z,axis=1).T
    q = (c<=h).astype(float)
    lo = (a<h)&(h<b)
    hi = (a<h)&(b<=h)&(h<c)
    q[lo] = (h-a[lo])**2/((b[lo]-a[lo])*(c[lo]-a[lo]))
    q[hi] = 1-(c[hi]-h)**2/((c[hi]-a[hi])*(c[hi]-b[hi]))
    return q


def trace(surfaces,o,d,z):
    """同一の標本を複数の受け手に渡さない。-1 は下面まで遮蔽物なし。"""
    length = np.maximum(0.,(o[:,2]-z)/-d[:,2])
    owner = np.full(len(o),-1)
    face = owner.copy()
    for i,(_,v,t) in enumerate(surfaces):
        if not len(t) or v[:,2].max()<z: continue
        dist,idx = Tree(v,t).ray(o,d)
        hit = (idx>=0)&(dist<length)
        length[hit],owner[hit],face[hit] = dist[hit],i,idx[hit]
    return owner,face,length


def beads(d,eligible,rng):
    # 同じ部位の空き枠だけ。涙・演出滴の状態を借りない。
    available = (d.mass==0)&(d.free<=0)&(d.cool<=0)
    if d.tears: available[d.tears.ids] = False
    if d.pendant:
        available[d.pendant.j] = False
        if hasattr(d.pendant,"sat"): available[d.pendant.sat] = False
    f = d.film
    faces = np.flatnonzero(eligible & (f.kg>1.e-7))
    if not len(faces): return
    rng.shuffle(faces)
    region = f.regions[faces]
    for group in np.unique(region):
        ids = np.flatnonzero(available & (d.region==group))
        take = faces[region==group][:len(ids)]
        if not len(take): continue
        ids = ids[:len(take)]
        d.clear_interface(ids)
        d.face[ids] = take
        d.weights[ids] = rng.dirichlet([2.,2.,2.],len(ids))
        m = np.minimum(f.kg[take]*.58,rng.uniform(.75,6.,len(ids))*1.e-6)
        d.mass[ids] = m
        f.kg[take] -= m


class Sources:
    width = 1.6

    def __init__(self,opt,head,seed,floor_z=0.):
        self.opt,self.head,self.floor = opt,np.array(head),floor_z
        self.nozzle = self.head+[opt.shower_x,opt.shower_y,.43]
        self.rng,self.pick = map(np.random.default_rng,np.random.SeedSequence(seed).spawn(2))
        self.total = dict(rain=0.,shower=0.,immersion=0.,water_skin=0.,water_hair=0.,
                          water_cloth=0.,water_floor=0.,water_pool=0.,runoff=0.)
        self.error = self.rejoined = 0.
        self.phase = np.random.default_rng(seed).random(1024)
        self.lap = np.full(1024,-1.)
        self.offset = np.zeros((1024,2))
        self.level = self.was_under = None
        self.rays = {}
        self.footprint = None
        self.center = self.head[:2].copy()

    def wet_floor(self,points,mass):
        """散水の床は定幅の区画に集約し、肌から離れた滴の収支とは分ける。"""
        if self.footprint is None:
            self.footprint = np.zeros((96,96))
            self.moment = np.zeros((*self.footprint.shape,2))
            self.soaked = self.outside = 0.
        grid = self.footprint
        cell = np.floor((points[:,:2]-self.head[:2])/.05).astype(int)+48
        keep = ((cell>=0)&(cell<96)).all(axis=1)
        self.outside += (~keep).sum()*mass
        np.add.at(grid,tuple(cell[keep].T),mass)
        np.add.at(self.moment,tuple(cell[keep].T),points[keep,:2]*mass)

    def spray(self,dt):
        w = self.opt
        if w.rain:
            # 同じ滴が飛ぶ間は散布位置を固定。上から次の滴が来た時だけ引き直す。
            lap = np.floor(self.phase+self.t*2)
            new = lap!=self.lap
            self.offset[new] = self.rng.random((new.sum(),2))
            self.lap = lap
            uv = (np.indices((32,32)).reshape(2,-1).T+self.offset)/32-.5
            d = np.tile(unit(np.array([w.water_wind,0.,-6.])),(len(uv),1))
            o = self.head+np.column_stack((uv*self.width,np.full(len(uv),.9)))
            o[:,0] -= w.water_wind*.9/6
            yield "rain",o,d,w.rain*self.width**2*dt/3600
        if w.shower:
            i = np.arange(96)
            a = i*2.399963
            uv = np.stack((np.cos(a),np.sin(a)),1)*np.sqrt((i[:,None]+.5)/96)
            o = self.nozzle+np.column_stack((uv*.062,np.zeros(len(i))))
            direction = uv*np.tan(np.radians(w.shower_angle))+self.rng.normal(0,.009,uv.shape)
            d = unit(np.column_stack((direction,np.full(len(i),-1.))))
            yield "shower",o,d,w.shower*dt/60

    def advance(self,d,v,posed,t,dt):
        self.t = t
        w = self.opt
        h = self.level = w.level(t)
        d.pool_source = self if h is not None else None
        surfaces = [(None,v,d.tri)]+[(m,x+m.shift if m.kg.ndim==1 else x,m.tri)
                                     for _,m,_,x,_ in posed]
        end = w.water_start+w.water_seconds if w.water_seconds else np.inf
        span = min(t+dt,end)-max(t,w.water_start)
        sprays = list(self.spray(span)) if span>1.e-12 else []
        if self.footprint is not None:
            take = self.footprint*(-np.expm1(-d.ground.rate*dt))
            self.footprint -= take
            self.moment *= np.exp(-d.ground.rate*dt)
            self.soaked += take.sum()
        self.rays.clear()
        if not sprays and h is None: return
        ledger = self.total
        kg = [np.zeros(len(tri)) for _,_,tri in surfaces]
        if sprays:
            starts = np.concatenate([s[1] for s in sprays])
            dirs = np.concatenate([s[2] for s in sprays])
            owner,face,length = trace(surfaces,starts,dirs,self.floor if h is None else h)
            offset = 0
            for name,o,direction,m in sprays:
                sl = slice(offset,offset+len(o))
                offset += len(o)
                self.rays[name] = (o,direction,length[sl],owner[sl])
                ledger[name] += m
                packets = m/len(o)
                ledger["water_floor" if h is None else "water_pool"] += packets*(owner[sl]<0).sum()
                if d.ground and h is None:
                    miss = owner[sl]<0
                    self.wet_floor(o[miss]+length[sl][miss,None]*direction[miss],packets)
                for i in np.unique(owner[sl]):
                    if i>=0: np.add.at(kg[i],face[sl][owner[sl]==i],packets)
        f = d.film
        for (model,x,tri),offered in zip(surfaces,kg):
            skin = model is None
            if skin:
                target = f.kg
                area = area_of(x[tri])
                cap = .22*area
                supply = offered
                key = "water_skin"
            else:
                hair = model.kg.ndim==1
                target = model.kg if hair else model.kg[1]
                cap = model.cap
                supply = np.bincount(tri.ravel(),np.repeat(offered/3,3),len(target))
                key = "water_hair" if hair else "water_cloth"
            accepted = np.minimum(supply,(cap-target).clip(0))
            target += accepted
            ledger["runoff"] += (supply-accepted).sum()
            gain = accepted.sum()
            if skin: eligible = accepted>0.
            if h is not None:
                if skin:
                    fraction = submerged(x[tri,2],h)
                    goal = .045*area*fraction
                    border = (fraction>0)&(fraction<1)
                    if border.any():
                        center = np.average(x[tri[border],:2].mean(1),axis=0,weights=area[border])
                        self.center += (center-self.center)*(-np.expm1(-dt*9))
                    under = fraction>0
                    if self.was_under is not None: eligible |= self.was_under & ~under
                    self.was_under = under
                    eligible &= ~under
                else:
                    goal = cap*(x[:,2]<=h)
                draw = (goal-target).clip(0)*(-np.expm1(-dt*(14 if skin else 5)))
                target += draw
                ledger["immersion"] += draw.sum()
                gain += draw.sum()
            ledger[key] += gain
            f.incoming += gain
            if skin: beads(d,eligible,self.pick)
            else: f.exported += gain
        net = sum(ledger[k] for k in ("rain","shower","immersion"))
        out = sum(ledger[k] for k in ("water_skin","water_hair","water_cloth","water_floor","water_pool","runoff"))
        self.error = max(self.error,abs(net-out))
        if not np.isfinite(net+out) or self.error>1.e-9: raise ArithmeticError("外部水源の収支")

    def intercept(self,d,first,hits):
        for k,j in enumerate(d.inflight):
            start,end = d.origin[k,2],d.air[j,2]
            if min(start,end)>self.level: continue
            at = 0. if start<=self.level else (start-self.level)/(start-end)
            if at<=first[k]:
                self.rejoined += d.mass[j]
                first[k],hits[k] = at,None
                d.expire([j])

    def report(self):
        wet = dry = outside = 0.
        if self.footprint is not None:
            wet,dry,outside = self.footprint.sum(),self.soaked,self.outside
            if abs(wet+dry+outside-self.total["water_floor"])>1.e-9: raise ArithmeticError("散水の床収支")
        return dict(water_puddles_g=wet*1000,water_soaked_g=dry*1000,water_outside_g=outside*1000,
                    **{k+"_g":1000*v for k,v in self.total.items()},water_error_g=self.error*1000,
                    water_return_g=self.rejoined*1000,water_level_m=self.level or 0.)
