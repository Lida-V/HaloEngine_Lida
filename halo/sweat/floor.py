# Copyright (c) 2027 Lida
"""水平床での着水、二次飛沫、吸収。departed_g の内訳を別に積算する。"""
import csv
import numpy as np

# 広がりの倍率、二次飛沫の倍率、吸収速度 /s。演出用の相対値。
FINISH = {"tile":(1.,1.,0.), "wood":(.87,.55,.48), "fabric":(.68,.08,5.)}


class Ground:
    def __init__(self,kind,z,splash):
        self.spread,self.scatter,self.rate = FINISH[kind]
        self.kind,self.z,self.strength = kind,z,splash
        self.events = []
        self.started = False
        self.spots = []
        self.spray = []
        self.time = self.total = self.absorbed = self.error = 0.

    def tick(self,dt):
        self.time += dt
        pending = []
        for t,p,v,m in self.spray:
            end = t+2*v[2]/9.81
            if end>self.time:
                pending.append((t,p,v,m))
            else:
                self.pool(end,p[:2]+v[:2]*(end-t),m,1.2)
        self.spray = pending
        for spot in self.spots:
            t,x,y,m,r,soaked = spot
            take = m*(-np.expm1(-self.rate*min(dt,max(0.,self.time-t))))
            spot[3] -= take
            spot[5] += take
            self.absorbed += take

    def pool(self,t,xy,m,spread):
        radius = np.cbrt(.75*m/(np.pi*997))*spread
        # 隣り合った水たまりの面積を合算し、重心へまとめる。
        for spot in reversed(self.spots):
            _,x,y,water,r,soaked = spot
            if np.sum((xy-[x,y])**2)<(.65*(r+radius))**2:
                spot[1:3] = ((water+soaked)*np.array([x,y])+m*xy)/(water+soaked+m)
                spot[3] += m
                spot[4] = np.hypot(r,radius)
                return
        self.spots.append([t,*xy,m,radius,0.])

    def strike(self,time,pos,velocity,kg,rho,sigma,source):
        speed = max(0.,-velocity[2])
        diameter = np.cbrt(6*kg/(rho*np.pi))
        we = rho*speed**2*diameter/sigma
        from ..vfx.liquid import impact_fraction
        share = float(impact_fraction(diameter,speed,rho,sigma,strength=self.strength*self.scatter))
        count = int(np.ceil(share*65))
        for i in range(count):
            angle = i*2.399963+len(self.events)
            scale = (.065+.12*((i*.618)%1))*speed
            v = scale*np.array([np.cos(angle),np.sin(angle),.67+.5*np.sin(3*angle)])
            self.spray.append((time,pos.copy(),v,kg*share/count))
        self.pool(time,pos[:2],kg*(1-share),self.spread*np.clip(we**.25,1.4,6))
        self.total += kg
        self.events.append(dict(time_s=time,source=source,x_m=pos[0],y_m=pos[1],z_m=self.z,
                                mass_g=kg*1000,diameter_mm=diameter*1000,speed_m_s=speed,
                                weber=we,secondary=count,splash_g=kg*share*1000))

    def resolve(self,d,first,hits,indices=None):
        # velocity は積分後。床・肌・布・髪のうち最初の面だけが受け取る。
        for k in (range(len(d.inflight)) if indices is None else indices):
            j = d.inflight[k]
            if d.mass[j]<=0: continue
            h = d.flight_dt[k]
            p = d.origin[k]
            v = d.velocity[j].copy()
            v[2] += 9.81*h
            if p[2]<self.z or d.air[j,2]>self.z: continue
            t = (v[2]+np.sqrt(v[2]**2+19.62*(p[2]-self.z)))/9.81
            if t>h+1.e-10 or t>first[k]*h: continue
            q = p+v*t
            q[2] = self.z
            v[2] -= 9.81*t
            pendant = d.pendant
            source = pendant.site if pendant and pendant.j==j else "skin"
            if getattr(pendant,"sat",None)==j: source = "satellite"
            if getattr(d,"tears",None) and j in d.tears.ids:
                source = "tear_left" if j in d.tears.slots[0] else "tear_right"
            self.strike(self.time-h+t,q,v,d.mass[j],d.props[0,j],d.props[2,j],source)
            hits[k] = None
            d.expire([j])

    def ledger(self):
        wet = sum(s[3] for s in self.spots)
        flying = sum(s[3] for s in self.spray)
        residual = abs(self.total-wet-flying-self.absorbed)
        if not np.isfinite(residual) or residual>1.e-10:
            raise ArithmeticError("床と飛沫の水量を確認してください")
        self.error = max(self.error,residual)
        return dict(floor_hits=len(self.events),floor_g=1000*self.total,pool_g=1000*wet,
                    splash_g=1000*flying,soaked_g=1000*self.absorbed,floor_error_g=1000*self.error)

    def save(self,out):
        with (out/"landings.csv").open("x",newline="",encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f,fieldnames="time_s source x_m y_m z_m mass_g diameter_mm speed_m_s weber secondary splash_g".split())
            writer.writeheader()
            writer.writerows(sorted(self.events,key=lambda e:e["time_s"]))
