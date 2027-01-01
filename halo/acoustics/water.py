"""雨粒の接触と砕波の着水を、物理側の乱数を消費せずに録音する。"""
import ctypes
import numpy as np
from ..sound import SR


def minnaert(radius,depth=0.):
    pressure=101325.+998.*9.81*depth
    return np.sqrt(3*1.4*pressure/998.)/(2*np.pi*radius)


def sound(e,seed):
    rng=np.random.default_rng(seed)
    f=e.get("hz",0)
    n=int(SR*(.055 if f else .02))
    t=np.arange(n)/SR
    x=rng.standard_normal(n)*np.exp(-t/.0013)
    if f:
        if f<.45*SR:
            x+=2.7*np.sin(2*np.pi*f*t)*np.exp(-t/np.clip(14/f,.002,.009))
    elif e["surface"] in ("roof","ornament"):
        x+=np.sin(2*np.pi*1600*t)*np.exp(-t/.004)
    else:
        x=np.convolve(x,np.ones(5)/5,mode="same")
    x[-128:]*=np.linspace(1,0,128)
    return (.043*x).astype(np.float32)


def poll_level(r,sim):
    """操作中は前回の集計値だけ受け取る。初回・処理中は音量を維持する。"""
    if getattr(r,"_water_owner",None) is not sim:return None
    r._bind()
    if not hasattr(r.d,"hr_resident_level"):return resident_level(r,sim)
    mean=ctypes.c_float()
    status=r.d.hr_resident_level(int(sim.n),ctypes.byref(mean))
    if status<0:raise RuntimeError(r._err())
    return min(1.,7*(2*mean.value)**.25) if status else None


def resident_level(r,sim):
    if getattr(r,"_water_owner",None) is not sim: return None
    r._bind()
    snap=r.d.hr_resident_snapshot
    snap.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p]
    n=sim.n
    q=np.empty(3*n*n+2*n,np.float64)
    image=np.empty((n,n,4),np.float32)
    if not snap(n,q.ctypes.data,image.ctypes.data): raise RuntimeError(r._err())
    return min(1.,float(7*(2*np.mean(q[n*n:]**2))**.25))


class Drops:
    def __init__(self,limit,energy=0):
        self.limit=limit
        self.energy=energy
        self.formed=0
        self.pending=[]
        self.total=0
        self.used=0

    def rain(self,t,p,top,kind,wet,depth=None):
        names=("ground","roof","moving","actor","hair","cloth","ornament")
        speed=np.maximum(.01,-p[:,6])
        # 粒の下面が着いた時刻を60Hzの刻みの中で戻す。
        times=t-np.clip((top+p[:,3]-p[:,2])/speed,0,1/60)
        for i in range(len(p)):
            r=float(p[i,3])
            surface="water" if wet[i] and kind[i]==0 else names[int(kind[i])]
            e=dict(t=float(times[i]),kind="drop",pos=[*p[i,:2].tolist(),float(top[i])],radius=r,
                   surface=surface,gain=float(min(1.,(r/.002)**1.5*speed[i]/9)))
            self.pending.append(e)
            if surface=="water":
                if self.energy:
                    self.entrain(e["t"],e["pos"],r,speed[i],depth[i],e["gain"],"rain")
                    continue
                # 単一滴で巻き込む空気量は未解決。滴径に比例する気泡を一つ置く。
                self.bubble(e["t"]+.001,e["pos"],r*.54,e["gain"]*.65,"rain")

    def entrain(self,t,pos,r,speed,depth,gain,origin):
        # 表面を作るエネルギーと巻き込み体積の上限から、同じ大きさの泡を最大8個に分ける。
        # 体積率・分裂数は演出用。流体の水量や乱数列は変えない。
        if depth<=0 or r<=0 or speed<=0: return
        area=self.energy*998*r**3*speed**2/(6*.072)
        volume=.2*r**3*min(1.,depth/(2*r))
        count=min(8,1+int(area/(r*r)))
        radius=min((volume/count)**(1/3),np.sqrt(area/count),.5*depth)
        if radius<.00016: return
        sub=min(depth-radius,max(radius,.5*r*speed))
        for i in range(count):
            p=[pos[0],pos[1],float(pos[2]-sub)]
            self.bubble(t+.001+i*.0017,p,radius,gain*.65/np.sqrt(count),origin,sub)

    def bubble(self,t,pos,radius,gain,origin,depth=0.):
        self.formed+=1
        self.pending.append(dict(t=float(t),kind="bubble",surface=origin,pos=list(pos),radius=float(radius),
                                 depth=float(depth),hz=float(minnaert(radius,depth)),gain=float(gain)))

    def crest(self,t,b,velocity,depth=None,volume=None):
        for i,(row,v) in enumerate(zip(b,velocity)):
            if self.energy:
                self.entrain(t,row[:3],np.cbrt(3*volume[i]/(4*np.pi)),abs(v),depth[i],min(1.2,abs(v)*.3),"crest")
                continue
            self.bubble(t,row[:3].tolist(),row[3],min(1.2,abs(v)*.3),"crest")

    def take(self):
        # 同じ刻みでは滴・着水泡・砕波を交互に選び、一種類で枠を埋めない。
        self.total+=len(self.pending)
        groups=[[],[],[]]
        for e in self.pending:
            groups[0 if e["kind"]=="drop" else 1 if e["surface"]=="rain" else 2].append(e)
        for items in groups:
            items.sort(key=lambda e:-e["gain"])
        pairs=[row[i] for i in range(min(self.limit,max(map(len,groups)))) for row in groups if i<len(row)]
        self.pending.clear()
        selected=pairs[:self.limit]
        self.used+=len(selected)
        return sorted(selected,key=lambda e:e["t"])


def simulation(st,limit,energy=0.):
    from ..world.fluid import Simulation
    cfg=st.spec["world"]["surfaces"]
    sim=Simulation(st.world,cfg)
    # 初期化後にCPUへ切り替え、常駐版なら粒の再配置規則はそのままにする。
    sim.gpu=False
    sim.audio=Drops(limit,energy)
    return sim


def advance(sim,until):
    events=[]
    tick=sim.tick_at(until)
    while sim.flow.tick<tick:
        sim.advance((sim.flow.tick+1)/60)
        events.extend(sim.audio.take())
    return events
