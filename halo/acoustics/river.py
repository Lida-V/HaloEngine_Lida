"""自然環境の位置音。編集した水路・樹木・岸を動画と操作の両方に反映。"""
import numpy as np
from ..sound import SR, _band
from ..move.sway import wind_at
from ..world.landform import valley_axis, valley_width
from .scene import listener


def spatial(world):
    profile=getattr(getattr(world,"ground",None),"profile",None)
    return profile in ("forest","alpine") or (
        profile in ("stream","coast","kibune") and getattr(world,"fluid",None) is not None)


def design(seed,profile="kibune"):
    room,wet,decay,gain={
        "forest":(18,.06,.39,1.04),"stream":(16,.075,.49,1.15),
        "alpine":(32,.10,.81,1.09),"coast":(28,.035,.28,1.12),
        "kibune":(12,.09,.52,1.36)}[profile]
    return dict(seed=seed,environment=True,movie=True,mix=dict(environment=gain),
                space=dict(room=room,wet=wet,decay=decay))


def _sources(seed,n,world=None):
    """瀬と葉擦れの位置、モノラル波形、距離減衰の基準。動画と操作で共有。"""
    rng=np.random.default_rng([seed, 651])
    at=np.arange(n)/SR

    def band(lo,hi):
        v=_band(rng.standard_normal(n),lo,hi)
        return v/max(1e-6,v.std())

    def gust(rate):
        a=np.arange(0,at[-1]+2/rate,1/rate)
        return np.interp(at,a,rng.uniform(.35,1.45,len(a)))

    ground=getattr(world,"ground",None)
    profile=getattr(ground,"profile","kibune")
    if profile in ("forest","alpine"):
        # 近くの木を優先しつつ、同じ方角に音源を集中させない。
        trees=[o for o in world.objects if o["type"] in ("tree","pine","cherry")]
        trees.sort(key=lambda o:o["x"]**2+o["y"]**2)
        sources=[]
        for o in trees:
            if all(np.hypot(o["x"]-x,o["y"]-y)>4 for x,y,z in sources):
                sources.append([o["x"],o["y"],o["z"]+3.])
                if len(sources)==6:break
        if not sources:sources=[[-5.,3.,4.],[5.,-3.,4.]]
        for p in sources:
            if profile=="forest":
                sound=.034*band(1150,7300)*gust(2.8)*gust(15)+.009*band(240,1120)*gust(.65)
            else:
                sound=.026*band(86,320)*gust(.53)+.018*band(480,1280)*gust(1.26)
                sound+=.008*band(2520,8100)*gust(6)*gust(.67)
            yield p,sound,11. if profile=="forest" else 18.,True
        return
    if profile=="coast":
        from ..world.landform import coast
        for x in np.linspace(-15.,15.,7):
            phase=.36*x+.39*np.sin(.73*x+ground.seed)
            swell=np.clip(.44+.37*np.sin(2.73*at+phase)+.19*np.sin(4.13*at+.8+.82*x+ground.seed),0,1)
            wash=.026*band(62,470)*(.28+swell)+.019*band(880,6900)*swell**2*gust(4.)
            yield [x,float(coast(x,ground.seed))+.37,0.],wash,10.,False
        return
    river=getattr(ground,"river",None)
    for j,y in enumerate((-11.,-6.,-1.3,2.2,5.8,10.,17.)):
        side=1 if j%2 else -1
        if river is not None:
            s=river.L*(j+.5)/7
            x,y=river.at(s,side*river.radius*.48)
            z=river.level(s)
        elif profile=="stream":
            from ..world.landform import channel
            mid,width=channel(y,ground.seed)
            x,z=mid+side*width*.46,.024*y
        else:
            x=valley_axis(y)+side*(valley_width(y,side)-1.32)
            z=.009*y
        # 低い水音と石の裏で白く砕ける高域は別々にうねる。
        water=.018*band(118,620)*gust(1.45)+.011*band(630,3650)*gust(4)
        water+=.004*band(2400,8600)*gust(10)
        # 小さな気泡の減衰振動と飛沫。粒ごとに大きさ、出始め、寿命を変える。
        for i in rng.integers(0,n,size=int(91*n/SR)):
            freq=np.exp(rng.uniform(np.log(420.),np.log(5100.)))
            life=rng.uniform(.005,.024)*np.sqrt(950/freq)
            t=np.arange(min(n-i,int(5*life*SR)))/SR
            env=np.minimum(t*2400,1)*np.exp(-t/life)
            phase=2*np.pi*freq*t*(1+.049*(1-np.exp(-t/life)))
            water[i:i+len(t)]+=env*rng.uniform(.003,.046)*np.sin(phase)
        yield [x,y,z],water,8.4,False
    for side in (-1,1):
        leaves=.026*band(1550,7400)*gust(2.3)*gust(16)
        p=[side*5,-5,5]
        if river is not None:
            p=[*river.at(.57*river.L,side*(river.radius+2.)),river.level(.57*river.L)+4.]
        yield p,leaves,9.,True


def _gain(d,right,reach):
    dist=np.maximum(.1,np.linalg.norm(d,axis=1))
    pan=.86*np.sum(d*right,axis=1)/dist
    near=1/np.sqrt(1+(dist/reach)**2)
    return near[:,None]*np.sqrt(.5*(1+np.outer(pan,[-1,1])))


def riverbed(st,plan,seed,n):
    """同じシードで再現できるステレオ環境音。音楽・録音素材は使わない。"""
    ticks=np.arange(plan.F)/plan.fps
    at=np.arange(n)/SR
    eyes,right,_=map(np.stack,zip(*(listener(plan.cams,t) for t in ticks)))
    wind=np.linalg.norm(wind_at(st.spec["world"].get("wind"),ticks),axis=1)
    out=np.zeros((n,2),np.float32)
    for p,x,reach,leaf in _sources(seed,n,st.world):
        if leaf:x*=np.interp(at,ticks,np.clip(wind/5,0,1))
        gains=_gain(np.asarray(p)-eyes,right,reach)
        for c in range(2):
            out[:,c]+=x*np.interp(at,ticks,gains[:,c])
    # 録り始め・終端のクリックを抑える。
    out*=np.clip(np.minimum(at,at[-1]-at)/.045,0,1)[:,None]
    return out


class RiverLoop:
    """再生中は音源ごとに異なる周期で読み、聴取位置と風の変化を滑らかにつなぐ。"""
    def __init__(self,seed,world=None):
        self.waves=[]
        pos,reach,leaves=[],[],[]
        fade=SR//3
        a=np.linspace(0,np.pi*.5,fade)
        for j,(p,x,r,leaf) in enumerate(_sources(seed,8*SR+fade,world)):
            length=8*SR-9467*j
            x[:fade]=np.cos(a)*x[length:length+fade]+np.sin(a)*x[:fade]
            self.waves.append(x[:length].astype(np.float32))
            pos.append(p)
            reach.append(r)
            leaves.append(leaf)
        self.pos,self.reach,self.leaves=map(np.asarray,(pos,reach,leaves))
        self.reset()

    def reset(self):
        self.last=np.zeros((len(self.waves),2),np.float32)

    def pull(self,start,n,eye,right,wind,flow):
        gains=_gain(self.pos-eye,right,self.reach)
        gains*=np.where(self.leaves,min(1.,wind/5),.81+.38*flow)[:,None]
        delta=((gains-self.last)*(1-np.exp(-n/(SR*.028)))).astype(np.float32)
        x=np.empty((len(self.waves),n),np.float32)
        for row,wave in zip(x,self.waves):
            i=start%len(wave)
            if i+n<=len(wave):row[:]=wave[i:i+n]
            else:row[:]=np.take(wave,np.arange(i,i+n),mode="wrap")
        y=x.T@self.last+(x.T@delta)*(np.arange(1,n+1,dtype=np.float32)/n)[:,None]
        self.last+=delta
        return y
