"""打撃用の形状・支持・実測校正。既存の材質とは別の名前で登録する。"""
import numpy as np
from scipy.signal import lfilter
from ..sound import SR
from . import fields,num

SHAPES=("rod","plate","pipe","vessel","assembly")
SUPPORT={"free":1.,"hand":.32,"fixed":.55,"floor":.45}


def register(cfg,mats):
    models=cfg.setdefault("resonators",{})
    if not isinstance(models,dict): raise ValueError("resonators は名前と設計の辞書")
    for name,r in models.items():
        if not name or name in mats: raise ValueError("共鳴体の名前が重複しています")
        fields(r,("base","shape","support","hardness","contact_ms","elastic","measured","couple","transfer","blend"),name)
        base=r.setdefault("base","metal")
        if base not in mats or base in models: raise ValueError("基準材質が不明です")
        if r.setdefault("shape","rod") not in SHAPES or r.setdefault("support","free") not in SUPPORT:
            raise ValueError("共鳴体の形状または支持条件が不正です")
        for k in ("elastic","measured"):
            if k in r and r[k] not in cfg[k]: raise ValueError(k+" の登録名が不明です")
        for k,v in (("hardness",.65),("transfer",.25),("blend",.5)):
            num(r.setdefault(k,v),k,0,1)
        num(r.setdefault("contact_ms",.4),"contact_ms",.01,50)
        mats[name]=mats[base]
    for r in models.values():
        if "couple" in r and r["couple"] not in models: raise ValueError("振動伝達先が未登録です")


def modes(shape,local,size,axis):
    # 局所座標は中心原点。長軸X、板はXY。形状別の相対固有振動数と点加振の近似。
    x,y,z=np.clip(np.asarray(local)/size+.5,0,1)*np.pi
    n=np.arange(1,10)
    u=np.array(axis,float)
    u/=np.linalg.norm(u)
    if shape=="plate":
        i=(n-1)//3+1
        j=(n-1)%3+1
        return (i*i+1.35*j*j)/2.35,np.cos(i*x)*np.cos(j*y)*(.25+.75*abs(u[2]))
    if shape=="pipe":
        return n,np.cos(n*x)*(.45+.55*abs(u[0]))
    if shape=="vessel":
        return np.sqrt(n*(n+1)/2),np.cos((n-1)*z)*np.cos(n*y)
    if shape=="assembly":
        return np.where(n%2,n*.82+.18,(n-1)*.82+.27),np.where(n%2,np.cos(n*x),np.cos(n*y))
    return ((n+.5)/1.5)**2,np.cos((n+.5)*x+np.pi/4)*(.3+.7*np.linalg.norm(u[1:]))


def strike(synth,event,name,size,seed,secondary=False,transfer=True):
    cfg=synth.cfg
    r=cfg["resonators"][name]
    prefix="other_" if secondary else ""
    local=event.get(prefix+"local",[0,0,0])
    axis=event.get(prefix+"axis",[0,0,1])
    base,decay,_=cfg["materials"][r["base"]]
    if "elastic" in r:
        from .elastic import excitation
        _,freq,w=excitation(cfg["elastic"][r["elastic"]],np.asarray(local),np.asarray(axis))
        decay=cfg["elastic"][r["elastic"]]["decay"]
    else:
        ratios,w=modes(r["shape"],local,size,axis)
        freq=ratios*base*.2/size
        w=w/np.sqrt(ratios)
    tau=decay*np.sqrt(freq[0]/freq)
    profile=cfg["measured"].get(r.get("measured"))
    if profile:
        # 対応する近いモードだけを一度ずつ校正。節に当たるモードは励起しない。
        measured=np.array(profile["modes"],float)
        observed=measured[:,0]*profile["size"]/size
        used=set()
        b=r["blend"]
        for i,f in enumerate(freq):
            j=int(np.argmin(abs(np.log(observed/f))))
            if j in used or abs(np.log(observed[j]/f))>.23: continue
            used.add(j)
            freq[i]=(1-b)*f+b*observed[j]
            tau[i]=(1-b)*tau[i]+b*measured[j,1]*size/profile["size"]
            w[i]*=1-b+b*measured[j,2]/max(1.e-8,measured[:,2].max())
    speed=event.get("speed",1.)
    hardness=event.get("hardness",r["hardness"])
    duration=event.get("contact_ms",r["contact_ms"])*.001
    cutoff=np.clip((.2+1.8*hardness)*(.5+speed**.35)/duration,80,20000)
    tau*=SUPPORT[event.get("support",r["support"])]
    t=np.arange(max(24,round(SR*min(3.,6*tau.max()))))/SR
    x=np.zeros(len(t))
    for f,d,a in zip(freq,tau,w):
        if 20<=f<.44*SR:
            x+=a*np.sin(2*np.pi*f*t)*np.exp(-t/d)/np.sqrt(1+(f/cutoff)**4)
    x*=.21*min(1.6,speed**.35)
    x[-24:]*=np.linspace(1,0,24)
    if transfer and r.get("couple") and r["transfer"]:
        from .synth import add
        # 伝達は一段だけ。接触面の高域損失を一次フィルターで近似。
        y=strike(synth,event,r["couple"],size,seed,secondary,False)
        x=add(x*(1-.3*r["transfer"]),lfilter([.18],[1,-.82],y)*r["transfer"])
    return x.astype(np.float32)


def clusters(x,starts,seconds):
    from .compare import measure
    rows=sorted((measure(x,t,seconds)["peaks_hz"][0],t) for t in starts)
    groups=[]
    for f,t in rows:
        if not groups or f>groups[-1]["min_hz"]*2**(1/6):
            groups.append(dict(min_hz=f,hits=[]))
        groups[-1]["hits"].append(t)
        groups[-1]["max_hz"]=f
    for g in groups: g["hits"].sort()
    return groups
