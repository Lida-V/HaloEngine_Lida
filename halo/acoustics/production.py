"""作品で使う音響設定と発音ごとの音色調整。"""
import numpy as np
from scipy.signal import lfilter
from . import fields,num,vector,BUSES
from ..sound import SR


def validate(cfg):
    for e in [cfg,*cfg["events"]]:
        for k,values in (("fabric",("fabric","leather","chain","armor")),("footwear",("bare","shoe","boot","heel")),("gait",("walk","run","sneak"))):
            if k in e and e[k] not in values: raise ValueError(k+" の種類を確認してください")
    for bus,p in cfg.get("processors",{}).items():
        if bus not in BUSES: raise ValueError("processors の系統名が不正です")
        fields(p,("low_db","high_db","threshold","ratio","limit"),bus)
        for k,lo,hi in (("low_db",-18,18),("high_db",-18,18),("threshold",.001,1),("ratio",1,20),("limit",.01,1)):
            if k in p: num(p[k],k,lo,hi)
    for e in cfg["events"]:
        for k,a,b in (("range",.01,10000),("directivity",0,1),("duration",.001,180),("in",0,180),("blend",0,1)):
            if k in e: num(e[k],k,a,b)
        if "facing" in e and not any(vector(e["facing"],"facing")): raise ValueError("音源の方向が不正です")
        if "blend" in e and ("clip" not in e or e["kind"]=="clip"):
            raise ValueError("混合には物理音と登録済みのclipが必要です")


def process(x,p):
    if not p: return x
    y=x.astype(np.float64)
    for key,hz in (("low_db",240),("high_db",3800)):
        if not p.get(key): continue
        a=np.exp(-2*np.pi*hz/SR)
        low=lfilter([1-a],[1,-a],y)
        y+=(low if key=="low_db" else y-low)*(10**(p[key]/20)-1)
    if p.get("ratio",1)>1:
        threshold=p.get("threshold",.25)
        # 5 msの実効値に応じて圧縮する。オフラインと操作で同じ単発音を使用。
        frame=SR//200
        blocks=np.pad(y,(0,-len(y)%frame)).reshape(-1,frame)
        rms=np.sqrt((blocks**2).mean(axis=1))
        gain=np.maximum(1.,rms/threshold)**(1/p["ratio"]-1)
        y*=np.interp(np.arange(len(y)),(np.arange(len(gain))+.5)*frame,gain)
    if "limit" in p: y=np.clip(y,-p["limit"],p["limit"])
    return y.astype(np.float32)


def directed(event,delta):
    distance=np.linalg.norm(delta)
    gain=1.
    if "range" in event: gain=max(0.,1.-(distance/event["range"])**2)
    if event.get("directivity") and distance:
        axis=np.array(event.get("facing",[0,1,0]),float)
        cosine=float(delta@axis)/(distance*np.linalg.norm(axis))
        gain*=1-event["directivity"]*(1+np.clip(cosine,-1,1))*.5
    return gain


def event_sound(synth,e,x):
    from .scene import group
    start=round(e.get("in",0)*SR)
    if start>=len(x): raise ValueError("音の開始位置が音源の長さを超えています")
    end=start+round(e["duration"]*SR) if "duration" in e else len(x)
    if start or end<len(x):
        x=x[start:end].copy()
        n=min(96,len(x)//2)
        if n and start: x[:n]*=np.linspace(0,1,n)
        if n: x[-n:]*=np.linspace(1,0,n)
    return process(x,synth.cfg.get("processors",{}).get(group(e)))


def automatic(spec):
    world=spec.get("world",{})
    surfaces=world.get("surfaces",{})
    cfg=dict(actor=bool(spec.get("character")),environment=bool(world),space=dict(tracking=True),
             events=[],resonators={},mix={})
    if surfaces.get("rain") or surfaces.get("fluid"):
        cfg.update(water_detail=8,bubble_energy=.15)
    if spec.get("character"): cfg["gear"]=.25
    if spec.get("vfx"): cfg["vfx_audio"]=True
    if surfaces.get("fluid"): cfg["flow_accent"]=.5
    return cfg


def cues(spec):
    for entry in spec.get("vfx",[]):
        if not isinstance(entry,dict): continue
        at=entry.get("at",[0,0,0])
        t=entry.get("t",0)
        if "demolition" in entry:
            from ..vfx.fracture import HIT
            for h in entry["demolition"].get("hits",[HIT]):
                hit=HIT|h
                gain=min(1.,np.sqrt(hit["impulse"]/800.))
                if gain:
                    yield dict(kind="blast",t=t+hit["t"],pos=hit["at"],gain=float(gain))
                    yield dict(kind="debris",t=t+hit["t"]+.045,pos=hit["at"],gain=float(gain*.8))
            continue
        if entry.get("crater"):
            yield dict(kind="blast",t=t+entry["crater"].get("delay",0),pos=at,gain=.65)
        elif entry.get("source") in ("impact","explosion","burst"):
            yield dict(kind="blast",t=t,pos=at,gain=.5)


def footsteps(x,e,cfg):
    shoe=e.get("footwear",cfg.get("footwear","shoe"))
    gait=e.get("gait",cfg.get("gait","walk"))
    rate={"walk":1.,"sneak":.81,"run":1.18}[gait]
    volume={"walk":1.,"sneak":.45,"run":1.2}[gait]
    tone={"bare":-12,"shoe":0,"boot":-4,"heel":6}[shoe]
    y=process(x,dict(high_db=tone,low_db=4 if shoe=="boot" else 0))
    if shoe=="heel":
        n=min(len(y),1000)
        t=np.arange(n)/SR
        y[:n]+=.18*np.sin(2*np.pi*t*1850)*np.exp(-t/.004)
    return np.interp(np.arange(0,len(y),rate),np.arange(len(y)),y).astype(np.float32)*volume
