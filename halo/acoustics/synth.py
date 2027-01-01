"""減衰振動と接触雑音。寸法と両方の材質で鳴り方を変える近似。"""
from functools import lru_cache
import numpy as np
from scipy.signal import sosfilt, butter
from ..sound import SR, cloth, step, read
from . import KINDS, GAME


@lru_cache(maxsize=1)
def cuda():
    try: import torch
    except ImportError as exc: raise RuntimeError("sound.device=cuda には CUDA 版 torch が必要です") from exc
    if not torch.cuda.is_available(): raise RuntimeError("CUDAを利用できません。device=cpu を指定してください")
    return torch


def modes(mat,size):
    base,decay,_=mat
    factor=np.clip(size/.2,.1,12)
    for i,ratio in enumerate((1,1.62,2.71,3.86,5.32,7.29,9.6,12.8)):
        hz=base*ratio/factor
        if hz<SR*.43: yield hz,decay*factor**.4/(1+.32*i),1/(1+.75*i)


def resonance(mat,size,device="cpu"):
    params=np.array(list(modes(mat,size)))
    if not len(params): return np.zeros(1,np.float32)
    n=int(min(4.,params[0,1]*6)*SR)
    if device=="cuda":
        torch=cuda()
        p=torch.as_tensor(params,dtype=torch.float64,device="cuda")
        t=torch.arange(n,dtype=torch.float64,device="cuda")/SR
        f,d,a=p.T[:,:,None]
        return (a*torch.sin((2*np.pi*f)*t)*torch.exp(-t/d)).sum(0).float().cpu().numpy()
    x=np.zeros(n)
    t=np.arange(n)/SR
    for f,d,a in params: x+=a*np.sin((2*np.pi*f)*t)*np.exp(-t/d)
    return x.astype(np.float32)


def noise(rng,seconds,lo,hi):
    x=rng.standard_normal(round(SR*seconds))
    y=sosfilt(butter(2,[lo,hi],fs=SR,btype="band",output="sos"),x)
    return y/max(1.e-8,np.std(y))


def add(x,y):
    out=np.zeros(max(len(x),len(y)),np.float32)
    out[:len(x)]+=x
    out[:len(y)]+=y
    return out


class Synth:
    def __init__(self,cfg,folder,bank=None,live=False):
        self.cfg=cfg
        self.bank=bank
        self.samples={}
        self.device="cpu" if live else cfg["device"]
        from .elastic import model
        self.models={key:model(m)[-1] for key,m in cfg["elastic"].items()}
        from .measured import Measured
        self.measured=Measured(cfg["measured"],cfg["seed"],live)
        if self.device=="cuda": cuda()
        for name,c in cfg["clips"].items():
            if name.startswith("#vfx"): continue
            if c.get("candidate") and not (folder/"sounds"/"cues"/(name+".wav")).is_file(): continue
            x=read(folder/"sounds"/"cues"/(name+".wav"))[round(c["trim"]*SR):]
            if not len(x) or len(x)>SR*180 or not np.isfinite(x).all():
                raise ValueError(f"sound.clips.{name}: 波形・長さ・trim を確認してください")
            self.samples[name]=x*c["gain"]
        if cfg.get("vfx_audio"):
            from ..vfx.sound import attach
            attach(cfg,folder,self.samples)
        self.ring=lru_cache(maxsize=48)(resonance)

    def source(self,e,seed):
        k=e["kind"]
        rng=np.random.default_rng(seed)
        if k=="blast":
            t=np.arange(SR)/SR
            return (.21*noise(rng,1.,30,230)*np.exp(-t/.24)+.25*noise(rng,1.,150,7500)*np.exp(-t/.041))
        if k=="debris":
            x=np.zeros(SR)
            for offset in sorted(rng.integers(0,SR*3//4,18)):
                t=np.arange(SR//10)/SR
                x[offset:offset+len(t)]+=.18*noise(rng,.1,170,rng.uniform(2300,9500))*np.exp(-t/.015-2*offset/SR)
            return x
        fabric=e.get("fabric",self.cfg.get("fabric"))
        if k in ("gear","cloth") and fabric:
            rate=np.clip(e.get("speed",1.),.1,3.)
            high={"fabric":4900,"leather":2100,"chain":9600,"armor":7200}[fabric]
            x=noise(rng,.15,180,min(16000,high*rate**.3))
            t=np.arange(len(x))/SR
            if fabric in ("chain","armor"):
                f=3200 if fabric=="chain" else 940
                for onset in ([0,.023,.058] if fabric=="chain" else [0]):
                    dt=np.maximum(0,t-onset)
                    x+=1.8*np.sin(2*np.pi*f*dt)*np.exp(-dt/.045)
                return .08*x*np.exp(-t/.065)
            return .09*x*np.hanning(len(x))*(1+.28*np.sin(2*np.pi*rate*54*t))
        if k in GAME:
            sounds=self.bank.set[k]
            return sounds[seed%len(sounds)]
        if k in ("step","land","cloth"):
            name=k if k=="cloth" else k+"_"+e.get("ground","stone")
            if self.bank and (name in self.bank.own or k!="cloth" and getattr(self.bank,"worn",False)):
                take=self.bank.set[name]
                return take[seed%len(take)]
            if "worn" in e: return self.worn[e["worn"]]      # 服の動きから計算した音（halo/sfx/garment.py）
            if k=="cloth" and "strain_rate" in e:
                hi=min(9200,2000+2200*e["speed"]+380*e["strain_rate"])
                r=noise(rng,.139,420,hi)
                return .077*r*np.hanning(len(r))
            if "foot" in e:                 # 靴の形と足の動きから、その1歩を計算する
                from ..sfx import make
                return make(e["foot"]).x.mean(1)
            return cloth(seed) if k=="cloth" else step(e.get("ground","stone"),seed,k=="land")
        mat=self.cfg["materials"][e.get("material","metal")]
        size=round(e.get("size",.2),4)
        if k in ("hit","gear"):
            if k=="gear": size=.045
            name=e.get("material","metal")
            elastic=self.cfg["elastic"].get(name)
            resonators=self.cfg.get("resonators",{})
            if name in resonators:
                from .resonator import strike
                x=strike(self,e,name,size,seed)
            elif name in self.measured.profiles:
                if k=="hit" and "size" not in e: size=self.measured.profiles[name]["size"]
                x=self.measured.strike(name,size,seed)
            elif elastic:
                from .elastic import strike
                x=strike(elastic,e.get("local",[0,0,0]),e.get("axis",[0,0,1]))
            else:
                x=self.ring(mat,size,self.device)*.18
            if "other" in e:
                other=self.cfg["elastic"].get(e["other"])
                if e["other"] in resonators:
                    from .resonator import strike
                    x=add(x,strike(self,e,e["other"],e["other_size"],seed+1,True))
                elif e["other"] in self.measured.profiles:
                    x=add(x,self.measured.strike(e["other"],e["other_size"],seed+1))
                elif other:
                    from .elastic import strike
                    x=add(x,strike(other,e["other_local"],e["other_axis"]))
                else:
                    x=add(x,self.ring(self.cfg["materials"][e["other"]],round(e["other_size"],4),self.device)*.09)
            if name in self.measured.profiles or name in resonators: return x
            # 短い打撃音は高域成分を足す。振動の大きさは後で力積に合わせる。
            tap=noise(rng,.03,130,mat[2])
            return add(x,.105*tap*np.exp(-np.arange(len(tap))/(SR*.003)))
        if k=="splash":
            x=noise(rng,.32,350,8200)
            return .085*x*np.exp(-np.arange(len(x))/(SR*.078))
        if k=="clip": return np.zeros(1,np.float32)
        x=noise(rng,.093,70,mat[2] if k=="slide" else min(mat[2],900))
        t=np.arange(len(x))/SR
        return .115*x*np.hanning(len(x))*(.72+.28*np.sin(2*np.pi*t*(81 if k=="slide" else 29)))

    def shared_clip(self,e):
        # 読み込み時に音量を適用済みの単独クリップは、位相だけ声ごとに持つ。
        if (e["kind"]=="clip" and e.get("gain",1.)==1. and "duration" not in e and "in" not in e
                and not self.cfg.get("processors",{}).get("effects")):
            return self.samples[e["clip"]]

    def render(self,e):
        shared=self.shared_clip(e)
        if shared is not None: return shared
        if e["kind"] in ("drop","bubble"):
            from .water import sound
            return sound(e,self.cfg["seed"]+round(e["t"]*SR))*e["gain"]
        seed=self.cfg["seed"]+round(e["t"]*SR)+KINDS.index(e["kind"])
        names=[n for n,v in self.cfg["clips"].items() if v.get("on")==e["kind"] or n==e.get("clip")]
        replace="blend" not in e and any(self.cfg["clips"][n]["mode"]=="replace" for n in names)
        x=np.zeros(1,np.float32) if replace else self.source(e,seed)
        if not replace and e["kind"] in ("step","land") and any(k in e or k in self.cfg for k in ("footwear","gait")):
            from .production import footsteps
            x=footsteps(x,e,self.cfg)
        if "blend" in e: x=x*(1-e["blend"])
        for n in names:
            x=add(x,self.samples[n]*(e.get("blend",1.) if n==e.get("clip") else 1.))
        x=np.asarray(x,np.float32)*e.get("gain",1.)
        if "duration" in e or "in" in e or self.cfg.get("processors"):
            from .production import event_sound
            x=event_sound(self,e,x)
        return x
