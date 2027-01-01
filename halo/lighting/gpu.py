"""b5 の先頭32行は演出、後半は描画順の局所光。"""

from functools import lru_cache
import math
import re
import numpy as np
from . import ROLES, SIDES
from ..core.geom import ROOT,lin,ptr,unit
from ..core.gpu import lack,wanted

@lru_cache(maxsize=1)
def tables():
    path=ROOT/"work/lighting/ltc_code/ltc.js"
    if not path.exists():
        raise RuntimeError("面光源用の表がありません。python engine/setup_lighting.py")
    rows=re.findall(r'\[([^\]]+)\]',path.read_text("utf8"))
    lut=np.stack([np.fromstring(x.rstrip(', \r\n'),dtype=np.float32,sep=',').reshape(64,64,4) for x in rows])
    if lut.shape!=(2,64,64,4) or not np.isfinite(lut).all():
        raise ValueError("LTC参照表の形状または値が不正です")
    return np.ascontiguousarray(lut)

def settings(data,lights,mode,persp):
    a=np.zeros((2048,4),np.float32)
    b=data['bloom']
    rim=data['rim'] if mode==0 and persp else {}
    if data.get("ssr") and mode==1 and persp:
        a[12,2:]=[data["ssr"].get("distance",25),data["ssr"].get("thickness",.035)]
    a[12,1]=data["shadows"].get("ao")=="xegtao"
    a[0]=[bool(rim),bool(b),b.get("source")=="emission",data["shadows"].get("softness",1.)]
    a[1]=[b.get("threshold",.8),b.get("knee",.45),b.get("radius",1),0]
    if data.get("plane") and mode==1 and persp:
        plane=data["plane"]
        n=unit(np.asarray(plane["normal"],float))
        a[13,1:]=n
        a[1,3]=-np.dot(n,plane["point"])
    for i,k in enumerate(SIDES):
        if k in rim:
            v=rim[k]
            a[2+i]=[*lin(v.get('color','#ffffff')),v.get('intensity',1.)]
            a[6+i]=[v.get('width',3),v.get('depth',.04),v.get('softness',.5),v.get('shadow',0)]
    for i,k in enumerate(ROLES):
        v=rim.get(k,{})
        a[10,i]=v.get('gain',1.)
        a[11,i]=v.get('width',1.)
    for i,l in enumerate(lights):
        if len(l)==6: continue
        x=l[6]
        j=32+4*i
        a[j,0]=dict(point=1,spot=2,area=3)[x['type']]
        a[j,1]=dict(all=0,actor=1,world=2)[x['target']]
        if 'aim' not in x: continue
        d=unit(np.subtract(x['aim'],l[:3]))
        a[j+1,:3]=d
        if x['type']=='spot':
            a[j,2:]=np.cos(np.radians([x['inner'],x['outer']]))
        else:
            a[12,0]=1
            u=unit(np.cross(d,[0,0,1] if abs(d[2])<.999 else [0,1,0]))
            v=np.cross(d,u)
            phi=math.radians(x['roll'])
            u=u*math.cos(phi)+v*math.sin(phi)
            a[j+2,:3]=u*x['size'][0]*.5
            a[j+3,:3]=np.cross(d,u)*x['size'][1]*.5
    return a

def optics(a,data,view,proj):
    fog=data["fog"]
    if fog:
        # 光源方向の未使用成分4個。光源の並びが変わっても同じ位置を読む。
        if "center" in fog: a[33:46:4,3]=[*fog["center"],fog["radius"]]
        a[14]=[fog.get("density",.02),fog.get("distance",24),fog.get("steps",16),fog.get("sun",.5)]
        a[15]=[*lin(fog.get("color","#bbd3ee")),fog.get("local",1)]
    rows={l["values"]["id"]:l for l in data["lights"]}
    for name,f in data["flares"].items():
        v=rows[name]["values"]
        if v["intensity"]<=0: continue
        if name=="sun":
            y,p=math.radians(v["yaw"]),math.radians(v["pitch"])
            cam=view[:3,:3]@np.array([math.sin(y)*math.cos(p),-math.cos(y)*math.cos(p),math.sin(p)])
            depth=1400
        else:
            cam=(view@np.r_[v["position"],1])[:3]
            depth=-cam[2]-f.get("bias",.05)
        if cam[2]>=-.001 or depth<=0: continue
        clip=proj@np.r_[cam,1.]
        uv=clip[:2]/clip[3]*[.5,-.5]+.5
        if (uv<0).any() or (uv>=1).any(): continue
        j=16+int(a[13,0])*4
        a[13,0]+=1
        a[j]=[*uv,depth,f.get("radius",3)]
        a[j+1]=[*lin(f.get("color",rows[name]["rgb"])),f.get("intensity",1)*v["intensity"]]
        a[j+2]=[f.get("halo",.35),f.get("ghosts",3),f.get("streak",0),f.get("length",.22)]
        # 絞りの奇数枚は向かい合う辺がないため光条は倍。個別指定は本数。
        aperture=data.get("bokeh") or {}
        blades=aperture.get("blades",6 if aperture else 8)
        rays=blades*(1+blades%2)
        a[j+3]=[f.get("star",0),f.get("blades",rays),math.radians(f.get("angle",aperture.get("angle",0))),f.get("reach",.07)]

def bind(r,look,mode,persp,view,proj):
    data=look.get('_lighting') if mode<2 else None
    if data is None and not getattr(r,'_lt_active',False): return
    if not hasattr(r.d,"hr_lighting2"):
        raise RuntimeError(lack("追加の照明（lighting.json）", "照明に対応したDLLが必要です。engine/build.cmd"))
    a=settings(data,r._lt_lights,mode,persp) if data else None
    if data and persp:
        optics(a,data,view,proj)
        from . import advanced
        advanced.bind(r,a,data,view,proj,mode)
        if a[12,1] and not hasattr(r.d,"hr_ao_shader"): raise RuntimeError(lack("XeGTAO（shadows.ao）", "XeGTAOに対応したDLLが必要です。engine/build.cmd"))
        if a[12,1] and not getattr(r,"_ao_shader",False):
            path=ROOT/"work/lighting/XeGTAO"/("ao.spv" if wanted() else "ao.cso")
            if not path.exists(): raise RuntimeError("XeGTAO未導入。"+("Windowsの制作機で python engine/build_gpu.py ao" if wanted() else "python engine/setup_lighting.py"))
            blob=path.read_bytes()
            if not r.d.hr_ao_shader(blob,len(blob)): raise RuntimeError(r._err())
            r._ao_shader=True
    lut=tables() if data and a[12,0] else None
    if not r.d.hr_lighting2(ptr(a) if data else None,ptr(lut) if lut is not None else None):
        raise RuntimeError(r._err())
    r._lt_active=data is not None
    if data:
        # 反射用の再撮影はGPUに送った灯りで判定する。配列の文字列化は遅く、表示精度にも依存する。
        return probe_key(r._lamp_buffer,a)

def probe_key(lamps,a):
    return lamps["p"].tobytes(),lamps["c"].tobytes(),a[32:32+4*len(lamps)].tobytes()
