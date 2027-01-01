"""LT12・13 表示変換前の線形色と、演出前の輝度を別々に保存する。"""
from pathlib import Path
from functools import lru_cache
import math
import json
import sys
import numpy as np
from ..core.geom import ROOT,ptr

@lru_cache(maxsize=1)
def tools():
    sys.path.insert(0,str(ROOT/'work/lighting/python'))
    try:
        import OpenEXR
        import PyOpenColorIO as ocio
        return OpenEXR,ocio
    except ImportError as e:
        raise RuntimeError("制作環境が必要です。python engine/setup_lighting.py") from e
    finally:
        sys.path.pop(0)

def expose(meter,cfg,previous,dt):
    ev=cfg.get("ev",0.)
    if not cfg.get("auto",False): return ev
    h,w=meter.shape
    radius=cfg.get("window",.65)
    y,x=max(1,round(h*.5*radius)),max(1,round(w*.5*radius))
    m=meter[max(0,h//2-y):h//2+y,max(0,w//2-x):w//2+x]
    avg=np.log2(np.maximum(m,.0001)).mean(dtype=np.float64)
    target=float(np.clip(math.log2(.18)-avg+ev,cfg.get("min_ev",-4),cfg.get("max_ev",4)))
    if previous is None: return target
    tau=cfg.get("bright",.24) if target<previous else cfg.get("dark",.6)
    return target+(previous-target)*math.exp(-dt/tau)

@lru_cache(maxsize=8)
def processor(name,path,stamp):
    _,ocio=tools()
    config=ocio.Config.CreateFromBuiltinConfig("ocio://default")
    if name=="aces":
        transform=ocio.DisplayViewTransform(src="Linear Rec.709 (sRGB)",display="sRGB - Display",
                                             view="ACES 2.0 - SDR 100 nits (Rec.709)")
    else:
        transform=ocio.FileTransform(src=path)
    return config.getProcessor(transform).getDefaultCPUProcessor()

def display(linear,cfg,ev,folder):
    rgb=np.ascontiguousarray(linear*(2.**ev),np.float32)
    if cfg.get('view','srgb')=='aces':
        processor('aces','',0).applyRGB(rgb)
    else:
        rgb=np.maximum(0,rgb)
        rgb=np.where(rgb<=.0031308,rgb*12.92,1.055*rgb**(1/2.4)-.055)
    if cfg.get("lut"):
        lut=(Path(folder)/cfg["lut"]).resolve()
        if not lut.is_relative_to(Path(folder).resolve()) or lut.suffix.lower()!='.cube':
            raise ValueError("LUTは作品内の .cube ファイルで指定してください")
        processor('lut',str(lut),lut.stat().st_mtime_ns).applyRGB(rgb)
    if not np.isfinite(rgb).all(): raise ValueError("表示変換で有限でない値が出ました")
    return np.rint(np.clip(rgb,0,1)*255).astype('uint8')

def read(renderer,size):
    w,h=size
    frame=np.empty((h,w,4),np.float16)
    renderer._bind()
    if not renderer.d.hr_read_linear(w,h,ptr(frame)):
        raise RuntimeError('出力サイズと線形色のサイズを確認してください')
    if not np.isfinite(frame).all():
        raise ValueError("線形色が半精度の範囲外です")
    return frame.astype(np.float32)

def write(base,frame,cfg,ev,folder):
    from PIL import Image
    exr,_=tools()
    linear=np.ascontiguousarray(frame[:,:,:3])
    luma=np.ascontiguousarray(frame[:,:,3])
    rgb=display(linear,cfg,ev,folder)
    exr.File({"exposureEV":float(ev),"haloColor":"Linear Rec.709 (sRGB)"},
             {"RGB":linear,"meter":luma}).write(str(base.with_suffix('.exr')))
    Image.fromarray(rgb).save(base.with_suffix('.png'))

def output(folder,spec,a):
    from ..stage import Stage
    out=Path(a.exr)
    if out.exists(): raise ValueError("出力先は新しいフォルダを指定してください")
    tools()
    st=Stage(spec,folder)
    if a.sequence:
        m=spec.get('movie')
        if not m: raise ValueError("movie がありません")
        plan=st.plan(m["shots"],m["fps"],tuple(m["size"]))
        if not 0<=a.start<plan.F: raise ValueError("開始コマが範囲外です")
        steps=range(next(c.start for c in plan.cams if c.start<=a.start<c.start+c.n),plan.F)
    else:
        shot=next((x for x in spec["stills"] if not a.cut or x["name"]==a.cut),None)
        if shot is None: raise ValueError("該当する静止画がありません")
        steps=[0]
    renderer=st.R
    renderer._bind()
    if not hasattr(renderer.d,'hr_capture_linear') or not renderer.d.hr_capture_linear(1):
        raise RuntimeError("線形出力用にengine/build.cmdを実行してください")
    prev=None
    manifest=[]
    try:
        out.mkdir(parents=True)
        for i in steps:
            if a.sequence:
                c=next(c for c in plan.cams if c.start<=i<c.start+c.n)
                if i==c.start: prev=None
                shot=plan.shots[plan.cams.index(c)]
                size=plan.size
                st.draw(plan,i)
            else:
                st.still(shot)
                size=shot.get('size',(1280,720))
            cfg=(st.lighting or {}).get('grade',{})|(st.lighting or {}).get('cuts',{}).get(shot['name'],{}).get('grade',{})
            data=read(renderer,size)
            prev=expose(data[:,:,3],cfg,prev,1./plan.fps if a.sequence else 0)
            if a.sequence and i<a.start: continue
            write(out/f"{i:06d}",data,cfg,prev,folder)
            manifest.append(dict(frame=i,cut=shot['name'],ev=prev,grade=cfg))
    finally:
        renderer.d.hr_capture_linear(0)
    (out/'frames.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),'utf8')
    return dict(frames=len(manifest),folder=str(out),scope="linear RGB + meter, PNG",quality="未確認")
