"""LT21 固定枠とコマ別の枠で照明を測る。入力は表示変換後のPNG。"""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from . import fields,check,fail,number

LIMITS=dict(face=.24,eye=.82,white=.03,black=.08,separation=.08,outline=.075,flicker=.14)

def measure(files,design):
    fields(design,("boxes","frames","limits","cuts"),"audit")
    limits=design.get("limits",{})
    check(limits,{k:(0,1) for k in LIMITS},"audit.limits")
    limits=LIMITS|limits
    names=("face","eye","background","outline")
    fields(design.get("boxes",{}),names,"audit.boxes")
    frames=design.get("frames",{})
    if not isinstance(frames,dict):fail("audit.frames","コマ番号ごとの領域を指定してください")
    for key,boxes in frames.items():
        if not key.isascii() or not key.isdecimal() or key!=str(int(key)):
            fail("audit.frames","コマ番号は0始まりの整数です")
        fields(boxes,names,"audit.frames."+key)
    cuts=design.get("cuts",[])
    if not isinstance(cuts,list) or any(type(i) is not int or i<0 for i in cuts):
        fail("audit.cuts","カットの先頭コマを整数の配列で指定してください")
    results=[]
    previous=None
    last=None
    missing=[]
    def region(img,rect):
        if rect is None:return None
        if not isinstance(rect,list) or len(rect)!=4 or any(not number(x,0,1) for x in rect):
            fail("audit.boxes","左・上・右・下を0〜1で指定してください")
        h,w=img.shape
        l,t,r,b=np.rint(np.array(rect)*[w,h,w,h]).astype(int)
        if r-l<2 or b-t<2:return None
        return img[t:b,l:r]
    for index,f in enumerate(files):
        path=Path(f)
        stem=path.stem.removesuffix("_clean")
        frame=int(stem) if stem.isdecimal() else index
        if last is not None and frame<=last: fail("audit","コマ番号は単調増加が必要です")
        if last is not None and frame!=last+1: missing.append([last+1,frame-1])
        cut=frame in cuts
        with Image.open(path) as im: lum=np.asarray(im.convert("RGB"),float)@np.array([.2126,.7152,.0722])/255
        boxes=design.get("boxes",{})|frames.get(str(frame),{})
        face,eye,bg,line=(region(lum,boxes.get(k)) for k in names)
        mean=float(face.mean()) if face is not None else None
        jump=None
        if previous is not None and mean is not None and not cut and last+1==frame: jump=abs(previous-mean)
        values=dict(face=mean,eye=None if eye is None else float(eye.max()),
                    white=float((lum>=.99).mean()),black=float((lum<=.01).mean()),
                    separation=None if bg is None or mean is None else abs(mean-float(bg.mean())),
                    outline=None if line is None else float(max(np.max(np.abs(np.diff(line,axis=1))),np.max(np.abs(np.diff(line,axis=0))))),
                    flicker=jump)
        issues=[]; unknown=[]
        for k,v in values.items():
            if v is None:
                if k!="flicker" or (last is not None and not cut): unknown.append(k)
            elif (v>limits[k] if k in ("white","black","flicker") else v<limits[k]): issues.append(k)
        results.append(dict(frame=frame,file=path.name,boxes=boxes,values=values,issues=issues,unmeasured=unknown))
        last,previous=frame,mean
    if not results:fail("audit","PNGがありません")
    if not any(r["values"]["flicker"] is not None for r in results): results[0]["unmeasured"].append("flicker")
    checked=not missing and all(not r["unmeasured"] for r in results)
    return dict(checked=checked,clear=checked and not any(r["issues"] for r in results),
                scope="表示RGBの領域検査",quality="未確認",limits=limits,missing=missing,
                flagged=[r["frame"] for r in results if r["issues"]],frames=results)

def audit(folder,regions,output):
    design=json.loads(Path(regions).read_text("utf-8-sig"))
    fields(design,("boxes","frames","limits","cuts","variant"),"audit")
    variant=design.pop("variant","raw")
    if variant not in ("raw","clean"):fail("audit.variant","raw または clean を指定してください")
    files=[p for p in Path(folder).glob("*.png") if p.stem.endswith("_clean")==(variant=="clean")]
    def order(p):
        stem=p.stem.removesuffix("_clean")
        return (not stem.isdecimal(),int(stem) if stem.isdecimal() else stem)
    result=measure(sorted(files,key=order),design)
    result["variant"]=variant
    with Path(output).open("x",encoding="utf8") as f:json.dump(result,f,ensure_ascii=False,indent=2)
    return dict(report=str(output),**{k:v for k,v in result.items() if k!="frames"})
