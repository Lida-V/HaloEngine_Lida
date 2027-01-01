"""同じ歩行の入力と候補の試写を読み戻し、同時刻の比較を作る。"""
import subprocess
from PIL import Image, ImageDraw
import numpy as np
from ..film.video import ffmpeg


def frames(path,screen):
    w,h = screen["size"]
    raw = subprocess.check_output([str(ffmpeg()),"-v","error","-i",str(path),"-map","0:v:0",
                                   "-fps_mode","passthrough","-pix_fmt","rgb24","-f","rawvideo","-"])
    if len(raw)!=w*h*3*screen["frames"]:
        raise ValueError("試写の寸法またはコマ数が不一致")
    return np.frombuffer(raw,np.uint8).reshape(screen["frames"],h,w,3)


def compare(before,after,screen,out,focus):
    old = frames(before,screen)
    new = frames(after,screen)
    # 同じ時刻の全身を固定の縮尺で比較。符号化後の微差は改善点に数えない。
    seq = Image.new("RGB",(3*320,2*240))
    for j,f in enumerate(focus):
        for i,clip in enumerate((old,new)):
            tile = Image.fromarray(clip[f]).resize((320,240),Image.Resampling.LANCZOS)
            paint = ImageDraw.Draw(tile)
            paint.rounded_rectangle((8,8,58,28),6,fill="#18313b")
            paint.text((16,11),f"{'AB'[i]}   {f:02d}",fill="white")
            seq.paste(tile,(320*j,240*i))
    seq.save(out/"walk.png")
    if not all(np.ptp(frame)>5 for frame in new):
        raise ValueError("単色のコマがあります")
    return new


def mark(frame,xy,path):
    x,y = xy
    pic = Image.fromarray(frame)
    w,h = pic.size
    paint = ImageDraw.Draw(pic)
    for r,color in ((16,"#21283b"),(13,"#ffcb59")):
        paint.ellipse((x-r,y-r,x+r,y+r),outline=color,width=3)
    side = min(152,w,h)
    u = min(max(0,round(x-side/2)),w-side)
    v = min(max(0,round(y-side/2)),h-side)
    sheet = Image.new("RGB",(w+round(h*.6),h),"#edf2f3")
    sheet.paste(pic)
    size = sheet.width-w
    sheet.paste(Image.fromarray(frame).crop((u,v,u+side,v+side)).resize((size,size)),(w,(h-size)//2))
    sheet.save(path)

def closeups(source,studio,screen,out):
    """同じ光心から部品ごとの最大例に寄り、無地でも確認する。"""
    from .. import spec
    from ..core.replay import Replay
    from ..core.render import Renderer,look_at,perspective
    from ..core.geom import Tree
    from .screen import cover
    from ..production.execute import save
    keys = {}
    for x in screen["rows"]:
        if x["status"] in ("visible","small") and x["px"]>keys.get(x["part"],{}).get("px",-1):
            keys[x["part"]] = x
    mesh = Replay(source)
    cfg = spec.normalize({})
    sky = dict(cfg["world"]["sky"],top="#d2dfe9",horizon="#ecf1f6",clouds=0.,stars=0.)
    engine = Renderer()
    result = []
    for i,row in enumerate(sorted(keys.values(),key=lambda x:-x["px"])[:4]):
        f,k,n = row["frame"],row["part"],row["face"]
        view,fov = studio["camera"]["views"][f]
        pos = np.linalg.inv(view)[:3,3]
        v = mesh.vertices(f)
        target = v[k][mesh.parts[k].T[n]].mean(0)
        zoom = look_at(pos,target)
        angle = np.rad2deg(2*np.arctan(np.tan(np.deg2rad(fov)/2)*400/screen["size"][1]/8))
        engine.clear()
        tri,offset,total = [],0,0
        for name,p in mesh.parts.items():
            engine.add(p,V=v[name])
            solid = np.array([m.visible and m.alpha>=.999 for m in p.mats])[p.mat]
            if name==k:
                idx = total+int(solid[:n].sum())
            tri.append(p.T[solid]+offset)
            offset += len(p.V)
            total += len(tri[-1])
        tree = Tree(np.vstack([v[name] for name in mesh.parts]),np.vstack(tri))
        evidence = cover(tree,idx,zoom,angle,[400,400],samples=8)
        del tree
        sheet = Image.new("RGB",(800,400))
        for j,preset in enumerate(("toon","clay")):
            im = engine.frame(zoom,perspective(angle,1),sky,dict(cfg["look"],preset=preset),
                              (400,400),head=target,vignette=0.).copy()
            sheet.paste(Image.fromarray(np.asarray(im)[:,:,:3]),(400*j,0))
        file = f"close-{i}.png"
        sheet.save(out/file)
        result.append(dict(wide=row,detail=evidence,file=file))
    save(out/"close.json",result)
    return result
