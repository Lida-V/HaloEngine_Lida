"""補正後のGLBをエンジンで直接描画し、撮影角度と距離を変えて顔の読取りを照合。"""
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw
from halo import spec
from halo.core.replay import Replay
from halo.core.render import Renderer,orbit,perspective
from halo.film import video
from halo.production import visual


def render(folder,out,*,angles_only=False,source=None):
    record = json.loads((folder/"studio/result.json").read_bytes())
    actor = Path(json.loads((folder/"result.json").read_bytes())["model"]).parent.name
    cfg = spec.normalize(json.loads((folder/actor/"project.json").read_bytes()))
    sky = dict(spec.normalize({})["world"]["sky"],top="#d2dfe9",horizon="#ecf1f6",clouds=0.,stars=0.)
    look = dict(cfg["look"],preset="toon")
    mesh = Replay(source or out/"motion.glb")
    engine = Renderer()
    def frame(i):
        v = mesh.vertices(i)
        engine.clear()
        for k,x in v.items():
            engine.add(mesh.parts[k],V=x)
        return v
    points = frame(0)
    focus = np.mean([points["L1 | Sclera."+s].mean(0) for s in "LR"],axis=0)
    from .eye_visibility import occluders,paired
    tree = occluders(mesh,points)
    cams = []
    detail = Image.new("RGB",(4*360,6*360),"white")
    sheet = Image.new("RGB",(4*360,6*360),"white")
    for i,(dist,yaw) in enumerate((d,y) for d in (1.25,3.4,7.) for y in (0,45,-45,70,-70,90,-90,180)):
        _,view = orbit(focus,yaw,3,dist)
        size = (360,360)
        image = engine.frame(view,perspective(24,1),sky,look,size,head=focus,vignette=0.).copy()
        rgb = np.asarray(image)[:,:,:3]
        cam = {"camera":dict(size=size,views=[[view,24]])}
        row,_ = visual.read_pose(rgb,mesh,0,cam,vertices=points,tree=tree)
        tile = Image.fromarray(rgb)
        ImageDraw.Draw(tile).text((8,8),f'{yaw} deg / {dist} m / '+row["pose"]["status"],fill="#183a4c")
        sheet.paste(tile,(i%4*360,i//4*360))
        # 遠景で読めないとき、同じ位置と向きからレンズだけを替えて検査する。
        fov = np.rad2deg(2*np.arctan(.26/dist))
        close = engine.frame(view,perspective(fov,1),sky,look,size,head=focus,vignette=0.).copy()
        rgb = np.asarray(close)[:,:,:3]
        probe,_ = visual.read_pose(rgb,mesh,0,{"camera":dict(size=size,views=[[view,fov]])},vertices=points,tree=tree)
        inset = Image.fromarray(rgb)
        ImageDraw.Draw(inset).text((8,8),f'{yaw} deg / {dist} m / '+probe["pose"]["status"],fill="#183a4c")
        detail.paste(inset,(i%4*360,i//4*360))
        cams.append(dict(dist=dist,yaw=yaw,detail=probe["pose"],paired=paired(row["pose"],probe["pose"]),**row))
        print(dist,yaw,row["pose"],flush=True)
    sheet.save(out/"angles.png")
    detail.save(out/"detail.png")
    (out/"angles.json").write_text(json.dumps(cams,ensure_ascii=False),"utf8")
    if angles_only:
        return
    # 同じ姿勢を、両腕と目まわりを読める近さで見る。
    rows = []
    blink = [w for name,w in zip(mesh.parts["Face.Skin"].keys,mesh.weights["Face.Skin"].T)
             if name.startswith("eyeBlink")] if "Face.Skin" in mesh.parts else []
    key = int(np.argmax(np.sum(blink,axis=0))) if blink else mesh.frames//2
    for i in sorted({record.get("view_frame",0),key}):
        v = frame(i)
        head = np.mean([v["L1 | Sclera."+s].mean(0) for s in "LR"],axis=0)
        for preset in ("toon","clay"):
            row = []
            for yaw in (0,45,90,180):
                _,view = orbit(head-[0.,0.,.09],yaw,0,1.15)
                im = engine.frame(view,perspective(23,1),sky,dict(look,preset=preset),(310,310),head=head,vignette=0.).copy()
                row.append(np.asarray(im)[:,:,:3])
            rows.append(np.hstack(row))
    Image.fromarray(np.vstack(rows)).save(out/"views.png")
    width,height = record["camera"]["size"]
    views = record["camera"]["views"]
    def draw(i,read):
        view,fov = views[i]
        v = frame(i)
        head = v["L1 | Sclera.L"].mean(0)
        return engine.frame(np.asarray(view),perspective(fov,width/height),sky,look,
                            (2*round(width*.75),2*round(height*.75)),head=head,vignette=0.,read=read)
    clip = "retained.mp4" if source and source.name=="retained.glb" else "preview.mp4"
    video.write(out/clip,engine.frames(range(len(views)),draw),record["fps"])


def orbit_check(source,out,index):
    """補正キーが効く姿勢を15度ずつ一周する。"""
    mesh = Replay(source)
    v = mesh.vertices(index)
    engine = Renderer()
    for k,x in v.items():
        engine.add(mesh.parts[k],V=x)
    eye = v["L1 | Sclera.L"].mean(0)
    focus = np.mean([v["L1 | Sclera."+s].mean(0) for s in "LR"],axis=0)
    z = min(x[:,2].min() for x in v.values())
    height = focus[2]-z
    focus[2] -= height*.44
    sky = dict(spec.normalize({})["world"]["sky"],top="#d2dfe9",horizon="#ecf1f6",clouds=0.,stars=0.)
    sheet = Image.new("RGB",(6*224,4*280),"white")
    look = dict(spec.normalize({})["look"],preset="toon")
    def draw(i,read):
        _,view = orbit(focus,15*i,0,height*2.5)
        return engine.frame(view,perspective(30,.8),sky,look,(224,280),head=eye,vignette=0.,read=read)
    for i,frame in enumerate(engine.frames(range(24),draw)):
        tile = Image.fromarray(np.asarray(frame)[:,:,:3])
        ImageDraw.Draw(tile).text((5,5),f"{15*i} deg",fill="#163145")
        sheet.paste(tile,(i%6*224,i//6*280))
    sheet.save(out/"orbit.png")
