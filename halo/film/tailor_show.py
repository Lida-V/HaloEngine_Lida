"""リダの書き出し済みGLBの衣装だけを取り出し、表地を替えた版と比較する。"""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image,ImageDraw

from ..core.geom import Material,make
from ..shade import tailor
from ..shade.apply_maps import _check_container,_load_glb

OUTER = ("段1","段2","段3","段4","前","前垂れ","前垂れの脇","小フリル")
GARMENT = OUTER+("胴着","胴着の縁","縫い目","胸の石","腰布","胴着の銀線","胸と背の銀",
                  "前垂れの刺しゅう","腰の花弁","腰の花弁の縁","腰布の縁","腰の銀の飾り")
LOOKS = {"original":"元の配色","gold":"裾の金糸","jade":"青緑の緞子"}


def fabric(g,i):
    m = g.j["materials"][i]
    p = m["pbrMetallicRoughness"]
    def read(ref):
        if ref is not None:
            return tailor.texture(g,ref)[:,:,:3].copy()
    color = tuple(p.get("baseColorFactor",[1,1,1,1])[:3])
    tex = read(p.get("baseColorTexture"))
    orm = read(p.get("metallicRoughnessTexture"))
    normal = read(m.get("normalTexture"))
    if normal is not None:
        normal[:,:,:2] = 255-normal[:,:,:2]
    rough,metal = p.get("roughnessFactor",1),p.get("metallicFactor",1)
    role = "metal" if metal==1 and orm is None else "cloth"
    return Material(m["name"],color,role,texture=tex,normal=normal,orm=orm,
                    ink=0.,rough=rough,metal=metal,fuzz=.08 if role=="cloth" else 0.,
                    relief=("none",1.,0.),double=m.get("doubleSided",False))


def garment(source):
    """専用エンジンから書いたリダの静止形を、関節や表情を動かさずに読む。"""
    g = _load_glb(Path(source))
    _check_container(g)
    parts = []
    seen = set()
    for mesh in g.j["meshes"]:
        name = mesh.get("name")
        if name not in GARMENT:
            continue
        seen.add(name)
        for i,p in enumerate(mesh["primitives"]):
            attrs = p["attributes"]
            def vec(key):
                return g.acc(attrs[key])[:,[0,2,1]]*[1,-1,1]
            if p.get("mode",4)!=4:
                raise ValueError("三角形の衣装を指定してください")
            v = vec("POSITION")
            t = g.acc(p["indices"]).reshape(-1,3)
            uv = g.acc(attrs["TEXCOORD_0"]) if "TEXCOORD_0" in attrs else None
            m = fabric(g,p["material"])
            col = g.acc(attrs["COLOR_0"])[:,:3] if "COLOR_0" in attrs else None
            m.vcol = col is not None
            parts.append(make(f"{name}/{i}",v,t,[m],orient=False,uv=uv,N=vec("NORMAL"),col=col))
    if not set(OUTER)<=seen:
        raise ValueError("リダの段スカートと前垂れを含むGLBが必要です")
    return parts


def camera(renderer,parts,size=(432,560)):
    from .. import spec
    from ..core.render import orbit,perspective
    renderer.clear()
    for part in parts:
        renderer.add(part)
    s = spec.normalize({})
    look = dict(s["look"],preset="real",outline_mm=0.,bloom=.025,bounce=0.,
                contact=0.,reflect=0.,angle_fix=0.)
    sky = dict(s["world"]["sky"],sun_yaw=-36,sun_pitch=38,sun_power=3.,
               clouds=0.,haze=0.)
    proj = perspective(28,size[0]/size[1])
    def shot(yaw=0,pitch=5,dist=2.98,focus=(0,.09,.70)):
        _,view = orbit(focus,yaw=yaw,pitch=pitch,dist=dist)
        return renderer.frame(view,proj,sky,look,size,ss=2,focus=focus,
                              radius=.92,vignette=.15)
    return shot


def versions(source,folder):
    """同じ原本から2案をそれぞれ作る。"""
    report = {}
    for name,style,edge in [("gold","brocade","bottom"),("jade","damask","all")]:
        report[name] = tailor.apply(source,folder/(name+".glb"),OUTER,style=style,
                                    edge=edge,width=.42,fade=.08,strength=.94)
    (folder/"materials.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),"utf8")


def capture(source,folder,movie=False):
    from ..core.render import Renderer
    from .video import font,write
    renderer = Renderer()
    size = (480,600)
    bg,ink,gold = "#141a26","#fff5e0","#deb878"
    title,label,small = font(30),font(23),font(17)
    sheet = Image.new("RGB",(1512,760),bg)
    d = ImageDraw.Draw(sheet)
    d.text((24,15),"リダの段スカート",font=title,fill=ink)
    d.text((1488,30),"LidaHaloEngine    /    FABRIC STUDY",anchor="rt",font=small,fill=gold)
    steps = 120 if movie else 4
    with TemporaryDirectory(dir=folder) as tmp:
        def path(i,t):
            return Path(tmp)/f"{i}-{t:03}.png"
        for i,(key,text) in enumerate(LOOKS.items()):
            parts = garment(source if i==0 else folder/(key+".glb"))
            shot = camera(renderer,parts,size)
            for t in range(steps):
                view = Image.fromarray(shot(t*360/steps,dist=3.1,focus=(0,.09,.66)))
                if t==0:
                    x = 24+492*i
                    sheet.paste(view,(x,74))
                    d.text((x,693),text,font=label,fill=ink)
                    d.text((x+480,701),f"0{i+1}   /   {key.upper()}",anchor="rt",font=small,fill=gold)
                if t%(steps//4)==0:
                    view.save(folder/f"{key}-{360*t//steps}.png")
                if movie:
                    view.save(path(i,t),compress_level=1)
            print(key,steps,flush=True)
        sheet.save(folder/"compare.png")
        if movie:
            def frames():
                for t in range(steps):
                    panel = Image.new("RGB",(1440,664),bg)
                    draw = ImageDraw.Draw(panel)
                    for i,text in enumerate(LOOKS.values()):
                        with Image.open(path(i,t)) as frame:
                            panel.paste(frame,(480*i,0))
                        draw.text((240+i*480,630),text,anchor="mm",font=label,fill=ink)
                    yield np.asarray(panel)
            write(folder/"turn.mp4",frames(),24,crf=16)


def show(source,dest,*,movie=False):
    dest = Path(dest)
    if os.path.lexists(dest):
        raise FileExistsError(dest)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp)/"output"
        folder.mkdir()
        versions(source,folder)
        capture(source,folder,movie)
        if os.path.lexists(dest):
            raise FileExistsError(dest)
        folder.rename(dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path,help="リダの書き出し済みGLB")
    p.add_argument("dest",type=Path)
    p.add_argument("--movie",action="store_true",help="3着を並べた一周の試写も保存")
    show(**vars(p.parse_args()))


if __name__=="__main__":
    main()
