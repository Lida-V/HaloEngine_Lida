"""同じ原版の円形飾りを4種類の材質で撮り、GLBとMaterialXも保存する。"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import os

import numpy as np
from PIL import Image, ImageDraw

from ..core.geom import make, Material
from ..shade import bake, inlay, materialx_pack
from .fabric_show import save_glb

LABELS = {"leather":"型押し革", "copper":"打ち出し銅", "malachite":"孔雀石の金象嵌", "lapis":"瑠璃の金象嵌"}


def medallion(folder):
    """直径120 mm。前面は浅いドーム、外周は二段の縁。上下の極は1頂点に集約。"""
    mat = bake.material("Inlay",folder)
    mat.role,mat.ink,mat.relief = "metal",0.,("none",1.,0.)
    mat.fuzz = 0.
    n = 240
    a = np.arange(n)*2*np.pi/n
    c,s = np.cos(a),np.sin(a)
    rings = [(r,-9+5*(r/60)**2,.49*r/60) for r in np.linspace(1,55,46)]
    # 側面に外周の柄の境目を引き伸ばさない。幅のある輪の中央を割り当てる。
    rings += [(55.6,-4.5,.451),(56,-4.8,.453),(56.5,-5.5,.455),
              (57,-5.9,.457),(57.6,-6,.458),(58.3,-5.8,.459),
              (59,-5.2,.460),(59.7,-4.1,.461),(60,-2.7,.462),
              (60,1.8,.472),(59.6,2.9,.475),(58.8,3.7,.481),(58,4,.49),
              (56,4.2,.486),(54,4.2,.48)]
    rings += [(r,4.2,.48*r/54) for r in range(50,1,-4)]
    vertices,uv = [[[0,-9,0]]],[[[.5,.5]]]
    for r,y,u in rings:
        vertices.append(np.column_stack((c*r,np.full(n,y),s*r)))
        uv.append(np.column_stack((.5+c*u,.5-s*u)))
    vertices.append([[0,4.2,0]])
    uv.append([[.5,.5]])
    j = np.arange(n)+1
    k = np.roll(j,-1)
    faces = [np.column_stack((j*0,j,k))]
    for _ in rings[1:]:
        faces.extend([np.column_stack((j,j+n,k+n)),np.column_stack((j,k+n,k))])
        j,k = j+n,k+n
    faces.append(np.column_stack((k,j,j*0+j.max()+1)))
    return make("Medallion",np.vstack(vertices)/1000,np.vstack(faces),
                [mat],orient=False,uv=np.vstack(uv))


def prepare(dest,preset,*,size=1024,mask=None,wear=.35,seed=0):
    dest = Path(dest)
    dest.mkdir()
    maps = dest/"maps"
    inlay.export(maps,preset,size=size,mask=mask,wear=wear,seed=seed)
    materialx_pack.pack(maps,dest/"materialx")
    part = medallion(maps)
    save_glb(part,maps,dest/"medallion.glb",material="Inlay")
    return part


def camera(renderer,part,size=(512,512)):
    from .. import spec
    from ..core.render import orbit,perspective
    renderer.clear()
    renderer.add(part)
    mat = Material("Slate",(.016,.022,.035),"cloth",rough=.87,metal=0.,ink=0.,fuzz=0.)
    wall = make("Wall",[(-1,.018,-1),(1,.018,-1),(1,.018,1),(-1,.018,1)],
                [[0,1,2,3]],[mat],orient=False)
    renderer.add(wall)
    spec0 = spec.normalize({})
    look = dict(spec0["look"],preset="real",outline_mm=0.,bloom=.035,bounce=0.,
                contact=0.,reflect=0.,angle_fix=0.)
    proj = perspective(28,size[0]/size[1])
    def shot(yaw=0,light=-36,pitch=0,*,dist=.28,target=(0,0,0)):
        sky = dict(spec0["world"]["sky"],sun_yaw=light,sun_pitch=34,
                   sun_power=3.5,clouds=0.,haze=0.)
        _,view = orbit(target,yaw=yaw,pitch=pitch,dist=dist)
        return renderer.frame(view,proj,sky,look,size,ss=2,focus=(0,0,0),
                              radius=.12,vignette=.18)
    return shot


def capture(out,*,size=1024,mask=None,wear=.35,seed=0,movie=False):
    from ..core.render import Renderer
    from .video import font,write
    renderer = Renderer()
    dark,ink,accent = "#131822","#ffefd5","#dfb775"
    sheet = Image.new("RGB",(1096,1272),dark)
    draw = ImageDraw.Draw(sheet)
    title,sub,small = font(32),font(23),font(17)
    draw.text((24,18),"星の飾り",font=title,fill=ink)
    draw.text((1072,32),"LidaHaloEngine   /   MATERIAL STUDY     01 — 04",anchor="rt",
              font=small,fill=accent)
    for i,(key,label) in enumerate(LABELS.items()):
        folder = out/key
        part = prepare(folder,key,size=size,mask=mask,wear=wear,seed=seed)
        shot = camera(renderer,part)
        image = Image.fromarray(shot())
        image.save(folder/"front.png")
        Image.fromarray(shot(54,-30,8)).save(folder/"oblique.png")
        x,y = 24+536*(i%2),80+588*(i//2)
        sheet.paste(image,(x,y))
        draw.text((x,y+523),label,font=sub,fill=ink)
        draw.text((x+512,y+532),f"0{i+1}    /    {key.upper()}",anchor="rt",font=small,fill=accent)
        print(key,len(part.V),len(part.T),flush=True)
    sheet.save(out/"sheet.png")
    if movie:
        def frames():
            for i,(key,label) in enumerate(LABELS.items()):
                shot = camera(renderer,medallion(out/key/"maps"),(540,540))
                for t in np.arange(72)/72:
                    angle = 2*np.pi*t
                    light = -52*np.cos(angle)
                    view = shot(48*np.sin(angle),light,7*np.sin(2*angle))
                    detail = shot(0,light,0,dist=.112,target=(.019,0,.009))
                    frame = Image.new("RGB",(960,540),dark)
                    frame.paste(Image.fromarray(view))
                    frame.paste(Image.fromarray(detail).crop((76,130,464,410)),(556,138))
                    d = ImageDraw.Draw(frame)
                    d.text((556,29),f"0{i+1}    /    {key.upper()}",font=small,fill=accent)
                    d.text((556,65),label,font=title,fill=ink)
                    d.text((556,447),"地の質感と模様の縁",font=sub,fill=ink)
                    d.text((556,490),"LidaHaloEngine    /    120 mm",font=small,fill=accent)
                    yield np.asarray(frame)
        write(out/"study.mp4",frames(),24,crf=16)


def show(dest,**kwargs):
    dest = Path(dest)
    if os.path.lexists(dest):
        raise FileExistsError(dest)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp)/"result"
        out.mkdir()
        capture(out,**kwargs)
        if os.path.lexists(dest):
            raise FileExistsError(dest)
        out.rename(dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    p.add_argument("--size",type=int,default=1024)
    p.add_argument("--mask",type=Path,help="同寸の8ビット白黒PNG、白が柄")
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--wear",type=float,default=.35)
    p.add_argument("--movie",action="store_true",help="光と視点の動く12秒の試写も作る")
    show(**vars(p.parse_args()))


if __name__=="__main__":
    main()
