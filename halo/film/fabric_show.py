"""紋織り4種をひだのある布に貼り、GLB・MaterialX・比較図・照明の試写を作る。"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw

from ..core.geom import make, normals
from ..core.glb import Writer
from ..shade import apply_maps, bake, jacquard, materialx_pack

LABELS = {"brocade":"金糸の錦", "damask":"青緑の緞子", "twill":"葡萄色の綾", "linen":"生成りの麻"}


def drape(mat):
    """山の間隔を裾で広げ、ひだをたどる実長に合わせて横のUVを割り当てる。"""
    n = 193
    x,z = np.meshgrid(np.linspace(-.92,.92,n),np.linspace(-.81,.81,97))
    t = z+.8
    phase = (x+.02*np.cos(t*3+x*5))*(11.9+1.8*t)+.35*np.sin(5*x+t)
    y = (.068+.013*np.sin(4*x+3*t))*np.sin(phase)+.016*np.cos(2*phase+t)
    z = z-.024*(1-x*x)*np.cos(phase+.4*t)-.026*(1-x*x)
    v = np.stack((x,y,z),axis=2)
    length = np.linalg.norm(np.diff(v,axis=1),axis=2)
    u = np.pad(length.cumsum(axis=1),((0,0),(1,0)))
    u = (u-.5*u[:, -1:])/1.10+.5
    uv = np.column_stack((u.ravel(),.5-z.ravel()/1.10))
    a = np.arange(x.size).reshape(x.shape)[:-1,:-1].reshape(-1,1)
    return make("Cloth",v.reshape(-1,3),a+[0,1,n+1,n],[mat],orient=False,uv=uv)


def swatch(folder,plain=False):
    mat = bake.material("Fabric",folder)
    mat.role,mat.ink,mat.fuzz,mat.relief = "cloth",0.,.12,("none",1.,0.)
    if plain:
        mat.orm = mat.normal = None
        mat.metal,mat.rough = 0.,.5
    return drape(mat)


def save_glb(part,maps,dest,*,material="Fabric"):
    """Z上からglTFのY上へ変換する。材質の変換は通常のGLB適用と共通。"""
    w = Writer()
    def vec(a):
        return w.acc((a[:,[0,2,1]]*[1,1,-1]).astype("f4"),"VEC3",target=34962,mm=True)
    attrs = dict(POSITION=vec(part.V),NORMAL=vec(normals(part.V,part.T)),
                 TEXCOORD_0=w.acc(part.uv.astype("f4"),"VEC2",target=34962))
    idx = w.acc(part.T.astype("uint16").reshape(-1,1),"SCALAR",target=34963)
    w.j["materials"] = [dict(name=material,doubleSided=True)]
    w.j["meshes"] = [dict(primitives=[dict(attributes=attrs,indices=idx,material=0)])]
    w.j["nodes"] = [dict(mesh=0)]
    w.j["scenes"][0]["nodes"] = [0]
    with TemporaryDirectory(dir=dest.parent) as tmp:
        src = Path(tmp)/"cloth.glb"
        w.save(src)
        apply_maps.apply(src,maps,dest,material=material)


def prepare(folder,preset,size=1024,count=None):
    folder.mkdir()
    maps = folder/"maps"
    info = jacquard.export(maps,preset,size=size,count=count)
    materialx_pack.pack(maps,folder/"materialx")
    save_glb(swatch(maps),maps,folder/"cloth.glb")
    return info


def camera(renderer,part,size=(576,432),dist=2.20):
    from .. import spec
    from ..core.render import orbit, perspective
    renderer.clear()
    renderer.add(part)
    s = spec.normalize({})
    look = dict(s["look"],preset="real",outline_mm=0.,bloom=.05,bounce=0.,
                contact=0.,reflect=0.,angle_fix=0.)
    _,view = orbit((0,0,0),pitch=2,dist=dist)
    proj = perspective(30,size[0]/size[1])
    def shot(yaw=-38,pitch=30):
        sky = dict(s["world"]["sky"],sun_yaw=yaw,sun_pitch=pitch,
                   sun_power=3.5,clouds=0.,haze=0.)
        return renderer.frame(view,proj,sky,look,size,ss=2,focus=(0,0,0),
                              radius=1.5,vignette=0.)
    return shot


def show(dest,*,size=1024,count=None,movie=False):
    """各柄の同一照明の比較と、金糸の色だけを使った対照を保存する。"""
    from ..core.render import Renderer
    from .video import font, write
    dest = Path(dest)
    dest.mkdir()
    renderer = Renderer()
    sheet = Image.new("RGB",(1216,1080),"#141820")
    draw = ImageDraw.Draw(sheet)
    title,sub,small = font(30),font(21),font(17)
    draw.text((24,16),"花菱の紋織り",font=title,fill="#fff4de")
    draw.text((1192,27),"LidaHaloEngine    /    WOVEN TEXTILES     01 — 04",font=small,
              anchor="rt",fill="#cdbfa7")
    for i,(preset,label) in enumerate(LABELS.items()):
        folder = dest/preset
        info = prepare(folder,preset,size,count)
        print(preset,info["longest"],flush=True)
        image = Image.fromarray(camera(renderer,swatch(folder/"maps"))())
        image.save(folder/"preview.png")
        x,y = 24+592*(i%2),74+496*(i//2)
        sheet.paste(image,(x,y))
        draw.text((x,y+441),label,font=sub,fill="#fff4de")
        draw.text((x+576,y+449),f"0{i+1}    /    {preset.upper()}",font=small,
                  anchor="rt",fill="#cdbfa7")
    sheet.save(dest/"sheet.png")
    flat = camera(renderer,swatch(dest/"brocade"/"maps",plain=True))
    Image.fromarray(flat()).save(dest/"color-only.png")
    if movie:
        def frames():
            for i,(preset,label) in enumerate(LABELS.items()):
                shot = camera(renderer,swatch(dest/preset/"maps"),(960,540),1.61)
                for t in np.arange(72)/72:
                    a = 2*np.pi*t
                    frame = Image.fromarray(shot(-62*np.cos(a),31+14*np.sin(a)))
                    d = ImageDraw.Draw(frame,"RGBA")
                    d.rectangle((0,482,960,540),fill=(12,16,22,204))
                    d.text((24,495),label,font=sub,fill="#fff4de")
                    d.text((936,504),f"0{i+1}    /    {preset.upper()}",font=small,
                           anchor="rt",fill="#ecdfc5")
                    yield np.asarray(frame)
        print(write(dest/"light.mp4",frames(),24,crf=16))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    p.add_argument("--size",type=int,default=1024)
    p.add_argument("--count",type=int,help="4種共通で20の倍数")
    p.add_argument("--movie",action="store_true",help="照明を動かす12秒のMP4も作る")
    args = p.parse_args()
    if args.count is not None and (args.count<20 or args.count%20 or args.count*6>args.size):
        p.error("4種共通の糸の本数は20以上、解像度の1/6以下で20の倍数です")
    show(**vars(args))


if __name__=="__main__":
    main()
