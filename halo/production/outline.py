"""AP08。GLBの投影を教師にして試写の人物と背景を分け、外周の読みにくい場所を探す。"""
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage as nd
from scipy.spatial import cKDTree

from ..core.render import perspective
from ..core.replay import Replay
from ..film.video import ffmpeg
from ..vision import xray_view as xr


def measure(rgb,mask):
    """輪郭から5画素以上離した色で近傍分類。判定には輪郭の内外2〜4画素を使う。"""
    inside = nd.distance_transform_edt(mask)
    outside = nd.distance_transform_edt(~mask)
    edge = mask & (inside<=1.)
    edge[:5] = edge[-5:] = False
    edge[:,:5] = edge[:,-5:] = False
    if edge.sum()<40:
        raise ValueError("人物の輪郭が小さすぎます")
    y,x = np.where(edge)
    # 領域の色は照明・衣装・背景が変わるたびにその場で取り直す。
    def learn(dist):
        samples = rgb[(dist>=5)&(dist<24)]
        if len(samples)<20:
            raise ValueError("輪郭の両側に十分な色見本がありません")
        return cKDTree(np.unique(samples[::max(1,len(samples)//4000)],axis=0))
    person,scene = learn(inside),learn(outside)
    def nearest(dist):
        _,indices = nd.distance_transform_edt(dist<2.5,return_indices=True)
        i,j = indices[:,y,x]
        return rgb[i,j].astype(float),np.hypot(i-y,j-x)<=4
    a,ok_a = nearest(inside)
    b,ok_b = nearest(outside)
    valid = ok_a & ok_b
    if valid.sum()<40:
        raise ValueError("細い形だけで輪郭の判定ができません")
    def predicts(p,own,other):
        return own.query(p)[0]+6 < other.query(p)[0]
    recognized = predicts(a,person,scene)&predicts(b,scene,person)
    # 色が似ていても線画が見える場合を除外。影や細い髪を欠落と決めつけない。
    spread = nd.maximum_filter(rgb,size=(5,5,1))-nd.minimum_filter(rgb,size=(5,5,1))
    contrast = spread[y,x].max(1)
    weak = valid & ~recognized & (contrast<40)
    marked = rgb.copy()
    marked[y[weak],x[weak]] = [255,65,22]
    return dict(weak=round(float(weak.sum()/valid.sum()),6),pixels=int(valid.sum()),
                classified=round(float(recognized[valid].mean()),6)),Image.fromarray(marked)


def inspect(studio,record,samples,dest,*,mesh=None):
    path = Path(studio)
    mesh = mesh if mesh is not None else Replay(path/"motion.glb")
    width,height = record["camera"]["size"]
    scale = min(1.,480/height,720/width)
    w,h = round(width*scale),round(height*scale)
    if min(w,h)<32:
        raise ValueError("試写の寸法が小さすぎます")
    image = Image.new("RGB",(w,h*len(samples)))
    rows = []
    select = "+".join(f"eq(n\\,{f})" for f in samples)
    cmd = [str(ffmpeg()),"-v","error","-nostdin","-i",str(path/"preview.mp4"),
           "-vf",f"select={select},scale={w}:{h}","-vsync","0","-pix_fmt","rgb24","-f","rawvideo","-"]
    raw = subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
    if raw.returncode or len(raw.stdout)!=len(samples)*w*h*3:
        raise ValueError("試写の輪郭用コマを復号できません")
    for i,(f,rgb) in enumerate(zip(samples,np.frombuffer(raw.stdout,np.uint8).reshape(-1,h,w,3),strict=True)):
        view,fov = record["camera"]["views"][f]
        camera = xr.camera(dict(view=view,proj=perspective(fov,width/height)),(w,h))
        scene = {k:(v,mesh.parts[k].T) for k,v in mesh.vertices(f).items() if len(mesh.parts[k].T)}
        ids = xr.raster(scene,sorted(scene),camera)[0]
        try:
            result,pic = measure(rgb,ids>=0)
        except ValueError as exc:
            result,pic = dict(weak=None,reason=str(exc)),Image.fromarray(rgb)
        rows.append(dict(frame=f,**result))
        image.paste(pic,(0,i*h))
        draw = ImageDraw.Draw(image)
        draw.text((8,i*h+8),f"Frame {f}",fill="white",stroke_width=1,stroke_fill="black")
    image.save(dest)
    return dict(samples=rows,sheet=str(dest))
