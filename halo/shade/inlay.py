"""型押し革・打ち出し銅・石象嵌を同じ版から作る。"""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

from ..paint import linear_to_srgb
from .bevel_mask import bevel
from .jacquard import byte, color, normals, smooth
from .map_blend import _read

# 地色・模様・加工の深さ（高さ画像全幅に対する比）
PRESETS = {
    "leather": ("#743823", "#381b13", -.32),
    "copper": ("#b65d32", "#ffbb72", .36),
    "malachite": ("#126654", "#ffd482", .17),
    "lapis": ("#153581", "#f3ca78", .17),
}


def compass(u,v):
    """星の長針・短針、星環の粒、二重の縁取りを重ねる。"""
    x,y = u%1-.5,v%1-.5
    r = np.hypot(x,y)
    a = np.arctan2(y,x)
    def sector(n):
        return (a+np.pi/n)%(2*np.pi/n)-np.pi/n
    def ring(radius,width):
        return np.abs(r-radius)<width
    s = sector(16)
    k = np.rint((a-s)*8/np.pi).astype(int)
    reach = np.where(k%4==0,.375,np.where(k%2==0,.30,.217))
    along,across = r*np.cos(s),r*np.abs(np.sin(s))
    w = .038*(reach-along)/(reach-.11)
    leaf = (across<w)&(along>.115)&((across>w*.51)|(k%2==1)|(along>.23))
    p = sector(32)
    bead = np.hypot(r*np.cos(p)-.414,r*np.sin(p))<.011
    orbit = ring(.338,.0035)&(np.abs(sector(4))>.09)
    hub = ring(.094,.009)|ring(.066,.004)|(r<.033)
    return leaf|hub|orbit|bead|ring(.392,.005)|ring(.438,.006)|ring(.467,.013)


def noise(x,y,n,rng):
    """周期的に補間した濃淡。周波数が異なる層ごとに独立した格子を作る。"""
    table = rng.uniform(-1,1,(n,n)).astype("f4")
    i,j = x*n,y*n
    a,b = smooth(i%1),smooth(j%1)
    i,j = i.astype(int)%n,j.astype(int)%n
    def row(k):
        return table[k,i]*(1-a)+table[k,(i+1)%n]*a
    return row(j)*(1-b)+row((j+1)%n)*b


def pits(t,n,rng):
    """周期セル中心までの距離と、隣のセルとの境界の谷。行ごとに分けて検索する。"""
    size = len(t)
    seeds = (np.indices((n,n)).reshape(2,-1).T+rng.uniform(.04,.96,(n*n,2)))/n
    tree = cKDTree(seeds,boxsize=1.)
    d,gap = np.empty((2,size,size),"f4")
    for start in range(0,size,64):
        rows = slice(start,start+64)
        points = np.stack(np.meshgrid(t,t[rows]),axis=-1)
        dist,_ = tree.query(points,k=2)
        d[rows] = dist[...,0]*n
        gap[rows] = (dist[...,1]-dist[...,0])*n
    return smooth(d/.8),smooth(gap/.18)


def generate(preset="malachite",*,size=1024,seed=0,mask=None,base=None,accent=None,
             wear=.35,width=None,depth=None):
    if not isinstance(preset,str) or preset not in PRESETS:
        raise ValueError("未知の材質です")
    if type(size) is not int or not 128<=size<=2048:
        raise ValueError("一辺128〜2048画素で指定してください")
    if type(seed) is not int or not 0<=seed<2**32:
        raise ValueError("seed は符号なし32ビット整数です")
    ground,trim,amount = PRESETS[preset]
    base = ground if base is None else base
    accent = trim if accent is None else accent
    rgb0,rgb1 = color(base).astype("f4"),color(accent).astype("f4")
    width = max(1,size/256) if width is None else width
    depth = amount if depth is None else depth
    for value,lo,hi in [(width,.5,32),(depth,-.4,.4),(wear,0,1)]:
        if type(value) not in (int,float) or not lo<=value<=hi:
            raise ValueError("縁の幅は0.5〜32、深さは−0.4〜0.4、摩耗は0〜1です")
    rng = np.random.default_rng(seed)
    t = (np.arange(size,dtype="f4")+.5)/size
    x,y = t[None,:],t[:,None]
    stencil = compass(x,y) if mask is None else _read(Path(mask),"mask",size)>=128
    level,edge = bevel(stencil,width)
    # 材質の切り替えを縁の斜面よりも狭くする。
    fill = smooth((level-.28)/.44)
    cloud = noise(x,y,7,rng)
    mid = noise(x,y,32,rng)
    fine = noise(x,y,123,rng)
    grain = rng.uniform(-1,1,(size,size)).astype("f4")
    rubbed = wear*smooth(.48+.55*mid+.57*fine+.4*grain)
    erosion = edge*rubbed
    if preset=="leather":
        d,gap = pits(t,92,rng)
        pore = (gap-.5)*.076-d*.038+.024*fine+.012*grain
        pattern = .5-pore*3
        shade = 1+.23*cloud+.12*mid-pattern*.26+.55*erosion
        rough = .66-.09*fill+.12*pattern-.29*rubbed
        metal = np.zeros_like(level)
        ao = .85+.15*gap-.11*fill
    elif preset=="copper":
        d,gap = pits(t,33,rng)
        pore = (d-.5)*.20+.019*fine+.008*grain
        shade = 1+.10*cloud+.16*mid
        rough = .39-.14*fill+.06*fine-.11*rubbed
        metal = .93+.06*fill
        ao = .80+.20*d
    else:
        wave = .46*np.cos(2*np.pi*(3*x+2*y))+.6*cloud+.14*mid+.018*fine
        if preset=="malachite":
            bands = .5+.5*np.cos(42*wave)
            shade = .26+.84*bands+1.45*bands**6+.14*mid
        else:
            vein = smooth(1-np.abs(wave)*26)
            shade = .73+.37*mid+.23*cloud+.13*fine+1.1*vein
        pore = .012*mid+.005*fine+.003*grain
        rough = .24+.05*fine+.06*rubbed
        metal = .98*fill
        ao = np.ones_like(level)
    relief = .5+depth*(level-.5)*(1-.45*erosion)+pore*(1-.83*fill)
    h = byte(relief)
    # 打ち出し銅では谷に緑青を残し、出っ張った模様の方を磨く。
    tint = rgb0*(shade*(1-fill))[...,None]+rgb1*(fill*(1+.08*mid))[...,None]
    if preset=="copper":
        patina = wear*(1-fill)*smooth(.52-.54*cloud-.75*d+.32*mid+.19*fine)
        tint = tint*(1-patina[...,None])+color("#338578").astype("f4")*patina[...,None]
        rough += .42*patina
        metal *= 1-patina
    maps = dict(albedo=byte(linear_to_srgb(tint)),normal=normals(h.astype("f4")/255,.019),
                height=h,roughness=byte(rough+.08*edge+.035*grain),
                metallic=byte(metal),ao=byte(ao-.17*edge))
    info = dict(version=1,preset=preset,size=size,seed=seed,base=base,accent=accent,
                wear=wear,width=width,depth=depth,normal="LidaHaloEngine UV",
                height_unit="relative",albedo="sRGB",files=[k+".png" for k in maps])
    return maps,info,stencil


def export(dest,preset="malachite",**kwargs):
    dest = Path(dest)
    if os.path.lexists(dest):
        raise FileExistsError(dest)
    maps,info,stencil = generate(preset,**kwargs)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp)/"result"
        out.mkdir()
        for name,img in maps.items():
            Image.fromarray(img).save(out/(name+".png"))
        Image.fromarray(stencil.astype(np.uint8)*255).save(out/"stencil.png")
        (out/"maps.json").write_text(json.dumps(info,indent=2),"utf8")
        if os.path.lexists(dest):
            raise FileExistsError(dest)
        out.rename(dest)
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    p.add_argument("--preset",choices=PRESETS,default="malachite")
    p.add_argument("--size",type=int,default=1024)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--mask",type=Path,help="同寸の8ビット白黒PNG、白が柄")
    p.add_argument("--width",type=float,help="縁の片側幅 0.5〜32画素")
    p.add_argument("--depth",type=float,help="−0.4〜0.4、負で彫り込み")
    p.add_argument("--wear",type=float,default=.35,help="摩耗・緑青の量 0〜1")
    p.add_argument("--base",help="地色 #RRGGBB")
    p.add_argument("--accent",help="柄の色 #RRGGBB")
    print(json.dumps(export(**vars(p.parse_args())),ensure_ascii=False))


if __name__=="__main__":
    main()
