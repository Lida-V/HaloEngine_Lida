"""縦糸と横糸の浮き方を柄で切り替え、紋織りの材質を6枚のPNGに焼く。"""
import argparse
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from ..paint import linear_to_srgb, srgb_to_linear
from .loom import draft, floats
from .map_blend import _read

# 組織、地色、柄の糸、地と柄の粗さ、金属度、糸間隔に対する浮きの高さ
PRESETS = {
    "brocade": ("satin", "#172b50", "#e6af55", .56, .27, .90, .26),
    "damask": ("satin", "#14605e", "#43938a", .50, .29, 0., .19),
    "linen": ("plain", "#bda27b", "#f6e6c8", .81, .64, 0., .31),
    "twill": ("twill", "#542236", "#bd5871", .66, .42, 0., .23),
}
CHANNELS = ("albedo","normal","roughness","metallic","ao","height")


def color(code):
    if not isinstance(code,str) or not re.fullmatch("#[0-9a-fA-F]{6}",code):
        raise ValueError("糸の色は # と6桁の16進数で指定してください")
    return srgb_to_linear(np.frombuffer(bytes.fromhex(code[1:]),np.uint8)/255.)


def smooth(x):
    x = np.clip(x,0.,1.)
    return x*x*(3.-2.*x)


def rosette(u,v,edge):
    """半分ずつずらして並べた花菱。隣の繰り返しに続く細い格子を重ねる。"""
    def band(d,width):
        return smooth(.5+(width-np.abs(d))/edge)

    def flower(x,y):
        x,y = x%1-.5,y%1-.5
        r = np.hypot(x,y)
        a = np.arctan2(y,x)
        outer = .181+.058*np.cos(4*a)
        petals = band(r-outer,.014)
        core = band(r,.039)
        leaves = band(r-.089-.023*np.cos(4*a),.012)
        return np.maximum.reduce([petals,core,leaves])

    lattice = np.minimum(np.abs((u+v)%1-.5),np.abs((u-v)%1-.5))
    border = np.maximum(band(lattice,.010),band(lattice-.050,.006))
    return np.maximum(np.maximum(flower(u,v),flower(u+.5,v+.5)),border)


def pattern(size,mask):
    if mask is not None:
        a = _read(Path(mask),"mask",size)
        return a.astype(np.float32)/255
    t = (np.arange(size,dtype=np.float32)+.5)/size
    return rosette(t[None,:],t[:,None],1.25/size)


def normals(h, pitch):
    """正規化した高さからエンジン向きの法線を作る。縦横とも周期境界。"""
    k = .5*len(h)*pitch
    x = (np.roll(h,-1,1)-np.roll(h,1,1))*k
    y = (np.roll(h,1,0)-np.roll(h,-1,0))*k
    z = 1/np.sqrt(1+x*x+y*y)
    return byte(.5+.5*np.stack((x*z,y*z,z),axis=2))


def byte(x):
    return np.clip(np.rint(x*255),0,255).astype(np.uint8)


def _threads(x,y,weave,seed):
    """上側に出る糸を交点間で滑らかにつなぎ、断面・撚り・糸ごとの濃淡を求める。"""
    n = len(weave)
    i,j = np.floor(x).astype(int)%n,np.floor(y).astype(int)%n
    a,b = x%1-.5,y%1-.5
    cross = weave[j,i]
    top = cross+(weave[(j+np.sign(b).astype(int))%n,i]-cross)*smooth(np.abs(b))
    under = cross+(weave[j,(i+np.sign(a).astype(int))%n]-cross)*smooth(np.abs(a))
    warp = np.sqrt(np.maximum(0,1-4*a*a))*(.15+.76*top)
    weft = np.sqrt(np.maximum(0,1-4*b*b))*(.91-.76*under)
    face = smooth(.5+(warp-weft)*3)
    along = face*np.cos(2*np.pi*(2*a+y))+(1-face)*np.cos(2*np.pi*(2*b-x))
    fleck = face*seed[0,i]+(1-face)*seed[1,j]
    return face,np.maximum(warp,weft),along,fleck


def generate(preset="brocade", *, size=1024, count=None, mask=None, base=None,
             thread=None, strength=1., seed=0):
    if not isinstance(preset,str) or preset not in PRESETS:
        raise ValueError("未知の紋織り材質です")
    if type(size) is not int or not 128<=size<=2048:
        raise ValueError("一辺128〜2048画素で指定してください")
    if type(seed) is not int or not 0<=seed<2**32:
        raise ValueError("seed は符号なし32ビット整数で指定してください")
    if type(strength) not in (float,int) or not 0<=strength<=2:
        raise ValueError("凹凸の強さは0〜2で指定してください")
    style,ground,accent,r0,r1,metal,relief = PRESETS[preset]
    base = ground if base is None else base
    thread = accent if thread is None else thread
    rgb0,rgb1 = color(base),color(thread)
    if count is None:
        period = {"plain":2,"twill":4,"satin":5}[style]
        count = min(80,size//8)//period*period
    grid = np.array(draft(style,count),bool)
    if size < 6*count:
        raise ValueError("糸1本につき6画素以上必要です")
    motif = byte(pattern(size,mask)).astype(np.float32)/255
    centers = ((np.arange(count)+.5)*size/count).astype(int)
    grid ^= motif[np.ix_(centers,centers)]>=.5
    longest = floats(grid.tolist())
    weave = grid.astype(np.float32)
    variation = np.random.default_rng(seed).uniform(-1,1,(2,count)).astype(np.float32)
    pos = (np.arange(size,dtype=np.float32)+.5)*(count/size)
    h = np.empty((size,size),np.float32)
    maps = {k:np.empty((size,size,3) if k=="albedo" else (size,size),np.uint8)
            for k in ("albedo","ao","metallic","roughness")}
    for start in range(0,size,96):
        rows = slice(start,start+96)
        warp,profile,twist,tone = _threads(pos[None,:],pos[rows,None],weave,variation)
        # 柄の横糸が縦糸の下に入る部分には地色を残す。
        paint = motif[rows]*(.29+.71*(1-warp))
        height = .06+.68*profile+.17*paint+.027*twist+.019*tone
        h[rows] = height
        grain = 1+.065*tone+.042*twist+.10*(warp-.5)
        tint = rgb0+(rgb1-rgb0)*paint[...,None]
        maps["albedo"][rows] = byte(linear_to_srgb(tint*grain[...,None]))
        maps["roughness"][rows] = byte(r0+(r1-r0)*paint+.036*twist+.025*tone)
        maps["metallic"][rows] = byte(metal*paint)
        maps["ao"][rows] = byte(.76+.24*smooth(profile))
    maps["normal"] = normals(h,relief*strength/count)
    maps["height"] = byte(h)
    meta = dict(version=1,preset=preset,style=style,size=size,count=count,seed=seed,
                base=base,thread=thread,strength=strength,normal="LidaHaloEngine UV",
                height_unit="relative",albedo="sRGB",pattern="mask" if mask is not None else "rosette",
                longest=dict(warp=longest[0],weft=longest[1]),files=[k+".png" for k in CHANNELS])
    return maps,meta,byte(motif),grid


def export(dest,preset="brocade",**options):
    dest = Path(dest)
    if os.path.lexists(dest):
        raise FileExistsError(dest)
    maps,info,mask,grid = generate(preset,**options)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp)/"woven"
        out.mkdir()
        for key,img in maps.items():
            Image.fromarray(img).save(out/(key+".png"))
        Image.fromarray(mask).save(out/"pattern.png")
        Image.fromarray(grid.astype(np.uint8)*255).save(out/"draft.png")
        (out/"maps.json").write_text(json.dumps(info,indent=2),"utf8")
        out.rename(dest)
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest",type=Path)
    p.add_argument("--preset",choices=PRESETS,default="brocade")
    p.add_argument("--size",type=int,default=1024)
    p.add_argument("--count",type=int,help="一辺の糸の本数（1024画素では80本）")
    p.add_argument("--mask",type=Path,help="同寸の8ビット白黒PNG。白が柄")
    p.add_argument("--base",help="地色 #RRGGBB")
    p.add_argument("--thread",help="柄の色 #RRGGBB")
    p.add_argument("--strength",type=float,default=1.,help="法線の凹凸 0〜2")
    p.add_argument("--seed",type=int,default=0)
    print(json.dumps(export(**vars(p.parse_args())),ensure_ascii=False))


if __name__=="__main__":
    main()
