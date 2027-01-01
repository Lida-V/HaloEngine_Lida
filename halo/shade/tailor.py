"""既存GLBの塗りを残したまま、選択した衣装の表地に紋織りや型押しを重ねる。"""
import argparse
from copy import deepcopy
import io
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from ..paint import linear_to_srgb,srgb_to_linear
from . import apply_maps as am, inlay, jacquard
from .trim_band import trim

STYLES = ("brocade","damask","leather")
EDGES = ("bottom","top","both","left","right","frame","all")


def texture(g,ref):
    """GLBに内蔵した長方形のPNGとJPEGを読む。外部参照は扱わない。"""
    textures,images = g.j.get("textures",[]),g.j.get("images",[])
    tex = textures[am._index(ref.get("index"),len(textures),"texture")]
    ix = am._index(tex.get("source"),len(images),"source")
    data = g.image(ix)
    fmt = {"image/png":"PNG","image/jpeg":"JPEG"}.get(images[ix].get("mimeType"))
    if not fmt or len(data)>am.MAX_PNG_BYTES:
        raise ValueError("内蔵PNG・JPEGの形式か容量を確認してください")
    with Image.open(io.BytesIO(data),formats=[fmt]) as img:
        if img.mode not in ("RGB","RGBA") or getattr(img,"is_animated",False) or "transparency" in img.info:
            raise ValueError("通常のRGBまたはRGBAの画像が必要です")
        if not (8<=min(img.size) and max(img.size)<=4096):
            raise ValueError("画像は縦横8〜4096画素で指定してください")
        return np.asarray(img)


def source_map(g,mat):
    pbr = mat.get("pbrMetallicRoughness",{})
    ref = pbr.get("baseColorTexture",{})
    if not ref or ref.get("texCoord",0)!=0 or ref.get("extensions"):
        raise ValueError("変換を使わないUV0の色画像が必要です")
    if mat.get("extensions") or "normalTexture" in mat or "occlusionTexture" in mat or "metallicRoughnessTexture" in pbr:
        raise ValueError("既存の凹凸・陰影・質感や拡張がある材質は上書きできません")
    for k in ("roughnessFactor","metallicFactor"):
        v = pbr.get(k,1)
        if type(v) not in (int,float) or not 0<=v<=1:
            raise ValueError("粗さと金属度は0〜1です")
    return texture(g,ref)


def band(w,h,edge,width,fade):
    if edge in ("left","right"):
        return trim(w,edge,width,fade)[:1]
    if edge=="frame":
        v = trim(h,"both",width,fade)[:,:1]
        u = trim(w,"both",width,fade)[:,:1].T
        return np.maximum(u,v)
    return trim(h,edge,width,fade)[:,:1]


def tile(style,seed,thread):
    if style=="leather":
        return inlay.generate("leather",size=320,seed=seed,accent=thread)[0]
    return jacquard.generate(style,size=320,count=40,seed=seed,thread=thread)[0]


def decorate(image,pbr,maps,*,edge,width,fade,repeat,strength):
    h,w = image.shape[:2]
    weight = band(w,h,edge,width,fade)*strength
    # 横は指定した数で一周。縦は画素の間隔をそろえて、裾に柄の中心を置く。
    pitch = w/repeat
    if pitch<24:
        raise ValueError("模様1つに横24画素以上必要です")
    size = min(512,max(24,round(pitch)))
    x = ((np.arange(w)+.5)/pitch%1*size).astype(int)
    offset = (h-.5*width*h if edge=="bottom" else .5*width*h if edge=="top" else h*.5)
    y = (((np.arange(h)+.5-offset)/pitch+.5)%1*size).astype(int)
    def sample(key):
        a = Image.fromarray(maps[key]).resize((size,size),Image.Resampling.LANCZOS)
        return np.asarray(a)[y[:,None],x[None,:]].astype("f4")/255

    original = srgb_to_linear(image[:,:,:3].astype("f4")/255)
    dye = srgb_to_linear(sample("albedo"))
    # 用意済みの明暗を線形光のまま織り色へ移す。入力の透明度と材質係数は維持する。
    coverage = weight[...,None]
    rgb = original*(1-coverage)+dye*original*coverage
    painted = image.copy()
    painted[:,:,:3] = jacquard.byte(linear_to_srgb(rgb))
    normal = sample("normal")*2-1
    normal[:,:,:2] *= -coverage
    normal[:,:,2] = 1+(normal[:,:,2]-1)*weight
    normal /= np.maximum(1e-6,np.linalg.norm(normal,axis=2,keepdims=True))
    def channel(name,base):
        return jacquard.byte(base+(sample(name)-base)*weight)
    orm = np.dstack((channel("ao",1),channel("roughness",pbr.get("roughnessFactor",1)),
                     channel("metallic",pbr.get("metallicFactor",1))))
    return painted,jacquard.byte(normal*.5+.5),orm


def apply(source,output,materials,*,style="brocade",edge="bottom",width=.32,
          fade=.055,repeat=None,strength=.85,seed=0,thread=None):
    if style not in STYLES or edge not in EDGES:
        raise ValueError("材質名または縁の指定を確認してください")
    if type(strength) not in (int,float) or not 0<strength<=1:
        raise ValueError("強さは0より大きく1以下です")
    if repeat is not None and (type(repeat) is not int or not 1<=repeat<=128):
        raise ValueError("繰り返しは1〜128の整数です")
    if not isinstance(materials,(list,tuple)) or not 1<=len(materials)<=32 or not all(
            isinstance(s,str) and s.strip() for s in materials) or len(set(materials))!=len(materials):
        raise ValueError("材質名は重複なしで1〜32個指定してください")
    out = Path(output)
    if os.path.lexists(out):
        raise FileExistsError(out)
    g = am._load_glb(Path(source))
    am._check_container(g)
    targets = [am._find_target(g,name)[0] for name in materials]
    maps = tile(style,seed,thread)
    j,blob = deepcopy(g.j),bytearray(g.bin)
    records = []
    for index in targets:
        mat = j["materials"][index]
        image = source_map(g,mat)
        h,w = image.shape[:2]
        count = repeat or max(1,round(w/168))
        pbr = mat["pbrMetallicRoughness"]
        images = decorate(image,pbr,maps,edge=edge,width=width,fade=fade,
                          repeat=count,strength=strength)
        ids = am._append_maps(j,blob,[(key,am._encode_png(a))
                    for key,a in zip(("albedo","normal","orm"),images)])
        if len(blob)>am.MAX_GLB_BYTES:
            raise ValueError("追加後のGLBが読み込み上限を超えます")
        ref = pbr["baseColorTexture"]
        sampler = g.j["textures"][ref["index"]].get("sampler")
        if sampler is not None:
            j["samplers"][-1] = deepcopy(g.j["samplers"][am._index(sampler,len(g.j["samplers"]),"sampler")])
        pbr.update(baseColorTexture=dict(ref,index=ids["albedo"]),
                   metallicRoughnessTexture={"index":ids["orm"]},roughnessFactor=1,metallicFactor=1)
        mat.update(normalTexture={"index":ids["normal"]},occlusionTexture={"index":ids["orm"]})
        records.append(dict(name=mat["name"],index=index,size=[w,h],repeat=count,
                            changed=int(np.any(image!=images[0],axis=2).sum())))
    am._publish(out,j,bytes(blob))
    return dict(style=style,edge=edge,width=width,fade=fade,strength=strength,
                seed=seed,thread=thread,materials=records)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("output")
    p.add_argument("--material",action="append",required=True,dest="materials")
    p.add_argument("--style",choices=STYLES,default="brocade")
    p.add_argument("--edge",choices=EDGES,default="bottom")
    p.add_argument("--width",type=float,default=.32)
    p.add_argument("--fade",type=float,default=.055)
    p.add_argument("--repeat",type=int)
    p.add_argument("--strength",type=float,default=.85)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--thread",help="柄の色 #RRGGBB")
    print(json.dumps(apply(**vars(p.parse_args())),ensure_ascii=False))


if __name__=="__main__":
    main()
