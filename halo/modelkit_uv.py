# Copyright (c) 2026 Lida
"""MC36。複数の画像座標を本体のPartへ変換。設計・GLBの点番号とUVを保つ。"""
import math

import numpy as np

from .core.geom import Material, Part
from .kit.maps import filtered, srgb

PAGE = 2048
MAX_FACES = (PAGE//8)**2


def chart(uv, side):
    # 法線用UVには平行移動と一様拡大のみ。接線と従法線の向き、長さの比を保つ。
    uv = uv-uv.min(axis=1,keepdims=True)
    span = uv.max(axis=(1,2))
    uv = uv/np.maximum(span[:,None,None],1e-20)
    edge = uv[:,1:]-uv[:,:1]
    bad = abs(np.linalg.det(edge))<1e-8
    uv[bad] = [[0,0],[1,0],[0,1]]
    return 1.5+(side-3)*uv,bad


def tiles(view,attrs,faces,refs):
    count = len(faces)
    columns = math.ceil(math.sqrt(count))
    rows = math.ceil(count/columns)
    # 入力画像上で一面が占める最大幅を基準にする。
    width = 8
    for ref in refs.values():
        tex = view.g.j["textures"][ref["index"]]
        hw = view.images[tex["source"]].shape[:2]
        coords = attrs['TEXCOORD_'+str(ref.get("texCoord",0))][faces].astype(float)
        width = max(width,math.ceil((np.ptp(coords,axis=1)*hw[::-1]).max())+4)
    side = min(PAGE//columns,128,width)
    extent = np.array([columns,rows])*side
    ref = refs.get("normal")
    if ref:
        coords = attrs['TEXCOORD_'+str(ref.get("texCoord",0))][faces].astype(float)
    else:
        coords = np.zeros((count,3,2))
    local,bad = chart(coords,side)
    order = np.arange(count)
    offsets = np.column_stack([order%columns,order//columns])*side
    uv = (local+offsets[:,None,:])/extent
    yy,xx = np.mgrid[:side,:side]
    pixels = np.column_stack([xx.ravel(),yy.ravel()])
    def batches():
        step = max(1,65536//len(pixels))
        for start in range(0,count,step):
            k = slice(start,start+step)
            points = pixels[None,:,:]+.5-local[k,:1]
            inv = np.linalg.inv(local[k,1:]-local[k,:1])
            st = points@inv
            bary = np.concatenate([1-st.sum(axis=2,keepdims=True),st],axis=2)
            # 空白・縁には最寄り側の色を延ばし、隣接タイルの混色を抑える。
            np.maximum(bary,0,out=bary)
            bary /= bary.sum(axis=2,keepdims=True)
            x,y = (offsets[k,None,:]+pixels).reshape(-1,2).T
            def sample(info,color=False,alpha=False):
                layer = attrs["TEXCOORD_"+str(info.get("texCoord",0))]
                pos = (bary@layer[faces[k]]).reshape(-1,2)
                return filtered(view.g,view.alphas if alpha else view.images,info,pos,color)
            yield (y,x),sample,np.repeat(bad[k],len(pixels))
    return uv,tuple(extent[::-1]),batches(),side,width


def material(view,attrs,faces,src,notes):
    p = src["pbrMetallicRoughness"]
    color = p["baseColorFactor"]
    mode = src.get("alphaMode","OPAQUE")
    mat = Material(src.get("name","材質"),tuple(color[:3]),alpha=color[3] if mode=="BLEND" else 1.,
                   double=src.get("doubleSided",False),vcol="COLOR_0" in attrs,
                   rough=p.get("roughnessFactor",1.),metal=p.get("metallicFactor",1.),
                   emit=max(src.get("emissiveFactor",[0.])),cutout=mode=="MASK")
    if "emissiveTexture" in src:
        notes.append(f"{mat.name} 本体の発光には係数の最大値を使用します")
    if mode=="BLEND":
        notes.append(f"{mat.name} 本体の半透明は材質の透明度を使用します")
    base,normal,mr,ao = (p.get("baseColorTexture"),src.get("normalTexture"),
                         p.get("metallicRoughnessTexture"),src.get("occlusionTexture"))
    refs = {k:r for k,r in zip(("base","normal","mr","ao"),(base,normal,mr,ao)) if r}
    if not refs:
        if mat.cutout:
            mat.visible = color[3]>=src.get("alphaCutoff",.5)
            mat.cutout = False
        return mat,None
    def image(info):
        return view.images[view.g.j["textures"][info["index"]]["source"]]
    layers = {r.get("texCoord",0) for r in refs.values()}
    def custom(info):
        tex = view.g.j["textures"][info["index"]]
        s = view.g.j["samplers"][tex["sampler"]] if "sampler" in tex else {}
        return any(s.get(key,10497)!=10497 for key in ("wrapS","wrapT")) or s.get("magFilter")==9728
    bake = len(layers)>1 or any(map(custom,refs.values()))
    if not bake:
        uv = attrs["TEXCOORD_"+str(next(iter(layers)))][faces]
        if base:
            mat.texture = image(base)
        if normal:
            mat.normal = image(normal)
        if mr or ao:
            h,w = np.max([image(i).shape[:2] for i in (mr,ao) if i],axis=0)
            mat.orm = np.full((h,w,3),255,np.uint8)
            for ref,channels in ((mr,slice(1,3)),(ao,slice(0,1))):
                if not ref:
                    continue
                if image(ref).shape[:2]==(h,w):
                    mat.orm[:,:,channels] = image(ref)[:,:,channels]
                else:
                    for y in range(0,h,64):
                        yy,xx = np.mgrid[y:min(h,y+64),:w]
                        xy = (np.column_stack([xx.ravel(),yy.ravel()])+.5)/[w,h]
                        data = filtered(view.g,view.images,ref,xy).reshape(-1,w,3)
                        mat.orm[y:y+64,:,channels] = np.rint(255*data[:,:,channels])
        if mat.cutout and base:
            alpha = view.alphas[view.g.j["textures"][base["index"]]["source"]]/255.
    else:
        uv,shape,batches,side,width = tiles(view,attrs,faces,refs)
        notes.append(f"{mat.name} 画像を三角形ごとに統合、1辺{side}画素（元の最大幅と余白 {width}）")
        if base:
            mat.texture = np.zeros((*shape,3),np.uint8)
            if mat.cutout:
                alpha = np.zeros(shape)
        if normal:
            mat.normal = np.zeros((*shape,3),np.uint8)
        if mr or ao:
            mat.orm = np.full((*shape,3),255,np.uint8)
        for ix,sample,bad in batches:
            if base:
                mat.texture[ix] = np.rint(255*srgb(sample(base,True)))
                if mat.cutout:
                    alpha[ix] = sample(base,alpha=True)
            if normal:
                data = sample(normal)
                data[bad] = [.5,.5,1]
                mat.normal[ix] = np.rint(255*data)
            if mr:
                mat.orm[ix+(slice(1,3),)] = np.rint(255*sample(mr)[:,1:])
            if ao:
                mat.orm[ix+(0,)] = np.rint(255*sample(ao)[:,0])
    if mat.cutout:
        if base:
            mask = alpha*color[3]>=src.get("alphaCutoff",.5)
            mat.texture = np.dstack([mat.texture,mask.astype(np.uint8)*255])
        else:
            mat.visible = color[3]>=src.get("alphaCutoff",.5)
            mat.cutout = False
    if ao and ao.get("strength",1)!=1:
        mat.orm[:,:,0] = np.rint(255+(mat.orm[:,:,0].astype(float)-255)*ao["strength"])
    if normal and normal.get("scale",1)!=1:
        n = 2*mat.normal.astype(float)/255-1
        n[:,:,:2] *= normal["scale"]
        n /= np.maximum(np.linalg.norm(n,axis=2,keepdims=True),1e-12)
        mat.normal = np.rint((n+1)*127.5).astype(np.uint8)
    return mat,uv


def convert(view,mesh,attrs,vertices,notes):
    mats,groups,slots,coords = [],[],[],[]
    for prim in mesh["primitives"]:
        from copy import deepcopy
        from .kit.maps import coordinates
        from .kit.exchange import TRANSFORM
        src = deepcopy(view.g.j["materials"][prim["material"]])
        local = dict(attrs)
        layers = {int(k[9:]):v for k,v in attrs.items() if k.startswith("TEXCOORD_")}
        for i,ref in enumerate([src["pbrMetallicRoughness"].get("baseColorTexture"),
                                src.get("normalTexture"),src.get("occlusionTexture"),
                                src["pbrMetallicRoughness"].get("metallicRoughnessTexture")]):
            if ref and TRANSFORM in ref.get("extensions",{}):
                local[f"TEXCOORD_{8+i}"] = coordinates(layers,ref)
                ref["texCoord"] = 8+i
                del ref["extensions"][TRANSFORM]
        tri = view.g.acc(prim["indices"]).reshape(-1,3)
        for start in range(0,len(tri),MAX_FACES):
            f = tri[start:start+MAX_FACES]
            m,uv = material(view,local,f,src,notes)
            groups.append(f)
            slots.append(np.full(len(f),len(mats)))
            mats.append(m)
            coords.append(uv)
    tri = np.vstack(groups)
    uv = attrs.get("TEXCOORD_0")
    ids = np.arange(len(vertices))
    if any(c is not None for c in coords):
        # 同じ元頂点でも材質やタイルの境界でUVが変わるときだけ分ける。
        corners = np.vstack([u if u is not None else np.zeros((*f.shape,2)) for u,f in zip(coords,groups)])
        uv = np.zeros((len(vertices),2))
        uv[tri] = corners
        if not np.array_equal(uv[tri],corners):
            unique,inverse = np.unique(np.column_stack([tri.ravel(),corners.reshape(-1,2)]),
                                       axis=0,return_inverse=True)
            ids = unique[:,0].astype(int)
            uv = unique[:,1:]
            tri = inverse.reshape(-1,3)
    remap = None if np.array_equal(ids,np.arange(len(vertices))) else ids
    part = Part(mesh.get("name"),vertices[ids],tri,mats,np.concatenate(slots),uv=uv,
                col=attrs["COLOR_0"][ids,:3] if "COLOR_0" in attrs else None,weld=remap)
    return part,remap
