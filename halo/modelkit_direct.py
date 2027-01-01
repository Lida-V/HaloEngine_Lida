# Copyright (c) 2026 Lida
"""MC37。CPUで変形済みのPartに5組の画像座標を付ける。画像は原寸で上下に並べる。"""
import numpy as np

from .core.geom import Material,Part
from .kit.exchange import UNLIT,STRENGTH
from .kit.maps import coordinates


def pair(top,bottom):
    h,w = top.shape[:2]
    y,x = bottom.shape[:2]
    if max(w,x,h+y)>16384:
        raise ValueError("原寸画像が描画上限を超えます。互換表示は ModelReplay(...,compat=True)")
    out = np.full((h+y,max(w,x),top.shape[2]),255,np.uint8)
    out[:h,:w] = top
    out[h:,:x] = bottom
    return out


def material(view,source):
    p = source["pbrMetallicRoughness"]
    c = p["baseColorFactor"]
    mode = source.get("alphaMode","OPAQUE")
    ext = source.get("extensions",{})
    m = Material(source.get("name","材質"),tuple(c[:3]),rough=p.get("roughnessFactor",1),
                 metal=p.get("metallicFactor",1),ink=0,vcol=True,role="flat" if UNLIT in ext else "cloth",
                 double=source.get("doubleSided",False),cutout=mode=="MASK",shadow=mode!="BLEND",alpha=c[3] if mode=="BLEND" else 1.)
    refs = [p.get("baseColorTexture"),source.get("normalTexture"),p.get("metallicRoughnessTexture"),
            source.get("occlusionTexture"),source.get("emissiveTexture")]
    def pixels(ref,rgba=False):
        if not ref:
            return np.full((1,1,4 if rgba else 3),255,np.uint8)
        i = view.g.j["textures"][ref["index"]]["source"]
        return np.dstack([view.images[i],view.alphas[i]]) if rgba else view.images[i]
    def flags(ref):
        if not ref:
            return 0
        t = view.g.j["textures"][ref["index"]]
        s = view.g.j["samplers"][t["sampler"]] if "sampler" in t else {}
        def wrap(axis):
            return {33071:1,33648:2}.get(s.get(axis),0)
        return wrap("wrapS")+4*wrap("wrapT")+16*(s.get("magFilter")==9728)
    base,n,mr,ao,e = refs
    albedo,emit = pixels(base,True),pixels(e,True)
    rough,occ = pixels(mr),pixels(ao)
    m.texture = pair(albedo,emit)
    if n:
        m.normal = pixels(n)
    if mr or ao:
        m.orm = pair(rough,occ)
    factors = np.array(source.get("emissiveFactor",[0]*3))*ext.get(STRENGTH,{}).get("emissiveStrength",1)
    m.model_maps = dict(mode=mode,alpha=c[3],threshold=source.get("alphaCutoff",.5),
                        emission=factors,base=albedo.shape[1::-1],mr=rough.shape[1::-1],
                        ao=occ.shape[1],emit=emit.shape[1],strength=(ao or {}).get("strength",1),
                        scale=(n or {}).get("scale",1),wrap=[flags(r) for r in refs])
    return m,refs


def constants(m,p):
    d = m.model_maps
    p[3] = d["threshold"]
    p[16:19] = d["emission"]
    p[19] = sum(k<<(5*i) for i,k in enumerate(d["wrap"][:3]))
    p[20] = {"OPAQUE":4,"MASK":5,"BLEND":6}[d["mode"]]
    p[22] = d["alpha"]
    p[24:27] = [*d["base"],d["strength"]]
    p[28:31] = [*d["mr"],d["ao"]]
    p[33:35] = [d["emit"],d["wrap"][3]+32*d["wrap"][4]]
    p[38] = d["scale"]


def vertex(part,a):
    # 変形済みの点なので、骨番号・重み・輪郭用法線の領域をUVに使用。VTXの大きさは共通。
    uv = part.model_uv
    a["ink"] = -37
    a["w"] = uv[:,:4]
    a["sn"] = uv[:,4:7]
    a["j"] = np.ascontiguousarray(uv[:,7],dtype="<f4").view("u1").reshape(-1,4)
    a["c"][:,3] = part.model_alpha
    if getattr(part,"model_normals",None) is not None:
        a["n"] = part.model_normals


def convert(view,mesh,attrs,vertices,notes):
    layers = {int(k[9:]):v for k,v in attrs.items() if k.startswith("TEXCOORD_")}
    colors = attrs.get("COLOR_0",np.ones((len(vertices),4)))
    mats,groups,slots = [],[],[]
    parts = mesh["primitives"]
    uv = np.zeros((len(vertices),10),np.float32)
    used = np.zeros(len(vertices),bool)
    extra,coords = [],[]
    offset = len(vertices)
    for i,prim in enumerate(parts):
        f = view.g.acc(prim["indices"]).reshape(-1,3).astype(int)
        m,refs = material(view,view.g.j["materials"][prim["material"]])
        ids,indices = np.unique(f,return_inverse=True)
        layer = np.column_stack([coordinates(layers,r)[ids] if r else np.zeros((len(ids),2)) for r in refs]).astype("f4")
        split = used[ids] & np.any(layer!=uv[ids],axis=1)
        uv[ids[~split]] = layer[~split]
        used[ids] = True
        if split.any():
            extra.append(ids[split])
            coords.append(layer[split])
            ids[split] = offset+np.arange(split.sum())
            offset += int(split.sum())
        groups.append(ids[indices].reshape(-1,3))
        mats.append(m)
        slots.append(np.full(len(f),i))
    ids = np.concatenate([np.arange(len(vertices)),*extra])
    uv = np.vstack([uv,*coords])
    part = Part(mesh.get("name"),vertices[ids],np.vstack(groups),mats,np.concatenate(slots),
                uv=uv[:,:2],col=colors[ids,:3],weld=ids)
    part.model_uv = uv[:,2:]
    part.model_alpha = colors[ids,3] if colors.shape[1]==4 else np.ones(len(ids))
    return part,ids
