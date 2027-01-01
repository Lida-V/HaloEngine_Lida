# Copyright (c) 2026 Lida
"""MC37。線形色の縮小画像、半球照明、平行光の影。"""
import numpy as np
from PIL import Image

from .maps import filtered,linear
from .raster import fragments

LIGHT = np.array([-.45,-.57,.685])
LIGHT /= np.linalg.norm(LIGHT)


def mip(view,ref,images,color,level):
    tex = view.g.j["textures"][ref["index"]]
    index = tex["source"]
    key = (index,images is view.alphas,color)
    if key not in view.mips:
        data = images[index].astype("f4")/255
        view.mips[key] = [linear(data) if color else data]
    levels = view.mips[key]
    while len(levels)<=level:
        last = levels[-1]
        h,w = last.shape[:2]
        def reduce(channel):
            return np.asarray(Image.fromarray(channel).resize((max(1,w//2),max(1,h//2)),Image.Resampling.BOX))
        levels.append(reduce(last) if last.ndim==2 else np.stack([reduce(c) for c in last.transpose(2,0,1)],axis=2))
    return levels[level]


def lookup(view,ref,tri,bary,xyz,images,color):
    tex = view.g.j["textures"][ref["index"]]
    sampler = view.g.j["samplers"][tex["sampler"]] if "sampler" in tex else {}
    filt = sampler.get("minFilter",9987)
    uv = view.coords(ref)[tri]
    point = np.einsum("ni,nij->nj",bary,uv)
    h,w = images[tex["source"]].shape[:2]
    a,b,c = xyz[tri,:2].transpose(1,0,2)
    u,v = (uv[:,1]-uv[:,0])*[w,h],(uv[:,2]-uv[:,0])*[w,h]
    x,y = b-a,c-a
    det = np.maximum(abs(x[:,0]*y[:,1]-x[:,1]*y[:,0]),1e-12)
    dx,dy = u*y[:,1:]-v*x[:,1:],v*x[:,:1]-u*y[:,:1]
    rho = np.sqrt(np.maximum((dx*dx).sum(1),(dy*dy).sum(1)))/det
    if filt in (9728,9729) or max(w,h)==1:
        lod = np.zeros(len(tri))
    else:
        lod = np.minimum(np.log2(np.maximum(rho,1)),int(np.log2(max(w,h))))
        if filt in (9984,9985):
            lod = np.rint(lod)
    shape = (len(tri),)+images[tex["source"]].shape[2:]
    result = np.zeros(shape)
    # 最も縮小した画素も上下の段を混ぜる。端数を切り捨てると色とアルファが暗くなる。
    for level in range(int(np.ceil(lod.max()))+1):
        weight = 1-abs(lod-level)
        for small in (False,True):
            k = np.flatnonzero((weight>0)&((rho>1)==small))
            if not len(k):
                continue
            data = mip(view,ref,images,color,level)
            nearest = filt in (9728,9984,9986) if small else sampler.get("magFilter",9729)==9728
            value = filtered(view.g,None,ref,point[k],source=data,nearest=nearest)
            result[k] += value*weight[k].reshape((-1,)+(1,)*(value.ndim-1))
    return result


def shadow_map(view,xyz,size,opaque):
    # 画面外からの影も含めて、平行光側の範囲を決める。
    side = min(1024,size*2)
    x = np.cross(LIGHT,[0,1,0])
    x /= np.linalg.norm(x)
    rot = np.column_stack([x,np.cross(x,LIGHT),LIGHT])
    p = xyz@rot
    span = max(1.e-9,np.ptp(p[:,:2],axis=0).max())
    p = (p-p.min(0))*((side-3)/span)+1
    a,b,c = p[view.tri].transpose(1,0,2)
    depth = np.full((side,side),-np.inf)
    normals = np.zeros_like(a)
    both = np.ones(len(a),bool)
    masks = np.array([m.get("alphaMode")=="MASK" for m in view.g.j["materials"]])[view.material]
    for x,y,z,f,u,v in fragments(a,b,c,normals,both,side,opaque|masks):
        keep = opaque[f].copy()
        for i,m in enumerate(view.g.j["materials"]):
            if m.get("alphaMode")!="MASK":
                continue
            k = np.flatnonzero(view.material[f]==i)
            t = view.tri[f[k]]
            weights = np.column_stack([1-u[k]-v[k],u[k],v[k]])
            pbr = m["pbrMetallicRoughness"]
            alpha = np.einsum("ni,ni->n",weights,view.opacity[t,0])*pbr["baseColorFactor"][3]
            ref = pbr.get("baseColorTexture")
            if ref:
                uv = np.einsum("ni,nij->nj",weights,view.coords(ref)[t])
                alpha *= filtered(view.g,view.alphas,ref,uv)
            keep[k] = alpha>=m.get("alphaCutoff",.5)
        np.maximum.at(depth,(y[keep],x[keep]),z[keep])
    return p,depth


def visibility(shadow,tri,weights,nl):
    p,depth = shadow
    points = np.einsum("ni,nij->nj",weights,p[tri])
    x,y = np.floor(points[:,:2]).astype(int).T
    x,y = x.clip(0,len(depth)-2),y.clip(0,len(depth)-2)
    u,v = points[:,0]-x,points[:,1]-y
    z = points[:,2]+1.45/np.maximum(nl[:,0],.15)
    def visible(i,j):
        return z>=depth[y+j,x+i]
    return (((1-u)*visible(0,0)+u*visible(1,0))*(1-v)+((1-u)*visible(0,1)+u*visible(1,1))*v)[:,None]
