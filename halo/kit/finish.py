# Copyright (c) 2026 Lida
"""制作机の精密表示。平行投影、固定の面光源近似、線形色での重ね合わせ。"""
import numpy as np
from PIL import Image

from .maps import filtered, linear, srgb
from .exchange import IOR,STRENGTH,UNLIT
from .light import LIGHT,lookup,shadow_map,visibility
from .raster import fragments, raster


def unit(x):
    return x/np.maximum(1e-15,np.linalg.norm(x,axis=-1,keepdims=True))


def dot(a,b):
    return np.sum(a*b,axis=-1,keepdims=True)


def shade(view, xyz, normals, smooth, faces, bary, shadow, tangent):
    rgb = np.empty((len(faces),3))
    alpha = np.ones(len(faces))
    for i,m in enumerate(view.g.j["materials"]):
        k = np.flatnonzero(view.material[faces]==i)
        if not len(k):
            continue
        f = faces[k]
        tri = view.tri[f]
        def interp(data):
            return np.einsum("ni,nij->nj",bary[k],data[tri])
        def tex(ref,color=False,images=None):
            images = view.images if images is None else images
            if shadow is not None:
                return lookup(view,ref,tri,bary[k],xyz,images,color)
            return filtered(view.g,images,ref,interp(view.coords(ref)),color)
        p = m["pbrMetallicRoughness"]
        factor = p["baseColorFactor"]
        base = interp(view.colors)*factor[:3]
        ref = p.get("baseColorTexture")
        if ref:
            base *= tex(ref,True)
        mode = m.get("alphaMode","OPAQUE")
        if mode!="OPAQUE":
            a = factor[3]*interp(view.opacity)[:,0]
            if ref:
                a *= tex(ref,images=view.alphas)
            alpha[k] = a>=m.get("alphaCutoff",.5) if mode=="MASK" else a.clip(0,1)

        ext = m.get("extensions",{})
        if UNLIT in ext:
            rgb[k] = base
            continue
        n = normals[f].copy()
        if smooth is not None:
            s = interp(smooth)
            n = np.where(dot(s,s)>1e-12,unit(s)*np.where(dot(s,n)<0,-1,1),n)
        if "normalTexture" in m:
            ref = m["normalTexture"]
            uv = view.coords(ref)[tri]
            u,v = uv[:,1]-uv[:,0],uv[:,2]-uv[:,0]
            det = (u[:,0]*v[:,1]-u[:,1]*v[:,0])[:,None]
            a,b,c = xyz[tri].transpose(1,0,2)
            t = ((b-a)*v[:,1:]-(c-a)*u[:,1:])*np.sign(det)
            t = unit(t-n*dot(n,t))
            bit = -np.cross(n,t)*np.sign(det)
            if tangent is not None:
                ts = interp(tangent)
                tangent_ok = abs(ts[:,3:])>.1
                t = np.where(tangent_ok,unit(ts[:,:3]-n*dot(n,ts[:,:3])),t)
                bit = np.where(tangent_ok,-np.cross(n,t)*np.sign(ts[:,3:]),bit)
                det = np.where(tangent_ok,1,det)
            local = 2*tex(ref)-1
            local[:,:2] *= ref.get("scale",1)
            mapped = t*local[:,:1]+bit*local[:,1:2]+n*local[:,2:]
            n = np.where((abs(det)>1e-12)&(dot(mapped,mapped)>1e-12),unit(mapped),n)

        rough = np.full((len(k),1),p.get("roughnessFactor",1.),float)
        metal = np.full_like(rough,p.get("metallicFactor",1.))
        if "metallicRoughnessTexture" in p:
            mr = tex(p["metallicRoughnessTexture"])
            rough *= mr[:,1:2]
            metal *= mr[:,2:]
        ao = 1
        if "occlusionTexture" in m:
            ref = m["occlusionTexture"]
            ao = 1+ref.get("strength",1)*(tex(ref)[:,:1]-1)
        # GGX、Smithの可視性、Schlick反射。最低幅は確認灯の広がり。
        light = LIGHT
        half = unit(light+[0,0,1])
        nl = dot(n,light).clip(0,1)
        nv = n[:,2:].clip(.001,1)
        nh = dot(n,half).clip(0,1)
        a2 = np.maximum(rough,.18)**4
        d = a2/(np.pi*(1+nh*nh*(a2-1))**2)
        vis = .5/np.maximum(1e-9,nl*np.sqrt(nv*nv*(1-a2)+a2)+nv*np.sqrt(nl*nl*(1-a2)+a2))
        ior = ext.get(IOR,{}).get("ior",1.5)
        f0 = ((ior-1)/(ior+1))**2*(1-metal)+base*metal
        fresnel = f0+(1-f0)*(1-half[2])**5
        diffuse = base*(1-metal)*(1-fresnel)
        value = nl*(.88*diffuse+2.6*d*vis*fresnel)
        ambient = .24
        if shadow is not None:
            value *= visibility(shadow,tri,bary[k],nl)
            # 上半球は青みのある空、下半球は地面からの反射光。
            sky = .5-.5*n[:,1:2]
            ambient = (1-sky)*[.18,.14,.11]+sky*[.24,.31,.40]
        value += ao*(ambient*diffuse+(.47-.24*rough)*f0)
        emit = np.array(m.get("emissiveFactor",[0,0,0]))
        if "emissiveTexture" in m:
            emit = emit*tex(m["emissiveTexture"],True)
        rgb[k] = value+emit*ext.get(STRENGTH,{}).get("emissiveStrength",1)
    return rgb,alpha


def render(view,pose,basis,xyz,normals,size,pixels,depth,bary,quality=True):
    mats = view.g.j["materials"]
    both = np.array([m.get("doubleSided",False) for m in mats])[view.material]
    opaque = np.array([m.get("alphaMode","OPAQUE")=="OPAQUE" for m in mats])[view.material]
    smooth = getattr(pose,"normals",None)
    if smooth:
        smooth = np.vstack([smooth.get(k,np.zeros_like(v)) for k,v in pose.items()]) @ basis
    else:
        smooth = None
    a,b,c = xyz[view.tri].transpose(1,0,2)
    tangent = None
    if getattr(pose,"tangents",None):
        tangent = np.vstack([pose.tangents.get(k,np.zeros((len(v),4))) for k,v in pose.items()])
        tangent[:,:3] = tangent[:,:3]@basis
    shadow = shadow_map(view,xyz,size,opaque) if quality else None
    raw = normals.copy()
    raster(a,b,c,normals,both,size,pixels,depth,bary,opaque)
    rgb = np.empty((size*size,3))
    rgb[:] = linear(np.array([238,241,244])/255.)
    hits = np.flatnonzero(pixels.ravel()>=0)
    for start in range(0,len(hits),65536):
        ix = hits[start:start+65536]
        rgb[ix],_ = shade(view,xyz,normals,smooth,pixels.ravel()[ix],bary.reshape(-1,3)[ix],shadow,tangent)

    # 不透明面より手前の透過層のみを深度順に合成。面選択は寄与した最前面。
    layers = []
    total = 0
    if not opaque.all():
        for x,y,z,f,u,v in fragments(a,b,c,raw,both,size,~opaque):
            k = z>depth[y,x]
            total += int(k.sum())
            if total>4000000:
                raise ValueError("透過層が多すぎます。倍率を下げてください")
            if k.any():
                layers.append((y[k]*size+x[k],z[k],f[k],u[k],v[k]))
    if layers:
        ix,z,f,u,v = map(np.concatenate,zip(*layers))
        order = np.lexsort((-f,z,ix))
        ix,z,f,u,v = (x[order] for x in (ix,z,f,u,v))
        # 同じ材質の共有辺では同じ面積を二度重ねない。
        first = np.r_[True,(np.diff(ix)!=0)|(abs(np.diff(z))>1e-9)|(np.diff(view.material[f])!=0)]
        ix,f,u,v = (x[first] for x in (ix,f,u,v))
        rank = np.arange(len(ix))
        rank -= np.maximum.accumulate(np.where(np.r_[True,np.diff(ix)!=0],rank,0))
        order = np.argsort(rank,kind="stable")
        offset = 0
        for count in np.bincount(rank):
            ids = order[offset:offset+count]
            offset += count
            for start in range(0,len(ids),65536):
                k = ids[start:start+65536]
                w = np.column_stack([1-u[k]-v[k],u[k],v[k]])
                color,opacity = shade(view,xyz,normals,smooth,f[k],w,shadow,tangent)
                loc = ix[k]
                rgb[loc] += (color-rgb[loc])*opacity[:,None]
                pixels.ravel()[loc[opacity>0]] = f[k[opacity>0]]
    image = np.rint(255*srgb(rgb)).astype(np.uint8).reshape(size,size,3)
    return Image.fromarray(image),pixels
