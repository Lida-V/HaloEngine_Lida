# Copyright (c) 2027 Lida
"""球冠の各頂点で屈折後の肌を読む。反射は空と太陽、面光源の近似。"""
import numpy as np
from scipy.ndimage import map_coordinates
from ..core.geom import normals
from .surface import dot, unit


def transmitted(image, vp, pos):
    h,w = image.shape[:2]
    clip = pos @ vp[:3,:3].T + vp[:3,3]
    depth = np.maximum(.01,pos @ vp[3,:3]+vp[3,3])
    u,v = (clip[:,:2]/depth[:,None]).T
    uv = np.array([(1-v)*h/2-.5,(1+u)*w/2-.5])
    color = np.stack([map_coordinates(channel,uv,order=1,mode="nearest")
                      for channel in image.transpose(2,0,1)],1)/255
    return np.where(color<.04045,color/12.92,((color+.055)/1.055)**2.4)


def refract(view,normal,index=1.333):
    """空気→水。s,p偏光を平均したフレネル反射率。"""
    ci = np.clip(dot(view,normal),0,1)
    ct = np.sqrt(1-(1-ci**2)/index**2)
    rs = (ci-index*ct)/(ci+index*ct)
    rp = (index*ci-ct)/(index*ci+ct)
    return -view/index+(ci/index-ct)[:,None]*normal,(rs**2+rp**2)*.5


def sun(sky):
    y,p = np.radians([sky["sun_yaw"],sky["sun_pitch"]])
    return np.array([np.sin(y)*np.cos(p),-np.cos(y)*np.cos(p),np.sin(p)])


def concentration(delta,n,plane,light,tri,radius):
    # 太陽からの屈折光束を肌の接平面まで飛ばし、投影面積比で集光を近似。
    ray,f = refract(light,n)
    hit = -dot(ray,plane)
    t = dot(delta,plane)/np.maximum(hit,.01)
    dst = delta+ray*np.clip(t,0,3*radius)[:,None]
    a,b,c = tri.T
    src = np.abs(np.cross(delta[b]-delta[a],delta[c]-delta[a])@light)
    dst_area = abs(dot(np.cross(dst[b]-dst[a],dst[c]-dst[a]),plane[a]))
    lit = (hit>.01)&(t>=0)&(n@light>0)&(plane@light>0)
    flux = src*(1-f[a])*lit[a]
    def gather(x):
        return sum(np.bincount(j,x,len(n)) for j in (a,b,c))
    return np.clip(gather(flux)/np.maximum(gather(dst_area),1.e-16)-1,0,4)*lit


def liquid(part, centers, axis, radii, vp, eye, sky, image, art, normal=None,*,contact=False):
    v = part.V
    if normal is None: normal = normals(v,part.T)
    count = len(v)//len(centers)
    plane = np.repeat(axis,count,axis=0)
    delta = v-np.repeat(centers,count,axis=0)
    radius = np.maximum(1e-6,np.repeat(radii,count))
    view = unit(eye-v)
    cosine = np.clip(dot(view,normal),0,1)
    # 空気から水への屈折。滴の下の接平面で1回だけ交差を解く。
    through,fresnel = refract(view,normal)
    depth = np.maximum(0,dot(delta,plane))
    travel = np.minimum(depth/np.maximum(-dot(through,plane),.08),radius*2)
    base = transmitted(image,vp,v+art.lens*travel[:,None]*through)
    reflect = 2*cosine[:,None]*normal-view
    light = sun(sky)
    style = art.style
    env = (.23+.77*np.clip(.5+.5*reflect[:,2],0,1))[:,None]*[.62,.83,1.1]
    # 下縁の集光と接触線。明暗は法線・光源と視線に追従する。
    rim = np.clip(depth/radius,0,1)
    focus = concentration(delta,normal,plane,light,part.T,radius)*.24*art.shine
    trans = base*(.43+.46*rim)[:,None]+focus[:,None]*[.42,.48,.49]
    trans = trans*(1-.34*style)+style*np.array([.025,.16,.24])
    if contact:
        # 薄い縁に肌色を残し、反射は変形面で連続させる。
        trans = base*(.72+.19*rim)[:,None]+focus[:,None]*[.37,.48,.53]
        trans = trans*(1-.14*style)+style*np.array([.018,.059,.082])
        fresnel *= .56+.44*np.sqrt(rim)
    color = trans*(1-fresnel[:,None])+env*fresnel[:,None]
    spec = np.maximum(0,reflect@light)**50
    soft = np.maximum(0,reflect@unit([-.5,-.65,.65]))**16
    if contact:
        half = unit(view+unit([-.5,-.65,.65]))
        strip = np.maximum(0,dot(half,normal))**75
        soft = .48*soft+.88*strip
    color += art.shine*(spec*3.5+soft*1.55)[:,None]*[.96,.99,1.]
    return np.clip(color,0,4)


def gloss(part, vertices, thickness, vp, eye, sky, image, shine):
    """薄膜の反射。頂点の膜厚は隣り合う三角面から面積重みで戻す。"""
    from .filmflow import area_of
    area = area_of(vertices[part.T])
    def avg(x):
        return sum(np.bincount(j,x,len(vertices)) for j in part.T.T)
    h = avg(thickness*area)/np.maximum(1.e-15,avg(area))
    n = normals(vertices,part.T)
    view = unit(eye-vertices)
    strength = np.clip(shine*(1-np.exp(-h/30.e-6)),0,2)
    base = transmitted(image,vp,vertices)
    half = unit(view+sun(sky))
    highlight = np.maximum(0,dot(n,half))**88
    _,f = refract(view,n)
    spec = (.35*f+highlight*1.75)*strength
    part.col = np.clip(base*(1-.1*strength[:,None])+spec[:,None]*[.89,.95,1.],0,3)
    part.V = vertices+n*np.where(strength>1e-4,.000075,-.00025)[:,None]
