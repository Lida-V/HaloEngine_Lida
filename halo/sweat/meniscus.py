# Copyright (c) 2027 Lida
"""共通接触線の局所座標を、動く肌の接平面へ写す。"""
import numpy as np
from ..wetting.contact import shape
from .surface import unit


def frame(d,n,vertical):
    # 前進側は重力・慣性を面へ射影した方向。接線が消えた場合は基準の座標軸を保つ。
    tangent = d.interface.tangent
    moving = (d.free<=0)&(np.linalg.norm(tangent,axis=1)>1.e-6)
    up = vertical.copy()
    up[moving] = -unit(tangent[moving])
    return up,np.cross(up,n)


def conform(tree,points,n,x,y,r):
    """接平面上の点を肌の同じ側へ投影。近くの対向面へ吸着させない。"""
    footprint = points[:,None]+x+y
    axis = np.broadcast_to(n[:,None],footprint.shape)
    offset = np.minimum(.005,r*.72)[:,None]
    dist,triangle = tree.ray(footprint+axis*offset[:,:,None],-axis,maxd=.010)
    shift = offset-dist
    return np.where((triangle>=0)&(np.abs(shift)<offset),shift,0.)[:,:,None]*axis


def caps(d,base,p,n,right,up,real,shown,art):
    idx = np.flatnonzero(shown>=.00006)
    vertices = np.full((len(p),len(base),3),[0.,0.,-100.])
    if not len(idx): return vertices
    i = d.interface
    scale = shown[idx,None]/np.maximum(1.e-12,real[idx,None])
    # 芸術上の縦長表現と合体振動では、二つの横軸を逆比で変形。
    x,y,z = base.T
    X,Y,Z = shape(x,y,z,shown[idx,None],scale*d.height[idx,None],
                  i.front[idx,None],i.back[idx,None],i.stretch[idx,None])
    air = d.free[idx]>0
    if air.any():
        X[air],Y[air],Z[air] = (shown[idx[air],None]*k for k in (x,y,z))
    q = np.clip(d.oscillation[idx,None],-.32,.32)
    length = (1.+q)*(1.+.32*art.style*(~air[:,None]))
    X = (X/np.sqrt(length))[:,:,None]*right[idx,None]
    Y = (Y*length)[:,:,None]*up[idx,None]
    Z = (Z/np.sqrt(length))[:,:,None]*n[idx,None]
    out = p[idx,None]+X+Y+Z
    tree = getattr(d,"contact_tree",None)
    if tree and (~air).any():
        ids = idx[~air]
        out[~air] += conform(tree,p[ids],n[ids],X[~air],Y[~air],shown[ids])
    vertices[idx] = out
    return vertices


def transform(d,j,art):
    # PBF 再構築後の面積保存せん断。毛管平衡がすでに扱う重力偏りを二重加算しない。
    i = d.interface
    osc = np.clip(d.oscillation[j],-.32,.32)
    air = d.free[j]>0
    stretch = 0. if air else i.stretch[j]
    length = (1.+osc)*(1.+.38*stretch)*(1. if air else 1.+.32*art.style)
    M = np.diag([1/np.sqrt(length),length,1/np.sqrt(length)])
    if not air:
        f,b = np.radians(np.clip([i.front[j],i.back[j]],5,175))
        M[2,1] = -np.clip(.5*(1/np.tan(b)-1/np.tan(f)),-.8,.8)
    return M


def pendant(base,progress,oscillation,air):
    # 肌から垂れる1滴。z=+1を接触点、-1を下端として変形。接触円を残し離脱直前に絞る。
    if air:
        length = 1.+np.clip(oscillation,-.32,.32)
        return base*[1/np.sqrt(length),1/np.sqrt(length),length],0.
    z = base[:,2]
    neck = np.clip((z-.05)/.95,0,1)
    radius = 1.-(.22+.73*progress**4)*neck**1.6
    out = base.copy()
    out[:,:2] *= radius[:,None]
    out[:,2] += (.24+.97*progress**3)*neck**2
    # 同体積球の断面積積分。作画倍率を掛ける前の非圧縮性を保つ。
    jac = 1+2*(.24+.97*progress**3)*neck/.95
    factor = np.cbrt((2/3)/np.mean((1-z*z)*radius**2*jac))
    return out*factor,factor*(.82+1.08*progress**3)
