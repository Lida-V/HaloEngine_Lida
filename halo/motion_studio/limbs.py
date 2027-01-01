# Copyright (c) 2026 Lida
"""MP23・24 共通。計算済みの姿勢（骨の回転 D・付け根の位置 P）を、枝ごと回す・動かす・2本の骨で届かせる。

どれも骨の長さを変えない。frames は連続でなくてもよいコマ番号の配列。
"""
from copy import copy
import numpy as np
from ..move.tools import exp,frame,log,mv,unit

HELPER = ("KneeBend","ElbowBend")


def clone(p):
    q = copy(p)
    q.D,q.P,q.w = p.D.copy(),p.P.copy(),dict(p.w)
    return q


def family(rig,bone):
    ids = {rig.i[bone]}
    for i,parent in enumerate(rig.p):
        if parent in ids:
            ids.add(i)
    return sorted(ids)


def helpers(rig,p,frames):
    """ひざ・ひじの間の補助の骨を、変えたコマだけ置き直す。"""
    ids = [rig.i[k+"."+sd] for sd in "LR" for k in HELPER if k+"."+sd in rig.i]
    if ids:
        part = p.D[:,frames]
        rig.helpers(part,{})
        for i in ids:
            p.D[i,frames] = part[i]


def turn(rig,p,bone,frames,R):
    """bone から先を、付け根のまわりに世界の回転 R (n,3,3) だけ回す。"""
    pivot = p.P[rig.i[bone],frames].copy()
    for i in family(rig,bone):
        p.P[i,frames] = pivot+mv(R,p.P[i,frames]-pivot)
        p.D[i,frames] = R@p.D[i,frames]
    helpers(rig,p,frames)


def shift(rig,p,bone,frames,v):
    for i in family(rig,bone):
        p.P[i,frames] += v


def hinge_axis(rig,D,upper,sd):
    """正の回転で曲がる向きの軸（ひざ・ひじ）。骨の枠から決める。"""
    if upper=="UpperLeg":
        return D[rig.i[upper+"."+sd]][...,:,1]
    return (-1 if sd=="L" else 1)*D[rig.i[upper+"."+sd]][...,:,2]


def two_bones(rig,p,A,B,C,sd,frames,target,reach=.9998):
    """付け根 A と末端 C の向きを保ち、C を target へ置く。曲がる向きは骨の枠に合わせる。戻り値は届かない量 (n,)。"""
    ia,ib,ic = (rig.i[n+"."+sd] for n in (A,B,C))
    a,b = np.linalg.norm(rig.H[ib]-rig.H[ia]),np.linalg.norm(rig.H[ic]-rig.H[ib])
    PA,PB,PC = (p.P[i,frames].copy() for i in (ia,ib,ic))
    v = target-PA
    far = np.linalg.norm(v,axis=1)
    L = np.clip(far,abs(a-b)+1e-4,(a+b)*reach)
    e,e0 = unit(v),unit(PC-PA)
    h = unit(hinge_axis(rig,p.D[:,frames],A,sd))
    bend = np.cross(e0,h)                       # 骨の枠から見た、関節が出る向き
    out = PB-PA-((PB-PA)*e0).sum(1)[:,None]*e0  # いま関節が出ている向き
    size = np.linalg.norm(out,axis=1)
    good = (size>.004*(a+b)) & ((out*bend).sum(1)>0)
    pole0 = np.where(good[:,None],unit(out),unit(bend))
    h0 = np.where(good[:,None],np.cross(pole0,e0),h)
    pole = pole0-(pole0*e).sum(1)[:,None]*e
    flat = np.linalg.norm(pole,axis=1)<1e-5
    pole = unit(np.where(flat[:,None],np.cross(e,h),pole))
    x = (a*a-b*b+L*L)/(2*L)
    K = PA+e*x[:,None]+pole*np.sqrt(np.maximum(a*a-x*x,0))[:,None]
    E = PA+e*L[:,None]
    h1 = np.cross(pole,e)
    Ra = frame(K-PA,h1)@frame(PB-PA,h0).swapaxes(-1,-2)
    Rb = frame(E-K,h1)@frame(PC-PB,h0).swapaxes(-1,-2)
    after,last = set(family(rig,B+"."+sd)),set(family(rig,C+"."+sd))
    for i in family(rig,A+"."+sd):
        x = p.P[i,frames]
        if i in last:
            p.P[i,frames] = x+(E-PC)
        elif i in after:
            p.P[i,frames] = K+mv(Rb,x-PB)
            p.D[i,frames] = Rb@p.D[i,frames]
        else:
            p.P[i,frames] = PA+mv(Ra,x-PA)
            p.D[i,frames] = Ra@p.D[i,frames]
    helpers(rig,p,frames)
    return np.abs(far-L)


def leg(rig,p,sd,frames,target):
    return two_bones(rig,p,"UpperLeg","LowerLeg","Foot",sd,frames,target)


def arm(rig,p,sd,frames,target):
    return two_bones(rig,p,"UpperArm","Forearm","Hand",sd,frames,target)


def fill(q,a,b,lo,hi):
    """a〜b コマの回転を、前後のコマとその前後の速さからなめらかに埋める。lo〜hi は使ってよいコマの範囲（両端を含む）。"""
    p0,p1 = q[a-1],q[b+1]
    h = b-a+2
    end = log(p0.T@p1)
    even = end/h
    def pace(i,j):
        if i<lo or j>hi:
            return even
        v = log(q[i].T@q[j])
        # 前後のコマも速すぎるときは、まっすぐつなぐ
        return v if np.degrees(np.linalg.norm(v))<25 else even
    m0,m1 = pace(a-2,a-1)*h,pace(b+1,b+2)*h
    t = ((np.arange(a,b+1)-a+1)/h)[:,None]
    return p0@exp((3*t**2-2*t**3)*end+(t**3-2*t**2+t)*m0+(t**3-t**2)*m1)


def fill_path(x,a,b,lo,hi):
    """位置を fill と同じ考えで埋める。"""
    h = b-a+2
    even = (x[b+1]-x[a-1])/h
    m0 = (x[a-1]-x[a-2] if a-2>=lo else even)*h
    m1 = (x[b+2]-x[b+1] if b+2<=hi else even)*h
    t = ((np.arange(a,b+1)-a+1)/h)[:,None]
    return (2*t**3-3*t**2+1)*x[a-1]+(t**3-2*t**2+t)*m0+(3*t**2-2*t**3)*x[b+1]+(t**3-t**2)*m1
