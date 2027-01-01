# Copyright (c) 2026 Lida
"""局所的な三角形の分離。休止形の移動を各姿勢の頂点へ写して制約を解く。"""
import numpy as np


def piercing(edge,triangle,eps):
    """辺が面の内側を通る場合の辺上の割合と、面の縁までの距離。"""
    sides = np.roll(triangle,-1,axis=0)-triangle
    n = np.cross(sides[0],sides[1])
    length = np.linalg.norm(n)
    if length==0:
        return None
    n /= length
    a,b = (edge-triangle[0])@n
    if min(a,b)>=-eps or max(a,b)<=eps:
        return None
    t = a/(a-b)
    point = edge[0]+t*(edge[1]-edge[0])
    margin = np.min((np.cross(sides,point-triangle)@n)/np.linalg.norm(sides,axis=1))
    if margin>eps:
        return float(t),float(margin)


def tip_offsets(edge,tip,limit):
    """辺に沿う向き、高さ、法線の3軸で、自由端を辺に寄せる移動を標本化する。"""
    axis = edge[1]-edge[0]
    length = np.linalg.norm(axis)
    if not length:
        return np.empty((0,3))
    axis = axis/length
    r = tip-edge[0]
    up = r-(r@axis)*axis
    height = np.linalg.norm(up)
    if not height:
        return np.empty((0,3))
    up /= height
    # 同じ入力で同じ候補を得る。投影面積は元の2割を下限とする。
    a,b,c = (np.arange(1,16385)[:,None]*np.sqrt([2.,3.,5.])%1.).T
    d = (np.outer(2*a-1,axis)*min(limit,height)
         -np.outer(b,up)*min(limit,.8*height)
         +np.outer(2*c-1,np.cross(axis,up))*min(limit,.35*height))
    return d[np.linalg.norm(d,axis=1)<=limit]


def dot(a,b):
    return np.sum(a*b,axis=-1)


# 面法線2本、両方の三角から選んだ辺の組9通り。
_AXES = np.array([(0,1,0,2),(3,4,3,5)]+[
    (i,(i+1)%3,3+j,3+(j+1)%3) for i in range(3) for j in range(3)])


def separation(v):
    """最大の分離幅と6頂点での微分。幅が負のとき2つの三角形が重なる。"""
    i,j,k,l = _AXES.T
    e,f = v[:,j]-v[:,i],v[:,l]-v[:,k]
    n = np.cross(e,f)
    length = np.linalg.norm(n,axis=2)
    valid = length>1.e-18
    n /= np.where(valid,length,1.)[:,:,None]
    p = (v-v[:,:1]) @ n.swapaxes(1,2)
    a,b = p[:,:3],p[:,3:]
    plus = b.min(1)-a.max(1)
    minus = a.min(1)-b.max(1)
    r = np.arange(len(v))
    col = np.where(valid,np.maximum(plus,minus),-np.inf).argmax(1)
    sign = np.where(plus[r,col]>=minus[r,col],1.,-1.)
    direction = n[r,col]*sign[:,None]
    projection = p[r,:,col]*sign[:,None]
    x,y = projection[:,:3].argmax(1),3+projection[:,3:].argmin(1)
    diff = v[r,y]-v[r,x]
    gap = dot(diff,direction)
    grad = np.zeros_like(v)
    grad[r,x] = -direction
    grad[r,y] = direction
    # 分離軸自身も辺と一緒に回転する。
    t = (diff-gap[:,None]*direction)*(sign/np.maximum(length[r,col],1.e-18))[:,None]
    i,j,k,l = _AXES[col].T
    u,w = np.cross(f[r,col],t),np.cross(t,e[r,col])
    grad[r,i] -= u
    grad[r,j] += u
    grad[r,k] -= w
    grad[r,l] += w
    return gap,grad


def step(v,indices,rotation,tri,ti,tr,start,limit,margin,*,area_floor=.2,damping=.003):
    """各組の分離軸を現在の形で選び直し、共有点の3成分と投影面積の制約を同時に解く。"""
    d=np.vstack((start,np.zeros(3)))
    def at(base,ix,m):return base+(m@d[ix][...,None])[...,0]
    # 変形後の微分を休止形へ戻す。同じ頂点IDの角を足し、末尾の固定点を除く。
    def jac(g,ix,m):
        matrix=np.zeros((len(ix),len(d),3))
        np.add.at(matrix,(np.arange(len(ix))[:,None],ix),(g[...,None,:]@m)[...,0,:])
        return matrix[:,:-1].reshape(len(ix),-1)
    gap,g=separation(at(v,indices,rotation))
    c=jac(g,indices,rotation)
    edge=tri[:,1:]-tri[:,:1]
    n=np.cross(edge[:,0],edge[:,1])
    n/=np.maximum(np.sum(n*n,1)[:,None],1.e-30)
    T=at(tri,ti,tr)
    x,y=T[:,1]-T[:,0],T[:,2]-T[:,0]
    u,w=np.cross(y,n),np.cross(n,x)
    ratio=np.sum(np.cross(x,y)*n,axis=1)
    flip=jac(np.stack((-u-w,u,w),axis=1),ti,tr)*limit
    G=np.vstack((c,flip))
    err=np.r_[margin-gap,(area_floor-ratio)*limit]
    scale=np.maximum(1.,np.linalg.norm(G,axis=1))
    G/=scale[:,None];err/=scale
    delta=np.zeros_like(start.ravel())
    # 不足分だけを二乗し、増加する更新は刻みを半分にして試す。
    for _ in range(30):
        unmet=err-G@delta
        active=unmet>0.
        if not active.any():break
        A=G[active]
        update=np.linalg.solve(A.T@A+damping*np.eye(len(delta)),A.T@unmet[active]-damping*delta)
        alpha=1.
        def energy(u):
            return np.sum(np.maximum(err-G@u,0.)**2)+damping*(u@u)
        old=energy(delta)
        while alpha>.0001 and energy(delta+alpha*update)>=old:alpha*=.5
        delta+=alpha*update
        if np.max(abs(alpha*update))<1.e-10:break
    delta=delta.reshape(-1,3)
    d=start+delta*min(1.,.00022/max(np.linalg.norm(delta,axis=1).max(),1.e-12))
    return d*np.minimum(1.,limit/np.maximum(np.linalg.norm(d,axis=1),1.e-15))[:,None]
