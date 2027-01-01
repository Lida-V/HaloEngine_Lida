"""一次・二次四面体の小振幅振動。座標は物体ローカルm、密度kg/m³、弾性率Pa。"""
from functools import lru_cache
from itertools import permutations, product, combinations
from math import factorial, prod
import json
import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh
from ..sound import SR
from . import fields, num, vector


def block(size,cells):
    # 共有面の対角線をそろえて1セルを6個の四面体に割る。
    shape=np.array(cells)+1
    v=np.indices(shape).reshape(3,-1).T
    points=(v/np.array(cells)-.5)*size
    ids=np.arange(len(v)).reshape(shape)
    t=[]
    for base in product(*(range(n) for n in cells)):
        for order in permutations(range(3)):
            p=np.vstack([base,base+np.eye(3,dtype=int)[list(order)].cumsum(0)])
            t.append(ids[tuple(p.T)])
    return points,np.asarray(t)


def mesh(m,p):
    if "size" in m:
        if "points" in m or "tets" in m: raise ValueError(p+": size と points/tets は同時に指定できません")
        size=vector(m["size"],p+".size")
        cells=m.get("cells",[4,2,2])
        if min(size)<1e-5 or not isinstance(cells,list) or len(cells)!=3 or any(type(n)!=int or n<1 or n>48 for n in cells):
            raise ValueError(p+": 正の寸法と1〜48の整数分割を3軸分指定してください")
        if np.prod(np.array(cells)+1)>5000: raise ValueError(p+": 最大5000頂点")
        return block(size,cells)
    if "cells" in m: raise ValueError(p+": cells は size と一緒に指定してください")
    try:
        v=np.asarray(m.get("points"))
        t=np.asarray(m.get("tets"))
    except ValueError as exc: raise ValueError(p+": points / tets の列数を確認してください") from exc
    if (v.ndim!=2 or v.shape[1]!=3 or not 4<=len(v)<=5000 or v.dtype.kind not in "ifu" or
        not np.isfinite(v).all() or np.max(abs(v))>1e5 or t.ndim!=2 or t.shape[1]!=4 or
        t.dtype.kind not in "iu" or not 1<=len(t)<=30000 or t.min()<0 or t.max()>=len(v) or
        len(np.unique(t))!=len(v) or len(np.unique(np.sort(t),axis=0))!=len(t)):
        raise ValueError(p+": points は4〜5000点のxyz、tets は重複のない0始まりの四面体番号4列。孤立点は使えません")
    return v.astype(float),t.astype(int)


EDGES=np.array(list(combinations(range(4),2)))


def edge_nodes(v,t):
    edges,indices=np.unique(np.sort(t[:,EDGES],axis=2).reshape(-1,2),axis=0,return_inverse=True)
    if len(edges)+len(v)>5000:
        raise ValueError("elastic: 二次要素は辺の中点を含めて最大5000点。分割を減らしてください")
    return edges,len(v)+indices.reshape(-1,6)


def validate(m,p):
    fields(m,("points","tets","size","cells","density","young","poisson","fixed","count","decay","order"),p)
    if type(m.get("order",1))!=int or m.get("order",1) not in (1,2):
        raise ValueError(p+": order は1または2")
    for k,a,b in (("density",1,50000),("young",1e3,1e12),("poisson",-.95,.4999),("decay",.005,2)):
        num(m.get(k),p+"."+k,a,b)
    if type(m.get("count",16))!=int or not 1<=m.get("count",16)<=64: raise ValueError(p+".count: 1〜64")
    v,t=mesh(m,p)
    if m.get("order")==2: edge_nodes(v,t)
    f=m.get("fixed",[])
    if not isinstance(f,list) or any(type(i)!=int or not 0<=i<len(v) for i in f) or len(set(f))>=len(v):
        raise ValueError(p+".fixed: 固定する点の番号を配列で指定し、自由な点を残してください")
    if np.any(abs(np.linalg.det(v[t[:,1:]]-v[t[:,0,None]]))<1e-18):
        raise ValueError(p+": 体積のない四面体があります")


@lru_cache(maxsize=1)
def quadratic_mass():
    # 重心座標の単項式を体積で割った積分値。四次まで厳密に積分する。
    basis=[[(2,(i,i)),(-1,(i,))] for i in range(4)]+[[(4,tuple(pair))] for pair in EDGES]
    def integral(power):
        return 6*prod(factorial(power.count(i)) for i in range(4))/factorial(len(power)+3)
    return np.array([[sum(a*b*integral(i+j) for a,i in u for b,j in w)
                      for w in basis] for u in basis])


def matrices(v,t,m):
    # ひずみを対称勾配で表し、等方弾性体の要素剛性と整合質量を組み立てる。
    nu,E=m["poisson"],m["young"]
    mu=E/(2*(1+nu))
    lam=2*mu*nu/(1-2*nu)
    coords=v[t[:,:4]]
    vol=abs(np.linalg.det(coords[:,1:]-coords[:,:1]))/6
    G=np.linalg.inv(np.concatenate((np.ones((len(t),4,1)),coords),axis=2))[:,1:,:].transpose(0,2,1)
    I=np.eye(3)
    def stiffness(g):
        return (lam*np.einsum("nia,njb->niajb",g,g)+mu*np.einsum("nib,nja->niajb",g,g)
                +mu*np.einsum("nij,ab->niajb",g@g.transpose(0,2,1),I))
    if t.shape[1]==10:
        # 二次形状関数の勾配は一次。対称4点で勾配同士の積を積分する。
        a,b=EDGES.T
        K=0.
        for L in .25+(np.eye(4)-.25)/np.sqrt(5):
            middle=4*(L[a,None]*G[:,b]+L[b,None]*G[:,a])
            K=K+.25*stiffness(np.concatenate(((4*L[:,None]-1)*G,middle),axis=1))
        mass=quadratic_mass()
    else:
        K=stiffness(G)
        mass=(1+np.eye(4))/20
    width=3*t.shape[1]
    K=K.reshape(-1,width,width)
    M=m["density"]*np.kron(mass,I)
    dof=(3*t[:,:,None]+np.arange(3)).reshape(-1,width)
    rows,cols=np.broadcast_arrays(dof[:,:,None],dof[:,None,:])
    def assemble(a):
        return sparse.coo_matrix(((a*vol[:,None,None]).ravel(),(rows.ravel(),cols.ravel())),
                                 shape=(len(v)*3,)*2).tocsr()
    return assemble(K),assemble(M),float(vol.sum())


@lru_cache(maxsize=12)
def solve(description):
    m=json.loads(description)
    v,t=mesh(m,"elastic")
    fixed=np.isin(np.arange(len(v)),m.get("fixed",[]))
    order=m.get("order",1)
    if order==2:
        edges,ids=edge_nodes(v,t)
        fixed=np.r_[fixed,fixed[edges].all(axis=1)]
        t=np.column_stack((t,ids))
        v=np.vstack((v,v[edges].mean(1)))
    K,M,vol=matrices(v,t,m)
    free=np.repeat(~fixed,3)
    k=K[free][:,free]
    mass=M[free][:,free]
    count=m.get("count",16)
    n=k.shape[0]
    if n<=480:
        values,U=eigh(k.toarray(),mass.toarray(),subset_by_index=(0,min(n,count+6)-1))
    else:
        # 自由な剛体の零固有値から十分離して分解し、特異性による精度低下を防ぐ。
        values,U=eigsh(k,k=count+6,M=mass,sigma=-1.e7,which="LM",v0=np.random.default_rng(0).normal(size=n))
    freq=np.sqrt(np.maximum(values,0))/(2*np.pi)
    use=np.flatnonzero((freq>=20)&(freq<.44*SR))[:count]
    if not len(use): raise ValueError("elastic: 20〜21120 Hzに振動がありません。寸法、材質、分割を確認してください")
    U=U[:,use]
    KU=k@U
    residual=np.linalg.norm(KU-(mass@U)*values[use],axis=0)/np.maximum(1.e-15,np.linalg.norm(KU,axis=0))
    if max(residual)>1.e-4: raise ValueError("elastic: 固有値の残差が大きいため網目と拘束を確認してください")
    shapes=np.zeros((len(v)*3,len(use)))
    shapes[free]=U
    modes=shapes.reshape(len(v),3,-1)
    # 加振点の方向成分と表面の平均振幅でモードの放射強度を近似。
    faces=t[:,[[0,1,2],[0,1,3],[0,2,3],[1,2,3]]].reshape(-1,3)
    faces,num_faces=np.unique(np.sort(faces,axis=1),axis=0,return_counts=True)
    if max(num_faces)>2: raise ValueError("elastic: 3要素以上で共有された面があります")
    faces=faces[num_faces==1]
    tri=v[faces]
    normals=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    area=np.linalg.norm(normals,axis=1)
    sample=faces
    if order==2:
        # 二次三角形の面平均は3辺の中点の平均。端点の形状関数の面積積分は0。
        code=edges[:,0]*len(v)+edges[:,1]
        pairs=faces[:,[[0,1],[0,2],[1,2]]]
        sample=len(v)-len(edges)+np.searchsorted(code,pairs[:,:,0]*len(v)+pairs[:,:,1])
    q=np.einsum("fi,fim->fm",normals/area[:,None],modes[sample].mean(1))
    # 固有ベクトルの任意の符号を統一する。
    modes*=np.sign(U[np.argmax(abs(U),axis=0),np.arange(len(use))])
    radiation=np.sqrt(np.average(q**2,axis=0,weights=area))
    report=dict(order=order,vertices=len(v),tetrahedra=len(t),mass_kg=vol*m["density"],hz=freq[use].tolist(),
                residual=float(max(residual)),rigid_modes=int((freq<.1).sum()))
    return v,modes,radiation,report


def model(m):
    return solve(json.dumps(m,sort_keys=True))


def excitation(m,local,axis):
    v,shapes,radiation,report=model(m)
    j=int(np.argmin(np.linalg.norm(v-local,axis=1)))
    u=axis/np.linalg.norm(axis)
    f=np.asarray(report["hz"])
    weights=(u@shapes[j])*radiation/np.sqrt(f/f[0])
    # 全打点で同じ基準を使い、固定点では振動を出さない。
    ref=np.max(np.linalg.norm(shapes,axis=1)*radiation)
    return j,f,weights/max(1.e-12,ref)


def strike(m,local,axis):
    j,f,weights=excitation(m,np.asarray(local),np.asarray(axis))
    t=np.arange(round(min(4,m["decay"]*6)*SR))/SR
    out=np.zeros(len(t))
    for hz,a in zip(f,weights):
        out+=a*np.sin(2*np.pi*hz*t)*np.exp(-t*(hz/f[0])**.45/m["decay"])
    return (.24*out/np.sqrt(len(f))).astype(np.float32)
