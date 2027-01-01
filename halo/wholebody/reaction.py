# Copyright (c) 2027 Lida
"""本人の胸と腕の接触に対する内部力。座標は骨格向き、単位は m、N。"""
from dataclasses import dataclass

import numpy as np

from .skeleton import skew


@dataclass(frozen=True)
class Touch:
    """元の姿勢で胸表面の点・外向き法線・押し込みを記録。"""
    frame: int
    source: str
    point: np.ndarray
    normal: np.ndarray
    depth: float


def segment(source):
    name,_,side = source.partition(".")
    if side not in ("L","R") or name not in (
            "Elbow","Forearm","Hand","Thumb","Index","Middle","Ring","Little"):
        raise ValueError("接触元は左右の肘・前腕・掌・指です")
    return ("Forearm" if name in ("Elbow","Forearm") else "Hand")+"."+side


def projection(a,b):
    return np.einsum("fi,fij->fj",a,b)


class Reaction:
    """接触点を節に固定し、反復中は胸に対する変位から法線力を更新する。

    押す方向だけのばね。剛性と有効半径は演出用の仮値。力の上限と深い貫通の
    診断を分ける。keep は意図した接触を維持する姿勢目標で、引張力ではない。
    """
    def __init__(self, ref, touches, stiffness, keep, limit, compliance=None):
        if not touches or not isinstance(keep,bool):
            raise ValueError("接触点を指定し、保持の有無は真偽値で指定してください")
        if not (0. <= stiffness < np.inf and 0.0001 <= limit <= .02):
            raise ValueError("接触剛性は有限の非負値、変形上限は0.1〜20mmです")
        self.k,self.limit,self.keep = stiffness,limit,keep
        b = ref.s
        self.chest = b.i["UpperChest"]
        names = set()
        for t in touches:
            if not isinstance(t.frame,(int,np.integer)) or not 0<=t.frame<ref.F:
                raise ValueError("接触コマが対象外です")
            if (t.frame,t.source) in names:
                raise ValueError("同じコマ・部位で接触点が重複しています")
            names.add((t.frame,t.source))
            if (np.shape(t.point)!=(3,) or np.shape(t.normal)!=(3,)
                    or not np.isfinite(t.point).all() or not 0.<t.depth<np.inf
                    or not np.isclose(np.linalg.norm(t.normal),1.,atol=1e-5)):
                raise ValueError("接触点、単位法線、正の押し込みを指定してください")
        self.count = len(touches)
        if keep:
            # 接触区間の端だけで軌道が折れると、1コマ前に指がめり込む。
            # 隣の短い区間は元の相対姿勢を保つだけで、反力は加えない。
            extra = []
            chest = self.chest
            for step in range(1,max(1,round(.10/ref.h))+1):
                for t in touches:
                    for frame in (t.frame-step,t.frame+step):
                        if 0<=frame<ref.F and (frame,t.source) not in names:
                            names.add((frame,t.source))
                            turn = ref.R[frame,chest]@ref.R[t.frame,chest].T
                            point = ref.x[frame,chest]+turn@(t.point-ref.x[t.frame,chest])
                            extra.append(Touch(frame,t.source,point,turn@t.normal,0.))
            touches = [*touches,*extra]
        self.compliance = np.zeros(len(touches))
        if compliance is not None:
            self.compliance[:self.count] = compliance
        self.names = [t.source for t in touches]
        self.f = f = np.array([t.frame for t in touches])
        self.i = i = np.array([b.i[segment(key)] for key in self.names])
        self.depth = np.array([t.depth for t in touches])
        self.radius = np.array([.045 if key.startswith(("Hand.","Elbow.","Forearm.")) else .018
                                for key in self.names])
        self.column = np.unique(self.names,return_inverse=True)[1].ravel()
        self.width = int(self.column.max()+1)
        x = np.array([t.point for t in touches])
        n = np.array([t.normal for t in touches])
        self.orientation = ref.R[f,self.chest].swapaxes(1,2)@ref.R[f,i]
        self.a = projection(x-ref.x[f,i],ref.R[f,i])
        self.c = projection(x-ref.x[f,self.chest],ref.R[f,self.chest])
        self.normal = projection(n,ref.R[f,self.chest])
        # 同一点で反対向きの力。腕と胸の共通の親には力もモーメントも残らない。
        path = b.path[i].astype(int)-b.path[self.chest].astype(int)
        self.row,self.joint = np.nonzero(path)
        self.sign = path[self.row,self.joint,None]

    def apply(self, st, net, tau, want):
        f,i,j = self.f,self.i,self.chest
        arm = np.einsum("fij,fj->fi",st.R[f,i],self.a)
        y = st.x[f,i]+arm
        chest = st.R[f,j]
        n = np.einsum("fij,fj->fi",chest,self.normal)
        z = np.einsum("fij,fj->fi",chest,self.c)
        diff = y-st.x[f,j]-z
        gap = (n*diff).sum(1)
        depth = self.depth-gap
        lateral = diff-n*gap[:,None]
        # 動いた点が元の面から外れたら、古い面の延長から力を受けない。
        fade = np.maximum(0.,1.-(lateral*lateral).sum(1)/self.radius**2)
        # 指と胸を直列に扱う。押し込み = 胸の圧縮 + 指のたわみ。
        # 法線に沿う変位だけなので、力の作用線は動かない。
        stiffness = self.k*fade**2
        denom = 1.+stiffness*self.compliance
        compression = np.clip(depth/denom,0.,self.limit)
        size = stiffness*compression
        size[self.count:] = 0.
        force = n*size[:,None]
        r,k = self.row,self.joint
        idx = (f[r],k)
        g = self.sign*force[r]
        lever = y[r]-st.x[idx]
        np.subtract.at(net,idx,g)
        np.subtract.at(tau,idx,np.cross(lever,g))
        skin_depth = depth-size*self.compliance
        result = dict(force=force,depth=skin_depth,point=y,lateral=np.linalg.norm(lateral,axis=1))
        if want:
            Y = st.X[f,i].copy()
            Y[np.arange(len(f))[:,None],:,3*i[:,None]+np.arange(3)] -= skew(arm).swapaxes(1,2)
            N = np.zeros_like(Y)
            N[:,:,3*j:3*j+3] = -skew(n)
            D = Y-st.X[f,j]
            D[:,:,3*j:3*j+3] += skew(z)
            gap_grad = projection(n,D)+projection(diff,N)
            fade_grad = -2*projection(lateral,D-gap[:,None,None]*N)/self.radius[:,None]**2
            active = ((depth>0.)&(depth<self.limit*denom))[:,None]
            size_grad = self.k*(2*(compression*fade)[:,None]*fade_grad
                                -active*fade[:,None]**2*gap_grad)
            size_grad /= np.where(active,denom[:,None],1.)
            size_grad[self.count:] = 0.
            G = n[:,:,None]*size_grad[:,None]+size[:,None,None]*N
            result["slope"] = (Y,G)
        # 深い重なりは解消し、軽い接触だけ必要なら保持する。
        target = np.minimum(self.depth,self.limit*(1.+self.k*self.compliance))
        error = gap-(self.depth-target)
        if not self.keep:
            error = np.maximum(skin_depth-self.limit,0.)
        residual = np.zeros((st.F,self.width,12 if self.keep else 1))
        residual[f,self.column,0] = error/.0004
        if want:
            grad = np.zeros((*residual.shape,Y.shape[-1]))
            grad[f,self.column,0] = (gap_grad if self.keep else
                                      (-gap_grad-self.compliance[:,None]*size_grad)
                                      *(skin_depth>self.limit)[:,None])/.0004
        if self.keep:
            # 1点だけを保つと前腕が接触点を中心に回転し、別の場所が胸に入る。
            # 胸から見た相対姿勢を弱く保つ。剛体回転には罰を与えない。
            inv = chest.swapaxes(1,2)
            rotation = st.R[f,i]
            angle = .012
            delta_rotation = inv@rotation-self.orientation
            for axis in range(3):
                sl = slice(3+3*axis,6+3*axis)
                residual[f,self.column,sl] = delta_rotation[:,:,axis]/angle
                if want:
                    block = (inv@skew(rotation[:,:,axis]))/angle
                    grad[f,self.column,sl,3*j:3*j+3] = block
                    for k in np.unique(i):
                        mask = i==k
                        grad[f[mask],self.column[mask],sl,3*k:3*k+3] = -block[mask]
            # 接線方向にもずれの許容幅を指定する。
            tang = np.cross(self.normal,np.eye(3)[np.abs(self.normal).argmin(1)])
            tang /= np.linalg.norm(tang,axis=1)[:,None]
            for col,axis in enumerate((tang,np.cross(self.normal,tang)),1):
                u = np.einsum("fij,fj->fi",chest,axis)
                residual[f,self.column,col] = (u*diff).sum(1)/.0004
                if want:
                    v = projection(u,D)
                    v[:,3*j:3*j+3] += np.cross(u,diff)
                    grad[f,self.column,col] = v/.0004
        result["rows"] = residual.reshape(st.F,-1)
        if want:
            result["jac"] = grad.reshape(st.F,-1,Y.shape[-1])
        return result

    def slopes(self, st, result, Q):
        """姿勢に対する、接触が要求トルクを変える分の微分。"""
        Y,G = result["slope"]
        r,k = self.row,self.joint
        idx = (self.f[r],k)
        lever = result["point"][r]-st.x[idx]
        change = skew(result["force"][r])@(Y[r]-st.X[idx])-skew(lever)@G[r]
        np.add.at(Q,idx,self.sign[:,:,None]*change)

    def report(self, result):
        forces = np.linalg.norm(result["force"][:self.count],axis=1)
        return dict(stiffness_N_m=self.k,hold=self.keep,peak_N=float(forces.max()),
                    contacts=[dict(frame=int(f),source=key,force_N=float(forces[q]),
                                   depth_mm=float(result["depth"][q]*1000),
                                   slide_mm=float(result["lateral"][q]*1000))
                              for q,(f,key) in enumerate(zip(self.f[:self.count],self.names))],
                    deep=bool((result["depth"][:self.count]>self.limit+.001).any()),
                    outside=bool((result["lateral"][:self.count]>=self.radius[:self.count]).any()))
