# Copyright (c) 2027 Lida
"""握った物の並進荷重と、指ごとの静止摩擦で支えられる範囲。"""
import numpy as np
from scipy.optimize import linprog
from ..move.tools import ss,unit
from .dynamics import UPWARD
from .skeleton import skew
from .fingers import DIGITS


def balance(at,n,center,force,friction):
    """各接触で物へ加える力。摩擦円錐を内接12角錐で近似して法線力の合計を最小化。"""
    if not len(n):
        return None
    axis = np.eye(3)[np.abs(n).argmin(1)]
    u = unit(np.cross(n,axis))
    v = np.cross(n,u)
    a = np.arange(12)*np.pi/6
    rays = -n[:,None]+friction*(u[:,None]*np.cos(a[:,None])+v[:,None]*np.sin(a[:,None]))
    torque = np.cross(at[:,None]-center,rays)
    A = np.concatenate((rays,torque*50.),axis=2).reshape(-1,6).T
    sol = linprog(np.ones(A.shape[1]),A_eq=A,b_eq=np.r_[force,np.zeros(3)],method="highs")
    if not sol.success:
        return None
    return (rays*sol.x.reshape(len(n),-1,1)).sum(1),float(sol.fun)


class Payload:
    """指定重心の質点。台から手へ渡る割合を入力コマで決め、姿勢ごとに慣性力も解く。"""
    def __init__(self,body,side,report,drive,wrist,*,kg,friction,squeeze_N,offset_m=(0.,0.,0.)):
        if (not 0 < kg < np.inf or not 0 <= friction < np.inf or not 0 <= squeeze_N < np.inf
                or np.shape(offset_m)!=(3,) or not np.isfinite(offset_m).all()):
            raise ValueError("物の質量、摩擦係数、握力上限と重心の指定を確認してください")
        self.side,self.k = side,body.i["Hand."+side]
        self.joints = np.flatnonzero(body.path[self.k])
        self.kg,self.mu,self.limit = kg,friction,squeeze_N
        self.at = np.array(report["center_m"])+offset_m
        self.pts = np.array(report["point_m"])
        self.n = np.array(report["normal"])
        gaps = np.stack([report["gap_mm"][name] for name in (*DIGITS,"Hand")],axis=1)
        self.active = (gaps<=.75)&(gaps>=-.001)
        # 親指と他の2指以上。触れる前・解放後・深い貫通時は物の荷重を加えない。
        grasped = self.active[:,0]&(self.active[:,1:5].sum(1)>=2)&(gaps.min(1)>=-.001)
        self.request = ss(.88,1.,np.asarray(drive))
        self.share = self.request*grasped
        self.short = (self.request>0.)&~grasped
        self.static = [None]*len(wrist)
        # 入力姿勢で重さを支えられる割合までに制限。最終の加速度込みの再検査は report。
        for f in np.flatnonzero(self.share):
            sol = self.distribute(f,wrist[f].T@UPWARD*(kg*self.share[f]))
            if sol is not None:
                self.static[f] = sol[1]
            if sol is None or sol[1]>self.limit:
                self.share[f] *= 0. if sol is None else self.limit/sol[1]
                self.short[f] = True

    def distribute(self,f,force):
        use = self.active[f]
        return balance(self.pts[f,use],self.n[f,use],self.at,force,self.mu)

    def sample(self,u):
        self.mass = self.kg*np.interp(u,np.arange(len(self.share)),self.share)

    def forces(self,st):
        z = st.x[:,self.k]+st.R[:,self.k]@self.at
        a = np.zeros_like(z)
        a[1:-1] = np.diff(z,n=2,axis=0)/st.h**2
        return z,self.mass[:,None]*(a+UPWARD)

    def apply(self,st,want):
        z,force = self.forces(st)
        j,k = self.joints,self.k
        arm = z[:,None]-st.x[:,j]
        st.force[:,j] += force[:,None]
        st.tau[:,j] += np.cross(arm,force[:,None])
        if not want:
            return
        Z = st.X[:,k].copy()
        Z[:,:,3*k:3*k+3] -= skew(st.R[:,k]@self.at)
        for offset,(S,Q) in zip((-1,0,1),st.slope):
            A = np.roll(Z,-offset,axis=0)*self.mass[:,None,None]/st.h**2
            if offset==0:
                A *= -2.
                Q[:,j] -= skew(force[:,None])@(Z[:,None]-st.X[:,j])
            A[[0,-1]] = 0.
            S[:,j] += A[:,None]
            Q[:,j] += skew(arm)@A[:,None]

    def finger_moments(self,x,forces):
        """接触点に最も近い節までの関節にかかる反力のモーメント。手首基準。"""
        from .grip import Hand
        b = x.body.b
        h = Hand(b.rig,b.k,self.side)
        a,z = h.points(h.read(x.G))
        a,z = a@h.flip,z@h.flip
        arm = self.pts[:,:5,None]-a
        v = z-a
        t = np.clip((arm*v).sum(-1)/(v*v).sum(-1),0.,1.)
        segment = np.linalg.norm(arm-t[...,None]*v,axis=-1).argmin(2)
        torque = np.cross(arm,-forces[:,:5,None])
        torque[np.arange(3)>segment[...,None]] = 0.
        return {d:np.linalg.norm(torque[:,i],axis=-1).tolist() for i,d in enumerate(DIGITS)}

    def report(self,x):
        st = x.fine["st"]
        z,force = self.forces(st)
        R = st.R[::x.step,self.k]
        load = force[::x.step]
        pressure = [0.]*len(R)
        forces = np.zeros_like(self.pts)
        failed = np.zeros(len(R),bool)
        for f in np.flatnonzero(self.share):
            sol = self.distribute(f,R[f].T@load[f])
            if sol is None:
                failed[f] = True
                pressure[f] = None
            else:
                forces[f,self.active[f]],pressure[f] = sol
                failed[f] = pressure[f]>self.limit+1.e-6
        tau = np.cross(z[:,None]-st.x[:,self.joints],force[:,None])
        moments = {st.s.names[k]:np.linalg.norm(t[::x.step],axis=1).tolist()
                   for k,t in zip(self.joints,tau.swapaxes(0,1))}
        return dict(kg=float(self.kg),friction=float(self.mu),squeeze_N=float(self.limit),
                    center_m=self.at.tolist(),share=self.share.tolist(),reaction_N=(-load).tolist(),
                    moment_Nm=moments,static_required_N=self.static,required_N=pressure,
                    finger_moment_Nm=self.finger_moments(x,forces),digit_force_N=forces.tolist(),
                    limited=np.flatnonzero(self.short).tolist(),slip_risk=np.flatnonzero(failed).tolist())
