"""裾・毛先用の末端骨の受水。元の演技の上に小角の曲げだけを重ねる。"""
from copy import copy

import numpy as np
from scipy.spatial import ConvexHull

from ..move.tools import exp
from .contact import Contact


def envelope(points, minimum):
    """主軸方向の包絡楕円体。薄い面にも格子で検出できる厚みを持たせる。"""
    center = points.mean(0)
    _,_,axes = np.linalg.svd(points-center,full_matrices=False)
    local = (points-center)@axes.T
    low,high = np.percentile(local,[2,98],axis=0)
    i = np.arange(64)+.5
    z = i/32-1
    r = np.sqrt(1-z*z)
    sphere = np.stack([r*np.cos(i*2.4),r*np.sin(i*2.4),z],1)
    v = center+((low+high)/2+sphere*np.maximum((high-low)/2,minimum))@axes
    tri = ConvexHull(v).simplices.copy()
    a,b,c = v[tri].transpose(1,0,2)
    reverse = (np.cross(b-a,c-a)*(a-v.mean(0))).sum(1)<0
    tri[reverse] = tri[reverse,::-1]
    return v,tri


class Tips:
    def __init__(self, stage, plan, parts, radius=.018):
        """parts は (部品, 末端骨, 慣性 kg m², 固有振動数 Hz) の列。"""
        self.stage,self.plan = stage,plan
        self.groups = []
        rig = stage.rig
        used = set()
        faces = []
        for part,name,inertia,hz in parts:
            j = rig.i[name]
            if j in rig.p or j in used or not (inertia>0 and hz>0 and radius>0):
                raise ValueError("独立した末端骨と正の物性を指定してください")
            used.add(j)
            mesh = stage.base.parts[part]
            points = mesh.V[mesh.W[name]>.5]
            if len(points)<4:
                raise ValueError("受水面の頂点が不足しています")
            v,t = envelope(points,radius/stage.scale)
            faces.append(t+len(self.groups)*len(v))
            self.groups.append((j,v,inertia,2*np.pi*hz))
        self.faces = np.concatenate(faces)

    def frame(self,i,plan=None):
        p = self.plan if plan is None else plan
        matrices = self.stage.rig.matrices(p.D,p.P,i,p.root[i])
        return np.stack([v@matrices[j,:,:3].T+matrices[j,:,3] for j,v,_,_ in self.groups])

    def combine(self, legs, revised):
        """脚と閉じた末端の代理形状を一つの衝突入力にまとめる。"""
        faces = np.vstack([legs.faces,self.faces+len(legs.frame(0))])
        def sample(seconds):
            f = seconds*self.plan.fps
            i = int(f)
            v = self.frame(i,revised)
            if f-i>1e-6:
                v += (self.frame(i+1,revised)-v)*(f-i)
            return np.vstack([legs(seconds)[0],v.reshape(-1,3)]),faces
        return sample

    def bend(self, river, *, max_degrees=10., coverage=.2):
        """流水抵抗のモーメントで曲げる。静水圧は浸透する薄膜には加えない。"""
        p = self.plan
        if not 0<coverage<=1 or river.hz!=p.fps or river.last+1!=p.F or not 0<max_degrees<=30:
            raise ValueError("記録時刻または角度")
        revised = copy(p)
        revised.D = p.D.copy()
        vertices = np.stack([self.frame(i) for i in range(p.F)])
        velocity = np.gradient(vertices,1/p.fps,axis=0)
        angles = np.zeros((p.F,len(self.groups),3))
        wet = np.zeros(angles.shape[:2],int)
        omega = np.zeros_like(angles[0])
        n = max(1,int(np.ceil(max(240,4*max(g[3] for g in self.groups))/p.fps)))
        dt = 1/(p.fps*n)
        limit = np.radians(max_degrees)
        for i in range(p.F):
            contact = Contact(river,i/p.fps)
            u = vertices[i].reshape(-1,3)
            a0,b,c = u[self.faces].transpose(1,0,2)
            centers = (a0+b+c)/3
            vector = .5*np.cross(b-a0,c-a0)
            area = np.linalg.norm(vector,axis=1,keepdims=True)
            normal = vector/np.maximum(area,1.e-16)
            h,flow = contact.flow(centers)
            rel = flow-velocity[i].reshape(-1,3)[self.faces].mean(1)
            R = p.root[i,:3,:3]/self.stage.scale
            for k,(j,_,inertia,w) in enumerate(self.groups):
                ix = self.faces[:,0]//vertices.shape[2]==k
                wet[i,k] = (h[ix]>0).sum()
                anchor = p.root[i,:3,:3]@p.P[j,i]+p.root[i,:3,3]
                arm = centers[ix]-anchor
                weight = .5*997.*coverage*area[ix]*(h[ix,None]>0)
                v0,norm = rel[ix],normal[ix]
                a = angles[i,k]
                if i:
                    a[:] = angles[i-1,k]
                    for _ in range(n):
                        # 曲がる速度を流速から引く。代理面のうち受水する割合を指定。
                        speed = v0-np.cross(omega[k],arm)
                        force = weight*contact.resistance(speed,norm,1.,.015)
                        torque = np.cross(arm,force).sum(0)
                        omega[k] += dt*(torque/inertia-1.6*w*omega[k]-w*w*a)
                        a += dt*omega[k]
                        length = np.linalg.norm(a)
                        if length>limit:
                            a *= limit/length
                            omega[k] -= max(0.,omega[k]@a)*a/limit**2
                revised.D[j,i] = exp(R.T@a)@p.D[j,i]
        return revised,angles,wet
