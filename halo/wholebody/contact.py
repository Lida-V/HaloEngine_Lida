# Copyright (c) 2027 Lida
"""腕と胴・頭の自己接触。骨格座標、m。接近した区間だけ目的関数に加える。"""
import numpy as np


def dot(a, b):
    return (a*b).sum(-1)


def closest(a, b, c, d):
    """線分 AB と CD の最近点。平行、端点、長さ0も扱う。"""
    u, v, w = b-a, d-c, a-c
    uu, vv, uv = dot(u,u), dot(v,v), dot(u,v)
    uw, vw = dot(u,w), dot(v,w)
    det = uu*vv-uv*uv
    t = np.clip((uv*vw-vv*uw)/np.maximum(det,1e-24),0.,1.)
    t = np.where(det>1e-12*uu*vv,t,0.)
    r = np.clip((vw+uv*t)/np.maximum(vv,1e-24),0.,1.)
    t = np.clip((uv*r-uw)/np.maximum(uu,1e-24),0.,1.)
    return a+t[...,None]*u, c+r[...,None]*v


class Clearance:
    """各節に付けた丸棒の表面間距離。肩関節の周りは同じ胴の一部として除外。"""
    def __init__(self, b):
        rig, sh = b.rig, b.body.sh
        parts = []
        for side in "LR":
            arm, elbow, hand = [b.i[n+"."+side] for n in ("UpperArm","Forearm","Hand")]
            palm = (rig.T[rig.i["Hand."+side]]-rig.H[rig.i["Hand."+side]])*b.k
            zero = np.zeros(3)
            # 前腕の始点が肘。手は掌から指の付け根の先まで。開いた指先の判定は表示用の面で行う。
            parts.extend([("Elbow."+side,arm,.68*b.off[elbow],b.off[elbow],sh.limb["UpperArm"]),
                          ("Forearm."+side,elbow,zero,b.off[hand],sh.limb["Forearm"]),
                          ("Hand."+side,hand,zero,1.3*palm,1.1*sh.limb["Hand"])])
        self.pairs = []
        points, radii, soft, joints = [], [], [], []
        for label,i,a,z,r in parts:
            for name,p,q,radius in sh.trunk:
                j = b.i[name]
                self.pairs.append((label,name))
                joints.append((i,j))
                points.append((a,z,p*b.k-b.seat[j],q*b.k-b.seat[j]))
                radii.append((r+radius)*b.k)
                soft.append(.003 if name in ("Chest","UpperChest") else 0.)
        self.arm,self.body = np.array(joints).T
        self.offsets = np.array(points).transpose(1,0,2)
        self.radius = np.array(radii)
        self.soft = np.array(soft)

    def calibrate(self, st, touches, limit):
        """保持指定のコマでは胸の丸棒と実測した皮膚との位置差を補う。"""
        depth = self.distances(st)[0]
        self.soft = np.broadcast_to(self.soft,depth.shape).copy()
        for t in touches:
            if t.depth>limit:
                continue
            part,_,side = t.source.partition(".")
            key = t.source if part in ("Elbow","Forearm") else "Hand."+side
            for col,(label,body) in enumerate(self.pairs):
                if label==key and body in ("Chest","UpperChest"):
                    row = t.frame,col
                    # 測定した押し込みより深くなった分は再び罰する。
                    self.soft[row] = max(self.soft[row],depth[row])

    def distances(self, st):
        a,z,p,q = self.offsets
        i,j = self.arm,self.body
        A,B = closest(st.points(i,a),st.points(i,z),st.points(j,p),st.points(j,q))
        distance = np.linalg.norm(A-B,axis=-1)
        return self.radius-distance,A,B,distance

    def rows(self, st, want):
        depth,A,B,d = self.distances(st)
        sigma = .0008
        value = np.maximum(depth-self.soft,0.)/sigma
        if not want:
            return value,None
        f,k = np.nonzero(value>0)
        J = np.zeros((*value.shape,st.X.shape[-1]))
        if len(k):
            i,j = self.arm[k],self.body[k]
            n = (A[f,k]-B[f,k])/np.maximum(d[f,k,None],1e-12)
            n[d[f,k]<1e-12] = [1.,0.,0.]
            # 最近点が線分上を動く方向は法線に直交する。端では点が固定される。
            def project(ids, pt):
                row = np.einsum("fi,fij->fj",n,st.X[f,ids])
                row[np.arange(len(f))[:,None],3*ids[:,None]+np.arange(3)] += np.cross(pt-st.x[f,ids],n)
                return row
            J[f,k] = (project(j,B[f,k])-project(i,A[f,k]))/sigma
        return value,J

    def initial(self, b, rotation, p, h):
        """最初から最後まで腕が埋まる場合だけ、肩を支点に腕全体を外へ出してから解く。"""
        from .dynamics import State
        from ..move.tools import exp
        R = rotation.copy()
        for step in range(7):
            st = State(b,R,p,h,False)
            depth,A,B,d = self.distances(st)
            value = np.maximum(depth-self.soft,0.)
            if not step and not (value.min(0)>.001).any():
                break
            if value.max()<1e-6:
                break
            normal = (A-B)/np.maximum(d[...,None],1e-12)
            for side in "LR":
                ids = [b.i[key+"."+side] for key in ("UpperArm","Forearm","Hand")]
                cols = np.isin(self.arm,ids)
                arm = A[:,cols]-st.x[:,ids[0],None]
                G = np.cross(arm,normal[:,cols])*(value[:,cols,None]>0)/.0008
                GT = G.transpose(0,2,1)
                angle = np.linalg.solve(GT@G+200*np.eye(3),GT@(value[:,cols,None]/.0008))
                R[:,ids] = exp(angle[:,:,0])[:,None]@R[:,ids]
        return R

    def report(self, st):
        depth = self.distances(st)[0]
        rows = []
        for a in sorted(set(key for key,_ in self.pairs)):
            columns = np.flatnonzero([key==a for key,_ in self.pairs])
            sub = depth[:,columns]
            f,k = np.unravel_index(sub.argmax(),sub.shape)
            if sub[f,k]>0:
                rows.append(dict(source=a,target=self.pairs[columns[k]][1],step=int(f),
                                 mm=float(sub[f,k]*1000),steps=int((sub.max(1)>0).sum())))
        return dict(contacts=rows,over_mm=float(np.maximum(0.,depth-self.soft).max()*1000))
