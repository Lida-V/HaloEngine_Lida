"""演技で解いた骨格から、左右の靴と下腿の閉じた衝突面を作る。"""
import numpy as np
from scipy.spatial import ConvexHull


class Legs:
    def __init__(self, stage, plan, parts):
        self.stage, self.plan = stage, plan
        self.groups = []
        faces = []
        offset = 0
        for side in ("L","R"):
            for bone in ("Foot","LowerLeg"):
                names = [bone+"."+side]
                if bone=="Foot":
                    names.append("Toes."+side)
                clouds = []
                for key in parts:
                    part = stage.base.parts[key]
                    weights = sum((part.W[name] for name in names if name in part.W),
                                  np.zeros(len(part.V)))
                    clouds.append(part.V[weights>.42])
                points = np.concatenate(clouds)
                if len(points)<4:
                    raise ValueError("衝突面の重み不足 "+names[0])
                hull = ConvexHull(points)
                ids, inv = np.unique(hull.simplices.ravel(),return_inverse=True)
                v = points[ids]
                t = inv.reshape(-1,3)
                a,b,c = v[t].transpose(1,0,2)
                rev = (np.cross(b-a,c-a)*hull.equations[:,:3]).sum(1)<0
                t[rev] = t[rev,::-1]
                faces.append(t+offset)
                self.groups.append((stage.rig.i[names[0]],v,slice(offset,offset+len(v))))
                offset += len(v)
        self.faces = np.concatenate(faces).astype(np.int32)

    def frame(self,index):
        p = self.plan
        m = self.stage.rig.matrices(p.D,p.P,index,p.root[index])
        return np.concatenate([v@m[i,:,:3].T+m[i,:,3] for i,v,_ in self.groups])

    def __call__(self,seconds):
        f = seconds*self.plan.fps
        if not 0 <= f <= self.plan.F-1+1.e-6:
            raise ValueError("演技より河川の記録が長くなっています")
        i = int(f)
        v = self.frame(i)
        if f-i > 1.e-6:
            v += (self.frame(i+1)-v)*(f-i)
        return v,self.faces

    def pushes(self, forces):
        """世界系の合力を各凸包の中心に加える。入力の単位は N。"""
        forces = np.asarray(forces,float)
        if forces.shape != (self.plan.F,len(self.groups),3) or not np.isfinite(forces).all():
            raise ValueError("反力の時刻・部位・値")
        rig = self.stage.rig
        # root には身長の倍率が入る。力は回転だけを戻す。
        R = self.plan.root[:,:3,:3]/self.stage.scale
        if not np.allclose(R.transpose(0,2,1)@R,np.eye(3),atol=1e-5):
            raise ValueError("骨格の変換を確認してください")
        return [(rig.names[i],(v.mean(0)-rig.H[i])*self.stage.scale,
                 np.einsum("fji,fj->fi",R,forces[:,k]))
                for k,(i,v,_) in enumerate(self.groups)]
