# Copyright (c) 2027 Lida
"""掌に対する各指の準静的な曲げ。骨格座標 m、角度 rad、剛性 Nm/rad。"""
import numpy as np
from ..move.tools import exp, unit, Z


DIGITS = ("Thumb","Index","Middle","Ring","Little")


def axes(bones, thumb, side):
    """握る向きと母指の対立。列0〜2は各節の曲げ、列3は母指の付け根の別軸。"""
    flex = unit(np.cross(bones,-Z))
    if thumb:
        # 既存の遊手と同じ正方向。対立は第1節のみに加える。
        return np.vstack((np.tile(Z*(1 if side=="L" else -1),(3,1)),flex[0]))
    return np.vstack((flex,np.zeros(3)))


def stiffness(thumb):
    # 演出用の仮値。中節と末節を連結。母指は対立を別に解く。
    if thumb:
        return np.diag([5.,2.6,1.5,5.5])
    link = np.array([0.,-.62,1.,0.])
    return np.diag([4.,2.,1.1,1.])+1.2*np.outer(link,link)


class Fingers:
    """接触点ごとの力の腕を入力姿勢で線形化し、指のたわみを法線方向へ換算する。"""
    def __init__(self,rig,scale,D,P,touches,*,firmness=1.,peak=5.4):
        allowed = {digit+"."+side for digit in DIGITS for side in "LR"}
        tuning = firmness if isinstance(firmness,dict) else dict.fromkeys(allowed,firmness)
        if tuning.keys()-allowed or any(v is not None and (
                isinstance(v,bool) or not isinstance(v,(int,float,np.integer,np.floating))
                or not 0.<v<np.inf) for v in tuning.values()):
            raise ValueError("指の硬さは左右の指ごとの正の倍率、固定は None です")
        self.compliance = np.zeros(len(touches))
        self.groups = {}
        for q,t in enumerate(touches):
            finger,side = t.source.split(".")
            if finger not in DIGITS:
                continue
            factor = tuning.get(t.source,1.)
            f = t.frame
            if not isinstance(f,(int,np.integer)) or not 0<=f<D.shape[1]:
                raise ValueError("指の接触コマが対象外です")
            names = [f"{finger}{j}.{side}" for j in (1,2,3)]
            if any(n not in rig.i for n in names):
                raise ValueError(f"{t.source} の3指節が必要です")
            ids = np.array([rig.i[n] for n in names])
            bones = rig.T[ids]-rig.H[ids]
            if np.any(np.linalg.norm(bones,axis=1)<1e-7):
                raise ValueError(f"{t.source} の指節に長さがありません")
            starts = P[ids,f]*scale
            rot = D[ids,f]
            lengths = np.einsum("nij,nj->ni",rot,bones)*scale
            point,normal = np.asarray(t.point,float),np.asarray(t.normal,float)
            if point.shape!=(3,) or normal.shape!=(3,) or not np.isfinite([*point,*normal,t.depth]).all():
                raise ValueError("指の接触点と法線は有限な3成分です")
            offset = point-normal*t.depth-starts
            along = np.clip((offset*lengths).sum(1)/(lengths*lengths).sum(1),0.,1.)
            last = int(np.argmin(np.linalg.norm(offset-along[:,None]*lengths,axis=1)))
            thumb = finger=="Thumb"
            basis = axes(bones,thumb,side)
            # 各軸まわりのトルク / 法線力。接触点より先に直接の負荷はかからない。
            joint = np.array([0,1,2,0])
            w = np.einsum("nij,nj->ni",rot[joint],basis)
            arm = np.sum(w*np.cross(point-starts[joint],normal),axis=1)
            arm[joint>last] = 0.
            # 明示した指形は保ったまま負荷だけを測れる。
            gain = np.zeros(4) if factor is None else np.linalg.solve(stiffness(thumb),arm)/factor
            # 目標との差が小さい範囲で使う。柔らかすぎる指定でも最大8度。
            spans = np.hypot(gain[0],gain[3]),abs(gain[1]),abs(gain[2])
            gain *= min(1.,np.radians(8.)/max(peak*max(spans),1e-12))
            if not np.isfinite(gain).all():
                raise ValueError("指の硬さの倍率が小さすぎます")
            self.compliance[q] = arm@gain
            self.groups.setdefault(t.source,[]).append((q,f,names,basis,last,arm,gain))

    def apply(self,x):
        """解いた接触力を指節に戻す。接触を離した後は元の演技へ減衰させる。"""
        G = x.G
        for source,rows in self.groups.items():
            _,side = source.split(".")
            names,basis = rows[0][2:4]
            angle = np.zeros((len(x.pelvis),4))
            active = np.zeros(len(angle),bool)
            for q,f,_,_,last,arm,gain in rows:
                row = x.reaction["contacts"][q]
                force = row["force_N"]
                angle[f] = gain*force
                active[f] = True
                row["finger"] = dict(segment=last+1,torque_Nm=(arm*force).tolist(),
                                     bend_deg=np.degrees(angle[f]).tolist(),
                                     yield_mm=float(1000*self.compliance[q]*force))
            for f in range(1,len(angle)):
                if not active[f]:
                    angle[f] = angle[f-1]*np.exp(-x.dt/.040)
                    if np.max(np.abs(angle[f]))<1e-6:
                        angle[f] = 0.
            # 各節で親の回転を継承。非接触時に丸めだけの差を作らない。
            changed = np.flatnonzero(angle.any(1))
            if not len(changed):
                continue
            old = parent = G["Hand."+side][changed]
            for j,name in enumerate(names):
                orig = G[name][changed]
                turn = angle[changed,j,None]*basis[j]
                if j==0:
                    turn += angle[changed,3,None]*basis[3]
                parent = parent@(old.swapaxes(1,2)@orig)@exp(turn)
                old = orig
                G[name] = G[name].copy()
                G[name][changed] = parent
