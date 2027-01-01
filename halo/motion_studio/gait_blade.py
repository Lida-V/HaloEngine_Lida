# Copyright (c) 2026 Lida
"""HM05〜12。最終姿勢から左右の肩甲骨を推定する。骨格への書き戻しはしない。"""
import numpy as np
from ..body.anatomy import blade, SCAPULA
from ..core.coords import m_to_mm
from .gait import orientation, extrema

METHOD = "前方挙上の造形用表を全方向の上腕挙上角に適用した推定。7〜169度の外は端値。胸郭座標は前・左・上。経路は目印間の直線。"


class Blades:
    """Clips の1姿勢または Studio の同一コマ。体格だけをキャッシュする。"""
    def __init__(self,rig):
        self.i = rig.i
        self.sizes = {}
        for sd in "LR":
            names = ["UpperChest","Neck","UpperLeg."+sd,"UpperArm."+sd,"Forearm."+sd]
            if not all(n in rig.i for n in names):
                continue
            chest,neck,hip,arm,elbow = (rig.H[rig.i[n]] for n in names)
            length = np.linalg.norm(elbow-arm)
            h = min(length,.54*(neck[2]-hip[2]))
            w = min(length,1.55*abs(arm[1]-chest[1]))
            if min(h,w)>1e-7:
                self.sizes[sd] = (h,w)

    def live(self,game):
        """Game.step 後の最終姿勢を必要なときだけ読み取る。保存対象を増やさない。"""
        if game.st.rig.i is not self.i:
            raise ValueError("場面が変わりました。現在の骨格で肩甲骨を初期化してください")
        return self.sample(game.D[:,0],game.P[:,0],game.st.scale)

    def sample(self,D,P,scale=1.,root=None):
        v = dict(up_L_deg=None,up_R_deg=None,span_mm=None)
        if not self.sizes:
            return v
        c = self.i["UpperChest"]
        rot = orientation(D[c])
        center = P[c]
        def local(name):
            return rot.T@(P[self.i[name]]-center)
        for sd,(h,w) in self.sizes.items():
            joint = local("UpperArm."+sd)
            arm = local("Forearm."+sd)-joint
            if not np.isfinite(arm).all() or np.linalg.norm(arm)<1e-7:
                continue
            angle = float(np.degrees(np.arctan2(np.hypot(*arm[:2]),-arm[2])))
            mirror = np.array([1,1 if sd=="L" else -1,1])
            (up,internal,tilt),pts = blade(joint*mirror,h,w,angle)
            pts = {k:x*mirror for k,x in pts.items()}
            pts.update(joint=joint,elbow=joint+arm)
            middle = (pts["tip"]+pts["medial"])/2
            paths = dict(neck_tip_mm=np.linalg.norm(local("Neck")-pts["tip"]),
                         spine_arm_mm=np.linalg.norm(middle-joint-.48*arm))
            side = dict(arm_deg=round(angle,5),internal_deg=round(internal,5),tilt_deg=round(tilt,5),
                        azimuth_deg=round(float(np.degrees(np.arctan2(arm[1]*mirror[1],arm[0]))),4)
                        if np.hypot(*arm[:2])>1e-7 else None,
                        clamped=bool(angle<SCAPULA[0,0] or angle>SCAPULA[-1,0]),
                        local_m={k:(x*scale).round(8).tolist() for k,x in pts.items()},
                        paths={k:round(m_to_mm(x*scale),5) for k,x in paths.items()})
            if root is not None:
                side["world_m"] = {k:(root[:3,:3]@(center+rot@x)+root[:3,3]).round(8).tolist()
                                   for k,x in pts.items()}
            v[sd] = side
            v["up_"+sd+"_deg"] = round(up,5)
        if "L" in v and "R" in v:
            v["span_mm"] = round(m_to_mm(v["L"]["local_m"]["medial"][1]-v["R"]["local_m"]["medial"][1]),4)
        return v


def trace(rig,p,rows):
    model = Blades(rig)
    last = {}
    for row in rows:
        f = row["frame"]
        scale = np.linalg.norm(p.root[f,:3,0])
        v = model.sample(p.D[:,f],p.P[:,f],scale,p.root[f])
        row["scapula"] = v
        for sd in "LR":
            if sd in v:
                x = v[sd]["paths"]
                v[sd]["rate_mm_s"] = {k:round((val-last[sd]["paths"][k])*p.fps,4)
                                      if sd in last else None for k,val in x.items()}
        last = v
    return dict(**{key:extrema(rows,key,"scapula") for key in ("up_L_deg","up_R_deg","span_mm")},
                **{sd:dict(samples=sum(sd in r["scapula"] for r in rows),
                           clamped=sum(r["scapula"].get(sd,{}).get("clamped",False) for r in rows))
                   for sd in "LR"})
