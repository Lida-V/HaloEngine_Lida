# Copyright (c) 2026 Lida
"""MP06・20 共通。手が握り中心の質点へ加える力。位置は骨格軸の m、力は N。"""
from typing import NamedTuple
import numpy as np
from ..core.coords import world_to_skel
from .tools import G9,Z,acc


class Grip(NamedTuple):
    side: str
    mass: float
    point: np.ndarray
    attached: np.ndarray
    force: np.ndarray

    def section(self,sl):
        return Grip(self.side,self.mass,self.point[sl],self.attached[sl],self.force[sl])


def demand(side,mass,point,attached,cuts,dt):
    point = np.asarray(point,float)
    held = np.asarray(attached,bool)
    if (side not in ("L","R") or not np.isfinite(mass) or mass<=0 or
        point.shape!=(len(held),3) or held.ndim!=1 or not np.isfinite(point).all()):
        raise ValueError("握りの左右・質量・接触点・コマ数を確認してください")
    force = np.zeros_like(point)
    for a,n in cuts:
        sl = slice(a,a+n)
        # 机に置いた後の位置も使って差分を取り、解放後は手へ伝えない。
        force[sl] = mass*(acc(point[sl],dt)+G9*Z)*held[sl,None]
    return Grip(side,mass,point,held,force)


def from_plan(stage,plan):
    from .. import film
    from .cup_contact import grip_data
    q = stage.instruction
    side,_,_,centers,_ = grip_data(stage,plan,q)
    frames = plan.report["grasp"]["frames"]
    point = world_to_skel(centers-plan.root[:,:3,3])
    return demand(side,q["質量kg"],point,[v["attached"] for v in frames],
                  film.shot_frames(plan.shots,plan.fps),1/plan.fps)
