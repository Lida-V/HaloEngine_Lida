# Copyright (c) 2027 Lida
"""遊手だけの受動応答。手指の質量は手に含め、指からの力は戻さない。"""
import numpy as np
from ..move.passive_hand import coupled
from ..move.tools import deg, log, unit, Z


def respond(rig, G, positions, scale, dt, side):
    names = [[f"{digit}{i}.{side}" for i in (1,2,3)]
             for digit in ("Index","Middle","Ring","Little","Thumb")]
    if any(n not in G for row in names for n in row):
        return False
    ids = np.array([[rig.i[n] for n in row] for row in names])
    bones = rig.T[ids]-rig.H[ids]
    length = np.linalg.norm(bones,axis=2)
    if length.min()<1e-7:
        return False
    hand = G["Hand."+side]
    fore = G["Forearm."+side]
    axis = unit(np.cross(bones[1,0],-Z))
    flex = np.degrees(log(fore.transpose(0,2,1)@hand)@axis)
    wrist = positions[rig.i["Hand."+side]]*scale
    accel = np.gradient(np.gradient(wrist,dt,axis=0),dt,axis=0)
    # 手の平に垂直な慣性と手首の背屈。係数は制作用の仮値。
    drive = -(flex-flex[0]) + .35*np.sum(accel*(hand@Z),axis=1)
    delta = coupled(np.clip(drive,-15.,15.),length[:4],dt)-coupled(np.zeros_like(drive),length[:4],dt)
    for i,row in enumerate(names):
        parent = old = hand
        for j,name in enumerate(row):
            local = old.transpose(0,2,1)@G[name]
            old = G[name]
            if i == 4:
                bend = (.35,.53,.45)[j]*delta[:,0,0]*(1 if side=="L" else -1)
                turn = deg(Z,bend)
            else:
                turn = deg(np.cross(bones[i,j],-Z),delta[:,i,j])
            parent = G[name] = parent@local@turn
    return True
