# Copyright (c) 2027 Lida
"""バレエの検証入力。支持脚と指の形を区別し、目標姿勢を全身計算へ渡す。"""
import numpy as np

from ..move import act, body
from ..move.tools import Z, Y, X, deg, fingers, legs, slerp, ss5, yaw_of


def balance(rig, scale, t, fps):
    """左脚へ荷重を移して右脚を後ろへ伸ばす。終端は片脚で保つ。"""
    n = len(t)
    _,_,feet,_,_ = act.idle(rig,{},t,fps,scale)
    weight = ss5(.05,1.15,t)
    lift = ss5(.97,2.2,t)
    arm = ss5(.25,1.85,t)
    v = np.zeros(n)
    angles = {"L": np.stack([6+79*arm,12+7*arm,18-6*arm],1),
              "R": np.stack([6-10*arm,12+65*arm,18-6*arm],1)}
    g = act.pose(rig,n,1/fps,0.,(-5*lift,-4*lift,1+23*lift),
                 (6*arm,1*arm,1+14*lift),(12*arm,-3*lift),angles,
                 {"L":(5.,0.,0.),"R":(-5.-8*lift,52*lift,0.)},freq=0.)
    old = feet["R"].copy()
    b = body.Body(rig,scale)
    sh = b.sh
    root = rig.H[rig.i["Pelvis"]]
    # 支持足裏の中に重心を近づける。足首を動かさず、ひざの余裕を残す。
    aim = (feet["R"]+feet["L"])/2
    aim += weight[:,None]*(feet["L"]-aim)
    aim[:,0] += .43*sh.ball
    pel = aim-root
    pel[:,2] = -act.stand_drop(rig)-.013*sh.leg*weight
    i = rig.i["UpperLeg.R"]
    # 右股を起点に、脚長と目標角から足首を決める。
    seg = rig.H[rig.i["Foot.R"]]-rig.H[i]
    direction = deg(X,-6*lift)@deg(Y,45*lift)
    for _ in range(5):
        hip = root+pel+g["Pelvis"]@(rig.H[i]-root)
        free = hip+(direction@seg)*.992
        feet["R"] = old+(free-old)*ss5(.97,1.38,t)[:,None]
        legs(rig,g,pel,feet,dt=1/fps)
        D,P = rig.fk(g,pel)
        pel[:,:2] += (aim-b.com(D,P))[:,:2]
    legs(rig,g,pel,feet,dt=1/fps)
    fingers(rig,{},g,v,n)
    return (*rig.fk(g,pel),dict(L=np.ones(n,bool),R=t<=.97))


def pirouette(rig, scale, t, fps):
    """片脚回転。胴体に遅れて正面から目を離し、次の正面を先に向く目標。"""
    g,p,_,on,_ = act.spin(rig,dict(turns=1.),t,fps,scale)
    yaw = np.unwrap(yaw_of(g["UpperChest"]))
    hold = np.clip(2*np.pi*ss5(.28,.72,yaw/(2*np.pi))-yaw,-.85,.85)
    g["Head"] = deg(Z,np.degrees(hold))@g["Head"]
    g["Neck"] = slerp(g["UpperChest"],g["Head"],.55)
    return (*rig.fk(g,p),on)
