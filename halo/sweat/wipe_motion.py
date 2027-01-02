# Copyright (c) 2027 Lida
"""下見用。頭の座標系で頬を外へなぞり、肩と肘から手首を解く。"""
import numpy as np
from ..acting.hands import share,pose_points
from ..core.geom import Tree
from ..motion_studio.limbs import arm,turn,family
from ..move.tools import unit,mv,ss5,slerp,exp


def stroke(stage,plan,side,time):
    rig,face = stage.rig,stage.base.face
    sd,sg = ("L",1) if side=="left" else ("R",-1)
    D,P = plan.D,plan.P
    hand,upper,fore,head = (rig.i[n] for n in ("Hand."+sd,"UpperArm."+sd,"Forearm."+sd,"Head"))
    t = np.arange(plan.F)/plan.fps-time
    w = ss5(-.94,-.13,t)*ss5(1.16,.34,t)
    on = np.flatnonzero(w>0)
    if not len(on): return
    weight = w[on]
    fingers = set(family(rig,"Hand."+sd))
    ids = np.flatnonzero(share(face,rig,fingers)>.98)
    if not len(ids): raise ValueError("拭う手の肌がありません")
    tip = np.flatnonzero(np.asarray(face.W.get("Index3."+sd,np.zeros(len(face.V))))[ids]>.4)
    if not len(tip): raise ValueError("拭う人差し指の先端がありません")
    feel = face.V[ids],[(rig.i[n],np.asarray(v)[ids]) for n,v in face.W.items() if rig.i[n] in fingers]
    own = share(face,rig,set(family(rig,"Head")))>.98
    tree = Tree(face.V,face.T[own[face.T].all(1)])
    # 親指側を上に。左右の手と顔を同時に鏡映する。
    a = unit(np.array([-.55,.60,.80]))
    b = np.array([-.43,-1.,.3])
    b = unit(b-a*(a@b))
    mirror = np.diag([1.,sg,1.])
    hold = mirror@np.stack([a,b,np.cross(a,b)],1)@mirror
    eye = stage.base.landmarks["eye"]
    span = abs(eye[1])
    target = []
    for i in on:
        # 滴の下向きの動きに少し沿ってから目尻側へ払う。
        u = ss5(-.055,.34,t[i])
        follow = ss5(-.21,.20,t[i])
        y = sg*span*(.985+.04*follow+.34*u)
        z = eye[2]-span*(.811+.251*follow-.49*u)
        # 先端の接平面と頬の奥行きを取り、指の他の点が先に当たる場合は手全体を戻す。
        X = pose_points(feel,rig,D[:,i],P[:,i],hand)@hold.T
        _,index = tree.ray([eye[0]+3*span,y,z],[-1.,0.,0.])
        if index<0: raise ValueError("頬の位置が取得できません")
        normal = tree.normal(np.atleast_1d(index))[0]
        # 支持点が別の指へ切り替わると手が指一本分跳ねる。衝突判定だけ全指で行う。
        pad = X[tip[np.argmin(X[tip]@(normal if normal[0]>0 else -normal))]]
        Y = X-pad+[0.,y,z]
        Y[:,0] = eye[0]+3*span
        depth,_ = tree.ray(Y,[-1.,0.,0.])
        x = np.max(Y[:,0]-depth-X[:,0])
        if not np.isfinite(x): raise ValueError("拭う位置と頬が重なりません")
        target.append([x+.00008,y-pad[1],z-pad[2]])
    H = D[head,on]
    start = P[hand,on].copy()
    goal = P[head,on]+mv(H,np.asarray(target)-rig.H[head])
    # 前へ弧を描いて手を運ぶ。接触中は弧の項をゼロにする。
    goal = start+weight[:,None]*(goal-start+mv(H,np.array([.46,.12*sg,0.]))*(1-weight[:,None]))
    arm(rig,plan,sd,on,goal)
    axis = unit(P[hand,on]-P[upper,on])
    def flat(v):
        return unit(v-axis*(v*axis).sum(1)[:,None])
    now = flat(P[fore,on]-P[upper,on])
    aim = flat(mv(H,np.array([.75,.78*sg,-1.6])))
    angle = np.arctan2((np.cross(now,aim)*axis).sum(1),(now*aim).sum(1))
    before = D[hand,on].copy()
    turn(rig,plan,"UpperArm."+sd,on,exp(axis*(angle*weight)[:,None]))
    turn(rig,plan,"Hand."+sd,on,slerp(before,H@hold,weight)@D[hand,on].swapaxes(1,2))
