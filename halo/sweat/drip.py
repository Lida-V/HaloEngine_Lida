# Copyright (c) 2027 Lida
"""顔の水膜を一つの懸垂滴に集める作画用制御。座標は変形後の肌から取る。"""
import numpy as np


class Pendant:
    def __init__(self,drops,part,marks,site,mm,fill):
        self.mode,self.diameter,self.fill = site,mm*.001,fill
        # 通常の発生から外した口元の面も含めた描画用の肌を調べる。
        visible = np.array([m.role=="skin" and m.visible for m in part.mats])
        ix = np.unique(part.T[visible[part.mat]])
        self.candidates = {}
        for key in ("nose","chin"):
            delta = part.V[ix]-marks[key]
            dist = np.linalg.norm(delta,axis=1)
            self.candidates[key] = ix[dist<=dist.min()+(.008 if key=="nose" else .014)]
        head = np.flatnonzero(drops.region==0)
        if not len(head): raise ValueError("頭の肌に滴を置けません")
        self.j = head[0]
        self.head = drops.film.regions==0
        self.site = "nose" if site=="auto" else site
        self.anchor = self.previous = None
        self.progress = self.angle = 0.
        self.released = 0
        self.wait = 0.

    def locate(self,skin,forward,dt,reset=False):
        self.angle = np.degrees(np.arcsin(np.clip(-forward[2],-1,1)))
        if self.mode=="auto" and not self.progress:
            self.site = "nose" if self.angle>=58 else "chin"
        ids = self.candidates[self.site]
        q = skin[ids]
        # 転換点で最下点の頂点番号が変わっても、初速にその変化を加えない。
        w = np.exp(-(q[:,2]-q[:,2].min())/.00048)
        w /= w.sum()
        self.anchor = w@q
        self.speed = np.zeros(3) if reset or self.previous is None else w@(q-self.previous[ids])/dt
        self.previous = skin

    def feed(self,d,p,n,props,wet,dt,flow,launch):
        j = self.j
        rho,_,sigma,_ = props[:,j]
        # 自動時は接触線の鉛直保持力で目標質量を補正。指定位置では指定径を優先。
        target = np.pi/6*rho*self.diameter**3
        enabled = self.mode!="auto" or self.angle>=12
        if self.mode=="auto":
            tilt = np.sin(np.radians(max(0.,self.angle)))
            hold = 2*np.pi*(.16*self.diameter)*sigma*d.law.retention
            target = np.clip(hold/(9.81*max(.35,tilt)),.35*target,2.*target)
        self.wait = max(0.,self.wait-dt)
        if enabled and wet>0 and flow>0 and not self.wait:
            film = d.film.kg
            available = film[self.head].sum()
            take = min(available,max(0.,target-d.mass[j]),target*dt*flow*min(1.,wet*2)/self.fill)
            if take>0:
                film[self.head] *= 1.-take/available
                d.mass[j] += take
        self.progress = min(1.,d.mass[j]/target)
        radius = np.cbrt(.75*d.mass[j]/(np.pi*rho))
        n[j] = [0,0,-1]
        p[j] = self.anchor-[0,0,radius*(.68+1.12*self.progress**4)]
        if enabled and flow>0 and self.progress>=1.-1.e-8:
            launch[j] = True
            d.free[j] = .38
            d.air[j] = p[j]
            d.velocity[j] = self.speed-[0,0,.045]
            self.released += 1
            self.wait = .10


def bend(stage,plan,degrees):
    """下見姿勢。骨ごとに付け根を固定して子の位置と回転を一緒に回す。"""
    from .. import film
    rig = stage.rig
    for name,weight in (("Spine",.48),("Chest",.25),("Neck",.16),("Head",.11)):
        i = rig.i.get(name,rig.i["Chest"])
        group = {i}
        for j,parent in enumerate(rig.p):
            if parent in group: group.add(j)
        ids = sorted(group)
        a = np.radians(degrees*weight)
        c,s = np.cos(a),np.sin(a)
        R = np.array([[c,0,s],[0,1,0],[-s,0,c]])
        pivot = plan.P[i]
        plan.P[ids] = (plan.P[ids]-pivot)@R.T+pivot
        plan.D[ids] = R@plan.D[ids]
    plan.A = film.anchors(rig,plan.D,plan.P,plan.root,stage.spec["character"]["body"]["height"],
                          marks=stage.marks)
    plan.cams = film.cameras(plan.shots,plan.fps,plan.A,stage.height,plan.size[0]/plan.size[1])
