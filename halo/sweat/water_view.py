# Copyright (c) 2027 Lida
"""水源の下見。三次元の着水点を共有し、空中の筋と水面を奥行き付きで表示する。"""
import numpy as np
from ..wetting.view import upload,revolve
from .surface import unit


class WaterView:
    def __init__(self,source,R,seed):
        self.src,self.R,self.names = source,R,set()
        rng = np.random.default_rng(seed)
        self.phase = rng.random(1024)
        self.lanes = rng.random(1024)
        self.angle = rng.uniform(0.,2*np.pi,1024)

    def hide(self):
        for name in self.names: self.R.show(name,False)

    def put(self,key,v,tri,col,alpha):
        name = "water."+key
        self.names.add(name)
        upload(self.R,name,v,tri,np.broadcast_to(col,v.shape).copy(),float(alpha))

    def streaks(self,key,eye,a,b,radius,color,alpha):
        # d × (視線 × d) がカメラ側になるように張る。
        side = unit(np.cross(eye-a,b-a))*np.broadcast_to(radius,(len(a),))[:,None]
        corners = np.stack((a-side*.34,b-side,b+side,a+side*.34),1)
        tri = np.array([[0,1,2],[0,2,3]])+np.arange(len(a))[:,None,None]*4
        colors = np.array([[.22,.48,.74],[.79,.94,1.],[1.,1.,1.],[.36,.65,.94]])
        col = (colors[None,:,:]*np.broadcast_to(color,(len(a),))[:,None,None]).reshape(-1,3)
        self.put(key,corners.reshape(-1,3),tri.reshape(-1,3),col,alpha)

    def draw(self,eye,k):
        w = self.src
        t = w.t
        if w.level is not None: self.surface(t)
        if w.footprint is not None: self.puddles(t)
        if w.opt.shower:
            profile = [(0.,0.),(0.,.064),(.003,.071),(.008,.073),(.019,.070),
                       (.025,.056),(.029,.012),(.18,.012),(.18,0.)]
            v,tri = revolve(np.array([[0.,0.,z,r] for z,r in profile]),64)
            glint = .36+.58*np.cos(np.arctan2(v[:,0],v[:,1])*3)**8
            glint[v[:,2]==0] = .15
            self.put("nozzle",v+w.nozzle,tri,glint[:,None]*[.78,.88,1.],1.)
        for name,(o,d,length,owner) in w.rays.items():
            n = len(o)
            phase = self.phase[:n]
            lanes = self.lanes[:n]
            if name=="rain":
                s = ((phase*3+t*6) % 3)/-d[:,2]
                count = np.clip(w.opt.rain/190,.0,1.)
                show = (lanes<count)&(s<length)
                end = np.minimum(s+.031+.049*lanes,length)
                r = (.00115+.00087*phase)*(1+.7*k)
                self.streaks(name,eye,o+s[:,None]*d,o+end[:,None]*d,r*show,.42+.48*phase,.92)
            else:
                r = .00085*np.sqrt(w.opt.shower/7.)*(1+.38*k)
                self.streaks(name,eye,o,o+length[:,None]*d,r,.52+.48*lanes,.38)
                # 流れの中の光る節。各筋の初回衝突より先には伸ばさない。
                s = (phase[:,None]*.13+t*3.4)%.13+np.arange(16)*.13
                a = o[:,None]+d[:,None]*np.minimum(s,length[:,None])[:,:,None]
                b = o[:,None]+d[:,None]*np.minimum(s+.018,length[:,None])[:,:,None]
                self.streaks("jets",eye,a.reshape(-1,3),b.reshape(-1,3),r*1.23,1.,.7)
            u = (phase+t*6)%1
            theta = self.angle[:n]
            dx = np.column_stack((np.cos(theta),np.sin(theta),np.zeros(n)))*.053
            def splash(q):
                return o+length[:,None]*d+dx*q[:,None]+(.11*q*(1.-q))[:,None]*[0.,0.,1.]
            show = lanes<(.23*count if name=="rain" else min(.52,w.opt.shower*.062))
            self.streaks("mist_"+name,eye,splash(u),splash(np.minimum(u+.074,1.)),
                         .0013*show,1.,.86)

    def puddles(self,t):
        w = self.src
        # 面積を水量で変える薄い斑点。区画ごとの数は不変。
        m = w.footprint.ravel()
        a = np.arange(12)*np.pi/6
        wheel = np.stack([np.cos(a),np.sin(a)],1)
        xy = w.moment.reshape(-1,2)/np.maximum(m[:,None],1e-30)
        r = np.minimum(.038,np.sqrt(m*1.6))
        shape = 1+.12*np.sin(a*3+xy[:,0:1]*31)+.12*np.cos(a*2+xy[:,1:2]*22)
        edge = wheel*r[:,None,None]*shape[:,:,None]
        pos = xy[:,None]+np.concatenate([np.zeros((len(m),1,2)),edge],axis=1)
        z = np.full((len(m),13),w.floor+.00035)
        z[:,0] += np.minimum(.002,.11*r)
        v = np.column_stack([pos.reshape(-1,2),z.ravel()])
        i = np.arange(1,13)
        tri = np.stack([i*0,i,i%12+1],1)+np.arange(len(m))[:,None,None]*13
        glint = .13+.89*np.maximum(0.,np.sin(a[None,:]+.25*t+xy[:,0:1]*3))**12
        # 中心は床色を透かし、縁に反射を寄せる。
        col = np.column_stack([np.full(len(m),.41),glint])
        self.put("puddles",v,tri.reshape(-1,3),col.reshape(-1,1)*[.61,.85,1.],.64)

    def surface(self,t):
        w = self.src
        m = 161
        g = np.sinh(np.linspace(-2.8,2.8,m))*.41
        x,y = [a.ravel() for a in np.meshgrid(g,g)]
        r = np.hypot(x,y)
        ring = np.sin(47*r-6*t)*np.exp(-r*2)
        ripple = np.sin(25*x+12*y+3*t)+np.cos(13*x-37*y-2*t)
        z = w.level+.004*ring+.0016*ripple
        # コースティクスの明暗を二つの進行波で近似。
        u = 17*x+2*np.sin(10*y+t)+np.sin(9*x-t*2)
        b = 19*y+1.6*np.cos(7*x+t*.8)+np.sin(8*y+2*t)
        caustic = np.exp(-6*(np.cos(u)+np.cos(b))**2)
        v = np.column_stack((x+w.center[0],y+w.center[1],z))
        i = np.arange(m*m-m).reshape(-1,m)[:,:-1].ravel()
        tri = (np.array([[0,1,m],[1,m+1,m]])+i[:,None,None]).reshape(-1,3)
        foam = np.clip((ring+.18*ripple-.31)*2.,0,1)**2
        col = np.array([.025,.39,.58])+ripple[:,None]*[.01,.042,.055]+foam[:,None]*[.78,.6,.42]
        col += caustic[:,None]*[.09,.135,.12]
        self.put("level",v,tri,col,.67)
