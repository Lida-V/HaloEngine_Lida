# Copyright (c) 2027 Lida
"""変形後の眼瞼縁と頬に沿う小さな水面。描画上の濡れ筋は質量を持たない。"""
import numpy as np
from ..wetting.view import upload
from .surface import unit


def strand(points,radius,axis,eye,art,sides=16):
    tangent = unit(np.gradient(points,axis=0))
    up = unit(np.cross(tangent,axis))
    front = np.cross(up,tangent)
    a = np.arange(sides)*2*np.pi/sides
    normals = front[:,None]*np.cos(a)[None,:,None]+up[:,None]*np.sin(a)[None,:,None]
    v = points[:,None]+normals*radius[:,None,None]
    n = normals.reshape(-1,3)
    v = v.reshape(-1,3)
    sight = unit(eye-v)
    rim = 1.-np.clip((sight*n).sum(1),0.,1.)
    half = unit(sight+[-.38,-.62,.85])
    light = np.maximum(0,(half*n).sum(1))**34
    glint = np.maximum(0,(unit(sight+[-.20,-.4,.42])*n).sum(1))**12
    col = np.array([.19,.39,.54])+(rim**3)[:,None]*[.67,.84,.93]
    col += art.shine*glint[:,None]*[.97,1.15,1.32]
    col += art.shine*light[:,None]*[1.55,1.75,1.84]
    i = np.arange(sides*(len(points)-1))
    j = i+1-(i%sides==sides-1)*sides
    t = np.vstack((np.stack((i,j,i+sides),1),np.stack((j,j+sides,i+sides),1)))
    return v,t.astype(np.int32),col


class TearView:
    def __init__(self,pools,R):
        self.pools,self.R = pools,R
        self.names = set()

    def hide(self):
        for name in self.names: self.R.show(name,False)
        self.names.clear()

    def meniscus(self,v,k,samples,gain=1.,style=0.):
        pool = self.pools
        rim = v[pool.lids[k]]
        s = np.linspace(0,1,len(rim))
        u = np.linspace(0,1,samples)
        p = np.stack([np.interp(u,s,x) for x in rim.T],1)
        p[1:-1] = .25*(p[:-2]+2*p[1:-1]+p[2:])
        length = max(.001,np.linalg.norm(np.diff(p,axis=0),axis=1).sum())
        radius = min(.0017,np.sqrt(pool.volume[k]*1.e-9/(length*np.pi*.52)))
        size = radius*gain*np.sin(np.pi*u).clip(0)**.55*(1.+.27*style)*(1.-.43*pool.shut[k])
        size[[0,-1]] = 0.
        p += pool.forward*(.0005+.5*size[:,None])
        return np.column_stack((p,size))

    def optics(self,k,amount,eye,art,gain):
        # 虹彩と下まつ毛の実際の変形位置を使う。光点の量は下眼瞼の台帳に含む。
        from .contact import pose
        from ..wetting.view import sphere,reflection
        side = ("L","R")[k]
        pool = self.pools
        strength = min(1.,amount/pool.capacity)**.5
        if strength<.05: return
        for kind in ("Lash.Lower.","Iris."):
            target = kind+side
            key = next((key for key in self.R.mesh if key.split(" | ")[-1]==target),None)
            if not key: continue
            a = self.R.mesh[key][1]
            if not {"p","j","w"}.issubset(a.dtype.names or ()): continue
            points,_ = pose(a,self.R._shade_pose,slice(None))
            if not np.isfinite(points).all() or len(points)<3: continue
            name = "tears."+target
            if kind=="Lash.Lower.":
                # 目尻寄りのまつ毛に付着した小さな玉。
                outer = a["p"][:,1]*(1 if k==0 else -1)
                ix = np.argmin(abs(outer-np.quantile(outer,.82)))
                size = .00035*gain*strength
                base,t = sphere(10,16)
                v = points[ix]+pool.forward*.00045+base*size
                col = reflection(base,v,eye)+.08
                upload(self.R,name,v,t.astype(np.int32),col,.83)
            else:
                if pool.shut[k]>.46 or not art.shine: continue
                # 瞳に重ねる小さな反射。閉眼時は非表示。
                center = points.mean(0)
                to_eye = unit(eye-center)
                if to_eye@pool.forward<.45: continue
                x,z = pool.right,pool.up
                w = np.ptp((points-center)@x)
                if not .005<w<.08: continue
                # 反射点付近の涙膜を球冠上で標本化。薄くなった場所は光沢を弱める。
                film = pool.ocular.film
                u,vv = .5,-.3
                sin = film.aperture/film.radius
                scale = (1.+np.sqrt(1.-sin**2))/(1.+np.sqrt(1.-sin**2*(u*u+vv*vv)))
                m = len(film.mask)//2
                row,col = round(m*(1.-vv*scale)),round(m*(1.+u*scale))
                region = np.s_[k,row-1:row+2,col-1:col+2]
                h = film.height[region]*film.exposure[region]
                strength *= np.sqrt(np.clip(h.mean()/film.coating,0.,1.))
                # 局所的に脂質が薄い場所の光点を弱める演出補正。
                strength *= .83+.17*np.clip(film.lipid_nm[region].mean()/60.,0.,1.)
                if strength<.02: continue
                q = center+x*(.25*w)-z*(.15*w)
                # 角膜の丸みに沿って反射光を置く。
                near = points[np.argsort(np.linalg.norm(points-q,axis=1))[:5]]
                q += pool.forward*(np.max((near-q)@pool.forward)+.0003)
                base,t = sphere(8,12)
                v = q+base@np.stack((x*.62,z,pool.forward*.32))*min(.0019,w*.024*gain)*strength
                col = np.tile([1.52,1.98,2.35],(len(v),1))
                upload(self.R,name,v,t.astype(np.int32),col,float(min(.93,art.shine*strength)))
            self.names.add(name)

    def draw(self,d,v,eye,art):
        pool = self.pools
        gain = pool.opt.gain*art.gain
        if not gain: return
        for k in range(2):
            amount = pool.volume[k]
            if amount>.001:
                self.optics(k,amount,eye,art,gain)
                sec = self.meniscus(v,k,49,gain,art.style)
                p,size = sec[:,:3],sec[:,3]
                name = "tears.rim."+str(k)
                upload(self.R,name,*strand(p,size,pool.forward,eye,art),.78)
                self.names.add(name)
            path = pool.path[k]
            if len(path)<2: continue
            path = sorted(path,key=lambda row:row[3])
            raw = np.array([w@v[d.tri[i]] if i>=0 else pool.root_point(k,v)+pool.forward*.0026
                            for _,i,w,gen,_ in path])
            dist = np.linalg.norm(np.diff(raw,axis=0),axis=1)
            keep = (dist>.00002)&(dist<.012)&(np.diff([row[3] for row in path])==0)
            if not keep.any(): continue
            # 各線分を独立にし、別の滴の間をつながない。頂点数を固定する。
            a,b = np.zeros((2,99,3))
            n = len(dist)
            a[:n] = raw[:-1]
            b[:n] = np.where(keep[:,None],raw[1:],raw[:-1])
            width = np.zeros(99)
            age = pool.last-np.array([x[0] for x in path[:-1]])
            width[:n] = .00039*gain*keep*np.maximum(0,1.-age/2)*(.89+.11*np.cos(age*11))
            width[:n] *= [pool.wiper.fade(row) for row in path[:-1]]
            a[:n] -= unit(b[:n]-a[:n])*width[:n,None]*.03
            b[:n] += unit(b[:n]-a[:n])*width[:n,None]*.03
            right = unit(np.cross(b-a,pool.forward))*width[:,None]
            q = np.stack((a-right,a,a+right,b-right,b,b+right),1)+pool.forward*.00026
            q[:,[1,4]] += pool.forward*width[:,None,None]*.55
            t = np.array([[0,1,3],[1,4,3],[1,2,4],[2,5,4]],np.int32)
            t = (t[None]+6*np.arange(99,dtype=np.int32)[:,None,None]).reshape(-1,3)
            col = np.tile([[.06,.19,.26],[1.,1.45,1.6],[.30,.51,.66]],(198,1))
            name = "tears.track."+str(k)
            upload(self.R,name,q.reshape(-1,3),np.vstack((t,t[:,::-1])),col,.34*min(1.,art.shine))
            self.names.add(name)
