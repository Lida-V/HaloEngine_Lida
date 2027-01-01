# Copyright (c) 2027 Lida
"""上向きの手の三角形と、落ちてくる球・水平な箱の最初の接触。単位は m。"""
import numpy as np


def dot(a,b):
    return (a*b).sum(-1)


class Object:
    """水平位置を固定し、肌に重ならない中心の最小高さを部位ごとに返す。"""
    def __init__(self,*,radius=None,size=None):
        if (radius is None)==(size is None):
            raise ValueError("球の半径か箱の3辺を指定してください")
        dims = np.asarray(size if radius is None else [2.*radius]*3,float)
        if dims.shape!=(3,) or not (np.isfinite(dims)&(dims>0.)).all():
            raise ValueError("半径と辺の長さは正の有限値です")
        self.half = dims*.5
        self.radius = radius
        self.kind = "sphere" if size is None else "box"

    def support(self,skin,v):
        # v は物の中心の真下を水平原点とする世界座標。軸に沿った垂直距離。
        h = self.half
        r = self.radius
        height = np.full(6,-np.inf)
        # 軸方向の高さの最大値は辺上か面の内部。辺は異なるラベル間も含める。
        i,j = skin.edges
        a,b = v[i],v[j]
        use = ((np.minimum(a,b)[:,:2]<=h[:2]) & (np.maximum(a,b)[:,:2]>=-h[:2])).all(1)
        x = a[use]
        d = b[use]-x
        if r is not None:
            u = d[:,:2]
            n = np.maximum(dot(u,u),1.e-28)
            mid = -dot(x[:,:2],u)/n
            p = x[:,:2]+mid[:,None]*u
            room = np.maximum(0.,r*r-dot(p,p))
            t = np.clip(mid+d[:,2]*np.sqrt(room/n/(n+d[:,2]**2)),0.,1.)
            y = x+d*t[:,None]
            z = r*r-dot(y[:,:2],y[:,:2])
            high = np.where(z>=0.,y[:,2]+np.sqrt(np.maximum(z,0.)),-np.inf)
        else:
            # 辺を箱の垂直な4平面で切る。端点だけでは細い箱を見落とす。
            u = d[:,:2]
            safe = np.where(abs(u)>1.e-14,u,1.)
            ta,tb = (-h[:2]-x[:,:2])/safe,(h[:2]-x[:,:2])/safe
            lo = np.maximum(0.,np.where(abs(u)>1.e-14,np.minimum(ta,tb),0.).max(1))
            hi = np.minimum(1.,np.where(abs(u)>1.e-14,np.maximum(ta,tb),1.).min(1))
            t = np.where(d[:,2]>0.,hi,lo)
            high = np.where(lo<=hi,x[:,2]+t*d[:,2]+h[2],-np.inf)
        label = skin.label[np.where(t<.5,i[use],j[use])]
        np.maximum.at(height,label,high)

        tri = skin.tri
        a,b,c = v[tri].transpose(1,0,2)
        u,w = b-a,c-a
        normal = np.cross(u,w)
        nz = normal[:,2]
        use = (abs(nz)>1.e-14)&(np.minimum(np.minimum(a,b),c)[:,:2]<=h[:2]).all(1)
        use &= (np.maximum(np.maximum(a,b),c)[:,:2]>=-h[:2]).all(1)
        a,u,w,normal,nz,tri = [y[use] for y in (a,u,w,normal,nz,tri)]
        def interior(point,pad):
            x,y = (point-a[:,:2]).T
            beta = (x*w[:,1]-y*w[:,0])/nz
            gamma = (y*u[:,0]-x*u[:,1])/nz
            weights = np.stack((1.-beta-gamma,beta,gamma),axis=1)
            ok = weights.min(1)>=0.
            tag = skin.label[tri[np.arange(len(a)),weights.argmax(1)]]
            high = a[:,2]+u[:,2]*beta+w[:,2]*gamma+pad
            np.maximum.at(height,tag[ok],high[ok])
        if r is not None:
            # 球面と平面の接点は、中心から上向き法線と逆方向に半径だけ進んだ点。
            n = normal*(np.sign(nz)*r/np.linalg.norm(normal,axis=1))[:,None]
            interior(-n[:,:2],n[:,2])
        else:
            for signs in ((1,1),(1,-1),(-1,1),(-1,-1)):
                interior(h[:2]*signs,h[2])
        return height
