"""河川の濡れ、静水圧近似、水面の相対速度による抵抗。"""
import numpy as np
from ..core.geom import Tree


class Contact:
    def __init__(self, river, seconds):
        frame = river.sample(seconds)
        self.water = Tree(frame["P"],frame["T"])
        self.velocity = frame["V"].astype(float)
        self.top = float(frame["P"][:,2].max())+.01
        with np.load(river.folder/"ground.npz") as g:
            self.bed,self.corner,self.cell = g["H"],g["corner"],float(g["cell"])

    def _hit(self, points):
        from scipy.ndimage import map_coordinates
        p = np.asarray(points,float)
        origins = p.copy()
        origins[:,2] = self.top
        distance,face = self.water.ray(origins,[0.,0.,-1.])
        bed = map_coordinates(self.bed,((p[:,:2]-self.corner)/self.cell).T,
                              order=1,mode="constant",cval=np.inf)
        return np.where(p[:,2]>=bed,np.maximum(0.,self.top-distance-p[:,2]),0.),face

    def depth(self, points):
        return self._hit(points)[0]

    def flow(self, points):
        """最初の水面にある速度をXYの重心座標で補間。濡れた点だけに使う。"""
        p = np.asarray(points,float)
        depth,face = self._hit(p)
        wet = (face>=0)&(depth>0)
        tri = self.water.T[face[wet]]
        a,b,c = self.water.V[tri,:2].transpose(1,0,2)
        u,v,q = b-a,c-a,p[wet,:2]-a
        def det(x,y):
            return x[:,0]*y[:,1]-x[:,1]*y[:,0]
        area = det(u,v)
        def fraction(x):
            return np.divide(x,area,out=np.full_like(x,1/3),where=np.abs(area)>1e-14)
        j,k = fraction(det(q,v)),fraction(det(u,q))
        weights = np.clip(np.column_stack([1-j-k,j,k]),0,1)
        weights /= weights.sum(1,keepdims=True)
        speed = np.zeros_like(p)
        speed[wet] = np.einsum("ij,ijk->ik",weights,self.velocity[tri])
        return depth,speed

    def loads(self, vertices, triangles, velocity, density=997., drag=1., friction=.015):
        """面ごとの静水圧と相対流速による抵抗 N。法線は外向き。"""
        if not all(np.isfinite(x) and x>=0 for x in (density,drag,friction)):
            raise ValueError("密度と抵抗係数")
        a,b,c = np.asarray(vertices,float)[triangles].transpose(1,0,2)
        vector = .5*np.cross(b-a,c-a)
        area = np.linalg.norm(vector,axis=1,keepdims=True)
        normal = vector/np.maximum(area,1e-16)
        h,flow = self.flow((a+b+c)/3)
        rel = flow-np.asarray(velocity,float)[triangles].mean(1)
        load = self.resistance(rel,normal,drag,friction)
        return -density*9.80665*h[:,None]*vector, .5*density*area*load*(h[:,None]>0)

    @staticmethod
    def resistance(rel,normal,drag,friction):
        vn = (rel*normal).sum(1,keepdims=True)
        tangent = rel-vn*normal
        load = -drag*np.minimum(vn,0.)**2*normal
        load += friction*np.linalg.norm(tangent,axis=1,keepdims=True)*tangent
        return load

    def wet(self, surface, dt, rate=2.e-6):
        """surface.deform 後に呼ぶ。rate は給水点あたりの kg/s。"""
        return surface.advance(dt,source=rate*(self.depth(surface.home)>0))

    def pressure(self, vertices, triangles, density=997.):
        """外向きの閉曲面。面ごとの反力 N を返す。"""
        a,b,c = np.asarray(vertices)[triangles].transpose(1,0,2)
        h = self.depth((a+b+c)/3)
        return -density*9.80665*h[:,None]*.5*np.cross(b-a,c-a)
