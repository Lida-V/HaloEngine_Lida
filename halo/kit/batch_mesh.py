# Copyright (c) 2026 Lida
"""単体版の密な網目。明らかに凸な四角面だけをまとめて扇形に分割する。"""
import numpy as np
from ..modeling import Mesh, Surface
from ..modeling.triangulate import triangulate_polygon


class BatchMesh(Mesh):
    def triangulate(self):
        if len(self.faces)<1024 or not np.isfinite(self.vertices).all():
            return super().triangulate()
        lengths = np.fromiter(map(len,self.faces),int)
        if np.any(lengths>4):
            return super().triangulate()
        src = np.repeat(np.arange(len(lengths)),lengths-2)
        out = np.empty((len(src),3),dtype=np.int64)
        first = np.cumsum(lengths-2)-(lengths-2)
        tri = np.flatnonzero(lengths==3)
        if len(tri):
            out[first[tri]] = [self.faces[i] for i in tri]
        quads = np.flatnonzero(lengths==4)
        for start in range(0,len(quads),32768):
            rows = quads[start:start+32768]
            q = np.array([self.faces[i] for i in rows])
            p = self.vertices[q]
            e = np.roll(p,-1,axis=1)-p
            corners = np.cross(e,np.roll(e,-1,axis=1))
            normal = corners[:,0]+corners[:,2]
            # 全ての角が同じ側を向き、許容差から十分遠い場合に限定する。
            dist2 = np.sum(e*e,axis=2).max(axis=1)
            area = np.linalg.norm(normal,axis=1)
            dots = np.einsum("nij,nj->ni",corners,normal)
            safe = (dots.min(1)>area*np.maximum(dist2*1e-7,1e-20)) & (area>1e-20)
            out[first[rows]] = q[:,[0,1,2]]
            out[first[rows]+1] = q[:,[0,2,3]]
            for i in rows[~safe]:
                out[first[i]:first[i]+2] = triangulate_polygon(self.vertices,self.faces[i])
        return out,src


class KitSurface(Surface):
    def mesh(self):
        return BatchMesh(self.values[:,:3],self.faces,self.mat)
