# Copyright (c) 2027 Lida
"""記録した姿勢を入力に、肌上の水だけを再計算する。"""
import numpy as np
from .runtime import Surface


class Driven:
    def __init__(self,reader,material="skin",quality="live"):
        self.reader = reader
        self.material,self.quality = material,quality
        f = reader[0]
        self.ids = (f.mass>0)&(f.air==0)
        if not len(reader.tri) or not self.ids.any():
            raise ValueError("最初のコマに付着滴と肌のある記録を指定してください")
        # 未使用頂点を省く。面の順序・膜の質量は維持する。
        self.index,tri = np.unique(reader.tri,return_inverse=True)
        self.tri = tri.reshape(-1,3)
        self.reset()

    def reset(self):
        f = self.reader[0]
        self.surface = Surface(f.vertices[self.index],self.tri,f.center[self.ids],
                               f.mass[self.ids],material=self.material,quality=self.quality)
        self.surface.film[:] = f.film
        self.surface.initial += self.surface.film.sum()
        self.surface.line.base[:] = f.radius[self.ids]
        self.surface.line.stretch[:] = f.stretch[self.ids]
        self.surface.q[:] = f.oscillation[self.ids]
        self.time,self.index_frame = 0.,0

    def advance(self,dt,source=0.,acceleration=(0.,0.,-9.81)):
        if not 0<=dt<=60: raise ValueError("経過時間")
        total = self.reader.count/self.reader.fps
        if self.time+dt>=total:
            dt = (self.time+dt)%total
            self.reset()
        end = self.time+dt
        # 同一コマ内では再構築しない。表示が遅れた場合も途中の姿勢を飛ばさない。
        while self.index_frame+1<self.reader.count:
            t = (self.index_frame+1)/self.reader.fps
            if t>end+1.e-10: break
            self.index_frame += 1
            self.surface.deform(self.reader[self.index_frame].vertices[self.index])
            self.surface.advance(max(0.,t-self.time),source,acceleration)
            self.time = t
        remain = max(0.,end-self.time)
        self.time = end
        return self.surface.advance(remain,source,acceleration)
