# Copyright (c) 2026 Lida
"""一度だけ割った地面で、衝撃と靴跡の深い方を採用する。時刻は場面の秒数。"""
import numpy as np
from ..world.deformation import Deformation, _profiles
from ..world.footsteps import EMPTY
from . import cues


def fracture(x,y,event):
    """中央の陥没、周辺の割れた地層と放射状の溝。外縁の変位はゼロ。"""
    u,v = (x-event["x"])/event["radius"],(y-event["y"])/event["radius"]
    r = np.hypot(u,v)
    a = np.arctan2(v,u)+event["seed"]*2.39996323
    lip = .69+.058*np.sin(5*a)+.04*np.sin(11*a+2)+.02*np.cos(19*a)
    bowl = np.clip((lip-r)/.18,0,1)
    h = bowl*bowl*(3-2*bowl)*(1-.87*r*r)
    if event["cracks"]:
        phase = event["cracks"]*a + .66*np.sin(3*a+4*r)+.38*np.sin(27*r)
        cracks = np.exp(-14*(1-np.cos(phase)))
        h += (.32*cracks+.045*np.sin(8*a+16*r))*np.minimum(1,3*r)
    return event["depth"]*np.clip(h,0,1)*np.clip((1-r)*4,0,1)


class Impacts(Deformation):
    def __init__(self,world,items,epoch):
        super().__init__(world)
        self.items = items
        self.events = []
        for q in items:
            if "crater" not in q: continue
            x,y,_ = q.get("at",[0,0,0])
            e = dict(radius=.96,depth=.36,duration=.18,seed=7,cracks=8) | q["crater"]
            self.events.append(dict(e,x=x,y=y,start=q.get("t",0)+e.get("delay",0)))
        self.old_coords = self.base.solid_xyz
        if self.old_coords is None:
            self.base.solid_xyz = self.base.V.astype(np.float32)
            self.base.solid_xyz[:,2] = 0
        self.rows = np.array([[e["x"],e["y"],0,0,2*e["radius"],e["depth"],0,0]
                              for e in self.events],float)
        self.shoes = EMPTY
        self.epoch = epoch
        self.update(EMPTY)
        self.water = getattr(world,"fluid",None)
        if self.water is not None:
            w = self.water
            self.resident = w.resident
            # 描画用の三角形から水底を求め、巻き戻し時も格子の切削量を再利用する。
            self.depths = []
            for i in range(len(self.events)):
                self.rows[i,7] = 1
                self.update(EMPTY)
                self.depths.append(self.offset(w.x,w.y) if self.active else np.zeros_like(w.x))
                self.rows[i,7] = 0
            self.update(EMPTY)
            w.resident = False
            w.damage = self
            self.restart(epoch)

    def _spacing(self,spacing):
        r = self.rows[:,4].max()*.5
        return max(r/65,min(r/25,spacing))

    def _samples(self,xy):
        indices,values,counts = [],[],[]
        for e in self.events:
            h = fracture(*xy.T,e)
            idx = np.flatnonzero(h>0)
            indices.append(idx)
            values.append(h[idx])
            counts.append(len(idx))
        if len(self.shoes):
            i,h,n = _profiles(self.native,self.cache,xy,self.box,self.shoes[:,:6])
            indices.append(i)
            values.append(h)
            counts.extend(n)
        return np.concatenate(indices),np.concatenate(values),np.array(counts)

    def update(self,prints):
        self.shoes = prints
        super().update(np.vstack((self.rows,prints)) if len(prints) else self.rows)

    def fractions(self,t):
        for e in self.events:
            u = min(1,max(0,(t-self.epoch-e["start"])/e["duration"]))
            yield 1-(1-u)**3

    def water_depth(self,t):
        cut = np.zeros_like(self.depths[0])
        for depth,k in zip(self.depths,self.fractions(t)):
            if k: np.maximum(cut,depth*k,out=cut)
        return cut

    def seek(self,t):
        progress = list(self.fractions(t))
        if not np.array_equal(self.rows[:,7],progress):
            self.rows[:,7] = progress
            self.update(self.shoes)

    def restart(self,epoch):
        self.epoch = epoch
        self.seek(epoch)
        if self.water is not None:
            self.water._reset(self.water.tick_at(epoch))

    def upload(self,renderer):
        if self.dirty:
            renderer.replace_ground(self.part,self.topology)
            self.dirty = self.topology = False

    def detach(self,stage):
        super().update(EMPTY)
        self.part.solid_xyz = self.old_coords
        if stage.R is not None and not stage._cleared:
            self.upload(stage.R)
        stage.world.ground.deformation = None
        if self.water is not None:
            self.water.damage = None
            self.water.resident = self.resident
            self.water.steps = None
            self.water._reset()


def bind(stage,items,epoch=0.,*,plan=None):
    structures = [q for q in items if "demolition" in q]
    if structures:
        if len(structures)!=1 or any("crater" in q for q in items):
            raise ValueError("場面には demolition を1件指定。複数回の衝撃は hits を使用")
        if stage.world is None or stage.world.ground.tri is None:
            raise ValueError("物理破砕には地面のある場面が必要です")
        from .ruins import Demolition
        return Demolition(stage,items,epoch,plan=plan)
    events = [q for q in items if "crater" in q]
    if not events: return None
    if len(events)>8:
        raise ValueError("地形破壊は1場面に8か所まで")
    for q in events:
        cues([q | dict(t=0)])  # 通しの秒数にはカットの開始が加算済み
    if stage.world is None or stage.world.ground.tri is None:
        raise ValueError("crater には地面のある場面が必要です")
    damage = Impacts(stage.world,items,epoch)
    stage.world.ground.deformation = damage
    return damage


def draw_ground(stage,plan,frame):
    damage = getattr(stage,"damage",None)
    if damage is None or damage.items is not plan.impacts:
        if damage is not None:
            damage.detach(stage)
        stage.damage = damage = bind(stage,plan.impacts,plan=plan)
        if plan.footsteps is not None and plan.footsteps.deformation is not None:
            if damage is not None:
                plan.footsteps.deformation = damage
            stage.world.ground.deformation = plan.footsteps.deformation
    if damage is not None:
        damage.seek(frame/plan.fps)
        damage.upload(stage.R)
