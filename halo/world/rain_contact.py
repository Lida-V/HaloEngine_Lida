# Copyright (c) 2026 Lida
"""雨の動的な衝突先。配置物は局所三角面、体はカプセル、髪と裾は変形後の三角面。"""
import numpy as np
from . import tracks
from .mesh import rotz
from .rain_garment import Garment, Surface, HAIR, HEM, ORNAMENT

MOVING, ACTOR = 2, 3


class Moving:
    def __init__(self, world, meshes):
        objects = {o["key"]:o for o in getattr(world,"tracked",())}
        self.entries = []
        for key,tree in meshes.trees:
            obj = objects[key]
            radius = np.linalg.norm(tree.V[:,:2],axis=1).max()
            self.entries.append((obj,tracks.rest(obj),tree,radius,tree.V[:,2].max()+.01))

    def apply(self, t, xy, top, kind, ceiling):
        """移動・回転・拡縮を逆変換し、上から落下線と実際の面の交点を取る。"""
        for obj,base,tree,radius,z0 in self.entries:
            pose = tracks.sample(obj,t)
            k = pose[4]/base[4]
            r = radius*k
            candidates = np.flatnonzero((abs(xy[:,0]-pose[0])<=r) & (abs(xy[:,1]-pose[1])<=r)
                                        & (top<pose[2]+k*z0))
            if not len(candidates):
                continue
            p = (xy[candidates]-pose[:2]) @ rotz(pose[3]-base[3])[:2,:2]/k
            origin = np.empty((len(p),3))
            origin[:,:2],origin[:,2] = p,z0
            distance,_ = tree.ray(origin,[0.,0.,-1.])
            z = pose[2]+(z0-distance)*k
            hit = z>top[candidates]
            if ceiling is not None:
                # 屋根の下に既にいた粒を上面へ吸い上げない。上昇分は含める。
                prev = tracks.sample(obj,ceiling[0])
                hit &= z<=ceiling[1][candidates]+max(0.,pose[2]-prev[2])+.00001
            rows = candidates[hit]
            top[rows],kind[rows] = z[hit],MOVING


class Body:
    """髪・布が使う体の寸法に手と足を追加し、骨格→世界の変換を描画とそろえる。"""
    def __init__(self, stage):
        from ..move.sway import capsules
        from ..move.shape import of
        rig = stage.rig
        shape = of(rig)
        raw = [(name,a,b,r) for name,a,b,r,_ in capsules(rig)]
        raw += [cap for cap in shape.trunk if cap[0] in ("Pelvis","Spine")]
        for side in "LR":
            for bone,r in (("Hand",shape.limb["Hand"]*1.45),("Foot",shape.half*.82)):
                name = f"{bone}.{side}"
                i = rig.i[name]
                raw.append((name,rig.H[i],rig.T[i],r))
        self.indices = np.array([rig.i[name] for name,_,_,_ in raw])
        self.ends = np.array([(a,b) for _,a,b,_ in raw])-rig.H[self.indices,None,:]
        self.radius = np.array([r for _,_,_,r in raw])*stage.scale
        self.kinds = np.full(len(raw),ACTOR,np.uint32)
        self.garment = Garment(stage.base)
        if np.any(self.garment.codes==HAIR):
            # 揺れ止め用の頭カプセルは髪を含む。髪より先に空中で雨を
            # 止めないよう、頭部の肌から幅と上端を測り直す。
            face = stage.base.face
            if "Head" in face.W:
                v = face.V[face.W["Head"]>.6]
                head = self.indices==rig.i["Head"]
                if len(v) and np.ptp(v[:,1])>.06:
                    self.radius[head] = np.minimum(self.radius[head],np.ptp(v[:,1])*.5*stage.scale)
                    limit = v[:,2].max()-rig.H[rig.i["Head"],2]-self.radius[head]/stage.scale
                    self.ends[head,:,2] = np.minimum(self.ends[head,:,2],limit[:,None])

    def pose(self,D,P,root):
        points = self.ends @ D[self.indices].transpose(0,2,1)+P[self.indices,None,:]
        return points @ root[:3,:3].T+root[:3,3]

    def triangles(self,t):
        return self.surface(t).triangles

    def apply(self,t,xy,top,kind,ceiling):
        self._body(t,xy,top,kind,ceiling)
        if len(self.garment.codes):
            prev = self.surface(ceiling[0]) if ceiling is not None else None
            self.surface(t).apply(xy,top,kind,ceiling,prev)

    def _body(self,t,xy,top,kind,ceiling):
        ends = self.at(t)
        r = self.radius
        lo = np.min(ends[:,:,:2],axis=1)-r[:,None]
        hi = np.max(ends[:,:,:2],axis=1)+r[:,None]
        a,b = lo.min(0),hi.max(0)
        rows = np.flatnonzero((xy[:,0]>=a[0]) & (xy[:,0]<=b[0]) &
                              (xy[:,1]>=a[1]) & (xy[:,1]<=b[1]))
        if not len(rows):
            return
        # 線分上の球のうち、雨の鉛直線との交点が最高となるものを解析的に選ぶ。
        # 両端への丸めで半球の部分も含め、真上を向く骨は高い端の球を使う。
        u = ends[:,0]
        d = ends[:,1]-u
        dx,dy,dz = d.T
        horiz = dx*dx+dy*dy
        safe = np.maximum(horiz,1e-15)
        px = xy[rows,0,None]-u[:,0]
        py = xy[rows,1,None]-u[:,1]
        rr = r*r-(px*dy-py*dx)**2/safe
        t0 = (px*dx+py*dy)/safe
        k = t0+dz*np.sqrt(np.maximum(0.,rr)/(safe*(safe+dz*dz)))
        k = np.where(horiz<1e-15,dz>0,np.clip(k,0,1))
        h2 = r*r-(px-k*dx)**2-(py-k*dy)**2
        z = u[:,2]+k*dz+np.sqrt(np.maximum(h2,0.))
        ok = h2>=0
        if ceiling is not None:
            rise = np.maximum(0.,(ends-self.at(ceiling[0]))[:,:,2].max(1))
            ok &= z<=ceiling[1][rows,None]+rise+.00001
        high = np.max(np.where(ok,z,-np.inf),axis=1)
        hit = high>top[rows]
        top[rows[hit]],kind[rows[hit]] = high[hit],ACTOR


class Timeline(Body):
    def __init__(self,stage,plan,cuts):
        super().__init__(stage)
        self.fps = plan.fps
        self.points = np.stack([self.pose(plan.D[:,f],plan.P[:,f],plan.root[f])
                                for f in range(plan.F)])
        self.cuts = {start for start,_ in cuts}
        self.D,self.P,self.root = plan.D,plan.P,plan.root
        self.weights = plan.w
        self.drive = stage.base.drive(plan.D) if self.garment.keys else {}
        self.frames,self.samples = {},{}

    def _time(self,t):
        f = min(max(0.,self.fps*t),len(self.points)-1)
        i = int(f)
        return i,0. if (i+1) in self.cuts else f-i

    def at(self,t):
        i,k = self._time(t)
        if not k: return self.points[i]
        return self.points[i]+k*(self.points[i+1]-self.points[i])

    def _frame(self,i):
        if i not in self.frames:
            if len(self.frames)>=3:
                self.frames.pop(next(iter(self.frames)))
            self.frames[i] = self.garment.pose(self.D,self.P,self.root[i],i,self.weights,self.drive)
        return self.frames[i]

    def surface(self,t):
        # 長編でも頂点を全コマ分保持しない。前時刻の丸め誤差をそろえて再利用。
        key = round(t,10)
        if key not in self.samples:
            i,k = self._time(t)
            v = self._frame(i)
            if k:
                v = v+k*(self._frame(i+1)-v)
            if len(self.samples)>=3:
                self.samples.pop(next(iter(self.samples)))
            self.samples[key] = Surface(self.garment,v)
        return self.samples[key]


class Live(Body):
    """120Hzのゲーム姿勢を60Hzの流体と同期。描画を間引いても雨を同じ姿勢で進める。"""
    current = None

    def record(self, game,D,P):
        fluid = game.st.world.fluid
        tick = fluid.tick_at(game.time)
        if self.current is not None and tick==self.tick:
            return
        if self.current is not None and fluid.resident:
            # 前の刻みを描画しなかった場合、2姿勢の履歴を上書きする前に衝突を解く。
            renderer=game.st.R
            if getattr(renderer,"_water_tick",-1)<self.tick or getattr(renderer,"_water_owner",None) is not fluid:
                from .fluid import DT
                from .resident import bind
                renderer._bind()
                bind(renderer,fluid,self.tick*DT,np.zeros(192,np.float32))
        self.previous = self.current
        root = game.actor_transform() @ game.st.root
        self.current = self.pose(D,P,root)
        drive = game.st.base.drive(D[:,None]) if self.garment.keys else {}
        pts = self.garment.pose(D[:,None],P[:,None],root,0,game.weights,drive)
        self.prior = getattr(self,"latest",None)
        self.latest = Surface(self.garment,pts)
        self.tick = tick
        if self.previous is None:
            self.previous = self.current
            self.prior = self.latest
            fluid.set_actor(self,tick)
        # 常駐描画は現在と前の姿勢だけを引き渡す。CPU側で同じ流体を進めない。
        if not fluid.resident: fluid.advance(game.time)

    def at(self,t):
        from .fluid import Simulation
        return self.previous if Simulation.tick_at(t)<self.tick else self.current

    def surface(self,t):
        from .fluid import Simulation
        return self.prior if Simulation.tick_at(t)<self.tick else self.latest
