# Copyright (c) 2027 Lida
"""三角面ごとの有限体積。共有辺で逆符号の流量を足し、境界は閉じる。"""
import numpy as np


def area_of(faces):
    a,b,c = faces.transpose(1,0,2)
    return np.maximum(1e-12,.5*np.linalg.norm(np.cross(b-a,c-a),axis=1))


class Film:
    def __init__(self,tri,adj,regions):
        self.mode = "legacy"
        self.tri,self.regions = tri,regions
        i,k = np.where(adj>np.arange(len(tri))[:,None])
        j = adj[i,k]
        good = (adj[j]==i[:,None]).any(1)
        self.i,self.j = i[good],j[good]
        self.left = tri[self.i,(k[good]+1)%3]
        self.right = tri[self.i,(k[good]+2)%3]
        self.kg = np.zeros(len(tri))
        self.level = np.zeros(17)
        self.incoming = self.removed = self.lost = self.moved = 0.
        self.last_error = self.exported = 0.
        self.fractions = self.budget = self.outlets = None
        self.replenished = 0.
        self.drainage = None
        self.masked = 0.
        self.held = 0.
        self.held_face = None
        self.hidden_faces = None

    def clear_hidden(self,bead_mass=0.):
        if self.hidden_faces is None: return
        amount = self.kg[self.hidden_faces].sum()+bead_mass
        self.kg[self.hidden_faces] = 0.
        self.masked += amount
        self.removed += amount

    def catchments(self,vertices,anchors,radius_mm):
        """同じ部位の共有辺をたどり、近い発生点へ集まる範囲を求める。"""
        if self.mode!="legacy":
            from ..wetting.film import catchments
            self.drainage = catchments(vertices,self.tri,self.i,self.j,anchors,radius_mm,self.regions)
            self.anchor = anchors.copy()
            self.center = vertices[self.tri].mean(1)
            self.radius = radius_mm*.001
            return
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import dijkstra
        same = self.regions[self.i]==self.regions[self.j]
        i,j = self.i[same],self.j[same]
        center = vertices[self.tri].mean(1)
        d = np.maximum(1.e-10,np.linalg.norm(center[i]-center[j],axis=1))
        n = len(center)
        graph = coo_matrix((d,(i,j)),(n,n)).tocsr()
        dist,_,source = dijkstra(graph,directed=False,indices=anchors,min_only=True,
                                 return_predecessors=True,limit=radius_mm*.001)
        inverse = np.full(n,-1,int)
        inverse[anchors] = np.arange(len(anchors))
        selected = np.flatnonzero(np.isfinite(dist)&(source>=0))
        self.drainage = selected,inverse[source[selected]]
        self.anchor = anchors.copy()
        self.center = center
        self.radius = radius_mm*.001

    def supply(self,area,level,beads,group,target,attached,location=None):
        # 皮膚の残量の増分を面積密度で入力。物理計算の全身面積とは独立。
        if not hasattr(self,"rest"):
            self.rest = area.copy()
        change = (level-self.level)[self.regions]*.028*self.rest
        incoming = change.clip(0)
        if self.fractions is not None:
            gross = np.bincount(self.regions,incoming,17)
            if self.budget is not None:
                # 既に濡れている部位の接触・離脱による減少を、分泌の範囲内で補う。
                expected = .028*level*np.bincount(self.regions,self.rest,17)
                stored = np.bincount(self.regions,self.kg,17)+np.bincount(group,beads,17)
                extra = np.minimum(expected-stored-gross,self.budget-gross).clip(0)
                extra[level<self.level] = 0.
                self.replenished += extra.sum()
                if self.outlets is None:
                    gross += extra
                    incoming = self.fractions*gross[self.regions]
                else:
                    incoming = (self.fractions*gross[self.regions]+
                                self.outlets*extra[self.regions])
            else:
                incoming = self.fractions*gross[self.regions]
        self.level = level.copy()
        self.incoming += incoming.sum()
        self.kg += incoming
        def total(region,values):
            return np.bincount(region,values,minlength=17)
        film = total(self.regions,self.kg)
        available = film+total(group,beads*attached)
        loss = np.minimum(available,total(self.regions,(-change).clip(0)))
        fraction = loss/np.maximum(available,1e-20)
        self.kg *= 1-fraction[self.regions]
        beads[attached] *= 1-fraction[group[attached]]
        self.removed += loss.sum()
        # 分泌が増えた部位だけで新しい滴を作る。静止時に合流分を消さない。
        demand = (target-beads).clip(0)*attached
        if self.drainage is not None:
            face,owner = self.drainage
            if location is not None:
                # すでに発生点から離れた滴へ遠方の新しい水を送らない。
                drift = np.linalg.norm(self.center[location]-self.center[self.anchor],axis=1)
                demand[drift>self.radius] = 0.
            local = np.bincount(owner,incoming[face],len(beads))
            draw = np.minimum(demand,.68*local)
            beads += draw
            self.kg[face] -= incoming[face]*(draw/np.maximum(local,1.e-20))[owner]
            return
        amount = np.minimum(total(self.regions,incoming)*.68,total(group,demand))
        beads += demand*(amount/np.maximum(total(group,demand),1e-20))[group]
        self.kg -= incoming*(amount/np.maximum(total(self.regions,incoming),1e-20))[self.regions]

    def flow(self,vertices,faces,area,props,dt):
        if self.mode!="legacy":
            from ..wetting.film import flow
            moved,self.thickness = flow(self.kg,vertices,faces,area,props[:,self.regions],dt,
                                       self.i,self.j,self.left,self.right,quality=self.mode)
            self.moved += moved
            return
        rho,mu,sigma,_ = props[:,self.regions]
        i,j = self.i,self.j
        center = faces.mean(axis=1)
        length = np.linalg.norm(vertices[self.left]-vertices[self.right],axis=1)
        distance = np.maximum(.0006,np.linalg.norm(center[i]-center[j],axis=1))
        # 極小面の圧力勾配は0.6 mmの分解能まで。移動度は上流側で評価。
        width = length/distance
        def net(q):
            return np.bincount(j,q,len(area))-np.bincount(i,q,len(area))
        steps = max(1,int(np.ceil(dt*60)))
        for _ in range(steps):
            h = self.kg/(rho*area)
            smooth = np.minimum(h,.00015)
            curvature = net(width*(smooth[i]-smooth[j]))/np.maximum(area,3.6e-7)
            pressure = rho*9.81*center[:,2]-sigma*curvature
            diff = pressure[i]-pressure[j]
            donor = np.where(diff>=0,i,j)
            mobility = rho[donor]*smooth[donor]**3/(3*mu[donor])
            dm = width*mobility*diff*dt/steps
            out = np.bincount(donor,abs(dm),len(area))
            dm *= np.minimum(1,.45*self.kg/np.maximum(out,1e-30))[donor]
            self.kg += net(dm)
            self.moved += abs(dm).sum()
        self.thickness = self.kg/(rho*area)

    def stored(self):
        if not self.held: return self.kg
        total = self.kg.copy()
        total[self.held_face] += self.held
        return total

    def balance(self,beads):
        residual = self.kg.sum()+self.held+beads.sum()+self.lost+self.removed+self.exported-self.incoming
        self.last_error = max(self.last_error,abs(residual))
        if not np.isfinite(residual) or self.last_error>1e-10 or self.kg.min()<-1e-15:
            raise ArithmeticError("水膜と滴の質量収支を確認してください")
        return dict(film_g=(self.kg.sum()+self.held)*1000,beads_g=beads.sum()*1000,
                    source_g=self.incoming*1000,removed_g=self.removed*1000,masked_g=self.masked*1000,
                    departed_g=self.lost*1000,transport_g=self.moved*1000,
                    export_g=self.exported*1000,refill_g=self.replenished*1000,
                    max_error_g=self.last_error*1000)
