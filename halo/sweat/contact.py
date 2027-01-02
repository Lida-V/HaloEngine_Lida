# Copyright (c) 2027 Lida
"""肌の有限体積から、二層布と液橋を持つ毛束へ。長さ m、質量 kg。"""
import numpy as np
from scipy.sparse import coo_matrix, diags, bmat
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from ..core.geom import Tree,components,normals
from ..world.rain_garment import HAIR,ORNAMENT,part_kind
from .filmflow import area_of
from .impact import Impacts
from .reservoir import Reservoir
from .fabric import Weave,conductance


def edges(t):
    return np.unique(np.sort(np.vstack([t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]]),axis=1),axis=0).T


def lump(v,t):
    return np.bincount(t.ravel(),np.repeat(area_of(v[t])/3,3),len(v))


def pose(a,M,ix):
    skin = np.einsum("ij,ijab->iab",a["w"][ix],M[a["j"][ix]])
    A = skin[:,:,:3]
    return np.einsum("ijk,ik->ij",A,a["p"][ix])+skin[:,:,3],A


def local_shift(A,shift):
    """変位ゼロの節点では擬似逆行列も不要。縮退した骨変換は同じ pinv で扱う。"""
    moved = np.flatnonzero((shift!=0).any(1))
    if len(moved)>.8*len(A):
        return np.einsum("ijk,ik->ij",np.linalg.pinv(A),shift)
    local = np.zeros_like(shift)
    if len(moved):
        local[moved] = np.einsum("ijk,ik->ij",np.linalg.pinv(A[moved]),shift[moved])
    return local


def transfer(film,faces,request):
    # 同じ面に複数点が来ても取り過ぎない。
    demand = np.bincount(faces,request,len(film.kg))
    # 分配後に合算し直すと、丸めにより吸い切った面がごく小さい負量になる。
    budget = np.minimum(film.kg,demand)
    ratio = np.divide(budget,demand,out=np.zeros_like(demand),where=demand>0.)
    taken = request*ratio[faces]
    film.kg[:] -= budget
    film.exported += budget.sum()
    return taken


class Cloth:
    def __init__(self,v,t,capacity,opt,weave=Weave()):
        self.opt = opt
        area = lump(v,t)
        self.cap = area*capacity*.0005
        self.kg = np.zeros((2,len(v)))
        self.weave = weave
        L = conductance(v,t,capacity,opt,weave)
        Z = diags(self.cap*opt.wick*.85*(.6/weave.thickness_mm)**2)
        self.L = bmat([[L+Z,-Z],[-Z,L+Z]],format="csc")
        self.c = np.tile(np.maximum(self.cap,1e-16),2)
        self.dt = None

    def step(self,dt):
        if self.dt!=dt:
            self.solve = splu(diags(self.c,format="csc")+dt*self.L).solve
            self.dt = dt
        # 隠的に飽和度を解く。容量が小さい角でも水は負にならない。
        saturation = self.solve(self.kg.ravel())
        self.kg[:] = (self.c*saturation).reshape(self.kg.shape)
        dry = self.kg[1]*(-np.expm1(-dt*self.opt.drying/160))
        self.kg[1] -= dry
        return dry.sum()

    def receive(self,p,tree,film,dt):
        q,face = tree.near(p)
        dist = np.linalg.norm(q-p,axis=1)
        contact = np.maximum(0.,1-dist/.004)
        room = np.maximum(0,self.cap-self.kg[0])
        self.kg[0] += transfer(film,face,room*(-np.expm1(-dt*self.opt.wick*contact*1.8)))
        return self.step(dt)


def root_distances(v,labels,i,j):
    """連結した毛束の上端3.5 mmを固定端と仮定し、面の辺に沿った距離を測る。"""
    from scipy.sparse.csgraph import dijkstra
    _,group = np.unique(labels,return_inverse=True)
    high = np.full(group.max()+1,-np.inf)
    np.maximum.at(high,group,v[:,2])
    roots = np.flatnonzero(v[:,2]>=high[group]-.0035)
    weight = np.maximum(1.e-10,np.linalg.norm(v[i]-v[j],axis=1))
    graph = coo_matrix((weight,(i,j)),(len(v),len(v))).tocsr()
    length = dijkstra(graph,indices=roots,directed=False,min_only=True)
    return np.where(np.isfinite(length),length,0.)


def deflection(opt,span,wet,sigma):
    # 円断面の片持ち梁。液橋の周長に表面張力と濡れに応じた投影係数を掛ける。
    radius = .5e-6*opt.diameter_um
    inertia = np.pi*radius**4/4
    modulus = 1.e9*(opt.dry_gpa+(opt.wet_gpa-opt.dry_gpa)*wet)
    load = np.pi*radius*sigma*np.sqrt(wet)
    return load*span**3/(3*modulus*inertia)


class Locks:
    def __init__(self,v,t,opt):
        self.opt = opt
        label = components(len(v),t)
        cell = np.column_stack((label,np.floor(v/.0035).astype(int)))
        _,self.ix,inv = np.unique(cell,axis=0,return_index=True,return_inverse=True)
        self.inv = inv.ravel()
        self.label = label[self.ix]
        self.cap = np.bincount(self.inv,lump(v,t),len(self.ix))*.012
        self.kg = np.zeros_like(self.cap)
        self.shift = np.zeros((len(self.ix),3))
        self.speed = self.shift.copy()
        self.link = self.kg>0
        self.bridges = np.empty((0,2),int)
        self.mobility = np.clip((v[:,2].max()-v[self.ix,2])/.046,0,1)**2
        i,j = edges(self.inv[t])
        distinct = i!=j
        self.along = i[distinct],j[distinct]
        if opt.diameter_um:
            self.span = root_distances(v[self.ix],self.label,*self.along)
            self.mobility = np.minimum(1.,self.span/.007)
        self.transported = 0.
        A = coo_matrix((np.ones(len(i)),(i,j)),(len(self.ix),)*2).tocsr()
        A = A+A.T
        self.smooth = diags(1/np.maximum(1,np.asarray(A.sum(1)).ravel()))@A

    def spread(self,p,dt):
        # 毛束の表面と、既に形成した液橋を通して水分をやり取りする。
        if not self.opt.diffusion: return
        i,j = self.along
        if len(self.bridges):
            i = np.r_[i,self.bridges[:,0]]
            j = np.r_[j,self.bridges[:,1]]
        d = p[i]-p[j]
        factor = 8.e-6*self.opt.diffusion/np.maximum(1.e-6,(d*d).sum(1))
        capacity = np.minimum(self.cap[i],self.cap[j])
        conduct = factor*capacity
        both = np.bincount(i,conduct,len(p))+np.bincount(j,conduct,len(p))
        # 同時に全隣接点が飽和していても、受け側の空きを超えない係数。
        scale = np.minimum(dt,.65*self.cap/np.maximum(both,1.e-30))
        wet = self.kg/np.maximum(self.cap,1.e-20)
        exchange = np.minimum(scale[i],scale[j])*conduct*(wet[i]-wet[j])
        self.kg += np.bincount(j,exchange,len(p))-np.bincount(i,exchange,len(p))
        self.transported += abs(exchange).sum()

    def move(self,p,q,normal,dt,sigma=.071):
        opt = self.opt
        wet = np.clip(self.kg/np.maximum(1.e-20,self.cap),0,1)
        current = p+self.shift
        dist = np.linalg.norm(q-current,axis=1)
        # 液橋は形成時より遠くまで維持。乾いた点や切れた橋を解放。
        self.link = (opt.adhesion>0)&(wet>.002)&(dist<np.where(self.link,.0025+.004*np.cbrt(wet),.0025))
        gap = ((p-q)*normal).sum(1)
        pull = self.link.astype(float)*np.sqrt(wet)*opt.adhesion
        if opt.diameter_um:
            flex = deflection(opt,self.span,wet,sigma)
            reach = np.minimum(np.maximum(0,gap-.00012),flex*opt.adhesion*self.link)
        else:
            reach = np.maximum(0,gap-.00012)*np.minimum(1.,pull)
        target = -normal*reach[:,None]
        active = np.flatnonzero(wet>.002)
        self.bridges = self.bridges[np.all(wet[self.bridges]>.002,axis=1)]
        if len(active)>1 and opt.clump:
            pairs = cKDTree(current[active]).query_pairs(.002,output_type="ndarray")
            a,b = active[pairs].T
            candidate = np.column_stack((a,b))[self.label[a]!=self.label[b]]
            links = np.unique(np.vstack([candidate,self.bridges]),axis=0)
            i,j = links.T
            distance = np.linalg.norm(current[j]-current[i],axis=1)
            moisture = np.minimum(wet[i],wet[j])
            keep = distance<.002+.0025*np.cbrt(moisture)
            self.bridges = links[keep]
            a,b = self.bridges.T
            # 近接する別束間で両側へ等量の引力。
            fraction = .42*np.sqrt(moisture[keep])
            if opt.diameter_um:
                available = np.minimum(flex[a],flex[b])
                fraction = np.minimum(.48/opt.clump,
                    available/np.maximum(1.e-12,np.linalg.norm(p[b]-p[a],axis=1)))
            force = (p[b]-p[a])*fraction[:,None]
            attraction = np.zeros_like(p)
            np.add.at(attraction,a,force)
            np.add.at(attraction,b,-force)
            target += opt.clump*attraction/np.maximum(1,np.bincount(self.bridges.ravel(),minlength=len(p)))[:,None]
        target = (.55*target+.45*(self.smooth@target))*self.mobility[:,None]
        # 暗黙ばね。既に肌の内側にある点をさらに押し込まない。
        self.speed = (self.speed+dt*820*(target-self.shift))/(1+dt*44+dt*dt*820)
        self.shift += dt*self.speed
        self.shift -= normal*np.minimum(0,np.maximum(0,gap-.00008)+(normal*self.shift).sum(1))[:,None]
        self.shift *= np.minimum(1,.004/np.maximum(1.e-12,np.linalg.norm(self.shift,axis=1)))[:,None]

    def receive(self,p,tree,film,dt):
        current = p+self.shift
        q,face = tree.near(current)
        contact = np.maximum(0,1-np.linalg.norm(q-current,axis=1)/.0025)
        self.kg += transfer(film,face,(self.cap-self.kg).clip(0)*(-np.expm1(-dt*contact*4)))
        self.spread(current,dt)
        dry = self.kg*(-np.expm1(-dt*self.opt.drying/65))
        self.kg -= dry
        self.move(p,q,tree.normal(face),dt,film.sigma[face] if self.opt.diameter_um else .071)
        return dry.sum()


class Contact:
    def __init__(self,s,opt,law,materials=None):
        self.items = []
        self.impacts = Impacts(opt.sweep)
        self.reservoir = None
        self.dry = self.error = 0.
        self.opt = opt
        unused = set(materials or {})
        default = Weave(thickness_mm=opt.thickness_mm,ratio=opt.ratio)
        for p in s.base.parts.values():
            local,weave = (materials or {}).get(p.name,(opt,default))
            kind = part_kind(p.name)
            if (not p.W or p.name not in s.R.mesh or kind==ORNAMENT or
                    p.name in getattr(s.base,"helpers",()) or
                    any(k in p.name.lower() for k in ("nail","wing","羽","石","飾り","花","刺しゅう"))):
                continue
            hair = kind==HAIR or any(m.role=="hair" for m in p.mats)
            mask = np.array([m.visible and m.role==("hair" if hair else "cloth") for m in p.mats])
            t = p.T[mask[p.mat]]
            if not len(t): continue
            unused.discard(p.name)
            # 部品の指定があっても、演出で保護した材質へは水を渡さない。
            if not (opt.wet_hair if hair else opt.wet_cloth): continue
            if hair:
                if not (local.adhesion or local.clump): continue
                model = Locks(p.V,t,local)
            else:
                capacity = law.fabric if weave.capacity is None else weave.capacity
                if not (capacity and local.wick): continue
                model = Cloth(p.V,t,capacity,local,weave)
            if hair:
                tri = model.inv[t]
                model.tri = tri[(np.diff(np.sort(tri,axis=1),axis=1)>0).all(1)]
            else:
                model.tri = t
            for m,take in zip(p.mats,mask):
                if take and not m.vcol and getattr(m,"ink_color",None) is None:
                    m.vcol = True
                    s._cleared = True
            self.items.append((p,model))
        if unused: raise ValueError(f"衣服・髪に見つからない部品 {sorted(unused)}")

    def geometry(self,R,M):
        posed = []
        for part,model in self.items:
            a = R.mesh[part.name][1]
            cloth = isinstance(model,Cloth)
            p,A = pose(a,M,slice(None) if cloth else model.ix)
            posed.append((part,model,a,p,A))
        return posed

    def update(self,R,posed,v,drops,dt,preload,restore,centers,r):
        film = drops.film
        inner = outer = hair = motion = along = 0.
        links = pairs = 0
        tree = Tree(v,drops.tri)
        if drops.mode=="bake" and restore is not None: drops.contact_tree = tree
        objects = [(model,p if isinstance(model,Cloth) else p+model.shift)
                   for _,model,_,p,_ in posed if len(model.tri)]
        if self.reservoir is None:
            self.reservoir = Reservoir()
            for _,model,_,p,_ in posed:
                if isinstance(model,Cloth):
                    q,face = tree.near(p)
                    contact = np.maximum(0.,1-np.linalg.norm(q-p,axis=1)/.004)
                    self.reservoir.register(model,film.regions[face],contact)
        if preload is not None:
            self.reservoir.project(preload)
        before = drops.mass.copy()
        if getattr(drops,"tears",None): drops.tears.wipe(drops,v,centers,r,dt)
        info = self.impacts.resolve(drops,tree,centers,r,objects,dt)
        # 今回の流入・再衝突で非表示部位に移った分は、布や髪が吸う前に除く。
        film.clear_hidden()
        scale = np.cbrt(drops.mass/np.maximum(before,1.e-30))
        r *= scale
        drops.height *= scale
        for part,model,a,p,A in posed:
            if isinstance(model,Cloth):
                self.dry += model.receive(p,tree,film,dt)
                inner += model.kg[0].sum()
                outer += model.kg[1].sum()
                wet = model.kg[1]/np.maximum(model.cap,1.e-20)
                if restore is None or not wet.any(): continue
                b = a.copy()
            else:
                self.dry += model.receive(p,tree,film,dt)
                hair += model.kg.sum()
                along += model.transported
                links += int(model.link.sum())
                pairs += len(model.bridges)
                motion = max(motion,np.linalg.norm(model.shift,axis=1).max())
                if restore is None or (not model.kg.any() and not motion): continue
                wet = (model.kg/np.maximum(1.e-20,model.cap))[model.inv]
                b = a.copy()
                local = local_shift(A,model.shift)
                b["p"] += local[model.inv]
                change = normals(b["p"].astype(float),part.T)-normals(a["p"].astype(float),part.T)
                b["n"] += change
                b["sn"] += change
            if np.any((model.kg<-1.e-14)|(model.kg>model.cap+1.e-14)):
                raise ArithmeticError(f"{part.name} の保水量を確認してください")
            b["c"][:,:3] *= 1-model.opt.stain*np.sqrt(np.clip(wet,0,1))[:,None]
            restore.append((part,a))
            R.replace(part,b)
        initial = self.reservoir.added
        dry = self.dry+self.reservoir.released
        residual = inner+outer+hair+dry-initial-film.exported
        if not np.isfinite(residual) or abs(residual)>1.e-10:
            raise ArithmeticError("布・毛髪の水分収支を確認してください")
        self.error = max(self.error,abs(residual))
        return dict(inner_g=inner*1000,outer_g=outer*1000,locks_g=hair*1000,
                    preload_g=initial*1000,dried_g=dry*1000,skin_links=links,
                    projected_out_g=self.reservoir.released*1000,
                    hair_links=pairs,shift_mm=motion*1000,along_g=along*1000,
                    contact_error_g=self.error*1000,**info)

    def report(self):
        for index,(part,model) in enumerate(self.items):
            cloth = isinstance(model,Cloth)
            wet = model.kg/np.maximum(model.cap,1.e-20)
            yield dict(id=index,name=part.name,kind="cloth" if cloth else "hair",
                       nodes=len(model.cap),capacity_g=(2 if cloth else 1)*model.cap.sum()*1000,
                       total_g=model.kg.sum()*1000,outer_g=model.kg[1].sum()*1000 if cloth else 0.,
                       wet_nodes=int(np.count_nonzero((wet.max(0) if cloth else wet)>.002)),
                       max_saturation=wet.max(),stain=model.opt.stain)

    def save(self,out,drops,free,verbose):
        import csv
        data = list(self.report())
        if data:
            with (out/"materials.csv").open("x",newline="",encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f,fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)
        if not verbose: return
        payload = dict(skin_tri=drops.tri,film_kg=drops.film.stored(),film_m=drops.film.thickness,
                       chest_held_kg=drops.film.held,chest_face=-1 if drops.film.held_face is None else drops.film.held_face,
                       drop_face=drops.face,drop_weights=drops.weights,drop_kg=drops.mass,
                       air_seconds=drops.free,air_position=drops.air,air_velocity=drops.velocity)
        for index,(_,model) in enumerate(self.items):
            for key in ("kg","cap","ix","inv","shift","bridges","link","span"):
                if hasattr(model,key): payload[f"m{index}_{key}"] = getattr(model,key)
        for j,patch in free.patches.items():
            payload[f"d{j}_position"] = patch.x
            payload[f"d{j}_velocity"] = patch.u
        np.savez_compressed(out/"detail.npz",**payload)
