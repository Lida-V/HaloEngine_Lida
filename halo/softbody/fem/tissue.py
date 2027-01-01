"""制作専用の組織推定・筋収縮と接触。表面とリグから作る演出用の材料分布。"""
import numpy as np
from scipy.sparse import csr_matrix
from ...core.coords import skel_to_world, R_WORLD_SKEL
from ...core.geom import Tree, outward, unit
from ..contact import bind, dot, protect, clip
from . import Solid, scalar, array


LAYERS = ("skin","fat","muscle","bone")
REGIONS = ("face","chest","waist","seat","upper_arm","forearm","thigh","calf")
DEFAULT = dict(skin=32000,fat=6200,muscle=23500,bone=170000,
               skin_mm=5,fat_mm=12,bone_mm=13,fiber_pa=24000)
JOINTS = dict(Head="face",Neck="face",UpperChest="chest",Chest="chest",Spine="waist",
              Pelvis="seat",UpperArm="upper_arm",Forearm="forearm",Hand="forearm",
              UpperLeg="thigh",LowerLeg="calf",Foot="calf",Shoulder="chest")


def check(d,keys):
    if not isinstance(d,dict) or d.keys()-set(keys):
        raise ValueError("組織または接触設定に不明な項目があります")


def segments(stage):
    rig = stage.rig
    result = []
    for i,name in enumerate(rig.names):
        key = name.split(".")[0]
        if key in JOINTS:
            a,b = skel_to_world(np.array([rig.H[i],rig.T[i]]),stage.scale)
            if np.linalg.norm(a-b)>1e-5:
                result.append((JOINTS[key],a,b))
    if not result:
        raise ValueError("組織の基準となる骨がありません")
    return result


def nearest(x,axes):
    dist = np.full(len(x),np.inf)
    region = np.zeros(len(x),int)
    direction = np.zeros_like(x)
    for name,a,b in axes:
        v = b-a
        w = x-a
        d = np.linalg.norm(w-np.clip(w@v/(v@v),0,1)[:,None]*v,axis=1)
        use = d<dist
        dist[use] = d[use]
        region[use] = REGIONS.index(name)
        direction[use] = v/np.linalg.norm(v)
    return dist*1000,region,direction


class Tissue:
    def __init__(self,x,t,skin,axes,cfg,count,material):
        check(cfg,["default","regions"])
        base = cfg.get("default",{})
        check(base,DEFAULT)
        regions = cfg.get("regions",{})
        check(regions,REGIONS)
        center = x[t].mean(1)
        distance,self.region,fiber = nearest(center,axes)
        mesh = Tree(skin.rest,outward(skin.rest,skin.faces))
        hit,face = mesh.near(center)
        depth = dot(hit-center,mesh.normal(face))*1000
        params = {key:np.zeros(len(t)) for key in DEFAULT}
        self.curves = np.zeros((count,len(REGIONS)))
        for i,name in enumerate(REGIONS):
            opt = regions.get(name,{})
            check(opt,[*DEFAULT,"activation","direction"])
            use = self.region==i
            for key,value in {**DEFAULT,**base,**opt}.items():
                if key in DEFAULT:
                    params[key][use] = scalar(value,0 if key.endswith("_mm") or key=="fiber_pa" else 1,
                                              120 if key.endswith("_mm") else 1e8,key)
            if "direction" in opt:
                d = array(opt["direction"],(3,),"direction")
                if np.linalg.norm(d)<1e-8:
                    raise ValueError("筋線維の向きがゼロです")
                fiber[use] = d/np.linalg.norm(d)
            if "activation" in opt:
                q = array(opt["activation"],(count,),"activation")
                if q.min()<0 or q.max()>.7:
                    raise ValueError("筋収縮は0〜0.7の範囲です")
                self.curves[:,i] = q
        # 表面をまたぐ要素は外層。骨軸周辺は剛性を高くして内部節点を固定する。
        tag = np.where(depth<=params["skin_mm"],0,
                       np.where(depth<=params["skin_mm"]+params["fat_mm"],1,2))
        tag[(distance<=params["bone_mm"]) & (depth>0)] = 3
        self.tag = tag
        self.fixed = np.zeros(len(x),bool)
        self.fixed[np.unique(t[tag==3])] = True
        if not self.fixed.any() or self.fixed.all():
            raise ValueError("骨格の固定点が不適切です。格子幅と骨の半径を確認してください")
        young = np.choose(tag,[params[k] for k in LAYERS])
        self.fiber_pa = np.where(tag==2,params["fiber_pa"],0.)
        for i in np.flatnonzero(self.curves.max(0)):
            if not np.any((self.region==i)&(self.fiber_pa>0)):
                raise ValueError(REGIONS[i]+"に収縮可能な要素がありません。格子幅や厚さを確認してください")
        self.solid = Solid(x,t,young=young,fiber=fiber,fiber_pa=self.fiber_pa,**material)
        self.young = young
        self._drives = None

    def active(self,f):
        return np.where(self.fiber_pa>0,self.curves[f,self.region],0.)

    def drive(self,f):
        """静止形状での収縮力は部位ごとの短縮率に比例。単位収縮の荷重を一度だけ作る。"""
        s = self.solid
        if self._drives is None:
            self._drives = np.zeros((len(REGIONS),*s.rest.shape))
            for i in np.flatnonzero(self.curves.max(0)):
                self._drives[i] = -s.energy(s.rest,(self.region==i).astype(float))[1]
        return np.einsum("i,ijk->jk",self.curves[f],self._drives)

    def report(self):
        def counts(mask):
            return {name:int(np.sum(mask&(self.tag==j))) for j,name in enumerate(LAYERS)}
        return dict(layers=counts(True),fixed_nodes=int(self.fixed.sum()),
                    regions={name:counts(self.region==i) for i,name in enumerate(REGIONS)},
                    max_activation=float(self.curves.max()))


class Interface:
    """衣装の各接触点をばね支持。法線のばね2本を直列合成し、衣装自由度を消去。"""
    def __init__(self,skin,cloth,transfer,scale,cfg):
        check(cfg,["gap_mm","reach_mm","friction","cloth_k","contact_k","limit_mm","tracking"])
        self.skin,self.cloth,self.scale = skin,cloth,scale
        self.tracking = cfg.get("tracking","fixed")
        if self.tracking not in ("fixed","surface"):
            raise ValueError("tracking は fixed または surface です")
        reach = scalar(cfg.get("reach_mm",14),1,60,"reach_mm")*.001
        gap = scalar(cfg.get("gap_mm",1.5),0,reach*1000,"gap_mm")*.001
        self.mu = scalar(cfg.get("friction",.22),0,2,"friction")
        self.limit = scalar(cfg.get("limit_mm",6),.1,20,"limit_mm")*.001
        self.k = scalar(cfg.get("cloth_k",42),1,1e4,"cloth_k")
        penalty = scalar(cfg.get("contact_k",420),1,1e5,"contact_k")
        self.series = self.k*penalty/(self.k+penalty)
        self.faces = outward(skin.rest,skin.faces)
        self.transfer = transfer
        self.reach = reach
        self.anchor = bind(skin.rest,self.faces,cloth.rest,np.ones(len(skin.rest)),reach)[:3]
        self._bind(*self.anchor)
        if not len(self.ids) and self.tracking=="fixed":
            raise ValueError("接触する衣装の点がありません "+cloth.name)
        a,b,c = skin.rest[self.t].transpose(1,0,2)
        n = unit(np.cross(b-a,c-a))
        rel = cloth.rest[self.ids]-self.map@skin.rest[self.idx]
        self.clearance = np.full(len(cloth.rest),gap)
        self.clearance[self.ids] = np.minimum(gap,dot(rel,n))
        self.initial = np.zeros(len(cloth.rest),bool)
        self.initial[self.ids] = True
        self.history = None

    def _refresh(self,points):
        # 密着中の対応を維持する。二重面や脇で最近面が切り替わると反力が跳ねる。
        ids,t,w = self.anchor
        offset = self.cx[ids]-np.einsum("ij,ijk->ik",w,points[t])
        keep = np.linalg.norm(offset,axis=1)<=self.reach
        search = np.ones(len(self.cx),bool)
        search[ids[keep]] = False
        if not search.any():
            if self.ids is not ids:
                self._bind(ids,t,w)
            return
        candidates = np.flatnonzero(search)
        found,tri,bary,_ = bind(points,self.faces,self.cx[candidates],np.ones(len(points)),self.reach)
        if not len(found) and keep.all():
            if self.ids is not ids:
                self._bind(ids,t,w)
            return
        self._bind(np.r_[ids[keep],candidates[found]],np.vstack((t[keep],tri)),np.vstack((w[keep],bary)))

    def _bind(self,ids,t,w):
        self.ids,self.t = ids,t
        self.idx,inverse = np.unique(self.t.ravel(),return_inverse=True)
        self.map = csr_matrix((w.ravel(),inverse,np.arange(0,3*len(w)+1,3)),shape=(len(w),len(self.idx)))
        self.W = self.transfer[self.idx].tocsr()
        self.WT = self.W.T.tocsr()
        self.MT = self.map.T.tocsr()
        self.bones = self.skin.s.weights[self.skin.index[self.idx]]

    def prepare(self,pose,start):
        self.pose = pose
        self.cx = self.cloth.points(pose)
        skin = self.skin.points(pose)
        if self.tracking=="surface":
            self._refresh(skin)
            self.previous_skin = skin
        self.target = self.clearance[self.ids]
        a,b,c = skin[self.t].transpose(1,0,2)
        self.n = unit(np.cross(b-a,c-a))
        self.base = self.cx[self.ids]-self.map@skin[self.idx]
        self.gap = dot(self.base,self.n)-self.target
        mat = (self.bones@pose[0].reshape(-1,12)).reshape(-1,3,4)
        self.R = (mat[:,:,:3]@R_WORLD_SKEL)/self.scale
        u = unit(b-a)
        self.frame = np.stack((u,np.cross(self.n,u),self.n),axis=1)
        if start:
            self.history = None
        self.tangent = np.zeros_like(self.n)
        self.cap = np.zeros(len(self.ids))
        if self.history is not None:
            if self.tracking=="surface":
                # 接触が滑ったときも、現在選んだ肌の点を前コマに戻して相対移動を測る。
                previous,cloth,load = self.history
                p,q,r = previous[self.t].transpose(1,0,2)
                e = unit(q-p)
                n = unit(np.cross(q-p,r-p))
                frame = np.stack((e,np.cross(n,e),n),axis=1)
                old = np.einsum("ijk,ik->ij",frame,cloth[self.ids]-self.map@previous[self.idx])
                force = load[self.ids]
            else:
                old,force = self.history
            move = self.base-np.einsum("ijk,ij->ik",self.frame,old)
            self.tangent = move-dot(move,self.n)[:,None]*self.n
            self.cap = self.mu*force
        # 毎コマ再探索する場合は目標間隔を超えた点の摩擦を持ち越さない。
        self.cap[self.gap>(0 if self.tracking=="surface" else self.limit)] = 0

    def evaluate(self,u):
        d = self.map@np.einsum("ijk,ik->ij",self.R,self.W@u)
        h = dot(d,self.n)
        depth = np.clip(h-self.gap,0,self.limit)
        normal = self.series*depth
        slip = self.tangent-d+h[:,None]*self.n
        length = np.linalg.norm(slip,axis=1)
        drag = np.minimum(self.cap,self.k*length)
        reaction = normal[:,None]*self.n-(drag/np.maximum(length,1e-12))[:,None]*slip
        energy = np.sum(normal*(h-self.gap-.5*depth)+drag*(length-.5*drag/self.k))
        return energy,reaction,normal,d

    def energy(self,u):
        if not len(self.ids):
            return 0.,np.zeros_like(u)
        e,reaction,_,_ = self.evaluate(u)
        g = self.WT@np.einsum("ijk,ij->ik",self.R,self.MT@reaction)
        return e,g

    def finish(self,u):
        _,force,normal,d = self.evaluate(u)
        move = np.zeros_like(self.cx)
        move[self.ids] = clip(force/self.k,self.limit)
        budget = np.zeros(len(move))
        budget[self.ids] = self.limit
        guarded = protect(self.cx,self.cloth.faces,move,budget) if len(self.ids) else 0
        rel = self.base+move[self.ids]-d
        if self.tracking=="surface":
            load = np.zeros(len(move))
            load[self.ids] = normal
            prev = self.previous_skin.copy()
            prev[self.idx] += np.einsum("ijk,ik->ij",self.R,self.W@u)
            self.history = prev,self.cx+move,load
        else:
            self.history = np.einsum("ijk,ik->ij",self.frame,rel),normal
        residual = np.maximum(self.target-dot(rel,self.n),0)
        return self.cloth.key(self.pose,move),dict(points=int((normal>1e-7).sum()),
             normal_N=float(normal.sum()),friction_N=float(np.linalg.norm(force-normal[:,None]*self.n,axis=1).sum()),
             cloth_mm=float(np.linalg.norm(move,axis=1).max()*1000),
             new_points=int(((normal>1e-7)&~self.initial[self.ids]).sum()),
             residual_mm=float(residual.max(initial=0.)*1000),guarded=int(guarded))
