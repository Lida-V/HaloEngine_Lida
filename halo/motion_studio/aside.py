# Copyright (c) 2026 Lida
"""MP25。歩く腕がスカートの布を通る所で、布の方を手の内側へ寝かせる。腕の振りは変えない。

腰から下がる布を、休止の「腰のまわりの角度 × 腰からの高さ」の升で表し、升ごとに1つの移動だけを持つ。
同じ場所に重なる表地・裏地・飾りは同じだけ動くので、重なりの順は変わらない。
移動は腰を支点に下へ大きく、手より下では元の垂れ方へ戻し、手が離れた後はゆっくり戻す。
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d,map_coordinates,maximum_filter1d
from ..core.coords import mm_to_m
from ..core.geom import Tree
from ..move.tools import ss,unit
from . import pierce,pierce_state

AROUND,DOWN = 72,.02            # 升の数（一周）と高さ（m）
WIDE,HOLD = .32,.1              # 横へ広げる幅（m）と、ずっと下で残す割合【仮】
MOST = .11                      # 布を寝かせてよい量（m）【仮】
GAP_MM = 2.                     # 手と布のすき間
TIGHT = .012                    # 肌からの距離の中央値がこれより小さい服（下ばき・ベルト）は動かさない（m）【仮】
RELEASE = .12                   # 手が離れてから布が戻る速さ（秒）【仮】
TURNS = (0.,-30.,30.)           # 寝かせる向き。0 は手から体の中心へ。＋は後ろ寄り、−は前寄り
CLEAR = .05                     # 残りが、寝かせる前のこの割合以下なら抜けたとみなす【仮】
SCALES = (.55,.7,.85,1.)
STOPS = ((2,30),(0,10))         # 体の外で止める直しの案。(升ごとに止める回数, 点ごとに止める量をならす回数)
LEGS = {"腰","もも.L","もも.R","すね.L","すね.R"}


class Lean:
    def __init__(self,fixer):
        self.x = x = fixer
        r,rig = x.r,x.s.rig
        x.layers()
        self.use,self.ids,*_ = x.stack()
        self.g = self.skirt()
        v = r.rest_v[self.ids]-rig.H[rig.i["Pelvis"]]*x.s.scale
        self.angle = np.arctan2(v[:,1],v[:,0])/(2*np.pi)*AROUND%AROUND
        self.low = np.maximum((.03*x.unit-v[:,2])/DOWN,0)
        far = np.linalg.norm(v[:,:2],axis=1)
        self.on = np.flatnonzero((self.g>.5)&(self.low>0)&(far>.05*x.unit))        # 升の必要量を読む点
        self.move = np.flatnonzero(self.g>0)                                        # 動かす点
        self.any = len(self.on)>20
        if not self.any:
            return
        self.nz = int(self.low[self.on].max())+3
        self.cell = (np.round(self.angle[self.on]).astype(int)%AROUND)*self.nz+np.minimum(np.round(self.low[self.on]).astype(int),self.nz-1)
        n = np.bincount(self.cell,minlength=AROUND*self.nz)
        size = np.bincount(self.cell,far[self.on],AROUND*self.nz)/np.maximum(n,1)
        waist = (self.g>.5)&(self.low<2)
        self.flare = np.maximum(size.reshape(AROUND,self.nz)-(np.median(far[waist]) if waist.any() else .1),0)
        d = np.abs(np.arange(AROUND)[:,None]-np.arange(AROUND))
        self.across = 1-ss(.02,WIDE,np.minimum(d,AROUND-d)*2*np.pi/AROUND*.2*x.unit)
        z = np.arange(self.nz)*DOWN
        # 上は腰を支点に直線、下は元の垂れ方へ戻す。[触れた高さ, 升の高さ]
        self.along = np.where(z[None]<=z[:,None],z[None]/np.maximum(z[:,None],DOWN),1-(1-HOLD)*ss(.03,.45*x.unit,z[None]-z[:,None]))
        self.at = np.full(len(r.rest_v),-1)
        self.at[self.ids[self.on]] = self.cell
        bags = [i for i,q in enumerate(r.surfaces) if q.part.name in x.bags()]
        self.arm = {sd:np.isin(x.tz,["手."+sd,"前腕."+sd])&~np.isin(r.owner,bags) for sd in "LR"}      # 袖の袋は別に直す
        self.mine = {sd:frozenset(np.unique(r.group[self.arm[sd]]).tolist()) for sd in "LR"}

    def skirt(self):
        """腰から下がる布の点の重み（0〜1）。体にぴったり付く服は 0"""
        x,r = self.x,self.x.r
        self.solid = x.tk=="体"         # 寝かせた布を止める面。肌と、ぴったり付く服
        zone = np.array(pierce.zone_table(x.s.rig))
        low = np.flatnonzero([a in ("腰","裾") or a.startswith("もも") for a in zone])
        skin = r.tri[x.tk=="体"]
        skin = Tree(r.rest_v,skin) if len(skin) else None
        out = []
        for k in self.use:
            w = np.asarray(r.surfaces[k].weights[:,low].sum(1)).ravel()
            v = r.rest_v[r.offset[k]:r.offset[k+1]][w>.5]
            far = np.median(np.linalg.norm(skin.near(v)[0]-v,axis=1)) if skin is not None and len(v)>20 else 0
            loose = far>TIGHT*x.unit
            if len(v)>20 and not loose:
                self.solid = self.solid|(r.owner==k)
            out.append(w if loose else 0*w)
        return np.concatenate(out)

    def need(self,p,f,v,sd,turn,h):
        """→ (升ごとの量 m, 布を動かす向き)。触れていなければ量は None。h はこの姿勢の、腕と相手の交差"""
        x,r = self.x,self.x.r
        rig,R = x.s.rig,p.root[f]
        at = lambda n:R[:3,:3]@p.P[rig.i[n],f]+R[:3,3]
        hand = v[np.unique(r.tri[self.arm[sd]])]
        c = at("Hand."+sd)
        out = unit((c-at("Pelvis"))*[1,1,0])
        ahead = unit(R[:3,0]*[1,1,0])
        a = np.radians(turn)
        out = out*np.cos(a)+np.cross([0,0,np.sign(np.cross(out,ahead)[2]) or 1.],out)*np.sin(a)
        frame = np.stack([np.cross([0,0,1.],out),[0,0,1.],out],1)       # 横・高さ・外
        hand,cloth = (hand-c)@frame,(v[self.ids[self.on]]-c)@frame
        k = np.round(hand[:,:2]/.006).astype(int)
        u,i = np.unique(k,axis=0,return_inverse=True)
        inner = np.full(len(u),1e9)                                     # 手のいちばん内側の面
        np.minimum.at(inner,i.ravel(),hand[:,2])
        u = u*.006
        def over(q):
            d = np.hypot(q[:,None,0]-u[None,:,0],q[:,None,1]-u[None,:,1])
            return q[:,2]-np.where(d<.013,inner[None],1e9).min(1)+mm_to_m(GAP_MM)
        N = np.zeros(AROUND*self.nz)
        near = np.flatnonzero(((cloth[:,:2]>u.min(0)-.02)&(cloth[:,:2]<u.max(0)+.02)).all(1)&(cloth[:,2]>inner.min()-.01))
        if len(near):
            t = over(cloth[near])
            ok = (t>0)&(t<MOST+.03)
            np.maximum.at(N,self.cell[near[ok]],np.minimum(t[ok],MOST))
        # 布の面が大きく、点が手の中に無い所は、交わった線の位置から決める
        for a,b in (("i","j"),("j","i")):
            cells = self.at[r.tri[h[a]]]
            good = np.flatnonzero((cells>=0).all(1)&self.arm[sd][h[b]])
            if len(good):
                t = over((np.concatenate([h["p0"][good],h["p1"][good]])-c)@frame)
                t = np.clip(np.where(t<1,t,0),0,MOST)
                for q in np.concatenate([cells[good]]*2).T:
                    np.maximum.at(N,q,t)
        N = N.reshape(AROUND,self.nz)
        if not N.any():
            return None,-out
        G = np.zeros_like(N)
        for a,z in zip(*np.nonzero(N)):
            np.maximum(G,N[a,z]*self.across[a][:,None]*self.along[z][None],out=G)
        return G,-out

    def offset(self,G,way):
        """升の量 → 動かす点の移動。寝かせた分、布の長さが変わらないように上下も動かす"""
        H = np.arange(self.nz)[None]*DOWN
        X = self.flare
        a = np.minimum(G,X+.06)
        dz = -(np.sqrt(np.maximum(X**2+H**2-(X-a)**2,0))-H)*(H>0)
        dz = np.clip(gaussian_filter1d(gaussian_filter1d(dz,1.5,axis=0,mode="wrap"),1.5,axis=1),-.05,.02)
        at = [self.angle[self.move],np.minimum(self.low[self.move],self.nz-1)]
        read = lambda m:map_coordinates(np.r_[m,m[:1]],at,order=1)[:,None]
        return (read(G)*way+read(dz)*[0,0,1.])*self.g[self.move,None]

    def left(self,v,sd):
        """腕（袖の袋を除く）と、腰から下がる布の交差の長さ（m）"""
        return self.many({0:v},[0],sd)[0][0]

    def many(self,path,keys,sd):
        """left を何コマもまとめて。→ {コマ: (長さ, 交差)}"""
        out,t = {},self.x.r.tri
        for c in range(0,len(keys),pierce.CHUNK):
            use = keys[c:c+pierce.CHUNK]
            for k,(h,) in zip(use,self.x.r.cross_many(path,[(k,k,0) for k in use],(pierce.LIMB,),self.mine[sd])):
                a,b = ((self.at[t[h[q]]]>=0).any(1) for q in "ij")
                out[k] = float(h["length"][a&self.arm[sd][h["j"]]|b&self.arm[sd][h["i"]]].sum()),h
        return out

    def least(self,p,frames,vertices,sd,turn,now):
        """コマごとに、交差が消えるいちばん小さい量。now {コマ: (長さ, 交差)}。→ {コマ: (量 (升), 向き, 残り)}。触れていないコマは無い"""
        got = {}
        for f in frames:
            G,way = self.need(p,f,vertices(f),sd,turn,now[f][1])
            if G is not None:
                got[f] = G,way
        tried = {f:[] for f in got}
        ids = self.ids[self.move]
        for s in SCALES:
            go = [f for f in got if not tried[f] or tried[f][-1][1]>CLEAR*now[f][0]]
            for c in range(0,len(go),pierce.CHUNK):
                path = {}
                for f in go[c:c+pierce.CHUNK]:
                    w = vertices(f).copy()
                    w[ids] = w[ids]+self.offset(got[f][0]*s,got[f][1])
                    path[f] = w
                for f,(rest,_) in self.many(path,list(path),sd).items():
                    tried[f].append((s,rest))
        out = {}
        for f,(G,way) in got.items():
            best = min(rest for _,rest in tried[f])
            s,rest = next(q for q in tried[f] if q[1]<=max(1.1*best,best+CLEAR*now[f][0]))      # 増やしても減らないなら、小さい方
            out[f] = G*s,way,rest
        return out

    def plan(self,p,sides,guard):
        """sides {側: 触れるコマ}。→ {側: 向き}, 全コマの移動 (F, 点, 3)。体の外で止めるのは legs"""
        x = self.x
        vertices = x.follow(p).vertices
        D = np.zeros((p.F,len(self.move),3),np.float32)
        turns = {}
        for sd,frames in sides.items():
            every = self.many({f:vertices(f) for f in range(p.F)},list(range(p.F)),sd)
            pick = [int(f) for f in x.sample(frames)]
            cost = []
            for turn in TURNS:
                got = self.least(p,pick,vertices,sd,turn,every)
                rest = sum(g[2] for g in got.values())
                cost.append((rest+.02*sum(g[0].max() for g in got.values()),turn))
                if got and rest<=.02*sum(every[f][0] for f in pick):
                    break
            turn = turns[sd] = min(cost)[1]
            A,W = np.zeros((p.F,AROUND,self.nz)),np.zeros((p.F,3))
            got = self.least(p,[f for f in range(p.F) if every[f][0]>0],vertices,sd,turn,every)
            for f in range(p.F):
                if f in got:
                    A[f],W[f] = got[f][:2]
                else:
                    W[f] = self.need(p,f,vertices(f),sd,turn,every[f][1])[1]
            for _,s,n in x.w.cuts:
                A[s:s+n] = self.settle(A[s:s+n],p.fps)
            for f in np.flatnonzero(A.max((1,2))>1e-4):
                D[f] += self.offset(A[f]*guard[f],W[f])
        return turns,D

    def settle(self,A,fps):
        """触れる前に寄り始め、離れた後はゆっくり戻る。必要な量は下回らない"""
        back,fore = np.exp(-1/(RELEASE*fps)),np.exp(-1/(.6*RELEASE*fps))
        for f in range(1,len(A)):
            A[f] = np.maximum(A[f],A[f-1]*back)
        for f in range(len(A)-2,-1,-1):
            A[f] = np.maximum(A[f],A[f+1]*fore)
        k = max(1,round(.12*fps))
        A = gaussian_filter1d(maximum_filter1d(A,2*k+1,axis=0,mode="nearest"),k/2,axis=0,mode="nearest",truncate=2)
        return gaussian_filter1d(gaussian_filter1d(A,1.2,axis=1,mode="wrap"),1.,axis=2,mode="nearest")*1.06

    def legs(self,p,D,stops):
        """寝かせた布が腰と脚へ入る分を、その外で止める。→ 止めた後の移動。
        先に升ごとに止める（表と裏が同じだけ動き、重なりの順が変わらない）。残りは点ごとに止める"""
        x = self.x
        track = x.follow(p)
        grid,even = stops
        E = np.zeros_like(D)
        for step in range(grid+1):
            now = np.zeros_like(D)
            def one(f):
                v = track.vertices(f).copy()
                v[self.ids[self.move]] += D[f]+E[f]
                full,at = np.zeros((len(self.ids),3)),0
                moves = x.drape(p,f,v,LEGS,self.solid)
                for k in self.use:
                    n = x.r.offset[k+1]-x.r.offset[k]
                    full[at:at+n] = moves.get(x.r.surfaces[k].part.name,0)
                    at += n
                if step<grid:
                    d = self.cells(full[self.move])
                else:
                    for _ in range(even):
                        full = x.stack()[2]@full
                    d = full[self.move]
                now[f] = d*(np.clip(np.linalg.norm(D[f],axis=1)/.01,0,1)*self.g[self.move])[:,None]
            pierce_state.spread(one,np.flatnonzero(np.abs(D).max((1,2))>1e-4))
            for _,s,n in x.w.cuts:
                now[s:s+n] = gaussian_filter1d(now[s:s+n],max(.8,.07*p.fps),axis=0,mode="nearest")
            E += now*(1. if step<grid else 1.1)
        return D+E

    def cells(self,e):
        """点の移動 (点,3) → 升ごとに、大きい所を重く見た平均へまとめ、なめらかに読み戻す"""
        low = np.minimum(self.low[self.move],self.nz-1)
        cell = (np.round(self.angle[self.move]).astype(int)%AROUND)*self.nz+np.round(low).astype(int)
        size = AROUND*self.nz
        w = np.linalg.norm(e,axis=1)**3+1e-9
        has = (np.bincount(cell,minlength=size)>0).reshape(AROUND,self.nz).astype(float)
        smooth = lambda a:gaussian_filter1d(gaussian_filter1d(a,1.2,axis=0,mode="wrap"),1.2,axis=1,mode="nearest")
        fill = np.maximum(smooth(has),.05)
        out = np.empty_like(e)
        for c in range(3):
            g = np.bincount(cell,w*e[:,c],size)/np.maximum(np.bincount(cell,w,size),1e-9)
            g = smooth(g.reshape(AROUND,self.nz)*has)/fill
            out[:,c] = map_coordinates(np.r_[g,g[:1]],[self.angle[self.move],low],order=1)
        return out

    def mover(self,D):
        """unpierce の try_shape へ渡す関数"""
        def move(f,v):
            full,out,at = np.zeros((len(self.ids),3)),{},0
            full[self.move] = D[f]
            for k in self.use:
                n = self.x.r.offset[k+1]-self.x.r.offset[k]
                if self.g[at:at+n].any():
                    out[self.x.r.surfaces[k].part.name] = full[at:at+n]
                at += n
            return out
        return move
