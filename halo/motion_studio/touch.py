# Copyright (c) 2026 Lida
"""MP26。人物と、道具・家具・背景・地面・ほかの人物との接触。

設計の contacts で、触れてよい相手・部位・始まりと終わり・許す深さを決める。書いていない交差は不具合として数える。
運搬では、指示の「触れる〜離す」の手と道具を自動で許す。放した後に物が手へ付いてこないかも見る。
コマの間は、人物の頂点の直線補間と、道具・動く足場のその時刻の位置で刻む。
"""
from copy import copy
import numpy as np
from .. import film
from ..core.coords import m_to_mm,mm_to_m
from ..move.tools import exp,unit
from . import checks,limbs,pierce,restore
from .checks import BAD,NOTE
from .pierce_fast import Faces
from .recheck import Things

KEYS = {"人物","部位","相手","開始秒","終了秒","許す深さmm","離れてよいmm","握る"}
ZONES = ("手","前腕","上腕","胴","腰","もも","すね","足","頭","首","裾","髪")
GROUND_MM = 4.      # 地面へ入ってよい深さ（足は靴底の検査が受け持つ）【仮】
GRIP_MM = 6.        # 握った指と道具の、許す深さ【仮】
DEEP_MM,LONG_MM = 4.,15.    # 許していない交差を故障とする深さと長さ【仮】
FOLLOW_MM = 3.      # 放した後に物が動いてよい量
_PARITY_DIRS = np.array([[0.37,0.53,0.76],[-0.61,0.29,0.74],[0.43,-0.71,0.56]],float)
_PARITY_DIRS /= np.linalg.norm(_PARITY_DIRS,axis=1,keepdims=True)


def _is_closed_mesh(V,T):
    """閉じた水密メッシュか判定する（0.01mm 格子で頂点を結合し、非退化辺がすべてちょうど2面で共有されるか見る）"""
    if not len(T):
        return False
    u = np.unique(T)
    q = np.round(V[u]*1e5).astype(np.int64)
    _,inv = np.unique(q,axis=0,return_inverse=True)
    lut = np.zeros(len(V),dtype=np.int64)
    lut[u] = inv.ravel()
    tw = lut[T]
    e = np.concatenate([tw[:,[0,1]],tw[:,[1,2]],tw[:,[2,0]]],axis=0)
    e = np.sort(e,axis=1)
    e = e[e[:,0]!=e[:,1]]
    if not len(e):
        return False
    _,cnt = np.unique(e,axis=0,return_counts=True)
    return bool((cnt==2).all())


def _inside_mask(pts,tree,lo,hi):
    """点群 pts が閉じたメッシュ（tree）の内側にあるかを、AABB絞り込み＋3方向レイ偶奇多数決で判定する"""
    res = np.zeros(len(pts),dtype=bool)
    if not len(pts):
        return res
    ins_box = ((pts>=lo-1e-6)&(pts<=hi+1e-6)).all(1)
    if not ins_box.any():
        return res
    q = pts[ins_box]
    votes = np.zeros(len(q),dtype=np.int8)
    for d in _PARITY_DIRS:
        pos = q.copy()
        cnt = np.zeros(len(q),dtype=np.int32)
        active = np.arange(len(q))
        for _ in range(16):
            if not len(active):
                break
            dist,_ = tree.ray(pos[active],np.broadcast_to(d,(len(active),3)),5.0)
            hit = np.isfinite(dist)&(dist<4.99)
            if not hit.any():
                break
            idx = active[hit]
            cnt[idx] += 1
            pos[idx] += d*(dist[hit,None]+1e-5)
            active = idx
        votes += (cnt&1).astype(np.int8)
    res[ins_box] = votes>=2
    return res


def _tri_samples(A,p0,p1):
    """交差した人物三角 A と交線 (p0,p1) から、侵入深さ計測用の候補点を生成する。
    3頂点・重心・各辺中点に加え、交線中点から面内の垂直両方向へ三角境界まで伸ばした点を取る。"""
    pts = [A.reshape(-1,3),A.mean(1),(A[:,0]+A[:,1])*0.5,(A[:,1]+A[:,2])*0.5,(A[:,2]+A[:,0])*0.5]
    na = np.cross(A[:,1]-A[:,0],A[:,2]-A[:,0])
    na = na/np.maximum(np.linalg.norm(na,axis=1,keepdims=True),1e-12)
    perp = np.cross(p1-p0,na)
    perp = perp/np.maximum(np.linalg.norm(perp,axis=1,keepdims=True),1e-12)
    mid = (p0+p1)*0.5
    for sgn in (1.0,-1.0):
        dv = perp*sgn
        t_max = np.full(len(A),1e9)
        for ei in range(3):
            pA,pB = A[:,ei],A[:,(ei+1)%3]
            en = np.cross(na,pB-pA)
            den = (dv*en).sum(1)
            out = den<-1e-12
            t = np.where(out,((pA-mid)*en).sum(1)/np.where(out,den,-1.0),1e9)
            t_max = np.minimum(t_max,np.maximum(t,0.0))
        t_max = np.where(t_max<1e8,t_max,0.0)
        for frac in (0.05,0.25,0.5,0.75,0.99):
            pts.append(mid+dv*(t_max*frac)[:,None])
    return np.concatenate(pts,axis=0)


def zone_names(text):
    """「右手」「手」「左前腕」→ 部位の集まり"""
    side = {"右":"R","左":"L"}.get(text[:1])
    name = text[1:] if side else text
    if name not in ZONES:
        raise ValueError(f"接触の部位を確認してください　{text}（{'・'.join(ZONES)}、左右は 右手 のように書く）")
    if name in pierce.SIDED:
        return {f"{name}.{side}"} if side else {name+".L",name+".R"}
    if side:
        raise ValueError(f"{name} に左右はありません　{text}")
    return {name}


def normalize(rows,seconds,people=None,objects=None):
    """設計の contacts の書き方を確かめる。コマに直す前の形で返す"""
    if not isinstance(rows,list):
        raise ValueError("contacts は配列です")
    out = []
    for q in rows:
        if not isinstance(q,dict) or set(q)-KEYS or not {"部位","相手"}<=set(q):
            raise ValueError("contacts の項目は "+"・".join(sorted(KEYS))+" です。部位と相手は必ず書きます")
        a = dict(人物=q.get("人物"),部位=q["部位"],相手=q["相手"],開始秒=q.get("開始秒",0),終了秒=q.get("終了秒",seconds),許す深さmm=q.get("許す深さmm",3),離れてよいmm=q.get("離れてよいmm"),握る=q.get("握る",False))
        if not isinstance(a["部位"],str) or not isinstance(a["相手"],str) or not a["相手"]:
            raise ValueError("部位と相手は文字で書きます")
        zone_names(a["部位"])
        for k,lo,hi in (("開始秒",0,seconds),("終了秒",0,seconds),("許す深さmm",0,50),("離れてよいmm",0,200)):
            v = a[k]
            if k=="離れてよいmm" and v is None:
                continue
            if type(v) not in (int,float) or not np.isfinite(v) or not lo<=v<=hi+1e-6:
                raise ValueError(f"contacts の {k} は {lo}〜{hi:g}")
        if a["終了秒"]<a["開始秒"]:
            raise ValueError("contacts の終了秒は開始秒より後です")
        if type(a["握る"]) is not bool:
            raise ValueError("握る は真偽値です")
        if people is not None and a["人物"] is not None and a["人物"] not in people:
            raise ValueError(f"contacts の人物がいません　{a['人物']}")
        if objects is not None and a["相手"]!="地面" and a["相手"] not in objects and a["相手"] not in (people or ()):
            raise ValueError(f"contacts の相手がいません　{a['相手']}（{'・'.join(objects)}）")
        out.append(a)
    return out


class Scene:
    """全員と置き物の、時刻ごとの面"""
    def __init__(self,s,plans,main,contacts=(),regions=None):
        self.s,self.plans,self.main = s,dict(plans),main
        self.r = regions or pierce.Regions(s)
        self.p = plans[main]
        self.things = Things(s.world)
        self.names = list(plans)
        self.track = {n:pierce.Track(s,p,self.r) for n,p in plans.items()}
        self.cuts = film.shot_frames(self.p.shots,self.p.fps)
        self.keep = np.isin([n[2] for n in self.r.names],("体","服","髪","まぶた.L","まぶた.R"))[self.r.group]
        self.zones = sorted({n[1] for n in self.r.names})
        self._mesh()
        seconds = self.p.F/self.p.fps
        keys = [k for k,*_ in self.things.items]
        self.rules = [dict(q,人物=q["人物"] or main,zones=zone_names(q["部位"]),first=int(round(q["開始秒"]*self.p.fps)),last=min(self.p.F-1,int(round(q["終了秒"]*self.p.fps))),source="設計")
                      for q in normalize(list(contacts),seconds,self.names,sorted(set(keys))+["背景"])]
        g = self.p.report.get("grasp")
        if g is not None and getattr(s,"tool",None) is not None:
            e = g["events"]
            self.rules.append(dict(人物=main,部位=("右" if g["side"]=="R" else "左")+"手",相手=s.tool["key"],zones={"手."+g["side"]},first=e["触れる"],last=e["離す"],
                                   hold=(e["握る"],e["置く"]),許す深さmm=GRIP_MM,離れてよいmm=None,握る=True,source="運搬"))

    def _mesh(self):
        r,tri,group = self.r,[],[]
        label = np.array([self.zones.index(n[1]) for n in r.names])[r.group]
        n,z = len(r.rest_v),len(self.zones)
        if z*len(self.names)>200:
            raise ValueError("接触を調べる人物は多すぎます（9人まで）")
        for k in range(len(self.names)):
            tri.append(r.tri[self.keep]+k*n)
            group.append(label[self.keep]+k*z)
        self.others = []        # (相手の名前, 動くか)
        at = n*len(self.names)
        self.fixed = []
        rows = list(self.things.at(0.))
        for key,V,T in rows:
            if key not in [k for k,_ in self.others]:
                self.others.append((key,True))
            g = z*len(self.names)+[k for k,_ in self.others].index(key)
            ids,T2 = np.unique(T,return_inverse=True)
            self.fixed.append((key,ids))
            tri.append(T2.reshape(-1,3)+at)
            group.append(np.full(len(T),g))
            at += len(ids)
        self.back = self._background()
        if self.back is not None:
            V,T = self.back
            self.others.append(("背景",False))
            tri.append(T+at)
            group.append(np.full(len(T),z*len(self.names)+len(self.others)-1))
        self.tri,self.group = np.concatenate(tri),np.concatenate(group)
        total = z*len(self.names)+len(self.others)
        if total>256:
            raise ValueError("接触を調べる置き物が多すぎます")
        person = np.r_[np.repeat(np.arange(len(self.names)),z),np.full(len(self.others),-1)]
        allow = (person[:,None]!=person)&((person[:,None]>=0)|(person>=0))
        # 足場に立つ足は、靴底の検査が受け持つ
        decks = {o["key"] for o in self.s.world.objects if o.get("platform")} if self.s.world is not None else set()
        deck = np.r_[np.zeros(z*len(self.names),bool),[k in decks for k,_ in self.others]].astype(bool)
        foot = np.r_[np.tile([n.startswith("足") for n in self.zones],len(self.names)),np.zeros(len(self.others),bool)].astype(bool)
        allow &= ~(foot[:,None]&deck|deck[:,None]&foot)
        self.person = person
        self._closed_obj = {}
        self._obj_tris = {g:self.tri[self.group==g] for g in range(len(person)) if person[g]<0}
        self._zone_vids = {g:np.unique(self.tri[self.group==g]) for g in range(len(person)) if person[g]>=0}
        self.mesh = Faces(self.tri,self.group,allow) if allow.any() else None

    def _background(self):
        """木立・建物のうち、人物の通る範囲の近くにある面"""
        w = self.s.world
        if w is None:
            return None
        used = {name for o in w.objects for name,*_ in o["spans"]}
        box = [np.full(3,np.inf),np.full(3,-np.inf)]
        for p in self.plans.values():
            x = np.einsum("fij,bfj->bfi",p.root[:,:3,:3],p.P)+p.root[None,:,:3,3]
            box = [np.minimum(box[0],x.min((0,1))-.35),np.maximum(box[1],x.max((0,1))+.35)]
        V,T,at = [],[],0
        for q in w.parts:
            if q.name in used or q.name in ("world.ground","world.paving") or not len(q.T) or not any(m.visible for m in q.mats):
                continue
            v = np.asarray(q.V,float)
            t = v[q.T]
            m = ((t.max(1)>=box[0])&(t.min(1)<=box[1])).all(1)
            if m.any():
                ids,T2 = np.unique(q.T[m],return_inverse=True)
                V.append(v[ids])
                T.append(T2.reshape(-1,3)+at)
                at += len(ids)
        return (np.concatenate(V),np.concatenate(T)) if V else None

    def goods(self,t):
        """置き物の頂点（時刻 t）"""
        rows = list(self.things.at(t))
        return [V[ids] for (_,ids),(_,V,_) in zip(self.fixed,rows)]

    def vertices(self,f,u=0.):
        """f コマと次のコマの間 u の、全部の頂点"""
        out = []
        for n in self.names:
            v = self.track[n].vertices(f)
            if u:
                v = v+(self.track[n].vertices(f+1)-v)*u
            out.append(v)
        return np.concatenate(out+self.goods((f+u)/self.p.fps)+([self.back[0]] if self.back is not None else []))

    def who(self,g):
        z = len(self.zones)
        if self.person[g]>=0:
            return self.names[self.person[g]],self.zones[g%z]
        return None,self.others[g-z*len(self.names)][0]

    def only(self,who,zones,other):
        """1人の部位と相手だけの網目。案を多く試すときに使う"""
        g = np.arange(len(self.person))
        mine = np.array([self.who(k)[0]==who and self.who(k)[1] in zones for k in g])
        him = np.array([(self.who(k)[0] or self.who(k)[1])==other for k in g])
        use = np.flatnonzero((mine|him)[self.group])
        allow = mine[:,None]&him|him[:,None]&mine
        if self.mesh is None or not (mine[self.group].any() and him[self.group].any()):
            return None
        f = Faces(self.tri[use],self.group[use],allow&self.mesh.allow.astype(bool))
        # この部位の面を持つ部品だけ。案ごとの頂点の計算は、ここに限れば足りる
        k0 = self.names.index(who)*len(self.r.rest_v)
        f.parts = set(np.unique(np.searchsorted(self.r.offset,np.unique(self.tri[mine[self.group]])-k0,side="right")-1).tolist())
        return f

    def _object_depth(self,verts,pg,og,p_tris,p0,p1,trees):
        """人物の部位 pg と閉じた置き物 og の実侵入深さ（m）。非水密メッシュは None を返す（呼出側で DLL 値へフォールバック）。"""
        oT = self._obj_tris.get(og)
        if oT is None or not len(oT):
            return None
        if og not in self._closed_obj:
            self._closed_obj[og] = _is_closed_mesh(verts,oT)
        if not self._closed_obj[og]:
            return None
        from ..core.geom import Tree
        if og not in trees:
            tv = verts[oT]
            trees[og] = (Tree(verts,oT),tv.min((0,1)),tv.max((0,1)))
        tree,lo,hi = trees[og]
        pts = _tri_samples(verts[p_tris],p0,p1)
        pv = verts[self._zone_vids[pg]]
        pv_box = pv[((pv>=lo-1e-6)&(pv<=hi+1e-6)).all(1)]
        if len(pv_box):
            pts = np.concatenate([pts,pv_box],axis=0)
        if not len(pts):
            return 0.0
        pts = np.unique(np.round(pts*1e5).astype(np.int64),axis=0)*1e-5
        ins = _inside_mask(pts,tree,lo,hi)
        if not ins.any():
            return 0.0
        near,_ = tree.near(pts[ins])
        return float(np.linalg.norm(near-pts[ins],axis=1).max())

    def rows(self,h,f,step=None,seen=(),mesh=None,verts=None):
        out = []
        if not len(h["i"]):
            return out
        src = mesh or self.mesh
        group = src.group
        a,b = group[h["i"]],group[h["j"]]
        lo,hi = np.minimum(a,b),np.maximum(a,b)
        code = lo*256+hi
        trees = {}
        for c in np.unique(code):
            pair = int(c//256),int(c%256)
            if pair in seen:
                continue
            m = np.flatnonzero(code==c)
            k = m[h["depth"][m].argmax()]
            depth_m = float(h["depth"][k])
            if verts is not None:
                ga,gb = pair
                pa,pb = int(self.person[ga]),int(self.person[gb])
                if (pa>=0)!=(pb>=0):
                    pg,og = (ga,gb) if pa>=0 else (gb,ga)
                    p_idx = np.where(group[h["i"][m]]==pg,h["i"][m],h["j"][m])
                    real_d = self._object_depth(verts,pg,og,src.tri[p_idx],h["p0"][m],h["p1"][m],trees)
                    if real_d is not None:
                        depth_m = real_d
            out.append(dict(frame=int(f),pair=pair,count=len(m),length_mm=float(m_to_mm(h["length"][m].sum())),depth_mm=float(m_to_mm(depth_m)),
                            at=((h["p0"][k]+h["p1"][k])/2).tolist(),**({} if step is None else dict(step=step))))
        return out

    def scan(self,frames=None,between=True):
        """→ 行の一覧。地面は別（ground）。frames を渡すと、続いているコマの間も調べる"""
        if self.mesh is None:
            return []
        from .pierce_state import spread
        out,starts,have = [],{a for a,_ in self.cuts},{}
        nv = len(self.r.rest_v)*len(self.names)
        order = list(range(self.p.F)) if frames is None else sorted(frames)
        last = {}
        for c in range(0,len(order),pierce.CHUNK):
            use = order[c:c+pierce.CHUNK]
            path = dict(last)
            for t in self.track.values():
                t.ahead(use)
            path.update({f:self.vertices(f) for f in use})
            last = {use[-1]:path[use[-1]]}
            now = {f:self.rows(h[0],f,verts=path[f]) for f,h in zip(use,self.mesh.many(path,[(f,f,0) for f in use]))}
            have.update({f:{q["pair"] for q in v} for f,v in now.items()})
            jobs = []
            pairs = [f for f in use if f-1 in path and f not in starts] if between else []
            far = dict(zip(pairs,spread(lambda f:pierce.farthest(path[f-1],path[f]),pairs)))
            for f in pairs:
                a,b = path[f-1],path[f]
                n = min(pierce.STEPS,int(np.ceil(m_to_mm(far[f])/pierce.STEP_MM)))
                if n<2:
                    continue
                goods = [np.concatenate(self.goods((f-1+k/n)/self.p.fps)) for k in range(1,n)] if self.fixed else []
                end = nv+(len(goods[0]) if goods else 0)
                if all(np.array_equal(y,a[nv:end]) and np.array_equal(y,b[nv:end]) for y in goods):
                    jobs.append((f,n,[(f-1,f,n)]))
                    continue
                some = []
                for k,y in enumerate(goods,1):      # 動く足場・道具は、その時刻の置き場所を使う
                    x = a+(b-a)*(k/n)
                    x[nv:end] = y
                    path[(f,k)] = x
                    some.append(((f,k),(f,k),0))
                jobs.append((f,n,some))
            flat = self.mesh.many(path,[j for *_,some in jobs for j in some]) if jobs else []
            mid,at = {},0
            for f,n,some in jobs:
                mid[f] = n,some,[h for q in flat[at:at+len(some)] for h in q]
                at += len(some)
            for f in use:
                if f in mid:
                    n,some,hits = mid[f]
                    seen = have[f-1]|have[f]
                    for k,h in enumerate(hits,1):
                        if len(h["i"]):
                            if len(some)==1 and some[0][2]:
                                vm = path[f-1]+(path[f]-path[f-1])*(k/n)
                            else:
                                vm = path[some[k-1][0]]
                        else:
                            vm = None
                        for q in self.rows(h,f-1,k/n,seen,verts=vm):
                            seen.add(q["pair"])
                            out.append(q)
                out += now[f]
        return out

    def ground(self,frames=None):
        """足のほかの部位が、地面へ入った深さ"""
        out = []
        if self.s.world is None:
            return out
        r = self.r
        feet = {k for k,n in enumerate(r.names) if n[1].startswith("足") or n[2] in ("他","目")}
        zone = np.array([self.zones.index(n[1]) for n in r.names])
        ids,first = np.unique(r.tri.ravel(),return_index=True)
        g = r.group[first//3]
        ok = ~np.isin(g,list(feet))
        ids,g = ids[ok],zone[g[ok]]
        for n in self.names:
            for f in range(self.p.F) if frames is None else frames:
                v = self.track[n].vertices(f)
                p = self.plans[n]
                hip = p.root[f,:3,:3]@p.P[self.s.rig.i["Pelvis"],f]+p.root[f,:3,3]
                low = np.flatnonzero(v[ids,2]<float(self.s.world.height(hip[:1],hip[1:2])[0])+.3)      # 斜面でも足りる高さまで
                if not len(low):
                    continue
                x = v[ids[low]]
                deep = self.s.world.height(x[:,0],x[:,1])-x[:,2]
                bad = low[deep>mm_to_m(GROUND_MM)]
                deep = deep[deep>mm_to_m(GROUND_MM)]
                for z in np.unique(g[bad]):
                    m = g[bad]==z
                    k = int(np.flatnonzero(m)[deep[m].argmax()])
                    out.append(dict(frame=int(f),who=n,zone=self.zones[z],other="地面",count=int(m.sum()),length_mm=0.,depth_mm=float(m_to_mm(deep[k])),at=v[ids[bad[k]]].tolist()))
        return out

    def expand(self,rows):
        """行へ、誰のどの部位と何か・許した接触か を書く"""
        out = []
        for q in rows:
            if "who" in q:
                sides = [(q["who"],q["zone"]),(None,q["other"])]
            else:
                sides = [self.who(g) for g in q["pair"]]
            q = dict(q,sides=sides)
            q["allowed"] = any(self.fits(rule,q) for rule in self.rules)
            out.append(q)
        return out

    def fits(self,rule,q):
        """この行は、許した接触か"""
        if not rule["first"]<=q["frame"]<=rule["last"] or q["depth_mm"]>rule["許す深さmm"]:
            return False
        for (who,zone),(other,name) in (q["sides"],q["sides"][::-1]):
            if who==rule["人物"] and zone in rule["zones"] and rule["相手"]==(other or name):
                return True
        return False

    def places(self,rule,frames):
        """部位と相手の面の、いちばん近い距離（m）"""
        return np.linalg.norm(self.gaps(rule,frames),axis=1)

    def gaps(self,rule,frames):
        """部位から相手の面へ、いちばん近い所の差（世界 m）"""
        from ..core.geom import Tree
        z,k = len(self.zones),self.names.index(rule["人物"])
        a = np.unique(self.tri[np.isin(self.group,[k*z+self.zones.index(x) for x in rule["zones"] if x in self.zones])])
        other = [g for g in range(len(self.person)) if self.who(g)[0 if rule["相手"] in self.names else 1]==rule["相手"]]
        t = self.tri[np.isin(self.group,other)]
        out = []
        for f in frames:
            v = self.vertices(f)
            if rule["相手"]=="地面":
                d = self.s.world.height(v[a,0],v[a,1])-v[a,2]
                out.append([0,0,min(0.,d.max())])
            else:
                d = Tree(v,t).near(v[a])[0]-v[a]
                out.append(d[np.linalg.norm(d,axis=1).argmin()])
        return np.array(out)

    def promises(self):
        """指定した接触が守られているか。触れているはずの区間で離れる、放した後に付いてくる"""
        out = []
        F = self.p.F
        for rule in self.rules:
            text = f"{rule['人物']}の{rule['部位']}と{rule['相手']}"
            if rule["離れてよいmm"] is not None:
                ids = np.arange(rule["first"],rule["last"]+1)
                d = m_to_mm(self.places(rule,ids))
                bad = d>rule["離れてよいmm"]
                if bad.any():
                    f = int(ids[d.argmax()])
                    out.append(dict(kind="apart",first=int(ids[bad][0]),last=int(ids[bad][-1]),frame=f,value=round(float(d.max()),2),grade=BAD,
                                    text=f"{text}が、触れているはずの所で {d.max():.1f}mm 離れる"))
            if rule["握る"] and rule["相手"] not in ("地面","背景") and rule["相手"] not in self.names:
                a,b = rule.get("hold",(rule["first"],rule["last"]))
                goods = [k for k,(key,_) in enumerate(self.fixed) if key==rule["相手"]]
                at = np.array([np.concatenate([self.goods(f/self.p.fps)[k] for k in goods]).mean(0) for f in range(F)])
                p = self.plans[rule["人物"]]
                sd = next(iter(rule["zones"]))[-1]
                i = self.s.rig.i["Hand."+sd]
                hand = np.einsum("fij,fj->fi",p.root[:,:3,:3],p.P[i])+p.root[:,:3,3]
                R = p.root[:,:3,:3]@p.D[i]
                local = np.einsum("fji,fj->fi",R,at-hand)[a:b+1]
                drift = m_to_mm(np.linalg.norm(local-local[0],axis=1))
                if drift.max()>FOLLOW_MM:
                    f = a+int(drift.argmax())
                    out.append(dict(kind="slip",first=a,last=b,frame=f,value=round(float(drift.max()),2),grade=BAD,text=f"{text}が、握っている間に {drift.max():.1f}mm ずれる"))
                e = rule["last"]
                if e+1<F:
                    move = m_to_mm(np.linalg.norm(at[e:]-at[e],axis=1))
                    if move.max()>FOLLOW_MM:
                        go = np.diff(at[e:],axis=0)
                        with_hand = np.linalg.norm(go-np.diff(hand[e:],axis=0),axis=1)<.35*np.maximum(np.linalg.norm(go,axis=1),1e-9)
                        if (with_hand&(np.linalg.norm(go,axis=1)>2e-4)).any():
                            out.append(dict(kind="follow",first=e+1,last=F-1,frame=e+int(move.argmax()),value=round(float(move.max()),2),grade=BAD,object=rule["相手"],
                                            text=f"{rule['相手']} が、{rule['人物']}の{rule['部位']}を放した後に {move.max():.1f}mm 付いてくる"))
        return out

    def swap(self,who,p):
        """1人の動きを替えた、同じ場面"""
        q = copy(self)
        q.plans,q.track = dict(self.plans),dict(self.track)
        q.plans[who],q.track[who] = p,pierce.Track(self.s,p,self.r)
        if who==self.main:
            q.p = p
        return q

    def distance(self):
        """人物どうしの、いちばん近い距離（面の頂点で測る近似）"""
        from scipy.spatial import cKDTree
        ids = np.unique(self.r.tri[self.keep])[::3]
        out = []
        for i,a in enumerate(self.names):
            for b in self.names[i+1:]:
                best = None
                for f in range(self.p.F):
                    x,y = (self.track[n].vertices(f)[ids] for n in (a,b))
                    if best is None or np.linalg.norm(np.maximum(0,np.maximum(x.min(0)-y.max(0),y.min(0)-x.max(0))))<best[0]:
                        d = float(cKDTree(x).query(y,distance_upper_bound=np.inf if best is None else best[0])[0].min())     # 今の最短より遠い点は探さない
                        if best is None or d<best[0]:
                            best = d,f
                out.append(dict(people=[a,b],frame=best[1],min_mm=round(float(m_to_mm(best[0])),1)))
        return out

    def events(self,rows):
        """部位と相手、続くコマごとにまとめる。許した接触は数だけ返す"""
        table,fine = {},{}
        for q in self.expand(rows):
            key = tuple(sorted(((a or "",b) for a,b in q["sides"]),reverse=True)),"step" in q
            if q["allowed"]:
                fine[key[0]] = fine.get(key[0],0)+1
            else:
                table.setdefault(key,{}).setdefault(q["frame"],[]).append(q)
        out = []
        for (sides,between),t in table.items():
            ids = sorted(t)
            cut = [0]+[i for i in range(1,len(ids)) if ids[i]-ids[i-1]>max(1,round(.05*self.p.fps))]+[len(ids)]
            for x,y in zip(cut,cut[1:]):
                span = ids[x:y]
                flat = [q for f in span for q in t[f]]
                w = max(flat,key=lambda q:(round(q["depth_mm"],2),q["length_mm"]))
                ground = sides[-1][1]=="地面"
                bad = w["depth_mm"]>=DEEP_MM and (between or ground or max(q["length_mm"] for q in flat)>=LONG_MM)
                soft = any(z in ("裾","髪") for _,z in sides) or between and w["depth_mm"]<DEEP_MM
                name = lambda s:f"{s[0]}の{pierce.show(s[1])}" if s[0] else s[1]
                what = "をコマの間ですり抜ける" if between else "へ入る" if ground else "が交差"
                out.append(dict(kind="touch",between=between,sides=[list(s) for s in sides],first=span[0],last=span[-1],frame=w["frame"],value=round(w["depth_mm"],2),depth_mm=round(w["depth_mm"],2),
                                length_mm=round(max(q["length_mm"] for q in flat),1),at=w["at"],grade=BAD if bad and not soft else NOTE,
                                text=(f"{name(sides[0])}が{name(sides[1])}" if ground else f"{name(sides[0])}と{name(sides[1])}")+what,**({"step":w["step"]} if between else {})))
        out.sort(key=lambda e:(e["grade"]!=BAD,-e["depth_mm"]))
        return out,[dict(sides=[list(s) for s in k],count=n) for k,n in fine.items()]

    def report_head(self):
        return dict(rules=[{k:v for k,v in q.items() if k!="zones"} for q in self.rules],people=self.names,objects=[k for k,_ in self.others],
                    not_tested=["足と地面・足場（靴底の検査が受け持つ）","置き物どうし","面が触れずに中へ入った物"])

    def inspect(self):
        rows = self.scan()+self.ground()
        ev,fine = self.events(rows)
        return dict(self.report_head(),events=self.promises()+ev,allowed=fine,distance=self.distance() if len(self.names)>1 else []),rows
