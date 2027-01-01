# Copyright (c) 2026 Lida
"""MP25。顔・身体・衣装の交差を、骨 → 袖の袋 → 布の面 の順に直す。

どこを直すかは、交差の関係と、試して減ったかどうかで決める。
  骨      離れた部位どうし（手と太もも、前腕と腰など）。腕を開く、手先を外へ逃がす
  重み    腕の骨にそのまま付いて回る袖の袋。腕を軸に後ろへ回し、腕の側へたたむ
  揺れ    手が通るスカートの布。腰を支点に手の内側へ寝かせ、離れたらゆっくり戻す（aside.py）
  表面    体のすぐ外の布と、まぶた。体の面の外へ押し、つぶれた面は休止の辺の長さへ戻す
1つの直しごとに全コマを測り直し、別の部位・面・関節・足・揺れが悪くなれば元へ戻して理由を残す。
"""
from copy import copy
import numpy as np
from scipy.ndimage import gaussian_filter1d,maximum_filter1d
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from ..core.coords import m_to_mm,mm_to_m
from ..core.geom import Tree
from ..move import audit
from ..move.tools import X,Y,exp,mv,rot,ss,unit
from . import aside,checks,limbs,pierce,pierce_hold,pierce_keep,pierce_state,pierce_swing,restore,shaping
from .pierce import EYE,FIT,HAIR,LAYER,LIMB

OPEN = (6.,10.,14.,18.,22.)     # 腕を開く角度
FOLD = ((0.,1.),(0.,.5),(0.,.3),(45.,.4),(45.,.25),(70.,.3))     # 袖の袋（後ろへ回す度, 残す幅）
AWAY_MM = (4.,8.,12.,18.,26.,36.)
LESS = .7                       # 直したと言うには、対象の交差がこの割合以下になること【仮】
GAP_MM = 1.5                    # 体の面と布のすき間
PUSH_MM = 85.                   # 布の面を動かしてよい上限【仮】
SIDE_MM,SIDE_DEEP = 60.,3.      # 別の部位の1コマの交差が、これより長く・深く増えたら戻す【仮】
SEEN_MORE_MM = 25.              # 布の重なりで、外から見える交差の長さがこれより増えたら戻す【仮】
TUCK_MM = 22.                   # 隠れた肌を引っ込めてよい量【仮】
BARE_MM2 = 300.                 # 布の下に隠れていた肌が、これより多く見えたら戻す【仮】
FINE_MM2 = 60.                  # 見える肌の面積を測るとき、これより大きい面は分ける
BARE_MM = .05                   # 見える肌は最前面だけを数える。布のすぐ下に沿う肌を、見える肌に入れない
BAG_MM = 60.                    # 袖の袋を体の中から出す直しと、裾を寝かせる直しで、外形がふくらんでよい量【仮】
OUTLINE_MM = 40.                # 布・袖の直しで、外形が外へふくらんでよい量【仮】
SHAKE_MM = 6.                   # 24fpsでの、面の1コマの折れの増加の上限【仮】
SAMPLES = 10


def table(rows,regions):
    """部位の組ごとの、コマ別の長さと最大の深さ（コマ間の行は別に数える）"""
    out = {}
    for q in rows:
        if q["count"]:
            a,b = (regions.names[i][1] for i in q["pair"])
            r = out.setdefault((q["relation"],)+tuple(sorted((a,b))),dict(length={},depth=0.,between=0))
            if "step" in q:
                r["between"] += 1
            else:
                r["length"][q["frame"]] = r["length"].get(q["frame"],0.)+q["length_mm"]
            r["depth"] = max(r["depth"],q["depth_mm"])
    return out


def amount(rows,frames=None):
    """交差の長さの合計。コマの間だけの物は1件20mmとして数える"""
    use = None if frames is None else set(frames)
    return sum(20. if "step" in q else q["length_mm"] for q in rows if q["count"] and (use is None or q["frame"] in use))


def crease(key,gain,deep):
    """別の所の悪化とみなす増え方か。隣り合う部位の布の重なりは、ひじ・わきを曲げれば必ず増えるので、緩く見る"""
    rel,a,b = key
    k = 2.5 if rel!=LIMB and pierce.near(a,b) else 1.
    return gain>SIDE_MM*k and deep>(8. if k>1 else SIDE_DEEP)


def grown(before,after):
    """別の所で増えた交差。1コマの長さと深さの両方が増えた部位の組"""
    out = []
    for k,v in after.items():
        old = before.get(k,dict(length={},depth=0.,between=0))
        gain = {f:x-old["length"].get(f,0.) for f,x in v["length"].items()}
        f = max(gain,key=gain.get) if gain else None
        if f is not None and crease(k,gain[f],v["depth"]) and v["depth"]>1.1*old["depth"] and gain[f]>.15*max(old["length"].values(),default=0.):
            out.append((k,f,gain[f],v["depth"]))
    return out


class Fixer:
    def __init__(self,s,p,protect=(),say=lambda m:None,watch=None):
        self.s,self.say = s,say
        self.watch,self.refused = watch,None        # watch(self,前,案) → (理由, 止めるコマ)。場面ごとの検査（家具など）
        self.r = pierce.Regions(s)
        self.w = restore.Work(s,p,protect)
        self.shapes = shaping.Shapes(s,self.r)
        self.base = p
        self.zone = np.array([n[1] for n in self.r.names])
        self.kind = np.array([n[2] for n in self.r.names])
        self.tz,self.tk = self.zone[self.r.group],self.kind[self.r.group]
        self.unit = s.base.height*s.scale/1.58
        self.found = self.steps = self.swing = None
        self.states,self._seen = [],{}
        self.on_face = np.unique(self.r.tri)
        self.hold,self.seat = pierce_hold.hands(p),pierce_hold.seated(p)

    # ---- 測る ----
    def state(self,p):
        """案 p の全コマの頂点と面の検査。直前の案と違う所だけ計算する"""
        have = next((x for x in self.states if x.p is p),None)
        if have is None:
            have = pierce_state.State(self.s,p,self.r,self.states[-1] if self.states else None)
            self.states = self.states[-2:]+[have]
        return have

    def follow(self,p):
        """追跡。頂点は state から受け取る"""
        at = self.state(p)
        return pierce.Track(self.s,p,self.r,at.vertices,store=at)

    def scan(self,p,relations=pierce.RELATIONS,frames=None,between=True):
        return self.follow(p).scan(relations,frames,between and frames is None)

    def rescan(self,rows,p,q):
        """p → q で動いた領域とコマだけ測り直し、ほかは前の行を使う"""
        now = self.state(q).lend(self.state(p)) if q is not p else None
        try:
            return self._rescan(rows,p,q)
        finally:
            if now is not None:
                now.settle()

    def _rescan(self,rows,p,q):
        a,b = self.state(p).vertices,self.state(q).vertices
        moved,frames = np.zeros(len(self.r.rest_v),bool),set()
        for f,m in enumerate(pierce_state.spread(lambda f:None if a(f) is b(f) else np.abs(b(f)-a(f)).max(1)>1e-6,range(p.F))):
            if m is not None and m.any():
                moved |= m
                frames.add(f)
        g = frozenset(np.unique(self.r.group[moved[self.r.tri].any(1)]).tolist())
        if not g:
            return rows
        t = self.follow(q)
        starts = {s for s,_ in t.cuts}
        gaps = {f for f in range(1,p.F) if f not in starts and (f in frames or f-1 in frames)}
        keep = [z for z in rows if not (g&set(z["pair"]) and (z["frame"]+1 in gaps if "step" in z else z["frame"] in frames))]
        old = {f:set() for f in range(p.F)}
        for z in rows:
            if z["count"] and "step" not in z:
                old[z["frame"]].add(z["pair"])
        return keep+t.check(frames,gaps,only=g,old=old)

    def zones(self,q):
        return [self.r.names[i][1] for i in q["pair"]]

    def parts(self,q):
        return [self.r.names[i][0] for i in q["pair"]]

    def sample(self,frames):
        f = np.asarray(sorted(frames))
        return f if len(f)<=SAMPLES else f[np.unique(np.linspace(0,len(f)-1,SAMPLES).round().astype(int))]

    def shapes_of(self,p):
        """部品ごとの (つぶれ・伸びの面の数, 全コマの頂点)"""
        x = self.state(p).fill()
        return x.faces(),x.path

    # ---- 腕を開く ----
    def window(self,p,frames,ease=.25):
        """交差のあるコマで 1、まわりへなめらかに 0。守るコマは動かさない"""
        g = np.zeros(p.F)
        g[list(frames)] = 1
        width = max(1,int(round(ease*p.fps)))
        for _,a,n in self.w.cuts:
            x = maximum_filter1d(g[a:a+n],2*width+1,mode="nearest")
            g[a:a+n] = np.maximum(gaussian_filter1d(x,width/2.5,mode="nearest"),0) if x.any() else 0
            if g[a:a+n].min()>.6:
                g[a:a+n] = 1        # 歩行のように全体で交わる動きは、カット全体を同じ角度にして振りを残す
        return self.guard(g,p)

    def guard(self,g,p):
        """守るコマで 0。まわりも急に変えない"""
        return g*self.away(self.w.protect,p)

    def away(self,lock,p,seconds=.25):
        """lock のコマで 0、離れるほど 1。同じカットの中だけで見る"""
        out = np.ones(p.F)
        for _,a,n in self.w.cuts:
            ids = np.flatnonzero(lock[a:a+n])
            if len(ids):
                out[a:a+n] = ss(0,max(2,seconds*p.fps),np.abs(np.arange(n)[:,None]-ids).min(1).astype(float))
        return out

    def busy(self,p,sd):
        """物を持つ・武器を持つカットの腕は、開くと持ち物から離れる"""
        out = np.zeros(p.F,bool)
        if self.w.grip is not None and self.w.grip["side"]==sd:
            e = self.w.grip["e"]
            out[max(0,e["手を伸ばす"]):e["手を戻す"]+1] = True
        for k,a,n in self.w.cuts:
            out[a:a+n] |= k in self.w.props
        return out|self.hold[sd]

    def drop(self,p,sd):
        """手が肩よりどれだけ下にあるか（胴の向きで測り、腕の長さで割る）"""
        i,j,h,c = (self.s.rig.i[n] for n in ("UpperArm."+sd,"Forearm."+sd,"Hand."+sd,"UpperChest"))
        H = self.s.rig.H
        size = np.linalg.norm(H[j]-H[i])+np.linalg.norm(H[h]-H[j])
        return -np.einsum("fji,fj->fi",p.D[c],p.P[h]-p.P[i])[:,2]/size

    def beside(self,p,sd):
        """上腕と、胴の下向きの間の角（cos）"""
        i,j,c = (self.s.rig.i[n] for n in ("UpperArm."+sd,"Forearm."+sd,"UpperChest"))
        return -np.einsum("fji,fj->fi",p.D[c],unit(p.P[j]-p.P[i]))[:,2]

    def lowered(self,p,sd,bent):
        """腕を開いてよい度合い 0〜1。手を胸や顔へ上げていく途中でなめらかに 0。bent は、ひじを体に付けて手を上げている腕"""
        g = ss(np.cos(np.radians(70)),np.cos(np.radians(50)),self.beside(p,sd)) if bent else ss(.15,.4,self.drop(p,sd))
        for _,a,n in self.w.cuts:
            g[a:a+n] = gaussian_filter1d(g[a:a+n],.05*p.fps,mode="nearest")
        return g

    def opened(self,p,sd,gain,deg,forward=0.,bent=False):
        q = limbs.clone(p)
        gain = gain*self.lowered(p,sd,bent)
        f = np.flatnonzero(gain>1e-4)
        if len(f):
            i = self.s.rig.i["UpperArm."+sd]
            chest = p.D[self.s.rig.i["UpperChest"],f]
            v = np.einsum("fji,fj->fi",chest,p.P[self.s.rig.i["Forearm."+sd],f]-p.P[i,f])
            sg = 1 if sd=="L" else -1
            now = np.degrees(np.arctan2(v[:,1]*sg,-v[:,2]))     # いまの開き。上げている腕は開かない
            a = np.radians(deg*gain[f]*(1-ss(35,70,now)))*sg
            limbs.turn(self.s.rig,q,"UpperArm."+sd,f,chest@rot(X,a)@rot(Y,-np.radians(forward*gain[f]))@chest.swapaxes(-1,-2))
        return q

    def hanging(self,p,sd):
        """上腕を下ろしているコマ（胴の下向きから55度以内）"""
        return self.beside(p,sd)>np.cos(np.radians(55))

    def fix_arms(self,p,rows):
        """1本ずつ、手と前腕の肌が抜けるいちばん小さい角度を選ぶ"""
        low = {"腰","胴","裾","もも.L","もも.R","すね.L","すね.R"}
        for sd,bent in [(sd,bent) for sd in "LR" for bent in (False,True)]:
            own = {"手."+sd,"前腕."+sd}
            def want(q,own=own):
                z = self.zones(q)
                return q["relation"]==LIMB and len(own&set(z))==1 and bool(low&set(z))
            label = pierce.LEFT[sd]+"腕"
            sums = np.zeros(p.F)
            for q in rows:
                if q["count"] and want(q) and "step" not in q:
                    sums[q["frame"]] += q["length_mm"]
            # 下ろした腕と、ひじを曲げて手を上げている腕は、開く角度を別々に決める
            hit = np.flatnonzero((sums>5.)&self.hanging(p,sd)&((self.drop(p,sd)>.25)!=bent))
            if not len(hit):
                continue
            free = [f for f in hit if not self.busy(p,sd)[f]]
            if not free:
                self.block(label,hit,"物を持つ区間なので腕を動かさない")
                continue
            near = np.zeros(p.F,bool)
            for _ in range(3):      # 家具へ入る・急に折れるコマがあって戻された案は、そのコマの前後だけ元の腕にしてやり直す
                self.refused = None
                gain = self.window(p,free)*self.away(self.busy(p,sd),p)*self.away(near,p,.8)        # 物を持つ区間の境で、急に戻さない
                pick = self.sample([f for f in free if gain[f]>.3])
                if not len(pick):
                    self.block(label,free,"家具のそばか、急に折れるコマなので腕を動かさない" if near.any() else "守るコマなので腕を動かさない")
                    break
                start = self.skin_length(p,sd,pick,low)
                tried = [(0.,start)]
                for deg in OPEN:
                    tried.append((deg,self.skin_length(self.opened(p,sd,gain,deg,bent=bent),sd,pick,low)))
                    if tried[-1][1]<=.01*max(start,1e-9):
                        break
                best = min(x for _,x in tried)
                order = [d for d,x in tried if d and x<=.02*start][:2] or [d for d,x in tried if d and x<=.15*start][:2] or [d for d,x in tried if d and x<=max(1.1*best,.02*start)][:1]
                new = None
                for deg,forward in [(d,0.) for d in order]+[(d,10.) for d in order]:
                    q = self.opened(p,sd,gain,deg,forward,bent)
                    how = f"腕を {deg:g}度 開く"+(f"・前へ {forward:g}度" if forward else "")
                    new = self.try_plan(p,q,rows,want,label,"骨",how,free,least=.97 if near.any() else .92)
                    if new is not None:
                        break
                if new is not None:
                    p,rows = new
                    break
                if self.refused is None:
                    break
                near |= self.refused
        return p,rows

    def skin_length(self,p,sd,frames,low):
        """手・前腕の肌と小物（袖を除く）の、腰から下・胴との交差の長さ"""
        t = self.follow(p)
        t.relations = (LIMB,)
        own = {"手."+sd,"前腕."+sd}
        bags = self.bags()
        out = 0.
        for f in frames:
            for q in t.rows(self.r.cross(t.vertices(f),(LIMB,)),f):
                a,b = (self.r.names[i] for i in q["pair"])
                if a[1] in own and b[1] in low or b[1] in own and a[1] in low:
                    if a[0] not in bags and b[0] not in bags:
                        out += q["length_mm"]
        return out

    # ---- 袖の袋 ----
    def bags(self):
        """前腕の軸から、腕の太さの2倍より離れた面を持つ、腕の服。部品名 → 表"""
        if not hasattr(self,"_bags"):
            self._bags = {}
            rig = self.s.rig
            for q in self.r.surfaces:
                if q.weights is None or q.part.name==self.s.base.face.name:
                    continue
                w = sum(np.asarray(q.weights[:,rig.i[b+"."+sd]].todense()).ravel() for sd in "LR" for b in ("Forearm","Hand"))
                if (w>.5).sum()<30:
                    continue
                far = 0.
                for sd in "LR":
                    a,b = rig.H[rig.i["Forearm."+sd]],rig.H[rig.i["Hand."+sd]]
                    ids = np.asarray(q.weights[:,rig.i["Forearm."+sd]].todense()).ravel()>.5
                    if ids.any():
                        x = q.part.V[ids]-a
                        e = unit(b-a)
                        far = max(far,float(np.linalg.norm(x-(x@e)[:,None]*e,axis=1).max())*self.s.scale)
                if far>.09*self.unit:
                    self._bags[q.part.name] = q
        return self._bags

    def folded(self,q,v,p,f,turn,width,sides):
        """腕の軸から離れた袋を、後ろへ turn 度回し、軸からの距離を width 倍へ縮める。戻り値は世界の移動"""
        rig,R = self.s.rig,p.root[f]
        d = np.zeros_like(v)
        lo = .045*self.unit
        for sd,g0 in sides.items():
            if g0<=1e-4:
                continue
            a,b = (R[:3,:3]@p.P[rig.i[n+"."+sd],f]+R[:3,3] for n in ("Forearm","Hand"))
            e = unit(b-a)
            w = np.asarray((q.weights[:,rig.i["Forearm."+sd]]+q.weights[:,rig.i["Hand."+sd]]).todense()).ravel()*g0
            x = v-a
            along = x@e
            off = x-along[:,None]*e
            far = np.linalg.norm(off,axis=1)
            g = ss(lo,lo+.04*self.unit,far)*w
            n = mv(exp(e[None]*np.radians(turn*(1 if sd=="L" else -1)*g)[:,None]),off)
            m = np.where(far>lo,(lo+(far-lo)*width)/np.maximum(far,1e-6),1.)
            d += n*(1+(m-1)*w)[:,None]-off
        return d

    def fix_bags(self,p,rows):
        for name,q,bent in [(name,q,bent) for name,q in self.bags().items() for bent in (False,True)]:
            def want(q,name=name):
                return q["relation"]==LIMB and name in self.parts(q)
            # 上げている腕の袋は、下へ垂れていてよい。下ろした腕と、ひじを曲げた腕は、たたみ方を別々に決める
            down = {sd:self.hanging(p,sd)&((self.drop(p,sd)>.25)!=bent) for sd in "LR"}
            hit = {sd:sorted({q["frame"] for q in rows if want(q) and down[sd][q["frame"]] and q["length_mm"]>30. and "前腕."+sd in self.zones(q)}) for sd in "LR"}
            if not any(hit.values()):
                continue
            frames = sorted(set(hit["L"])|set(hit["R"]))
            gain = {sd:self.window(p,hit[sd])*self.lowered(p,sd,bent) if hit[sd] else np.zeros(p.F) for sd in "LR"}
            k = self.r.surfaces.index(q)
            sl = slice(self.r.offset[k],self.r.offset[k+1])
            track = self.follow(p)
            track.relations = (LIMB,)
            pick = self.sample(frames)
            cost = []
            for turn,width in FOLD:
                x = broken = 0
                for f in pick:
                    v = track.vertices(f).copy()
                    v[sl] += self.folded(q,v[sl],p,f,turn,width,{sd:gain[sd][f] for sd in "LR"})
                    x += sum(z["length_mm"] for z in track.rows(self.r.cross(v,(LIMB,)),f) if any(self.r.names[i][0]==name for i in z["pair"]))
                    _,a,l = q.measure(v[sl])
                    broken += int((a<.1).sum()+(l>2.5).sum())
                cost.append((turn,width,x,broken))
            start = cost[0]
            rest = [c for c in cost[1:] if c[3]<=start[3]+4*len(pick) and c[2]<LESS*start[2]]
            label = name+" の袋"
            if not rest:
                self.block(label,frames,f"後ろへ回す・たたむ {len(cost)-1}案で、交差が{100*(1-LESS):.0f}%以上減らない（最良 {100*min(c[2] for c in cost)/max(start[2],1e-9):.0f}%）")
                continue
            low = min(c[2] for c in rest)
            order = sorted((c for c in rest if c[2]<=1.25*low+1),key=lambda c:(c[0],-c[1]))[:2]
            order += sorted((c for c in rest if c not in order),key=lambda c:c[2])[:2]      # よく減る案が戻されたら、次に減る案
            for turn,width,*_ in order:
                def move(f,v,p=p,turn=turn,width=width):
                    return self.folded(q,v,p,f,turn,width,{sd:gain[sd][f] for sd in "LR"})
                new = self.try_shape(p,rows,name,move,np.flatnonzero(np.maximum(gain["L"],gain["R"])>1e-3),
                                     want,label,"重み",
                                     f"腕を軸に後ろへ {turn:g}度・幅を {width:g}倍へたたむ",frames,least=.9,slack=4.,shake=30.)
                if new is not None:
                    p,rows = new
                    break
        return p,rows

    # ---- 揺れの解き直し ----
    def fix_swing(self,p,rows):
        """腕を直したら、髪と布の揺れを直した体で解き直す。この後の布と肌の直しは、解き直した揺れの上で行う。
        貫通が戻るときは差を弱め、それでも悪くなるなら直す前の揺れのままにして理由を残す"""
        if p.D is self.base.D:
            self.swing = dict(applied=False,reason="腕の骨を変えていない")
            return p,rows
        self.say("髪と布の揺れを、直した腕で解き直す")
        turn,use,why = pierce_swing.redo(self.s,self.base,p)
        if why:
            self.swing = dict(applied=False,reason=why)
            return p,rows
        guard,label = self.guard(self.away(self.seat,p),p),"髪と布の揺れ"
        frames = np.flatnonzero(np.max([np.linalg.norm(v,axis=1) for v in turn.values()],axis=0)*guard>1e-4)
        if not len(frames):
            self.swing = dict(applied=False,reason="守るコマなので揺れを変えない")
            return p,rows
        for gain in pierce_swing.GAINS:
            q = pierce_swing.apply(self.s,p,turn,use,gain,guard)
            mm,f = pierce_swing.reach(self.s,p,q,use)
            new = self.try_plan(p,q,rows,None,label,"揺れの解き直し",f"直した腕で解き直した差の {gain*100:.0f}%（{f}コマで最大 {mm:.0f}mm）",frames.tolist(),1.)
            if new is not None:
                self.swing = dict(applied=True,gain=gain,mm=round(mm,1),frame=f,rows=len(use))
                self.blocked = [b for b in self.blocked if b["part"]!=label] if gain==1 else self.blocked
                return new
        self.swing = dict(applied=False,reason="解き直すと貫通か急な折れが増えるので、直す前の揺れのまま")
        return p,rows

    # ---- 手が通る布 ----
    def fix_aside(self,p,rows):
        """腕を下ろして歩くと、手がスカートの布を通る。腕の振りは変えず、布の方を手の内側へ寝かせる"""
        bags = self.bags()
        def own(q,sd):
            """腕と、腰から下がる布の交差か"""
            a,b = (self.r.names[i] for i in q["pair"])
            for arm,cloth in ((a,b),(b,a)):
                if arm[1] in ("手."+sd,"前腕."+sd) and arm[0] not in bags and cloth[1] in ("腰","裾") and cloth[2]=="服":
                    return q["relation"]==LIMB
            return False
        sides = {}
        for sd in "LR":
            sums = np.zeros(p.F)
            for q in rows:
                if q["count"] and "step" not in q and own(q,sd):
                    sums[q["frame"]] += q["length_mm"]
            hit = [f for f in np.flatnonzero(sums>3.) if not self.w.protect[f] and not self.seat[f]]
            if hit:
                sides[sd] = hit
        if not sides:
            return p,rows
        lean = aside.Lean(self)
        if not lean.any:
            return p,rows
        self.say("手が通るスカートの布　寝かせる向きと量を探す")
        _,D = lean.plan(p,sides,self.guard(self.away(self.seat,p),p))
        hit = sorted(set().union(*sides.values()))
        label = "・".join(pierce.LEFT[sd]+"手" for sd in sides)+"が通るスカートの布"
        good = []
        def tryout(stops):
            E = lean.legs(p,D,stops)
            size = m_to_mm(float(np.linalg.norm(E,axis=2).max()))
            return self.try_shape(p,rows,None,lean.mover(E),np.flatnonzero(np.abs(E).max((1,2))>1e-5),
                                  lambda q:own(q,"L") or own(q,"R"),label,"揺れ",f"手の内側へ最大 {size:.0f}mm 寝かせ、離れたらゆっくり戻す（脚の外で止める直し {stops[0]+1}回）",
                                  hit,least=.5,slack=8.,shake=12.,together=True)
        for stops in aside.STOPS:           # 残りがほぼ無ければそこで決め、無ければいちばん残りの少ない案
            mark = self.shapes.mark()
            new = tryout(stops)
            if new is None:
                continue
            log = self.steps[-1]
            if log["after_mm"]>.02*log["before_mm"] and len(good)<len(aside.STOPS)-1:
                good.append((log["after_mm"],stops))
                self.steps.pop()
                self.shapes.drop(new[0],mark)
                continue
            if good and good[0][0]<=log["after_mm"]:
                self.steps.pop()
                self.shapes.drop(new[0],mark)
                continue
            good = None
            break
        if good:
            new = tryout(min(good)[1])
        elif good is not None:
            return p,rows
        self.blocked = [b for b in self.blocked if b["part"]!=label]     # 別の案で直った
        return new

    # ---- 手先を逃がす ----
    def fix_hands(self,p,rows):
        """頬に添えた手のように、少しだけ入っている手を、相手の中心から外へ動かす"""
        rig = self.s.rig
        for sd in "LR":
            hand = "手."+sd
            label = pierce.show(hand)
            for other in ("頭","胴","腰","もも.L","もも.R","首","裾"):
                want = lambda q,other=other:q["relation"]==LIMB and set(self.zones(q))=={hand,other}
                sums = np.zeros(p.F)
                for q in rows:
                    if q["count"] and want(q) and "step" not in q:
                        sums[q["frame"]] += q["length_mm"]
                hit = np.flatnonzero(sums>3.)
                if not len(hit):
                    continue
                free = [f for f in hit if not self.busy(p,sd)[f] and not self.w.protect[f]]
                if not free:
                    self.block(label,hit,"守るコマか、物を持つ区間なので手を動かさない")
                    continue
                need = self.escape(p,sd,other,free)
                if need is None:
                    self.block(label,free,f"{pierce.show(other)}から {18 if other in ('頭','首') else AWAY_MM[-1]:g}mm までの移動では抜けない")
                    continue
                q = limbs.clone(p)
                f = np.flatnonzero((np.abs(need)>1e-6).any(1))
                limbs.arm(rig,q,sd,f,p.P[rig.i["Hand."+sd],f]+need[f])
                new = self.try_plan(p,q,rows,want,label,"骨",f"手を {pierce.show(other)} から最大 {m_to_mm(np.linalg.norm(need,axis=1).max()*self.s.scale):.0f}mm 離す",free,least=.75)
                if new is not None:
                    p,rows = new
        return p,rows

    def escape(self,p,sd,other,frames):
        """コマごとに、交差が消えるいちばん小さい移動（骨格座標）。まわりのコマへなめらかに広げる"""
        rig = self.s.rig
        hand = "手."+sd
        track = self.follow(p)
        track.relations = (LIMB,)
        pick = frames if len(frames)<=2*SAMPLES else [frames[i] for i in np.unique(np.linspace(0,len(frames)-1,2*SAMPLES).round().astype(int))]
        def left(q,f):
            t = pierce.Track(self.s,q,self.r)
            t.relations = (LIMB,)
            v = t.vertices(f)
            return sum(z["length_mm"] for z in t.rows(self.r.cross(v,(LIMB,),mine),f) if set(self.zones(z))=={hand,other})
        mine = frozenset(i for i,n in enumerate(self.r.names) if n[1]==hand)
        h = rig.i["Hand."+sd]
        body = np.unique(self.r.tri[(self.tz==other)&(self.tk!="髪")])
        found = []
        for f in pick:
            v = track.vertices(f)
            at = np.array([z["at"] for z in track.rows(self.r.cross(v,(LIMB,),mine),f) if z["count"] and set(self.zones(z))=={hand,other}])
            if not len(at):
                continue
            c = v[body]
            mid = (c.min(0)+c.max(0))/2
            if other!="頭":            # 胴・脚は縦に長いので、同じ高さの中心から外へ
                near = c[np.abs(c[:,2]-at[:,2].mean())<.04]
                mid = np.r_[near[:,:2].mean(0) if len(near) else mid[:2],at[:,2].mean()]
            away = p.root[f,:3,:3].T@unit(at.mean(0)-mid)
            ways = [away]+[p.D[h,f]@(s*e) for e in np.eye(3) for s in (1,-1)]      # 相手の中心から外、手の6方向
            found.append((f,away,ways,left(p,f)))
        most = [m for m in AWAY_MM if m<=(18 if other in ("頭","首") else AWAY_MM[-1])]
        best = None
        for k in range(7):
            if not found or np.mean([w[k]@a for _,a,w,_ in found])<.35:
                continue
            row = {}
            for f,_,ways,now in found:
                for mm in most:
                    if best is not None and mm>best[0]+4:
                        break
                    q = limbs.clone(p)
                    limbs.arm(rig,q,sd,np.array([f]),(p.P[h,f]+ways[k]*mm_to_m(mm)/self.s.scale)[None])
                    if left(q,f)<=.12*now:
                        row[f] = ways[k]*mm_to_m(mm)/self.s.scale,mm
                        break
                if len(found)-len(row)>.25*len(found)+sum(g>f for g,*_ in found):
                    break
            if len(row)>=.75*len(found):
                top = max(mm for _,mm in row.values())
                if best is None or top<best[0]:
                    best = top,row
        if best is None:
            return None
        out = np.zeros((p.F,3))
        for f,(d,_) in best[1].items():
            out[f] = d
        return self.flow(p,out)

    def flow(self,p,out):
        """数コマで求めた移動 (F,3) の間を埋め、必要な量を保ったままならす"""
        size = np.linalg.norm(out,axis=1)
        for _,a,n in self.w.cuts:
            ids = np.flatnonzero(size[a:a+n]>0)
            if not len(ids):
                continue
            t = np.arange(n)
            way = np.stack([np.interp(t,ids,out[a+ids,c]/size[a+ids]) for c in range(3)],1)
            amount = np.interp(t,ids,size[a+ids],left=0,right=0)
            width = max(2,int(round(.12*p.fps)))
            amount = gaussian_filter1d(maximum_filter1d(amount,2*width+1,mode="nearest"),width/1.6,mode="nearest")
            way = gaussian_filter1d(way,width,axis=0,mode="nearest")
            out[a:a+n] = unit(way)*amount[:,None]
        return out*self.guard(np.ones(p.F),p)[:,None]

    # ---- 布を体の外へ ----
    def graph(self,q):
        """溶接した点の、隣の平均の行列"""
        if not hasattr(q,"smooth"):
            weld = q.part.weld if q.part.weld is not None else np.arange(len(q.part.V))
            _,q.node = np.unique(weld,return_inverse=True)
            n = q.node.max()+1
            e = q.node[np.concatenate([q.tri[:,[0,1]],q.tri[:,[1,2]],q.tri[:,[2,0]]])]
            e = np.unique(np.concatenate([e,e[:,::-1]]),axis=0)
            e = e[e[:,0]!=e[:,1]]
            A = csr_matrix((np.ones(len(e)),(e[:,0],e[:,1])),shape=(n,n))
            deg = np.asarray(A.sum(1)).ravel()
            q.count = np.bincount(q.node,minlength=n)
            q.smooth = csr_matrix((np.repeat(1/np.maximum(deg,1),np.diff(A.indptr)),A.indices,A.indptr),shape=A.shape)
        return q.smooth

    def limb_axes(self,p,f):
        rig,R = self.s.rig,p.root[f]
        at = lambda n:R[:3,:3]@p.P[rig.i[n],f]+R[:3,3]
        for sd in "LR":
            yield {"もも."+sd,"すね."+sd},[(at("UpperLeg."+sd),at("LowerLeg."+sd)),(at("LowerLeg."+sd),at("Foot."+sd))]
            yield {"上腕."+sd,"前腕."+sd},[(at("UpperArm."+sd),at("Forearm."+sd)),(at("Forearm."+sd),at("Hand."+sd))]
        c = at("Pelvis")
        yield {"腰"},[(c+[0,0,.08*self.unit],c-[0,0,.12*self.unit])]

    def outside(self,v,all_v,p,f,zones,layer,solid=None):
        """布の点が手足の肌の内側にあれば、骨の軸から外へ、肌の外まで押す量（世界）。solid: 肌の代わりに相手にする面の印"""
        solid = self.tk=="体" if solid is None else solid
        need = np.zeros(len(v))
        way = np.zeros_like(v)
        for own,segments in self.limb_axes(p,f):
            if not own&zones:
                continue
            skin = self.r.tri[np.isin(self.tz,list(own))&solid]
            if not len(skin):
                continue
            ids = np.unique(skin)
            low,high = all_v[ids].min(0)-.02,all_v[ids].max(0)+.02
            near = np.flatnonzero(((v>=low)&(v<=high)).all(1))
            if not len(near):
                continue
            tree = Tree(all_v,skin)
            best = None
            for a,b in segments:
                e = b-a
                u = np.clip(((v[near]-a)@e)/(e@e),.02,.98)
                c = a+u[:,None]*e
                r = np.linalg.norm(v[near]-c,axis=1)
                if best is None:
                    best = r,c
                else:
                    m = r<best[0]
                    best = np.where(m,r,best[0]),np.where(m[:,None],c,best[1])
            r,c = best
            d = (v[near]-c)/np.maximum(r[:,None],1e-6)
            hit,_ = tree.ray(c+0.,d+0.)
            gap = mm_to_m(GAP_MM)+layer[near]
            push = np.where(np.isfinite(hit)&(hit<.2*self.unit)&(r>.006),hit+gap-r,0)
            m = push>np.maximum(need[near],0)
            need[near[m]],way[near[m]] = push[m],d[m]
        return need,way

    def spread(self,q,need,way):
        """必要な所は量を守り、まわりへ網目に沿ってなめらかに広げる"""
        S = self.graph(q)
        n = len(q.count)
        d = np.zeros((n,3))
        low = np.zeros(n)
        np.maximum.at(low,q.node,need)
        top = need>=low[q.node]-1e-12
        d[q.node[top]] = (way*need[:,None])[top]
        fixed = low>1e-6
        x = d.copy()
        for _ in range(14):
            x = .5*x+.5*(S@x)
            x[fixed] = np.where((np.einsum("ij,ij->i",x[fixed],unit(d[fixed]))<low[fixed])[:,None],d[fixed],x[fixed])
        size = np.linalg.norm(x,axis=1)
        x *= np.minimum(1,mm_to_m(PUSH_MM)/np.maximum(size,1e-9))[:,None]
        return x[q.node]

    def layers(self):
        """重ね着の順。休止で体から遠い布ほど、少し大きいすき間にする"""
        skin = self.r.tri[self.tk=="体"]
        tree = Tree(self.r.rest_v,skin)
        for k,q in enumerate(self.r.surfaces):
            v = self.r.rest_v[self.r.offset[k]:self.r.offset[k+1]]
            dist = _near(tree,v)
            q.layer = mm_to_m(5.)*(1-np.exp(-dist/.02))

    def stack(self):
        """服の点を全部まとめた網目。重なった布と飾りを、休止で近い点どうしで結ぶ"""
        if not hasattr(self,"_stack"):
            use = [k for k,q in enumerate(self.r.surfaces) if q.weights is not None and (self.tk[self.r.owner==k]=="服").all()]
            ids = np.concatenate([np.arange(self.r.offset[k],self.r.offset[k+1]) for k in use])
            x = self.r.rest_v[ids]
            d,j = cKDTree(x).query(x,k=min(14,len(x)),distance_upper_bound=.022*self.unit)
            ok = np.isfinite(d)
            i = np.repeat(np.arange(len(x)),ok.sum(1))
            w = np.exp(-(d[ok]/(.010*self.unit))**2)
            A = csr_matrix((w,(i,j[ok])),shape=(len(x),len(x)))
            A = A+A.T
            S = csr_matrix((A.data/np.repeat(np.asarray(A.sum(1)).ravel(),np.diff(A.indptr)),A.indices,A.indptr),shape=A.shape)
            self._stack = use,ids,S,np.concatenate([self.r.surfaces[k].layer for k in use]),j,ok&(d<.012*self.unit)
        return self._stack

    def reach(self,need,hops):
        """need のある点から hops 回ならしても 0 のままの点を除いた、点の番号と行列。前のコマの物が使えれば使う"""
        S = self.stack()[2]
        have = getattr(self,"_reach",None)
        if have is None or (need&~have[0]).any():
            def wider(m,n):
                for _ in range(n):
                    m = S@m
                return m>0
            seed = wider((need if have is None else need|have[0]).astype(float),2)       # 次のコマで少し広がっても、作り直さない
            ids = np.flatnonzero(wider(seed.astype(float),hops))
            self._reach = have = seed,ids,S[ids][:,ids]
        return have[1:]

    def drape(self,p,f,v,zones,solid=None):
        """手足の肌の内側にある布を、重なった布ごと外へ。{部品: 移動}"""
        use,ids,S,layer,near,close = self.stack()
        x = v[ids]
        need,way = self.outside(x,v,p,f,zones,layer,solid)
        if not need.any():
            return {}
        # 近い点のうち、いちばん深い所に合わせる。表と裏の布が同じだけ動くので、重なりの順が変わらない
        use_,S = self.reach(need>0,18)
        near,close = near[use_],close[use_]
        n = np.where(close,need[np.where(close,near,0)],0)
        top = n.argmax(1)
        row = np.arange(len(use_))
        low,to = n[row,top],way[near[row,top]]
        fixed = low>1e-6
        base = to*low[:,None]
        d = np.where(fixed[:,None],base,0)
        for _ in range(16):
            d = .4*d+.6*(S@d)
            short = fixed&(np.einsum("ij,ij->i",d,to)<low)
            d[short] = base[short]
        size = np.linalg.norm(d,axis=1)
        d *= np.minimum(1,mm_to_m(PUSH_MM)/np.maximum(size,1e-9))[:,None]
        full = np.zeros((len(x),3))
        full[use_] = d
        d = full
        out,at = {},0
        for k in use:
            n = self.r.offset[k+1]-self.r.offset[k]
            if np.abs(d[at:at+n]).max()>1e-6:
                out[self.r.surfaces[k].part.name] = d[at:at+n]
            at += n
        return out

    def tuck(self,p,f,v,zones):
        """布の下に隠れているはずの肌が布より外に出た所を、骨の軸の側へ引っ込める。見えている肌は動かさない。{部品: 移動}"""
        r = self.r
        if not hasattr(self,"_under"):
            hidden = np.zeros(len(r.rest_v),bool)
            hidden[r.tri[self.covered()]] = True
            seen = np.ones(len(r.tri),bool)
            seen[self.covered()] = False
            hidden[r.tri[seen&(self.tk=="体")]] = False      # 見えている面に使う点は、境目も動かさない
            # 脚は、靴や下ばきの口のそばで、見えている肌とのつながりを変えない。口から離れるほど大きく引っ込めてよい
            seen = np.unique(r.tri[seen&(self.tk=="体")])
            self._deep = ss(.004,.03,cKDTree(r.rest_v[seen]).query(r.rest_v)[0]/self.unit) if len(seen) else np.ones(len(hidden))
            self._under = hidden        # コマを並べて計算するので、使う値がそろってから印になるこれを置く
        skin = r.tri[np.isin(self.tz,list(zones))&(self.tk=="体")]
        ids = np.unique(skin)
        ids = ids[self._under[ids]] if len(ids) else ids
        cloth = r.tri[self.tk=="服"]
        if not len(ids) or not len(cloth):
            return {}
        near = cloth[(np.abs(v[cloth[:,0]]-v[ids].mean(0))<np.ptp(v[ids],axis=0)/2+.15).all(1)]
        if not len(near):
            return {}
        tree = Tree(v,near)
        best = None
        for own,segments in self.limb_axes(p,f):
            if not own&set(zones):
                continue
            for a,b in segments:
                e = b-a
                u = np.clip(((v[ids]-a)@e)/(e@e),.02,.98)
                c = a+u[:,None]*e
                n = np.linalg.norm(v[ids]-c,axis=1)
                best = (n,c) if best is None else (np.minimum(n,best[0]),np.where((n<best[0])[:,None],c,best[1]))
        if best is None:
            return {}
        n,c = best
        d = (v[ids]-c)/np.maximum(n[:,None],1e-6)
        back = .45*n                                    # 軸の近くの布（折れたひじの内側など）は相手にしない
        hit,_ = tree.ray(c+back[:,None]*d,d+0.)
        want = back+hit-mm_to_m(GAP_MM)
        push = np.where(np.isfinite(hit)&(want<n),n-np.maximum(want,.55*n),0)
        push = push*(1-ss(mm_to_m(TUCK_MM),mm_to_m(1.4*TUCK_MM),push))   # 深く入った所は、ここでは直らない。境で急に切り替えない
        need,way = np.zeros(len(v)),np.zeros_like(v)
        need[ids],way[ids] = push,-d
        out = {}
        for k in np.unique(np.searchsorted(r.offset,ids[push>0],side="right")-1):
            sl = slice(r.offset[k],r.offset[k+1])
            x = self.spread(r.surfaces[k],need[sl],way[sl])
            x[~self._under[sl]] = 0
            if zones&{"もも.L","もも.R","すね.L","すね.R"}:
                x *= self._deep[sl][:,None]
            if np.abs(x).max()>1e-6:
                out[r.surfaces[k].part.name] = x
        return out

    def fix_skin(self,p,rows):
        """布の下の肌が少しだけ布の外へ出た所。布の形は変えない。腕と脚は別々に決める（片方が戻されても、もう片方は採る）"""
        if not (self.tk=="服").any():
            return p,rows
        for where,bones in (("腕",("上腕","前腕")),("脚",("もも","すね"))):
            zones = {z+"."+sd for sd in "LR" for z in bones}
            def want(q,zones=zones):
                a,b = (self.r.names[i] for i in q["pair"])
                skin = a if a[2]=="体" else b
                return q["relation"]==FIT and skin[2]=="体" and skin[1] in zones
            sums = np.zeros(p.F)
            for q in rows:
                if q["count"] and want(q):
                    sums[q["frame"]] += q["length_mm"]
            hit = np.flatnonzero(sums>8.)
            if not len(hit):
                continue
            gain = self.window(p,hit,.1)
            new = self.try_shape(p,rows,None,lambda f,v:{k:d*gain[f] for k,d in self.tuck(p,f,v,zones).items()},np.flatnonzero(gain>1e-3),want,f"布の下の肌（{where}）","表面","布より内側へ引っ込める",hit,least=.97,slack=8.,calm=True)
            if new is not None:
                p,rows = new
        return p,rows

    def fix_cloth(self,p,rows):
        """手足の肌が布から出ている所。脚と腕に分けて、重なった布をまとめて直す"""
        if not (self.tk=="服").any():
            return p,rows
        self.layers()
        for label,zones in (("脚のまわりの布",{"もも.L","もも.R","すね.L","すね.R"}),("腕のまわりの布",{"上腕.L","上腕.R","前腕.L","前腕.R"})):
            def want(q,zones=zones):
                a,b = (self.r.names[i] for i in q["pair"])
                skin,cloth = (a,b) if a[2]=="体" else (b,a)
                return q["relation"]==FIT and cloth[2]=="服" and skin[2]=="体" and skin[1] in zones
            sums = np.zeros(p.F)
            for q in rows:
                if q["count"] and want(q):
                    sums[q["frame"]] += q["length_mm"]
            hit = np.flatnonzero(sums>8.)
            if not len(hit):
                continue
            gain = self.window(p,hit,.12)
            if "もも.L" in zones:
                gain *= self.away(self.seat,p)      # 座面に載せてある裾は、座面の側で決めた形のまま
            track = self.follow(p)
            def move(f,v,track=track,p=p,zones=zones,gain=gain):
                return {k:d*gain[f] for k,d in self.drape(p,f,v,zones).items()}
            new = self.try_shape(p,rows,None,move,np.flatnonzero(gain>1e-3),want,label,"表面","手足の肌の外へ、重なった布ごと押す",hit,least=.8,slack=4.,calm=True)
            if new is not None:
                p,rows = new
        return p,rows

    # ---- まぶた ----
    def fix_lids(self,p,rows):
        face = self.s.base.face.name
        hit = sorted({x["frame"] for x in rows if x["relation"]==EYE and x["count"]})
        if not hit:
            return p,rows
        q = next(x for x in self.r.surfaces if x.part.name==face)
        k = self.r.surfaces.index(q)
        sides = {}
        for sd in "LR":
            lid = np.unique(self.r.tri[self.tk=="まぶた."+sd])-self.r.offset[k]
            eyes = np.array([n[2]=="目" and n[0].endswith("."+sd) for n in self.r.names])[self.r.group]
            if len(lid) and eyes.any():
                sides[sd] = lid,self.r.tri[eyes]
        track = self.follow(p)
        def move(f,v):
            all_v = track.vertices(f)
            out = np.zeros_like(v)
            for lid,eyes in sides.values():
                e = all_v[np.unique(eyes)]
                mid = e.mean(0)-self.front(p,f)*np.ptp(e,axis=0).max()*.5     # 見えている面の奥を中心にする
                d = v[lid]-mid
                r = np.linalg.norm(d,axis=1)
                d /= r[:,None]
                hit_,_ = Tree(all_v,eyes).ray(np.broadcast_to(mid,d.shape)+0.,d+0.)
                far = _last(Tree(all_v,eyes),mid,d,hit_)
                push = np.where(np.isfinite(far),far+mm_to_m(.12)-r,0)
                need = np.zeros(len(v))
                way = np.zeros_like(v)
                m = (push>0)&(push<mm_to_m(6))
                need[lid[m]],way[lid[m]] = push[m],d[m]
                if m.any():
                    out += self.spread(q,need,way)
            return out
        new = self.try_shape(p,rows,face,move,np.array(hit),lambda q:q["relation"]==EYE,"まぶた","表面","眼球の面の外へ押す",hit,least=.5,shake=2.)
        return new if new is not None else (p,rows)

    def front(self,p,f):
        """顔の正面の向き（世界）"""
        return p.root[f,:3,:3]@p.D[self.s.rig.i["Head"],f][:,0]

    # ---- つぶれた面 ----
    def fix_faces(self,p,rows):
        """動きでつぶれる・伸びる面を、まわりの辺の長さを休止へ近づけて戻す"""
        track = self.follow(p)
        bad = {}
        def look(f):
            v,out = track.vertices(f),[]
            for k,q in enumerate(self.r.surfaces):
                _,a,l = q.measure(v[self.r.offset[k]:self.r.offset[k+1]])
                m = (a<.1)|(l>2.5)
                if m.any():
                    out.append((k,m))
            return out
        for f,found in enumerate(pierce_state.spread(look,range(p.F))):
            for k,m in found:
                bad.setdefault(k,{})[f] = m
        for k,frames in bad.items():
            q = self.r.surfaces[k]
            if q.weights is None:
                continue
            still = self.always(q)|np.isin(self.tz[self.r.owner==k],("頭","髪"))     # まばたき・口で出る物は、表情の作りの問題
            frames = {f:m&~still for f,m in frames.items() if (m&~still).any() and not self.w.protect[f]}
            if not frames:
                continue
            S = self.graph(q)
            e = np.unique(np.sort(q.node[np.concatenate([q.tri[:,[0,1]],q.tri[:,[1,2]],q.tri[:,[2,0]]])],axis=1),axis=0)
            e = e[e[:,0]!=e[:,1]]
            first = np.zeros(len(q.count),int)
            first[q.node[::-1]] = np.arange(len(q.node))[::-1]
            rest = np.linalg.norm(q.part.V[first[e[:,0]]]-q.part.V[first[e[:,1]]],axis=1)*self.s.scale
            one = lambda f:self.relax(q,track.vertices(f)[self.r.offset[k]:self.r.offset[k+1]],frames[f],e,rest,first,S)
            table_ = dict(zip(frames,pierce_state.spread(one,frames)))
            near = sorted(table_)
            def move(f,v):
                """前後のコマの直しを混ぜて、1コマだけの跳びにしない"""
                out = np.zeros_like(v)
                for g in range(-2,3):
                    if f+g in table_:
                        out = np.where(np.abs(table_[f+g]*(1-abs(g)/3))>np.abs(out),table_[f+g]*(1-abs(g)/3),out)
                return out
            wide = sorted({f+g for f in near for g in range(-2,3) if 0<=f+g<p.F})
            new = self.try_shape(p,rows,q.part.name,move,np.array(wide),None,q.part.name,"表面","つぶれた面を、休止の辺の長さへ近づける",near,faces=True)
            if new is not None:
                p,rows = new
        return p,rows

    def always(self,q):
        """休止の姿勢でもつぶれている面は、動きの直しの対象にしない"""
        _,a,l = q.measure(np.asarray(q.part.V)*self.s.scale)
        return (a<.1)|(l>2.5)

    def relax(self,q,v,bad,e,rest,first,S):
        x = v[first].astype(float)
        start = x.copy()
        g = np.zeros(len(x))
        g[q.node[q.tri[bad]]] = 1
        for _ in range(3):
            g = np.maximum(g,.72*(S@g>0)*np.maximum(S@g,.35*(S@g>0)))
        ids = np.flatnonzero((g[e]>0).any(1))
        near,at = np.unique(e[ids].T.ravel(),return_inverse=True)       # 動く辺の点だけで計算する
        a,b = at.reshape(2,-1)
        L,y,h = rest[ids],x[near],g[near,None]
        for _ in range(40):
            d = y[b]-y[a]
            n = np.maximum(np.linalg.norm(d,axis=1),1e-9)
            want = np.clip(n,.45*L,1.9*L)
            c = d*((n-want)/n)[:,None]*.5
            c = np.concatenate([c,-c])
            move = np.stack([np.bincount(at.ravel(),c[:,k],len(near)) for k in range(3)],1)
            count = np.bincount(at.ravel(),np.tile(np.abs(n-want)>1e-9,2),len(near))
            y += move/np.maximum(count,1)[:,None]*h
        x[near] = y
        out = (x-start)[q.node]
        size = np.linalg.norm(out,axis=1)
        return out*np.minimum(1,mm_to_m(12.)/np.maximum(size,1e-9))[:,None]

    # ---- 採用と棄却 ----
    def block(self,label,frames,why,where=None):
        f = sorted(frames)
        for b in self.blocked:
            if b["part"]==label and b["first"]==f[0] and b["last"]==f[-1]:
                b["reasons"] = list(dict.fromkeys(b["reasons"]+[why]))
                return
        self.blocked.append(dict(part=label,first=int(f[0]),last=int(f[-1]),frame=int(f[len(f)//2]),reasons=[why]))

    def weigh(self,p,q,rows,want,label,layer,how,frames,least,slack=0.,shake=SHAKE_MM,part=None):
        """直した案を全コマで測り、採るか戻すかを決める。戻り値 (理由 または None, 新しい行, 記録)"""
        n0,v0 = self.shapes_of(p)
        n1,v1 = self.shapes_of(q)
        new = self.rescan(rows,p,q)
        log = dict(part=label,layer=layer,how=how,first=int(min(frames)),last=int(max(frames)))
        mine = want or (lambda x:False)
        if want is not None:
            x,y = (amount([r for r in u if want(r)],frames) for u in (rows,new))
            log.update(before_mm=round(x),after_mm=round(y))
            if y>least*x:
                return f"交差が {x:.0f}→{y:.0f}mm で、十分に減らない",new,log
        more = grown(*(table([r for r in u if not mine(r)],self.r) for u in (rows,new)))
        more = [g for g in more if not (layer=="揺れ" and g[0][0]==LAYER) and self.shows(g,v0,v1,rows,new,log)]     # 揺れる布の重なりは、下の合計で見る
        if more:
            k,f,mm,deep = max(more,key=lambda g:g[2])
            return f"{pierce.words(k[0],k[1:],())}し、{f}コマで {mm:.0f}mm・深さ {deep:.1f}mm 増える",new,log
        x,y = amount(rows),amount(new)
        if layer=="揺れ":      # 布の下で触れ合う分は数えず、まわりから見える分の合計で決める
            a,b = (sum(u["around_mm"] for u in pierce.visibility(self.follow(z),self.sample(frames)).values()) for z in (p,q))
            log.setdefault("hidden",[]).append(f"全体の交差 {x:.0f}→{y:.0f}mm。外から見える分は1コマ {a:.0f}→{b:.0f}mm")
            if b>1.1*a+SEEN_MORE_MM:
                return log["hidden"][-1],new,log
        elif y>1.01*x+20:
            return f"全体の交差が増える（{x:.0f}→{y:.0f}mm）",new,log
        if q.D is not p.D or q.P is not p.P:
            before,_ = self.w.judge(p)
            now,_ = self.w.judge(q)
            bad = checks.veto(before,now) or restore.snaps(self.w,p,q)
            if bad:
                return restore.reason_of(bad),new,log
        for name in set(n0)|set(n1):
            if n1.get(name,0)>1.05*n0.get(name,0)+slack*p.F:
                return f"{name} のつぶれ・伸びの面が増える（延べ {n0.get(name,0)}→{n1.get(name,0)}）",new,log
        log["faces"] = [sum(n0.values()),sum(n1.values())]
        if part:
            log["part_faces"] = [n0.get(part,0),n1.get(part,0)]
        limit = shake*(24/p.fps)**2
        moved = np.zeros(len(self.r.rest_v),bool)
        for a,b in zip(v0,v1):
            if a is not b:
                moved |= (a!=b).any(1)
        moved = np.flatnonzero(moved)
        for _,s,n in self.w.cuts:
            if n>2 and len(moved):
                part_ = [np.stack([x[moved] for x in v[s:s+n]]) for v in (v0,v1)]
                # 1コマだけ跳んで戻る点（面の検査が故障とする物）を、新しく作らない
                old,now = (audit.spikes(v[:-2],v[1:-1],v[2:]) for v in part_)
                fresh = np.where(old>0,0,now)
                i = np.unravel_index(fresh.argmax(),fresh.shape)
                if fresh[i]>0:
                    k = int(np.searchsorted(self.r.offset,moved[i[1]],side="right")-1)
                    return f"{self.r.surfaces[k].part.name} の点が {s+i[0]+1}コマで跳ぶ（{m_to_mm(fresh[i]):.0f}mm）",new,log
                old,now = (m_to_mm(np.linalg.norm(np.diff(v,n=2,axis=0),axis=2)/2) for v in part_)
                gain = now-maximum_filter1d(old,5,axis=0)
                i = np.unravel_index(gain.argmax(),gain.shape)
                if gain[i]>limit:
                    k = int(np.searchsorted(self.r.offset,moved[i[1]],side="right")-1)
                    if layer=="骨":
                        self.refused = np.zeros(p.F,bool)
                        self.refused[s+1+np.flatnonzero((gain>limit).any(1))] = True
                    return f"{self.r.surfaces[k].part.name} が {s+i[0]+1}コマで急に折れる（{gain[i]:.0f}mm）",new,log
        if q.D is p.D and q.P is p.P:
            grow,f = self.outline(v0,v1)
            log["outline_mm"] = round(grow,1)
            if grow>(BAG_MM if layer in ("重み","揺れ") else OUTLINE_MM):
                return f"外形が {f}コマで {grow:.0f}mm ふくらむ",new,log
        if self.watch:
            why,mark = self.watch(self,p,q)
            if why:
                self.refused = mark
                return why,new,log
        log["moved_mm"] = round(float(m_to_mm(max((np.linalg.norm(b-a,axis=1).max() for a,b in zip(v0,v1) if a is not b),default=0.))),1)
        return None,new,log

    def shows(self,g,v0,v1,rows,new,log):
        """増えた交差が、棄却の理由になるか。布の絡む物は、まわりの12方向から見て悪くなったときだけ理由にし、ほかは記録に残す。
        服と体は、布の下に隠れていた肌が見えた面積、布の重なりは、見える交線の長さで決める"""
        k,f,mm,_ = g
        if k[0] not in (FIT,LAYER):
            return True
        def length(u):
            d = {}
            for q in u:
                if q["count"] and "step" not in q and (q["relation"],)+tuple(sorted(self.zones(q)))==k:
                    d[q["frame"]] = d.get(q["frame"],0)+q["length_mm"]
            return d
        a,b = length(rows),length(new)
        limit,what,measure = (BARE_MM2,"隠れていた肌が見える面積 mm2",self.bare) if k[0]==FIT else (SEEN_MORE_MM,"外から見える交線 mm",self.seen_length)
        most,usual = 0.,None
        if log["layer"]=="揺れ" and k[0]==FIT:       # 揺れる裾は元の動きでも開き閉じする。元の動きの中で見える最大と比べる
            usual = max(measure(v0[i],k) for i in self.sample(range(len(v0))))
        for i in sorted(b,key=lambda i:a.get(i,0)-b[i])[:4]:
            most = max(most,measure(v1[i],k)-max(measure(v0[i],k),usual or 0.))
            if most>limit:
                return True
        log.setdefault("hidden",[]).append(f"{pierce.words(k[0],k[1:],())}し、{f}コマで {mm:.0f}mm 増える（{what} の増加 {most:.0f}。棄却しない）")
        return False

    def covered(self):
        """休止の姿勢で、布のすぐ下に隠れている肌の面"""
        r = self.r
        if not hasattr(self,"_covered"):
            skin = np.flatnonzero(self.tk=="体")
            t = r.rest_v[r.tri[skin]]
            n = unit(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]))
            c = t.mean(1)
            cloth = Tree(r.rest_v,r.tri[self.tk=="服"])
            # 面の巻きが裏の肌もあるので、両側のうち布のある側を見る
            hit = [cloth.ray(c+s*n*mm_to_m(.3),s*n+0.)[0] for s in (1,-1)]
            self._covered = skin[np.minimum(*hit)<mm_to_m(40)*self.unit]
        return self._covered

    def once(self,name,v,key,fn):
        """同じコマの配列に対する見え方は、1度だけ測る"""
        k = name,id(v),key
        if k not in self._seen:
            while len(self._seen)>=48:
                self._seen.pop(next(iter(self._seen)))
            self._seen[k] = v,fn(v,key)
        return self._seen[k][1]

    def bare(self,v,key):
        """休止では布の下にある肌のうち、外から見えている面積（mm2）。key の部位だけ"""
        return self.once("bare",v,key,self._bare)

    def _bare(self,v,key):
        r = self.r
        v = np.asarray(v,float)
        use = self.covered()
        use = use[np.isin(self.tz[use],key[1:])]
        if not len(use):
            return 0.
        t = v[r.tri[use]]
        area = .5*np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)
        for _ in range(3):          # 大きい面は、1点の見え方で全部を数えないように分ける
            big = area>mm_to_m(1)**2*FINE_MM2
            if not big.any():
                break
            q = t[big]
            m = (q+q[:,[1,2,0]])/2
            t = np.concatenate([t[~big],np.stack([q[:,0],m[:,0],m[:,2]],1),np.stack([m[:,0],q[:,1],m[:,1]],1),np.stack([m[:,2],m[:,1],q[:,2]],1),m])
            use = np.concatenate([use[~big]]+[use[big]]*4)
            area = np.concatenate([area[~big]]+[area[big]/4]*4)
        c = t.mean(1)
        see = pierce.exposed(r,v,dict(i=use,p0=c,p1=c),pierce.eyes((v.min(0)+v.max(0))/2),near=BARE_MM)
        return float(area[see].sum()*1e6)

    def seen_length(self,v,key):
        """部位の組 key の、休止に無い布どうしの交差のうち、外から見える長さ（mm）。同じ布のひだどうしは除く"""
        return self.once("seen",v,key,self._seen_length)

    def _seen_length(self,v,key):
        v = np.asarray(v,float)
        h = self.r.cross(v,(key[0],))
        ga,gb = self.r.group[h["i"]],self.r.group[h["j"]]
        m = np.array([tuple(sorted((self.r.names[a][1],self.r.names[b][1])))==key[1:] and self.r.names[a][0]!=self.r.names[b][0] for a,b in zip(ga,gb)],bool)
        if not m.any():
            return 0.
        h = {n:u[m] for n,u in h.items()}
        h = {n:u[~self.r.known(h)] for n,u in h.items()}
        return float(m_to_mm(h["length"][pierce.exposed(self.r,v,h,pierce.eyes((v.min(0)+v.max(0))/2))].sum()))

    def outline(self,v0,v1):
        """高さ2cmごと・水平16方向の、いちばん外の点が外へ動いた量の最大（mm）と、そのコマ"""
        ids = self.on_face
        a = np.arange(16)*np.pi/8
        way = np.stack([np.cos(a),np.sin(a)],1)
        best = 0.,0
        hit = np.array([f for f,(x,y) in enumerate(zip(v0,v1)) if x is not y and np.abs(y-x).max()>1e-6],int)
        for f in self.sample(hit) if len(hit) else ():        # 行列の掛け算は、並べて呼ぶと OpenBLAS が落ちる
            z = v0[f][ids,2]
            row = np.floor((z-z.min())/.02).astype(int)
            touched = np.zeros(row.max()+1,bool)
            touched[row[(v0[f][ids]!=v1[f][ids]).any(1)]] = True
            near = touched[row]                 # 変わった点のある高さだけ
            order = np.flatnonzero(near)
            order = order[np.argsort(row[near],kind="stable")]
            use,start = np.unique(row[order],return_index=True)
            size = []
            for v in (v0,v1):
                far = np.full((row.max()+1,16),-1e9)
                far[use] = np.maximum.reduceat(v[f][ids[order],:2].astype(float)@way.T,start,axis=0)
                size.append(far)
            g = float(m_to_mm((size[1]-size[0]).max()))
            if g>best[0]:
                best = g,int(f)
        return best

    def try_plan(self,p,q,rows,want,label,layer,how,frames,least):
        self.say(f"{label}　{how}")
        why,new,log = self.weigh(p,q,rows,want,label,layer,how,frames,least,slack=4.)
        if why:
            self.block(label,frames,f"{how}：{why}")
            return None
        self.steps.append(log)
        return q,new

    def try_shape(self,p,rows,name,move,frames,want,label,layer,how,hit,least=.8,slack=0.,shake=SHAKE_MM,faces=False,together=False,calm=False):
        """move(コマ, その部品の世界の頂点) → 移動。カットごとに補正キーへまとめ、測り直して決める"""
        self.say(f"{label}　{how}")
        new,mark,worst = self.build(p,name,move,frames,together,calm)
        if self.shapes.mark()==mark:
            return None
        why,out,log = self.weigh(p,new,rows,want,label,layer,how,hit,least,slack,shake,part=name)
        if faces and not why:
            a,b = log["part_faces"]
            log.update(before_faces=a,after_faces=b)
            if b>.9*a:
                why = f"つぶれ・伸びの面が 延べ {a}→{b} で、十分に減らない"
        if why:
            self.shapes.drop(new,mark)
            self.block(label,hit,f"{how}：{why}")
            return None
        log.update(keys=self.shapes.mark()-mark,left_mm=round(worst,3))
        self.steps.append(log)
        return new,out

    def build(self,p,name,move,frames,together=False,calm=False):
        """移動をカットごとの補正キーへまとめた、新しい動き。戻り値 (動き, 戻すときの印, まとめた残りの最大 mm)。
        calm: 点が押される・押されないが1コマで切り替わらないように、前後のコマへなめらかに広げる"""
        track = self.follow(p)
        mark = self.shapes.mark()
        new = copy(p)
        new.w = dict(p.w)
        frames = np.asarray([f for f in frames if not self.w.protect[f]],int)
        worst = 0.
        index = {q.part.name:k for k,q in enumerate(self.r.surfaces)}
        for c,a,n in self.w.cuts:
            ids = frames[(frames>=a)&(frames<a+n)]
            table_ = {}
            def one(f):
                v = track.vertices(f)
                M,_ = track.pose(f)
                if name is None:
                    moves = move(f,v)
                else:
                    k = index[name]
                    moves = {name:move(f,v[self.r.offset[k]:self.r.offset[k+1]])}
                return {part:shaping.to_rest(self.r.surfaces[index[part]],M,d)[0] for part,d in moves.items()}
            for i,moves in enumerate(pierce_state.spread(one,ids)):
                for part,d in moves.items():
                    if part not in table_:
                        table_[part] = np.zeros((len(ids),len(d),3))
                    table_[part][i] = d
            if calm and table_:
                ids,table_ = self.calm(ids,table_,a,n)
            if together and table_:
                worst = max(worst,self.shapes.add_all(new,ids,table_,f"{c}")[1])
                continue
            for part,L in table_.items():
                _,left = self.shapes.add(new,part,ids,L,f"{c}")
                worst = max(worst,left)
        return new,mark,worst

    def calm(self,ids,moves,a,n):
        """コマごとの休止の移動 {部品: (コマ数,V,3)} を、前後2コマへ弱めながら広げ、時間方向にならす。→ (コマ, 移動)"""
        t = np.arange(max(a,ids.min()-3),min(a+n,ids.max()+4))
        t = t[~self.w.protect[t]]
        at = np.searchsorted(t,ids)
        out = {}
        for part,x in moves.items():
            v = np.flatnonzero(np.abs(x).max((0,2))>1e-7)
            full = np.zeros((len(t),x.shape[1],3))
            if len(v):
                y = np.zeros((len(t),len(v),3))
                y[at] = x[:,v]
                best,size = y.copy(),np.linalg.norm(y,axis=2)
                for g in (-2,-1,1,2):
                    k = np.arange(len(t))+g
                    ok = (k>=0)&(k<len(t))
                    k = np.clip(k,0,len(t)-1)
                    ok &= t[k]==t+g
                    z = y[k]*(ok*(1-abs(g)/3))[:,None,None]
                    m = np.linalg.norm(z,axis=2)
                    top = m>size
                    best[top],size[top] = z[top],m[top]
                full[:,v] = gaussian_filter1d(best,.8,axis=0,mode="nearest")*self.away(self.w.protect,self.base)[t][:,None,None]
            out[part] = full
        return t,out

    def run(self):
        p = self.base
        self.steps,self.blocked = [],[]
        self.say("全コマの交差を追跡")
        rows = first = self.scan(p)
        for fn in (self.fix_arms,self.fix_bags,self.fix_swing,self.fix_aside,self.fix_hands,self.fix_skin,self.fix_cloth,self.fix_lids,self.fix_faces):
            p,rows = fn(p,rows)
        return p,first,rows


def _near(tree,v):
    """点ごとの、いちばん近い面までの距離"""
    return np.linalg.norm(tree.near(v)[0]-v,axis=1)


def _last(tree,o,d,first):
    """同じ向きにある層のうち、いちばん外の面までの距離"""
    far = np.where(np.isfinite(first),first,np.nan)
    at = np.where(np.isfinite(first),first,0)
    for _ in range(6):
        t,_ = tree.ray(o+d*(at+1e-6)[:,None],d+0.)
        go = np.isfinite(t)&np.isfinite(far)&(t<.05)
        if not go.any():
            break
        at = np.where(go,at+1e-6+t,at)
        far = np.where(go,at,far)
    return far


def apply(s,p,protect=(),say=lambda m:None,ready=None,watch=None):
    """戻り値 (直した Plan または元の Plan, 記録)。踊り・運搬・会話・日常動作の結果も、そのまま渡せる。
    手を動かしてはいけない区間と座面に載った布は、p.report の記録から読む（pierce_hold）。
    ready に空の一覧を渡すと、(Fixer, 残った交差の行) を入れて返す。続けて接触の補正（untouch）へ渡すと、測り直しが省ける。
    watch は場面ごとの見張り（家具など。pierce_hold.Room）"""
    lost = [b for b in ("Pelvis","UpperChest","Head","UpperArm.L","UpperArm.R","Forearm.L","Forearm.R","Hand.L","Hand.R") if b not in s.rig.i]
    if lost:
        return p,dict(applied=False,state=checks.NONE,reason="必要な骨がない　"+"・".join(lost),steps=[],blocked=[])
    x = Fixer(s,p,protect,say,watch)
    at = pierce_keep.place(x,p,protect,watch)
    have = pierce_keep.load(at,x,p,lambda a,b:grown(*(table(q,x.r) for q in (a,b))))
    if have is None:
        have = x.run()
        pierce_keep.save(at,x,p,*have)
    q,before,after = have
    a,known = pierce.merge(before,x.r,p.fps)
    b,_ = pierce.merge(after,x.r,p.fps)
    pierce.camera(x.follow(q),b)
    info = dict(applied=bool(x.steps),steps=x.steps,blocked=x.blocked,before=a,after=b,known=known,
                length_mm=[round(amount(t)) for t in (before,after)],visible=[pierce.visibility(x.follow(z),x.sample(range(p.F))) for z in ((p,q) if x.steps else (p,))],
                swing=x.swing,not_tested=["面が触れずに中へ入った物","同じ部品・同じ部位の中のしわ","主役以外の人物"])
    if x.steps and q.P is not p.P:
        from .. import film
        q.A = film.anchors(s.rig,q.D,q.P,q.root,s.spec["character"]["body"]["height"],marks=s.marks)
        for k,v in restore.knee_keys(restore.knee_angles(s.rig,q.D)).items():
            if k in q.w and np.abs(np.asarray(q.w[k])-v).max()>1e-6:
                q.w[k] = v
    if x.steps and s.R is not None:
        s._cleared = True
    if ready is not None:
        ready += [x,after]
    return (q if x.steps else p),info
