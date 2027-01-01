# Copyright (c) 2026 Lida
"""MP25。1人の顔・身体・衣装の交差を、部位の組ごとに全コマで追う。

元からある交差（休止の姿勢にもある所）と、動きで新しくできた交差を分ける。
速く動く所は、コマの間を頂点の直線補間で刻み、両端に無くて途中にだけある交差を「すり抜け」として返す。
面が触れずに中へ入った物と、同じ部品の同じ部位どうしのしわは調べない。
"""
import numpy as np
from scipy.spatial import cKDTree
from .. import film
from ..core.coords import m_to_mm,mm_to_m
from ..move import audit
from .pierce_fast import Faces

EYE,FIT,LAYER,LIMB,HAIR = "まぶたと目","服と体","布の重なり","手足と体","髪"
RELATIONS = (LIMB,FIT,LAYER,EYE,HAIR)
REST_MM = 15.       # 休止の交差から、休止の面の上でこの距離までは「元からある」とみなす【仮】
STEP_MM = 10.       # コマの間を刻む幅。指の太さ（約12mm）より狭くする
STEPS = 16          # 1コマの刻みの上限
LEFT = {"L":"左","R":"右"}

ZONES = dict(Head="頭",Neck="首",Spine="胴",Chest="胴",UpperChest="胴",Shoulder="胴",Axilla="胴",Pelvis="腰",UpperArm="上腕",Forearm="前腕",
             ElbowBend="前腕",Hand="手",UpperLeg="もも",KneeBend="すね",LowerLeg="すね",Foot="足",Toes="足")
SIDED = {"上腕","前腕","手","もも","すね","足"}
NEXT = {frozenset(p) for p in (("頭","首"),("首","胴"),("胴","腰"),("胴","上腕"),("上腕","前腕"),("前腕","手"),("腰","もも"),("もも","すね"),("すね","足"),
                               ("腰","裾"),("裾","もも"),("裾","すね"),("裾","足"),("裾","胴"),("髪","頭"),("髪","首"),("髪","胴"),("もも","もも"),("足","足"))}


def zone_table(rig):
    """骨ごとの部位。名前の分からない骨は親から決め、頭の先の揺れる骨は髪、腰の先は裾にする"""
    out = []
    for i,name in enumerate(rig.names):
        base,_,sd = name.partition(".")
        z = ZONES.get(base)
        if z is None and base[:-1] in ("Index","Middle","Ring","Little","Thumb"):
            z = "手"
        if z is None and base.rstrip("0123456789").endswith("Twist"):
            z = ZONES.get(base.rstrip("0123456789")[:-5])
        if z is None:
            up = out[rig.p[i]] if rig.p[i]>=0 else "腰"
            swing = "hair" in name.lower() or name.startswith("Side.") or "tail" in name.lower()
            out.append("髪" if up in ("頭","髪") and (swing or up=="髪") else "裾" if up in ("腰","裾") and rig.p[i]>=0 and name!="Pelvis" else up)
            continue
        out.append(z+"."+sd if z in SIDED and sd in LEFT else z)
    return out


def near(a,b):
    """隣り合う部位。前後・左右の続きなので、触れ合うのが普通"""
    x,y = a.partition(".")[0],b.partition(".")[0]
    if a==b:
        return True
    if frozenset((x,y)) not in NEXT:
        return False
    return "." not in a or "." not in b or a[-1]==b[-1] or x==y or {x,y}=={"もも","もも"}


def show(zone):
    z,_,sd = zone.partition(".")
    return LEFT[sd]+z if sd else z


def largest(m):
    """0以上の疎行列の、行ごとの最大の列。m.argmax(1) と同じ答え（同じ値なら番号の若い方）を、行を1つずつ回さずに出す"""
    m = m.tocsr()
    m.sum_duplicates()
    out = np.zeros(m.shape[0],int)
    full = np.flatnonzero(np.diff(m.indptr))
    if len(full):
        size = np.diff(m.indptr)[full]
        top = np.maximum.reduceat(m.data,m.indptr[full])
        hit = np.flatnonzero(m.data==np.repeat(top,size))
        row = np.repeat(np.arange(len(full)),size)[hit]
        first = np.flatnonzero(np.r_[True,np.diff(row)>0])
        out[full] = np.where(top>0,m.indices[hit[first]],0)
    return out


class Regions:
    """1つの素体の、面 → 部品×部位。何人いても同じ素体なら共有する"""
    def __init__(self,stage):
        base,self.rig,self.scale = stage.base,stage.rig,stage.scale
        skip = set(getattr(base,"helpers",()))
        self.surfaces = [q for q in (audit.Surface(p,self.rig,self.scale) for p in base.parts.values() if len(p.T) and p.name not in skip) if len(q.tri)]
        self.offset = np.cumsum([0]+[len(q.part.V) for q in self.surfaces])
        zone = np.array(zone_table(self.rig))
        info = base.info
        skins = {base.face.name,info.get("hip_skin")}|{p.name for p in base.parts.values() if p.name.startswith("Ear.") or any(getattr(m,"kind","")=="skin_plain" for m in p.mats)}
        self.names,self.index = [],{}      # 領域 (部品, 部位, 種類)
        tri,group,weld = [],[],[]
        for k,q in enumerate(self.surfaces):
            part,T = q.part,q.tri
            kinds = np.array([getattr(m,"kind","skin") for m in part.mats])[part.mat[q.faces]]
            if q.weights is None:
                z = np.full(len(T),"頭" if part.name.startswith("L") else "腰",object)
            else:
                w = largest(sum(q.weights[T[:,c]] for c in range(3)))
                z = zone[w].astype(object)
            kind = np.full(len(T),"体" if part.name in skins else "服",object)
            if part.name not in skins:
                head = np.isin(z,("頭","髪"))
                kind[head] = "髪"
                z[head&(z=="頭")] = "髪"        # 髪と頭の飾り。手が触れるのは演技として普通にある
            kind[np.isin(kinds,("iris","sclera","cornea"))] = "目"
            eye = np.isin(kinds,("iris","sclera","cornea"))
            z[eye|np.isin(kinds,("glint","lash","line","brow","socket","oral","teeth","tongue","lid_shade"))] = "頭"
            kind[np.isin(kinds,("glint","lash","line","brow","socket","oral","teeth","tongue","lid_shade"))] = "他"
            if part.name==base.face.name:
                for sd,label in (("Left","まぶた.L"),("Right","まぶた.R")):
                    key = part.keys.get("eyeBlink"+sd)
                    if key is not None:
                        kind[(kind=="体")&(np.linalg.norm(key[T],axis=2).max(1)>mm_to_m(.3))] = label
            ids = np.empty(len(T),int)
            for name in sorted(set(zip(z,kind))):
                m = (z==name[0])&(kind==name[1])
                ids[m] = self.index.setdefault((part.name,)+name,len(self.names))
                if ids[m][0]==len(self.names):
                    self.names.append((part.name,)+name)
            tri.append(T+self.offset[k])
            group.append(ids)
            own = part.weld if part.weld is not None else np.arange(len(part.V))
            weld.append(np.asarray(own)+self.offset[k])
        self.tri,self.group,self.weld = np.concatenate(tri),np.concatenate(group),np.concatenate(weld)
        self.owner = np.concatenate([np.full(len(q.tri),k) for k,q in enumerate(self.surfaces)])
        self.local = np.concatenate([q.faces for q in self.surfaces])     # 部品の元の面番号
        n = len(self.names)
        self.relation = np.full((n,n),"",object)
        for a in range(n):
            for b in range(a,n):
                self.relation[a,b] = self.relation[b,a] = relate(self.names[a],self.names[b])
        self.rest_v = np.concatenate([np.asarray(q.part.V,float)*self.scale for q in self.surfaces])
        self.center = self.rest_v[self.tri].mean(1)
        self._faces = {}
        self._rest = {}

    def faces(self,relations=RELATIONS,only=None):
        """only: この領域の集まりが関わる組だけを調べる"""
        key = tuple(relations),only
        if key not in self._faces:
            allow = np.isin(self.relation,key[0])
            if only is not None:
                m = np.isin(np.arange(len(self.names)),list(only))
                allow &= m[:,None]|m
                for k in [k for k in self._faces if k[1] is not None][:-6]:     # 使い終えた表をためない
                    del self._faces[k]
            use = np.flatnonzero(allow.any(1)[self.group])
            if not len(use):
                return None,None
            f = Faces(self.tri[use],self.group[use],allow,self.weld)
            self._faces[key] = f,use
        return self._faces[key]

    def cross(self,v,relations=RELATIONS,only=None):
        f,use = self.faces(relations,only)
        if f is None:
            return None
        h = f.run(v)
        h["i"],h["j"] = use[h["i"]],use[h["j"]]
        return h

    def cross_many(self,path,jobs,relations=RELATIONS,only=None,live=None):
        """cross を何コマもまとめて。jobs は (コマ a, コマ b, 刻み n)。→ job ごとの [交差]。調べる面が無ければ None。
        live（全部の面ごとの真偽）を渡すと、その面が関わる組だけ"""
        f,use = self.faces(relations,only)
        if f is None:
            return None
        out = f.many(path,jobs) if live is None else f.among(path,jobs,live[use])
        for q in out:
            for h in q:
                h["i"],h["j"] = use[h["i"]],use[h["j"]]
        return out

    def moving(self):
        """手足と体の交差に関わる面の頂点。コマの間を刻む細かさを決める"""
        if not hasattr(self,"_moving"):
            allow = self.relation==LIMB
            self._moving = np.unique(self.tri[(allow.any(0)|allow.any(1))[self.group]])
        return self._moving

    def place(self,h):
        """交差1組を、休止の面の上の位置（6次元）と部品の番号で表す"""
        return np.c_[self.center[h["i"]],self.center[h["j"]],10.*self.owner[h["i"]],10.*self.owner[h["j"]]]

    def known(self,h):
        """休止の姿勢にもある交差か。面の組ごとの答えを覚えておく"""
        n = len(h["i"])
        if not n:
            return np.zeros(0,bool)
        code = h["i"].astype(np.int64)*len(self.tri)+h["j"]
        if not hasattr(self,"_code"):
            r = self.cross(self.rest_v)
            self._tree = cKDTree(self.place(r)) if len(r["i"]) else None
            self._code,self._old = np.zeros(0,np.int64),np.zeros(0,bool)
        at = np.searchsorted(self._code,code)
        have = at<len(self._code)
        have[have] = self._code[at[have]]==code[have]
        out = np.zeros(n,bool)
        out[have] = self._old[at[have]]
        ask = np.flatnonzero(~have)
        if len(ask) and self._tree is not None:
            x = self._tree.query(self.place({k:h[k][ask] for k in ("i","j")}),distance_upper_bound=mm_to_m(REST_MM))[0]
            out[ask] = np.isfinite(x)
        if len(ask):
            c,k = np.unique(np.r_[self._code,code[ask]],return_index=True)
            self._old = np.r_[self._old,out[ask]][k]
            self._code = c
        return out


SEEN_MM = 2.        # 光線がこの距離まで届けば、その点は見えている


def eyes(center,far=4.,n=12,pitch=12.):
    """人物を囲む n 方向の目の位置"""
    a = np.arange(n)*2*np.pi/n
    c = np.cos(np.radians(pitch))
    return center+far*np.stack([c*np.cos(a),c*np.sin(a),np.full(n,np.sin(np.radians(pitch)))],1)


def exposed(regions,v,h,views,tree=None,near=SEEN_MM):
    """交差ごとに、どれかの目 views (n,3) から線の真ん中が見えるか。near は、手前の面からこの奥行き mm までを見えると数える"""
    from ..core.geom import Tree
    out = np.zeros(len(h["i"]),bool)
    if not len(out):
        return out
    tree = tree or Tree(v,regions.tri)
    mid = (h["p0"]+h["p1"])/2
    for e in np.atleast_2d(views):
        ids = np.flatnonzero(~out)
        if not len(ids):
            break
        d = mid[ids]-e
        n = np.linalg.norm(d,axis=1)
        t,_ = tree.ray(np.broadcast_to(e,d.shape)+0.,d/n[:,None]+0.)
        out[ids] = t>=n-mm_to_m(near)
    return out


def visibility(track,frames):
    """残る交差のうち、画面で見える物と見えない物。frames の平均で、関係ごとに
    {関係: 全部 mm, 本番カメラから見える mm, まわり12方向のどこかから見える mm}"""
    from ..core.geom import Tree
    r,p = track.r,track.p
    out = {k:np.zeros(3) for k in RELATIONS}
    frames = [int(f) for f in frames]
    path = {f:track.vertices(f) for f in frames}
    hits = (track.store.cross if track.store is not None else r.cross_many)(path,[(f,f,0) for f in frames])
    if hits is None:
        return {}
    for f,(h,) in zip(frames,hits):
        v = path[f]
        new = ~r.known(h)
        h = {k:a[new] for k,a in h.items()}
        tree = Tree(v,r.tri)
        rel = r.relation[r.group[h["i"]],r.group[h["j"]]]
        mm = m_to_mm(h["length"])
        cam = np.zeros(len(mm),bool)
        for shot,(a,n) in enumerate(track.cuts):
            if a<=f<a+n and p.cams:
                eye = np.linalg.inv(np.asarray(p.cams[shot].view[f-a],float))[:3,3]
                cam = exposed(r,v,h,eye,tree)
        around = cam|exposed(r,v,h,eyes((v.min(0)+v.max(0))/2),tree)
        for k in RELATIONS:
            m = rel==k
            out[k] += [mm[m].sum(),mm[m&cam].sum(),mm[m&around].sum()]
    n = max(1,len(frames))
    return {k:dict(all_mm=round(float(a[0]/n),1),camera_mm=round(float(a[1]/n),1),around_mm=round(float(a[2]/n),1)) for k,a in out.items() if a[0]}


def camera(track,events):
    """残った交差の1件ごとに、本番カメラから見える長さ（1コマの最大 mm）と、見えるコマの数を書く"""
    r,p = track.r,track.p
    use = [e for e in events if e["relation"] in (LIMB,EYE) and not e["between"]]
    found = {id(e):{} for e in use}
    for shot,(a,n) in enumerate(track.cuts):
        for f in range(a,a+n) if p.cams else ():
            now = [e for e in use if e["first"]<=f<=e["last"]]
            if not now:
                continue
            v = track.vertices(f)
            h = (track.store.cross if track.store is not None else r.cross_many)({f:v},[(f,f,0)],(LIMB,EYE))[0][0]
            new = ~r.known(h)
            h = {k:x[new] for k,x in h.items()}
            see = exposed(r,v,h,np.linalg.inv(np.asarray(p.cams[shot].view[f-a],float))[:3,3])
            zones = [tuple(sorted((r.names[i][1],r.names[j][1]))) for i,j in zip(r.group[h["i"]],r.group[h["j"]])]
            for e in now:
                m = see&np.array([z==tuple(sorted(e["zones"])) for z in zones],bool)
                found[id(e)][f] = float(m_to_mm(h["length"][m].sum()))
    for e in use:
        q = found[id(e)]
        e.update(camera_mm=round(max(q.values(),default=0.),1),camera_frames=sum(x>1 for x in q.values()))
    return events


def relate(a,b):
    """領域の組の関係。調べない組は空"""
    (pa,za,ka),(pb,zb,kb) = a,b
    kinds = {ka,kb}
    if "他" in kinds:
        return ""
    if "目" in kinds:
        other = kb if ka=="目" else ka
        return EYE if other.startswith("まぶた") and pair_side(a,b) else ""
    if {za,zb}<={"頭","髪"}:
        return ""
    if near(za,zb):
        if pa==pb:
            return ""
        if "髪" in kinds or "髪" in (za,zb):
            return "" if "頭" in (za,zb) else HAIR
        if ka.startswith(("体","まぶた")) and kb.startswith(("体","まぶた")):
            return ""
        return FIT if "体" in kinds else LAYER
    if "髪" in kinds:
        return HAIR
    return LIMB


def pair_side(a,b):
    """左の目と左のまぶただけを組にする"""
    eye,lid = (a,b) if a[2]=="目" else (b,a)
    return lid[2][-1]==eye[0][-1] or not eye[0].endswith((".L",".R"))


def farthest(a,b):
    """いちばん動いた点の距離。点ごとに平方根を取らず、最後に1度だけ取る（値は norm の最大と同じ）"""
    d = b-a
    d *= d
    return np.sqrt(np.add.reduce(d,axis=1).max())


CHUNK = 32          # まとめて調べるコマ数。頂点を一度に持つ量の上限


class Kept:
    """同じ動きを続けて調べる検査どうしで、コマごとの全身の頂点を使い回す置き場。regions.kept に置いている間だけ働く。
    足りないコマはまとめて並列に計算する。置く量は空きメモリーで決め、超えたら使っていない物から捨てる。値は1コマずつ計算したときと同じ"""
    MOST = 6<<30

    def __init__(self,most=None):
        from ..core.compute import ram
        free = ram()
        self.most = most if most is not None else 1<<28 if free is None else min(self.MOST,free//4)
        self.box,self.size = {},0

    def get(self,track,f):
        key = id(track.p),int(f)
        v = self.box.pop(key,(None,None))[1]
        if v is None:
            v = track.solve(f)
            v.flags.writeable = False       # 検査どうしで同じ配列を読む
            self.size += v.nbytes
        self.box[key] = track.p,v           # 動きも持っておく（番号 id が別の動きに使い回されない）
        while self.size>self.most and len(self.box)>1:
            self.size -= self.box.pop(next(iter(self.box)))[1].nbytes
        return v

    def ahead(self,track,frames):
        """これから使うコマを、並列で先に計算しておく"""
        from .pierce_state import spread
        need = [f for f in dict.fromkeys(int(f) for f in frames) if (id(track.p),f) not in self.box]
        if len(need)<2 or track.source is not None or track.parts is not None:
            return
        for f,v in zip(need,spread(track.solve,need)):
            v.flags.writeable = False
            self.box[id(track.p),f] = track.p,v
            self.size += v.nbytes
        while self.size>self.most and len(self.box)>len(need):
            self.size -= self.box.pop(next(iter(self.box)))[1].nbytes


class Track:
    """1人・1つの動きの追跡。vertices(f) は書き出しと同じ4本の重みの、世界の頂点（m）。
    source(コマ) を渡すと、計算済みの頂点をそこから受け取る。parts（部品の番号の集まり）を渡すと、ほかの部品の頂点は 0 のまま返す"""
    def __init__(self,stage,plan,regions=None,source=None,parts=None,store=None):
        self.parts = parts
        self.store = store          # 交差の結果を覚えておく所（pierce_state.State）
        self.s,self.p = stage,plan
        self.r = regions or Regions(stage)
        self.source = source
        self.driven = {k:np.broadcast_to(np.ravel(a),(plan.F,)) for k,a in stage.base.drive(plan.D).items()}
        self.cuts = film.shot_frames(plan.shots,plan.fps)
        self.memo = {}

    def pose(self,f):
        shot = next(q for q,(a,n) in zip(self.p.shots,self.cuts) if a<=f<a+n)
        return audit.frame_data(self.s,self.p,shot,f,self.driven)

    def vertices(self,f):
        if self.source is not None:
            return self.source(f)
        kept = getattr(self.r,"kept",None)
        if kept is not None and self.parts is None:
            return kept.get(self,f)
        if f not in self.memo:
            if len(self.memo)>3:
                self.memo.pop(next(iter(self.memo)))
            self.memo[f] = self.solve(f)
        return self.memo[f]

    def solve(self,f):
        M,w = self.pose(f)
        return np.concatenate([q.vertices(M,w) if self.parts is None or k in self.parts else np.zeros((len(q.part.V),3)) for k,q in enumerate(self.r.surfaces)])

    def ahead(self,frames):
        """これから使うコマを先に計算しておく。置き場が無いときは何もしない"""
        kept = getattr(self.r,"kept",None)
        if kept is not None:
            kept.ahead(self,frames)

    def rows(self,h,f,step=None,seen=()):
        """1回の交差 → 部位の組ごとの行。seen の組は調べない"""
        r = self.r
        if h is None or not len(h["i"]):
            return []
        if seen:
            a,b = r.group[h["i"]],r.group[h["j"]]
            m = ~np.isin(np.minimum(a,b)*len(r.names)+np.maximum(a,b),[x*len(r.names)+y for x,y in seen])
            if not m.any():
                return []
            h = {k:v[m] for k,v in h.items()}
        old = r.known(h)
        a,b = r.group[h["i"]],r.group[h["j"]]
        lo,hi = np.minimum(a,b),np.maximum(a,b)
        code = lo*len(r.names)+hi
        out = []
        for c in np.unique(code):
            m = np.flatnonzero(code==c)
            new = m[~old[m]]
            g = int(c//len(r.names)),int(c%len(r.names))
            row = dict(frame=int(f),pair=g,relation=r.relation[g],known=int(len(m)-len(new)),count=int(len(new)),
                       length_mm=float(m_to_mm(h["length"][new].sum())),depth_mm=0.)
            if len(new):
                k = new[int(np.argmax(h["depth"][new]))]
                row.update(depth_mm=float(m_to_mm(h["depth"][k])),at=((h["p0"][k]+h["p1"][k])/2).tolist(),faces=[int(h["i"][k]),int(h["j"][k])])
            if step is not None:
                row["step"] = step
            out.append(row)
        return out

    def steps(self,a,b):
        """a から b までに、いちばん動く頂点が STEP_MM ごとになる刻みの数"""
        m = self.r.moving()
        if not len(m):
            return 0
        gap = m_to_mm(farthest(a.take(m,axis=0),b.take(m,axis=0)))
        n = min(STEPS,int(np.ceil(gap/STEP_MM)))
        return n if n>1 else 0

    def scan(self,relations=RELATIONS,frames=None,between=True,progress=None,only=None):
        """→ [行]。step のある行は、両端のコマに無く、間にだけ出た交差"""
        ids = list(range(self.p.F)) if frames is None else sorted(set(int(f) for f in frames))
        have = set(ids)
        starts = {a for a,_ in self.cuts}
        gaps = [f for f in ids if f-1 in have and f not in starts] if between and LIMB in relations else []
        return self.check(ids,gaps,relations,only,{},progress)

    def check(self,ids,gaps,relations=RELATIONS,only=None,old={},progress=None):
        """静止の ids のコマと、gaps の f−1→f の間を調べる。old は、ids に無いコマで既に分かっている {コマ: 交差のある組の集まり}"""
        self.relations = tuple(relations)
        from .pierce_state import spread
        self.r.moving()                     # 並べる前に、使い回す表を作っておく
        r,out,seen = self.r,[],dict(old)
        ids,gaps = set(ids),set(gaps)
        order = sorted(ids|gaps)
        for c in range(0,len(order),CHUNK):
            use = order[c:c+CHUNK]
            need = sorted(set(use)|{f-1 for f in use if f in gaps})
            self.ahead(need)
            path = {f:self.vertices(f) for f in need}
            still = [f for f in use if f in ids]
            jobs = spread(lambda f:(f-1,f,self.steps(path[f-1],path[f])),[f for f in use if f in gaps])
            jobs = [j for j in jobs if j[2]]
            find = self.store.cross if self.store is not None else r.cross_many
            now = find(path,[(f,f,0) for f in still],self.relations,only)
            mid = find(path,jobs,(LIMB,),only) if jobs else None
            now = {f:self.rows(h[0],f) for f,h in zip(still,now or [[None]]*len(still))}
            mid = {j[1]:(j[2],h) for j,h in zip(jobs,mid or [])}
            for f in use:
                if f in now:
                    seen[f] = {q["pair"] for q in now[f] if q["count"]}
                if f in mid:
                    n,hits = mid[f]
                    done = seen.get(f-1,set())|seen.get(f,set())
                    for k,h in enumerate(hits,1):
                        for q in self.rows(h,f-1,k/n,done):
                            if q["count"]:
                                done.add(q["pair"])
                                out.append(q)
                out += now.get(f,[])
                if progress:
                    progress(f)
        return out


def merge(rows,regions,fps):
    """部位の組と続くコマごとに1件へまとめる。元からある交差だけの組は known に数だけ残す"""
    groups,known = {},{}
    for q in rows:
        a,b = (regions.names[i] for i in q["pair"])
        key = q["relation"],"step" in q,tuple(sorted((a[1],b[1])))
        if q["known"] and "step" not in q:
            known.setdefault((q["relation"],)+key[2],set()).add(q["frame"])
        if q["count"]:
            groups.setdefault(key,{}).setdefault(q["frame"],[]).append(q)
    events = []
    for (relation,between,zones),table in groups.items():
        ids = sorted(table)
        cut = [0]+[i for i in range(1,len(ids)) if ids[i]-ids[i-1]>max(1,round(.05*fps))]+[len(ids)]
        for x,y in zip(cut,cut[1:]):
            span = ids[x:y]
            flat = [q for f in span for q in table[f]]
            total = {f:sum(q["length_mm"] for q in table[f]) for f in span}
            w = max(flat,key=lambda q:(round(q["depth_mm"],2),q["length_mm"]))
            f = max(span,key=lambda f:(total[f],-f)) if not between else w["frame"]
            parts = sorted({regions.names[i][0] for q in flat for i in q["pair"]})
            events.append(dict(relation=relation,between=between,zones=list(zones),first=span[0],last=span[-1],frames=len(span),frame=f,
                               deepest=w["frame"],depth_mm=round(w["depth_mm"],2),length_mm=round(total[f],1),count=sum(q["count"] for q in table[f]),
                               at=w["at"],faces=[dict(part=regions.names[regions.group[i]][0],zone=regions.names[regions.group[i]][1],face=int(regions.local[i])) for i in w["faces"]],
                               parts=parts,text=words(relation,zones,parts,between),**({"step":w["step"]} if between else {})))
    events.sort(key=lambda e:(RELATIONS.index(e["relation"]),-e["length_mm"]))
    return events,[dict(relation=k[0],zones=list(k[1:]),frames=len(v)) for k,v in known.items()]


def words(relation,zones,parts,between=False):
    a,b = (show(z) for z in zones)
    where = f"{a}と{b}" if a!=b else a
    return where+("（"+relation+"）" if relation not in (LIMB,) else "")+("をコマの間ですり抜ける" if between else "が交差")
