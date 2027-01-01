"""髪・衣装の最終姿勢。連続判定は IPC の点対線分、補正は付け根まわりの回転。"""
import json
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.sparse import csr_matrix
from ..core.geom import ROOT
from ..core.coords import mm_to_m, m_to_mm
from ..geo import backend
from .shape import of
from .tools import exp, mv

KINDS = {"hair","skirt","cloth","cape","sleeve","ribbon"}


def config(base):
    """当たりの設定。専用の contact_chains.json → 無ければ、取り込んだ人物（揺れる列の登録なし）は骨と形から作る。どちらも無ければ None"""
    path = ROOT/"assets/base"/base.info["name"]/"contact_chains.json"
    if path.is_file():
        return json.loads(path.read_text("utf8"))
    if base.chains:
        return None
    if getattr(base,"_contact_setup",None) is None:
        from ..core import worn
        base._contact_setup = worn.setup(base) or {}
    return base._contact_setup or None


def bindings(base):
    """生成した鎖と、取り込み済みの補正専用の鎖をまとめる。"""
    rig = base.rig
    if any(not isinstance(c, dict) or not isinstance(c.get("kind", "cloth"), str) for c in base.chains):
        raise ValueError("接触補正の骨の列と種類を確認してください")
    rows = [c for c in base.chains if c.get("kind") in KINDS]
    cfg = config(base)
    layers,cloth,sleeves = [],[],[]
    clearance = 0.
    if cfg:
        rows += cfg["chains"]
        layers = cfg.get("waist_layers",[])
        cloth = cfg.get("cloth_layers",[])
        sleeves = cfg.get("sleeve_layers",[])
        clearance = cfg.get("waist_clearance_mm",0.)
        if (not isinstance(cloth,list) or not all(isinstance(n,str) and n in base.parts
                and base.parts[n] is not base.face for n in cloth) or len(set(cloth))!=len(cloth)):
            raise ValueError("cloth_layers に布の部品名を重複なく指定してください")
        if not isinstance(layers,list) or not all(isinstance(n,str) and n in base.parts and n != base.face.name for n in layers):
            raise ValueError("腰帯に追従する部品を確認してください")
        if (not isinstance(sleeves,list) or not all(isinstance(n,str) and n in base.parts
                and n!=base.face.name for n in sleeves) or len(sleeves)!=len(set(sleeves))
                or sleeves and (not cloth and not cfg.get("inferred") or set(sleeves).intersection(layers+cloth))):
            raise ValueError("sleeve_layers には裾と上着以外の袖を指定してください")
        if (type(clearance) not in (int,float) or not 0<=clearance<=15 or
                clearance and (not layers or not cloth or set(layers).intersection(cloth))):
            raise ValueError("waist_clearance_mm は別々の上着と裾を指定し、0〜15mmで設定します")
    from .chains import indices
    indices(rig, rows, contact_kinds=KINDS)
    if not rows:
        raise ValueError("physics.ipc の対象がありません。素体の contact_chains.json に髪・布の骨を指定してください")
    return rows,layers,cloth,clearance,sleeves


def prepare_lining(base,scale):
    """描画器に三角形を登録する前に、対応の取れる二重の布だけをそろえる。"""
    cfg = config(base) or {}
    if cfg.get("match_lining") is True:
        from .layers import match_lining
        names = bindings(base)[2]
        if len(names)!=2:
            raise ValueError("match_lining には表地と裏地の順に2部品を指定してください")
        match_lining(base,names,scale)


def capsules(base):
    """体幹、腕、脚。裾が太ももの太さに混ざらないよう肌の重みから測る。"""
    rig = base.rig
    shape = of(rig)
    for name,a,b,r in shape.trunk:
        if name in ("Chest","UpperChest","Spine"):
            yield name,a,b,r,"upper"
    skin = base.face
    for side in ("L","R"):
        for first,last,group in (("UpperLeg","LowerLeg","leg"),("LowerLeg","Foot","leg"),
                                 ("UpperArm","Forearm","arm"),("Forearm","Hand","arm"),
                                 ("Shoulder","UpperArm","upper")):
            name = first+"."+side
            a,b = rig.H[[rig.i[name],rig.i[last+"."+side]]]
            axis = b-a
            if axis@axis < 1e-12:
                continue
            if first=="Shoulder":
                yield name,a,b,1.23*shape.limb["UpperArm"],group
                continue
            r = shape.limb[first]
            upper_radius = 0.
            if name in skin.W:
                u = skin.V[skin.W[name]>.4]-a
                t = (u@axis)/(axis@axis)
                radii = np.linalg.norm(u-t[:,None]*axis,axis=1)
                mid = radii[(t>.12)&(t<.88)]
                if len(mid)>12:
                    r = float(np.percentile(mid,85))
                if first=="UpperLeg":
                    # 裾の当たる付け根はひざ近くより太い。
                    upper = radii[(t>=0)&(t<.4)]
                    if len(upper)>12:
                        upper_radius = float(np.percentile(upper,98))
            # 腕は袖の外側まで、脚は靴の縁も考慮する。
            if group=="arm":
                r = max(r,shape.limb[first])
                if first=="UpperArm":
                    for part in base.parts.values():
                        if name not in part.W or part is skin:
                            continue
                        # ひじの骨に付く布も上腕に数える。抜くと、曲げたひじのふくらみを約1cm細く見て、髪が入る。
                        mass = np.ravel(part.W[name])+np.ravel(part.W.get("ElbowBend."+side,0.))
                        u = part.V[mass>.6]-a
                        t = u@axis/(axis@axis)
                        shell = np.linalg.norm(u-t[:,None]*axis,axis=1)[(t>.1)&(t<=1.)]
                        if len(shell)>24:
                            # 広い袖の外側。80%の点で測ると、腕と背中の間に垂れた髪が袖へ約2cm入る。
                            # いちばん外の点まで広げると、走りの毛先の急変が約1.4倍になる。
                            r = max(r,min(np.percentile(shell,99.5),shape.limb[first]*3.))
            yield name,a,b,r,group
            if upper_radius>r:
                yield name,a,a+.40*axis,upper_radius,group


def samples(base,rows,live):
    """付け根近くの固定点を除く。空間的に離れた標本を順に取る。"""
    rig = base.rig
    owner = {n:i for i,c in enumerate(rows) for n in c["bones"]}
    points,weights,groups = [],[],[]
    for part in base.parts.values():
        if not owner.keys() & part.W.keys() or not any(m.visible for m in part.mats):
            continue
        keys = list(part.W)
        w = np.stack([part.W[n] for n in keys],axis=1)
        ids = np.array([owner.get(n,-1) for n in keys])[w.argmax(1)]
        for i in np.unique(ids[ids>=0]):
            use = np.flatnonzero(ids==i)
            v = part.V[use]
            mass = w[use][:,[owner.get(n)==i for n in keys]].sum(1)
            # 裾の境目は複数の列に重みが分かれる。髪は頭に固定された根元を除く。
            threshold = .38 if rows[i]["kind"]=="skirt" else .60
            good = (mass>threshold)&(np.linalg.norm(v-rig.H[rig.i[rows[i]["bones"][0]]],axis=1)>.022)
            if not good.any():
                continue
            points.append(v[good])
            weights.append(csr_matrix(w[use[good]]) @ csr_matrix(
                (np.ones(len(keys)),(np.arange(len(keys)),[rig.i[n] for n in keys])),
                shape=(len(keys),len(rig.names))))
            groups.extend([i]*int(good.sum()))
    if not points:
        raise ValueError("指定の骨に追従する髪・布の頂点がありません")
    from scipy.sparse import vstack
    v,group = np.vstack(points),np.array(groups)
    chosen = []
    for i in np.unique(group):
        ids = np.flatnonzero(group==i)
        x = v[ids]
        # 長い毛束は肩との接触を取りこぼしやすい。
        budget = 64 if rows[i]["kind"]=="hair" and np.ptp(x,axis=0).max()>.2 else 32
        n = min(len(x),budget if live else 128)
        if len(x)==n:
            chosen.extend(ids)
            continue
        distance = np.full(len(x),np.inf)
        j = np.linalg.norm(x-x.mean(0),axis=1).argmax()
        for _ in range(n):
            chosen.append(ids[j])
            d = x-x[j]
            distance = np.minimum(distance,np.einsum("ij,ij->i",d,d))
            j = distance.argmax()
            if distance[j]<1e-10:
                break
    w = vstack(weights,format="csr")[chosen].tocoo()
    v = v[chosen]
    # 1回の疎行列積で全標本をスキニングする。
    block = np.column_stack((v[w.row]-rig.H[w.col],np.ones(len(w.data))))*w.data[:,None]
    A = csr_matrix((block.ravel(),(np.repeat(w.row,4),(4*w.col[:,None]+np.arange(4)).ravel())),
                   shape=(len(v),4*len(rig.names)))
    return v,group[chosen],A


def dot(a,b):
    return np.einsum("ij,ij->i",a,b)


def separation(x,a,b,*,normal=True):
    e = b-a
    u = x-a
    t = np.clip(dot(u,e)/np.maximum(dot(e,e),1e-20),0,1)
    n = u-t[:,None]*e
    length = np.sqrt(dot(n,n))
    if not normal:
        return length
    return length,n/np.maximum(length,1e-12)[:,None]


def limit(w,bound):
    return w*np.minimum(1.,bound/np.maximum(np.sqrt(dot(w,w)),1e-12))[:,None]


class Waist:
    """脚を前へ深く曲げたとき、骨盤への固定が強い布を外へ逃がす。"""
    def __init__(self,base,rows,layers,names,radii,scale,gap):
        self.tests = []
        self.weights = {}
        rig = base.rig
        self.pelvis = rig.i["Pelvis"]
        skirt = {n for c in rows if c["kind"]=="skirt" for n in c["bones"]}
        for side,sign in (("L",1),("R",-1)):
            name = "UpperLeg."+side
            key = "Pose.IPC.Waist."+side
            k = rig.i[name]
            hip = rig.H[k]
            radius = radii[names.index(name)]
            marks = []
            pending = []
            for p in base.parts.values():
                if "Pelvis" not in p.W or p is base.face:
                    continue
                if p.name not in layers and sum(p.W[n].sum() for n in skirt & p.W.keys())<len(p.V)*.1:
                    continue
                v = (p.V-hip)/radius
                x,y,z = v[:,0],v[:,1]*sign,v[:,2]
                # 前側にある布だけ。表地と裏地に同じ連続な場を使う。
                mask = np.clip((x+.25)*1.6,0,1)*np.clip((z+.6)*2,0,1)*np.clip((2.5-z)*1.3,0,1)
                mask *= np.clip((p.V[:,1]*sign)/radius*1.8,0,1)*np.clip(2.2-y,0,1)
                mask = mask**2*(3-2*mask)
                anchor = (p.W["Pelvis"]>.65)&(mask>.55)&(z>.3)
                if not mask.any():
                    continue
                amount = radius*.56
                delta = (amount*mask[:,None])*np.array([-.1,.8*sign,.1])
                pending.append((p,delta))
                if p.name not in layers and anchor.any():
                    marks.append(p.V[anchor]-hip)
            if marks:
                for p,delta in pending:
                    if key not in p.keys or not np.array_equal(p.keys[key],delta):
                        p.keys = dict(p.keys,**{key:delta})
                self.weights[key] = 0.
                pts = np.ascontiguousarray(np.concatenate(marks),np.float64)
                self.tests.append((key,k,rig.i["LowerLeg."+side],pts,radius+mm_to_m(gap)/scale,amount))
        # 元配列は tests で保持する。刻みごとにポインタを作り直さない。
        self.native_tests = [(key,(self.pelvis,k,end,pts.ctypes.data,len(pts),r,amount))
                             for key,k,end,pts,r,amount in self.tests]

    def reset(self):
        for key in self.weights:
            self.weights[key] = 0.

    def apply(self,D,P,dt):
        if getattr(self,"need",None):
            decay = np.exp(-dt*14.)
            d,p = D.ctypes.data,P.ctypes.data
            for key,args in self.native_tests:
                target = self.need(d,p,*args)
                self.weights[key] = max(target,self.weights[key]*decay)
            return
        for key,k,end,pts,r,amount in self.tests:
            axis = (P[end]-P[k])@D[self.pelvis]
            axis /= max(float(np.linalg.norm(axis)),1e-10)
            target = 0.
            if axis[0]>.6 and axis[2]>-.55:
                near = pts-np.maximum(pts@axis,0)[:,None]*axis
                need = r-np.sqrt(dot(near,near).min())
                target = min(1.,max(0.,need/amount))*min(1.,(axis[2]+.55)*4)
            self.weights[key] = max(target,self.weights[key]*np.exp(-dt*14.))


class Tips:
    """腰帯の後ろへ垂れた毛先を、毛先側の節だけ曲げて外へ出す。

    付け根から束ごと回すと、腕の袖と帯の板挟みになる。帯の形は、上着の表面を骨ごとの「向きと高さ → 半径」の表にして持つ。
    前のコマを使わず、その姿勢だけから決めるので、保存と再開に足す値は無い。"""
    CELL = .012             # 表の升 m
    GAP = .004              # 帯とのすき間 m
    MOST = np.radians(50.)  # 1つの節で曲げる上限
    JOINTS = 3

    def __init__(self,base,rows,layers,scale):
        rig = base.rig
        self.unit = 1/scale
        self.chains,self.shells = [],[]
        for c in rows:
            if c["kind"]!="hair" or len(c["bones"])<self.JOINTS+2:
                continue
            ids = [rig.i[n] for n in c["bones"][-self.JOINTS:]]
            x,w = [],[]
            for part in base.parts.values():
                use = [n for n in c["bones"][-self.JOINTS:] if n in part.W]
                if not use or not any(m.visible for m in part.mats):
                    continue
                mass = np.stack([np.asarray(part.W[n]).ravel() for n in use],1)
                k = np.flatnonzero(mass.sum(1)>.5)
                full = np.zeros((len(k),self.JOINTS))
                full[:,[c["bones"][-self.JOINTS:].index(n) for n in use]] = mass[k]
                x.append(part.V[k])
                w.append(full/full.sum(1,keepdims=True))
            if x and sum(map(len,x)):
                x,w = np.concatenate(x),np.concatenate(w)
                keep = np.unique(np.round(x/(.008*self.unit)).astype(int),axis=0,return_index=True)[1]
                x,w = x[keep],w[keep]
                # 骨ごとの（向き3行・位置1行）を縦に並べた行列へ、1回掛けて全部の点を出す。
                A = np.concatenate((w[:,:,None]*(x[:,None]-rig.H[ids]),w[:,:,None]),2).reshape(len(x),-1)
                self.chains.append((ids,A,w))
        for bone in ("Pelvis","Spine","Chest") if self.chains else ():
            pts = []
            for n in layers:
                part = base.parts[n]
                if bone not in part.W:
                    continue
                t = part.T[(np.asarray(part.W[bone]).ravel()[part.T]>.5).all(1)]
                u = np.linspace(0,1,7)
                a,b = [v.ravel() for v in np.meshgrid(u,u)]
                a,b = a[a+b<=1],b[a+b<=1]
                pts.append(np.einsum("kc,tcj->tkj",np.stack((1-a-b,a,b),1),part.V[t]).reshape(-1,3))
            pts = np.concatenate(pts) if pts else np.zeros((0,3))
            if len(pts)<24:
                continue
            center = np.array([*(pts[:,:2].min(0)+pts[:,:2].max(0))/2,0.])
            r = np.hypot(*(pts-center)[:,:2].T)
            cell = self.CELL*self.unit
            turn = max(24,int(2*np.pi*np.percentile(r,80)/cell))
            low = pts[:,2].min()-cell
            table = np.zeros((turn,int((pts[:,2].max()-low)/cell)+2))
            i = (np.arctan2(pts[:,1]-center[1],pts[:,0]-center[0])/(2*np.pi)*turn).astype(int)%turn
            np.maximum.at(table,(i,((pts[:,2]-low)/cell).astype(int)),r)
            table = maximum_filter(table,3,mode=("wrap","constant"))
            self.shells.append((rig.i[bone],center-rig.H[rig.i[bone]],low,cell,table,(table.max()+self.GAP*self.unit)**2))

    def _inside(self,x,D,P):
        """x が帯の内側にある深さと、外へ向く世界の向き"""
        depth,normal = np.zeros(len(x)),np.zeros_like(x)
        gap = self.GAP*self.unit
        for bone,center,low,cell,table,far in self.shells:
            v = (x-P[bone])@D[bone]-center
            near = np.flatnonzero((dot(v[:,:2],v[:,:2])<far)&(v[:,2]>=low)&(v[:,2]<low+cell*table.shape[1]))
            if not len(near):
                continue
            v = v[near]
            r = np.hypot(v[:,0],v[:,1])
            i = (np.arctan2(v[:,1],v[:,0])/(2*np.pi)*len(table)).astype(int)%len(table)
            wall = table[i,((v[:,2]-low)/cell).astype(int)]
            d = np.where(wall>0,wall+gap-r,0.)
            use = d>depth[near]
            depth[near[use]] = d[use]
            n = v[use]/np.maximum(r[use],1e-9)[:,None]
            n[:,2] = 0
            normal[near[use]] = n@D[bone].T
        return depth,normal

    def apply(self,D,P):
        moved = 0
        for ids,A,w in self.chains:
            for _ in range(8):
                x = A@np.concatenate((D[ids].transpose(0,2,1),P[ids,None]),1).reshape(-1,3)
                depth,normal = self._inside(x,D,P)
                k = np.flatnonzero(depth>1e-5)
                if not len(k):
                    break
                moved = 1
                for j,pivot in enumerate(ids):
                    # この節より先に付く点だけで、節ごとの曲げを決める。
                    share = w[k,j:].sum(1)*depth[k]**2
                    if share.sum()<1e-16:
                        continue
                    grad = np.cross(x[k]-P[pivot],normal[k])
                    delta = grad*(depth[k]/(dot(grad,grad)+.0004)/(self.JOINTS-j))[:,None]
                    turn = (share[:,None]*delta).sum(0)/share.sum()
                    R = exp(limit(turn[None],self.MOST/4))[0]
                    below = ids[j:]
                    D[below] = R@D[below]
                    P[below] = P[pivot]+(P[below]-P[pivot])@R.T
        return moved


class ContactGuard:
    def __init__(self,base,scale,live=False,gap_mm=3.,*,layers=True,fast=True):
        self.ccd = backend("ipctk").AdditiveCCD()
        self.live = live
        self.scale = scale
        rig = base.rig
        rows,waist,cloth,clearance,sleeves = bindings(base)
        self.kind = np.array([c["kind"] for c in rows])
        self.root = np.array([rig.i[c["bones"][0]] for c in rows])
        self.parent = np.asarray(rig.p)[self.root]
        self.links = []
        if layers:
            index = {c["bones"][0]:i for i,c in enumerate(rows)}
            for i,c in enumerate(rows):
                if "follow" not in c:
                    continue
                j = index.get(c["follow"]) if isinstance(c["follow"],str) else None
                if (j is None or j==i or self.kind[i]!="skirt" or self.kind[j]!="skirt"
                        or len(c["bones"])<2):
                    raise ValueError("裾の追従元には隣の裾の先頭の骨を指定してください")
                link = np.array([i,j,self.parent[i],self.parent[j],len(c["bones"]),len(rows[j]["bones"])],np.int32)
                ids = np.array([rig.i[n] for n in c["bones"]+rows[j]["bones"]],np.int32)
                self.links.append((link,ids))
        if np.any(self.parent<0):
            raise ValueError("接触補正の付け根には親骨が必要です")
        self.link_args = [(ids,link.ctypes.data,ids.ctypes.data) for link,ids in self.links]
        self.bones = np.array([rig.i[n] for c in rows for n in c["bones"]])
        self.chain = np.repeat(np.arange(len(rows)),[len(c["bones"]) for c in rows])
        rest,self.group,self.A = samples(base,rows,live)
        names,a,b,r,category = zip(*capsules(base))
        self.belt = Waist(base,rows,waist,names,r,scale,gap_mm)
        self.tips = Tips(base,rows,waist,scale) if waist else None
        self.fabric = None
        self.sleeves = None
        if self.links or (layers and sleeves):
            from .layers import native
            self.native = native()
            if live:
                self.belt.need = self.native.waist_need
        if layers and cloth:
            from .layers import Fabric
            # 部品名が省略された素体では、補正形を追加する前に顔を確定する。
            # 複数のカットを解くと、裾のキーが顔の表情数を超える場合がある。
            base.info.setdefault("face",base.face.name)
            panels = [self.bones[self.chain==j] for j,kind in enumerate(self.kind) if kind=="skirt"]
            self.fabric = Fabric(base,cloth,scale,self.belt.weights,live,waist,clearance,panels)
            if sleeves:
                from .layers import Sleeves
                self.sleeves = Sleeves(base,cloth,sleeves,self.belt.weights)
        elif layers and sleeves:
            from .layers import Sleeves
            self.sleeves = Sleeves(base,[],sleeves,self.belt.weights)
        self.joints = np.array([rig.i[n] for n in names])
        self.a0,self.b0 = a-rig.H[self.joints],b-rig.H[self.joints]
        typ = self.kind[self.group,None]
        cat = np.asarray(category)[None,:]
        use = np.where(typ=="hair",cat!="leg",np.where(typ=="skirt",cat=="leg",
                       (typ!="sleeve")|(cat!="arm")))
        self.i,self.j = np.nonzero(use)
        self.slot = self.group[self.i]
        d = separation(rest[self.i],np.array(a)[self.j],np.array(b)[self.j],normal=False)
        # 休止時に近い縫い目を無理に開かない。
        self.rad = np.minimum(np.array(r)[self.j]+mm_to_m(gap_mm)/scale,d*.997)
        self.fast = None
        if fast and (live or self.fabric):
            from .contact_fast import Fast
            self.fast = Fast(self,len(rig.names),live)
        self.reset()

    def reset(self):
        self.prev = None
        self.belt.reset()
        self.angle = np.zeros((len(self.root),3))
        if self.fast:
            self.fast.reset()
            self.angle = self.fast.angle
        self.stats = dict(steps=0,ccd_tests=0,ccd_hits=0,corrected=0,peak_mm=0.,remaining_mm=0.,
                          samples=len(self.group),chains=len(self.root))
        self.stats["ccd_deferred"] = 0
        self.stats["panel_follow"] = 0
        self.stats["panel_relief"] = 0
        self.stats["sleeve_steps"] = 0
        self.stats["tip_steps"] = 0
        if self.fabric:
            self.fabric.reset(self.stats)

    def skin(self,D,P):
        return self.A @ np.concatenate((D.transpose(0,2,1),P[:,None]),axis=1).reshape(-1,3)

    def sweep(self,x,a,b,d):
        """相対速度の上限で、両端が離れていても途中で接触し得る組だけ残す。"""
        if self.prev is None:
            return None
        old,oa,ob,dist = self.prev
        dx = x-old
        da,db = dx-(a-oa),dx-(b-ob)
        span2 = np.maximum(dot(da,da),dot(db,db))
        near = np.flatnonzero((dist>self.rad+1e-8)&(span2>np.maximum(dist+d-2*self.rad,0)**2))
        if self.live and len(near)>32:
            self.stats["ccd_deferred"] += len(near)-32
            risk = np.sqrt(span2[near])-dist[near]-d[near]+2*self.rad[near]
            near = near[np.argpartition(-risk,31)[:32]]
        self.stats["ccd_tests"] += len(near)
        hits,times = [],[]
        for k in near:
            hit,t = self.ccd.point_edge_ccd(old[k],oa[k],ob[k],x[k],a[k],b[k],self.rad[k])
            if hit:
                hits.append(k)
                times.append(t)
        if not hits:
            return None
        self.stats["ccd_hits"] += len(hits)
        k,t = np.array(hits),np.array(times)[:,None]
        _,normal = separation(old[k]+t*dx[k],oa[k]+t*(a[k]-oa[k]),ob[k]+t*(b[k]-ob[k]))
        # 沿って滑れるように接触した側の半空間だけを守る。
        plane = np.maximum(dot(normal,a[k]),dot(normal,b[k]))+self.rad[k]
        return k,normal,plane

    def apply(self,D,P,dt):
        """骨格座標の現在姿勢に適用。動画と実時間で同じ骨と支点を使う。"""
        if dt<=0 or not np.isfinite(dt):
            raise ValueError("接触補正の刻みを確認してください")
        raised = self.live and self.fast and self.fast.begin_tick()
        try:
            self._correct(D,P,dt)
        finally:
            if raised:
                self.fast.end_tick()

    def _correct(self,D,P,dt):
        if self.fast:
            self.fast.apply(self,D,P,dt)
        else:
            self._body(D,P,dt)
        if self.tips:
            self.stats["tip_steps"] += self.tips.apply(D,P)
        if self.links or self.sleeves:
            # 動画の列は非連続。布の追従は身体用の角度に戻さない。
            d,p = np.ascontiguousarray(D,np.float64),np.ascontiguousarray(P,np.float64)
            if d.shape!=(self.A.shape[1]//4,3,3) or p.shape!=d.shape[:2]:
                raise ValueError("接触補正の骨数が不一致です")
            dp = d.ctypes.data,p.ctypes.data
            angle = self.angle.ctypes.data
            for ids,link_ptr,ids_ptr in self.link_args:
                level = self.native.panel_link(*dp,angle,link_ptr,ids_ptr)
                if level:
                    self.stats["panel_follow"] += 1
                    self.stats["panel_relief"] += int(level==2)
                    if d is not D: D[ids] = d[ids]
                    if p is not P: P[ids] = p[ids]
            if self.sleeves:
                self.stats["sleeve_steps"] += self.sleeves.apply(dp,dt,self.stats["steps"]==1)
            self.belt.apply(d,p,dt)
        else:
            self.belt.apply(D,P,dt)
        if self.fabric:
            self.fabric.apply(D,P,dt)

    def _body(self,D,P,dt):
        s = self.stats
        s["steps"] += 1
        B = D[self.parent]
        roots = P[self.root]
        ids = self.bones
        pivot = roots[self.chain]
        a = (P[self.joints]+mv(D[self.joints],self.a0))[self.j]
        b = (P[self.joints]+mv(D[self.joints],self.b0))[self.j]
        last = mv(B,self.angle)
        w = last*np.exp(-dt*9.)
        # 裾の境目は隣の列の影響も大きい。各試行で描画と同じ骨の重みを使う。
        def rotated(w):
            R = exp(w)[self.chain]
            return R @ D[ids],pivot + mv(R,P[ids]-pivot)

        probe_D,probe_P = D.copy(),P.copy()
        if w.any():
            probe_D[ids],probe_P[ids] = rotated(w)
        x = self.skin(probe_D,probe_P)[self.i]
        d,n = separation(x,a,b)
        swept = self.sweep(x,a,b,d)
        for step in range(2 if self.live else 5):
            if step:
                probe_D[ids],probe_P[ids] = rotated(w)
                x = self.skin(probe_D,probe_P)[self.i]
                d,n = separation(x,a,b)
            depth = self.rad-d
            if swept is not None:
                k,normal,plane = swept
                depth[k] = plane-dot(normal,x[k])
                n[k] = normal
            hit = np.flatnonzero(depth>1e-5)
            if not len(hit):
                break
            if step==0:
                s["peak_mm"] = max(s["peak_mm"],m_to_mm(depth[hit].max()*self.scale))
            g = self.slot[hit]
            arm = x[hit]-roots[g]
            grad = np.cross(arm,n[hit])
            delta = grad*(depth[hit]/(dot(grad,grad)+.0004))[:,None]
            # 深い接触ほど重くする。点の密度に応じて押し出しが増えないよう正規化。
            weight = depth[hit]**2
            num = np.zeros_like(w)
            np.add.at(num,g,weight[:,None]*delta)
            change = num/np.maximum(np.bincount(g,weight,minlength=len(w)),1e-16)[:,None]
            w = limit(w+change, .56)
            if self.prev is not None:
                w = last+limit(w-last,dt*6.)
        if (np.abs(w)>1e-7).any():
            D[ids],P[ids] = rotated(w)
            s["corrected"] += 1
            x = self.skin(D,P)[self.i]
            d = separation(x,a,b,normal=False)
        elif step or w.any():
            w.fill(0.)
            x = self.skin(D,P)[self.i]
            d = separation(x,a,b,normal=False)
        s["remaining_mm"] = max(s["remaining_mm"],m_to_mm((self.rad-d).max()*self.scale))
        self.angle = np.ascontiguousarray(mv(B.transpose(0,2,1),w),np.float64)
        self.prev = (x,a,b,d)


def movie(base,scale,plan,cuts,physics):
    guard = ContactGuard(base,scale,gap_mm=physics.get("ipc_gap_mm",3.))
    reports = []
    keys = {n:np.zeros(plan.F) for n in guard.belt.weights}
    for start,length in cuts:
        guard.reset()
        for f in range(start,start+length):
            guard.apply(plan.D[:,f],plan.P[:,f],1/plan.fps)
            for n,value in guard.belt.weights.items():
                if n not in keys:
                    keys[n] = np.zeros(plan.F)
                keys[n][f] = value
        reports.append(guard.stats)
    return reports,keys
