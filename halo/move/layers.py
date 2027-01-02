"""布の自己交差・層間交差。縫い目の同一点をまとめ、元の形は残す。"""
import ctypes as ct
from functools import lru_cache
import sys
import numpy as np
from ..geo import SITE
from ..core.native import how, load

LIVE_VISITS = 576
LIVE_WATCH = 384


@lru_cache(None)
def native():
    try:
        try:
            lib = load("contact")
        except Exception:
            if sys.platform != "win32":
                raise
            lib = load("contact", SITE / "halo_contact.dll")
        lib.cloth_budget.argtypes = [ct.c_void_p,ct.c_int]
        lib.cloth_budget.restype = None
        lib.cloth_watch.argtypes = [ct.c_void_p,ct.c_double,ct.c_int]
        lib.cloth_watch.restype = ct.c_int
        lib.cloth_extend.argtypes = [ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int]
        lib.cloth_extend.restype = ct.c_int
        lib.cloth_pairs.argtypes = [ct.c_void_p,ct.c_void_p,ct.c_int]
        lib.cloth_pairs.restype = ct.c_int
        lib.cloth_probe.argtypes = [ct.c_void_p]*3+[ct.c_int]
        lib.cloth_probe.restype = ct.c_int
        lib.cloth_bones.argtypes = [ct.c_void_p,ct.c_int]
        lib.cloth_bones.restype = None
        lib.waist_need.argtypes = [ct.c_void_p]*2+[ct.c_int]*3+[ct.c_void_p,ct.c_int]+[ct.c_double]*2
        lib.waist_need.restype = ct.c_double
        lib.panel_link.argtypes = [ct.c_void_p]*5
        lib.panel_link.restype = ct.c_int
        lib.sleeve_near.argtypes = [ct.c_void_p]*7
        lib.sleeve_near.restype = None
        lib.cloth_live.argtypes = [ct.c_void_p,ct.c_int]+[ct.c_void_p]*7+[ct.c_double]*4+[ct.c_void_p]*2+[
            ct.c_double,ct.c_void_p,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_void_p]
        lib.cloth_live.restype = ct.c_double
    except (OSError,AttributeError) as e:
        raise ValueError(f"布の補正には {how('contact')} を実行してください（{e}）") from e
    I,F,A = ct.c_int,ct.c_double,ct.c_void_p
    lib.cloth_new.argtypes = [I,I,A,A]
    lib.cloth_new.restype = A
    lib.cloth_free.argtypes = [A]
    lib.cloth_free.restype = None
    lib.cloth_reset.argtypes = [A]
    lib.cloth_reset.restype = None
    lib.cloth_seed.argtypes = [A]
    lib.cloth_seed.restype = None
    lib.cloth_fixed.argtypes = [A,I]
    lib.cloth_fixed.restype = None
    lib.cloth_pose.argtypes = [I,A,A,A,A,A,A,A,F,F,F,F,A,A]
    lib.cloth_pose.restype = None
    lib.cloth_project.argtypes = [I,A,A,A,I,A,I]
    lib.cloth_project.restype = F
    lib.cloth_step.argtypes = [A,A,A,F,F,I,I,I,A]
    return lib


class Surface:
    def __init__(self,parts):
        idx,vs,faces = [],[],[]
        self.parts = parts
        start = 0
        for layer,p in enumerate(parts):
            _,first,j = np.unique(np.round(p.V,6),axis=0,return_index=True,return_inverse=True)
            j = j.reshape(-1)
            vs.append(p.V[first])
            idx.append((first,j+start))
            faces.append(np.column_stack((j[p.T]+start,np.full(len(p.T),layer))))
            start += len(first)
        self.mapping = idx
        self.rest = np.ascontiguousarray(np.vstack(vs),np.float64)
        self.tri = np.ascontiguousarray(np.vstack(faces),np.int32)
        self.lib = native()
        self.h = self.lib.cloth_new(len(self.rest),len(self.tri),self.rest.ctypes.data,self.tri.ctypes.data)
        if not self.h:
            raise ValueError("布の頂点と面を確認してください")
        self.stats = np.zeros(6,np.int32)
        self.out = np.empty_like(self.rest)

    def __del__(self):
        if getattr(self,"h",None):
            self.lib.cloth_free(self.h)

    def solve(self,v,gap=.0003,limit=.003,steps=1,visits=1000000,cap=4096):
        x = np.ascontiguousarray(v,np.float64)
        if x.shape!=self.rest.shape:
            raise ValueError("布の頂点数が変わっています")
        self.lib.cloth_step(self.h,x.ctypes.data,self.out.ctypes.data,gap,limit,steps,visits,
                            cap,self.stats.ctypes.data)
        return self.out


def fit_waist(base,mesh,reference,upper,limit,unit):
    """補正後の裾を固定し、上着と高さが重なる帯だけで外側への逃げを選ぶ。"""
    from types import SimpleNamespace
    center = base.rig.H[base.rig.i["Pelvis"]]
    top = reference[:,2].max()
    for name in upper:
        p = base.parts[name]
        bottom = p.V[:,2].min()
        span = top-bottom
        if span<=unit:
            continue
        def crop(v,t):
            z = v[:,2][t]
            faces = t[(z.max(1)>=bottom)&(z.min(1)<=top)]
            idx,rev = np.unique(faces,return_inverse=True)
            return SimpleNamespace(V=v[idx],T=rev.reshape(-1,3)),idx
        skirt,_ = crop(reference,mesh.tri[:,:3])
        jacket,ids = crop(p.V,p.T)
        if not len(skirt.T) or not len(jacket.T):
            continue
        pair = Surface([skirt,jacket])
        pair.lib.cloth_fixed(pair.h,1)
        v = pair.rest
        first = pair.mapping[1][1].min()
        # 裾の上からは連続的に戻す。最初の交差がないときは何も変更しない。
        def normals(x):
            a,b,c = x[p.T].transpose(1,0,2)
            return np.cross(b-a,c-a)
        rest = normals(p.V)
        radius = p.V-center
        radius[:,2] = 0
        radius /= np.maximum(np.linalg.norm(radius,axis=1)[:,None],1e-12)
        radius *= np.clip((p.V[:,2:3]-bottom)/(.32*span),0.,1.)
        radius *= np.clip(1-(p.V[:,2:3]-top)/(.36*span),0.,1.)
        best,cost = None,np.inf
        for mm in np.linspace(0.,limit,6):
            d = radius*(unit*mm)
            # 帯の境界をまたぐ三角形も実際の頂点位置で評価する。
            trial = v.copy()
            trial[first:] += d[ids[pair.mapping[1][0]]]
            pair.solve(trial)
            n = int(pair.stats[1])
            if pair.stats[3] or (mm==0 and n==0):
                break
            if n+mm>=cost or np.any(np.einsum("ij,ij->i",normals(p.V+d),rest)<0):
                continue
            best,cost = d,n+mm
        if best is not None and best.any():
            yield p,best


class Sleeves:
    """下がった袖を前腕まわりに逃がす。手の位置と骨の回転は保つ。"""
    def __init__(self,base,cloth,sleeves,weights):
        """cloth: 袖が触れる布。裾の無い服では空にすると、腰まわりの体と服を相手にする"""
        from .tools import exp
        rig = base.rig
        self.weights = weights
        self.keys = []
        self.near = native().sleeve_near
        samples = []
        def sample(parts,limit):
            # 空間の偏りが少ないよう、既存の標本から最も遠い点を追加。
            v = np.vstack([q.V[ids] for q,ids in parts])
            if not len(v):
                raise ValueError("袖か裾に接触判定用の頂点がありません")
            dist = np.full(len(v),np.inf)
            i = np.linalg.norm(v-v.mean(0),axis=1).argmax()
            chosen = []
            for _ in range(min(limit,len(v))):
                chosen.append(i)
                u = v-v[i]
                np.minimum(dist,np.einsum("ij,ij->i",u,u),out=dist)
                i = dist.argmax()
                if dist[i]<1e-10: break
            w = np.zeros((len(chosen),len(rig.names)))
            pos = v[chosen]
            chosen = np.array(chosen)
            for q,ids in parts:
                sel = (chosen>=0)&(chosen<len(ids))
                use = ids[chosen[sel]]
                for n,value in q.W.items():
                    w[sel,rig.i[n]] = value[use]
                chosen -= len(ids)
            joints = np.argsort(-w,axis=1)[:,:4]
            w = np.take_along_axis(w,joints,axis=1)
            if joints.shape[1]!=4 or np.any(w.sum(1)<=0):
                raise ValueError("袖と裾の骨の重みを確認してください")
            w /= w.sum(1,keepdims=True)
            samples.append((joints,w,(pos[:,None]-rig.H[joints])*w[:,:,None]))
        h = base.height
        hip = rig.H[rig.i["Pelvis"]]
        parts = [base.parts[n] for n in cloth]
        if parts:
            sample([(q,np.flatnonzero(q.V[:,2]>hip[2]-.18*h)) for q in parts],96)
        else:
            trunk = [n for n in ("Pelvis","Hips","Spine","UpperLeg.L","UpperLeg.R") if n in rig.i]
            near = []
            for q in base.parts.values():
                own = [np.asarray(q.W[n]).ravel() for n in trunk if n in q.W]
                if own and len(q.T) and any(m.visible for m in q.mats):
                    near.append((q,np.flatnonzero((np.sum(own,0)>.9)&(q.V[:,2]>hip[2]-.18*h))))
            sample([x for x in near if len(x[1])],96)
        for side,sign in (("L",1),("R",-1)):
            key = "Pose.IPC.Sleeve."+side
            self.keys.append(key)
            weights[key] = 0.
            weights[key+".Arc"] = 0.
            shoulder,elbow,wrist = rig.H[[rig.i[n+"."+side] for n in ("UpperArm","Forearm","Hand")]]
            axis = wrist-elbow
            length = np.linalg.norm(axis)
            if length<1e-6: raise ValueError("袖の軸となる前腕の長さが不足しています")
            axis /= length
            selected = []
            for name in sleeves:
                q = base.parts[name]
                along = (q.V-shoulder)@axis
                t = np.clip((along/length-.33)/.81,0.,1.)
                if not t.any(): continue
                # 前腕の長さに合わせて軸を後方・下方へずらし、手甲の厚みを残す。
                v = q.V-elbow+length*np.array([.07,0.,.025])
                radial = v-np.outer(v@axis,axis)
                # 袖口から離れ、前腕の下に垂れる布だけを弧の内側へ収める。
                local = (q.V-elbow)/length
                reach = local@axis
                drape = np.clip((-local[:,2]-.31)/.42,0.,1.)*np.clip((reach+.36)/.48,0.,1.)
                drape *= np.clip((.92-reach)/.16,0.,1.)
                # 脇の下は胸と上腕の重みが混ざる。腕を上げたときに袖を引き込みすぎない。
                pit = np.clip(1-np.abs(along/length-.16)/.23,0.,1.)
                pit *= np.clip(((shoulder[2]-q.V[:,2])/length-.19)/.16,0.,1.)
                def turn(angle):
                    rot = exp(-sign*np.radians(angle)*t[:,None]*axis)
                    rotated = np.einsum("ijk,ik->ij",rot,radial)
                    # 裾に向く内側の垂れだけをたくし上げる。手甲の通る軸付近は保つ。
                    progress = t*(angle/108.)
                    fold = np.clip((-rotated[:,2]/length-.09)/.17,0.,1.)*progress
                    rotated[:,2] += length*.15*fold
                    rotated[:,0] += length*.09*fold
                    # 手首を動かさず袖だけ肘側へたくし上げる。
                    delta = rotated-radial-length*.12*progress[:,None]*axis
                    # 上腕に沿う部分だけ、曲げた袖を実際の腕の軸から離す。
                    # 肩の縫い目と袖口の動きは変えず、余裕は前腕長の5.4%まで。
                    upper = elbow-shoulder
                    u = q.V+delta-elbow
                    foot = np.clip((u@upper)/max(upper@upper,1e-12),-1.,0.)
                    arm = u-np.outer(foot,upper)
                    band = np.clip(1-np.abs(t-.33)/.21,0.,1.)
                    extra = np.minimum(.9,.054*length/np.maximum(np.linalg.norm(arm,axis=1),1e-8))
                    phase = angle/108.
                    delta += arm*(extra*band*phase)[:,None]
                    cuff = q.V+delta-elbow
                    cuff -= np.outer(cuff@axis,axis)
                    delta -= cuff*(.32*drape*phase*(1+.8*(1-phase)))[:,None]
                    delta -= (length*phase*pit)[:,None]*(.035*axis+np.array([0.,0.,.02]))
                    return delta
                # 中間形を通る弧に沿わせ、回転の途中で袖口がつぶれるのを防ぐ。
                delta = turn(108.)
                q.keys = dict(q.keys,**{key:delta,key+".Arc":turn(54.)-.5*delta})
                selected.append((q,np.flatnonzero(t>.45)))
            if not selected:
                raise ValueError("左右の袖の部品を確認してください")
            sample(selected,40)
        self.d2 = np.empty(2)
        counts = np.cumsum([len(s[0]) for s in samples],dtype=np.int32)
        self.arrays = [counts]+[np.ascontiguousarray(np.vstack(v),dtype=typ)
                               for v,typ in zip(zip(*samples),(np.int32,np.float64,np.float64))]
        self.args = tuple(x.ctypes.data for x in self.arrays)+(self.d2.ctypes.data,)
        self.start = (.045*h)**2
        self.inv = 1/(self.start-(.018*h)**2)

    def apply(self,dp,dt,first):
        self.d2.fill(self.start)
        self.near(*dp,*self.args)
        active = False
        for name,d2 in zip(self.keys,self.d2):
            u = min(1.,(self.start-float(d2))*self.inv)
            target = u*u*(3-2*u)
            prev = self.weights[name]
            w = target if first else prev+min(dt*5,max(-dt*3.5,target-prev))
            self.weights[name] = w
            self.weights[name+".Arc"] = 4*w*(1-w)
            active |= w>0.
        return int(active)


def preserve_orientation(rest,tri,offset,limit):
    """細い三角が裏返ったとき、元の法線方向の符号付き面積を局所的に戻す。"""
    def normals(x):
        a,b,c = x[tri].transpose(1,0,2)
        return np.cross(b-a,c-a)
    n = normals(rest)
    size = np.linalg.norm(n,axis=1)
    n /= np.maximum(size[:,None],1e-15)
    x = rest+offset
    for _ in range(12):
        area = np.einsum("ij,ij->i",normals(x),n)
        bad = np.flatnonzero((size>1e-15)&(area<.02*size))
        if not len(bad):
            break
        ids = tri[bad]
        p = x[ids]
        grad = np.cross(p[:,[1,2,0]]-p[:,[2,0,1]],n[bad,None])
        amount = (.04*size[bad]-area[bad])/np.maximum(np.einsum("ijk,ijk->i",grad,grad),1e-16)
        np.add.at(x,ids,amount[:,None,None]*grad)
        moved = np.unique(ids)
        delta = x[moved]-rest[moved]
        x[moved] = rest[moved]+delta/np.maximum(1.,np.linalg.norm(delta,axis=1)[:,None]/limit)
    # 局所的な修復が難しい薄い面では、補正を弱めて元の向きに戻す。
    for _ in range(12):
        if np.all(np.einsum("ij,ij->i",normals(x),n)[size>1e-15]>0):
            return x-rest
        x = .5*(x+rest)
    return np.zeros_like(rest)


def initial(mesh,unit):
    limit = 3.5*unit
    return preserve_orientation(mesh.rest,mesh.tri[:,:3],mesh.solve(mesh.rest,1.2*unit,limit,28),limit)


def match_lining(base,names,scale):
    """曲げで対角線が交差しないようにする。縫い目・材質境界・初期補正部は維持。"""
    from scipy.spatial import cKDTree
    outer,lining = [base.parts[n] for n in names]
    if lining.quads is not None:
        return
    mesh = Surface([outer,lining])
    unit = .001/scale
    offset = initial(mesh,unit)
    changed = np.linalg.norm(offset[mesh.mapping[1][1]],axis=1)>1e-10
    v,idx = np.unique(np.round(outer.V,6),axis=0,return_inverse=True)
    d,near = cKDTree(v).query(lining.V)
    near[d>3.5*unit] = -1
    faces = {tuple(sorted(t)) for t in idx.reshape(-1)[outer.T]}
    t = lining.T.copy()
    count = 0
    for i in range(len(t)-1):
        a,b,c = t[i]
        u,w,h = t[i+1]
        if a!=u or c!=w or lining.mat[i]!=lining.mat[i+1]:
            continue
        corners = [a,b,c,h]
        ids = near[corners]
        if -1 in ids or len(set(ids))<4 or changed[corners].any():
            continue
        if not all(tuple(sorted(ids[j])) in faces for j in ([0,1,3],[1,2,3])):
            continue
        p = lining.V[corners]
        normal = np.cross(np.roll(p,-1,0)-p,np.roll(p,1,0)-p)
        if (normal@normal.sum(0)<=0).any():
            continue
        t[i],t[i+1] = [a,b,h],[b,c,h]
        count += 1
    lining.T = t
    base.ipc_lining = (lining,t,scale,mesh.rest,offset,count)


def flex_pairs(mesh,reference,heads,ids,weights,panels,hip,twists=(7.,),diagonal=(4.,7.),sway=13.,tilt=7.):
    """隣接列の逆曲げに加え、旋回と複数列にまたがる斜めのひだを試す。"""
    from .tools import exp
    from collections import Counter
    def azimuth(chain):
        x,y,_ = heads[chain[0]]-hip
        return np.arctan2(y,x)
    # 軸ごとに隣り合う二列を逆向きに振る。位置と回転を同じ支点で変換。
    panels = sorted(panels,key=azimuth)
    bends = []
    for i,chain in enumerate(panels):
        share = (weights*np.isin(ids,chain)).sum(1)
        if share.any():
            bends.append((i,share[:,None]*(reference-heads[chain[0]])))
    if len(bends)<2:
        return np.empty((0,2),np.int32),0
    pairs = np.empty((4096,2),np.int32)
    seen = Counter()
    def probe(axis,degrees,period=1):
        signs = np.array([(-1)**(i//period) if period else np.sin(2*np.pi*i/len(panels))
                          for i,_ in bends])
        rotations = exp(axis*np.radians(degrees*signs)[:,None])
        for angle in (-degrees,degrees):
            trial = reference.copy()
            # 逆向きの回転には転置を使い、骨ごとの指数写像をまとめる。
            for (_,v),r in zip(bends,rotations):
                trial += v@((r if angle<0 else r.T)-np.eye(3))
            n = mesh.lib.cloth_probe(mesh.h,trial.ctypes.data,pairs.ctypes.data,len(pairs))
            if n>=0:
                seen.update(map(tuple,pairs[:n]))
    for axis in np.eye(3)[:2]:
        probe(axis,4.,1)
    primary = list(seen)
    # 複数の曲げで出た組を先に使う。交互のひねりと二列にまたがる折れを含める。
    for twist in twists:
        probe(np.eye(3)[2],twist)
    # 1列ごとのひねりを重ねるより、緩い折れと深い折れ、列全体の揺れを分けて調べる。
    axes = np.array([[1.,1.,0.],[1.,-1.,0.]])/np.sqrt(2.)
    for axis,angle in zip(axes,diagonal):
        probe(axis,angle,2)
        probe(axis,sway,0)
    if tilt:
        probe(np.array([1.,0.,1.])/np.sqrt(2.),tilt,0)
    extra = dict.fromkeys(primary)
    extra.update(seen.most_common())
    return np.array(list(extra),np.int32).reshape(-1,2),len(primary)


class Fabric:
    """表地と裏地を同じ木に入れる。骨に変位を戻し、描画と書き出しで同じ補正形を使う。"""
    def __init__(self,base,names,scale,weights,live,upper=(),clearance=0.,panels=()):
        self.mesh = m = Surface([base.parts[n] for n in names])
        self.live,self.scale,self.weights = live,scale,weights
        self.waist = list(weights)
        self.unit = .001/scale
        self.rest_key = "Pose.IPC.Fabric.Rest"
        # 初期形で層間の余裕を作る。上限は動作中の探索量に影響しない。
        cache = getattr(base,"ipc_lining",None)
        matched = (cache and cache[0] is m.parts[-1] and cache[1] is m.parts[-1].T and cache[2]==scale
                   and np.array_equal(m.rest,cache[3]))
        if matched:
            self.offset = cache[4]
        else:
            self.offset = initial(m,self.unit)
        self.register(self.rest_key,self.offset)
        rig = base.rig
        rows = []
        for part,(first,_) in zip(m.parts,m.mapping):
            w = np.zeros((len(first),len(rig.names)))
            for n,v in part.W.items():
                w[:,rig.i[n]] = v[first]
            rows.append(w)
        w = np.vstack(rows)
        self.ids = np.ascontiguousarray(np.argsort(-w,axis=1)[:,:4],np.int32)
        w = np.take_along_axis(w,self.ids,axis=1)
        if self.ids.shape[1]!=4 or np.any(w.sum(1)<=0) or len(self.waist)>2:
            raise ValueError("布の骨の重みを確認してください")
        self.w = np.ascontiguousarray(w/w.sum(1,keepdims=True))
        self.heads = np.ascontiguousarray(rig.H,np.float64)
        self.anchors = np.zeros((4,len(m.rest),3))
        for k,key in enumerate(self.waist):
            self.anchors[k] = np.vstack([p.keys[key][i] if key in p.keys else np.zeros((len(i),3))
                                         for p,(i,_) in zip(m.parts,m.mapping)])
        self.reference = m.rest+self.offset
        self.cuffs = ("Pose.IPC.Sleeve.L","Pose.IPC.Sleeve.R")
        self.mode_scale = .01
        if matched:
            # 前腕の下で裾を後ろ下へ逃がす。指に近い前縁では引き込みを弱める。
            x,y,z = m.rest.T/base.height
            top = np.clip((.666-z)/.064,0,1)
            band = np.clip((z-.49)/.077,0,1)
            front = np.clip((z-.448)/.077,0,1)*np.clip((x-.032)/.051,0,1)
            # 腰帯・袖の補正が重なるひだと自由端の押し出し量を分ける。
            # 直交化は元の変位のまま行い、登録する補正形だけに適用。
            folds = (np.clip((z-.422)/.026,0,1)*np.clip((.576-z)/.026,0,1))[:,None]
            if live:
                gain = (1-.4*folds)*(.96+.14*folds)
            else:
                # 動画は表地の自由端だけ押し戻しを少し弱め、裏地の解は維持。
                gain = np.ones_like(folds)
                outer = len(m.mapping[0][0])
                gain[:outer] = .96+.04*folds[:outer]
            self.mode_scale = .01*gain
            for i,key in enumerate(self.cuffs):
                slide = base.height*top*np.clip(((1-2*i)*y-.048)/.038,0,1)
                delta = self.anchors[2+i]
                delta[:,0] = slide*(.0064*front-.0115*band)
                delta[:,2] = -.0051*slide*band
                self.register(key,delta)
        if clearance:
            for p,d in fit_waist(base,m,self.reference,upper,clearance,self.unit):
                p.keys = dict(p.keys,**{self.rest_key:d})
        if live:
            m.lib.cloth_bones(m.h,len(self.heads))
            extra,primary = flex_pairs(m,self.reference,self.heads,self.ids,self.w,panels,self.heads[rig.i["Pelvis"]])
            m.solve(self.reference)
            m.lib.cloth_watch(m.h,2*self.unit,max(32,160-primary))
            self.watched = m.lib.cloth_extend(m.h,extra.ctypes.data,len(extra),LIVE_WATCH)
            # 優先組が増えた場合だけ、残りの探索を細分化して刻みの負荷を抑える。
            self.visits = LIVE_VISITS if self.watched>256 else 1152
            m.lib.cloth_budget(m.h,self.visits)
            m.lib.cloth_seed(m.h)
        self.local = np.empty((len(m.rest),3,3))
        self.x = np.empty_like(m.rest)
        self.pose_args = (len(m.rest),self.reference.ctypes.data,self.ids.ctypes.data,
                          self.w.ctypes.data,self.heads.ctypes.data)
        self.capacity = 12 if live else 32
        self.modes = np.empty((self.capacity,len(m.rest),3))
        self.coeff = np.empty(self.capacity)
        self.pose_tail = self.local.ctypes.data,self.x.ctypes.data
        self.anchor_ptr = self.anchors.ctypes.data
        self.live_args = self.unit,m.stats.ctypes.data,m.out.ctypes.data,self.modes.ctypes.data
        self.coeff_ptr = self.coeff.ctypes.data
        self.mode_keys = []
        self.values = []

    def register(self,key,delta):
        for p,(_,j) in zip(self.mesh.parts,self.mesh.mapping):
            p.keys = dict(p.keys,**{key:delta[j]})
        self.weights[key] = 0.

    def limit_visits(self, budget):
        """優先する接触組を残したまま、残りの探索数だけを抑える。"""
        if 0 < budget < self.visits:
            self.visits = budget
            self.mesh.lib.cloth_budget(self.mesh.h, budget)

    def reset(self,stats):
        self.mesh.lib.cloth_reset(self.mesh.h)
        self.defer = 0
        self.elapsed = 0.
        self.values = [0.]*len(self.mode_keys)
        self.stats = stats
        stats.update(cloth_updates=0,cloth_held=0,cloth_self=0,cloth_layers=0,cloth_capped=0,
                     cloth_slices=0,cloth_max_visits=0,cloth_modes=0)

    def apply(self,D,P,dt):
        self.weights[self.rest_key] = 1.
        m,s = self.mesh,self.stats
        # 表示が遅れた場合も身体の判定は毎刻み。布同士は最後の2刻みだけ解く。
        if self.defer:
            self.elapsed += dt
            self.defer -= 1
            s["cloth_held"] += 1
            return
        dt += self.elapsed
        self.elapsed = 0.
        # 補正前の姿勢。腰帯を押し出した分も含める。
        d,p = np.ascontiguousarray(D,np.float64),np.ascontiguousarray(P,np.float64)
        if d.shape!=(len(self.heads),3,3) or p.shape!=self.heads.shape:
            raise ValueError("布の骨数が不一致です")
        amounts = [self.weights[key] for key in self.waist]+[0.,0.]
        x = self.x
        count = len(self.mode_keys)
        args = (*self.pose_args,d.ctypes.data,p.ctypes.data,self.anchor_ptr,
                amounts[0],amounts[1],self.weights.get(self.cuffs[0],0.),
                self.weights.get(self.cuffs[1],0.),*self.pose_tail)
        if self.live:
            field = m.out
            peak = m.lib.cloth_live(m.h,*args,*self.live_args,count,self.coeff_ptr)
            if peak<0:
                raise ValueError("実時間の布の頂点数か補正形の数が不正です")
        else:
            m.lib.cloth_pose(*args)
            # 動画だけ、ひだの深い交差を解く。接触がなくなれば途中で終了。
            field = m.solve(x,.55*self.unit,3*self.unit,12)
            peak = m.lib.cloth_project(len(x),self.local.ctypes.data,field.ctypes.data,self.modes.ctypes.data,
                                       count,self.coeff_ptr,count<self.capacity)
        a,b,visits,full,_,pending = map(int,m.stats)
        s["cloth_updates"] += 1
        s["cloth_self"] += a
        s["cloth_layers"] += b
        s["cloth_capped"] += full
        s["cloth_slices"] += pending
        s["cloth_max_visits"] = max(s["cloth_max_visits"],visits)
        # 少数の直交した補正形に圧縮し、コマ数分の頂点を保持しない。
        if peak>.18*self.unit:
            size = float(np.sqrt(np.einsum("ij,ij->",field,field)))
            mode = self.modes[count]
            np.divide(field,size,out=mode)
            self.values.append(0.)
            self.coeff[count] = size
            # 異なるカットで以前の補正形を書き換えない。
            from hashlib import blake2b
            shape = mode*self.mode_scale
            key = "Pose.IPC.Fabric."+blake2b(shape,digest_size=10).hexdigest()
            self.mode_keys.append(key)
            self.register(key,shape)
        s["cloth_modes"] = len(self.mode_keys)
        blend = min(1.,dt*(92. if self.live else 62.))
        for i,key in enumerate(self.mode_keys):
            self.values[i] += blend*(float(self.coeff[i])*100-self.values[i])
            self.weights[key] = round(self.values[i],12)
