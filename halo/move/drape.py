# Copyright (c) 2026 Lida
"""揺れを解いた後の布。ひだの谷と脚の距離、腰との境目の面の向きを一緒に保つ。"""
import ctypes as ct
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from .shape import of
from .tools import between, exp, log, mv, unit


PLEAT = -.03      # ひだの面の向き（元の向きとの余弦）が、これより裏へ回ったら直す


def _groups(ids):
    """3頂点の骨番号が同じ面をまとめる。丸めが変わらないよう頂点順も区別する。"""
    groups, index = np.unique(ids,axis=0,return_inverse=True)
    return groups, index.ravel()


def _fold_function():
    from ..core.geom import dll
    fn = getattr(dll(),"hp_folded",None)
    if fn is not None:
        p,i = ct.c_void_p,ct.c_int
        fn.argtypes = (i,p,i,p,p,p,i,p,p,ct.c_double,p)
        fn.restype = i
    return fn


def _fold_rows(fn, V, T, normals, area, index, rotations, limit):
    """連続した配列だけ渡す。境界付近と旧版は従来の計算へ戻る。"""
    count = len(T)
    if fn is None or not count:
        return None
    if (V.shape!=(len(V),3) or T.shape!=(count,3) or normals.shape!=(count,3)
            or area.shape!=(count,) or index.shape!=(count,) or rotations.shape!=(len(rotations),3,3)):
        raise ValueError("布の面と回転の配列が一致しません")
    arrays = [np.require(a,dtype=t,requirements=("C","A")) for a,t in
              ((V,float),(T,np.int64),(normals,float),(area,float),(index,np.int64),(rotations,float))]
    v,t,n,a,g,r = (x.ctypes.data for x in arrays)
    out = np.empty(count,np.int64)
    size = fn(len(V),v,count,t,n,a,len(rotations),g,r,limit,out.ctypes.data)
    if size==-2: return None
    if size<0 or size>count: raise ValueError("布の面または回転の番号が範囲外です")
    return out[:size]


def _legs(rig, D, P):
    """ひざの曲げで張る所と靴の縁を含む。半径は体から測った太さに対する比。
    最後の値は、布を上へ持ち上げるときに外向きへ寄せる割合。ひざ下では、裾が脚の内側へ折れ込まないように効かせる。"""
    limb = of(rig).limb
    thigh, shin = limb["UpperLeg"], limb["LowerLeg"]
    samples = []
    for side in "LR":
        a,b,c = [P[rig.i[k+"."+side]] for k in ("UpperLeg","LowerLeg","Foot")]
        # 脚を上げたときに当たるももの裏。前側まで広げると腰帯の固定と競合する。
        rear = mv(D[rig.i["UpperLeg."+side]],np.array([-.56*thigh,0.,0.]))
        samples.append((a+.18*(b-a)+rear,1.08*thigh,0.))
        for t in np.linspace(.56,1,8):
            radius = np.interp(t,[.56,.65,.78,1],[1.30*thigh,1.28*thigh,1.29*thigh,1.52*shin])
            samples.append((a+(b-a)*t,radius,0.))
        for t in np.linspace(.08,1,12):
            radius = shin*np.interp(t,[.3,.55,.75,.9,1],[1.41,1.36,1.2,1.31,1.45])
            samples.append((b+(c-b)*t,radius,0.5))
        heel = mv(D[rig.i["Foot."+side]],np.array([-.55*shin,0.,-.75*shin]))
        samples.append((c+heel,1.40*shin,0.5))
    return np.stack([v for v,r,o in samples],1), *(np.array([q[i] for q in samples]) for i in (1,2))


def _boxes(centers, radius, margin):
    """脚の球を連続した区間に分け、各区間の球全体を含む箱を姿勢ごとに作る。"""
    width = max(1,(centers.shape[1]+3)//4)
    starts = np.arange(0,centers.shape[1],width)
    extent = np.maximum(radius+margin,0.)[...,None]
    low = np.minimum.reduceat(centers-extent,starts,axis=1)
    high = np.maximum.reduceat(centers+extent,starts,axis=1)
    return np.concatenate((low-1e-10,high+1e-10),axis=2)


def _near(V, rows, centers, limit, count, boxes):
    """箱の外を除いても、同距離の点の採用順まで従来の全点検索に合わせる。"""
    points = V.take(rows,axis=0)
    if len(rows)>=1024 and len(boxes) and np.isfinite(points).all():
        # 各軸を箱ごとに何度も走査する。大きい布は軸ごとに連続させておく。
        x,y,z = np.ascontiguousarray(points.T)
        use = np.zeros(len(rows),bool)
        for a,b,c,d,e,f in boxes:
            use |= (x>=a)&(x<=d)&(y>=b)&(y<=e)&(z>=c)&(z<=f)
        selected = np.flatnonzero(use)
        if not len(selected):
            return rows[:0],selected
        if len(selected)<len(rows):
            tree = cKDTree(points.take(selected,axis=0),balanced_tree=False,compact_nodes=False)
            # 球の最大半径より遠い点はどの列にも入らない。境界の判定は従来の距離で行う。
            bound = limit.max(initial=0.)+1e-10
            distance,index = tree.query(centers,k=count+1,distance_upper_bound=bound)
            close = distance[:,:count]<limit[:,None]
            # 点の並びが変わると、同距離の点の順や末尾に採る点が変わることがある。
            if not np.any(close & (distance[:,:count]==distance[:,1:])):
                return rows[selected[index[:,:count][close]]],np.where(close)[0]
    tree = cKDTree(points,balanced_tree=False,compact_nodes=False)
    distance,index = tree.query(centers,k=count)
    close = distance<limit[:,None]
    return rows[index[close]],np.where(close)[0]


def _levers(V, W, below, heads, axis):
    """頂点に影響のある骨だけを、元と同じ骨順で積算する。"""
    rows,bones = np.nonzero((W!=0)|(below!=0))
    arms = (W[rows,bones,None]*(V[rows]-heads[bones])
            +below[rows,bones,None]*axis[bones])
    total = np.zeros(V.shape,dtype=arms.dtype)
    np.add.at(total,rows,arms)
    # 各骨のXYZを隣接する3列に置く。回転の反復前に成分単位のゼロも除く。
    columns = bones[:,None]*3+np.arange(3)
    ends = np.bincount(rows,minlength=len(V)).cumsum()*3
    L = csr_matrix((arms.ravel(),columns.ravel(),np.r_[0,ends]),shape=(len(V),3*W.shape[1]))
    L.eliminate_zeros()
    return L,total


class _Fabric:
    def __init__(self, base, K, parent):
        rig = base.rig
        bones = [rig.names[i] for i in K.ravel()]
        coarse = [p for p in getattr(base,"cloth_proxy",()) if not p.outer]      # 縫った服（halo/sew/sway.py）は、目の粗い内側の面で代える
        parts = [p for p in coarse or base.parts.values() if set(bones).intersection(p.W)]
        self.hem = []
        if not parts: return
        V = np.concatenate([p.V for p in parts])
        W = np.concatenate([np.stack([p.W.get(b,np.zeros(len(p.V))) for b in bones],1) for p in parts])
        spans = np.cumsum([0]+[len(p.V) for p in parts])
        faces = np.concatenate([p.T+s for p,s in zip(parts,spans)])
        w_all = W.sum(1)
        dominant = W.argmax(1)
        fixed = (w_all<=.5)[faces]
        T = faces[fixed.any(1)&~fixed.all(1)]
        a,b,c = V[T].transpose(1,0,2)
        normal = np.cross(b-a,c-a)
        area = np.linalg.norm(normal,axis=1)
        ok = area>1e-12
        self.T, self.N, self.area = T[ok], unit(normal[ok]), area[ok]
        self.ids = np.where(w_all>.5,dominant+1,0)[self.T]
        # 裾の面。太ももに乗る列と、ももの間へ垂れる列の境では、ひだの急な面が裏返ることがある。
        T = faces[~fixed.any(1)]
        a,b,c = V[T].transpose(1,0,2)
        normal = np.cross(b-a,c-a)
        area = np.linalg.norm(normal,axis=1)
        ok = area>1e-12
        self.pleat = T[ok], unit(normal[ok]), area[ok], dominant[T[ok]]+1
        self.seam_groups = _groups(self.ids)
        self.fold_groups = _groups(self.pleat[3]-1)
        self.fold_fn = _fold_function()
        # 世界回転での変位。子の重みには、親で動く支点の分も含める。
        weights = W.reshape(len(V),*K.shape)
        w_hem = weights[:,:,1:].sum((1,2))
        # 腰の固定と両立させるため、通常の脚判定は第2節以降が主に動かす所。
        self.hem = np.flatnonzero(w_hem>.5)
        # 腰帯固定を含まない第1節主体の内布・裾上部（深く食い込んだ場合のみ押し出す）。
        self.upper = np.flatnonzero((w_all>.99)&(w_hem<=.5))
        self.upper_margin = -.185*of(rig).limb["UpperLeg"]
        below = np.cumsum(weights[:,:,::-1],2)[:,:,::-1].reshape(W.shape)-W
        self.axis = rig.T[K.ravel()]-rig.H[K.ravel()]
        self.L,total = _levers(V,W,below,rig.H[K.ravel()],self.axis)
        self.offset = V-total-rig.H[parent]
        # 脚は必ず布の内側にある。布が居るべき側（外と上の間）を点ごとに持つ。
        radial = V-rig.H[K[:,0]].mean(0)
        radial[:,2] = 0
        self.radial = unit(radial)
        self.side = (self.radial+[0.,0.,1.])*.5**.5

    def push(self, V, points, centers, radius, outward, pelvis):
        """球の外へ出す向きと、その向きに動く量。脚の内側へ回り込んだ点は、内へ逃がさず、布の居る側へ戻す。"""
        q = V[points]-centers
        out = mv(pelvis,self.side[points])
        behind = np.minimum(0.,(q*out).sum(1))
        direction = unit(unit(q-2*behind[:,None]*out)+outward[:,None]*mv(pelvis,self.radial[points]))
        along = (q*direction).sum(1)
        need = np.sqrt(np.maximum(0.,along**2+radius**2-(q*q).sum(1)))-along
        inside = radius-np.linalg.norm(q,axis=1)
        return direction, np.where((inside>0)|(behind<0),need,inside)

    def folded(self, R, V, limit):
        """裏返りかけた裾の面の番号"""
        T,N,area,ids = self.pleat
        groups, index = self.fold_groups
        rotations = R[groups].mean(1)
        fast = _fold_rows(getattr(self,"fold_fn",None),V,T,N,area,index,rotations,limit)
        if fast is not None: return fast
        a,b,c = V.take(T,axis=0).transpose(1,0,2)
        normal = np.cross(b-a,c-a)
        turned = mv(rotations.take(index,axis=0),N)
        signed = np.einsum("ij,ij->i",normal,turned)
        threshold = limit*area
        # 回転の平均を先に取ると末尾の丸めが変わる。境界付近だけ従来の順で判定する。
        x,y,z = np.abs(normal).T
        near = np.abs(signed-threshold) <= 1e-12*(area+x+y+z)
        if near.any():
            exact = np.einsum("fkij,fj->fki",R[ids[near]-1],N[near]).mean(1)
            signed[near] = (normal[near]*exact).sum(1)
        return np.flatnonzero(signed<threshold)

    def angles(self, R, V, pelvis, centers, radius, boxes, pleats=()):
        """接触と折れの不足量、その量を各骨の微小回転で変える係数。"""
        points,k = _near(V,self.hem,centers,radius+.003,5,boxes[0])
        direction, need = self.push(V, points, centers[k], radius[k], self.outward[k], pelvis)
        if len(self.upper):
            ulim = radius+self.upper_margin
            upts,k = _near(V,self.upper,centers,ulim,4,boxes[1])
            if len(upts):
                points = np.r_[points,upts]
                d,n = self.push(V, upts, centers[k], ulim[k], self.outward[k], pelvis)
                direction, need = np.r_[direction,d], np.r_[need,n]
        faces,rest,area,bones = self.T,self.N,self.area,self.ids
        if len(pleats): faces,rest,area,bones = (np.concatenate((x,y[pleats])) for x,y in zip((faces,rest,area,bones),self.pleat))
        a,b,c = V.take(faces,axis=0).transpose(1,0,2)
        rotations = np.concatenate((pelvis[None],R))
        if len(pleats):
            expected = mv(rotations[bones].mean(1),rest)
        else:
            groups,index = self.seam_groups
            expected = mv(rotations[groups].mean(1).take(index,axis=0),rest)
        normal = np.cross(b-a,c-a)
        # 元々のひだを許容しつつ、隣と折り重なる前に抑える。
        ease = np.r_[np.full(len(self.T),.165),np.full(len(pleats),.05)]
        expected += ease[:,None]*unit(normal)
        signed = (normal*expected).sum(1)/area
        if need.max(initial=0)<.0005 and signed.min(initial=1)>-.001: return None
        arm = self.L[points].toarray().reshape(len(points),len(R),3)
        J = np.cross(np.einsum("kij,akj->aki",R,arm),direction[:,None]).reshape(len(points),3*len(R))
        bad = signed<.04
        if bad.any():
            gb = np.cross(c-a,expected)[bad]
            gc = np.cross(expected,b-a)[bad]
            g = np.stack([-gb-gc,gb,gc],1)
            local = self.L[faces[bad].ravel()].toarray().reshape(len(g),3,len(R),3)
            grad = np.cross(np.einsum("kij,abkj->abki",R,local),g[:,:,None]).sum(1)
            # 面と一緒に、期待する法線も回る。
            for ids,n,u,row in zip(bones[bad],rest[bad],normal[bad],grad):
                for k in ids[ids>0]-1: row[k] += np.cross(R[k]@n,u)/3
            grad /= area[bad,None,None]
            J = np.r_[J,.06*grad.reshape(len(g),-1)]
            need = np.r_[need,-.06*signed[bad]]
        return J,need


def _project(R, constraints, spread, axis, step):
    J,need = constraints
    Q = J@spread
    # 根元では軸回りのねじりを優先し、裾まで大きく移動させない。
    direction = unit(mv(R[::step],axis[::step]))
    root = Q.reshape(len(Q),len(R),3)[:,::step]
    root += (root*direction).sum(-1,keepdims=True)*direction
    denom = (J*Q).sum(1)+1e-7
    x = np.zeros(3*len(R))
    # 並びと行の参照は14回の反復中に変わらない。補正量だけを毎回更新する。
    rows = [(need[u],J[u],Q[u],denom[u]) for u in np.argsort(-need)]
    for _ in range(14):
        changed = False
        for target,j,q,d in rows:
            diff = target-j@x
            if diff>0:
                x += q*(diff/d)
                changed = True
        if not changed: break
    w = x.reshape(-1,3)
    return exp(w*min(1.,.13/max(1e-9,np.max(np.linalg.norm(w,axis=1)))))@R


def _drape_crouch(rig, K, D, P, parent, az, rotations, cuts):
    """両ひざが前へ深く曲がったしゃがみ姿勢だけ、脚回避の前に前列の第2・3節をひざ先へ垂らす。"""
    n, m = K.shape
    front_wt = np.clip(np.cos(az) / .85, 0., 1.) ** .65
    axis = rig.T[K] - rig.H[K]
    ss = lambda a, b, x: (t := np.clip((x - a) / (b - a), 0., 1.)) * t * (3. - 2. * t)
    for begin, end in cuts:
        for f in range(begin, end):
            fwd = D[parent, f, :, 0]
            fn = np.hypot(fwd[0], fwd[1])
            if fn < 1e-6: continue
            fxy = np.array([fwd[0] / fn, fwd[1] / fn, 0.])
            cs = []
            for side in ("L", "R"):
                u, l, ft = [P[rig.i[f"{k}.{side}"], f] for k in ("UpperLeg", "LowerLeg", "Foot")]
                tv, sv = unit(l - u), unit(ft - l)
                th_fwd = float(tv[0] * fxy[0] + tv[1] * fxy[1])
                bend = float(-(tv[0] * sv[0] + tv[1] * sv[1]))
                cs.append(float(ss(.45, .80, th_fwd) * ss(-.05, .35, bend) * ss(-.18, -.45, sv[2])))
            crouch = min(cs)
            if crouch < .02: continue
            for ci in range(n):
                fw = float(front_wt[ci]) * crouch
                if fw < .02: continue
                for j, bl, tz in ((1, .65, -.45), (2, .95, -.95)):
                    if j >= m: continue
                    cur = unit(mv(rotations[ci, j, f], axis[ci, j]))
                    if cur[2] <= tz: continue
                    fx_c = np.sqrt(max(0., 1. - tz * tz))
                    tgt = unit(np.array([fxy[0] * fx_c, fxy[1] * fx_c, tz]))
                    q = between(cur[None], tgt[None])[0]
                    rotations[ci, j, f] = exp(log(q) * (bl * fw)) @ rotations[ci, j, f]


def _initial_frames(begin, end, first, B, original):
    """再生に必要な範囲を先に解く。助走だけの接触もカット全体の平滑化を有効にする。"""
    yield from range(max(begin,first),end)
    if first<=begin or (B[:,:,first:end]!=original[:,:,first:end]).any():
        return
    for f in range(first-1,begin-1,-1):
        yield f
        if (B[:,:,f]!=original[:,:,f]).any(): break


def clear_legs(base, columns, D, P, rotations, cuts, fps, *, keep_from=0):
    """腰から下がる同じ段数の列だけを補正。脚・腰の姿勢、骨長、衣装の原形は変えない。"""
    rig = base.rig
    n = len(columns)
    steps = (columns>=0).sum(1)
    if n<4 or steps.min()<2 or steps.min()!=steps.max(): return
    m = steps[0]
    K = columns[:,:m]
    parent = rig.i["Pelvis"]
    if any(rig.p[k]!=parent for k in K[:,0]): return
    if not np.allclose(rig.T[K[:,:-1]],rig.H[K[:,1:]]): return
    offsets = rig.H[K[:,0]]-rig.H[parent]
    az = np.arctan2(offsets[:,1],offsets[:,0])
    order = np.argsort(az)
    K = K[order]
    az = az[order]
    fabric = _Fabric(base,K,parent)
    if len(fabric.hem)<5: return
    if getattr(base,"cloth_proxy",None):      # 縫った服は肌のすぐ外を通るので、脚の太さを実際の肌から測る
        from ..sew.sway import balls
        centers,radius,fabric.outward = balls(base,D,P)
        fabric.upper_margin = -.006
    else: centers,radius,fabric.outward = _legs(rig,D,P)
    # 反復で変わるのは布だけ。各コマの脚の範囲は全周で共通。
    boxes = list(zip(_boxes(centers,radius,.003),_boxes(centers,radius,fabric.upper_margin)))
    eye = np.eye(n)
    near = .90*eye+sum(w*(np.roll(eye,j,1)+np.roll(eye,-j,1)) for j,w in ((1,.04),(2,.01)))
    spread = np.kron(near,np.diag(np.repeat(np.r_[.5,np.linspace(1.,1.1,m-1)],3)))
    original = rotations[order,:m]
    B = original.copy()
    _drape_crouch(rig, K, D, P, parent, az, B, cuts)
    active = list(cuts)
    # 操作用の1カットだけ、再生に使わない助走の補正を省く。
    # 平滑化1回は前後1コマ、急変の検出と隣への拡張は各周で前後2コマに依存する。
    smooth = max(1,round(.08*fps))
    if len(active)!=1 or not active[0][0]<keep_from<active[0][1]:
        keep_from = 0
    first = max(0,keep_from-smooth-4)
    for sweep in range(4):
        frames = []
        for begin,end in active:
            clip = B[:,:,begin:end]
            if not sweep:
                if first:
                    frames = _initial_frames(begin,end,first,B,original)
                else:
                    frames.extend(range(begin,end))
                continue
            if end-begin<3: continue
            # 初回はカット内で滑らかにし、以後は接触で急に曲がった所だけを解く。
            for _ in range(smooth if sweep==1 else 1):
                velocity = log(clip[:,:,1:]@clip[:,:,:-1].swapaxes(-2,-1))
                change = np.diff(velocity,axis=2)
                use = np.ones(end-begin-2,bool)
                if sweep>1:
                    use = np.linalg.norm(change,axis=-1).max((0,1))>.12
                    use = np.r_[False,use[:-1]]|use|np.r_[use[1:],False]
                ids = np.flatnonzero(use)+1
                clip[:,:,ids] = exp(.24*change[:,:,ids-1])@clip[:,:,ids]
            chosen = begin+ids
            frames.extend(chosen[chosen>=keep_from-2*(3-sweep)] if keep_from else chosen)
        for f in frames:
            start = fabric.offset@D[parent,f].T+P[parent,f]
            R = B[:,:,f].reshape(-1,3,3)
            pleats = np.zeros(0,int)
            for _ in range(16):
                V = start+fabric.L@R.transpose(0,2,1).reshape(-1,3)
                constraints = fabric.angles(R,V,D[parent,f],centers[f],radius[f] if radius.ndim>1 else radius,boxes[f],pleats)
                if constraints is None:
                    more = np.setdiff1d(fabric.folded(R,V,PLEAT),pleats) if sweep else pleats
                    if not len(more): break
                    pleats = np.r_[pleats,more]
                    continue
                R = _project(R,constraints,spread,fabric.axis,m)
            B[:,:,f] = R.reshape(n,m,3,3)
        if not sweep:
            changed = (B!=original).any((0,1,3,4))
            active = [(a,b) for a,b in active if changed[a:b].any()]
            if not active: return
    rotations[order,:m] = B
