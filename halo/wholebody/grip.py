# Copyright (c) 2027 Lida
"""手首に対する5指の接触。距離は m、回転は休止からの回転。"""
import numpy as np
from ..move.tools import between, exp, log, mv, ss, unit, Z
from .contact import closest
from .fingers import DIGITS
from .profile import Profile


def _chain(local):
    r = local.copy()
    for j in (1,2):
        r[...,j,:,:] = r[...,j-1,:,:]@local[...,j,:,:]
    return r


def _relative(r):
    a = r.copy()
    a[...,1:,:,:] = r[...,:-1,:,:].swapaxes(-1,-2)@r[...,1:,:,:]
    return a


class Hand:
    """手首基準で、手の左右をそろえて計算。+X 親指側、+Y 指先、+Z 掌側。"""
    def __init__(self,rig,scale,side,pad=0.):
        if side not in ("L","R") or not 0 < scale < np.inf:
            raise ValueError("左右と人物の倍率を確認してください")
        self.names = [f"{d}{j}.{side}" for d in DIGITS for j in (1,2,3)]
        self.wrist = "Hand."+side
        if any(n not in rig.i for n in self.names+[self.wrist]):
            raise ValueError("手と5指の各3節が必要です")
        self.flip = np.diag([1.,1. if side=="L" else -1.,-1.])
        self.origin = rig.H[rig.i[self.wrist]]
        self.scale = scale
        k = np.array([rig.i[n] for n in self.names]).reshape(5,3)
        h = self.rest(rig.H[k])
        self.a = h[:,0]
        self.v = np.diff(np.concatenate((h,self.rest(rig.T[k[:,2]])[:,None]),1),axis=1)
        length = np.linalg.norm(self.v,axis=-1)
        if not np.all(np.isfinite(length)&(length>1e-6)):
            raise ValueError("指節に長さが必要です")
        # 指の間の水かきは除く。付け根が近い素体では休止時に重ならない太さまで。
        self.radius = length.sum(1)[:,None]*np.array([[.109,.091,.079]]+[[.105,.093,.080]]*4)
        i,j = np.triu_indices(15,1)
        self.i,self.j = i[i//3!=j//3],j[i//3!=j//3]
        fat = self.radius.ravel()+pad
        self.limit = np.minimum(fat[self.i]+fat[self.j],self.distance(np.tile(np.eye(3),(1,5,3,1,1)))[0]-.00005)

    def rest(self,v):
        return (v-self.origin)@self.flip*self.scale

    def points(self,r):
        v = mv(r,self.v)
        end = self.a[:,None,:]+np.cumsum(v,axis=-2)
        return end-v,end

    def distance(self,r):
        a,b = self.points(r)
        a[:,:,0] += .36*(b[:,:,0]-a[:,:,0])
        a,b = a.reshape(-1,15,3),b.reshape(-1,15,3)
        i,j = self.i,self.j
        x,y = closest(a[:,i],b[:,i],a[:,j],b[:,j])
        return np.linalg.norm(x-y,axis=-1)

    def read(self,G):
        w = G[self.wrist]
        r = []
        for k,n in enumerate(self.names):
            parent = w if k%3==0 else r[-1]
            r.append(G.get(n,parent))
        a = w[:,None].swapaxes(-1,-2)@np.stack(r,axis=1)
        return self.flip@a.reshape(len(w),5,3,3,3)@self.flip

    def write(self,G,r,changed):
        out = G.copy()
        w = G[self.wrist]
        a = w[:,None]@self.flip@r.reshape(len(w),15,3,3)@self.flip
        for k,n in enumerate(self.names):
            parent = w if k%3==0 else out[self.names[k-1]]
            out[n] = np.where(changed[:,k//3,None,None],a[:,k],G.get(n,parent))
        return out

    def separate(self,r):
        """衝突した組の開きを戻す。必要に応じて周りの指を広げ、最後に曲げも縮める。"""
        before = self.limit-self.distance(r)
        fixed = r.copy()
        changed = np.zeros(r.shape[:2],bool)
        for _ in range(5):
            f,p = np.nonzero(self.limit-self.distance(fixed)>1.e-8)
            if not len(f):
                break
            rows = np.unique(f)
            affected = np.zeros_like(changed)
            affected[f,self.i[p]//3] = affected[f,self.j[p]//3] = True
            changed |= affected
            mask = changed[rows]
            # まず掌の面内の寄せだけを抜く。下の節の相対回転を維持。
            old = fixed[rows]
            v = mv(old[:,:,0],self.v[:,0])
            yaw = np.arctan2(v[...,0],v[...,1])-np.arctan2(self.v[:,0,0],self.v[:,0,1])
            safe = exp(Z*yaw[...,None])[:,:,None]@old
            safe[:,0] = np.eye(3)
            safe = np.where(mask[...,None,None,None],safe,old)
            # 休止の幅でも根元が寄る組は、指を少し扇状に広げて曲げを残す。
            bad = (self.distance(safe)<self.limit).any(1)
            if bad.any():
                fan = np.radians([0.,-4.5,-1.5,1.5,4.5])
                spread = exp(Z*fan[:,None])[:,None]@old[bad]
                spread[:,0] = safe[bad,0]
                safe[bad] = spread
                mask[bad,1:] = True
                changed[rows[bad],1:] = True
                bad = (self.distance(safe)<self.limit).any(1)
            safe[bad] = np.where(mask[bad,...,None,None,None],np.eye(3),old[bad])
            local = _relative(safe)
            delta = log(local.swapaxes(-1,-2)@_relative(old))
            lo,hi = np.zeros(len(rows)),np.ones(len(rows))
            for _ in range(14):
                mid = (lo+hi)*.5
                test = _chain(local@exp(delta*mid[:,None,None,None]))
                ok = (self.distance(test)>=self.limit).all(1)
                lo,hi = np.where(ok,mid,lo),np.where(ok,hi,mid)
            fixed[rows] = _chain(local@exp(delta*lo[:,None,None,None]))
        return fixed,changed,before

    def result(self,G,r,changed,before,*,pose=False):
        depth = self.limit-self.distance(r)
        report = dict(before_mm=float(max(0.,before.max())*1000),
                      after_mm=float(max(0.,depth.max())*1000),
                      corrected=np.flatnonzero(changed.any(1)).tolist(),
                      review=np.flatnonzero(depth.max(1)>1.e-6).tolist())
        report["pairs"] = {}
        for i,j in zip(*np.triu_indices(5,1)):
            cols = (self.i//3==i)&(self.j//3==j)
            pre = before[:,cols].max(1)
            post = depth[:,cols].max(1)
            if max(pre.max(),post.max())>1.e-8:
                report["pairs"][DIGITS[i]+"-"+DIGITS[j]] = dict(
                    frame=int(pre.argmax()),before_mm=float(max(0.,pre.max())*1000),
                    after_mm=float(max(0.,post.max())*1000))
        return self.write(G,r,np.ones_like(changed) if pose else changed),report


def separate(rig,G,scale,side):
    """任意の動作で指の交差を直した別案と残りを返す。"""
    hand = Hand(rig,scale,side)
    return hand.result(G,*hand.separate(hand.read(G)))


class HandSurface:
    """手首を原点とした5指と掌の肌。左右をそろえた座標。"""
    def __init__(self,hand,surface):
        self.hand = hand
        # 手と指のスキニングを行列積にまとめる。手首寄りの他の骨は掌と一緒に動かす。
        names = hand.names+[hand.wrist]
        W = np.stack([surface.W.get(n,np.zeros(len(surface.V))) for n in names],axis=1)
        use = W.sum(1)>.5
        w = W[use]
        v = hand.rest(surface.V[use])
        w[:,-1] += 1.-w.sum(1)
        label = w.argmax(1)//3
        self.groups = [np.flatnonzero(label==k) for k in range(6)]
        if not all(len(g) for g in self.groups):
            raise ValueError("5指と掌を含む肌の部品を指定してください")
        # 柄の軸に垂直な平面へ投影。頂点間で丸棒を割る辺も検査する。
        ids = np.full(len(W),-1)
        ids[use] = np.arange(len(w))
        tri = ids[surface.T]
        self.tri = tri[tri.min(1)>=0]
        self.label = label
        edges = np.concatenate([tri[:,[k,k-1]] for k in range(3)])
        edges = np.unique(np.sort(edges[edges.min(1)>=0],1),axis=0)
        self.edges = edges.T
        self.edge_groups = [np.flatnonzero((label[edges]==k).any(1)) for k in range(6)]
        # ある節の回転は、その節の点と子孫の付け根を動かす。
        t = hand.v
        h = hand.a[:,None]+t.cumsum(1)-t
        weights = w[:,:15].reshape(len(w),5,3)
        children = weights[:,:,::-1].cumsum(2)[:,:,::-1]-weights
        coeff = weights[...,None]*(v[:,None,None]-h)+children[...,None]*t
        self.coeff = coeff.reshape(len(w),45)
        self.base = weights.sum(2)@hand.a+w[:,-1,None]*v

    def vertices(self,r):
        return self.base+self.coeff@r.swapaxes(-1,-2).reshape(-1,45,3)

    def opened(self):
        r = np.tile(np.eye(3),(5,3,1,1))
        r[0,0] = between(self.hand.v[0,0],np.array([.82,.08,.55]))
        return r


class Handle(HandSurface):
    """手に沿って動く、掌を横切る一定断面の柄。肌の重みから接近量を求める。"""
    def __init__(self,hand,surface,radius,center,outline=None,glove_mm=0.):
        super().__init__(hand,surface)
        palm = np.linalg.norm(hand.a[2])
        self.profile = Profile(radius,outline)
        if not 0 <= glove_mm < np.inf:
            raise ValueError("手袋の厚みは0以上の有限値です")
        self.glove = glove_mm*.001
        if center is not None and np.shape(center)!=(3,):
            raise ValueError("柄の中心と半径を確認してください")
        self.center = np.array([0.,.99*palm,self.profile.depth+self.glove+.235*palm]) if center is None else hand.flip@np.asarray(center,float)
        if not np.isfinite(self.center).all():
            raise ValueError("柄の中心と半径を確認してください")
        # 小指側の低い掌では、付け根の並びに合わせて柄を傾ける。
        self.axis = unit(np.array([hand.a[1,0]-hand.a[4,0],0.,hand.a[1,2]-hand.a[4,2]]))
        self.plane = np.stack(([0.,1.,0.],np.cross(self.axis,[0.,1.,0.])),1)
        if center is None:
            gap = self.gaps(_chain(self.opened())[None])[0].min()
            if gap < .0033:
                self.center += self.plane[:,1]*(.0033-gap)

    def seat(self):
        """掌と指で支えるため、手首側へ寄せてから肌との間隔を調整。"""
        self.center[1] -= .14*np.linalg.norm(self.hand.a[2])
        opened = _chain(self.opened())[None]
        for _ in range(6):
            gap = self.gaps(opened)[0].min()
            self.center -= self.plane[:,1]*(gap-.0005)

    def gaps(self,r,contacts=False):
        if len(r)>16:
            batches = [self.gaps(r[i:i+16],contacts) for i in range(0,len(r),16)]
            if contacts:
                return tuple(np.concatenate(a) for a in zip(*batches))
            return np.concatenate(batches)
        mat = (r.swapaxes(-1,-2)@self.plane).reshape(-1,45,2)
        x = (self.base-self.center)@self.plane+self.coeff@mat
        a,b = self.edges
        d,e,t = self.profile.nearest(x,a,b)
        near = [np.minimum(d[:,g].min(1),e[:,h].min(1,initial=np.inf))
                for g,h in zip(self.groups,self.edge_groups)]
        gap = np.stack(near,axis=1)-self.glove
        if not contacts:
            return gap
        # 断面への投影で失った柄の軸方向の位置を、同じ辺・同じ比率で復元。
        pos = self.vertices(r)
        f = np.arange(len(r))
        pts = []
        for g,h in zip(self.groups,self.edge_groups):
            i = g[d[:,g].argmin(1)]
            y = pos[f,i]
            if h.size:
                j = h[e[:,h].argmin(1)]
                p,q = pos[f,a[j]],pos[f,b[j]]
                y = np.where((e[f,j]<d[f,i])[:,None],p+(q-p)*t[f,j,None],y)
            pts.append(y)
        y = np.stack(pts,axis=1)
        n = self.profile.normal((y-self.center)@self.plane)@self.plane.T
        at = y-(gap+self.glove)[...,None]*n
        return gap,at@self.hand.flip,n@self.hand.flip

    def target(self):
        """近い節から順に、柄に当たる直前まで曲げる。残る節は独立に進める。"""
        hand = self.hand
        axes = unit(np.cross(hand.v,Z))
        want = axes*np.radians([89.,109.,76.])[None,:,None]
        # 母指は他の4本と反対から掌へ回す。各節の狙いは手首に対する方向。
        aim = np.array([[.62,.37,.70],[.07,.9,.45],[-.20,.82,-.53]])
        want[0] = log(_relative(between(hand.v[0],aim)))
        opened = self.opened()
        want = log(opened.swapaxes(-1,-2)@exp(want))
        a = np.zeros_like(want)
        room = self.gaps(_chain(opened)[None])[0,:5]
        reserve = np.minimum(np.array([.003,.0028,.00016])[:,None],
                             .00016+np.maximum(room-.00016,0.)*np.array([[.74],[.55],[0.]]))
        for j in range(3):
            def test(u):
                b = a.copy()
                b[:,j] = want[:,j]*u[:,None]
                return self.gaps(_chain(opened@exp(b))[None])[0,:5] >= reserve[j]
            lo,hi = np.zeros(5),np.ones(5)
            for _ in range(14):
                mid = (lo+hi)*.5
                ok = test(mid)
                lo,hi = np.where(ok,mid,lo),np.where(ok,hi,mid)
            a[:,j] = want[:,j]*lo[:,None]
        result = opened@exp(a)
        # 指が長く、細い柄の向こうへ母指の先が抜けた場合は、手前に巻き戻す。
        if self.gaps(_chain(result)[None])[0,0]>.0005:
            best = result.copy()
            gap = self.gaps(_chain(result)[None])[0,0]
            for angle in np.linspace(.01,.4,40):
                trial = result.copy()
                trial[0,0] = exp(np.array([-angle,0.,0.]))@result[0,0]
                d = self.gaps(_chain(trial)[None])[0,0]
                if .00012<=d<gap:
                    best,gap = trial,d
            result = best
        return result


def grasp(rig,G,scale,side,*,surface,close,radius=None,center=None,outline=None,glove_mm=0.,seat=False):
    """close は各コマの握り量0〜1。center は手首からの骨格座標 m。"""
    hand = Hand(rig,scale,side,pad=glove_mm*.001)
    obj = Handle(hand,surface,radius,center,outline,glove_mm)
    if seat and center is None:
        obj.seat()
    drive = np.asarray(close,float)
    if not drive.size or drive.shape!=(len(G[hand.wrist]),) or not np.all((drive>=0.)&(drive<=1.)):
        raise ValueError("握り量は各コマ0〜1です")
    origin = obj.opened()
    target = obj.target()
    if seat and center is None:
        # 母指の回転で掌の肌も動く。開いた形の余白を守りながら閉じた形で置き直す。
        gap = obj.gaps(_chain(target)[None])[0,-1]
        move = np.clip(gap-.00046,-.002,.00035)
        if abs(move)>.00002:
            obj.center -= obj.plane[:,1]*move
            target = obj.target()
    # 小指側から閉じ、親指を回す。末節の曲げは中節より遅らせる。
    delay = np.array([.17,.12,.07,.03,0.])[:,None]+[0.,.05,.11]
    u = ss(delay,.68+delay,drive[:,None,None])
    r = _chain(origin@exp(log(origin.swapaxes(-1,-2)@target)*u[...,None]))
    r,changed,before = hand.separate(r)
    out,report = hand.result(G,r,changed,before,pose=True)
    dist,at,normal = obj.gaps(r,True)
    gap = dist*1000
    report.update(plane=(hand.flip@obj.plane).tolist(),glove_mm=float(glove_mm),
                  outline_m=None if outline is None else obj.profile.vertices.tolist(),
                  point_m=at.tolist(),normal=normal.tolist())
    report.update(center_m=(hand.flip@obj.center).tolist(),radius_m=radius,axis=(hand.flip@obj.axis).tolist(),
                  gap_mm={d:g.tolist() for d,g in zip((*DIGITS,"Hand"),gap.T)})
    bad = (gap.min(1)<-.001)|((drive==1.)&(gap[:,:5].max(1)>1.))
    report["review"] = sorted(set(report["review"])|set(np.flatnonzero(bad).tolist()))
    return out,report
