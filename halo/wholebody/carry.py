# Copyright (c) 2027 Lida
"""1本の有限長の丸棒を片手または両手で支える。座標は骨格の向き、単位は m, kg, s。"""
import numpy as np
from scipy.optimize import linprog

from ..move.tools import exp,log,unit,ss
from ..physics.world import RigidWorld
from ..physics.shapes import mat_to_quat,quat_to_mat
from .dynamics import UPWARD
from .fingers import DIGITS
from .skeleton import skew


def allocate(points,normals,owner,limits,mu,required,radius,response,axis=None):
    """物に加える力。両手の法線力上限を別々に守り、合力と重心まわりのトルクを合わせる。"""
    u = unit(np.cross(normals,np.eye(3)[np.abs(normals).argmin(1)]))
    v = np.cross(normals,u)
    angle = np.arange(12)[:,None]*(np.pi/6)
    # 各接触で接平面内の12方向。正の係数の和がその点での法線力。
    tangent = u[:,None]*np.cos(angle)+v[:,None]*np.sin(angle)
    budget = (np.arange(len(limits))[:,None]==owner).repeat(12,axis=1).astype(float)
    target = required.copy()
    target[3:] /= radius
    for sliding,coef in enumerate(mu):
        rays = -normals[:,None]+coef*tangent
        torque = np.cross(points[:,None],rays)/radius
        A = np.concatenate((rays,torque),axis=2).reshape(-1,6).T
        n = A.shape[1]
        if not sliding:
            # まず負担率の高い方を軽くする。余分な締めつけは避ける。
            C = np.column_stack((budget,-limits))
            obj = np.r_[np.full(n,.0001/max(1.,limits.sum())),1.]
            sol = linprog(obj,A_ub=C,b_ub=np.zeros(len(limits)),
                          A_eq=np.column_stack((A,np.zeros(6))),b_eq=target,
                          bounds=[(0.,None)]*n+[(0.,1.)],method="highs")
        else:
            # 軸に沿って滑る棒では、横ずれと回転を抑えたまま出せる制動力を先に探す。
            # 摩擦と握力の上限内で釣り合わなければ、傾きも自由に解く。
            axial = 0. if axis is None else target[:3]@axis
            if abs(axial)>.999*np.linalg.norm(target[:3]) and np.linalg.norm(target[3:])<1.e-5:
                free = np.r_[np.sign(axial)*axis,np.zeros(3)]
                guide = linprog(np.r_[np.full(n,1.e-8),1.],
                                A_ub=np.column_stack((budget,np.zeros(len(limits)))),b_ub=limits,
                                A_eq=np.column_stack((A,free)),b_eq=target,
                                bounds=[(0.,None)]*n+[(0.,abs(axial))],method="highs")
                if guide.success and guide.x[-1]<abs(axial)-1.e-7:
                    weights = guide.x[:n]
                    return (rays*weights.reshape(-1,12,1)).sum(1),budget@weights,True
            # 手の中での相対速度と残る回転を最小化。片手だけで支えるときは
            # その手を支点に回る成分と、柄が手をすり抜ける成分を区別する。
            A,target = response@A,response@target
            cols = 2*len(target)
            eye = np.eye(len(target))
            obj = np.r_[np.full(n,1.e-7),np.ones(cols)]
            sol = linprog(obj,A_ub=np.pad(budget,((0,0),(0,cols))),b_ub=limits,
                          A_eq=np.column_stack((A,eye,-eye)),b_eq=target,method="highs")
        if sol.success:
            weights = sol.x[:n]
            return (rays*weights.reshape(-1,12,1)).sum(1),budget@weights,bool(sliding)
    raise ArithmeticError("柄の接触力を計算できません")


def series(value,F,name):
    a = np.asarray(value,float)
    if a.shape not in ((),(F,)) or not np.isfinite(a).all() or np.any(a<0):
        raise ValueError(f"{name} は0以上の有限値か各コマの列です")
    return np.broadcast_to(a,(F,))


def track(hands,fps,*,kg,length,friction,squeeze_N,kinetic=None,offset=0.,floor=0.,
          velocity=(0.,0.,0.),spin=(0.,0.,0.),guide=None):
    """hands[左右] = (手首位置 m, 回転, grasp の記録, 握り量)。初期姿勢から動かす。
    length は丸い両端を含む全長。offset は両手の中点から最初の手の軸方向へのずれ。
    """
    if not hands or set(hands)-{"L","R"}:
        raise ValueError("左右の手を指定してください")
    sides = sorted(hands)
    # 握り直しの指定がある手だけ、失った時刻から棒の横ずれを抑える。
    guide = {} if guide is None else guide
    if not isinstance(guide,dict) or set(guide)-set(sides) or any(not 0.<=t<np.inf for t in guide.values()):
        raise ValueError("案内する手と開始時刻を確認してください")
    guide_at = np.array([guide.get(s,np.inf) for s in sides])
    F = len(hands[sides[0]][0])
    kinetic = friction*.8 if kinetic is None else kinetic
    if (F<2 or not 0 < fps < np.inf or not 0 < kg < np.inf or not 0<=kinetic<=friction<np.inf
            or not np.isfinite([offset,floor,length]).all()):
        raise ValueError("把持物の質量、摩擦、長さ、時刻を確認してください")
    for value in (velocity,spin):
        if np.shape(value)!=(3,) or not np.isfinite(value).all():
            raise ValueError("初速度と角速度は3成分の有限値です")
    radius = hands[sides[0]][2]["radius_m"]
    if radius is None or not 0 < radius < length/2:
        raise ValueError("同じ半径の丸棒と、直径を超える全長が必要です")
    half = length/2-radius
    if isinstance(squeeze_N,dict) and set(squeeze_N)!=set(sides):
        raise ValueError("握力上限は指定した手ごとに与えてください")
    wrist,rot,c,axes,at,gaps,limit,drives = [],[],[],[],[],[],[],[]
    for side in sides:
        p,R,q,close = hands[side]
        if q["radius_m"]!=radius or np.shape(R)!=(F,3,3) or np.shape(p)!=(F,3):
            raise ValueError("左右で同じ径とコマ数が必要です")
        wrist.append(p)
        rot.append(R)
        c.append(q["center_m"])
        axes.append(q["axis"])
        at.append(q["point_m"])
        gaps.append(np.stack([q["gap_mm"][n] for n in (*DIGITS,"Hand")],axis=1))
        cap = squeeze_N[side] if isinstance(squeeze_N,dict) else squeeze_N
        limit.append(series(cap,F,"握力上限"))
        drives.append(series(close,F,"握り量"))
    wrist,rot,c,axes,at,gaps,limit,drives = map(np.asarray,(wrist,rot,c,axes,at,gaps,limit,drives))
    if any(not np.isfinite(a).all() for a in (wrist,rot,c,axes,at,gaps)) or np.any(drives>1.):
        raise ValueError("手首、接触点と握り量を確認してください")
    N = len(sides)
    dirs = np.einsum("nij,nj->ni",rot[:,0],axes)
    centers = wrist[:,0]+np.einsum("nij,nj->ni",rot[:,0],c)
    axis = unit(np.where((dirs@dirs[0]<0)[:,None],-dirs,dirs).mean(0))
    center = centers.mean(0)+offset*axis
    if (np.linalg.norm(np.cross(centers-center,axis),axis=1).max()>.003
            or np.abs(dirs@axis).min()<.995 or np.abs((centers-center)@axis).max()>half):
        raise ValueError("最初の手の位置と向きを同じ丸棒に合わせてください")
    if center[2]-half*abs(axis[2])-radius<floor-1.e-9:
        raise ValueError("棒の最初の位置を床より上にしてください")
    side_axis = unit(np.cross(axis,np.eye(3)[np.abs(axis).argmin()]))
    basis = np.stack((axis,side_axis,np.cross(axis,side_axis)),axis=1)
    steps = max(1,int(np.ceil(120./fps)))
    dt = 1./(steps*fps)
    world = RigidWorld(dt=dt,gravity=-UPWARD,slop=.00002,sleep_enabled=False)
    world.add_plane(offset=floor,restitution=.12,friction=.55)
    rod = world.add_capsule(radius,half,center,kg,axis=(1.,0.,0.),rot=mat_to_quat(basis),
                            vel=velocity,ang_vel=spin,restitution=.12,friction=.55)
    pos,V,Q,L = [],[],[],[]
    force = np.zeros((F-1,N,6,3))
    moment = np.zeros((F-1,N,3))
    normal = np.zeros((F-1,N))
    events = []
    active = np.zeros((F-1,N),bool)
    misfit = set()
    # 一度支えた手だけを対象とし、持つ前の空振りと滑り始めを分ける。
    holding = np.zeros(N,bool)
    stable = np.ones_like(active)
    loss = np.full((F-1,N),-1.)
    def record():
        pos.append(rod.pos.copy())
        V.append(rod.vel.copy())
        Q.append(quat_to_mat(rod.rot))
        L.append(rod.inertia_world()@rod.ang_vel)
    record()
    for f in range(F-1):
        p0 = wrist[:,f]
        dp = (wrist[:,f+1]-p0)/steps
        dr = log(rot[:,f+1]@rot[:,f].swapaxes(1,2))/steps
        twist = exp(dr)
        states = set()
        for step in range(steps):
            t = step/steps
            p = p0+step*dp
            R = exp(dr*step)@rot[:,f]
            lerp = lambda a:a[:,f]*(1.-t)+a[:,f+1]*t
            grip = lerp(limit)*ss(.88,1.,lerp(drives))
            axis = quat_to_mat(rod.rot)[:,0]
            world_pts = p[:,None]+lerp(at)@R.swapaxes(1,2)
            arm = world_pts-rod.pos
            along = arm@axis
            radial = arm-along[...,None]*axis
            gap = lerp(gaps)
            valid = (gap>=-.001)&(gap<=.75)
            valid &= (np.abs(along)<=half)&(np.abs(np.linalg.norm(radial,axis=2)-radius)<.003)
            grasped = valid[:,0]&(valid[:,1:5].sum(1)>=2)&(grip>0.)
            use = valid&grasped[:,None]
            idx,digit = np.nonzero(use)
            active[f] |= grasped
            supported = np.zeros(N,bool)
            if len(idx):
                # 手首の微小な移動を、現在の棒の重心で測る。手を離す瞬間に重心を飛ばさない。
                delta = rod.pos-p
                advance = dp+np.einsum("nij,nj->ni",twist,delta)-delta
                target_v = advance[grasped].mean(0)/dt
                target_w = dr[grasped].mean(0)/dt
                I = rod.inertia_world()
                demand = np.r_[kg*(UPWARD+(target_v-rod.vel)/dt),I@(target_w-rod.ang_vel)/dt]
                points = arm[use]
                B = kg*radius*rod.inv_inertia_world()
                anchors = (p+np.einsum("nij,nj->ni",R,c)-rod.pos)[grasped]
                response = np.vstack([np.c_[np.eye(3),-skew(a)@B] for a in anchors]
                                     +[np.c_[np.zeros((3,3)),radius*B]])
                guided = np.any(guide_at[grasped]<=(f+t)/fps)
                # 制動中はまだ静止摩擦で支えられない。指が閉じても、手の位置で
                # 棒との相対速度が残る刻みを「保持が戻った」と数えない。
                sliding = np.zeros(N,bool)
                if guided:
                    # 積分前の棒の速度に、同じ刻みを終えた手の速度を合わせる。
                    # 次の移動量と比べると、握ったままの加減速まで滑りになる。
                    v,w0 = last_dp if step==0 and f else (dp,dr)
                    hand_v = v[grasped]/dt+np.cross(w0[grasped]/dt,anchors+rod.pos-p[grasped])
                    rel = rod.vel+np.cross(rod.ang_vel,anchors)-hand_v
                    sliding[grasped] = np.linalg.norm(rel,axis=1)>.01
                coef = kinetic if sliding.any() else friction
                result,effort,slip = allocate(points,unit(radial[use]),idx,grip,
                                             (coef,kinetic),demand,radius,response,axis if guided else None)
                stable[f] &= ~sliding
                force[f,idx,digit] += result/steps
                np.add.at(moment[f],idx,np.cross(world_pts[use]-p[idx],result)/steps)
                normal[f] += effort/steps
                if not slip:
                    supported = grasped & (effort>1.e-5)
                rod.force += result.sum(0)
                rod.torque += np.cross(points,result).sum(0)
                states.add("slip" if slip else "hold")
            else:
                states.add("free")
            loss[f,holding & ~supported & (loss[f]<0.)] = (f+t)/fps
            stable[f] &= supported
            holding = supported
            if np.any((grip>0.)&~grasped):
                misfit.add(f)
            # 空中は世界座標の角運動量を保持する。衝突時はエンジンの衝撃量を優先。
            angular = rod.inertia_world()@rod.ang_vel+rod.torque*dt
            world.step()
            bottom = floor+radius+half*abs(quat_to_mat(rod.rot)[2,0])
            if rod.pos[2]<bottom:
                rod.pos[2] = bottom
                states.add("floor")
            if world.last_contacts:
                states.add("floor")
            else:
                rod.ang_vel[:] = rod.inv_inertia_world()@angular
        last_dp = dp,dr
        events.append(sorted(states))
        record()
    return dict(sides=sides,kg=float(kg),length_m=float(length),radius_m=float(radius),
                position_m=np.array(pos),rotation=np.array(Q),velocity=np.array(V),angular_momentum=np.array(L),
                digit_N=force,reaction_N=-force.sum(2),reaction_Nm=-moment,squeeze_N=normal,
                active=active,stable=stable,loss_s=loss,events=events,missed=sorted(misfit))


def clearance(obj,pose,p,R,data):
    """移動後の有限長の軸線分と、手の肌の辺を比較。手袋は等厚。"""
    from .contact import closest
    h = obj.hand
    r = h.read(pose)
    half = data["length_m"]*.5-data["radius_m"]
    axis = data["rotation"][:,:,0]*half
    center = data["position_m"]
    a,b = obj.edges
    gaps = []
    for i in range(0,len(r),8):
        k = slice(i,i+8)
        v = obj.base+obj.coeff@r[k].swapaxes(-1,-2).reshape(-1,45,3)
        v = v@h.flip@R[k].swapaxes(1,2)+(p[k]-center[k])[:,None]
        d = axis[k,None]
        x,y = closest(v[:,a],v[:,b],-d,d)
        gaps.append(np.linalg.norm(x-y,axis=-1).min(1))
    return (np.concatenate(gaps)-data["radius_m"]-obj.glove)*1000.


class WristConstraint:
    """手の目標3点と、手首にかかる力と回転を全身の求解に渡す。"""
    def sample(self,u):
        t = np.arange(len(self.reference))
        self.goal = np.stack([np.interp(u,t,col) for col in self.reference.reshape(len(t),-1).T],
                             axis=1).reshape(len(u),-1,3)
        # 第 f コマの力は [f,f+1) の平均。終点には最後の刻みを使う。
        i = np.minimum(u.astype(int),len(t)-2)
        self.F = -self.data["reaction_N"][i]
        self.M = -self.data["reaction_Nm"][i]
        follow = np.stack([np.interp(u,t,a) for a in self.follow.T],axis=1)
        self.use = np.repeat(follow,3,axis=1)

    def apply(self,st,want):
        for side,k in enumerate(self.seg[::3]):
            j = np.flatnonzero(self.b.path[k])
            f = self.F[:,side,None]
            st.force[:,j] += f
            st.tau[:,j] += self.M[:,side,None]+np.cross(st.x[:,k,None]-st.x[:,j],f)
            if want:
                st.slope[1][1][:,j] -= skew(f)@(st.X[:,k,None]-st.X[:,j])

    def rows(self,st,want):
        y = st.points(self.seg,self.local)
        weight = self.use[...,None]/np.repeat(self.tolerance,3)[None,:,None]
        cost = ((y-self.goal)*weight).reshape(len(y),-1)
        J = None
        if want:
            J = (st.point_slopes(self.seg,y)*weight[...,None]).reshape(len(y),-1,st.X.shape[-1])
        return cost,J


class Carried(WristConstraint):
    """棒の軌道を手のお手本から計算。接触中の位置・向きと手首への反力を全身へ渡す。"""
    def __init__(self,b,D,P,poses,grips,fps,spec):
        hands = {}
        seg,loc = [],[]
        for s in sorted(poses):
            h = "Hand."+s
            i = b.rig.i[h]
            q = poses[s][1]
            hands[s] = (P[i]*b.k,D[i],q,grips[s]["close"])
            # 断面の中心、軸方向、掌側の3点で回転も保つ。
            c = np.array(q["center_m"])
            seg.extend([b.i[h]]*3)
            loc.extend([c,c+.06*np.array(q["axis"]),c+.06*np.array(q["plane"])[:,1]])
        from .grip import Hand,Handle,grasp
        from .regrip import response,assess,relax
        options = dict(spec)
        release = options.pop("auto_release",True)
        if not isinstance(release,bool):
            raise ValueError("auto_release は真偽値です")
        self.models = {}
        for s,(_,_,q,_) in hands.items():
            if q["radius_m"] is None:
                raise ValueError("共通の物体には丸棒を指定してください")
            self.models[s] = Handle(Hand(b.rig,b.k,s),grips[s]["surface"],q["radius_m"],
                                    q["center_m"],glove_mm=q["glove_mm"])
        def set_close(s,close):
            p,R,_,_ = hands[s]
            kw = dict(grips[s],close=close)
            kw.setdefault("seat",True)
            rest = {"Hand."+s:np.broadcast_to(np.eye(3),R.shape)}
            poses[s] = grasp(b.rig,rest,b.k,s,**kw)
            hands[s] = p,R,poses[s][1],close

        from .pursuit import settings,follow
        requested = options.pop("regrip",{})
        if not isinstance(requested,dict) or set(requested)-set(hands):
            raise ValueError("握り直す手を grips から選んでください")
        attempts = {}
        pursuit = {}
        self.offsets = {s:np.zeros_like(p) for s,(p,_,_,_) in hands.items()}
        if requested:
            initial = track(hands,fps,**options)
            for j,s in enumerate(initial["sides"]):
                if s not in requested:
                    continue
                cfg = requested[s]
                if not isinstance(cfg,dict) or set(cfg)-{"window","delay","duration","pursuit"}:
                    raise ValueError("握り直しは window、delay、duration、pursuit で指定します")
                cfg = dict(cfg)
                if "pursuit" in cfg:
                    pursuit[s] = settings(cfg.pop("pursuit"))
                close,row = response(hands[s][3],initial["loss_s"][:,j],fps,**cfg)
                if row is not None:
                    attempts[s] = row
                    set_close(s,close)
            options["guide"] = {s:row["loss_s"] for s,row in attempts.items()}
            if pursuit.keys() & attempts.keys():
                baseline = track(hands,fps,**options)
                assess(baseline,attempts,fps)
                for s,params in pursuit.items():
                    if s not in attempts:
                        continue
                    row = attempts[s]
                    duration = requested[s].get("duration",.1)
                    offset,info = follow(row,hands[s],baseline,fps,duration,**params)
                    row["pursuit"] = info
                    self.offsets[s] = offset
                    p,R,q,drive = hands[s]
                    hands[s] = p+offset,R,q,drive

        # 制作時の先読み。棒が掌から外れるとき、指を突き抜ける前に開く。
        # 変更した手の接触点で両手の反力と落下開始を毎回解き直す。
        adjusted = {}
        for trial in range(4):
            self.data = track(hands,fps,**options)
            gaps = {s:clearance(self.models[s],poses[s][0],p,R,self.data)
                    for s,(p,R,_,_) in hands.items()}
            if not release or trial==3:
                break
            changed = False
            assess(self.data,attempts,fps)
            for s,(p,R,_,drive) in hands.items():
                if s in attempts and gaps[s].min()>=-.001:
                    loose = relax(attempts[s],drive,gaps[s],fps)
                    if loose is not None:
                        set_close(s,loose)
                        changed = True
                        continue
                bad = np.flatnonzero((gaps[s]<-.001)&(np.asarray(drive)>0.))
                if not len(bad):
                    continue
                f = int(bad[0])
                t = np.arange(len(p))/fps
                start = f/fps-.08
                if s in adjusted and adjusted[s][1]>=f:
                    start = min(start,adjusted[s][0]-.5/fps)
                # 開き切るまでの一回の握りだけを変更。
                end = f+next(iter(np.flatnonzero(np.asarray(drive)[f:]==0.)),len(p)-f)
                close = np.array(drive,float)
                opened = np.flatnonzero(close[:f]==0.)
                begin = opened[-1]+1 if len(opened) else 0
                close[begin:end] = np.minimum(close[begin:end],1.-ss(start,start+.12,t[begin:end]))
                if np.array_equal(close,drive):
                    continue
                adjusted[s] = start,end
                set_close(s,close)
                changed = True
            if not changed:
                break
        assess(self.data,attempts,fps)
        self.data["close"] = {s:np.asarray(row[3]).tolist() for s,row in hands.items()}
        self.data["adjusted"] = sorted(adjusted)
        self.poses = poses
        self.follow = 1.-ss(4.,45.,np.stack(list(gaps.values()),axis=1))
        self.tolerance = np.full(len(hands),.0005)
        for j,s in enumerate(hands):
            if self.offsets[s].any():
                # 追いかけて届かない場合にも腕を突然元へ戻さない。
                self.follow[:,j] = np.maximum(self.follow[:,j],ss(0.,.015,np.linalg.norm(self.offsets[s],axis=1)))
                self.tolerance[j] = .00016
        self.seg,self.local = np.array(seg),np.array(loc)
        self.b = b
        i = b.bone[self.seg]
        self.reference = (P[i]*b.k+np.einsum("nfij,nj->nfi",D[i],self.local)).transpose(1,0,2)
        self.wrist = {s:P[b.rig.i["Hand."+s]]*b.k for s in hands if self.offsets[s].any()}
        self.reference += np.repeat(np.stack(list(self.offsets.values()),axis=1),3,axis=1)

    def report(self,x):
        y = x.fine["st"].points(self.seg,self.local)
        gap = (np.linalg.norm(y-self.goal,axis=2)*self.use).max(1)*1000.
        out = {key:v.tolist() if isinstance(v,np.ndarray) else v for key,v in self.data.items()}
        out["drift_mm"] = float(gap.max())
        review = set(out["missed"])|set((np.flatnonzero(gap>1.)//x.step).tolist())
        from copy import deepcopy
        from .pursuit import verify
        out["regrip"] = deepcopy(self.data["regrip"])
        out["gap_mm"] = {}
        D,P = self.b.rig.fk(x.G,x.pelvis)
        for s,obj in self.models.items():
            i = self.b.rig.i["Hand."+s]
            g = clearance(obj,self.poses[s][0],P[i]*self.b.k,D[i],self.data)
            out["gap_mm"][s] = g.tolist()
            review.update(np.flatnonzero(g<-.001).tolist())
            if s in self.wrist:
                displacement = P[i]*self.b.k-self.wrist[s]
                center = P[i]*self.b.k+D[i]@self.poses[s][1]["center_m"]
                verify(x,s,out["regrip"][s],self.data,center,displacement,g)
        for row in out["regrip"].values():
            if row["caught"] is None:
                review.add(row["frame"])
        out["review"] = sorted(review)
        return out
