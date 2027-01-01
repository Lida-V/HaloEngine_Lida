# Copyright (c) 2026 Lida
"""全身を1つの体として、動きの始めから終わりまでをまとめて解く。

決める物（全部の時刻を同時に）：24個の節の回転、骨盤の場所、122本の筋の働き、床の力、肩甲骨が胸郭から受ける力
守る物
  つり合い : 重心の加速と回転の勢いの変化は、床の力と重さだけから生まれる。各関節を回す力は、筋・靭帯・粘りの合計と等しい
  筋       : 働きは 0〜1。立ち上がり・抜けには時間がかかる。長さと縮む速さで力が変わる
  床       : 押すだけ。横は摩擦まで。着いていない点は押せない。着いた点は支持目標へ近づける
  関節     : 骨が止める向きへの回転を抑える。可動域の端で靭帯が押し戻す
近づける物：お手本の姿勢（関節ごとに許すずれが違う）、頭の向き、手足の場所、筋の働きの小ささ
つり合いの残り（外から支えたことになる力）と、筋で出せなかった力は、消さずに結果へ書く。

解き方：ずれの二乗の和を、ガウス・ニュートン法で小さくする。範囲のある値（筋の働き・床の力）は内点法で範囲の中に保つ。
時刻どうしのつながりは前後2コマなので、帯の形の連立方程式になり、かかる時間は動きの長さに比例する。"""
import numpy as np
from scipy.linalg import cholesky, solve_triangular

from halo.move.tools import exp, log, slerp

from .dynamics import State
from .joint import Joints, leftjac
from .muscle import Muscles
from .skeleton import NODE, Skeleton, of, pose, skew

MU = .8
RISE, FALL = .040, .060                                          # 働きの立ち上がりと抜けの時定数（秒）
# お手本からのずれを、どれくらい許すか（度）【仮】。体の芯ほど全体の都合に合わせて動く。肩甲骨はお手本が無いので、ゆるい
ROOM = dict(Spine=4., Chest=4., UpperChest=4., Neck=6., Head=6., Shoulder=5., Scapula=10., UpperArm=5., Forearm=5., Hand=6., UpperLeg=5., LowerLeg=5., Foot=6., Toes=12.)
BRUSH = [(MU, 0, 1), (-MU, 0, 1), (0, MU, 1), (0, -MU, 1)]
WEIGHTS = dict(pose=.5, pace=.15, effort=.02, smooth=.002, root=40., joint=25., place=.25, head=.7, pelvis=.5, tip=.35, press=.02)


class Body:
    """1人分。同じ人物の動きは、これを使い回して解く"""
    def __init__(s, rig, scale, mass=None, strong=1., held=None):
        if not np.isfinite(scale) or scale <= 0 or (mass is not None and not 0 < mass < np.inf):
            raise ValueError("体の倍率と質量は正の有限値です")
        for v in (strong.values() if isinstance(strong, dict) else [strong]):
            if not 0 <= v < np.inf:
                raise ValueError("筋力倍率を確認してください")
        s.held = set(held or {})
        for name,(kg,at) in (held or {}).items():
            if name not in ("Hand.L","Hand.R") or not 0 <= kg < np.inf or np.shape(at)!=(3,) or not np.isfinite(at).all():
                raise ValueError("持ち物の質量と重心を確認してください")
        s.b = Skeleton(rig, scale, mass, held)
        s.m = Muscles(s.b, strong)
        b = s.b
        s.room = np.radians([ROOM.get(of(a)[0], 5.) for a in b.names])
        s.rows = [(k, a) for k in range(1, b.n) for a in range(3) if b.free[k, a]]
        s.rk, s.ra = np.array([r[0] for r in s.rows]), np.array([r[1] for r in s.rows])
        s.locks = [(k, a) for k in range(1, b.n) for a in range(3) if not b.free[k, a]]
        s.lk, s.la = np.array([r[0] for r in s.locks]), np.array([r[1] for r in s.locks])

    def reference(s, D, P):
        """骨の動き → 節の動き。肩甲骨のお手本は、腕の上がりから置く（Robert-Lachaine 2013 の、腕1度で上向き 0.337 度）"""
        R, p = pose(s.b, D, P)
        b = s.b
        T = R[:, b.i["UpperChest"]]
        for d in "LR":
            y = 1. if d == "L" else -1.
            k = b.i["Scapula."+d]
            arm = np.einsum("fji,fj->fi", T, R[:, b.i["UpperArm."+d]]@np.array([0, y, 0]))
            e = np.degrees(np.arccos(np.clip(-arm[:, 2], -1, 1)))
            sh = np.einsum("fji,fj->fi", T, R[:, b.i["Shoulder."+d]]@b.off[k])
            yaw = np.arctan2(-sh[:, 0]*y, np.abs(sh[:, 1]))*y-np.arctan2(-b.off[k][0]*y, abs(b.off[k][1]))*y
            lift = np.radians(.337*(e-90))*y
            z = np.zeros_like(e)
            R[:, k] = T@exp(np.stack([z, z, yaw], 1))@exp(np.stack([lift, z, z], 1))
        return R, p

    def solve(s, D, P, touch, dt, rate=120, **kw):
        """D・P: rig.fk の結果（骨の回転・場所、骨格の単位）。touch: {"L": 接地, "R": …}。dt: コマの間隔。→ Result"""
        from .result import Result
        D, P = np.asarray(D,float), np.asarray(P,float)
        if not (0 < dt < np.inf and 0 < rate < np.inf) or D.ndim!=4 or D.shape[1]<5:
            raise ValueError("正の時間間隔と計算頻度、5コマ以上の動きが必要です")
        if D.shape != (len(s.b.rig.names),D.shape[1],3,3) or P.shape!=D.shape[:-1] or not (np.isfinite(D).all() and np.isfinite(P).all()):
            raise ValueError("骨の回転・位置の数と値を確認してください")
        if not isinstance(kw.get('rounds',60),int) or kw.get('rounds',60)<1:
            raise ValueError("反復回数を確認してください")
        # 外部入力の拡縮・反転は角運動量を壊す。計算対象の節だけを調べる。
        rotations = D[s.b.bone[s.b.bone>=0]]
        if np.max(np.abs(rotations.swapaxes(-1,-2)@rotations-np.eye(3)))>1e-4 or (np.linalg.det(rotations)<0).any():
            raise ValueError("節には回転行列が必要です")
        R, p = s.reference(D, P)
        F = len(p)
        def samples(a, shape, flag=False):
            a = np.asarray(a)
            if a.shape != shape or not np.isfinite(a).all() or (flag and not np.isin(a,[0,1]).all()):
                raise ValueError("入力コマごとに有限値または接触の有無が必要です")
            return a.astype(bool if flag else float)
        if set(touch) != {"L","R"}:
            raise ValueError("左右両足の接地が必要です")
        on = {k:samples(v,(F,),True) for k,v in touch.items()}
        step = max(int(round(rate*dt)), 1)
        if step>1 and kw.get("touches"):
            raise ValueError("胸の接触は入力と同じ計算頻度を指定してください")
        # 力や姿勢を守る区間は入力コマで指定する。接触だけは補間しない。
        u = np.arange((F-1)*step+1)/step
        t = np.arange(F)
        if kw.get("room") is not None:
            room = samples(kw["room"],(F,))
            if np.any(room<=0):
                raise ValueError("姿勢の許容倍率は正です")
            kw["room"] = np.interp(u,t,room)
        kw["extra"] = [(key,samples(at,(3,)),samples(mask,(F,),True)[np.rint(u-1e-9).astype(int)])
                       for key,at,mask in kw.get("extra",())]
        kw["push"] = [(key,samples(at,(3,)),np.stack([np.interp(u,t,col) for col in samples(force,(F,3)).T],1))
                      for key,at,force in kw.get("push",())]
        for sec,key,radius in kw.get("firm") or ():
            if not 0<=sec<=(F-1)*dt or not 0<radius<np.inf or key not in s.b.i:
                raise ValueError("固定時刻、節、許容距離を確認してください")
        if step > 1:                                             # 粗いコマは、間を埋めてから解く
            R, p, on = refine(R, p, on, step)
        if kw.get("carried") is not None:
            kw["carried"].sample(u)
        for item in kw.get("payloads",()):
            item.sample(u)
        seed = kw.pop("initial",None)
        from .fingers import Fingers
        firmness = kw.pop("finger_firmness",1.)
        fingers = None
        if kw.get("touches"):
            fingers = Fingers(s.b.rig,s.b.k,D,P,kw["touches"],firmness=firmness,
                              peak=kw.get("stiffness",900.)*kw.get("depth_limit",.006))
            kw["compliance"] = fingers.compliance
        r = Problem(s, R, p, on, dt/step, **kw).run(seed)
        result = Result(s, r, D, P, dt, step)
        if fingers is not None:
            fingers.apply(result)
        return result


def _start_hips(b,R):
    # 股関節の振れが180度に近い区間では、ねじれの分解が特異になる。
    # 初期値だけを前後の姿勢で補間し、ひざより先の相対角を保つ。
    for side in "LR":
        j = b.i["UpperLeg."+side]
        T = R[:,0]
        rel = T.transpose(0,2,1)@R[:,j]
        swing = np.arccos(np.clip(rel[:,2,2],-1,1))
        far = swing>np.radians(125.)
        edges = np.flatnonzero(np.diff(np.r_[0,far.astype(int),0]))
        for start,end in edges.reshape(-1,2):
            if swing[start:end].max()<np.radians(165.):
                continue
            if start==0 or end==len(T):
                continue
            a,z = start-1,end
            keep = slerp(rel[a],rel[z],np.linspace(0.,1.,z-a+1)[1:-1])
            part = slice(start,end)
            rotate = T[part]@keep@R[part,j].transpose(0,2,1)
            R[part,b.path[:,j]] = rotate[:,None]@R[part,b.path[:,j]]
    return R


def refine(R, p, on, step):
    from scipy.interpolate import CubicSpline
    from scipy.spatial.transform import Rotation, RotationSpline
    F, n = R.shape[:2]
    t = np.arange(F)
    u = np.arange((F-1)*step+1)/step
    if F < 4:
        raise ValueError("4コマ以上の動きを渡してください")
    Q = np.stack([RotationSpline(t, Rotation.from_matrix(R[:, k]))(u).as_matrix() for k in range(n)], 1)
    return Q, CubicSpline(t, p)(u), {k: v[np.clip(np.rint(u-1e-9), 0, F-1).astype(int)] for k, v in on.items()}


class Problem:
    def __init__(s, man, R, p, on, h, room=None, firm=None, weights=None, rounds=60, floor=0., extra=(), push=(), tell=None, tidy=3,
                 touches=(), stiffness=900., keep_touch=False, depth_limit=.006, compliance=None, payloads=(), carried=None):
        """room: (F,) お手本からのずれを許す倍率（1 が普通、小さいと決めの姿勢）
        firm: [(秒, 節の名前, 許すずれ m)] その時刻に、その節をお手本の場所へ届かせる
        extra: [(節の名前, [節から見た場所 m], 着いているか (F,))] 足のほかに、床や椅子へ着く点（手・ひざ・尻）。高さはお手本の場所
        push: [(節の名前, 節から見た場所 m, 力 N (F,3))] 外から受ける力（持った物・ボール・相手）"""
        s.man, s.b, s.m, s.h = man, man.b, man.m, h
        b = s.b
        s.R0, s.p0 = R.copy(), p.copy()
        s.F = F = len(p)
        s.w = dict(WEIGHTS, **(weights or {}))
        if set(s.w) != set(WEIGHTS) or any(not 0 <= v < np.inf for v in s.w.values()):
            raise ValueError("計算の重みを確認してください")
        if not np.isscalar(floor) or not np.isfinite(floor):
            raise ValueError("床は水平面の高さを m で指定してください")
        s.rounds, s.tell, s.tidy = rounds, tell, tidy
        s.J = Joints(b, R, h)
        s.room = np.ones(F) if room is None else np.asarray(room, float)
        s.payloads = payloads
        s.carried = carried
        s._contacts(on, floor, extra)
        s.push = [(b.i[a], np.asarray(at, float), np.asarray(f, float)) for a, at, f in push]
        ref = State(b,R,p,h,False)
        x = ref.x
        s.tips = np.array([b.i[a] for a in ("Hand.L", "Hand.R", "Foot.L", "Foot.R")])
        s.reaction = None
        if touches:
            from .reaction import Reaction
            s.reaction = Reaction(ref,touches,stiffness,keep_touch,depth_limit,compliance)
        s.goal = x[:, s.tips]
        s.firm = np.zeros((F, b.n))
        for t, a, size in firm or ():
            s.firm[min(int(round(t/h)), F-1), b.i[a]] = 1/size
        s.firm_at = x
        s.fk = np.flatnonzero(s.firm.any(0))
        # 変数の並び：姿勢 nv、筋 M、床 4×点、胸郭 4
        s.nv, s.M, s.nl = 3*b.n+3, s.m.M, 4*len(s.seg)
        s.nb = s.nv+s.M+s.nl+4
        from .contact import Clearance
        s.clearance = Clearance(b)
        if touches and keep_touch:
            s.clearance.calibrate(ref,touches,depth_limit)
        s.chest = b.i["UpperChest"]
        s.rib = [(b.i["Scapula."+d], b.scap[d][q], b.scap[d]["centre"], b.scap[d]["size"]) for d in "LR" for q in ("ts", "ai")]
        lim = b.mass
        s.unit = np.r_[np.full(3, 1/b.weight), np.full(3, 1/(b.weight*.10*b.tall))]
        s.junit = 1/(lim*np.array([.5 if of(b.names[k])[0] in ("UpperLeg", "LowerLeg", "Foot", "Spine", "Chest", "UpperChest") else .15 for k in s.man.rk]))

    def _contacts(s, on, floor, extra):
        b, F = s.b, s.F
        seg, loc = list(b.pts), list(b.local)
        st = State(b, s.R0, s.p0, s.h, False)
        y = st.points(np.array(seg), np.array(loc))
        side = np.array([d == "R" for d in b.side])
        low = np.stack([np.where(side == q, y[..., 2], np.inf).min(1) for q in (0, 1)], 1)
        act = np.stack([on["LR"[int(q)]] for q in side], 1) & (y[..., 2] < low[:, side.astype(int)]+.02)
        high = np.full_like(y[..., 2], float(floor))
        for a, at, flag in extra:
            k = b.i[a]
            seg.append(k)
            loc.append(np.asarray(at, float))
            q = st.points(np.array([k]), np.asarray(at, float)[None])
            y = np.concatenate([y, q], 1)
            act = np.concatenate([act, np.asarray(flag, bool)[:, None]], 1)
            high = np.concatenate([high, q[..., 2]], 1)
        s.seg, s.local, s.act = np.array(seg), np.array(loc), act
        goal = y.copy()
        goal[..., 2] = high
        for q in range(len(seg)):                                # 着いている間の場所。お手本が小さく滑る分は止め、大きく動く分（軸足の回り）は残す
            f = np.flatnonzero(np.diff(np.r_[0, act[:, q].astype(int), 0]))
            for a, e in zip(f[::2], f[1::2]):
                v = y[a:e, q]
                if np.ptp(v[:, :2], axis=0).max() < .025:
                    goal[a:e, q, :2] = v[:, :2].mean(0)
                if q >= len(b.pts):
                    goal[a:e, q, 2] = v[:, 2].mean()
        s.spot = goal
        s.ground = high

    # ---- 値と残り
    def look(s, v, want=True):
        """v = (R, p, a, lam, rib) → 残りと力。want なら傾きも"""
        R, p, a, lam, rib = v
        b, m, h, F = s.b, s.m, s.h, s.F
        st = State(b, R, p, h, want)
        if s.carried is not None:
            s.carried.apply(st,want)
        for item in s.payloads:
            item.apply(st,want)
        up = s.J.up
        Rp = R[:, up]
        rel = np.swapaxes(Rp, -1, -2)@R
        rel[:, 0] = R[:, 0]
        o = dict(st=st, rel=rel)
        y = st.points(s.seg, s.local)
        fl = np.einsum("fpg,gi->fpi", lam.reshape(F, -1, 4), np.array(BRUSH))*b.weight
        o["y"], o["floor"] = y, fl
        net, tau = st.force.copy(), st.tau.copy()                # 関節より先に、まだ足りない力と回す力
        for q, k in enumerate(s.seg):
            j = np.flatnonzero(b.path[k])
            net[:, j] -= fl[:, q:q+1]
            tau[:, j] -= np.cross(y[:, q:q+1]-st.x[:, j], fl[:, q:q+1])
        for k, at, f in s.push:
            j = np.flatnonzero(b.path[k])
            z = st.x[:, k]+R[:, k]@at
            net[:, j] -= f[:, None]
            tau[:, j] -= np.cross(z[:, None]-st.x[:, j], f[:, None])
        if s.reaction is not None:
            o["reaction"] = s.reaction.apply(st,net,tau,want)
        # 肩甲骨が胸郭から受ける力
        o["rib"] = []
        for q, (k, at, c, A) in enumerate(s.rib):
            z = st.x[:, k]+R[:, k]@at
            T = R[:, s.chest]
            u = np.einsum("fji,fj->fi", T, z-st.x[:, s.chest])-c
            g = np.sqrt(np.square(u/A).sum(1))
            nrm = u/A**2
            size = np.linalg.norm(nrm, axis=1)
            nrm /= size[:, None]
            gap = (g-1)*g/size                                   # 面からの距離
            n = np.einsum("fij,fj->fi", T, nrm)
            o["rib"].append((z, n, gap))
            j = np.array([k, b.up[k]])
            tau[:, j] -= np.cross(z[:, None]-st.x[:, j], n[:, None]*rib[:, q, None, None]*b.weight)
        o["net"], o["tau"], o["force"] = net[:, 0], tau, net
        u = np.einsum("fkji,fkj->fki", Rp, tau)                   # 親から見た、関節を回す力
        o["u"] = u
        # 筋
        ang = s.J.angle(rel)
        o["angle"] = ang
        B, fL, stretch = m.pull(R, st.x, s.J.axes, ang)
        w = np.zeros((F, b.n, 3))
        w[1:-1] = log(R[2:]@np.swapaxes(R[:-2], -1, -2))/(2*h)
        w[0], w[-1] = w[1], w[-2]
        wr = np.einsum("fkji,fkj->fki", Rp, w-w[:, up])
        wr[:, 0] = 0
        o["wr"] = wr
        v_ = np.einsum("fmki,fki->fm", B, wr)/m.fiber             # 縮む速さ：引く向きへ回ると縮む
        fV, dV = m.quick(v_)
        o.update(B=B, able=m.force*fL*fV, dable=m.force*fL*dV, speed=v_, stretch=stretch)
        T = np.einsum("fm,fmki->fki", a*o["able"], B)
        o["muscle"] = T
        Ja = s.J.angle_slope(rel, ang)
        past, lg, kg = s.J.ligament(ang)
        o["past"] = past
        T = T-np.einsum("fkai,fka->fki", Ja, lg)-s.J.slack[None, :, None]*wr
        o["Ja"], o["kg"], o["lig"] = Ja, kg, lg
        E = s.J.axes[:, s.man.rk, s.man.ra]
        o["E"] = E
        o["miss"] = np.einsum("fri,fri->fr", E, (u-T)[:, s.man.rk])      # 筋で出せない力
        o["miss"][[0, -1]] = 0
        o["aid"] = np.c_[net[:, 0], tau[:, 0]]
        o["aid"][[0, -1]] = 0
        return o

    def rows(s, v, o, want=True):
        """残りの列と、傾き。姿勢だけに効く行 (r, Jpose)、力の行 (r, [前,今,次], Jlocal)"""
        R, p, a, lam, rib = v
        b, F, h, W = s.b, s.F, s.h, s.w
        st, nv = o["st"], s.nv
        # 力の行
        rf = np.c_[o["aid"]*s.unit*W["root"]+s.mr, o["miss"]*s.junit*W["joint"]+s.mj]
        rf[[0, -1]] = 0
        # 姿勢の行
        e = log(o["rel"]@np.swapaxes(s.J.ref, -1, -2))
        o["e"] = e
        soft = W["pose"]/(s.man.room*s.room[:, None])
        er = e*soft[..., None]
        er[:, 0] *= W["pelvis"]
        lk = np.einsum("fri,fri->fr", s.J.axes[:, s.man.lk, s.man.la], e[:, s.man.lk])/np.radians(.5)
        hd = log(R[:, 5]@np.swapaxes(s.R0[:, 5], -1, -2))*(W["head"]/(np.radians(7.)*s.room))[:, None]
        pp = (p-s.p0)*(W["place"]/(.03*s.room))[:, None]
        tip = (st.x[:, s.tips]-s.goal)*(W["tip"]/(.04*s.room))[:, None, None]
        fm = (st.x[:, s.fk]-s.firm_at[:, s.fk])*s.firm[:, s.fk, None]
        hold = np.where(s.act[..., None], 1/.0015, 0)
        under = o["y"][..., 2]-s.ground
        feet = (o["y"]-s.spot)*hold
        # 手や椅子を離した後、動く目標位置を仮想の床にしない。
        under[:,len(b.pts):] = 0.
        dig = np.where(~s.act & (under < 0), under/.004, 0)
        gap = np.stack([g[2] for g in o["rib"]], 1)/.006
        # 可動域を越える姿勢そのものも罰する。靭帯の押し戻しのみだと
        # 大きな外力を支えるために範囲外で釣り合ってしまう。
        scale = np.radians(2.)
        beyond = o["past"][:, s.man.rk, s.man.ra]/scale
        rp = [er.reshape(F, -1), lk, hd, pp, tip.reshape(F, -1), fm.reshape(F, -1), feet.reshape(F, -1), dig, gap, beyond]
        clearance, slope = s.clearance.rows(st,want)
        rp.append(clearance)
        if s.carried is not None:
            grip,grip_slope = s.carried.rows(st,want)
            rp.append(grip)
        if s.reaction is not None:
            rp.append(o["reaction"]["rows"])
        r0 = np.concatenate(rp, 1)
        pace = (e[1:]-e[:-1])*(W["pace"]/(h*2.))
        cost = .5*((rf*rf).sum()+(r0*r0).sum()+(pace*pace).sum())
        cost += .5*W["effort"]*(a*a).sum()+.5*W["smooth"]*np.square((a[1:]-a[:-1])/(h*20)).sum()+.5*W["press"]*(lam*lam).sum()+.5*W["press"]*(rib*rib).sum()
        o["cost"] = float(cost)
        o["parts"] = [round(.5*float((x*x).sum()), 1) for x in [rf[:, :6], rf[:, 6:], *rp, pace]]
        if not want:
            return None
        up, n = s.J.up, b.n
        Rp = R[:, up]
        RT = np.swapaxes(Rp, -1, -2)
        # 姿勢の傾き
        J = np.zeros((F, r0.shape[1], nv))
        Jl = leftjac(e)
        V = Jl@RT                                                # ε → e の傾き。ε = Rpᵀ(δ − δp)
        V[:, 0] = Jl[:, 0]
        for k in range(n):
            g = soft[:, k, None, None]*(W["pelvis"] if k == 0 else 1.)
            J[:, 3*k:3*k+3, 3*k:3*k+3] = V[:, k]*g
            if k:
                J[:, 3*k:3*k+3, 3*up[k]:3*up[k]+3] = -V[:, k]*g
        q0 = 3*n
        for q, (k, ax) in enumerate(s.man.locks):
            l = np.einsum("fi,fij->fj", s.J.axes[:, k, ax], V[:, k])/np.radians(.5)
            J[:, q0+q, 3*k:3*k+3] = l
            J[:, q0+q, 3*up[k]:3*up[k]+3] = -l
        q0 += len(s.man.locks)
        J[:, q0:q0+3, 15:18] = leftjac(log(R[:, 5]@np.swapaxes(s.R0[:, 5], -1, -2)))*(W["head"]/(np.radians(7.)*s.room))[:, None, None]
        q0 += 3
        J[:, q0:q0+3, 3*n:] = np.eye(3)*(W["place"]/(.03*s.room))[:, None, None]
        q0 += 3
        J[:, q0:q0+12] = st.X[:, s.tips].reshape(F, 12, nv)*(W["tip"]/(.04*s.room))[:, None, None]
        q0 += 12
        J[:, q0:q0+3*len(s.fk)] = (st.X[:, s.fk]*s.firm[:, s.fk, None, None]).reshape(F, -1, nv)
        q0 += 3*len(s.fk)
        Y = st.point_slopes(s.seg, o["y"])
        P_ = len(s.seg)
        J[:, q0:q0+3*P_] = (Y*hold[..., None]).reshape(F, -1, nv)
        q0 += 3*P_
        J[:, q0:q0+P_] = Y[:, :, 2]*np.where(dig != 0, 1/.004, 0)[..., None]
        q0 += P_
        Zs, normals = [], []
        for q, (k, at, c, A) in enumerate(s.rib):
            z, nn, _ = o["rib"][q]
            Z = st.X[:, k].copy()
            Z[:, :, 3*k:3*k+3] -= skew(z-st.x[:, k])
            Zc = st.X[:, s.chest].copy()
            Zc[:, :, 3*s.chest:3*s.chest+3] -= skew(z-st.x[:, s.chest])
            # だ円体上の方向・距離を胸郭の座標で微分する。
            U = np.swapaxes(R[:,s.chest],1,2)
            rel = np.einsum("fij,fj->fi", U, z-st.x[:,s.chest])-c
            grad = rel/A**2
            norm = np.linalg.norm(grad,axis=1)
            radius = np.linalg.norm(rel/A,axis=1)
            unit = grad/norm[:,None]
            change = U@(Z-Zc)
            dg = change/(A**2)[:,None]
            dn = np.einsum("fi,fij->fj", unit, dg)
            df = np.einsum("fi,fij->fj", unit, change)
            J[:,q0+q] = ((2-1/radius)[:,None]*df-(o["rib"][q][2]/norm)[:,None]*dn)/.006
            normal = R[:,s.chest]@((dg-unit[...,None]*dn[:,None])/norm[:,None,None])
            normal[:,:,3*s.chest:3*s.chest+3] -= skew(nn)
            normals.append(normal)
            Zs.append(Z)
        q0 += len(s.rib)
        for j,k in enumerate(s.man.rk):
            a = s.man.ra[j]
            grad = np.einsum("fi,fij->fj", o["Ja"][:,k,a], RT[:,k])
            grad *= ((beyond[:,j] != 0)/scale)[:,None]
            J[:,q0+j,3*k:3*k+3] = grad
            J[:,q0+j,3*up[k]:3*up[k]+3] = -grad
        q0 += len(s.man.rk)
        J[:,q0:q0+clearance.shape[1]] = slope
        q0 += clearance.shape[1]
        if s.carried is not None:
            J[:,q0:q0+grip.shape[1]] = grip_slope
            q0 += grip.shape[1]
        if s.reaction is not None:
            J[:,q0:] = o["reaction"]["jac"]
        # 力の傾き
        (Sm, Qm), (S0, Q0), (Sp, Qp) = [(x.copy(), y.copy()) for x, y in st.slope]
        for q, k in enumerate(s.seg):
            f = o["floor"][:, q]
            if not s.act[:, q].any():
                continue
            K = skew(f)
            for j in np.flatnonzero(b.path[k]):
                Q0[:, j] += K@(Y[:, q]-st.X[:, j])
        for k, at, f in s.push:
            Z = st.X[:, k].copy()
            Z[:, :, 3*k:3*k+3] -= skew(R[:, k]@at)
            for j in np.flatnonzero(b.path[k]):
                Q0[:, j] += skew(f)@(Z-st.X[:, j])
        for q, (k, at, c, A) in enumerate(s.rib):
            K = skew(o["rib"][q][1]*rib[:, q, None]*b.weight)
            for j in (k, b.up[k]):
                Q0[:, j] += K@(Zs[q]-st.X[:, j])
                Q0[:, j] -= skew(o["rib"][q][0]-st.x[:,j])@normals[q]*(rib[:,q]*b.weight)[:,None,None]
        if s.reaction is not None:
            s.reaction.slopes(st,o["reaction"],Q0)
        rk = s.man.rk
        E = o["E"]
        ER = np.einsum("fri,frij->frj", E, RT[:, rk])            # 行 × 世界
        Jn = []
        mid = np.zeros(F)
        mid[1:-1] = 1
        ur = W["root"]*s.unit
        uj = W["joint"]*s.junit
        nrow = 6+len(rk)
        # 筋の速さを通した傾き：v = Σ B·ωr / 長さ
        act = a*o["dable"]/s.m.fiber
        EB = np.einsum("fri,fmri->frm", E, o["B"][:, :, rk])      # 行 × 筋
        Bw = np.einsum("fmki,fkij->fmkj", o["B"], RT)
        vel = np.zeros((F, s.M, nv))
        vel[..., :3*n] = Bw.reshape(F, s.M, -1)
        np.subtract.at(vel.reshape(F, s.M, -1), (slice(None), slice(None), (3*up[1:, None]+np.arange(3)).ravel()), Bw[:, :, 1:].reshape(F, s.M, -1))
        vel = vel/(2*s.h)
        slow = (EB*act[:, None])@vel
        # 粘り
        sl = np.zeros((F, len(rk), nv))
        for q, k in enumerate(rk):
            g = ER[:, q]*s.J.slack[k]/(2*s.h)
            sl[:, q, 3*k:3*k+3] += g
            sl[:, q, 3*up[k]:3*up[k]+3] -= g
        for (S, Q), g in (((Sm, Qm), -1.), ((S0, Q0), 0.), ((Sp, Qp), 1.)):
            M = np.zeros((F, nrow, nv))
            M[:, :3] = S[:, 0]*ur[:3, None]
            M[:, 3:6] = Q[:, 0]*ur[3:, None]
            X = np.einsum("fri,frij->frj", ER, Q[:, rk])
            X += g*(sl-slow)
            if g == 0.:
                tx = skew(o["tau"][:, rk])
                X0 = np.einsum("fri,frij->frj", ER, tx)           # 親が回る分
                # 靭帯：−Jaᵀ k Ja ε
                Kj = np.einsum("fkai,fka,fkaj->fkij", o["Ja"], o["kg"], o["Ja"])
                lj = np.einsum("fri,frij,frjk->frk", E, Kj[:, rk], RT[:, rk])
                for q, k in enumerate(rk):
                    X[:, q, 3*up[k]:3*up[k]+3] += X0[:, q]-lj[:, q]
                    X[:, q, 3*k:3*k+3] += lj[:, q]
            M[:, 6:] = X*uj[:, None]
            Jn.append(M*mid[:, None, None])
        L = np.zeros((F, nrow, s.M+s.nl+4))
        L[:, 6:, :s.M] = -EB*o["able"][:, None]*uj[:, None]
        brush = np.array(BRUSH)*b.weight
        for q, k in enumerate(s.seg):
            c = s.M+4*q
            L[:, :3, c:c+4] = -(brush*ur[:3]).T
            for j in np.flatnonzero(b.path[k]):
                t = -np.cross((o["y"][:, q]-st.x[:, j])[:, None], brush[None])      # (F,4,3)
                if j == 0:
                    L[:, 3:6, c:c+4] = np.swapaxes(t, 1, 2)*ur[3:, None]
                else:
                    for i in np.flatnonzero(rk == j):
                        L[:, 6+i, c:c+4] = np.einsum("fj,fgj->fg", ER[:, i], t)*uj[i]
        for q, (k, at, c, A) in enumerate(s.rib):
            z, nn, _ = o["rib"][q]
            for j in (k, b.up[k]):
                t = -np.cross(z-st.x[:, j], nn)*b.weight
                for i in np.flatnonzero(rk == j):
                    L[:, 6+i, s.M+s.nl+q] = (ER[:, i]*t).sum(1)*uj[i]
        # 非接触の力をゼロに固定する。あとから増分だけ消すと空中で架空の床が残る。
        L[:, :, s.M:s.M+s.nl] *= np.repeat(s.act, 4, axis=1)[:, None, :]
        L *= mid[:, None, None]
        pk = W["pace"]/(h*2.)
        return rf, Jn, L, r0, J, pace, V*pk

    # ---- 解く
    def _initial(self, seed, lam):
        # 粗く解いた同じ区間から始める。目標と接地は高頻度の入力から作り直す。
        from scipy.interpolate import CubicSpline
        from scipy.spatial.transform import Rotation, RotationSpline
        b = self.b
        if seed.body.b.rig is not b.rig or seed.body.b.k != b.k or seed.h<=self.h:
            raise ValueError("同じ骨格の粗い計算を指定してください")
        t = np.arange(len(seed.p))*seed.h
        u = np.arange(self.F)*self.h
        if abs(t[-1]-u[-1]) >= seed.h:
            raise ValueError("入力の長さが前の計算と違います")
        R = np.stack([RotationSpline(t,Rotation.from_matrix(r))(u).as_matrix()
                      for r in seed.R.swapaxes(0,1)],1)
        p = CubicSpline(t,seed.p)(u)
        a = np.stack([np.interp(u,t,col) for col in seed.act.T],1)
        # 補間された筋活動を内点へ戻す。立ち上がり・抜けの両方を満たす。
        a = .01+.98*a
        for i in range(1,len(a)):
            a[i] = np.clip(a[i],a[i-1]*(1-.95*self.h/FALL),
                           a[i-1]+.95*self.h/RISE*(1-a[i-1]))
        return R,p,a,lam,np.full((self.F,4),.05)

    def run(s, seed=None):
        b, F, M, nv, nb = s.b, s.F, s.M, s.nv, s.nb
        s.mr, s.mj = np.zeros((F, 6)), np.zeros((F, len(s.man.rk)))
        on4 = np.repeat(s.act, 4, 1)
        cnt = np.maximum(s.act.sum(1), 1)
        lam = np.where(on4, .25/cnt[:, None]+.02, 0.)
        if seed is not None:
            v = s._initial(seed,lam)
        else:
            R = _start_hips(b,s.clearance.initial(b,s.R0,s.p0,s.h))
            v = (R, s.p0.copy(), np.full((F, M), .08), lam, np.full((F, 4), .05))
        up_, dn_ = s.h/RISE, s.h/FALL
        # 範囲の式 c(v) > 0 ： 働き下・上、床、胸郭、立ち上がり、抜け
        def slack(v):
            a = v[2]
            return [a, 1-a, np.where(on4, v[3], 1.), v[4], a[:-1]+up_*(1-a[:-1])*1.0-a[1:]+1e-4, a[1:]-a[:-1]*(1-dn_)+1e-4]
        c = slack(v)
        mu = 1e-2
        z = [mu/x for x in c]
        z[2] = np.where(on4, z[2], 0)
        o = s.look(v)
        rows = s.rows(v, o)
        story, damp, left = [], 1e-4, s.tidy
        for it in range(s.rounds):
            rf, Jn, L, r0, J, pace, V = rows
            a = v[2]
            H = np.zeros((3, F, nb, nb))                          # [コマの差][コマ（前の方）][後のコマの変数, 前のコマの変数]
            g = np.zeros((F, nb))
            full = [Jn[0], np.concatenate([Jn[1], L], 2), Jn[2]]
            size = [nv, nb, nv]
            for i in range(3):
                for j in range(i+1):
                    G_ = np.swapaxes(full[i], 1, 2)@full[j]       # コマ k+i-1 の変数 × コマ k+j-1 の変数
                    sl = slice(1, F-1)
                    H[i-j][np.arange(1, F-1)+j-1, :size[i], :size[j]] += G_[sl]
                g[np.arange(1, F-1)+i-1, :size[i]] += (np.swapaxes(full[i], 1, 2)@rf[..., None])[1:-1, :, 0]
            H[0][:, :nv, :nv] += np.swapaxes(J, 1, 2)@J
            g[:, :nv] += (np.swapaxes(J, 1, 2)@r0[..., None])[..., 0]
            s._pace(H, g, pace, V)
            W = s.w
            d = np.arange(M)+nv
            H[0][:, d, d] += W["effort"]
            g[:, nv:nv+M] += W["effort"]*a
            q = W["smooth"]/(s.h*20)**2
            H[0][1:, d, d] += q
            H[0][:-1, d, d] += q
            H[1][:-1, d, d] -= q
            da = (a[1:]-a[:-1])*q
            g[1:, nv:nv+M] += da
            g[:-1, nv:nv+M] -= da
            e = np.arange(s.nl)+nv+M
            H[0][:, e, e] += np.where(on4, W["press"], 1e6)
            g[:, e] += W["press"]*v[3]*on4
            r = np.arange(4)+nv+M+s.nl
            H[0][:, r, r] += W["press"]
            g[:, r] += W["press"]*v[4]
            # 範囲
            D = [z_/c_ for z_, c_ in zip(z, c)]
            K = [mu/c_ for c_ in c]
            H[0][:, d, d] += D[0]+D[1]
            g[:, d] += -K[0]+K[1]
            H[0][:, e, e] += D[2]
            g[:, e] += -K[2]*on4
            H[0][:, r, r] += D[3]
            g[:, r] += -K[3]
            kr, kf = 1-up_, 1-dn_
            H[0][:-1, d, d] += kr*kr*D[4]+kf*kf*D[5]
            H[0][1:, d, d] += D[4]+D[5]
            H[1][:-1, d, d] += -kr*D[4]-kf*D[5]
            g[:-1, d] += -kr*K[4]+kf*K[5]
            g[1:, d] += K[4]-K[5]
            x = np.arange(nv)
            step = None
            for _ in range(7):
                A = H[0].copy()
                A[:, x, x] += damp*(1+A[:, x, x])
                try:
                    dv = -s._banded(A, H[1], H[2], g)
                except np.linalg.LinAlgError:
                    damp = max(damp*10, 1e-4)
                    continue
                turn = dv[:, :nv]
                big = max(np.abs(turn).max()/.35, 1.)
                dv = dv/big
                da, dl, dr = dv[:, nv:nv+M], dv[:, nv+M:nv+M+s.nl]*on4, dv[:, nv+M+s.nl:]
                dc = [da, -da, dl, dr, kr*da[:-1]-da[1:], da[1:]-kf*da[:-1]]
                dz = [k_-z_-d_*q_ for k_, z_, d_, q_ in zip(K, z, D, dc)]
                near = lambda u, du: min(1., .95/max(float(np.max(-du/u)), 1e-9)) if np.max(-du/u) > 0 else 1.
                ap = min(near(c_, q_) for c_, q_ in zip(c, dc))
                ad = min(near(np.maximum(z_, 1e-30), np.where(z_ > 0, q_, 0)) for z_, q_ in zip(z, dz))
                phi = o["cost"]-mu*sum(np.log(c_).sum() for c_ in c)
                slope = float((g*dv).sum())
                t = ap
                for _ in range(5):
                    w = dv*t
                    v1 = (exp(w[:, :3*b.n].reshape(F, b.n, 3))@v[0], v[1]+w[:, 3*b.n:nv], v[2]+t*da, v[3]+t*dl, v[4]+t*dr)
                    o1 = s.look(v1, False)
                    s.rows(v1, o1, False)
                    c1 = slack(v1)
                    if min(q.min() for q in c1) > 0 and o1["cost"]-mu*sum(np.log(q).sum() for q in c1) < phi+1e-4*t*min(slope, 0.):
                        step = t
                        break
                    t *= .5
                if step:
                    break
                damp = max(damp*10, 1e-4)
            if not step:
                s.why = "これ以上よくならない"
                if left and it > 3:
                    left = s._tidy(o, left)
                    o = s.look(v)
                    rows = s.rows(v, o)
                    damp = 1e-4
                    continue
                break
            if step > .5:
                damp = max(damp*.25, 1e-7)
            z = [np.maximum(z_+ad*q_, 1e-12) for z_, q_ in zip(z, dz)]
            z[2] = np.where(on4, z[2], 0)
            before = o["cost"]
            v = v1
            c = slack(v)
            o = s.look(v)
            rows = s.rows(v, o)
            story.append((round(o["cost"], 2), float(np.abs(o["aid"][:, :3]).max()/b.weight), float(np.abs(o["miss"]).max()/b.mass), mu, step))
            if s.tell:
                print(it, story[-1][0], "支え%.4f 不足%.3f" % story[-1][1:3], "mu%.0e 歩幅%.2f damp%.0e" % (mu, step, damp), o["parts"], flush=True)
            still = abs(before-o["cost"]) < 1.5e-3*before
            comp = sum(float((z_*c_).sum()) for z_, c_ in zip(z, c))/sum(x.size for x in c)
            # 接触目標を保つと半歩で安定する場合がある。十分小さい相補性を
            # 確かめてから障壁を下げ、同じ姿勢を上限まで反復するのを避ける。
            settled = s.reaction is not None and still and step>=.25 and comp<1.5*mu
            mu = max(min(mu, .25*comp if step>.5 or settled else mu), 1e-5)
            if still and mu <= 2e-5:
                if left:
                    left = s._tidy(o, left)
                    o = s.look(v)
                    rows = s.rows(v, o)
                else:
                    s.why = "収束"
                    break
        else:
            s.why = "回数の上限"
        # 反復のための大きな微分表は、時系列の結果に残さない。
        del o["st"].X, o["st"].C, o["st"].slope
        if "reaction" in o:
            for key in ("slope","jac","rows"):
                o["reaction"].pop(key,None)
            for key in o["reaction"]:
                o["reaction"][key] = o["reaction"][key][:s.reaction.count].copy()
        return dict(v=v, o=o, story=story, why=s.why, problem=s)

    def _tidy(s, o, left):
        """つり合いの残りを、押し戻す力としてためる（拡大ラグランジュ法）。残りが、目標の強さに頼らず小さくなる"""
        s.mr = s.mr+o["aid"]*s.unit*s.w["root"]
        s.mj = np.clip(s.mj+o["miss"]*s.junit*s.w["joint"], -60, 60)
        return left-1

    def _pace(s, H, g, pace, V):
        """姿勢のずれの変わり方 (e⁺−e) の分"""
        b = s.b
        F, n = s.F, b.n
        up = s.J.up
        A = np.swapaxes(V, -1, -2)
        VV = A@V
        cross = A[1:]@V[:-1]
        both = np.ones(F)*2
        both[[0, -1]] = 1
        gr = np.einsum("fkij,fkj->fki", A[1:], pace), np.einsum("fkij,fkj->fki", A[:-1], pace)
        for k in range(n):
            i, j = slice(3*k, 3*k+3), slice(3*up[k], 3*up[k]+3)
            X, C = VV[:, k]*both[:, None, None], cross[:, k]
            H[0][:, i, i] += X
            H[1][:-1, i, i] -= C
            g[1:, i] += gr[0][:, k]
            g[:-1, i] -= gr[1][:, k]
            if k:
                H[0][:, j, j] += X
                H[0][:, i, j] -= X
                H[0][:, j, i] -= np.swapaxes(X, 1, 2)
                H[1][:-1, j, j] -= C
                H[1][:-1, i, j] += C
                H[1][:-1, j, i] += C
                g[1:, j] -= gr[0][:, k]
                g[:-1, j] += gr[1][:, k]

    def _banded(s, A, B, C, g):
        """帯の連立方程式。A: 同じコマ、B: 1つ先、C: 2つ先（姿勢どうしだけ）"""
        F, nb, nv = s.F, s.nb, s.nv
        # コマ単位のブロック Cholesky。2コマ離れた相互作用は姿勢の列と行だけ。
        # 右辺と対角は作業用。隣のコマとのブロックは再試行でも使うので破壊しない。
        x = g.copy()
        near = B.copy()
        far = np.empty((F-2, nv, nb))
        for i in range(F):
            L = cholesky(A[i], lower=True, check_finite=False)
            A[i] = L
            x[i] = solve_triangular(L, x[i], lower=True, check_finite=False)
            if i+1 == F:
                break
            N = near[i]
            N[:] = solve_triangular(L, N.T, lower=True, check_finite=False).T
            A[i+1] -= N@N.T
            x[i+1] -= N@x[i]
            if i+2 < F:
                U = far[i]
                U[:] = solve_triangular(L, C[i,:nv].T, lower=True, check_finite=False).T
                A[i+2,:nv,:nv] -= U@U.T
                near[i+1,:nv] -= U@N.T
                x[i+2,:nv] -= U@x[i]
        for i in reversed(range(F)):
            if i+1 < F:
                x[i] -= near[i].T@x[i+1]
            if i+2 < F:
                x[i] -= far[i].T@x[i+2,:nv]
            x[i] = solve_triangular(A[i], x[i], trans='T', lower=True, check_finite=False)
        return x
