# Copyright (c) 2027 Lida
"""上向きの掌・指先での受け止め。自由落下、横の追従、片側接触と手首の反力。"""
import numpy as np

from ..move.tools import exp,log,unit,ss,Z
from .carry import WristConstraint
from .dynamics import UPWARD
from .fingers import DIGITS
from .grip import Hand,HandSurface,_chain,_relative
from .landing import Object
from .pursuit import ease


def posture(skin,obj,R,target,height,t,impact):
    """指ごとに、物の下面に当たるまで曲げる。中節・末節は少し遅れて曲がる。"""
    h = skin.hand
    opened = skin.opened()
    axes = unit(np.cross(h.v,Z))
    bend = axes*np.radians([26.,38.,29.])[None,:,None]
    # 母指は掌の方へ向ける。
    from ..move.tools import between
    thumb = between(h.v[0],np.array([[.46,.62,.58],[-.23,.9,.35],[-.65,.7,.08]]))
    bend[0] = .34*log(opened[0].swapaxes(1,2)@_relative(thumb))
    M = h.flip@R.T
    def gaps(amount):
        a = _chain(opened@exp(bend*amount[...,None]))
        v = skin.vertices(a)[0]@M-target
        return height-obj.support(skin,v)[:5]
    angle = np.zeros((5,3))
    # 最初の節だけで接触の余裕を使い切らない。
    room = np.clip(gaps(angle),0.,.03)
    for k,ratio in enumerate((.6,.28,.0)):
        lo,hi = np.zeros(5),np.ones(5)
        for _ in range(11):
            mid = angle[:,k] = (lo+hi)*.5
            ok = gaps(angle)>=room*ratio
            lo,hi = np.where(ok,mid,lo),np.where(ok,hi,mid)
        angle[:,k] = lo
    start = impact+np.array([.025,.006,0.,.012,.022])[:,None]+[0.,.024,.047]
    u = ss(start,start+.155,t[:,None,None])
    curved = _chain(opened@exp(bend*(angle*u)[...,None]))
    return h.separate(curved)


def integrate(skin,obj,verts,wrist,initial,velocity,kg,fps,margin,friction,floor,aligned):
    """手の面の頂点を刻みの間で補間。速度は半刻み、反力は入力のコマ間平均。"""
    F = len(wrist)
    count = max(1,int(np.ceil(120./fps)))
    dt = 1./(fps*count)
    pos = np.zeros((F,3))
    speed = np.zeros_like(pos)
    x,v = initial,velocity+.5*dt*UPWARD
    pos[0],speed[0] = x,v
    force = np.zeros((F-1,3))
    moment = np.zeros_like(force)
    load = np.zeros((F-1,6))
    events,review = [],set()
    ground = floor+obj.half[2]
    from scipy.interpolate import CubicSpline
    path = CubicSpline(np.arange(F),wrist)(np.arange((F-1)*count+1)/count)
    past = False
    for f in range(F-1):
        event = "free"
        for j in range(1,count+1):
            a = j/count
            hand = path[f*count+j]
            dw = (hand-path[f*count+j-1])/dt
            free = v-dt*UPWARD
            to = x+dt*free
            v = free.copy()
            # いったん手を通り過ぎた物を下から吸い上げない。
            past |= x[2]<hand[2]-.025
            if not past:
                skin_pos = (1.-a)*verts[f]+a*verts[f+1]+hand
                skin_pos[:,:2] -= to[:2]
                support = obj.support(skin,skin_pos)
                top = support.max()+margin
                if top>max(to[2],ground):
                    # 水平速度をそろえるために必要な衝撃量を、法線の衝撃量と摩擦で制限。
                    diff = dw[:2]-free[:2]
                    need = np.linalg.norm(diff)
                    ratio = 1.
                    for _ in range(5):
                        moved = skin_pos.copy()
                        moved[:,:2] -= dt*ratio*diff
                        support = obj.support(skin,moved)
                        dv = max(0.,(support.max()+margin-to[2])/dt)
                        if need*ratio<=friction*dv+1.e-12:
                            break
                        ratio = min(ratio,friction*dv/need)
                    else:
                        # 角で接触が切り替わる場合は水平の衝撃量を外して要確認にする。
                        ratio = 0.
                        support = obj.support(skin,skin_pos)
                        dv = (top-to[2])/dt
                        review.add(f+1)
                    if dv>0.:
                        v[:2] += ratio*diff
                        v[2] += dv
                        reaction = kg*(v-free)*fps
                        force[f] += reaction
                        moment[f] += np.cross(x+dt*v-hand,reaction)
                        weights = np.maximum(0.,.0015-(support.max()-support))
                        load[f] += weights/weights.sum()*reaction[2]
                        if ratio<1.-1.e-8:
                            event = "slide"
                        elif event=="free":
                            event = "support"
                        if not aligned or event=="slide":
                            review.add(f+1)
            if x[2]+dt*v[2]<ground:
                v[2] = (ground-x[2])/dt
                v[:2] = 0.
                event = "floor"
                past = True
            x = x+dt*v
        pos[f+1],speed[f+1] = x,v
        events.append(event)
    return pos,speed,force,moment,load,events,review


def solve(skin,p,R,fps,*,kg,offset,velocity=(0.,0.,0.),radius=None,size=None,
          area="palm",reach=.14,delay=.04,give=.055,friction=.75,floor=0.):
    """offset は最初の手の受け位置から物の中心までの差（接触時を高さ0とする）。"""
    obj = Object(radius=radius,size=size)
    offset,velocity = np.asarray(offset,float),np.asarray(velocity,float)
    if (offset.shape!=(3,) or velocity.shape!=(3,) or not np.isfinite([offset,velocity]).all()
            or offset[2]<=0. or not np.isfinite([kg,reach,delay,give,friction,floor]).all()
            or kg<=0. or min(reach,delay,give,friction)<0. or area not in ("palm","tips")):
        raise ValueError("受け位置・質量・初期位置・速度・追従の指定を確認してください")
    h = skin.hand
    M = h.flip@R[0].T
    if not np.isfinite(R).all() or not np.isfinite(p).all() or M[2,2]<.999 or np.max(abs(R-R[:1]))>1.e-4:
        raise ValueError("受け止めの入力は掌を水平に上へ向け、手首の向きを保ってください")
    F = len(p)
    if F<3:
        raise ValueError("受け止めには3コマ以上必要です")
    dt = 1./fps
    t = np.arange(F)*dt
    target = np.array([0.,(.84 if area=="palm" else 1.76)*np.linalg.norm(h.a[2]),0.])@M
    target[2] = 0.
    v = skin.vertices(_chain(skin.opened()))[0]@M-target
    top = obj.support(skin,v).max()
    if not np.isfinite(top):
        raise ValueError("物が掌または指先の上にあるか確認してください")
    # 皮膚の分割境界と全身求解の許容分。指同士の補正は別。
    margin = .00026
    height = top+margin
    initial = p[0]+target+height*Z+offset
    g = UPWARD[2]
    impact = (velocity[2]+np.sqrt(velocity[2]**2+2.*g*offset[2]))/g
    if initial[2]-obj.half[2]<floor:
        raise ValueError("落下物の初期位置を床より上にしてください")
    # 接触直前に物と同じ横速度に合わせ、受けた後に減速。
    # 反応から落下までが1コマ未満でも、接触と同じ刻みで移動量を制限する。
    count = max(1,int(np.ceil(120./fps)))
    rate = fps*count
    sub = np.arange((F-1)*count+1)/rate
    elapsed = np.clip(sub-impact,0.,.18)
    after = np.minimum(sub,impact)+elapsed-elapsed**2/.36
    base = np.column_stack([np.interp(sub,t,a) for a in p[:,:2].T])
    aim = offset[:2]+after[:,None]*velocity[:2]-(base-p[0,:2])
    if delay<impact:
        aim *= ease((sub-delay)/(impact-delay))[:,None]
    else:
        aim[:] = 0.
    aim *= np.minimum(1.,reach/np.maximum(np.linalg.norm(aim,axis=1),1.e-12))[:,None]
    # 反応が遅れた場合も1コマで手を飛ばさない。丸棒の追従と同じ速度・加速度の上限。
    peak_speed = np.linalg.norm(np.diff(aim,axis=0),axis=1).max()*rate
    peak_accel = np.linalg.norm(np.diff(aim,n=2,axis=0),axis=1).max()*rate**2
    aim = aim[::count]/max(1.,peak_speed/1.8,peak_accel/29.)
    wrist = p.copy()
    wrist[:,:2] += aim
    # 表面へ到達できるかは自由軌道と実際の手の重なりで判断。
    at = np.array([np.interp(impact,t,a) for a in wrist[:,:2].T])
    diff = initial[:2]+impact*velocity[:2]-at-target[:2]
    aligned = np.linalg.norm(diff)<.004 and impact<t[-1] and delay<impact
    if aligned:
        wrist[:,2] -= give*ease((t-impact+.046)/.21)*(1.-ease((t-impact-.22)/.39))
    curved,changed,before = posture(skin,obj,R[0],target,top,t,impact if aligned else t[-1]+1.)
    verts = skin.vertices(curved)@M
    result = integrate(skin,obj,verts,wrist,initial,velocity,kg,fps,margin,friction,floor,aligned)
    pos,speed,force,moment,load,events,review = result
    data = dict(sides=[h.wrist[-1]],shape=obj.kind,size_m=(obj.half*2.).tolist(),kg=float(kg),
                position_m=pos,velocity=speed,events=events,reaction_N=-force[:,None],
                reaction_Nm=-moment[:,None],support_N=load,area=area,review=sorted(review),
                lateral_m=float(np.linalg.norm(aim,axis=1).max()),impact_s=float(impact))
    return data,wrist,curved,changed,before,obj


class Catch(WristConstraint):
    """受け止める手を全身計算に接続。最終姿勢の肌でもすき間を検査する。"""
    def __init__(self,b,D,P,fps,side,surface,**spec):
        self.b = b
        self.side = side
        self.skin = HandSurface(Hand(b.rig,b.k,side),surface)
        self.i = b.rig.i["Hand."+side]
        R = D[self.i]
        result = solve(self.skin,P[self.i]*b.k,R,fps,**spec)
        self.data,wrist,curved,changed,before,self.obj = result
        hand = self.skin.hand
        rest = {hand.wrist:np.broadcast_to(np.eye(3),R.shape)}
        self.pose = hand.result(rest,curved,changed,before,pose=True)
        self.seg = np.repeat(b.i[hand.wrist],3)
        self.local = np.array([[0.,0.,0.],[.06,0.,0.],[0.,.085,0.]])
        self.reference = wrist[:,None]+self.local@R.swapaxes(1,2)
        self.follow = np.ones((len(wrist),1))
        self.tolerance = np.array([.00015])

    def report(self,x):
        D,P = self.b.rig.fk(x.G,x.pelvis)
        h = self.skin.hand
        vertices = self.skin.vertices(h.read(x.G))@h.flip@D[self.i].swapaxes(1,2)
        pos = self.data["position_m"]
        relative = vertices+(P[self.i]*self.b.k-pos)[:,None]
        gaps = -1000.*np.array([self.obj.support(self.skin,v) for v in relative])
        out = {k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in self.data.items()}
        review = set(out["review"])
        nearest = gaps.min(1)
        contact = np.flatnonzero(self.data["support_N"].sum(1)>0.)+1
        review.update(np.flatnonzero(nearest<-.001).tolist())
        review.update(contact[nearest[contact]>1.].tolist())
        out["gap_mm"] = {name:[float(x) if np.isfinite(x) else None for x in g]
                         for name,g in zip((*DIGITS,"Hand"),gaps.T)}
        out["first"] = int(contact[0]) if len(contact) else None
        check = max(2,int(np.ceil(.1/x.dt)))
        held = len(contact)>=check and np.array_equal(contact[-check:],np.arange(len(pos)-check,len(pos)))
        if not held:
            review.add(len(pos)-1)
        out["held"] = held and not review
        out["review"] = sorted(review)
        return out
