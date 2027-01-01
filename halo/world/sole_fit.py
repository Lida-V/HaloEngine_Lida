# Copyright (c) 2026 Lida
"""play の靴底。左右の支持面を選び、接地中の一点をその面の座標に保つ。"""
from dataclasses import dataclass
import numpy as np
from ..move.shape import of
from ..move.tools import Z, between, unit, slerp
from .tracks import sample
from .platforms import EPS, MAX_GRADE, STEP
from .mesh import rotz
from .footwork import Footwork, Gait


@dataclass
class Plant:
    deck: object
    point: int
    xy: np.ndarray

    def world(self, pose):
        if self.deck is None: return self.xy
        return pose[:2]+rotz(pose[3])[:2,:2]@self.xy*pose[4]


def busy(clips):
    """跳んでいる・素材の動きをしている間。足もとは動きの方が決める"""
    return getattr(clips, "busy", clips.air is not None)


def sole(base, side):
    """靴底付近の点を足首・指の回転成分へ分けておく。靴がなければ素足で測る。"""
    rig = base.rig
    f, t = (n+"."+side for n in ("Foot","Toes"))
    a, b = rig.H[rig.i[f]], rig.H[rig.i[t]]
    points = []
    for part in base.parts.values():
        if not part.W or part.name in getattr(base,"helpers",()): continue
        if f not in part.W and t not in part.W: continue
        weight = part.W.get(f,0.) + part.W.get(t,0.)
        keep = weight > .5
        if keep.any():
            w = part.W[t][keep]/weight[keep] if t in part.W else np.zeros(keep.sum())
            points.append(np.column_stack((part.V[keep],w)))
    sh = of(rig)
    if points:
        v = np.concatenate(points)
        low = v[v[:,2] <= v[:,2].min()+.05*sh.leg]
        toe = (low[:,:3]-b)*low[:,3:4]
        return low[:,:3]-a-toe, toe
    # 省略された足は骨格の寸法から補う。
    v = np.array([[sh.heel,0,-sh.ankle],[sh.ball,0,-sh.ankle],[sh.tip,0,-sh.ankle]])
    toe = np.zeros_like(v)
    toe[-1] = v[-1]+a-b
    return v-toe,toe


def _leg_rotation(a,b):
    """3成分の最小回転。二脚×上下の小配列で汎用の軸入れ替えを避ける。"""
    import math
    x,y,z=a
    u,v,w=b
    s=1./(math.sqrt(x*x+y*y+z*z)+1.e-12)
    t=1./(math.sqrt(u*u+v*v+w*w)+1.e-12)
    x,y,z=x*s,y*s,z*s
    u,v,w=u*t,v*t,w*t
    k=1./max(1+x*u+y*v+z*w,1.e-6)
    i,j,l=y*w-z*v,z*u-x*w,x*v-y*u
    return np.array([[1-(j*j+l*l)*k,i*j*k-l,i*l*k+j],
                     [i*j*k+l,1-(i*i+l*l)*k,j*l*k-i],
                     [i*l*k-j,j*l*k+i,1-(i*i+j*j)*k]])


class Fit:
    EASE = .035         # 固定を外した足のずれが戻る秒数。engine/live_pose.inl と同じ値

    def __init__(self, stage):
        self.rig, self.scale = stage.rig, stage.scale
        self.legs = []
        for side in "LR":
            u,k,f,t = (self.rig.i[n+"."+side] for n in ("UpperLeg","LowerLeg","Foot","Toes"))
            h = self.rig.H
            lengths = np.linalg.norm(h[k]-h[u]), np.linalg.norm(h[f]-h[k])
            self.legs.append(((u,k,f,t),lengths,sole(stage.base,side)))
        self.half = of(self.rig).half
        self.contact = [int(np.argmin((heel+toe)[:,2])) for _,_,(heel,toe) in self.legs]
        self.work = Footwork(self)
        self.gait = None
        self.reset()

    def table(self, clips):
        """歩き・走りの1周の足の表。最初に使うときに1回だけ作る"""
        if self.gait is None: self.gait = Gait(self,clips)
        return self.gait

    def reset(self):
        self.work.clear()
        self.pins = [None,None]
        self.supports = [None,None]
        self.shift = np.zeros((2,2))

    @staticmethod
    def under(decks, xy, z, prefer=None, reach=STEP):
        """足の中心に面がある物だけを候補にする。高い別の階へ吸着させない。"""
        hit = None
        for deck,pose in decks:
            for h in deck.levels(xy,pose):
                if abs(h-z)>reach+EPS: continue
                if hit is None or h>hit[2]+EPS or (abs(h-hit[2])<=EPS and deck is prefer):
                    hit = deck,pose,h
        return hit

    def bridge(self,game,P,previous,was_air,old_deck):
        """中心が隙間に入っても、両脚の下に別々の板が続く区間は歩ける。"""
        r = game.rider
        if r.deck or len(r.decks)<2 or r.vz>0: return
        root = game.actor_transform()@game.st.root
        decks = [(d,sample(d.obj,game.time)) for d in r.decks]
        hits = []
        for (u,k,f,t),_,_ in self.legs:
            xy = root[:2,3]+root[:2,:2]@P[f,:2]
            hit = self.under(decks,xy,previous,old_deck)
            if not hit or hit[2]<r.world.height(*xy)-EPS: return
            hits.append(hit)
        if hits[0][0] is hits[1][0] or abs(hits[0][2]-hits[1][2])>STEP+EPS: return
        # 足場間の段差で体全体を毎歩上下させない。
        deck,_,z = next((h for h in hits if h[0] is old_deck),min(hits,key=lambda h:h[2]))
        if was_air and not (previous>=z-EPS and r.z<=z+EPS): return
        if z<r.world.height(*game.pos)-EPS: return
        r.deck,r.z,r.airborne,r.vz = deck,z,False,0.

    def plant(self, side, deck, pose, root, points, goal, grade, clearance, dt):
        """着いた靴底の頂点を固定。かかとが上がれば前足部へ移し、離地で解く。"""
        pin = self.pins[side]
        low = points[:,2]-points[:,:2]@grade
        j = int(low.argmin())
        gap = clearance*self.scale
        # 靴底の最低点が入れ替わっても、接地している同じ材質点を優先する。
        tip = self.contact[side]
        near = (low[tip]-low[j])*self.scale <= .005
        if pin and (pin.deck is not deck or gap>.014 or (low[pin.point]-low[j])*self.scale>.008
                    or (near and pin.point!=tip)):
            pin = None
        R = root[:2,:2]
        if pin is None and gap<=.006:
            if near: j = tip
            xy = root[:2,3]+R@(goal[:2]+points[j,:2]+self.shift[side])
            pin = Plant(deck,j,deck.local(xy,pose) if deck else xy)
        if pin:
            anchor = pin.world(pose)
            delta = R.T@(anchor-root[:2,3])/self.scale**2-goal[:2]-points[pin.point,:2]
            # 大きな方向転換や離れていく板に脚を引っ張らせない。
            reach = sum(self.legs[side][1])
            if (np.linalg.norm(delta)>.42*reach or np.linalg.norm(goal[:2]+delta)>.68*reach
                    or (deck and not len(deck.levels(anchor,pose)))):
                pin = None
            else:
                self.shift[side] = delta
        if pin is None:
            self.shift[side] *= max(0.,1.-dt/self.EASE)
        self.pins[side] = pin
        goal[:2] += self.shift[side]
        goal[2] += grade@self.shift[side]

    def plane(self, deck, pose, root, ankle, points, reference):
        """左右・前後の高さを測る。橋の頂上など面をまたぐ所では両側を使う。"""
        lo, hi = points[:,:2].min(0), points[:,:2].max(0)
        center = ankle[:2]+(lo+hi)*.5
        dx,dy = np.maximum((hi-lo)*.5,self.half*.6)
        offsets = np.array([[0,0],[-dx,0],[dx,0],[0,-dy],[0,dy]])
        xy = (center+offsets) @ root[:2,:2].T + root[:2,3]
        z = root[2,3]
        levels = []
        for p in xy:
            candidates = deck.levels(p,pose)
            height = min(candidates,key=lambda a:abs(a-reference),default=np.nan)
            # 同じモデルの別の階には接地しない。
            if abs(height-reference) > MAX_GRADE*np.linalg.norm(p-xy[0])+EPS:
                height = np.nan
            levels.append((height-z)/self.scale)
        levels = np.asarray(levels)
        ok = np.isfinite(levels)
        if ok.sum()<3: return None
        A = np.column_stack((offsets[ok],np.ones(ok.sum())))
        plane,_,rank,_ = np.linalg.lstsq(A,levels[ok],rcond=None)
        if rank<3: return None
        grade = plane[:2]
        # 凸の折れ目では最も高い点まで持ち上げる。
        z0 = np.max(levels[ok]-offsets[ok]@grade)
        return grade, z0+(ankle[:2]-center)@grade

    def apply(self, game, D, P, dt=0.):
        r = game.rider
        if (r and r.airborne) or (not r and game.clips.air is not None) or busy(game.clips):
            self.reset()
            return
        decks = [(d,sample(d.obj,game.time)) for d in r.decks] if r else []
        root = game.actor_transform() @ game.st.root
        if dt>0 and self.work.feet is None: self.work.raise_feet(game,D,P,dt,root)
        if not decks and not (r and r.deck):
            from ..move.live_pose import sole as native_sole
            if native_sole(self,game,D,P,dt,root,Plant):return
        targets = []
        adjusted = False
        drop = 0.
        for side,((u,k,f,t),(a,b),(heel,toe)) in enumerate(self.legs):
            step = self.work.feet[side] if self.work.feet is not None else None
            ankle = P[f].copy()
            if step:
                xy,angle,lift,old_rot,blend,floor = step
                ankle[:2] = root[:2,:2].T@(xy-root[:2,3])/self.scale**2
                D[[f,t]] = rotz(angle)@game.clips.kind["idle"][0][[f,t],0]
                adjusted = True
            points = heel@D[f].T + toe@D[t].T
            hit=None
            if decks:
                center = ankle[:2]+(points[:,:2].min(0)+points[:,:2].max(0))*.5
                xy = root[:2,3]+root[:2,:2]@center
                hit = self.under(decks,xy,root[2,3],self.supports[side])
            if r and r.deck:
                # 同一の連続した坂では、遠くへ振り出した足の高低差が段差上限を超える。
                own = self.under([(r.deck,sample(r.deck.obj,game.time))],xy,r.z,
                                 reach=MAX_GRADE*np.linalg.norm(xy-game.pos))
                if own and (hit is None or own[2]>hit[2]+EPS): hit = own
            deck,pose,reference = hit if hit else (None,None,root[2,3])
            self.supports[side] = deck
            plane = self.plane(deck,pose,root,ankle,points,reference) if deck else None
            goal = ankle.copy()
            grade = np.zeros(2)
            clearance = max(0.,goal[2]+points[:,2].min())
            if step:
                clearance = lift/self.scale
                if plane is None: plane = grade,0.
            if plane is not None and (step or np.linalg.norm(plane[0])>EPS or abs(plane[1])>EPS or len(decks)>1):
                adjusted = True
                grade, height = plane
                normal = unit(np.array([-grade[0],-grade[1],1.]))
                # 靴の造形で前後の接地点に差がある場合は、両方が接地する
                # 姿勢だけで傾きを補う。蹴り出しのかかとは下ろさない。
                adjust = np.eye(3)
                # 旋回中は足自身の前後軸で測る。体の向きを使うと支持脚まで動く。
                aligned = points@rotz(angle) if step else points
                x = aligned[:,0]
                rear = x < x.min()+np.ptp(x)*.33
                if rear.any() and (~rear).any():
                    back = aligned[rear][np.argmin(aligned[rear,2])]
                    front = aligned[~rear][np.argmin(aligned[~rear,2])]
                    diff = front-back
                    weight = np.clip((.018-max(abs(diff[2]),0. if step else clearance)*self.scale)/.010,0.,1.)
                    if diff[0]>self.half and weight>0:
                        adjust = between(np.array([-diff[2]*weight,0.,diff[0]]),Z)
                        if step: adjust = rotz(angle)@adjust@rotz(-angle)
                rotation = between(Z,normal)@adjust
                D[f] = rotation@D[f]
                D[t] = rotation@D[t]
                # 元の平地での蹴り上げ・つま先立ちの高さを面の法線方向に残す。
                low = (points@adjust[2]).min()
                goal[2] = height + (clearance-low)/normal[2]
                points = points@rotation.T
            if step:
                if blend<1.:
                    D[[f,t]] = slerp(old_rot,D[[f,t]],blend)
                    points = heel@D[f].T+toe@D[t].T
                    if floor is not None:
                        goal[2] = (floor+lift-root[2,3])/self.scale-points[:,2].min()
                    else:
                        goal[2] = height+clearance/normal[2]-(points[:,2]-points[:,:2]@grade).min()
                self.shift[side] = 0.
                self.pins[side] = None
                if not lift and (deck or not (r and r.deck)):
                    j = self.contact[side]
                    xy = root[:2,3]+root[:2,:2]@(goal[:2]+points[j,:2])
                    self.pins[side] = Plant(deck,j,deck.local(xy,pose) if deck else xy)
            elif dt>0:
                if (deck and plane is None) or (not deck and r and r.deck):
                    self.pins[side] = None
                    self.shift[side] = 0.
                else:
                    self.plant(side,deck,pose,root,points,goal,grade,clearance,dt)
                    adjusted |= bool(np.linalg.norm(self.shift[side])>EPS)
            targets.append(goal)
            # 低い側へ届く分だけ腰を下げる。脚を引き伸ばさない。
            d = P[u]-goal
            limit = np.sqrt(max(0.,((a+b)*.9998)**2-d[:2]@d[:2]))
            drop = max(drop,d[2]-limit)
        self.work.feet = None
        if not adjusted: return
        P[:,2] -= drop
        for side,goal in enumerate(targets): self.bend(D,P,side,goal)
        self.rig.helpers(D,{"ElbowBend.L","ElbowBend.R"})
        game.clips.place(D,P)

    def bend(self, D, P, side, goal):
        """足首が goal に来るように脚を曲げる（向き D だけ。位置は後で place が付け直す）"""
        (u,k,f,t),(a,b),_ = self.legs[side]
        axis = goal-P[u]
        length = np.clip(np.linalg.norm(axis),abs(a-b)+EPS,a+b-EPS)
        e = unit(axis)
        # 沿っていたひざの面を保ち、伸び切り付近だけ正面で補う。
        old = P[k]-P[u]
        direction=unit(P[f]-P[u])
        bend = old - direction*(old@direction)
        forward = D[self.rig.i["Pelvis"],:,0]
        pole = bend + forward*max(0.,.035*a-np.linalg.norm(bend))
        pole = unit(pole-e*(pole@e))
        x = (a*a-b*b+length*length)/(2*length)
        thigh = e*x+pole*np.sqrt(max(0.,a*a-x*x))
        D[u] = _leg_rotation(old,thigh)@D[u]
        D[k] = _leg_rotation(P[f]-P[k],length*e-thigh)@D[k]
