# Copyright (c) 2026 Lida
"""離れる足場と急旋回。支持脚を残し、反対の足を一歩ずつ運ぶ。"""
from dataclasses import dataclass
import math
import numpy as np
from .mesh import rotz
from .tracks import sample
from .platforms import STEP, EPS


def _busy(clips):
    """跳んでいる・素材の動きをしている間は、踏み替えも歩調の調整もしない"""
    return getattr(clips, "busy", clips.air is not None)


def smooth(t):
    t = min(1.,max(0.,t))
    return t*t*(3-2*t)


@dataclass
class Step:
    side: int
    start: np.ndarray
    end: np.ndarray
    angle: float
    duration: float
    lift: float


class Gait:
    """歩き・走りの1周で、足がいつ離れ、そのとき体のどれだけ後ろにあるかの表（骨格の単位）"""
    LIFT = .014         # 靴底がこの高さ m を超えたら離れたとみなす。固定を外す高さと同じ

    def __init__(self,fit,clips):
        from ..play import WALK,RUN
        self.walk,self.slow = WALK,.35*WALK
        self.stride = WALK*clips.time["walk"],RUN*clips.time["run"]
        self.x, self.gap, self.off = {},{},{}
        for name in ("walk","run"):
            D,P = clips.kind[name]
            x,gap = [],[]
            for (_,_,f,t),_,(heel,toe) in fit.legs:
                z = np.stack([heel@D[f,i,2]+toe@D[t,i,2] for i in range(D.shape[1])]).min(1)
                x.append(P[f,:,0].copy())
                gap.append((P[f,:,2]+z)*fit.scale)
            self.x[name],self.gap[name] = np.array(x),np.array(gap)
            self.off[name] = [self._leave(g,x) for g,x in zip(gap,x)]

    def _leave(self,gap,x):
        """体の後ろで床から離れる位相"""
        up = gap>self.LIFT
        k = [i for i in range(len(up)) if up[i] and not up[i-1] and x[i]<0]
        return (max(k,key=lambda i:-x[i])/len(up)) if k else float(np.argmin(x)/len(x))

    def read(self,table,side,phase,run):
        """歩きと走りの割合 run で混ぜた値"""
        out = 0.
        for name,w in (("walk",1.-run),("run",run)):
            if w<=0: continue
            row = table[name][side]
            u = phase%1*len(row)
            i = int(u)
            out += w*(row[i%len(row)]*(1-u+i)+row[(i+1)%len(row)]*(u-i))
        return float(out)

    def pace(self,speed,run):
        """位相の進む速さ（Clips.step と同じ決まり）"""
        return max(speed,self.slow)/(self.stride[0]*(1-run)+self.stride[1]*run)

    def leave(self,side,run):
        """次に離れる位相。歩きと走りは同じ位相を保つので、差の小さい回り方で混ぜる"""
        a,b = self.off["walk"][side],self.off["run"][side]
        return (a+((b-a+.5)%1-.5)*run)%1


class Footwork:
    """計画は開始時の人物の向き、距離はm。板の移動と回転は別に追う。"""
    HURRY = 2.5         # 足の運びを速める上限（倍）
    HIGH = .05          # 立ち姿と混ざっている間に、振り出した足を上げる高さ m
    APART = .06,.09     # 止まるとき、足がこれより離れて残ったら踏み直す m（後ろの足、前の足）
    HOP = .22           # 踏み直しの秒数
    AGAIN = .08         # 止まりかけからの歩き直しで、足の運びを始めの位置へ戻してよい混ざり具合

    def __init__(self,fit):
        self.fit = fit
        self.clear()

    def clear(self):
        self.plan = []
        self.feet = None
        self.hop = [0.,0.]              # 踏み直しの残り秒
        self.held = [None,None]         # 踏み直しで離れる前に着いていた床の位置と、靴底の点
        self.left = np.zeros((2,2))     # 床を離れたときの、足のずれ

    def cadence(self,g,dt):
        """歩き始めは足が離れる所から始め、支えている足が体に置いていかれないように、足の運びを速める。

        立ち姿と混ざっている間は動きの歩幅が小さい。位相を速さだけで進めると、固定した足が後ろへ残り、
        届かせるために腰が沈む。"""
        clips = g.clips
        if _busy(clips): return
        gait,mix = self.fit.table(clips),clips.mix
        amount = mix["walk"]+mix["run"]
        run = mix["run"]/amount if amount>1e-6 else 0.
        if amount<=1e-3 or (amount<self.AGAIN and g.speed>1.5*amount*gait.walk):
            # 後ろに残っている足から踏み出す。そろっているときは左足。
            idle = clips.kind["idle"][1]
            left,right = (idle[leg[0][2],0,0]+x for leg,x in zip(self.fit.legs,self.fit.shift[:,0]))
            start = gait.leave(int(right<left-.03/self.fit.scale),run)
            if amount<=1e-3 or min((clips.move-gait.leave(side,run))%1 for side in (0,1))>.15:
                clips.move = start
                return
        # 先に離れる側の足が、離れる位置へ着くまでの残りを、動きと実際で比べる
        phase = clips.move
        ahead = [(gait.leave(side,run)-phase)%1 for side in (0,1)]
        side = int(ahead[1]<ahead[0])
        if self.fit.pins[side] is None: return
        end = gait.read(gait.x,side,gait.leave(side,run),run)
        plan = gait.read(gait.x,side,phase,run)-end
        real = float(g.P[self.fit.legs[side][0][2],0,0])-end
        if plan<=0: return
        rate = min(self.HURRY,plan/max(real,plan/self.HURRY))
        if rate<=1.: return
        clips.move = (phase+(rate-1.)*dt*gait.pace(g.speed,run))%1

    def raise_feet(self,g,D,P,dt,root):
        """立ち姿・歩き・走りを混ぜている間に、動きの上で浮いている足を床から離す。

        混ざった姿勢では足が上がりきらず、着いたままと判定されて体を引き留める。止まるときは、
        体から離れて残った足を踏み直す。"""
        clips,fit = g.clips,self.fit
        if _busy(clips) or (g.rider and g.rider.airborne): return
        mix = clips.mix
        amount = mix["walk"]+mix["run"]
        run = mix["run"]/amount if amount>1e-6 else 0.
        blend = 1e-3<amount<.97 or (amount>=.97 and .03<run<.97)
        # 定常歩行では stopping と late がともに偽。踏み直し中でなければ
        # 足裏の全頂点と周期表をもう一度評価する必要はない。
        if not blend and not any(self.hop):
            if amount>=.9 or (g.rider and g.rider.deck): return
            if max(map(abs,fit.shift.flat))*fit.scale<=self.APART[0]*.7: return
        gait = fit.table(clips)
        lows = [(P[f,2]+(heel@D[f,2]+toe@D[t,2]).min())*fit.scale for (_,_,f,t),_,(heel,toe) in fit.legs]
        if not any(self.hop) and not (g.rider and g.rider.deck):
            # 体から離れて残った足を、後ろの足から順に、片足ずつ踏み直す。
            real = [float(P[leg[0][2],0]+x) for leg,x in zip(fit.legs,fit.shift[:,0])]
            behind = int(real[1]<real[0])
            # 立ち止まるとき。速さの方が混ぜる割合より先に落ちる
            stopping = amount<.9 and g.speed<.8*amount*gait.walk
            # 急に減速して、動きの上で離れる位置よりも後ろまで脚が伸びたとき
            end = gait.read(gait.x,behind,gait.leave(behind,run),run)
            late = blend and amount>.1 and real[behind]<end-self.APART[0]/fit.scale
            for side,apart in zip((behind,1-behind),self.APART):
                if not (stopping or (late and side==behind)): continue
                pin = fit.pins[side]
                if pin and pin.deck is None and np.linalg.norm(fit.shift[side])*fit.scale>apart and lows[1-side]<.03:
                    self.hop[side],self.held[side] = self.HOP,(*pin.xy.tolist(),pin.point)
                    break
        busy = any(self.hop)
        moved = False
        for side,((_,_,f,t),_,(heel,toe)) in enumerate(fit.legs):
            high,low = None,lows[side]
            if self.hop[side]>0.:
                self.hop[side] = max(0.,self.hop[side]-dt)
                u = 1.-self.hop[side]/self.HOP
                high = self.HIGH*16*u*u*(1-u)**2
                fit.pins[side] = None
                if self.held[side]:
                    # 床を離れるまでは、体が進んでも同じ所に留める
                    x,y,j = self.held[side]
                    now = P[f,:2]+D[f,:2]@heel[j]+D[t,:2]@toe[j]
                    self.left[side] = root[:2,:2].T@(np.array([x,y])-root[:2,3])/fit.scale**2-now
                    if u>.15: self.held[side] = None
                fit.shift[side] = self.left[side]*(1.-smooth((u-.15)/.7))
                # 浮いている足のずれは、この後の固定の処理が戻す。その分を先に足しておく。
                if max(low,high)>.006: fit.shift[side] /= max(1.-dt/fit.EASE,.1)
            elif blend:
                # 混ざった姿勢は靴底が床へ沈むこともある。支えている足も床の高さへ戻す。
                high = 0. if busy else max(0.,min(gait.read(gait.gap,side,clips.move,run),self.HIGH))*min(1.,amount/.1)
            if high is not None and low<high:
                fit.bend(D,P,side,P[f]+np.array([0.,0.,(high-low)/fit.scale]))
                moved = True
        if moved: clips.place(D,P)

    def separation(self,g):
        """現在の支持点が離れ始める前に、両足が収まる着地先を探す。"""
        r = g.rider
        if not r or not r.deck or len(r.decks)<2: return None
        pins = self.fit.pins
        if not all(p and p.deck for p in pins) or pins[0].deck is pins[1].deck: return None
        if not any("frames" in p.deck.obj for p in pins): return None
        now, future = [],[]
        for p in pins:
            a,b = sample(p.deck.obj,g.time),sample(p.deck.obj,g.time+.65)
            xy = p.world(a)
            h = min(p.deck.levels(xy,a),key=lambda v:abs(v-r.z),default=r.z)
            now.append(np.r_[xy,h])
            future.append(np.r_[p.world(b),b[2]+(h-a[2])*b[4]/a[4]])
        delta = future[0]-future[1]
        widening = np.linalg.norm(delta[:2])>=max(.23,np.linalg.norm((now[0]-now[1])[:2])+.055)
        rising = abs(delta[2])>=STEP and abs(delta[2])>abs(now[0][2]-now[1][2])+EPS
        if not (widening or rising):
            # 低速でも、主足場に運ばれた先で反対側の足の下が空くなら先に退避する。
            other = int(pins[0].deck is r.deck)
            # 固定点自体は板と一緒に動く。毎回そこから予測すると低速の離脱を見逃す。
            neutral = g.pos+rotz(g.yaw)[:2,:2]@self.rest[other]
            predicted,_ = r.deck.carry(neutral,g.time,g.time+.65)
            board = pins[other].deck
            if not len(board.levels(neutral,sample(board.obj,g.time))): return None
            if len(board.levels(predicted,sample(board.obj,g.time+.65))): return None
        # 優先は体を運ぶ側。狭い板なら反対側も試す。
        first = int(pins[1].deck is r.deck)
        for i in (first,1-first):
            deck = pins[i].deck
            pose = sample(deck.obj,g.time)
            vec = now[i][:2]-now[1-i][:2]
            if np.linalg.norm(vec)<EPS: continue
            vec /= np.linalg.norm(vec)
            for direction in (vec,rotz(30)[:2,:2]@vec,rotz(-30)[:2,:2]@vec):
                for length in (.21,.27,.33):
                    offset = length*direction
                    center = g.pos+offset
                    if self.room(g,deck,pose,center,g.yaw):
                        return i,deck,offset
        return None

    def room(self,g,deck,pose,center,yaw):
        """靴の前後左右と体の中心が同じ高さ帯の面に入り、壁で押し戻されない。"""
        if np.linalg.norm(g.walkable(center.copy())-center)>.001: return False
        rotation = rotz(yaw)[:2,:2]
        positions = [center]
        for j,(_,_,(a,b)) in enumerate(self.fit.legs):
            v = a+b
            lo,hi = v[:,:2].min(0),v[:,:2].max(0)
            for x in (lo[0],hi[0]):
                for y in (lo[1],hi[1]):
                    positions.append(center+rotation@(self.rest[j]+np.array([y,-x])*self.fit.scale))
        for p in positions:
            if not any(abs(z-g.rider.z)<=STEP+EPS and z>=g.st.height(*p)-EPS for z in deck.levels(p,pose)):
                return False
        return True

    def begin(self,g,angle):
        fit = self.fit
        r = g.rider
        if _busy(g.clips) or (r and r.airborne): return
        if not (r and r.deck and len(r.decks)>1) and abs(angle)<70: return
        idle = g.clips.kind["idle"][1][:,0]
        ids = [leg[0][2] for leg in fit.legs]
        self.rest = (idle[ids] @ g.st.root[:3,:3].T)[:,:2]
        rescue = self.separation(g)
        if not rescue and abs(angle)<70: return
        self.kind = "transfer" if rescue else "turn"
        self.deck = rescue[1] if rescue else (r.deck if r else None)
        self.time,self.origin,self.yaw = g.time,g.pos.copy(),g.yaw
        R = rotz(self.yaw)[:2,:2]
        live = hasattr(g,"P") and g.time>0
        P = g.P[:,0] if live else idle
        D = g.D[:,0] if live else g.clips.kind["idle"][0][:,0]
        self.rotations = [D[[f,t]].copy() for (_,_,f,t),_,_ in fit.legs]
        self.start = (P[ids] @ g.st.root[:3,:3].T)[:,:2]
        self.start = np.column_stack((self.start,np.zeros(2)))
        self.offset = np.zeros(2)
        self.from_decks = list(fit.supports)
        self.start_z = []
        for (_,_,f,t),_,(heel,toe) in fit.legs:
            low = np.min((heel@D[f].T+toe@D[t].T)[:,2])
            self.start_z.append(g.actor_transform()[2,3]+(P[f,2]+low)*fit.scale)
        self.elapsed = 0.
        feet = self.start.copy()
        def add(side,xy,heading,body,seconds,lift):
            end = np.r_[xy,heading]
            self.plan.append(Step(side,feet[side].copy(),end,body,seconds,lift))
            feet[side] = end
        if rescue:
            i,_,delta = rescue
            self.offset = R.T@delta
            for side in (i,1-i):
                add(side,self.rest[side]+self.offset,0.,0.,.20,.075)
        else:
            # 狭い縁で回頭の着地点が無ければ、通常の操舵を残す。
            n = math.ceil(abs(angle)/60.)
            inside = 0 if angle>0 else 1
            if self.deck:
                pose = sample(self.deck.obj,g.time)
                if not all(self.room(g,self.deck,pose,g.pos,self.yaw+angle*j/n) for j in range(1,n+1)):
                    return
            if np.max(np.linalg.norm(feet[:,:2]-self.rest,axis=1))>.085:
                # 移動中の長い歩幅を先に戻す。浮いている側を先にする。
                first = int(self.start_z[1]>self.start_z[0]) if bool(fit.pins[0])==bool(fit.pins[1]) else int(fit.pins[0] is not None)
                for side in (first,1-first):
                    add(side,self.rest[side],0.,0.,.13,.052)
            for j in range(n):
                heading = angle*(j+1)/n
                for k,side in enumerate((inside,1-inside)):
                    xy = rotz(heading)[:2,:2]@self.rest[side]
                    add(side,xy,heading,angle*(j+(k+1)*.5)/n,.13,.055)
        self.total = sum(step.duration for step in self.plan)

    def drive(self,g,angle,dt):
        """1固定ステップ進める。通常の移動と同じ押し出しと着地判定を経由する。"""
        if _busy(g.clips) or (g.rider and g.rider.airborne):
            self.clear()
            return None
        if not self.plan: self.begin(g,angle)
        if not self.plan:
            self.cadence(g,dt)
            return None
        self.elapsed += dt
        remain = self.elapsed
        feet = self.start.copy()
        body = 0.
        moved = set()
        for step in self.plan:
            i = step.side
            if remain<step.duration-EPS:
                break
            feet[i] = step.end
            moved.add(i)
            body = step.angle
            remain -= step.duration
        done = self.elapsed>=self.total-EPS
        u = 1. if done else min(1.,remain/step.duration)
        w = smooth(u)
        feet[i] = step.start*(1-w)+step.end*w
        body += (step.angle-body)*w
        origin,turn = self.origin,0.
        end = g.time+dt
        if self.deck: origin,turn = self.deck.carry(origin,self.time,end)
        R = rotz(self.yaw+turn)[:2,:2]
        target = origin+R@self.offset*smooth(self.elapsed/self.total)
        self.feet = []
        for j,(x,y,yaw) in enumerate(feet):
            p = origin+R@np.array([x,y])
            source = self.from_decks[j]
            blend = 1. if j in moved else (w if i==j else 0.)
            old_z = self.start_z[j]
            spin = 0.
            if source and blend<1.:
                a,b = sample(source.obj,self.time),sample(source.obj,end)
                old_z = b[2]+(old_z-a[2])*b[4]/a[4]
                spin = b[3]-a[3]
            if source and source is not self.deck and j not in moved:
                old = self.origin+rotz(self.yaw)[:2,:2]@self.start[j,:2]
                carried,_ = source.carry(old,self.time,end)
                p += (carried-origin-R@self.start[j,:2])*(1-w if i==j else 1.)
            lift = step.lift*16*u*u*(1-u)**2 if i==j else 0.
            # 踏み出すまで支えている靴の向きと高さを保つ。段の縁で瞬間的に落とさない。
            floor = None
            if self.kind=="transfer" and blend<1. and self.deck:
                landing = origin+R@step.end[:2]
                levels = self.deck.levels(landing,sample(self.deck.obj,end))
                z = min(levels,key=lambda h:abs(h-old_z),default=old_z)
                floor = old_z+(z-old_z)*blend
            old_rot = rotz(spin-turn-body)@self.rotations[j]
            self.feet.append((p,yaw-body,lift,old_rot,blend,floor))
        self.swing = i if not done else None
        g.yaw = self.yaw+turn+body
        if done: self.plan = []
        return target
