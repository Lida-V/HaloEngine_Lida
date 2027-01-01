# Copyright (c) 2026 Lida
"""MP26。許していない接触を直す。正しい接触と、握っている区間は動かさない。

  手・腕と物・人・地面   縁を横切る手は、縁の外で上げてから前へ出す（戻すときは引いてから下ろす）なめらかな道へ替える。だめなら、抜けるいちばん小さい量だけ外へ逃がす
  離れすぎ               触れているはずの手を、相手の面へ寄せる
  体と物・人             通り道を、カット全体で同じ量だけ横へずらす（途中でよける動きは作らない）
  放した後の追従         物を、放した時の場所へ留める
1つごとに、体の中の交差・関節・足・面・揺れ（MP25 と同じ検査）と、ほかの接触を測り直し、悪くなれば戻す。
"""
import numpy as np
from ..core.coords import m_to_mm,mm_to_m
from ..move.tools import exp,log,ss5,ss,unit
from . import checks,joints,limbs,touch
from .checks import BAD
from .unpierce import Fixer,crease,table

AWAY_MM = (4.,8.,12.,18.,26.,36.,50.,65.,85.,105.)   # 手先を逃がす量
PATH_MM = (10.,20.,35.,50.,70.)             # 通り道をずらす量
LEAD_S,TRAIL_S = .6,.5                       # 縁を越える前後の、軌道を引き直す時間
SIDE_MM = (0.,40.,80.,120.)                      # 縁の外で通る点を、体の横へずらす量
LIFT_MM = (0.,35.,70.)                        # 同じ点を、普段の高さから上げる量
BONE_SHAKE_MM = 20.                         # 手を動かす直しで、指先・袖の1コマの折れの増加の上限（24fps）【仮】
WRIST_EXTRA = 45.                          # 手首が、始まりと終わりの向きの差より余計に回ってよい角度。元の動きがもっと回っていれば、その1割増しまで【仮】
WRIST_TILT = 45.                           # 直しで許す手首の傾き。元の動きがもっと傾いていれば、その角度まで。どちらも5度の余裕【仮】
ELBOW_BACK = unit(np.array([-.6,.3,-.8]))  # 縁の外で手を上げるときのひじの向き（胸の枠。後ろ・少し外・下）【仮】
FIX_MM = 3.                                # これより深ければ、故障に届かない接触も直しを試す【仮】
NEAR_MM = 40.                               # 離れた手を寄せてよい量
SAMPLES = 16


def cost(rows):
    """許していない接触の重さ。長さ＋深さ。裾と髪は、払えば動く物なので小さく数える"""
    out = 0.
    for q in rows:
        if not q["allowed"]:
            soft = any(z in ("裾","髪") for _,z in q["sides"])
            out += (q["length_mm"]+4*q["depth_mm"])*(.1 if soft else 1.)
    return out


def through(x,a,b,v,point):
    """a〜b コマの道 x を、v コマで point を通る、いちばんなめらかな道に替える。両端は元の位置・速さ・加速のまま"""
    n = b-a+5                       # 前後2コマずつは元のまま
    D = np.diff(np.eye(n),n=3,axis=0)
    fixed = np.unique(np.r_[0,1,2,n-3,n-2,n-1,v-a+2])
    free = np.setdiff1d(np.arange(n),fixed)
    y = x[a-2:b+3].astype(float).copy()
    y[v-a+2] = point
    y[free] = np.linalg.lstsq(D[:,free],-D[:,fixed]@y[fixed],rcond=None)[0]
    out = x.astype(float).copy()
    out[a-2:b+3] = y
    return out


def bend(rig,D,sd):
    """前腕に対する手の向き (F,3,3)"""
    return joints.between_bones(D,rig,"Forearm."+sd,"Hand."+sd)


def travel(L):
    """手首が回った角度の合計と、始まりと終わりの向きの差（度）"""
    size = lambda R:np.degrees(np.linalg.norm(log(R),axis=-1))
    return float(size(L[:-1].swapaxes(-1,-2)@L[1:]).sum()),float(size(L[0].T@L[-1]))


def wrist(rig,p,q,sd,a,b):
    """a〜b コマの手首の動きが、直しで不自然になっていれば理由。行きすぎて戻る回転と、深い折れを見る"""
    f = np.arange(a,b+1)
    (old,_),(new,net) = (travel(bend(rig,z.D[:,f],sd)) for z in (p,q))
    if new>max(1.1*old,net+WRIST_EXTRA):
        return f"手首が合計 {new:.0f}度 回る（要るのは {net:.0f}度、前は {old:.0f}度）"
    tilt = []
    for z in (p,q):
        A = joints.angles(rig,z.D[:,f])
        tilt.append(np.hypot(A["手首.手のひら側."+sd],A["手首.親指側."+sd]))
    if tilt[1].max()>max(tilt[0].max(),WRIST_TILT)+5:
        return f"手首が {a+int(tilt[1].argmax())}コマで {tilt[1].max():.0f}度 折れる（前は最大 {tilt[0].max():.0f}度）"
    return None


class Mender:
    def __init__(self,scene,protect=(),say=lambda m:None,ready=None):
        self.x,self.protect,self.say = scene,protect,say
        self.fix = dict(ready or {})        # 人物 → (Fixer, その人の体の中の交差)
        self.steps,self.blocked,self.near = [],[],[]

    def body(self,who):
        """体の中の交差と関節・面の検査。最初に要るときだけ測る"""
        if who not in self.fix:
            p = self.x.plans[who]
            f = Fixer(self.x.s,p,self.protect if who==self.x.main else ())
            f.steps,f.blocked = [],[]
            self.fix[who] = f,f.scan(p)
        return self.fix[who]

    def all(self,x,frames=None):
        return x.expand(x.scan(frames)+x.ground(frames))

    def block(self,text,frames,why):
        for b in self.blocked:
            if b["part"]==text and b["first"]==min(frames):
                b["reasons"] = list(dict.fromkeys(b["reasons"]+[why]))
                return
        f = sorted(frames)
        self.blocked.append(dict(part=text,first=int(f[0]),last=int(f[-1]),frame=int(f[len(f)//2]),reasons=[why]))

    def lock(self,who):
        """手を動かさないコマ。握って運ぶ間と、触れる・離すの間"""
        out = {sd:np.zeros(self.x.p.F,bool) for sd in "LR"}
        for rule in self.x.rules:
            if rule["人物"]==who:
                for z in rule["zones"]:
                    if z[-2:] in (".L",".R") and z.startswith(("手","前腕")):
                        out[z[-1]][rule["first"]:rule["last"]+1] = True
        return out

    def weigh(self,who,q,want,label,how,frames,kind):
        """1案の判定。採れば場面を差し替えて True"""
        self.say(f"{label}　{how}")
        x = self.x
        p = x.plans[who]
        y = x.swap(who,q)
        changed = np.flatnonzero((np.abs(q.P-p.P).max((0,2))>1e-7)|(np.abs(q.D-p.D).max((0,2,3))>1e-7)|(np.abs(q.root-p.root).max((1,2))>1e-7))
        ids = sorted({min(x.p.F-1,max(0,f+k)) for f in changed for k in (-1,0,1)})
        old,new = ([r for r in self.rows if r["frame"] in set(ids)],self.all(y,ids))
        log = dict(who=who,part=label,layer=kind,how=how,first=int(min(frames)),last=int(max(frames)))
        a,b = (cost([r for r in rows if want(r)]) for rows in (old,new))
        log.update(before=round(a),after=round(b))
        why = mark = None
        if b>.25*a:
            why = f"接触の重さが {a:.0f}→{b:.0f} で、十分に減らない"
        else:
            # 相手ごとに、新しい接触が増えないこと
            def split(rows):
                d = {}
                for r in rows:
                    if not r["allowed"] and not want(r):
                        k = tuple(sorted(map(str,r["sides"])))
                        d[k] = d.get(k,(0,))[0]+cost([r]),r
                return d
            c,d = split(old),split(new)
            for k,(v,r) in d.items():
                if v>1.1*c.get(k,(0,))[0]+20:
                    names = "と".join(f"{s[0]}の{touch.pierce.show(s[1])}" if s[0] else s[1] for s in r["sides"])
                    why = f"{names}の接触が {r['frame']}コマで新しく出る"
                    break
        if not why:
            if kind=="通り道":
                why = self.floor(p,q)
            else:
                fixer,rows = self.body(who)
                sides = {"."+z[-1] for r in self.rows for a,z in r["sides"] if a==who and z[-2:] in (".L",".R") and want(r)} or {".L",".R"}
                arm = {z+sd for z in ("上腕","前腕") for sd in sides}
                q,mark,_ = fixer.build(q,None,lambda f,v:fixer.tuck(q,f,v,arm),changed)      # 曲げたひじから出る肌は、袖の内側へ
                y = x.swap(who,q)
                why,rows2,more = fixer.weigh(p,q,rows,None,label,kind,how,list(changed),1.,slack=4.,shake=BONE_SHAKE_MM)
                if not why:
                    log["moved_mm"] = more["moved_mm"]
                    if "hidden" in more:
                        log["hidden"] = more["hidden"]
                    self.fix[who] = fixer,rows2
        if why:
            if kind!="通り道" and mark is not None:
                fixer.shapes.drop(q,mark)
            self.block(label,frames,f"{how}：{why}")
            return False
        if kind=="通り道":
            log["moved_mm"] = round(float(m_to_mm(np.abs(q.root-p.root).max())),1)
            self.fix.pop(who,None)
        self.x = y
        self.rows = [r for r in self.rows if r["frame"] not in set(ids)]+new
        self.steps.append(log)
        return True

    def floor(self,p,q):
        """通り道をずらしても、足の下の高さが同じか"""
        w,rig = self.x.s.world,self.x.s.rig
        for sd in "LR":
            i = rig.i["Foot."+sd]
            a,b = (np.einsum("fij,fj->fi",u.root[:,:3,:3],u.P[i])+u.root[:,:3,3] for u in (p,q))
            gap = m_to_mm(np.abs(w.height(a[:,0],a[:,1])-w.height(b[:,0],b[:,1])))
            if gap.max()>1.:
                return f"ずらした先の床の高さが {gap.max():.0f}mm 違う"
        return None

    # ---- 手 ----
    def hands(self):
        done = set()
        while True:
            groups = {}
            for r in self.rows:
                if r["allowed"]:
                    continue
                for i,(who,zone) in enumerate(r["sides"]):
                    if who and zone[-2:] in (".L",".R") and zone.startswith(("手","前腕")):
                        other = r["sides"][1-i]
                        groups.setdefault((who,zone[-1],other[0] or other[1]),[]).append(r)
            todo = []
            for k,v in groups.items():
                v.sort(key=lambda r:r["frame"])
                part = [[v[0]]]
                for r in v[1:]:         # 離れた時刻の接触は、別々に直す
                    if r["frame"]-part[-1][-1]["frame"]>max(2,.13*self.x.p.fps):
                        part.append([])
                    part[-1].append(r)
                todo += [(k,g) for g in part if self.heavy(g) and not any(d[0]==k and d[1]-6<=g[0]["frame"]<=d[2]+6 for d in done)]
            if not todo:
                return
            k,g = max(todo,key=lambda q:cost(q[1]))
            done.add((k,g[0]["frame"],g[-1]["frame"]))
            self.hand(*k,g)

    def heavy(self,rows):
        return any(r["depth_mm"]>=min(FIX_MM,touch.DEEP_MM) and ("step" in r or r["length_mm"]>=touch.LONG_MM or "地面"==r["sides"][1][1]) for r in rows) and any(
            not any(z in ("裾","髪") for _,z in r["sides"]) for r in rows)

    def hand(self,who,sd,other,rows):
        x = self.x
        p = x.plans[who]
        rig = x.s.rig
        label = f"{who}の{'右' if sd=='R' else '左'}手と{other}"
        lock = self.lock(who)[sd]
        zones = {"手."+sd,"前腕."+sd}
        frames = sorted({min(p.F-1,f) for r in rows for f in ((r["frame"],r["frame"]+1) if "step" in r else (r["frame"],))})
        lo,hi = frames[0]-2,frames[-1]+2       # 直す区間。まわりに元からある接触（握る前に机へ軽く触れる等）は、増えないことだけを見る
        def want(r):
            return lo<=r["frame"]<=hi and any(a==who and z in zones and (b or n)==other for (a,z),(b,n) in (r["sides"],r["sides"][::-1]))
        free = [f for f in frames if not lock[f]]
        if not free:
            self.block(label,frames,"触れてよい区間・握っている区間なので手を動かさない")
            return
        h = rig.i["Hand."+sd]
        base = {}
        k0 = x.names.index(who)*len(x.r.rest_v)
        near = x.only(who,zones,other)          # この手と相手の面だけの網目
        def left(q,f):
            """f コマの、この手と相手の接触の重さ。f+0.5 は次のコマとの真ん中"""
            i,u = int(f),f-int(f)
            if f not in base:
                base[f] = x.vertices(i,u)
            v = base[f]
            if q is not p:
                one = touch.pierce.Track(x.s,q,x.r,parts=near.parts if near else None)
                a = one.vertices(i)
                v = v.copy()
                v[k0:k0+len(a)] = a if not u else a+(one.vertices(i+1)-a)*u
            f = i
            return cost(x.expand(x.rows(near.run(v),f,mesh=near) if near else [])+(x.expand([r for r in (x if q is p else x.swap(who,q)).ground([f]) if r["who"]==who and r["zone"] in zones]) if other=="地面" else []))
        soft = self.ease(lock)[:,None]
        tried = 0
        own = frozenset(i for i,g in enumerate(x.r.names) if g[1] in zones|{"上腕."+sd})
        def inner(q,f):
            """f コマの、この腕と、離れた部位との交差。布の重なりは最後の検査で見る。部位の組ごとの (長さ, 深さ)"""
            v = touch.pierce.Track(x.s,q,x.r)
            v.relations = (touch.pierce.LIMB,)
            d = {}
            for g in v.rows(x.r.cross(v.vertices(f),v.relations,own),f):
                if g["count"]:
                    i = (g["relation"],)+tuple(sorted(x.r.names[c][1] for c in g["pair"]))
                    a,b = d.get(i,(0,0))
                    d[i] = a+g["length_mm"],max(b,g["depth_mm"])
            return d
        inside,reasons = {},[]
        usual = table(self.body(who)[1],x.r)        # 動き全体で、部位の組ごとに元からどれだけ交差しているか
        failed = set()
        for how,need,aim,shape in self.ways(who,sd,p,rows,free,other,left):
            if shape in failed:             # 体に当たった形は、時刻だけ変えて何度も試さない
                continue
            ease = np.ones_like(soft) if aim is not None else soft      # 引き直した道は、もう触れる区間へつながっている
            need = need*ease
            if np.abs(need).max()<1e-6:
                continue
            q = limbs.clone(p)
            f = np.flatnonzero((np.abs(need)>1e-6).any(1))
            short = limbs.arm(rig,q,sd,f,p.P[h,f]+need[f])
            if m_to_mm(short.max()*x.s.scale)>45:      # 少し足りないだけなら、伸ばしきった所で測って決める
                reasons.append(f"{how}：腕の長さが足りず、届かない")
                continue
            if aim is not None:         # ひじの向きと、前腕に対する手の向き
                aim(q)
            moved = np.flatnonzero((np.abs(need)>mm_to_m(3)).any(1))
            if not len(moved):
                continue
            stiff = wrist(rig,p,q,sd,max(0,moved[0]-2),min(p.F-1,moved[-1]+2))
            if stiff:
                reasons.append(f"{how}：{stiff}")
                continue
            look = [g for g in range(max(0,min(frames[0]-3,moved[0])),min(p.F,max(frames[-1]+4,moved[-1]+1))) if not lock[g]]
            if not look:
                continue
            limit = .1*max(1.,sum(left(p,g) for g in look if lo<=g<=hi))
            total = 0.
            for g in sorted(look+[g+.5 for g in look[:-1]],key=lambda g:abs(g-frames[0])):
                total += left(q,g) if lo<=g<=hi else max(0,left(q,g)-1.1*left(p,g)-5)
                if total>limit:
                    break
            if total>limit:
                self.near.append((how,g))
                continue
            bad = None
            look = sorted(set(look[::max(1,len(look)//10)])|{g for g in frames if not lock[g]})
            for g in look:              # 全部を測る前に、自分の体へ入る案を落とす
                if g not in inside:
                    inside[g] = inner(p,g)
            for g in look:
                for i,(mm,deep) in inner(q,g).items():
                    old = usual.get(i,dict(length={},depth=0.))
                    gain = mm-inside[g].get(i,(0,0))[0]
                    if crease(i,gain,deep) and gain>.15*max(old["length"].values(),default=0.) and deep>1.1*old["depth"]:
                        bad = f"{touch.pierce.words(i[0],i[1:],())}する（{g}コマで {gain:.0f}mm・深さ {deep:.1f}mm）"
                        break
                if bad:
                    break
            if bad:
                reasons.append(f"{how}：{bad}")
                continue
            tried += 1
            if self.weigh(who,q,want,label,f"{how}（最大 {m_to_mm(np.linalg.norm(need,axis=1).max()*x.s.scale):.0f}mm）",frames,"骨"):
                return
            if shape:
                failed.add(shape)
            if tried==8:
                return
        self.reasons = reasons
        for q in reasons[:3]:
            self.block(label,frames,q)
        if not tried and not reasons:
            self.block(label,frames,f"縁の外を通る道・手先を {AWAY_MM[-1]:g}mm まで動かす、のどれでも抜けない")

    def ways(self,who,sd,p,rows,free,other,left):
        """(説明, 手首の移動 (F,3), ひじと手の向きを決める関数) を、動きの変わり方が小さい順に"""
        x,rig = self.x,self.x.s.rig
        h = rig.i["Hand."+sd]
        fixer = self.body(who)[0]
        a,n = next((a,n) for a,n in x.cuts if a<=free[0]<a+n)
        t = np.arange(p.F)
        # 1. 縁の外で上げる・下ろす道へ引き直す
        z = p.P[h,:,2]*x.s.scale
        i,j = max(a,free[0]-3),min(a+n-1,free[-1]+3)
        if abs(z[j]-z[i])>.03 and other!="地面":
            up = z[j]>z[i]
            lock = self.lock(who)[sd]
            s = free[0]-int((LEAD_S if up else TRAIL_S*.6)*p.fps)
            e = free[-1]+int((.45 if up else TRAIL_S*1.2)*p.fps)
            while s<free[0] and (s<a+2 or lock[s]):
                s += 1
            while e>free[-1] and (e>a+n-3 or lock[e]):
                e -= 1
            clear = min(e,free[-1]+3) if up else max(s,free[0]-3)       # 手が縁より上にある、いちばん近いコマ
            made = []
            # 元の道へ早く戻る案も作る。袖が台の上へ来る時刻が変わらない
            ends = sorted({(s,k) for k in (*(free[-1]+i for i in (4,6,8,9)),e) if free[-1]+3<=k<=e} if up else {(k,e) for k in (*(free[0]-i for i in (4,6,8,9)),s) if s<=k<=free[0]-3}) or [(s,e)]
            L = bend(rig,p.D,sd)
            for s1,e1 in ends:
                # 手首は、この区間の始まりの形から終わりの形へまっすぐ変える。区間の外に残る余計な回転が少ない案を先に試す
                turned = travel(L[s:s1+1])[0]*(s1>s)+travel(L[[s1,e1]])[0]+travel(L[e1:e+1])[0]*(e>e1)-travel(L[[s,e]])[0]
                for back in (2,5,8):    # 手が縁の外にあるコマ。そこの前後・左右を通る
                    low = max(s,free[0]-back) if up else min(e,free[-1]+back)
                    side = unit(p.D[rig.i["UpperChest"],low][:,1]*[1,1,0]*(1 if sd=="L" else -1))
                    for m in SIDE_MM:
                        for lift in LIFT_MM:
                            for v in (free[0]-3,free[0]-1,free[0]+1) if up else (free[-1]-1,free[-1]+1,free[-1]+3):
                                if not (a+2<=s1 and e1<=a+n-3 and s1+2<v<e1-1):
                                    continue
                                point = np.r_[p.P[h,low,:2],p.P[h,clear,2]+mm_to_m(lift)/x.s.scale]+side*mm_to_m(m)/x.s.scale
                                path = through(p.P[h],s1,e1,v,point)
                                rough = m_to_mm(np.linalg.norm(np.diff(path[s1-2:e1+3],n=2,axis=0),axis=1).max()*x.s.scale)
                                high = m_to_mm((path[s1:e1+1,2].max()-p.P[h,s1:e1+1,2].max())*x.s.scale)      # 普段より高く上がる量
                                made += [(rough+.5*max(0,high-20)+.5*turned+(0 if back_ else 6),m,lift,v,path-p.P[h],(s1,e1,back_)) for back_ in (True,False)]
            for _,m,lift,v,need,(s1,e1,back_) in sorted(made,key=lambda q:q[0]):
                yield (("縁の外で手を上げてから前へ出す" if up else "手を引いてから下ろす")+f"（{v}コマで縁の外の上"+(f"・横へ {m:g}mm" if m else "")+(f"・高さ＋{lift:g}mm" if lift else "")+
                       ("・ひじを後ろへ" if back_ else "")+"）"),need,lambda q,s1=s1,e1=e1,v=v,back_=back_:self.follow(q,p,sd,s1,e1,v,back_),(m,lift,back_)
        # 2. 手先を外へ
        pick = free if len(free)<=SAMPLES else [free[i] for i in np.unique(np.linspace(0,len(free)-1,SAMPLES).round().astype(int))]
        found = []
        for f in pick:
            near = [r for r in rows if abs(r["frame"]-f)<=1]
            at = np.mean([r["at"] for r in near],axis=0) if near else None
            R = p.root[f,:3,:3]/x.s.scale
            wrist = p.root[f,:3,:3]@p.P[h,f]+p.root[f,:3,3]
            palm = wrist+p.root[f,:3,:3]@p.D[h,f]@(rig.H[rig.i["Middle1."+sd]]-rig.H[h])*.6 if "Middle1."+sd in rig.i else wrist
            away = unit(palm-at) if at is not None and np.linalg.norm(palm-at)>.004 else np.array([0,0,1.])
            level = unit(away*[1,1,0]) if np.linalg.norm(away[:2])>.1 else away
            back = -unit((R@p.D[rig.i["Pelvis"],f])[:,0]*[1,1,0])      # 自分の体の側へ引く
            now = left(p,f)
            if now>0:
                found.append((f,[R.T@w for w in (np.array([0,0,1.]),away,level,unit(away+[0,0,1.]),back)],now))
        out = []
        for k in range(5) if found else ():
            row = {}
            for f,ways,now in found:
                for mm in AWAY_MM:
                    q = limbs.clone(p)
                    limbs.arm(rig,q,sd,np.array([f]),(p.P[h,f]+ways[k]*mm_to_m(mm+2)/x.s.scale)[None])
                    if left(q,f)<=.02*now:
                        row[f] = ways[k]*mm_to_m(mm+2)/x.s.scale,mm
                        break
                if f not in row:
                    break
            if len(row)==len(found):
                out.append((max(mm for _,mm in row.values()),k,row))
        for mm,k,row in sorted(out,key=lambda o:o[:2])[:2]:
            need = np.zeros((p.F,3))
            for f,(d,_) in row.items():
                need[f] = d
            need = fixer.flow(p,need)
            for scale in (1.,1.35):
                yield "手先を"+("上","外","横","斜め上","体の側")[k]+"へ逃がす",need*scale,None,None

    def follow(self,q,p,sd,a,b,v,back):
        """a〜b コマの腕を、手首の位置を変えずに整える。ひじは体の後ろへ引き、手は前腕に付いて、始まりの形から終わりの形へまっすぐ変わる"""
        rig = self.x.s.rig
        f = np.arange(a,b+1)
        sh,el,h,chest = (rig.i[n] for n in ("UpperArm."+sd,"Forearm."+sd,"Hand."+sd,"UpperChest"))
        if back:
            e = unit(q.P[h,f]-q.P[sh,f])
            flat = lambda u:unit(u-(u*e).sum(1)[:,None]*e)
            now,to = flat(q.P[el,f]-q.P[sh,f]),flat(np.einsum("fij,j->fi",q.D[chest,f],ELBOW_BACK*[1,1 if sd=="L" else -1,1]))
            angle = np.arctan2((np.cross(now,to)*e).sum(1),(now*to).sum(1))*ss5(a,v,f)*(1-ss5(v,b,f))
            limbs.turn(rig,q,"UpperArm."+sd,f,exp(e*angle[:,None]))
        L = bend(rig,p.D[:,[a,b]],sd)
        L = L[0]@exp(ss5(a,b,f)[:,None]*log(L[0].T@L[1]))
        limbs.turn(rig,q,"Hand."+sd,f,q.D[el,f]@L@q.D[h,f].swapaxes(-1,-2))

    def ease(self,lock):
        """触れている区間で 0、離れるほど 1"""
        F = self.x.p.F
        ids = np.flatnonzero(lock)
        if not len(ids):
            return np.ones(F)
        return ss(0,max(3,.2*self.x.p.fps),np.abs(np.arange(F)[:,None]-ids).min(1))

    # ---- 離れすぎ ----
    def reach(self):
        for rule in [q for q in self.x.rules if q["離れてよいmm"] is not None]:
            x = self.x
            who,p = rule["人物"],x.plans[rule["人物"]]
            side = {z[-1] for z in rule["zones"] if z[-2:] in (".L",".R") and z.startswith("手")}
            ids = np.arange(rule["first"],rule["last"]+1)
            far = m_to_mm(x.places(rule,ids))
            if far.max()<=rule["離れてよいmm"]:
                continue
            label = f"{who}の{rule['部位']}と{rule['相手']}"
            if len(side)!=1 or rule["相手"]=="地面":
                self.block(label,ids,"寄せる手を1つに決められない")
                continue
            if far.max()>NEAR_MM:
                self.block(label,ids,f"最大 {far.max():.0f}mm 離れていて、{NEAR_MM:g}mm までの寄せでは届かない")
                continue
            sd = side.pop()
            i,q = x.s.rig.i["Hand."+sd],p
            fixer = self.body(who)[0]
            for _ in range(3):      # 寄せると手のいちばん近い点が変わるので、測り直して詰める
                w = np.zeros((p.F,3))
                for f,d in zip(ids,x.swap(who,q).gaps(rule,ids)):
                    n = np.linalg.norm(d)
                    if m_to_mm(n)>.5*rule["離れてよいmm"]:
                        w[f] = p.root[f,:3,:3].T@(d*(1-mm_to_m(.4*rule["離れてよいmm"])/n))/x.s.scale**2
                if not w.any():
                    break
                w = fixer.flow(p,w)
                f = np.flatnonzero((np.abs(w)>1e-6).any(1))
                old,q = q,limbs.clone(q)
                limbs.arm(x.s.rig,q,sd,f,old.P[i,f]+w[f])
            now = m_to_mm(x.swap(who,q).places(rule,ids)).max()
            if now>rule["離れてよいmm"]:
                self.block(label,ids,f"寄せても {now:.1f}mm 離れる")
                continue
            if self.weigh(who,q,lambda r:False,label,f"手を相手の面へ最大 {far.max():.0f}mm 寄せる",list(ids),"骨"):
                self.steps[-1].update(before=round(float(far.max()),1),after=round(float(now),1),unit="mm")

    # ---- 通り道 ----
    def paths(self):
        done = set()
        while True:
            groups = {}
            for r in self.rows:
                if r["allowed"]:
                    continue
                for i,(who,zone) in enumerate(r["sides"]):
                    if who and not zone.startswith(("裾","髪")):
                        other = r["sides"][1-i]
                        if other[1]!="地面":        # 物は全部まとめる。1つをよけても、別の物に当たれば意味がない
                            groups.setdefault((who,other[0] or "置き物・背景"),[]).append(r)
            todo = {k:v for k,v in groups.items() if k not in done and self.heavy(v)}
            if not todo:
                return
            # 主役より相手役を動かす。物を持つ人は動かさない
            k = max(todo,key=lambda k:(k[0]!=self.x.main,cost(todo[k])))
            done.add(k)
            if self.path(*k,todo[k]):
                done |= {j for j in groups if set(j)==set(k)}

    def path(self,who,other,rows):
        x = self.x
        p = x.plans[who]
        label = f"{who}の通り道と{other}"
        frames = sorted({r["frame"] for r in rows})
        if any(q["人物"]==who for q in x.rules) or "grasp" in p.report:
            self.block(label,frames,"物を持つ・触れる指定のある人なので、通り道を動かさない")
            return False
        def want(r):
            return any(a==who and (b==other if b else other=="置き物・背景" and n!="地面") for (a,z),(b,n) in (r["sides"],r["sides"][::-1]))
        worst = max(rows,key=lambda r:r["depth_mm"])
        k,a,n = next((k,a,n) for k,(a,n) in enumerate(x.cuts) if a<=worst["frame"]<a+n)
        f = worst["frame"]
        me = p.root[f,:3,:3]@p.P[x.s.rig.i["Pelvis"],f]+p.root[f,:3,3]
        way = unit((me-np.asarray(worst["at"]))*[1,1,0])
        hip = lambda g:p.root[g,:3,:3]@p.P[x.s.rig.i["Pelvis"],g]+p.root[g,:3,3]
        go = hip(min(a+n-1,f+1))-hip(max(a,f-1))
        ways = [way]
        if np.linalg.norm(go[:2])>mm_to_m(5):        # 歩いているときは、進む向きに直角へ
            e = unit(go*[1,1,0])
            s = np.array([-e[1],e[0],0])
            ways = [s*np.sign(s@way or 1)]+ways
        for mm in PATH_MM:
            for d in ways:
                q = limbs.clone(p)
                q.root = p.root.copy()
                q.root[a:a+n,:3,3] += d*mm_to_m(mm)
                y = x.swap(who,q)
                if cost([r for r in y.expand(y.scan(frames[:SAMPLES],False)) if want(r)])>.02*cost(rows):
                    continue
                if self.weigh(who,q,want,label,f"通り道をカット全体で {mm:g}mm 横へずらす",frames,"通り道"):
                    return True
                return False
        self.block(label,frames,f"{PATH_MM[-1]:g}mm まで横へずらしても抜けない")
        return False

    # ---- 放した後 ----
    def release(self):
        for e in [e for e in self.x.promises() if e["kind"]=="follow"]:
            key = e["object"]
            f = e["first"]-1
            t0 = f/self.x.p.fps
            for o in self.x.s.world.objects:
                if o["key"]==key and o.get("frames") is not None:
                    rows = np.asarray(o["frames"],float)
                    stop = np.array([np.interp(t0,rows[:,0],rows[:,c]) for c in range(rows.shape[1])])
                    o["frames"] = np.concatenate([rows[rows[:,0]<t0],stop[None]])
            left = [q for q in self.x.promises() if q["kind"]=="follow" and q["object"]==key]
            log = dict(who=None,part=key,layer="物",how="放した時の場所へ留める",first=f,last=e["last"],before=e["value"],after=left[0]["value"] if left else 0.,unit="mm")
            if left:
                self.block(key,range(f,e["last"]+1),"放した場所へ留めても動く")
            else:
                self.steps.append(log)

    def run(self):
        self.release()
        self.rows = self.all(self.x)
        self.before,_ = self.x.events(self.x_rows())
        self.hands()
        self.reach()
        self.paths()
        return self.x

    def x_rows(self):
        return self.rows


def apply(s,plans,main,contacts=(),protect=(),say=lambda m:None,fix=True,ready=None):
    """戻り値 (直した plans, 記録)"""
    need = [b for b in ("Pelvis","Head","Hand.L","Hand.R") if b not in s.rig.i]
    if need or s.world is None:
        return plans,dict(applied=False,state=checks.NONE,reason="必要な骨がない　"+"・".join(need) if need else "背景がない",events=[],steps=[],blocked=[])
    say("人物・道具・背景の接触を追跡")
    x = touch.Scene(s,plans,main,contacts,regions=ready[1][0].r if ready else None)
    info = x.report_head()
    if not fix:
        rows = x.expand(x.scan()+x.ground())
        ev,fine = x.events(rows)
        return plans,dict(info,applied=False,events=x.promises()+ev,allowed=fine,steps=[],blocked=[],distance=x.distance() if len(plans)>1 else [])
    m = Mender(x,protect,say,{ready[0]:ready[1]} if ready else None)
    first = x.promises()
    y = m.run()
    ev,fine = y.events(m.rows)
    after = y.promises()+ev
    out = dict(plans)
    for n,p in y.plans.items():
        if p is not plans[n]:
            from .. import film
            p.A = film.anchors(s.rig,p.D,p.P,p.root,s.spec["character"]["body"]["height"],marks=s.marks)
            out[n] = p
    if m.steps and s.R is not None:
        s._cleared = True
    return out,dict(info,applied=bool(m.steps),steps=m.steps,blocked=m.blocked,before=first+m.before,events=after,allowed=fine,
                    ok=not any(e["grade"]==BAD for e in after),distance=y.distance() if len(plans)>1 else [])
