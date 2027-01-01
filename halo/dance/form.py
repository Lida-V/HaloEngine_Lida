# Copyright (c) 2026 Lida
"""型（かた）。決まった順番の立ち方と手の形を、止まらずにゆっくり続けて演じる動き。カットの motion に書く。

    {"type": "dance", "form": "太極拳24式", "pace": 1.0}            pace: 速さ（1 で約5分、1.2 で2割速い）
    {"type": "dance", "form": "太極拳24式", "only": [2, 4]}         2〜4番目の型だけ
    カットを分けるときは motion_start（秒）で続きから始める。どこから解いても、同じ時刻は同じ姿になる

型の中身は「場面（phase）」の列。1つの場面は、終わりの時刻に着いている姿を書く。
    足  どちらの足を、反対の足のかかとから見て、どの方角へ・どれだけ前・どれだけ外へ置くか（脚の長さに対する比）と、つま先の方角
    重さ 左足に乗る割合 0〜1。足を上げる場面の間は、反対の足に全部乗っている（書き間違いは止める）
    手  胸の向きから見た [前, 左, 高さ]。前と左は腕の長さに対する比、高さは eye・nose・shoulder・chest・waist・hip などの名前
        指の向きと手のひらの向きは f 前・b 後ろ・l 左・r 右・u 上・d 下を並べて書く（"fu" は斜め前上）
    速さ quick: その場面の時計の速さ（1 が普段、5 なら型の5秒ぶんを1秒で）。突きや蹴りだけ速く、前後はゆっくり、のように書ける
    合わせ clasp: 1 で、右の拳の面に左の掌の真ん中を当てる（抱拳礼）。掌と拳の厚みから解くので、体型が変わっても離れず、めり込まない
    跳躍 leap: 両足が床を離れる場面。空中の重心は放物線を通り、上げる高さは秒数で決まる
体の寸法から解くので、体型が変わっても足は滑らず、手は同じ高さへ来る。重心は、足に掛かる割合どおりの場所の上を通る。"""
import functools
import numpy as np

from . import grip,landing,muscle,strike
from ..move import gait,girdle
from ..move.body import Body
from ..move.shape import of,stand as stand_drop
from ..move.sword import reach
from ..move.tools import *

KEYS = {"type","form","pace","only"}
SETTLE = 2.6                    # 切り出す区間の前後に足す秒。重心の道筋の、端の影響が消える長さ
WAY = dict(f=X,b=-X,l=Y,r=-Y,u=Z,d=-Z)
FLIP = str.maketrans("lr","rl")
OTHER = dict(L="R",R="L")
SPRING = 44.                    # 踏み切る時の、かかとの上がり（度）
LIFT,HEEL,TAP = 30.,-14.,26.    # 足の傾き（つま先が下で正、度）：離れる時・かかとで着く時・つま先で着く時
FOLD = .13          # 跳んでから、蹴る足のひざをたたみ終えるまでの時間（秒）
STRAIGHT = .9925                # 突き切った腕の、伸ばせる長さに対する割合（ひじの曲がりが約14度残る）
WRIST,TWIST = 58.,88.           # 手首の曲げと、前腕のひねりの上限（度）
SWIVEL = np.arange(-84.,133.,12.)   # ひじの向きの候補。0 は _shoulder の基準、外へ正（度）
HOOK = dict(Index=(46,40,18),Middle=(50,40,18),Ring=(52,42,18),Little=(50,44,18))   # 勾手。指先を1点に寄せる
HOOK_THUMB = (30,24,16)
COIL,HIPS = 32.,.62              # 突きで胸を回す角度の下限（度）と、そのうち腰が回る割合
TUCK = (20,26,30)               # 抱拳礼の掌の親指。掌の脇へたたむ


def way(s):
    v = sum((WAY[c] for c in s),np.zeros(3))
    if np.linalg.norm(v)<1e-6:
        raise ValueError(f"向き「{s}」は打ち消し合っています")
    return unit(v)


def mirrored(h):
    """手の指定を左右反対にする"""
    (x,y,z),f,p,*s = h
    return ((x,-y,z),f.translate(FLIP),p.translate(FLIP),*s)


class Form:
    """型を書く道具。p() を1回呼ぶごとに、場面が1つ増える"""
    def __init__(s):
        s.keys,s.foot,s.names,s.t = [],dict(L=[],R=[]),[],0.
        s.weight = []                       # 左足に乗る割合の鍵 [(秒, 割合)]
        s.now = dict(w=.5,face=0.,low=0.,lean=0.,side=0.,look=None,nod=2.,turn=None,clasp=0.,L=None,R=None)
        s.start = None
        s.tempo = [(0.,0.)]                 # (型の時計, 実際の秒)
        s.rate = 1.                         # 続きの場面をまとめて速くする倍率（形と順番は変えない）
        s.strong = 1.                       # 筋力。普通の大人を 1、鍛えた人は 1.4 ほど。突き・振り向き・着地の速さに効く
        s.leaps = []                        # 跳躍 [(始まり, 終わり, {足: [(割合, 前, 外, 下, 傾き)]})]

    def name(s,title):
        s.names.append((len(s.names)+1,title,s.t))

    def begin(s,feet,**k):
        """始まりの姿。feet: {L/R: (前, 左, つま先の方角)} 脚の長さに対する比"""
        s.start = feet
        s.now |= k
        s.keys.append(dict(s.now,t=0.))
        s.weight.append((0.,s.now["w"]))

    def when(s,clock):
        """型の時計 → 実際の秒"""
        return np.interp(clock,*map(np.array,zip(*s._map())))

    def clock(s,real):
        """実際の秒 → 型の時計。場面の境で速さが急に変わらないよう、0.05秒でならす"""
        c,r = map(np.array,zip(*s._map()))
        return np.where(real>r[-1],c[-1]+real-r[-1],np.where(real<0,real,np.interp(real,r,c)))

    def _map(s):
        if getattr(s,"_made",None) is None or s._made[0]!=len(s.tempo):
            c,r = map(np.array,zip(*s.tempo))
            if np.abs(c-r).max()<1e-9:
                s._made = len(s.tempo),list(zip(c,r))
            else:
                t = np.arange(0,r[-1]+.0025,.005)
                x = np.interp(t,r,c)
                v = smooth(np.gradient(x,t),.05/.005)
                y = np.r_[0,np.cumsum((v[1:]+v[:-1])/2*np.diff(t))]
                s._made = len(s.tempo),list(zip(y*c[-1]/y[-1],t))
        return s._made[1]

    def p(s,sec,feet=(),quick=None,leap=None,first="L",**k):
        """sec 秒かけて、書いた姿へ移る。書かない物は前のまま。
        leap: 跳躍。{"L": [(割合 0〜1, 前, 外, 下, 足の傾き), …], "R": …} 空中の足を、股の真ん中から見た場所で書く（脚の長さに対する比）。feet には着く場所を両足ぶん書く
        feet: [("step", 足, 方角, 前, 外, つま先, 着き方), ("turn", 足, つま先, 軸), ("air", 足, 方角, 前, 外, 高さ, つま先, 傾き)]"""
        bad = set(k)-set(s.now)
        if bad:
            raise ValueError("場面に知らない項目 "+"・".join(sorted(bad)))
        if quick is None:
            sec,quick = sec/s.rate,s.rate
        was = s.now["w"]
        s.now = s.now|k
        s.tempo.append((s.tempo[-1][0]+sec*quick,s.tempo[-1][1]+sec))
        sec = sec*quick
        if leap is not None:
            if sorted(c[1] for c in feet)!=["L","R"] or any(c[0]!="step" for c in feet):
                raise ValueError("跳躍には、両足の着く場所を step で書いてください")
            s.leaps.append((s.t,s.t+sec,leap))
            for i,c in enumerate(sorted(feet,key=lambda c:c[1]!=first)):       # 2つ目の足は、1つ目の着いた場所から数える
                s.foot[c[1]].append(dict(kind="step",a=s.t+i*1e-6,b=s.t+sec,q=c[2:],leap=True))
            feet = ()
        for c in feet:
            kind,fo = c[0],c[1]
            full = 0. if fo=="L" else 1.
            wait = 0.
            if kind!="turn" and abs(was-full)>.02:      # まだ乗っていなければ、場面の前半で乗り移ってから上げる
                wait = .42*sec
                s.weight.append((s.t+wait,full))
            if kind!="turn" and abs(s.now["w"]-full)>.02:
                raise ValueError(f"{s.t:.1f} 秒（{s.names[-1][1] if s.names else ''}）　{fo} 足を動かす間は、反対の足に全部乗せてください（いまの w {was} → {s.now['w']}）")
            s.foot[fo].append(dict(kind=kind,a=s.t+wait,b=s.t+sec,q=c[2:]))
        s.t += sec
        s.weight.append((s.t,s.now["w"]))
        s.keys.append(dict(s.now,t=s.t))


@functools.lru_cache(None)
def score(name):
    from . import changquan,taiji
    forms = taiji.FORMS|changquan.FORMS
    if name not in forms:
        raise ValueError(f"型「{name}」はありません。使えるのは "+"・".join(forms))
    f = Form()
    forms[name](f)
    return f


def check(m):
    """設計の検査 → (型, 速さ, 始まりの秒, 終わりの秒)。秒は型の時計（pace を掛ける前）"""
    bad = set(m)-KEYS
    if bad:
        raise ValueError("型に知らない項目 "+"・".join(sorted(bad))+"。使えるのは "+"・".join(sorted(KEYS-{"type"})))
    f,pace = score(m["form"]),m.get("pace",1.)
    if type(pace) not in (int,float) or not .4<=pace<=2:
        raise ValueError("pace（速さ）は 0.4〜2 です")
    a,b = m.get("only",(1,len(f.names)))
    if not all(type(x) is int for x in (a,b)) or not 1<=a<=b<=len(f.names):
        raise ValueError(f"only は [始まりの型, 終わりの型] で、1〜{len(f.names)} です")
    return f,float(pace),0. if a==1 else f.names[a-1][2],f.t if b==len(f.names) else f.names[b][2]


def sharp(f):
    """突き・蹴り・跳躍のように、場面ごとに速さの違う型か"""
    return any(abs(c-r)>1e-6 for c,r in f.tempo) and bool(f.leaps)


def strikes(f,lv,arm):
    """突き：引いた拳を、短い時間で腕の長さいっぱいへ伸ばす場面 → [(足す手 L/R, 鍵の番号)]"""
    out = []
    if not sharp(f):
        return out
    for s,sg in (("L",1),("R",-1)):
        far = lambda h: np.linalg.norm([h[0][0],h[0][1]-.33*sg,_level(h[0][2],lv)-_level("shoulder",lv)])
        for k in range(1,len(f.keys)):
            a,b = f.keys[k-1][s],f.keys[k][s]
            if len(b)>3 and b[3]=="fist" and far(b)-far(a)>.28 and far(b)>.8 and f.when(f.keys[k]["t"])-f.when(f.keys[k-1]["t"])<.4:
                out.append((s,k))
    return sorted(out,key=lambda q:q[1])


class Drive:
    """筋力から決めた突きの進み方。rows: [dict(s, k, start, turn, hit 秒, path, twist)]"""
    def __init__(d,rig,f,body,lv,arm,scale,at,t):
        """at: 型の時計 → この区間の秒"""
        d.t,d.rows,d.kicks,d.at,d.scale,d.rig = t,[],[],at,scale,rig
        d.st = muscle.Strength(of(rig).top*scale,body.mass,f.strong)
        H = lambda n: rig.H[rig.i[n]]
        L = lambda a,b: float(np.linalg.norm(H(a)-H(b)))*scale
        m = {n:float(v) for n,v in zip(body.i,body.m)}
        fore = m[rig.i["Forearm.L"]]
        d.arm = m[rig.i["UpperArm.L"]],.75*fore,.25*fore          # 手の重さは前腕の節に入っている
        u,l = L("Forearm.L","UpperArm.L"),L("Hand.L","Forearm.L")
        d.heavy = .018*body.mass*(of(rig).top*scale/1.6)**2      # 上体の、縦の軸まわりの回りにくさ
        d.legs = L("LowerLeg.L","UpperLeg.L"),L("Foot.L","LowerLeg.L"),L("Toes.L","Foot.L")
        d.leg = m[rig.i["UpperLeg.L"]],m[rig.i["LowerLeg.L"]],m[rig.i["Foot.L"]]
        wide = abs(H("UpperArm.L")[1])
        for s,k in strikes(f,lv,arm):
            sg = 1. if s=="L" else -1.
            a,b = ((np.r_[h[0][0],h[0][1],_level(h[0][2],lv)]*arm-[0,sg*wide,0])*scale for h in (f.keys[k-1][s],f.keys[k][s]))
            b = b*STRAIGHT*(u+l)/np.linalg.norm(b)
            way = -sg                                            # 肩が前へ出る、胸の回る向き
            travel = max((f.keys[k]["face"]-f.keys[k-1]["face"])*way,COIL)      # 足りない分は、打つ前に反対へひねってためる
            path = strike.linked(d.st,d.arm,a,b,u,l,sg,wide*scale,np.radians(travel),np.radians(HIPS*travel),(d.heavy,.9*d.heavy),.36*d.st.height)
            before,hit = at(f.keys[k-1]["t"]),at(f.keys[k]["t"])
            start = max(hit-path.seconds,before-.05)             # 引き切る前には出さない
            late = max(start+path.seconds-hit,0.)
            hit += late
            d.rows.append(dict(s=s,k=k,start=start,hit=hit,late=late,path=path,way=way,travel=travel))

    def kick(d,f,s,sg,c,A0,A1,S,g,m):
        """上げた足を前へ振り出す進み方（蹴り）。たたむ・下ろす・ゆっくり動かす足は、元の進み方のまま"""
        k = np.searchsorted([q["t"] for q in f.keys],c["b"]-1e-6)
        low = f.keys[min(k,len(f.keys)-1)]["low"]
        hip = np.r_[S+[.02,0.],d.rig.H[d.rig.i["Pelvis"]][2]-low*of(d.rig).leg-.04*of(d.rig).leg]
        a,b = (A0-hip)*d.scale,(A1-hip)*d.scale
        way = unit((A1-hip)*[1,1,0])
        flat = lambda v: np.array([v@way,0.,v[2]])
        full = d.legs[0]+d.legs[1]
        end = d.at(c["b"])
        if end-d.at(c["a"])>.45 or np.linalg.norm(b)<.86*full or np.linalg.norm(b)-np.linalg.norm(a)<.12*full:
            return g
        path = strike.kick(d.st,d.leg,flat(a),flat(b),*d.legs[:2])
        have = end-d.at(c["a"])
        d.kicks.append(dict(s=s,hit=end,seconds=path.seconds,speed=path.speed,have=have))
        return path.at((d.t[m]-end)*max(path.seconds/have,1.))      # 筋力で足りない速さは、間に合うところまで

    def leap(d,q,s):
        """空中で振り上げる足。たたむ → 振り出す の時間を筋力から決め、足りなければ当たりを遅らせる。q: _hops の1跳び"""
        K = [list(k) for k in q["keys"][s]]
        T,rig = q["T"],d.rig
        root = (rig.H[rig.i["UpperLeg."+s]]-rig.H[rig.i["Pelvis"]])*[1,1 if s=="L" else -1,1]
        X = np.array([(np.array([k[1],k[2],-k[3]])*of(rig).leg-root)*d.scale for k in K])
        L,full = np.linalg.norm(X,axis=1),d.legs[0]+d.legs[1]
        for i in np.flatnonzero(L>.994*full):               # 届かない所に書いた足は、脚が伸び切った所へ
            X[i] *= .994*full/L[i]
            v = (X[i]/d.scale+root)/of(rig).leg
            K[i][1:4] = float(v[0]),float(v[1]),-float(v[2])
        L = np.minimum(L,.994*full)
        j = int(np.argmax(np.where(L>.80*full,X[:,2],-9.)))
        if j<1 or j==len(K)-1 or L[j]<.80*full or X[j,2]-X[j-1,2]<.25*full:
            return
        flat = lambda v: np.array([np.hypot(v[0],v[1])*np.sign(v[0] or 1.),0.,v[2]])
        path = strike.kick(d.st,d.leg,flat(X[j-1]),flat(X[j]),*d.legs[:2],high=True)
        fold,last = min(FOLD,.25*T),.67*T                 # ひざをたたむのに要る時間と、いちばん遅い当たり
        hit = min(max(K[j][0]*T,fold+path.seconds),last)
        have = min(path.seconds,hit-fold)
        old = K[j][0]
        for k in K[j+1:]:
            k[0] = hit/T+(k[0]-old)*(1-hit/T)/(1-old)
        if j+2<len(K) and np.linalg.norm(X[j+1]-X[j])<.15*full:       # 当てて止める時間は短く。残りは足を戻す時間に使う
            late = K[j+1][0]-min(K[j+1][0],(hit+.045)/T)
            for k in K[j+1:-1]:
                k[0] -= late*(1-k[0])/(1-K[j+1][0]) if k is not K[j+1] else 0
            K[j+1][0] -= late
        for i,k in enumerate(K[1:j-1],1):
            k[0] *= (hit-have)/T/K[j-1][0]
        K[j-1][0],K[j][0] = (hit-have)/T,hit/T
        q["kick"] = dict(q.get("kick",{}),**{s:(j,path,path.seconds/have,hit,lambda g:(strike.swing(X[j-1],X[j],g,*d.legs[:2])/d.scale+root)/of(rig).leg*[1,1,-1])})
        q["keys"] = dict(q["keys"],**{s:[tuple(k) for k in K]})
        d.kicks.append(dict(s=s,hit=q["a"]+hit,seconds=path.seconds,speed=path.speed,have=have))

    def mix(d,q,x,start,hit,v0,v1,base,hold=.10,ramp=.12):
        w = ss(start-ramp,start,d.t)*(1-ss(hit+hold,hit+hold+.20,d.t))
        x = x.reshape(-1,*[1]*np.ndim(v0))
        w = w.reshape(x.shape)
        return base+(v0+(v1-v0)*x-base)*w

    def hand(d,s,base,values):
        """手の値（場所・ひねり・曲げ）を、突きの間だけ、筋力で決めた進み方へ置き換える"""
        for q in d.rows:
            if q["s"]==s:
                base = d.mix(q,q["path"].at(d.t-q["hit"]),q["start"],q["hit"],values[q["k"]-1],values[q["k"]],base)
        return base

    def turn(d,base,values):
        """胸の向き。ためた所から回り、腕を押し出す"""
        for q in d.rows:
            to = values[q["k"]]
            base = d.mix(q,q["path"].chest(d.t-q["hit"]),q["hit"]-q["path"].whole,q["hit"],to-q["way"]*q["travel"],to,base,ramp=.26)
        return base

    def hips(d,base):
        """腰の向き。胸より先に回り始める"""
        for q in d.rows:
            to = float(np.interp(q["hit"],d.t,base))
            base = d.mix(q,q["path"].hips(d.t-q["hit"]),q["hit"]-q["path"].whole,q["hit"],to-q["way"]*HIPS*q["travel"],to,base,ramp=.26)
        return base

    def straight(d,s):
        """ひじを伸ばし切る度合い 0〜1"""
        w = np.zeros(len(d.t))
        for q in d.rows:
            if q["s"]==s:
                w = np.maximum(w,ss(.5,1.,q["path"].at(d.t-q["hit"]))*(1-ss(q["hit"]+.10,q["hit"]+.30,d.t)))
        return w

    def clench(d,s):
        """拳を固く握り込む度合い 0〜1。当たる直前に締め、少しゆるむ"""
        w = np.zeros(len(d.t))
        for q in d.rows:
            if q["s"]==s:
                x = d.t-q["hit"]
                w = np.maximum(w,ss(-.09,-.005,x)*(1-.6*ss(.22,.60,x))*(1-ss(.6,1.4,x)))
        return w


def settled(m):
    """この動きは、力のつり合いまで型の側で解き終えているか"""
    return isinstance(m,dict) and bool(m.get("form")) and sharp(score(m["form"]))


def length(m):
    """この指定の長さ（秒）"""
    f,pace,a,b = check(m)
    return float(f.when(b)-f.when(a))/pace


def titles(m):
    """[(番号, 名前, 始まりの秒)]"""
    f,pace,a,b = check(m)
    return [(n,x,float(f.when(t)-f.when(a))/pace) for n,x,t in f.names if a-1e-6<=t<b-1e-6]


def levels(rig,arm):
    """高さの名前 → 肩の線から見た高さ（腕の長さに対する比）"""
    sh,z = of(rig),lambda n: float(rig.H[rig.i[n]][2])
    s,h = (z("UpperArm.L")+z("UpperArm.R"))/2,z("Head")
    up = sh.top-h
    v = dict(crown=sh.top,brow=h+.62*up,eye=h+.46*up,nose=h+.28*up,mouth=h+.12*up,chin=h-.06*up,shoulder=s,hip=z("UpperLeg.L"))
    v["waist"] = v["hip"]+.36*(s-v["hip"])
    v["chest"] = v["waist"]+.55*(s-v["waist"])
    return {k:(x-s)/arm for k,x in v.items()}


def _level(z,lv):
    if not isinstance(z,str):
        return float(z)
    for c in "+-":
        if c in z:
            n,x = z.split(c)
            return lv[n]+float(c+x)
    return lv[z]


def _hand(rig,sd,f,p):
    """指先を f、手のひらを p へ向ける手の回転（胸の座標）"""
    rest = rig.H[rig.i["Middle1."+sd]]-rig.H[rig.i["Hand."+sd]]
    f = way(f)
    n = -way(p)
    n = n-(n@f)*f
    if np.linalg.norm(n)<.2:
        raise ValueError(f"指の向きと手のひらの向きが重なっています（{f}, {p}）")
    return frame(f,n)@frame(rest,Z).T


def _through(T,V,t,dt,ease):
    """鍵を止まらずに通る。鍵と鍵の間で行き過ぎず、速さの変わり目は ease 秒でならす"""
    from scipy.interpolate import PchipInterpolator
    q = PchipInterpolator(T,np.asarray(V,float),axis=0)
    v = np.diff(t)
    if len(v)<3 or v.max()-v.min()<1e-6:
        return smooth(q(np.clip(t,T[0],T[-1])),ease/dt)
    from scipy.interpolate import CubicSpline       # 速さの変わる型は、型の時計の上でならしてから読む
    h = .02
    g = np.arange(t[0]-1.,t[-1]+1.+h,h)
    return CubicSpline(g,smooth(q(np.clip(g,T[0],T[-1])),ease/h),axis=0)(t)


def tracks(rig,f,t,dt,speed,drive=None):
    """足の道筋 → {L/R: dict(A 足首 (F,3), yaw, pitch, flat つま先を寝かせる割合, on, spot 支える点)}。長さは骨格の単位、向きは度"""
    sh = of(rig)
    leg,sole = sh.leg,gait.Sole(sh.ankle,sh.heel,sh.ball,sh.toe_z)
    u = lambda a: np.array([np.cos(np.radians(a)),np.sin(np.radians(a))])
    left = lambda a: np.array([-np.sin(np.radians(a)),np.cos(np.radians(a))])
    span = sh.ball-sh.heel
    heel = {k:np.array(v[:2],float)*leg for k,v in f.start.items()}
    toe = {k:float(v[2]) for k,v in f.start.items()}
    F = len(t)
    o = {k:dict(A=np.zeros((F,3)),yaw=np.full(F,toe[k]),pitch=np.zeros(F),on=np.ones(F,bool)) for k in "LR"}

    def ankle(h,y,fi,sg,ball=None):
        """かかと（か、指の付け根）を床に着けたまま、向き y・傾き fi にした足首"""
        y,fi = np.broadcast_arrays(np.asarray(y,float),np.asarray(fi,float))
        a,r = np.radians(y),np.radians(fi)
        fw,lf = np.stack([np.cos(a),np.sin(a)],-1),np.stack([-np.sin(a),np.cos(a)],-1)
        B = h+fw*span if ball is None else ball
        q = B+fw*(sole.x(r)-sh.ball)[...,None]-lf*sg*sh.out
        return np.concatenate([q,sole.z(r)[...,None]],-1)
    air = dict(L=None,R=None)           # 上げている足の (足首, 傾き)
    rest = dict(L=0.,R=0.)
    todo = sorted([(c["a"],i,sd,c) for sd in "LR" for i,c in enumerate(f.foot[sd])],key=lambda x:x[:2])
    for sd in "LR":
        o[sd]["A"][:] = ankle(heel[sd],toe[sd],0.,1 if sd=="L" else -1)
    for a,_,sd,c in todo:
        q,sg,b = o[sd],1 if sd=="L" else -1,c["b"]
        S = heel[OTHER[sd]]
        if c["kind"]=="turn":
            y1,on = c["q"]
            m = t>=a
            g = ss5(a,b,t[m])
            y = toe[sd]+(y1-toe[sd])*g
            k = 4*g*(1-g)
            r0 = rest[sd]
            fi = r0*(1-ss(a,a+.55*(b-a),t[m]))+k*(-7. if on=="heel" else 9.)*min(abs(y1-toe[sd])/40,1)
            if on=="heel":
                A = ankle(heel[sd],y,fi,sg)
            else:
                B = heel[sd]+u(toe[sd])*span
                A = ankle(None,y,fi,sg,B)
                heel[sd] = B-u(y1)*span
            q["A"][m],q["yaw"][m],q["pitch"][m] = A,y,fi
            toe[sd],rest[sd] = float(y1),0.
            if drive:
                q.setdefault("pin",[]).append((a,b,sh.heel if on=="heel" else sh.ball))
            continue
        # 離れる：かかとから上げる。上げている足は、そこから続ける
        d = b-a
        jump = c.get("leap")
        go = a+(.14*d if air[sd] is None and not jump else 0.)
        end = b-(0. if jump else .05*d)
        if c["kind"]=="step":
            dr,along,across,y1,land = c["q"]
            h1 = S+u(dr)*along*leg+left(dr)*sg*across*leg
            f1 = dict(heel=HEEL,toe=12.,tap=TAP,tapheel=-20.)[land]
            r1 = 0. if land=="toe" else f1
            A1 = ankle(h1,y1,f1,sg)
        else:
            dr,along,across,high,y1,f1 = c["q"]
            r1 = f1
            A1 = np.r_[S+u(dr)*along*leg+left(dr)*sg*across*leg,high*leg]
        y1 = float(y1)
        if air[sd] is None:
            f0 = SPRING if jump else max(rest[sd],LIFT) if rest[sd]>=0 else rest[sd]
            m = (t>=a)&(t<go)
            fi = rest[sd]+(f0-rest[sd])*ss(a,go,t[m])
            q["A"][m],q["pitch"][m] = ankle(heel[sd],toe[sd],fi,sg),fi
            A0 = ankle(heel[sd],toe[sd],f0,sg)
        else:
            A0,f0 = air[sd]
        m = (t>=go)&(t<end)
        v = (t[m]-go)/(end-go)
        g = ss5(0,1,v)
        A = A0+(A1-A0)*g[:,None]
        if drive and c["kind"]=="air" and air[sd] is not None:
            g = drive.kick(f,sd,sg,c,A0,A1,S,g,m)
            A = A0+(A1-A0)*g[:,None]
        flat = np.linalg.norm(A1[:2]-A0[:2])
        if air[sd] is None and c["kind"]=="step":
            A[:,2] += leg*min(.035+.05*flat/leg,.075)*np.sin(np.pi*v)**1.5
        elif c["kind"]=="step":
            A[:,2] = A0[2]+(A1[2]-A0[2])*ss5(0,1,v)
        # 支える足のそばを通る時は、外へよける
        n = A1[:2]-A0[:2]
        if flat>1e-6 and c["kind"]=="step":
            c_ = float(np.clip((S+u(toe[OTHER[sd]])*.4*span-A0[:2])@n/flat**2,0,1))
            near = A0[:2]+n*c_-S-u(toe[OTHER[sd]])*.4*span
            need = 2.5*sh.half
            if .05<c_<.95 and np.linalg.norm(near)<need:
                out = unit(near) if np.linalg.norm(near)>.3*sh.half else left(dr)*sg
                A[:,:2] += out*((need-np.linalg.norm(near))*np.sin(np.pi*v)**1.2)[:,None]
        q["A"][m] = A
        q["yaw"][m] = toe[sd]+(y1-toe[sd])*ss(0,1,v)
        mid = 16. if c["kind"]=="step" and air[sd] is None else None
        q["pitch"][m] = f0+(f1-f0)*ss(0,1,v) if mid is None else np.where(v<.5,f0+(mid-f0)*ss(0,.5,v),mid+(f1-mid)*ss(.5,1,v))
        q["on"][m] = False
        m = t>=end
        q["yaw"][m] = y1
        if c["kind"]=="step":
            down = f1+(r1-f1)*ss(end,b+.05*d,t[m])
            if land=="heel":                    # 着いたかかとから、体重が来るにつれて底が付く
                down = f1*(1-ss(b,b+1.0*speed,t[m]))
                r1 = 0.
            q["A"][m],q["pitch"][m] = ankle(h1,y1,down,sg),down
            q["on"][m] = True
            heel[sd],air[sd],rest[sd] = h1,None,r1
        else:
            q["A"][m],q["pitch"][m],q["on"][m] = A1,f1,False
            air[sd] = A1,f1
            heel[sd] = A1[:2]-u(y1)*(-sh.heel)
        toe[sd] = y1
    for sd in "LR":
        q = o[sd]
        q["raw"] = q["pitch"].copy()          # A は、なめらかにする前の傾きで作ってある
        was = q["yaw"].copy()
        for k in ("yaw","pitch"):
            q[k] = smooth(q[k],.03/dt)
        pins = q.pop("pin",())
        if pins:                                # 床で回る足は、なめらかにした向きでも、軸の点を動かさない
            sg = 1 if sd=="L" else -1
            at,m = np.full(F,pins[0][2]),np.zeros(F,bool)
            for a,b,x in pins:
                at[t>=a] = x
                m |= (t>=a-.3)&(t<b+.3)
            at = smooth(at,.05/dt)[:,None]
            way = lambda y: (lambda r: np.stack([np.cos(r),np.sin(r)],1)*at+np.stack([-np.sin(r),np.cos(r)],1)*sg*sh.out)(np.radians(y))
            q["A"][:,:2] += (way(was)-way(q["yaw"]))*(m&q["on"])[:,None]
        # つま先は、床に近い間は寝かせておく（足と一緒に傾けると、離れる時と着く時に床へ入る）
        above = q["A"][:,2]-sole.z(np.radians(np.maximum(q["pitch"],0)))
        q["flat"] = np.where(q["on"],1.,1-ss(.0,.05*leg,above))
        q["above"] = np.where(q["on"],0.,np.maximum(above,0))
        a = np.radians(q["yaw"])
        q["spot"] = q["A"][:,:2]+np.stack([np.cos(a),np.sin(a)],1)*((.36*sh.ball+.0*sh.heel)*(1-ss(2,14,q["pitch"]))+.85*sh.ball*ss(2,14,q["pitch"]))[:,None]
    return o


def generate(rig,m,times,fps,scale):
    """→ (G, pel, 足首の目標, 接地, 報告)"""
    f,pace,a0,_ = check(m)
    sh = of(rig)
    body = Body(rig,scale)
    dt = 1/fps
    n0 = int(np.ceil(SETTLE*fps))
    F = len(times)+2*n0
    real = f.when(a0)+(float(times[0])+(np.arange(F)-n0)*dt)*pace
    clock = f.clock(real)                                       # 型の時計
    step = dt*pace
    leg = sh.leg
    arm = float(np.linalg.norm(rig.H[rig.i["Forearm.L"]]-rig.H[rig.i["UpperArm.L"]])+np.linalg.norm(rig.H[rig.i["Hand.L"]]-rig.H[rig.i["Forearm.L"]]))
    lv = levels(rig,arm)
    K = f.keys
    T = np.array([k["t"] for k in K])
    col = lambda n,ease=.12: _through(T,[k[n] for k in K],clock,step,ease)
    w = np.clip(_through(*map(np.array,zip(*f.weight)),clock,step,.05),0,1)
    t = np.arange(F)*dt
    drive = Drive(rig,f,body,lv,arm,scale,lambda x:float((f.when(x)-real[0])/pace),t)
    face,low,lean,side,nod = col("face",.20),col("low",.20),col("lean",.2),col("side",.2),col("nod",.2)
    look = _through(T,[k["face"] if k["look"] is None else k["look"] for k in K],clock,step,.22)
    face = drive.turn(face,[k["face"] for k in K])
    foot = tracks(rig,f,clock,step,1.,drive if drive.rows else None)
    on = {s:foot[s]["on"] for s in "LR"}
    # 浮いている足には乗らない
    fly = ~on["L"]&~on["R"]
    w = np.where(fly,w,np.where(~on["L"],0.,np.where(~on["R"],1.,w)))
    w = smooth(w,.04/dt)
    Pz = foot["L"]["spot"]*w[:,None]+foot["R"]["spot"]*(1-w)[:,None]
    # 骨盤は、胸の向きと両足の向きの間
    feet_yaw = foot["L"]["yaw"]*(.25+.5*w)+foot["R"]["yaw"]*(.75-.5*w)
    hips = smooth(face+np.clip(.42*(feet_yaw-face),-32,32),.15/dt)
    hips = drive.hips(hips)
    if sharp(f):
        for s in "LR":                          # 床に残した足も、腰が回った分だけ、指の付け根で回る
            _follow(foot[s],hips,s,sh,leg,dt)
    B = {}
    B["Pelvis"] = deg(Z,hips)@deg(X,.3*side)@deg(Y,2.+.45*lean)
    B["UpperChest"] = deg(Z,face)@deg(X,side)@deg(Y,1.+lean)
    B["Spine"],B["Chest"] = slerp(B["Pelvis"],B["UpperChest"],.30),slerp(B["Pelvis"],B["UpperChest"],.68)
    B["Head"] = deg(Z,face+np.clip(look-face,-62,62))@deg(Y,nod+.35*lean)
    B["Neck"] = slerp(B["UpperChest"],B["Head"],.5)
    for s in "LR":
        Fy = deg(Z,foot[s]["yaw"])
        B["Foot."+s] = Fy@deg(Y,foot[s]["pitch"])
        B["Toes."+s] = Fy@deg(Y,_toes(foot[s],0.,sh))
    feet = {s:_tipped(sh,foot[s],np.zeros(F),s) for s in "LR"}
    # 手：胸の向き（傾きは入れない）から見た場所と向き
    turn = deg(Z,face)
    hand,shape,wrist,fixed = {},{},{},key_arms(rig,K,lv,arm,scale,drive)
    straight = {s:drive.straight(s) for s in "LR"}
    for s in "LR":
        q = [k[s] for k in K]
        spots = np.array([(x,y,_level(z,lv)) for (x,y,z),*_ in q],float)
        pos = drive.hand(s,_through(T,spots,clock,step,.16),spots)*arm
        hand[s] = mv(turn,pos)
        wrist[s] = {n:drive.hand(s,_through(T,fixed[s][n],clock,step,.16),fixed[s][n]) for n in ("swivel","twist","swing")}
        kinds = [h[3] if len(h)>3 else "palm" for h in q]
        shape[s] = {k:_through(T,[1.*(x==k) for x in kinds],clock,step,.10) for k in ("fist","hook","rest")}
    clasp,join = np.clip(col("clasp",.10),0,1)[:,None],np.zeros((F,3))
    stand = rig.H[rig.i["Pelvis"]]
    high = stand[2]-stand_drop(rig)-low*leg
    quick = sharp(f)
    hops = _hops(rig,f,real,clock,high,foot,pace,dt,scale)
    if drive.rows:
        for q in hops["list"]:
            for s in "LR":
                drive.leap(q,s)
    calm = high.copy()                          # 跳ばないとした時の、立ち方の高さ
    high,air = hops["high"],hops["air"]
    ride = {}
    n = np.where(air,.02,np.maximum(G9+acc(smooth(high,.05/dt)*1. if not air.any() else high,dt)*scale,4.))
    pel = np.c_[np.stack([gait.follow(Pz[:,j]*scale,n,high*scale*1.02,G9,dt) for j in (0,1)],1)/scale-stand[:2],high-stand[2]]
    drop = np.zeros(F)
    tip = {s:np.zeros(F) for s in "LR"}
    whole,pull = feet,{s:np.zeros((F,3)) for s in "LR"}
    last = 8
    around,tilt = np.tile(np.eye(3),(F,1,1)),np.zeros((F,2))      # 空中で足した縦の回りと、上体の傾き（合計）
    for i in range(last+1):
        pel[:,2] = high-stand[2]-drop
        G = dict(B)
        if i<last-1 and _heels(rig,G,pel,feet,foot,tip,w,dt,air) or (i==0 and air.any()):      # 体重の抜けた後ろ足は、届かなくなる前にかかとを上げる
            for s in "LR":                      # 踏み切りは、指の付け根で床を押し切る
                tip[s] = np.maximum(tip[s],np.where(on[s],hops["push"]*(SPRING-foot[s]["pitch"]),0))
            whole = {s:_tipped(sh,foot[s],tip[s],s) for s in "LR"}
            for s in "LR":
                Fy,q = deg(Z,foot[s]["yaw"]),foot[s]["pitch"]+tip[s]
                B["Foot."+s],B["Toes."+s] = Fy@deg(Y,q),Fy@deg(Y,_toes(foot[s],tip[s],sh))
            G = dict(B)
        if i<last-1:                            # 上げた足が届かない時は、腰を下げずに足を引き寄せる
            _draw(rig,G,pel,whole,pull,foot,dt)
            feet = {s:whole[s]+pull[s] for s in "LR"}
            _fly(rig,hops,B,pel,stand,face,around,feet,foot,sh,dt)
            G = dict(B)
        need = np.where(air,0,legs(rig,G,pel,feet,on=on,dt=dt))
        if quick:
            _knee(rig,G,pel,feet,foot,air,dt)
        if need.max()>1e-4 and i<last:          # それでも脚が届かない所は、前後もなめらかに腰を下げる
            from scipy.ndimage import maximum_filter1d
            drop = np.minimum(drop+smooth(maximum_filter1d(need,2*int(.70/dt)+1)*1.08,.30/dt),.30*leg)
            pel[:,2] = high-stand[2]-drop
            G = dict(B)
            need = np.where(air,0,legs(rig,G,pel,feet,on=on,dt=dt))
            if quick:
                _knee(rig,G,pel,feet,foot,air,dt)
        far = _arms(rig,G,pel,hand,wrist,dt,scale,straight)
        if 1<=i<last:
            push = _apart(rig,G,pel,dt)         # 交わる両手は、触れ合う手前まで前後に離す
            for s in "LR":
                hand[s] = hand[s]+push[s]*(1-clasp)+_outside(rig,G,pel,s,dt,scale)
            if clasp.max()>0:                   # 掌と拳を合わせる。動かす量は手ごとに半分ずつ
                new = grip.apart(rig,G,rig.fk(G,pel)[1])+clasp*join
                for s,k in (("L",.5),("R",-.5)):
                    hand[s] = hand[s]+k*clasp*(new-join)
                join = new
        st = body.state(G,pel,dt)
        if i==last:
            break
        if 1<=i<last-1:
            more,spin = _spin(B,air,st["L"],body,dt,tilt)   # 前後左右の傾きは上体と腕だけ、縦の回りは脚も一緒
            around = spin@around
            for s in "LR":
                hand[s] = mv(more,hand[s])
        hh = st["com"][:,2]
        n = np.maximum(G9+smooth(acc(smooth(hh,.05/dt),dt),.03/dt),4.) if not air.any() else np.where(air,.02,np.maximum(G9+acc(hh,dt),2.))
        for a,b in runs(air):                       # 空中の重心は放物線
            if 0<a and b<F and b-a>3:
                u = np.arange(b-a+1)*dt             # 踏み切りの最後のコマから、着いた最初のコマまで
                T_ = u[-1]+dt
                z0,z1 = hh[a-1],hh[b]
                want = z0+(z1-z0)*u/T_+.5*G9*u*(T_-u)
                high[a-1:b] += (want-hh[a-1:b])/scale
                q = min(int(.22/dt),a-2)            # 踏み切りは、飛び出す速さまで上げ切ってから離れる（足りない分は、先に沈んで助走を取る）
                if q>3:
                    lack = np.clip((z1-z0)/T_+.5*G9*T_-(hh[a-1]-hh[a-2])/dt,0,1.2)
                    s = np.arange(q+1)/q
                    high[a-1-q:a] += lack*q*dt*(s**3-s**2)/scale
                _land(drive,high,calm,hh,air,b,(z1-z0)/T_-.5*G9*T_,dt,scale,ride)
        dL = smooth(diff(st["L"],dt),.05/dt)/body.mass
        e = np.clip(np.stack([-dL[:,1]/hh,dL[:,0]/hh],1),-3.,3.)*(~maximum_filter1d_(air,int(.04/dt)))[:,None]
        goal = np.stack([gait.follow(Pz[:,j]*scale,n,hh,G9,dt,e[:,j]) for j in (0,1)],1)
        pel[:,:2] += (goal-st["com"][:,:2])/scale
    _fingers(rig,G,shape,pel,dt,scale,{s:drive.clench(s) for s in "LR"},clasp[:,0])
    cut = slice(n0,n0+len(times))
    info = dict(form=dict(name=m["form"],pace=pace,seconds=round(length(m),2),titles=[(k,x,round(z,2)) for k,x,z in titles(m)],
                          effort=dict(mass=round(body.mass,1),strong=f.strong,
                                      punch=[dict(hand=q["s"],hit=round(q["hit"]-n0*dt,3),seconds=round(q["path"].seconds,3),speed=round(q["path"].speed,2),late=round(q["late"],3),whole=round(q["path"].whole,3),delay=q["path"].delay) for q in drive.rows if 0<=q["hit"]-n0*dt<=len(times)*dt],
                                      kick=[dict(foot=q["s"],hit=round(q["hit"]-n0*dt,3),seconds=round(q["seconds"],3),speed=round(q["speed"],1),have=round(q["have"],3)) for q in drive.kicks if 0<=q["hit"]-n0*dt<=len(times)*dt],
                                      land=[dict(at=round((b-n0)*dt,3),**{k:round(v,3) for k,v in q.items()}) for b,q in sorted(ride.items()) if n0<=b<n0+len(times)]),
                          arm_short_cm={s:round(float(v[cut].max()),1) for s,v in far.items()}),
                reach_short_mm=round(float(need[cut].max())*scale*1000,2))
    return {k:v[cut] for k,v in G.items()},pel[cut],{k:v[cut] for k,v in feet.items()},{k:v[cut] for k,v in on.items()},info


TURN = 20.,46.                # 腰に対して、足が内へ・外へ向いてよい角度（股と足首のねじれを足した分）


def _follow(q,hips,s,sh,leg,dt):
    """腰だけが先に回って、足の向きが置いて行かれた分を、指の付け根を軸に回す（着いている足も、浮いている足も）"""
    sg = 1 if s=="L" else -1
    past = lambda y: (lambda d: np.minimum(d+TURN[0],0)+np.maximum(d-TURN[1],0))(((y-hips)*sg+180)%360-180)
    was = q["yaw"].copy()
    more = np.zeros(len(was))
    for _ in range(8):                          # なめらかにしても限りの中に入るまで
        more -= 1.1*past(was+more*sg)
        more = smooth(more,.05/dt)
    if np.abs(more).max()<.5:
        return
    q["yaw"] = was+more*sg
    at = lambda y: (lambda r: np.stack([np.cos(r),np.sin(r)],1)*sh.ball+np.stack([-np.sin(r),np.cos(r)],1)*sg*sh.out)(np.radians(y))
    move = at(was)-at(q["yaw"])                 # 床を離れている間も続ける（離れる・着く瞬間に足が跳ばない）
    sole,r0 = gait.Sole(sh.ankle,sh.heel,sh.ball,sh.toe_z),np.radians(q["raw"])
    fw = lambda y: np.stack([np.cos(np.radians(y)),np.sin(np.radians(y))],1)
    move += (fw(q["yaw"])-fw(was))*(sole.x(r0)-sole.x(0*r0))[:,None]     # かかとを上げて転がった分も、新しい向きへ
    q["A"][:,:2] += move
    a = np.radians(q["yaw"])
    q["spot"] = q["A"][:,:2]+np.stack([np.cos(a),np.sin(a)],1)*((.36*sh.ball)*(1-ss(2,14,q["pitch"]))+.85*sh.ball*ss(2,14,q["pitch"]))[:,None]


def maximum_filter1d_(m,r):
    """印を前後 r コマへ広げる"""
    from scipy.ndimage import binary_dilation
    return binary_dilation(m,iterations=r) if r>0 and m.any() else m


def _land(drive,high,calm,hh,air,b,v,dt,scale,ride,span=1.3):
    """着地。空中から続く速さのまま、両脚の筋力で受け止める。high を直し、ride に結果を残す"""
    F = len(hh)
    e = min(F,b+int(span/dt))
    later = np.flatnonzero(air[b+2:])
    if len(later):
        e = min(e,b+2+int(later[0])-int(.45/dt))        # 次の踏み切りの沈みには掛けない
    if e-b<int(.25/dt):
        return
    stance = hh[b:e]+(calm[b:e]-high[b:e])*scale
    thigh,shin,foot = drive.legs
    full = .994*(thigh+shin)
    bend = lambda z: np.pi-np.arccos(np.clip((thigh**2+shin**2-np.clip(full-(hh[b]-z),.42*full,full)**2)/(2*thigh*shin),-1,1))
    rest = stance[min(int(.30/dt),len(stance)-1)]
    z,info = landing.absorb(hh[b],v,stance,dt,lambda z:float(drive.st.leg(bend(z),thigh,shin,foot)),drive.st.mass*G9,float(np.clip(hh[b]-rest+.03,.14,.55*full)))
    u = np.arange(e-b)*dt
    keep = 1-ss(u[-1]-.35,u[-1],u)
    high[b:e] += (z-hh[b:e])/scale*keep
    ride[b] = dict(info,speed=float(-v))


def _hops(rig,f,real,clock,high,foot,pace,dt,scale):
    """跳躍の前後の腰の高さ。しゃがみから一定の力で伸び上がり、放物線、着いてから受け止める → dict(high, air, push 踏み切りの割合, list)"""
    F,leg = len(real),of(rig).leg
    high,push,rows = high.copy(),np.zeros(F),[]
    air = np.zeros(F,bool)
    top = rig.H[rig.i["Pelvis"]][2]-stand_drop(rig)
    g = G9/scale
    for a,b,keys in f.leaps:
        ta,tb = (np.array([f.when(a),f.when(b)])-real[0])/pace
        i,j = int(np.ceil(ta/dt)),int(np.ceil(tb/dt))
        if j<=1 or i>=F-1:
            continue
        T = tb-ta
        v = g*T/2
        t = np.arange(F)*dt
        up,down = top+.05*leg,top+.0*leg         # つま先で伸び切った高さと、着く時の高さ
        at = lambda x: float(np.interp(x,t,high0))
        high0 = high.copy()
        pre = np.clip(2*(up-at(ta-.22))/v,.12,.45)
        v1 = (down-up)/T-g*T/2                       # 着く時の速さ
        v = (down-up)/T+g*T/2
        post = np.clip(2*(down-at(tb+.30))/-v1,.14,.50)
        def bridge(m,x0,x1,y0,y1,s0,s1):
            h = x1-x0
            u = (t[m]-x0)/h
            high[m] = y0*(1+2*u)*(1-u)**2+s0*h*u*(1-u)**2+y1*u*u*(3-2*u)+s1*h*u*u*(u-1)
        slope = lambda x: (at(x+dt)-at(x-dt))/(2*dt)
        bridge((t>=ta-pre)&(t<ta),ta-pre,ta,at(ta-pre),up,slope(ta-pre),v)
        m = (t>=ta)&(t<tb)
        high[m] = up+v*(t[m]-ta)-g*(t[m]-ta)**2/2
        bridge((t>=tb)&(t<tb+post),tb,tb+post,down,at(tb+post),v1,slope(tb+post))
        air |= m
        push = np.maximum(push,np.where(t<ta,ss(ta-.13,ta,t),0))
        u = np.clip((t-ta)/T,0,1)
        hop = np.where(m,(up-top)*0+v*(t-ta)-g*(t-ta)**2/2-(down-up)*u,0)
        rows.append(dict(a=ta,T=T,m=m,u=u,b=np.where(m,ss(0,.24,u)*(1-ss(.74,1,u)),0),hop=hop,keys=keys))
    return dict(high=high,air=air,push=push,list=rows)


def _knee(rig,G,pel,feet,foot,air,dt):
    """高く上げた脚のひざは、つま先の向きによらず、体の前か上へ曲げる（つま先を伸ばした蹴りで、ひざが裏返るのを防ぐ）"""
    D,P = rig.fk_subset(G,pel,["Pelvis","UpperLeg.L","UpperLeg.R"])
    side = D[rig.i["Pelvis"]][:,:,1]
    for s in "LR":
        e = unit(feet[s]-P[rig.i["UpperLeg."+s]])
        g = smooth(np.where(air,1.,ss(.02,.12,foot[s]["above"]/of(rig).leg)),.03/dt)
        if g.max()<1e-3:
            continue
        want = np.cross(e,side)
        now = G["UpperLeg."+s][:,:,0]
        now = now-(now*e).sum(1)[:,None]*e
        a = np.arctan2((np.cross(now,want)*e).sum(1),(now*want).sum(1))
        R = exp(e*(a*g)[:,None])
        for n in ("UpperLeg.","LowerLeg."):
            G[n+s] = R@G[n+s]


def _spin(B,air,L,body,dt,tilt,most=.34):
    """空中では回転の勢いが変わらない。脚を振った分だけ、体を反対へ回す（着く時には元の向きへ戻る）"""
    I = .058*body.mass*np.array([1.,1.,.55])            # 体を起こした人の回りにくさ（前後・左右・縦）
    more = np.zeros((len(air),3))
    for a,b in runs(air):
        if b-a<5:
            continue
        d = L[a:b]-L[a:b].mean(0)
        th = -np.cumsum(d,0)*dt/I
        th -= np.linspace(0,1,b-a)[:,None]*th[-1]
        u = np.linspace(0,1,b-a)[:,None]
        more[a:b] = np.clip(.6*th,-.16,.16)*ss(0,.12,u)*(1-ss(.86,1,u))
    more = smooth(more,.03/dt)
    more[:,:2] = np.clip(tilt+more[:,:2],-most,most)-tilt
    tilt += more[:,:2]
    R = exp(more)
    for n in ("Pelvis","Spine","Chest","UpperChest","Neck","Head"):
        B[n] = R@B[n]
    return R,exp(more*[0,0,1])


def _fly(rig,hops,B,pel,stand,face,around,feet,foot,sh,dt):
    """空中の足。床の道筋を体と一緒に持ち上げ、股から見た場所（蹴り・抱え込み）へつなぐ"""
    from scipy.interpolate import PchipInterpolator
    mid = pel+stand
    for q in hops["list"]:
        m,u = q["m"],q["u"]
        if not m.any():
            continue
        for s,sg in (("L",1),("R",-1)):
            K,back = q["keys"][s],q["b"]
            at = PchipInterpolator([k[0] for k in K],[k[1:] for k in K])(np.clip(u,K[0][0],K[-1][0])) if len(K)>1 else np.repeat([K[0][1:]],len(u),0)
            if s in q.get("kick",{}):
                j,path,rate,hit,way = q["kick"][s]
                k = (u>=K[j-1][0])&(u<=K[j][0])
                g = path.at((u[k]*q["T"]-hit)*rate)
                at[k,:3] = way(g)
                g = g[:,None]
                at[k,3:] = np.array(K[j-1][4:])*(1-g)+np.array(K[j][4:])*g
                e = j+1 if j+2<len(K) else j            # 蹴り終えた足は、そこから着地まで、止まらずに一息で戻す
                at[u>K[e][0]] = K[e][1:]
                back = ss(0,.24,u)*(1-ss(K[e][0],1,u))*m
            goal = mid+mv(around@deg(Z,face),np.c_[at[:,0],sg*at[:,1],-at[:,2]]*sh.leg)
            A = feet[s].copy()
            A[:,2] += q["hop"]
            A = A+(goal-A)*back[:,None]
            A = A+(smooth(A,.012/dt)-A)*back[:,None]
            hip = mid+mv(B["Pelvis"],rig.H[rig.i["UpperLeg."+s]]-rig.H[rig.i["Pelvis"]])
            full = .994*(np.linalg.norm(rig.H[rig.i["LowerLeg."+s]]-rig.H[rig.i["UpperLeg."+s]])+np.linalg.norm(rig.H[rig.i["Foot."+s]]-rig.H[rig.i["LowerLeg."+s]]))
            v = A-hip
            L = np.linalg.norm(v,axis=1)
            A = hip+v*np.minimum(1,full/np.maximum(L,1e-9))[:,None]
            feet[s] = np.where(m[:,None],A,feet[s])
            pitch = foot[s]["pitch"]+(at[:,3]-foot[s]["pitch"])*back
            Fy = slerp(np.tile(np.eye(3),(len(u),1,1)),around,q["b"])@deg(Z,foot[s]["yaw"]+(face-foot[s]["yaw"])*q["b"])
            B["Foot."+s] = np.where(m[:,None,None],Fy@deg(Y,pitch),B["Foot."+s])
            B["Toes."+s] = np.where(m[:,None,None],Fy@deg(Y,pitch),B["Toes."+s])


def _toes(q,tip,sh):
    """つま先の傾き。床に近い間は寝かせ、浮いた高さの分だけ下がってよい"""
    p = q["pitch"]+tip
    most = np.degrees(np.arcsin(np.clip(.8*q["above"]/(sh.tip-sh.ball),0,1)))
    return np.where(p>0,np.minimum(p*(1-q["flat"]),most),p)


def _tipped(sh,q,tip,s):
    """かかとを tip 度だけ余分に上げた足首。指の付け根は動かさない"""
    sole = gait.Sole(sh.ankle,sh.heel,sh.ball,sh.toe_z)
    a,r0,r1 = np.radians(q["yaw"]),np.radians(q["raw"]),np.radians(q["pitch"]+tip)
    fw = np.stack([np.cos(a),np.sin(a)],1)
    A = q["A"].copy()
    A[:,:2] += fw*(sole.x(r1)-sole.x(r0))[:,None]
    A[:,2] = np.maximum(A[:,2]+sole.z(r1)-sole.z(r0),sole.z(r1))
    return A


def _heels(rig,G,pel,feet,foot,tip,w,dt,air,most=50.):
    """脚が届かない足のうち、体重が抜けて腰より後ろにある足の、かかとを上げる角度を足す → 足したか"""
    from scipy.ndimage import maximum_filter1d
    sh = of(rig)
    D,P = rig.fk_subset(G,pel,["Pelvis","UpperLeg.L","UpperLeg.R"])
    more = False
    for s in "LR":
        H = lambda n: rig.H[rig.i[n+"."+s]]
        full = .992*(np.linalg.norm(H("LowerLeg")-H("UpperLeg"))+np.linalg.norm(H("Foot")-H("LowerLeg")))
        v = P[rig.i["UpperLeg."+s]]-feet[s]
        a = np.radians(foot[s]["yaw"])
        ahead = v[:,0]*np.cos(a)+v[:,1]*np.sin(a)
        mine = w if s=="L" else 1-w
        short = np.maximum(np.linalg.norm(v,axis=1)-full,0)*(ahead>0)*(mine<.55)*(~air)
        if short.max()<=1e-4:
            continue
        x = np.degrees(1.15*short/(.9*sh.ball))
        x = smooth(maximum_filter1d(x,2*int(.16/dt)+1),.10/dt)
        tip[s] = np.clip(tip[s]+x,0,np.maximum(most-foot[s]["pitch"],0))
        more = True
    return more


def _draw(rig,G,pel,feet,pull,foot,dt):
    """高く上げている足が脚の長さより遠い所で、足を股の方へ引き寄せる量を pull に足す"""
    from scipy.ndimage import maximum_filter1d,minimum_filter1d
    D,P = rig.fk_subset(G,pel,["Pelvis","UpperLeg.L","UpperLeg.R"])
    for s in "LR":
        H = lambda n: rig.H[rig.i[n+"."+s]]
        full = .994*(np.linalg.norm(H("LowerLeg")-H("UpperLeg"))+np.linalg.norm(H("Foot")-H("LowerLeg")))
        v = P[rig.i["UpperLeg."+s]]-feet[s]-pull[s]
        far = np.linalg.norm(v,axis=1)
        up = (foot[s]["above"]>.15*of(rig).leg).astype(float)       # 歩く足は、離れる・着く床の場所を守る
        short = np.maximum(far-full,0)*up
        if short.max()>1e-5:
            n = 2*int(.12/dt)+1
            free = smooth(minimum_filter1d(up,n),.05/dt)        # 着く前と離れた後は、床の場所のまま
            pull[s] += (smooth(maximum_filter1d(short,n),.06/dt)*free/np.maximum(far,1e-9))[:,None]*v


def _split(R,axis):
    """手首の回転 → (軸まわりのひねり 度, 残りの曲げ 度, ひねりだけの回転)"""
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(R).as_quat()
    a = 2*np.arctan2(q[:,:3]@axis,q[:,3])
    a = (a+np.pi)%(2*np.pi)-np.pi
    Tw = rot(axis,a)
    bend = np.degrees(np.linalg.norm(log(R@np.swapaxes(Tw,1,2)),axis=1))
    return np.degrees(a),bend,Tw


def _shoulder(rig,G,P,s,sg,W,d,dt,straight=None):
    """肩を上腕の向き d に付けて動かし、手首の目標を、腕が伸び切る手前でゆるめる → (肩, 手首の目標, 肩から目標への向き, 下, 外, 届かない量)"""
    H = lambda n: rig.H[rig.i[f"{n}.{s}"]]
    C = G["UpperChest"]
    d_ = np.einsum("fji,fj->fi",C,d)
    G["Shoulder."+s] = C@girdle.turn(smooth(d_,.08/dt) if dt else d_,sg)
    S = P[rig.i["Shoulder."+s]]+mv(G["Shoulder."+s],H("UpperArm")-H("Shoulder"))
    full = np.linalg.norm(H("Forearm")-H("UpperArm"))+np.linalg.norm(H("Hand")-H("Forearm"))
    v = W-S
    L = np.linalg.norm(v,axis=1)
    a = .90*full
    soft = np.where(L>a,a+(.98*full-a)*(1-np.exp(-np.maximum(L-a,0)/(.98*full-a))),L)
    if straight is not None:                    # 突き切る腕は、届くかどうかでなく、伸ばし切る
        soft = soft+(STRAIGHT*full-soft)*straight
    e = unit(v)
    # ひじの向きの基準。前・やや外・下へ伸ばした腕での「下」を、腕の向きへ最小の回転で運ぶ。
    # 途切れるのは真反対（後ろ・内・上）だけで、手はそこへ行かない（世界の「下」を基準にすると、手が肩の真下を通る時にひじが飛ぶ）
    home = unit(np.array([.75,.35*sg,-.55]))
    pole = np.array([-.12,.28*sg,-1.])
    pole = unit(pole-(pole@home)*home)
    down = mv(C,mv(between(home,np.einsum("fji,fj->fi",C,e)),pole))
    return S,S+v*(soft/np.maximum(L,1e-9))[:,None],down,np.cross(e,down)*(1 if s=="R" else -1),L-soft


def _middle(rig,G,pel):
    """両肩の真ん中と、骨の位置"""
    H = lambda n: rig.H[rig.i[n]]
    D,P = rig.fk(G,pel)
    return P[rig.i["UpperChest"]]+mv(G["UpperChest"],(H("UpperArm.L")+H("UpperArm.R"))/2-H("UpperChest")),P


def key_arms(rig,K,lv,arm,scale,drive=None):
    """全部の鍵の姿で、ひじの向きと、前腕から見た手首の曲げ・ひねりを決める → {L/R: dict(swivel 度, twist 度, swing (K,3), 手首, ひねり, 届かない cm)}
    手の向きをこの形でつなぐと、途中で手首が関節の動く範囲を外れない"""
    round_ = np.repeat(np.array([float(k["clasp"]) for k in K]),13)            # 抱拳礼は、ひじを外へ張って丸く抱える
    many = 13                                   # reach が前後のコマでひじの向きをならすので、同じ姿を並べて解く
    col = lambda n: np.repeat(np.array([k[n] for k in K],float),many)
    G = {"Pelvis":deg(Z,col("face"))}
    C = G["UpperChest"] = deg(Z,col("face"))@deg(X,col("side"))@deg(Y,1.+col("lean"))
    F = len(C)
    mid,P = _middle(rig,G,np.zeros((F,3)))
    out = {}
    pick = slice(many//2,None,many)
    for s,sg in (("L",1),("R",-1)):
        H = lambda n: rig.H[rig.i[f"{n}.{s}"]]
        T = deg(Z,col("face"))
        W = mid+mv(T,np.repeat(np.array([(x,y,_level(z,lv)) for (x,y,z),*_ in (k[s] for k in K)]),many,0)*arm)
        R = T@np.repeat(np.stack([_hand(rig,s,k[s][1],k[s][2]) for k in K]),many,0)
        f0 = unit(H("Hand")-H("Forearm"))
        chest = float(of(rig).chest_w)
        d,best = unit(W-P[rig.i["Shoulder."+s]]),None
        full = np.zeros(len(K))
        for q in drive.rows if drive else ():
            if q["s"]==s:
                full[q["k"]] = 1.
        full = np.repeat(full,many) if full.any() else None
        for _ in range(3):
            S,T_,down,side,far = _shoulder(rig,G,P,s,sg,W,d,None,full)
            cost,rows = [],[]
            for c in SWIVEL:
                a = np.radians(c)
                A,B,E,_ = reach(rig,s,S,T_,down*np.cos(a)+side*np.sin(a))
                tw,bend,Tw = _split(np.swapaxes(B,1,2)@R,f0)
                sw = log(np.swapaxes(B,1,2)@R@np.swapaxes(Tw,1,2))
                rise = np.maximum((E-S)[:,2]*scale-.02,0)
                x = np.einsum("fji,fj->fi",C,E-mid)
                inside = np.maximum(.95*chest-sg*x[:,1],0)*scale*(x[:,0]<.2*arm)
                cost.append(((np.maximum(bend-32-22*round_,0)/16)**2+(np.maximum(np.abs(tw)-66,0)/14)**2+((c-8+38*round_)/(70-35*round_))**2+(np.maximum(rise-.06*round_,0)/.05)**2+(inside/.05)**2)[pick])
                rows.append([v[pick] for v in (tw,bend,sw,unit(E-S))])
            cost = np.stack(cost,1)
            jump = .0011*(SWIVEL[:,None]-SWIVEL[None])**2
            q,back = cost[0],[]
            for row in cost[1:]:
                z = q[None]+jump
                k = z.argmin(1)
                back.append(k)
                q = z[np.arange(len(k)),k]+row
            i = [int(q.argmin())]
            for k in back[::-1]:
                i.append(int(k[i[-1]]))
            i = np.array(i[::-1])
            tw,bend,sw,d_ = (np.stack([r[n] for r in rows])[i,np.arange(len(i))] for n in range(4))
            d = np.repeat(d_,many,0)
        n = np.linalg.norm(sw,axis=1)
        out[s] = dict(swivel=SWIVEL[i],twist=np.clip(tw,-TWIST,TWIST),swing=sw*np.minimum(1,np.radians(WRIST)/np.maximum(n,1e-9))[:,None],
                      手首=bend,ひねり=np.abs(tw),届かない=far[pick]*scale*100)
    return out


def _arms(rig,G,pel,where,wrist,dt,scale,straight=None):
    """手首を決めた場所へ置く。ひじの向きと手首の曲げは、鍵の姿の間を続けてつないだ値"""
    mid,P = _middle(rig,G,pel)
    far = {}
    for s,sg in (("L",1),("R",-1)):
        q = wrist[s]
        W = mid+where[s]
        d = unit(W-P[rig.i["Shoulder."+s]])
        a = np.radians(q["swivel"])[:,None]
        for _ in range(3):
            S,T_,down,side,short = _shoulder(rig,G,P,s,sg,W,d,dt,straight[s] if straight and straight[s].any() else None)
            A,B,E,_ = reach(rig,s,S,T_,down*np.cos(a)+side*np.sin(a))
            d = unit(E-S)
        f0 = unit(rig.H[rig.i["Hand."+s]]-rig.H[rig.i["Forearm."+s]])
        G["UpperArm."+s],G["Forearm."+s],G["Hand."+s] = A,B,B@exp(q["swing"])@rot(f0,np.radians(q["twist"]))
        far[s] = short*scale*100
    return far


def _apart(rig,G,pel,dt):
    """両手・両腕の間が太さより狭い所で、手ごとに動かす量 {L/R: (F,3)}。前後（胸の前の向き）だけで離し、
    前にある手を多めに動かす（後ろの手を下げると胸に当たる）"""
    sh = of(rig)
    D,P = rig.fk(G,pel)
    at = lambda n,s: P[rig.i[n+"."+s]]
    r = sh.limb["Hand"]
    rows = {}
    for s in "LR":
        a,h = at("Forearm",s),at("Hand",s)
        m,e = at("Middle1",s),at("Middle3",s)
        rows[s] = [(a+(h-a)*u,r*1.12) for u in (.55,.7,.85,1.)]+[(h+(m-h)*u,r*.95) for u in (.5,1.)]+[(m+(e-m)*u,r*.62) for u in (.5,1.)]
        th = mv(D[rig.i["Hand."+s]],rig.T[rig.i["Thumb3."+s]]-rig.H[rig.i["Hand."+s]])        # 親指は、手に付いた休止の形で見る
        rows[s] += [(h+th*u,r*.55) for u in (.6,1.)]
    fw = G["UpperChest"][:,:,0]*[1,1,0]
    fw = unit(fw)
    front,back = np.zeros(len(pel)),np.zeros(len(pel))      # 左手を前へ・後ろへ出して離すのに要る量
    for p,a in rows["L"]:
        for q,b in rows["R"]:
            v = p-q
            x = (v*fw).sum(1)
            side = np.maximum((v**2).sum(1)-x*x,0)
            need = np.sqrt(np.maximum((a+b)**2-side,0))     # この組が離れるのに要る、前後の間
            m = np.abs(x)<need
            front,back = np.where(m,np.maximum(front,need-x),front),np.where(m,np.maximum(back,need+x),back)
    deep = np.minimum(front,back)
    if deep.max()<1e-5:
        return {s:np.zeros_like(pel) for s in "LR"}
    # 前にある手は、触れている間は入れ替わらない
    from scipy.ndimage import maximum_filter1d
    out = {s:np.zeros(len(pel)) for s in "LR"}
    for a,b in runs(maximum_filter1d((deep>0).astype(int),2*int(.15/dt)+1)>0):
        s = 1. if front[a:b].sum()<=back[a:b].sum() else -1.
        w = np.zeros(len(pel))
        w[a:b] = (front if s>0 else back)[a:b]
        w = smooth(maximum_filter1d(w,2*int(.20/dt)+1),.12/dt)
        out["L" if s>0 else "R"] += .9*w
        out["R" if s>0 else "L"] -= .2*w
    return {s:v[:,None]*fw for s,v in out.items()}


def _outside(rig,G,pel,s,dt,scale):
    """手と手首が胴・頭・ももに入る所で、手を外へ（少し前寄りに）押す量 (F,3)。体の太さは人物ごとに測った値"""
    from scipy.ndimage import maximum_filter1d
    sh = of(rig)
    D,P = rig.fk(G,pel)
    wr = sh.limb["Hand"]*1.1
    i = rig.i["Hand."+s]
    a,h = P[rig.i["Forearm."+s]],P[i]
    tip = h+mv(D[i],(rig.T[i]-rig.H[i])*1.3)
    fw = unit(D[rig.i["UpperChest"]][:,:,0]*[1,1,0])
    need,way = np.zeros(len(pel)),fw.copy()
    for _,p,q,r in sh.caps(D,P,rig):
        ab = q-p
        for x0,x1,rr in ((a*.4+h*.6,h,wr),(h,tip,wr*.55)):
            for u in (0.,.33,.67,1.):
                x = x0+(x1-x0)*u
                t = np.clip(((x-p)*ab).sum(1)/np.maximum((ab**2).sum(1),1e-9),0,1)
                v = x-p-ab*t[:,None]
                L = np.maximum(np.linalg.norm(v,axis=1),1e-6)
                out = unit((v/L[:,None]+.6*fw)*[1,1,.3])
                k = np.maximum(r+rr+.004/scale-L,0)/np.maximum((out*v).sum(1)/L,.4)
                m = k>need
                need[m],way[m] = k[m],out[m]
    if need.max()<1e-5:
        return np.zeros_like(pel)
    w = smooth(maximum_filter1d(need,2*int(.16/dt)+1),.12/dt)
    side = unit(smooth(way*(need[:,None]+1e-4),.22/dt))
    return .8*w[:,None]*side


def _alive(rig,G,pel,s,dt,scale):
    """掌の指の動き → (張り 0〜1, 指の曲げを足す量 {指: (F,3) 度})
    張り    腕を伸ばす間は指先まで伸び、引く間はゆるむ
    しなり  手のひらの向きへ動く手では指が反り、甲の向きへ動く手では指が遅れて曲がって付いて来る。小指ほど遅く大きい"""
    D,P = rig.fk(G,pel)
    h,a = rig.i["Hand."+s],rig.i["UpperArm."+s]
    full = np.linalg.norm(rig.H[rig.i["Forearm."+s]]-rig.H[a])+np.linalg.norm(rig.H[h]-rig.H[rig.i["Forearm."+s]])
    r = np.linalg.norm(P[h]-P[a],axis=1)
    push = np.tanh(smooth(diff(r,dt)*scale,.10/dt)/.16)
    tense = np.clip(smooth(.38*ss(.55,.88,r/full)+.31*(1+push),.12/dt),0,1)
    chest = rig.i["UpperChest"]
    v = smooth(diff(np.einsum("fji,fj->fi",D[chest],P[h]-P[chest]),dt)*scale,.05/dt)
    palm = np.einsum("fji,fj->fi",D[chest],-D[h][:,:,2])
    go = (v*palm).sum(1)
    wave = -np.where(go>0,8.*np.tanh(go*22./8.),10.*np.tanh(go*26./10.))
    t = np.arange(len(r))*dt
    out = {}
    for n,(late,size) in dict(Index=(0.,.8),Middle=(.03,1.),Ring=(.065,1.15),Little=(.10,1.3),Thumb=(.02,.35)).items():
        q = lag(np.interp(t-late,t,wave),dt,2.6,.62)*size
        out[n] = np.stack([q*.75,np.interp(t-.03,t,q)*.95,np.interp(t-.05,t,q)*.55],1)     # 先の節ほど遅れる
    return tense,out


def _fingers(rig,G,shape,pel,dt,scale,clench=None,tuck=None):
    """手の形。掌は、腕の伸び縮みと手の速さで、張りとゆるみの間を動く。拳・勾手・自然に下ろした手へ、途中も続けて変わる"""
    from .build import fold_thumb
    F = len(G["Pelvis"])
    rows = []
    q = {s:{k:np.clip(v,0,1) for k,v in shape[s].items()} for s in "LR"}
    free = {s:np.clip(1-q[s]["fist"]-q[s]["hook"]-q[s]["rest"],0,1) for s in "LR"}
    live = {s:_alive(rig,G,pel,s,dt,scale) for s in "LR"}
    for k,name in (("fist","fist"),(None,"open"),("rest","relax")):
        w = {s:q[s][k]+(.48*(1-live[s][0])*free[s] if k=="rest" else 0) if k else (.20+.55*live[s][0])*free[s] for s in "LR"}
        rows.append(dict(left=name,right=name,weight=dict(left=w["L"],right=w["R"])))
    fingers(rig,dict(mix=rows),G,np.arange(F),F)
    fold_thumb(rig,G,rows)
    for s in "LR" if clench is not None and any(v.any() for v in clench.values()) else ():
        grip.close(rig,G,s,q[s]["fist"],clench[s])
    for s,sg in (("L",1),("R",-1)):
        for name,add in live[s][1].items():
            M = None
            for j in range(3):
                b = f"{name}{j+1}.{s}"
                if b not in rig.i:
                    continue
                d = rig.T[rig.i[b]]-rig.H[rig.i[b]]
                ax = np.cross(d,-Z) if name!="Thumb" else np.array([-.35*sg,0,-1.*sg])
                r = deg(ax,add[:,j]*free[s])
                M = r if M is None else M@r
                G[b] = G[b]@M
        if s=="L" and tuck is not None and tuck.max()>1e-3:
            way = lambda n: unit((rig.T[rig.i[n+"1.L"]]-rig.H[rig.i[n+"1.L"]])*[1,1,0])
            for n in ("Index","Middle","Ring","Little"):        # 四指は伸ばしてそろえる
                u,v = way(n),way("Middle")
                M = deg(Z,.85*np.degrees(np.arctan2(u[0]*v[1]-u[1]*v[0],u@v)))
                for j in range(3):
                    G[f"{n}{j+1}.L"] = slerp(G[f"{n}{j+1}.L"],G["Hand.L"]@M,tuck)
            M = np.eye(3)
            for j in range(3):
                b = f"Thumb{j+1}.L"
                if b in rig.i:
                    M = M@deg(np.array([-.55,0,-.8]),TUCK[j])
                    G[b] = slerp(G[b],G["Hand.L"]@M,tuck)
        if q[s]["hook"].max()<1e-3:
            continue
        for name,ang in dict(HOOK,Thumb=HOOK_THUMB).items():
            M = np.eye(3)
            for j in range(3):
                b = f"{name}{j+1}.{s}"
                if b not in rig.i:
                    continue
                d = rig.T[rig.i[b]]-rig.H[rig.i[b]]
                ax = np.cross(d,-Z) if name!="Thumb" else np.array([-.55*sg,0,-.8*sg])
                r = deg(ax,ang[j])
                if j==0 and name!="Thumb":
                    r = deg(Z,-sg*dict(Index=7,Middle=2,Ring=-4,Little=-9)[name])@r
                M = M@r
                G[b] = slerp(G[b],G["Hand."+s]@M,q[s]["hook"])
