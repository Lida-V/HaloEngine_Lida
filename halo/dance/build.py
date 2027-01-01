# Copyright (c) 2026 Lida
"""拍と足の置き場から全身を作る。順番は、足の道筋と押す点 → 重心の道筋（力学）→ 腰を重心へ合わせる → 脚・胸・腕。

着く足の時刻が拍になる。腰は拍で沈み、胸・頭・腕はそこから遅れて付いてくる。決めの姿勢は、手が拍に着くように早く動き出す。"""
import numpy as np
from ..move import gait,girdle
from ..move.body import Body,clear_arms,conserve_spin
from ..move.shape import of,stand as stand_drop
from ..move.tools import *
from ..move.act import twist
from . import beats,faces,pair,poses,steps

KEYS = {"type","beats","steps","poses","faces","offsets","loop","travel","size","bounce","sway","arms","delay","pair"}
DELAY = dict(chest=.05,head=.10,arms=.06)       # 腰から遅れる秒
NAIL = (.45,-.35,.8)                            # 休止の親指の爪が向く側（左手、T字）
# こぶしの親指の節ごとの (向き, 爪の側)。左手・T字の座標で、前・指先・上
FIST_THUMB = (((.25,.42,-.87),(.95,0.,.2)),((-.25,.80,-.55),(.6,-.2,-.7)),((-.93,.30,.05),(0.,0.,-1.)))
PASS = 2.3                                      # 運ぶ足が支える足をよける間隔。靴の幅に対する倍率
TILT,TILT_OUT = 34.,24.                         # 足首の横の傾きの目安と、そのためにひざを開く上限（度）【仮】
KNEE_OUT = 30.                                  # 脚どうしを避けるために、ひざを開く上限（度）
FLEX = 15.                                      # 浮いている足の、足首の反りの上限（度）
TOE = 48.,22.                                   # 跳ぶ時の、離れる・着く足の傾き（度）
LEAN = 58.                                      # 腰を下げた時に上体を前へ倒す角度。脚の長さだけ下げた時の度
REACH_DOWN = 56.                                # 床につく手の、指先を下げる角度（度）
SETTLE = 2.6                                    # 前後に足す秒。重心の道筋の、端の影響が消える長さ


class Score:
    """読み終えた振り付け。拍・足・姿勢の時刻と、くり返しの長さ"""
    def __init__(s,m,sh,scale=None):
        bad = set(m)-KEYS
        if bad:
            raise ValueError("dance に知らない項目 "+", ".join(sorted(bad))+"。使えるのは "+", ".join(sorted(KEYS-{"type"})))
        if "beats" not in m:
            raise ValueError("dance には beats（拍）と steps（足の運び）が要ります")
        num = lambda k,d,lo,hi: beats.number(m.get(k,d),lo,hi,k)
        s.t,s.end = beats.read(m["beats"])
        s.loop = m.get("loop",False)
        if type(s.loop) is not bool or type(m.get("travel",False)) is not bool:
            raise ValueError("loop と travel は true か false です")
        s.L = s.end-s.t[0]
        s.size,s.bounce,s.sway,s.arms = num("size",1.,.3,1.6),num("bounce",1.,0,2),num("sway",1.,0,2),num("arms",1.,0,2)
        d = m.get("delay") or {}
        if not isinstance(d,dict) or set(d)-set(DELAY):
            raise ValueError("delay は chest・head・arms の秒です")
        s.delay = {k:beats.number(d.get(k,v),0,.25,"delay の "+k) for k,v in DELAY.items()}
        R = steps.rows(m,s.t,s.end)
        unit = scale or .85/sh.leg              # 骨格の1が何 m か。場面を組む前の確認では、代表の脚の長さから見積もる
        if s.loop:
            s.ev,s.face,s.start,s.move = steps.cycle(R,sh,m.get("travel",False),s.size,unit)
        else:
            s.ev,s.face,_ = steps.place(R,sh,size=s.size,unit=unit)
            s.start,s.move = None,(0.,0.,0.)
        s.rows = R
        s.hold = [q["t"] for q in R if q["kind"]=="hold"]
        s.low = [q["t"] for q in R if q["kind"]=="down"]                 # しゃがみきる拍。弾みを重ねない
        s.sinks,s.floor = steps.sinks(R),steps.floor_hands(R,s.L if s.loop else None)
        s.keys = s._poses(m.get("poses") or {})
        s.faces = faces.read(m.get("faces") or {},s)
        s.raw = m
        s.pair = pair.read(m["pair"],s) if "pair" in m else None

    def _poses(s,d):
        if not isinstance(d,dict):
            raise ValueError("poses は {拍の番号: 姿勢} です")
        o = []
        for k,p in d.items():
            try:
                b = float(k)
            except ValueError:
                b = -1
            if not 1<=b<len(s.t)+1:
                raise ValueError(f"poses の {k}：拍の番号は 1〜{len(s.t)} です（半拍は 3.5 のように書きます）")
            w = p if isinstance(p,dict) and "pose" in p else dict(pose=p)
            if set(w)-{"pose","lead","late"}:
                raise ValueError(f"poses の {k}：書けるのは pose・lead・late です")
            late = beats.number(w.get("late",0.),-.2,.2,f"poses の {k} の late")
            lead = w.get("lead") and beats.number(w["lead"],.12,2.,f"poses の {k} の lead")
            o.append(dict(beat=b,t=s.at(b)+late,late=late,lead=lead,pose=poses.check(w["pose"],f"poses の {k} 拍目")))
        return sorted(o,key=lambda q:q["t"])

    def at(s,b):
        """拍の番号（小数でもよい）→ 秒"""
        t = s.t+[s.end]
        i = int(b)-1
        return t[i]+(t[i+1]-t[i])*(b-int(b))


def spread(s,a,b):
    """時刻 a〜b をおおうだけ、くり返しを並べる → (足, 向き, 姿勢, 拍, 始まりの状態, 周の番号の範囲)"""
    if not s.loop:
        return s.ev,s.face,s.keys,s.t,s.start,(0,0)
    lo,hi = int(np.floor((a-s.t[0])/s.L)),int(np.ceil((b-s.t[0])/s.L))
    mv_ = np.array(s.move[:2])
    ev,face,keys,ts = [],[],[],[]
    for n in range(lo,hi+1):
        # 1周ごとに、同じだけ進んで同じだけ回る（回るのは360の倍数なので、進む向きは変わらない）
        ev += [q|dict(t=q["t"]+n*s.L,ball=q["ball"]+n*mv_,yaw=q["yaw"]+n*s.move[2],body=q["body"]+n*s.move[2]) for q in s.ev]
        face += [(t+n*s.L,y+n*s.move[2]) for t,y in s.face]
        keys += [q|dict(t=q["t"]+n*s.L) for q in s.keys]
        ts += [t+n*s.L for t in s.t]
    st = dict(s.start,ball={k:v+lo*mv_ for k,v in s.start["ball"].items()},yaw={k:v+lo*s.move[2] for k,v in s.start["yaw"].items()},body=lo*s.move[2])
    return ev,face,keys,ts,st,(lo,hi)


def around(s,rows,t):
    """くり返しの前後の周も並べた鍵"""
    if not s.loop:
        return rows
    n0,n1 = int((t[0]-s.t[0])//s.L)-1,int((t[-1]-s.t[0])//s.L)+2
    return [dict(q,t=q["t"]+n*s.L,cycle=n,**({"off":q["off"]+n*s.L} if "off" in q else {})) for n in range(n0,n1) for q in rows]


def sink(s,t):
    """腰を下げる量（脚の長さに対する比）"""
    d = np.zeros(len(t))
    for q in sorted(around(s,s.sinks,t),key=lambda q:q["t"]):
        d = d+(q["size"]-d)*ss5(q["t"]-q["lead"],q["t"],t)
    return d


def leaps(sh,sole,ev,scale,deep=lambda x:0.):
    """跳ぶ区間の時刻と高さ。滞空の長さは前の拍からの間隔で決まり、高さ・踏み切りの速さは落下の法則から出る。長さは骨格の単位。deep: 時刻 → しゃがんでいる深さ（脚の長さに対する比）"""
    g = G9/scale
    out = []
    ts = sorted({q["t"] for q in ev})
    for q in ev:
        if q["kind"]!="jump" or q["foot"]!="L":
            continue
        prev = max([x for x in ts if x<q["t"]-1e-6] or [q["t"]-1.])
        gap = min(q["t"]-prev,1.2)
        rise = [float(sole.z(np.radians(a)))-sh.ankle for a in TOE]
        wide = max(0.,np.linalg.norm(q["ball"]-next(x for x in ev if x["kind"]=="jump" and x["foot"]=="R" and x["t"]==q["t"])["ball"])/2-sh.hip)
        up,down = rise[0]-.012*sh.leg,rise[1]-.035*sh.leg-(sh.leg-np.sqrt(max(sh.leg**2-wide**2,.3*sh.leg**2)))      # 立った高さから見た、離れる・着く時の腰
        air = float(np.clip(.50*gap,.20,.34))
        fall = lambda v: (v+np.sqrt(max(v*v+2*g*(up-down),0.)))/g
        if "high" in q:
            v = np.sqrt(2*g*q["high"]*sh.leg)
            air = fall(v)
        else:
            v = g*air/2-(up-down)/air
        sunk = float(deep(prev))
        for _ in range(12):
            room = gap-air
            d = float(np.clip(.10*sh.leg+.70*v*v/(2*g),.10*sh.leg,.30*sh.leg))+up        # 踏み切りで伸びる長さ
            if sunk>.05:                                # しゃがんだ所から跳ぶ時は、その深さから立ち上がりきる速さが要る
                d = max(d,up+(sunk+.03)*sh.leg)
                if 2.05*d/v>room*.98:
                    v = 2.05*d/max(room*.98,.05)
                    air = fall(v)
        tp = 2.05*d/v
        a = q["t"]-air
        if sunk>.05 and (v*v/(2*g)>.26*sh.leg or tp>room):
            raise ValueError(f"{q['beat']:g} 拍目　深さ {sunk:.2f} にしゃがんだ所から、この間隔では跳べません。先に up で立つか、間に hold を足してください")
        if tp>room*.98:
            tp = room*.98
            d = tp*v/2.05
        if tp<.12 or v/tp>1.75*g:
            raise ValueError(f"{q['beat']:g} 拍目　跳ぶ高さ {v*v/(2*g)/sh.leg:.2f}（脚の長さの比）には、前の拍からの時間が足りません。high を下げるか、前の拍を hold にしてください")
        v2 = g*air-v
        dl = float(np.clip(.075*sh.leg+.75*v2*v2/(2*g),.08*sh.leg,.28*sh.leg))
        out.append(dict(t=q["t"],off=a,start=a-tp,air=air,v=v,v2=v2,up=up,down=down,push=d,give=dl,end=q["t"]+2.2*dl/v2,g=g,beat=q["beat"]))
    return sorted(out,key=lambda x:x["t"])


def vault(t,base,J):
    """跳ぶ区間の腰の高さ。立った高さを 0 とし、踏み込み → 踏み切り → 放物線 → 受け止め → 元の高さ、をなめらかにつなぐ"""
    from ..move.act import quintic
    z = base.copy()
    vb,ab = np.gradient(base,t),np.gradient(np.gradient(base,t),t)
    at = lambda f,x: float(np.interp(x,t,f))
    low = None                                          # 前の着地の底 (時刻, 高さ, 加速度)
    for i,j in enumerate(J):
        b = min(j["up"]-j["push"],at(base,j["start"]))
        c = j["start"]
        if low is not None and c<low[0]+.10:            # 続けて跳ぶ：受け止めた底から、そのまま踏み切る
            c,b = low[0],low[1]
        tp = j["off"]-c
        kick = 1.35*j["v"]/tp
        if low is not None:
            m = (t>=low[0])&(t<c)
            if m.any():
                z[m] = quintic(t[m],low[0],c,low[1],0,low[2],b,0,kick)
        else:
            t0 = max(c-max(.24,1.2*np.sqrt(max(at(base,c-.24)-b,0)/j["g"]*5)),t[0])
            m = (t>=t0)&(t<c)
            z[m] = quintic(t[m],t0,c,at(base,t0),at(vb,t0),at(ab,t0),b,0,kick)
        m = (t>=c)&(t<j["off"])
        z[m] = quintic(t[m],c,j["off"],b,0,kick,j["up"],j["v"],-j["g"])
        m = (t>=j["off"])&(t<j["t"])
        x = t[m]-j["off"]
        z[m] = j["up"]+j["v"]*x-j["g"]*x*x/2
        soft = 1.2*j["v2"]/(j["end"]-j["t"])
        m = (t>=j["t"])&(t<j["end"])
        z[m] = quintic(t[m],j["t"],j["end"],j["down"],-j["v2"],-j["g"],j["down"]-j["give"],0,soft)
        low = j["end"],j["down"]-j["give"],soft
        if i+1<len(J) and J[i+1]["start"]-j["end"]<.42:
            continue
        e = j["end"]+.42
        m = (t>=j["end"])&(t<e)
        z[m] = quintic(t[m],j["end"],e,low[1],0,soft,at(base,e),at(vb,e),at(ab,e))
        low = None
    return z


def flight(t,J):
    m = np.zeros(len(t),bool)
    for j in J:
        m |= (t>=j["off"]-1e-9)&(t<j["t"]-1e-9)
    return m


def footwork(t,dt,sh,sole,ev,st,yaw,tip=None,J=()):
    """足ごとの道筋。tip: {足: 足す傾き 度}（足首が反りすぎる所だけ、かかとを上げて運ぶ）。戻り値 {足: dict(A 足首, yaw, pitch, bend, on)}, 体重 {足: 0〜1}, 押す点, 着く時刻の一覧"""
    F,leg = len(t),sh.leg
    W = steps.stance(sh)
    ball0 = {"L":np.array([0.,W]),"R":np.array([0.,-W])} if st is None else st["ball"]
    yaw0 = dict(L=7.,R=-7.) if st is None else st["yaw"]
    on0 = "both" if st is None else st["on"]
    out,land = {},[]
    # 体重：着いた拍から、反対の足が離れるまでに移す
    beatsw = [(q["t"],q["foot"]) for q in ev if q["weight"]]
    lift = {"L":[],"R":[]}
    for sd in "LR":
        E = [q for q in ev if q["foot"]==sd and q["moved"]]
        others = sorted(q["t"] for q in ev)
        for q in E:
            if q["kind"]=="jump":
                lift[sd].append((next(j["off"] for j in J if j["t"]==q["t"]),q))
                continue
            prev = max([x for x in others if x<q["t"]-1e-6] or [q["t"]-9])
            gap = q["t"]-prev
            sw = float(np.clip((.60+.10*min(abs(q.get("turn",0.))/180,1.))*gap,.11,.36))     # 大きく回る歩は、早めに離れて急がない
            lift[sd].append((q["t"]-sw,q))
        for q in ev:                                    # 片足で回る間、反対の足は次に着くまで浮く
            if q["kind"]=="spin" and q["foot"]!=sd:
                n = min([x["t"] for x in E if x["t"]>q["t"]] or [t[-1]+9])
                if n<t[-1]+8:
                    lift[sd] = [(q["t"]+.16 if x["t"]==n else a,x|dict(spin=q) if x["t"]==n else x) for a,x in lift[sd]]
    w = np.full(F,dict(L=1.,R=0.,both=.5)[on0])          # 左の受け持ち
    # 両足で跳ぶ・しゃがむ時は、まん中へ乗る。その後の1歩目は、上げる前に反対の足へ乗る
    pair = sorted([(j["off"]-.24,j["off"]-.04,None) for j in J]+[(q["t"]-q.get("lead",.4),q["t"]-.05,None) for q in ev if q["kind"] in ("down","up")])
    for a,b,_ in list(pair)+([(t[0]-1.,t[0]-.9,None)] if on0=="both" else []):
        n = min(((x,sd) for sd in "LR" for x,q in lift[sd] if x>b and q["kind"]!="jump"),default=None)
        if n and not any(b<p[0]<n[0] for p in pair):
            pair.append((n[0]-.22,n[0]-.01,"R" if n[1]=="L" else "L"))
    todo = sorted([(a,None,sd) for a,sd in beatsw]+pair,key=lambda x:x[0])
    for a,b,sd in todo:
        if b is not None:
            w = w+({"L":1.,"R":0.,None:.5}[sd]-w)*ss(a,b,t)
            continue
        nxt = [x for x,_ in lift["R" if sd=="L" else "L"] if x>a-1e-6]
        tau = float(np.clip((min(nxt)-a if nxt else .30)*.96,.05,.24))
        goal = 1. if sd=="L" else 0.
        w = w+(goal-w)*ss(a-.012,a+tau,t)
    wt = dict(L=w,R=1-w)
    for sd in "LR":
        sg = 1 if sd=="L" else -1
        B,y,fi,bend,up,on = np.zeros((F,2)),np.zeros(F),np.zeros(F),np.zeros(F),np.zeros(F),np.ones(F,bool)
        E = sorted(lift[sd],key=lambda x:x[1]["t"])
        at,heading,rest,since = np.array(ball0[sd]),yaw0[sd],0.,t[0]-9
        spans = []                                      # 着いている区間 (始まり, 終わり, 場所, 向き, 着いた後の傾き)
        for a,q in E:
            spans.append([since,a,at,heading,rest])
            at,heading,since = q["ball"],q["yaw"],q["t"]
            rest = 0. if q["kind"] in ("step","jump") else -20. if q.get("heel") else 24.
        spans.append([since,t[-1]+9,at,heading,rest])
        ys = []
        for a,b,p,h,r in spans:
            m = (t>=a-1e-9)&(t<b-1e-9)
            # 体が回る分だけ、指の付け根の上で足も回る
            d = yaw+sg*7.-h
            lim = 30.
            over = np.where(d>0,1,-1)*4.*np.logaddexp(0,(np.abs(d)-lim)/4.)
            over = over-np.where(d>0,1,-1)*4.*np.logaddexp(0,-lim/4.)
            B[m],y[m],fi[m] = p,(h+over)[m],r
            ys.append(h+over)
        for i,(a,q) in enumerate(E):                    # 浮いている区間
            b = q["t"]
            m = (t>=a-1e-9)&(t<b-1e-9)
            on[m] = False
            p0,p1 = spans[i][2],spans[i+1][2]
            j = min(np.searchsorted(t,a),F-1)
            k = min(np.searchsorted(t,b),F-1)
            y0,y1 = ys[i][j],ys[i+1][k]
            u = np.clip((t[m]-a)/(b-a),0,1)
            g = ss5(0,1,u)
            path = p0+(p1-p0)*g[:,None]
            y[m] = y0+(y1-y0)*g
            if q["kind"]=="jump":                       # 両足とも空中。体と同じ放物線に、少しのたたみを足す
                j_ = next(j for j in J if j["t"]==q["t"])
                x = u*j_["air"]
                go = ss(0,1,u)
                o = "R" if sd=="L" else "L"
                c0 = (p0+_spot(ev,ball0,o,a-1e-6))/2
                c1 = (p1+next(x["ball"] for x in ev if x["kind"]=="jump" and x["t"]==q["t"] and x["foot"]==o))/2
                r0,r1 = p0-c0,p1-c1
                if abs(q["turn"])>20:                   # 回って跳ぶ時は、両足のまん中のまわりを体と一緒に回る（まっすぐ運ぶと足が交差する）
                    go = (np.interp(t[m],t,yaw)-np.interp(a,t,yaw))/(np.interp(b,t,yaw)-np.interp(a,t,yaw))
                    y[m] = y0+(y1-y0)*go
                turn = np.radians(q["turn"])
                d = (np.arctan2(r1[1],r1[0])-np.arctan2(r0[1],r0[0])-turn+np.pi)%(2*np.pi)-np.pi+turn
                h = np.arctan2(r0[1],r0[0])+d*go
                B[m] = c0+(c1-c0)*ss(0,1,u)[:,None]+(np.linalg.norm(r0)+(np.linalg.norm(r1)-np.linalg.norm(r0))*go)[:,None]*np.stack([np.cos(h),np.sin(h)],1)
                fi[m] = TOE[0]+(TOE[1]-TOE[0])*ss(.35,1,u)
                up[m] = j_["g"]*x*(j_["air"]-x)/2+.07*leg*np.sin(np.pi*u)**2*(1.25 if sd=="R" else .8)
                land.append((b,sd,q))
                continue
            # 支える足に近づきすぎる道は、横へよけて通る
            o = "R" if sd=="L" else "L"
            S = _spot(ev,ball0,o,(a+b)/2)
            v = p1-p0
            n = np.linalg.norm(v)
            if n>1e-6:
                c = np.clip(((S-p0)@v)/n**2,0,1)
                near = p0+v*c-S
                # よける側。左足は体の左、交差する歩は前か後ろ。反対側を通ると、回る時に脚が絡む
                uc = float(np.interp(c,g,u)) if len(u)>1 else .5
                turn = np.radians(np.interp(a+uc*(b-a),t,yaw))
                fw_,lf_ = np.array([np.cos(turn),np.sin(turn)]),np.array([-np.sin(turn),np.cos(turn)])
                go = {"cross":fw_,"behind":-fw_}.get(q.get("to"),lf_*sg)
                if q.get("to") not in ("cross","behind") and (p0-S)@lf_*sg<.45*W:        # 交差から戻る足は、来た側（前か後ろ）を通す
                    go = fw_*(1. if (p0-S)@fw_>0 else -1.)
                a_ = float(near@go)
                need = PASS*sh.half*2
                if abs(float(go@fw_))>.9:                       # 前か後ろを回る時は、足の長さの分だけ離す
                    need = max(need,sh.ball+abs(sh.heel)+.35*sh.ball)
                swing = abs(float(np.interp(b,t,yaw)-np.interp(a,t,yaw)))
                if a_<0 and .02<c<.98 or swing>50 and c<.98:
                    # 支える足のまわりを、よける側を通って円弧で運ぶ
                    r0,r1 = np.linalg.norm(p0-S),np.linalg.norm(p1-S)
                    f0_,f1_,mid = (np.arctan2(x[1],x[0]) for x in (p0-S,p1-S,go))
                    d = (f1_-f0_+np.pi)%(2*np.pi)-np.pi
                    d = min((d,d-np.sign(d or 1.)*2*np.pi),key=lambda x: abs((f0_+x/2-mid+np.pi)%(2*np.pi)-np.pi))
                    r = r0+(r1-r0)*g+(max(need,min(r0,r1)*.8)-(r0+r1)/2)*np.sin(np.pi*g)      # 途中は軸の近くへ寄せる
                    path = S+r[:,None]*np.stack([np.cos(f0_+d*g),np.sin(f0_+d*g)],1)
                elif abs(float(go@fw_))>.9 and q.get("to") not in ("cross","behind"):
                    # 交差から戻る足は先に横へ動かし、支える足のかかと・つま先を越えてから寄せる
                    path = p0+fw_*((v@fw_)*ss5(.18,1,u))[:,None]+lf_*((v@lf_)*ss5(0,.82,u))[:,None]
                elif .02<c<.98 and np.linalg.norm(near)<need:
                    shape = lambda x: np.sin(np.pi*x**.95)**1.2
                    amount = -a_+np.sqrt(max(need**2-(near@near-a_**2),0.))
                    path = path+go[None]*(amount*shape(u)/max(shape(uc),.45))[:,None]
            high = leg*np.clip(.045+.10*n/leg,.05,.10)*(.8 if q["kind"]=="tap" else 1.)
            f1 = rest_of(q)
            f0 = 38. if b-a>.2 else 26.
            fi[m] = f0*(1-ss(0,.8,u))+f1*ss(.35,1,u)
            up[m] = high*np.sin(np.pi*u**.9)**(2-.6*u)     # 上がりは静かに、着く時は拍ではっきり
            if "spin" in q:                             # 回る間は、支えるひざの横へ添える（体と一緒に回る）
                lift_ = ss(0,.22/(b-a),u)*(1-ss(1-.26/(b-a),1,u))
                turn = np.radians(yaw[m])
                fw,lf = np.stack([np.cos(turn),np.sin(turn)],1),np.stack([-np.sin(turn),np.cos(turn)],1)
                hang = S+fw*(.10*leg)+lf*sg*(1.1*sh.limb["LowerLeg"]+sh.half)
                r0 = np.where(u[:,None]<.5,p0,p1)
                path = r0*(1-lift_[:,None])+hang*lift_[:,None]
                up[m] = .31*leg*lift_
                fi[m] = 38*(1-ss(0,.1,u))+52*lift_+f1*ss(.9,1,u)
                y[m] = np.where(u<.5,y0,y1)*(1-lift_)+yaw[m]*lift_
            B[m] = path
            land.append((b,sd,q))
        # 傾き。離れる前にかかとが上がり、着いた後に底が付く。回っている間はかかとを浮かせる
        for i,(a,q) in enumerate(E):
            b = q["t"]
            f0 = TOE[0] if q["kind"]=="jump" else 38. if b-a>.2 else 26.
            lead = min(.16,.8*(a-spans[i][0]))
            m = (t>=a-lead-1e-9)&(t<a-1e-9)
            fi[m] = fi[m]+(f0-fi[m])*ss(a-lead,a,t[m])
            r = spans[i+1][4]
            f1 = rest_of(q)
            m = (t>=b-1e-9)&(t<b+.10-1e-9)
            fi[m] = r+(f1-r)*(1-ss(b,b+.10,t[m]))
        piv = np.where(on,np.abs(np.gradient(y,dt)),0)
        piv = smooth(ss(12,70,_widen(piv,int(.09/dt))),.03/dt)*on
        spin = np.zeros(F)
        for q in ev:
            if q["kind"]=="spin" and q["foot"]==sd:
                e = min([x["t"] for x in ev if x["t"]>q["t"] and x["foot"]!=sd] or [q["t"]+1])
                spin = np.maximum(spin,ss(q["t"]-.02,q["t"]+.22,t)*(1-ss(e-.02,e+.20,t)))
        fi = np.where(on,np.maximum(fi,np.maximum(17.*piv,34.*spin)),fi)
        if tip is not None:
            fi = fi+tip[sd]
        rad = np.radians(fi)
        a_ = np.radians(y)
        fw = np.stack([np.cos(a_),np.sin(a_)],1)
        lf = np.stack([-fw[:,1],fw[:,0]],1)
        A = np.c_[B+twist(fw,rad,sh.toe_z,on)+fw*(sole.x(rad)-sh.ball)[:,None]-lf*sg*sh.out,sole.z(rad)+up]
        spot = B-lf*sg*sh.out*.4-fw*(.38*sh.ball*(1-ss(2,14,fi)))[:,None]
        spot = np.where((fi<-2)[:,None],B-fw*(sh.ball-.7*sh.heel),spot)
        bend = np.where(on,np.maximum(fi,0),np.maximum(fi,0)*.35)
        out[sd] = dict(A=A,yaw=y,pitch=fi,bend=smooth(bend,.012/dt),on=on,spot=spot,spin=spin)
    P = out["L"]["spot"]*wt["L"][:,None]+out["R"]["spot"]*wt["R"][:,None]
    return out,wt,P,sorted(land,key=lambda x:x[0])


def rest_of(q):
    """着く瞬間の足の傾き（つま先が下で正）"""
    if q["kind"]=="tap":
        return -20. if q.get("heel") else 24.
    if q["kind"]=="jump":
        return TOE[1]
    return -9. if q.get("to")=="front" else 13.


def tiptoe(G,foot,dt,old=None,deep=None):
    """浮いている足と着いた直後で、足首が反りすぎる分 → {足: 度}。deep: 深くしゃがむ度合い (F,)。着いた足も、すねが倒れきる前にかかとを上げる"""
    out = {}
    for sd in "LR":
        toe = (np.swapaxes(G["LowerLeg."+sd],1,2)@G["Foot."+sd])[:,:,0]
        up = np.degrees(np.arctan2(toe[:,2],toe[:,0]))+(old[sd] if old else 0.)
        near = _widen((~foot[sd]["on"]).astype(float),int(.08/dt))
        need = np.maximum(up-FLEX,0)*near
        if deep is not None:
            need = np.maximum(need,np.maximum(up-26.,0)*deep)
        out[sd] = smooth(_widen(need,int(.035/dt)),.02/dt)
    return out


def _spot(ev,ball0,sd,when):
    p = np.array(ball0[sd])
    for q in ev:
        if q["foot"]==sd and q["moved"] and q["t"]<=when:
            p = q["ball"]
    return p


def _widen(x,n):
    from scipy.ndimage import maximum_filter1d
    return maximum_filter1d(x,2*n+1) if n>0 else x


def heading(t,dt,face,ev,inertia=None):
    """体の向き（度）。踏みかえは止まらずに通し、spin は縦の軸まわりの勢いが保たれる速さで回す"""
    spins = [q for q in ev if q["kind"]=="spin"]
    done = lambda a: sum(q["turn"] for q in spins if q["t"]<a-1e-6)
    first = min([a for a,_ in face]+[q["t"] for q in ev])
    keys = [(first-.6,None)]
    for a,y in face:
        keys.append((a,y-done(a)))
    if len(keys)==1:
        keys.append((first,0.))
    keys[0] = (first-.6,keys[1][1] if abs(keys[1][1])<1e-9 or len(face)<1 else keys[1][1]-_first_turn(ev,face))
    keys.append((keys[-1][0]+9,keys[-1][1]))
    out = flow(t,keys)
    for q in spins:
        e = min([x["t"] for x in ev if x["t"]>q["t"] and x["foot"]!=q["foot"]] or [q["t"]+1.])
        s = ss(q["t"]-.10,q["t"]+.20,t)*(1-ss(e-.10,e+.14,t))
        w = s/(inertia if inertia is not None else 1.)
        out = out+q["turn"]*np.cumsum(w)/max(w.sum(),1e-9)
    return out


def _first_turn(ev,face):
    """最初の拍で体の向きが変わる振り付けの、変わる前からの差"""
    q = min(ev,key=lambda q:q["t"]) if ev else None
    return q["turn"] if q and q["kind"]!="spin" and abs(q["t"]-face[0][0])<1e-6 else 0.


def arrive(t,keys,first,delay=0.,start=0.):
    """姿勢の鍵 → [(姿勢, 効き (F,))]。効きの合計はいつも1。鍵の時刻に着き終わる"""
    out = [(first,np.ones(len(t)))]
    for i,q in enumerate(keys):
        before = q["t"]-keys[i-1]["t"] if i else 9.
        lead = q["lead"] or min(.46,.80*before)
        # 速さが山の2割へ落ちた時が、見た目に「着いた」時。そこを拍に合わせ、残りは拍の後で静かに止まる
        a,b = q["t"]-lead*(1-start)+delay,q["t"]+.12*lead+delay
        u = ss5(a,b,t)
        out = [(p,w*(1-u)) for p,w in out]+[(q["pose"],u)]
    return [(p,w) for p,w in out if w.max()>1e-6]


def blend(parts,field,n,default):
    """姿勢の値 (F,n)。default: 姿勢が決めていない時の値 (F,n)"""
    x = np.zeros_like(default)
    for p,w in parts:
        v = default if p is None or field not in p else np.asarray(p[field],float)[None]
        x = x+v*w[:,None]
    return x


def arm(rig,T,sd,q,shoulder=(0.,0.)):
    """関節の角度 q (F,6) から、肩・ひじ・手首の回転を組む。角度の決まりは motion_studio/joints と同じ"""
    sg = 1 if sd=="L" else -1
    lift,way,roll,el,pro,wr = np.radians(q).T
    H = lambda n: rig.H[rig.i[f"{n}.{sd}"]]
    d0,d1 = unit(H("Forearm")-H("UpperArm")),unit(H("Hand")-H("Forearm"))
    d = np.stack([np.sin(lift)*np.sin(way),sg*np.sin(lift)*np.cos(way),-np.cos(lift)],1)
    sh = girdle.turn(d,sg,*shoulder)
    U = between(np.broadcast_to(-Z,d.shape),d)@rot(Z,-sg*roll)@between(d0,-Z)
    f0 = unit(H("Hand")-H("Forearm"))
    Fo = U@rot(-sg*Z,el)
    Ha = Fo@rot(f0,sg*pro)@rot(X,-sg*wr)
    return {f"Shoulder.{sd}":T@sh,f"UpperArm.{sd}":T@U,f"Forearm.{sd}":T@Fo,f"Hand.{sd}":T@Ha}


def generate(rig,m,times,fps,scale):
    """{"type": "dance"} の全身 → (G, pel, 足首の目標, 接地, 報告)。くり返しは、頼まれた時刻をおおう周をまとめて解く"""
    sh = of(rig)
    s = Score(m,sh,scale)
    body = Body(rig,scale)
    sole = gait.Sole(sh.ankle,sh.heel,sh.ball,sh.toe_z)
    dt = 1/fps
    a,b = float(times[0]),float(times[-1])
    n0 = int(np.ceil(SETTLE*fps))
    if not s.loop:                                      # 途中から切り出しても同じ解になるよう、いつも最初から最後まで解く
        n0 = max(n0,int(np.ceil((a-min(s.t[0]-1.,0.))*fps))+int(.6*fps))
        n1 = max(int(np.ceil(SETTLE*fps)),int(np.ceil((s.end+.8-b)*fps)))
    else:
        n1 = n0
    t = a+(np.arange(len(times)+n0+n1)-n0)*dt
    F = len(t)
    ev,face,keys,ts,start,_ = spread(s,t[0],t[-1])
    face = [(q["t"],q["body"]-(q["turn"] if q["kind"]=="spin" else 0.)) for q in ev if not (q["kind"]=="jump" and q["foot"]=="R")]     # 跳ぶ時は左右が同時に着く
    ts = np.array(ts)
    H = rig.H[rig.i["Pelvis"]]
    inertia = None
    pel = None
    tip = None
    down = sink(s,t)
    J = leaps(sh,sole,ev,scale,lambda x:sink(s,np.array([x-2.,x]))[-1])
    fly = flight(t,J)
    deep = ss(.22,.32,down)
    for j in J:                                         # 回って跳ぶ向きは、踏み切りと着地の間で変える
        q = next(q for q in ev if q["kind"]=="jump" and q["t"]==j["t"])
        if q["turn"]:
            # 空中では一定の速さで回る（途中の鍵も直線の上に置く）。踏み切りの前に回り始め、着いた後に回り終わる
            face = [(x,y) for x,y in face if x!=q["t"]]
            face += [(j["off"]+j["air"]*u,q["body"]-q["turn"]*(.77-.52*u)) for u in (0.,.33,.67,1.)]+[(q["t"]+.30,q["body"])]
    face.sort(key=lambda x:x[0])
    for turnround in range(3 if deep.any() else 2):
        yaw = heading(t,dt,face,ev,inertia)
        foot,wt,Pz,land = footwork(t,dt,sh,sole,ev,start,yaw,tip,J)
        G,pel,feet,st,extra = whole(rig,body,s,t,dt,ts,keys,foot,wt,Pz,yaw,scale,pel,J,fly,down)
        inertia = smooth(st["I"][:,2,2],.05/dt)
        tip = tiptoe(G,foot,dt,tip if deep.any() else None,deep if deep.any() else None)
    cut = slice(n0,n0+len(times))
    on = {k:v["on"] for k,v in foot.items()}
    info = dict(dance=dict(beats=[round(x,4) for x in s.t],end=round(s.end,4),loop=s.loop,period_s=round(s.L,4),
                           move_m=[round(s.move[0]*scale,4),round(s.move[1]*scale,4)] if s.loop else None,
                           turn_deg=round(s.move[2],1) if s.loop else None),
                reach_short_mm=round(float(extra["short"][cut].max())*scale*1000,2))
    if J:
        info["dance"]["jumps"] = [dict(beat=j["beat"],off_s=round(j["off"],3),land_s=round(j["t"],3),air_s=round(j["air"],3),
                                       rise_m=round(j["v"]**2/(2*j["g"])*scale,3)) for j in J if a<=j["t"]<=b]
    return {k:v[cut] for k,v in G.items()},pel[cut],{k:v[cut] for k,v in feet.items()},{k:v[cut] for k,v in on.items()},info


def whole(rig,body,s,t,dt,ts,keys,foot,wt,Pz,yaw,scale,pel=None,J=(),fly=None,down=None):
    """足が決まった後の全身。重心が押す点と釣り合うまで、腰を置き直す"""
    sh,F = body.sh,len(t)
    leg = sh.leg
    H = rig.H[rig.i["Pelvis"]]
    side = smooth(wt["L"]-wt["R"],.05/dt)               # 左に乗ると +1
    lag_ = lambda x,d: np.interp(t-d,t,x)
    # 拍ごとの沈み。拍の瞬間がいちばん低い
    g = np.interp(t,np.r_[ts[0]-1,ts,ts[-1]+1],np.arange(-1,len(ts)+1.))
    live = ss(ts[0]-.75,ts[0]-.1,t)*(1-ss(s.end+.1,s.end+.7,t)) if not s.loop else np.ones(F)
    rest = np.ones(F)
    for a in (s.hold+s.low if not s.loop else [x+n*s.L for x in s.hold+s.low for n in range(int((t[0]-s.t[0])//s.L)-1,int((t[-1]-s.t[0])//s.L)+2)]):
        rest = rest*(1-.8*ss(a-.25,a-.02,t)*(1-ss(a+.25,a+.45,t)))      # 休みの拍では弾まない
    dip = (.5+.5*np.cos(2*np.pi*g))
    dip = smooth(dip,.018/dt)*rest
    fast = np.clip(np.gradient(g,dt)/2.,.8,2.2)
    amp = .034*leg*s.bounce/np.maximum(fast,1.)**1.2
    crouch = (.020*leg+smooth(amp,.2/dt)*dip)*live
    lift = sum(smooth(v["spin"],.02/dt)*(_raise(sh,v["pitch"])) for v in foot.values())
    fly = np.zeros(F,bool) if fly is None else fly
    down = np.zeros(F) if down is None else down
    stand = H[2]-stand_drop(rig)
    level = -crouch-down*leg+.85*lift
    if J:
        level = vault(t,level,J)
    high = stand+level
    low = np.maximum(smooth(-level,.02/dt)/leg-.05,0)*LEAN      # 腰を下げた分だけ、上体を前へ倒して釣り合いを取る
    leapt = np.zeros(F)
    for j in J:
        leapt = np.maximum(leapt,ss(j["start"]+.3*(j["off"]-j["start"]),j["off"]+.35*j["air"],t)*(1-ss(j["t"]-.10,j["end"]+.16,t)))
    # 腰・胸・頭の揺れ
    k = s.sway*live
    hips0 = np.stack([8.*side*k,-7.5*side*k,2.+3.*dip*live],1)
    c = lambda x: lag_(x,s.delay["chest"])
    chest0 = np.stack([-11.*c(side)*k,6.5*c(side)*k,2.+4.5*c(dip)*live],1)
    e = lambda x: lag_(x,s.delay["head"])
    head0 = np.stack([-2.5*e(side)*k,-4.*e(side)*k,.5+3.*e(dip)*live],1)
    # 休む腕。ひじを軽く曲げ、体重の移りと反対に振れる
    r = lambda x: lag_(x,s.delay["arms"])
    z = s.arms*live
    arms0 = {}
    slow = r(smooth(side,.09/dt))                       # 腕は重いので、細かい踏みかえには付いて行ききらない
    for sd,sg in (("L",1),("R",-1)):
        w = -sg*slow
        arms0[sd] = np.stack([9+(19+9*np.abs(w))*z+34*leapt,20+44*w*z-14*leapt,6-10*z,14+(56+16*w+7*r(dip))*z-18*leapt,2*z,3-4*w*z],1)
    body_ = arrive(t,keys,None,start=.12)
    near = arrive(t,keys,None)
    far = arrive(t,keys,None,start=.22)                 # ひじから先は遅れて動き出し、拍で一緒に着く
    hips = blend(arrive(t,keys,None,delay=-.04),"hips",3,hips0)
    chest = blend(body_,"chest",3,chest0)
    head = blend(arrive(t,keys,None,delay=min(s.delay["head"],.06)),"head",3,head0)
    # 決めの間も、体の弾みは少し残す
    part = 1-sum((w for p,w in near if p is None),np.zeros(F))
    kept = (1-part)[:,None]
    has = lambda k: sum((w for p,w in near if p is not None and k in p),np.zeros(F))[:,None]
    hips,chest,head = hips+.45*has("hips")*hips0,chest+.45*has("chest")*chest0,head+.40*has("head")*head0
    hips[:,2] += .22*low                                # 深くしゃがむ時は、骨盤を起こしておかないと股が曲がりすぎる
    chest[:,2] += low
    head[:,2] += .25*low
    plant = [dict(q,w=ss(q["t"]-q["lead"],q["t"]+.022,t)*(1-ss5(q["off"],q["off"]+q["leave"],t))) for q in around(s,s.floor,t)]
    plant = [q for q in plant if q["w"].max()>0]
    join = pair.holds(rig,s,t,dt,scale)                 # 2人でつなぐ手
    q = {}
    for sd in "LR":
        x,y = blend(near,sd,6,arms0[sd]),blend(far,sd,6,arms0[sd])
        x[:,3:] = y[:,3:]
        x[:,[0,3]] += kept*np.stack([-2.5*r(dip),5.*r(dip)],1)*z[:,None]
        # 手首は腕の振りに引かれて遅れる
        d = smooth(np.gradient(x[:,0],dt),.03/dt)
        x[:,5] = np.clip(x[:,5]+np.clip(d*.035,-14,14),-58,62)
        q[sd] = x
    hands = []
    for p,w in near:
        h = ["relax","relax"] if p is None else p["hand"]
        hands.append(dict(left=h[0],right=h[1],weight=dict(left=w,right=w)))
    W = deg(Z,yaw)
    at = lambda v: W@deg(Z,v[:,0])@deg(X,v[:,1])@deg(Y,v[:,2])
    def trunk(bow,side):
        """胴と腕。bow・side: 床へ手を届かせるために足す、前と横への傾き（度）"""
        e = np.stack([0*bow,side,bow],1)
        b = dict(Pelvis=at(hips+.06*e),UpperChest=at(chest+e))
        b["Spine"],b["Chest"] = slerp(b["Pelvis"],b["UpperChest"],.30),slerp(b["Pelvis"],b["UpperChest"],.68)
        b["Head"] = at(head+.35*e)
        b["Neck"] = slerp(b["UpperChest"],b["Head"],.5)
        for sd in "LR":
            b |= arm(rig,b["UpperChest"],sd,q[sd])
        return b
    bow,side_,low_ = np.zeros(F),np.zeros(F),np.zeros(F)
    base = trunk(bow,side_)
    if plant:
        touchdown(rig,sh,plant,t,foot,yaw,hands)
    pair.open_hands(hands,join,F)
    for sd in "LR":
        f = foot[sd]
        Fy = deg(Z,f["yaw"])
        base[f"Foot.{sd}"] = Fy@deg(Y,f["pitch"])
        base[f"Toes.{sd}"] = Fy@deg(Y,f["pitch"]-f["bend"])
    feet = {sd:foot[sd]["A"] for sd in "LR"}
    on = {sd:foot[sd]["on"] for sd in "LR"}
    hop = flying(t,J)
    sky = None                                          # 腰から重心までの高さ。空中では、重心が放物線に乗るよう腰をずらす
    if pel is None:
        n = np.where(fly,0.,np.maximum(G9+acc(smooth(high,.02/dt) if not J else high,dt)*scale,3.))
        pel = np.c_[np.stack([gait.follow(Pz[:,j]*scale,n,high*scale*1.02,G9,dt) for j in (0,1)],1)/scale-H[:2],high-H[2]]
    pel = pel.copy()
    last = 13 if plant else 7                           # 床へ手をつく時は、上体を倒す量と腰の位置が互いに動くので、回数を増やす
    clear = last-2
    for i in range(last+1):
        if i==clear and clear_arms(rig,G,pel,dt)>0:      # 体へ入る腕を外へ出し、その腕の重さで釣り合いを取り直す
            keep = np.zeros(F,bool)
            for q_ in plant+join:
                keep |= q_["w"]>0
            for n in ("Shoulder","UpperArm","Forearm","Hand"):
                for x in "LR":
                    base[n+"."+x] = np.where(keep[:,None,None],base[n+"."+x],G[n+"."+x])
        pel[:,2] = high-H[2]                            # 下げる量は毎回、今の腰の位置から決め直す
        pel[:,2] -= low_
        if sky is not None:
            pel[:,2] += sky
        G = dict(base)
        if plant and i<clear:
            more = stoop(rig,G,pel,plant,yaw,t)
            if more is not None:
                feet_ = {k:v for k,v in base.items() if k.startswith(("Foot","Toes"))}
                bow,side_,low_ = bow+more[0],side_+more[1],low_+more[2]
                base = trunk(bow,side_)|feet_
                G = dict(base)
        need = legs(rig,G,pel,feet,on=on,dt=dt)
        need = np.where(fly,0.,need)
        if need.max()>1e-4:                    # 脚が届かない所は、前後もなめらかに腰を下げる
            pel[:,2] -= smooth(_widen(need,int(.07/dt))*1.2,.045/dt)
            G = dict(base)
            need = np.where(fly,0.,legs(rig,G,pel,feet,on=on,dt=dt))
        if plant:
            press(rig,G,pel,plant)
        if join:
            press(rig,G,pel,join)
        if i>=2:
            if low.max()>1.:
                open_knees(rig,G,pel,dt)
            part_knees(rig,G,pel,on,dt)                 # 開いたひざの重さも、釣り合いに入れる
        st = body.state(G,pel,dt)
        if J:
            o = st["com"][:,2]/scale-pel[:,2]
            line = o.copy()
            for j in J:                                 # 飛んでいる間の「腰から重心まで」を直線でつないだ物との差を、腰へ足す
                m = (t>=j["off"]-.16)&(t<=j["t"]+.16)
                a,b = (float(np.interp(x,t,o)) for x in (j["off"],j["t"]))
                line[m] = (a+(b-a)*(t[m]-j["off"])/j["air"])
            if i<last-1:
                sky = (line-o)*hop
        if i==last:
            break
        hh = st["com"][:,2]
        if J:
            n = np.where(fly,0.,np.maximum(G9+acc((high+line*hop+o*(1-hop))*scale,dt),1.5))
        else:
            n = np.maximum(G9+smooth(acc(smooth(hh,.02/dt),dt),.01/dt),3.)
        dL = smooth(diff(st["L"],dt),.025/dt)/body.mass
        e = np.where(fly[:,None],0.,np.clip(np.stack([-dL[:,1]/hh,dL[:,0]/hh],1),-5.,5.))
        goal = np.stack([gait.follow(Pz[:,j]*scale,n,hh,G9,dt,e[:,j]) for j in (0,1)],1)
        pel[:,:2] += (goal-st["com"][:,:2])/scale
    if J:                                               # 空中では全身の回転の勢いを保つ。足は、回した体に付いて行く
        G,pel = conserve_spin(body,G,pel,fly,dt)
        for k_ in range(3):                             # 残る勢いのむらを、向きの小さい直しで消す
            G,pel = even_spin(body,G,pel,fly,dt)
            P = rig.fk(G,pel)[1]
            feet = {sd:np.where(fly[:,None],P[rig.i["Foot."+sd]],feet[sd]) for sd in "LR"}
        st = body.state(G,pel,dt)
    fingers(rig,dict(mix=hands),G,np.arange(F),F)
    pair.clasp(rig,G,join)
    pair.thumbs(rig,G,join)
    return G,pel,feet,st,dict(short=need)


def hands(s,t):
    """手の形だけを、素材と同じ書き方で返す [dict(left, right, weight)]。踊りを素材に変えてつなぐ時に使う（halo/ai/made.py）"""
    out = []
    for p,w in arrive(t,spread(s,t[0],t[-1])[2],None):
        h = ("relax","relax") if p is None else p["hand"]
        out.append(dict(left=h[0],right=h[1],weight=dict(left=w,right=w)))
    for q in around(s,s.floor,t):                       # 床につく手は開く
        w = ss(q["t"]-q["lead"],q["t"]+.022,t)*(1-ss5(q["off"],q["off"]+q["leave"],t))
        if w.max()<=0:
            continue
        for h in out:
            for side,sd in (("left","L"),("right","R")):
                if q["side"]==sd:
                    h["weight"][side] = h["weight"][side]*(1-w)
        out.append(dict(left="open",right="open",weight=dict(left=w if q["side"]=="L" else 0*t,right=w if q["side"]=="R" else 0*t)))
    return [dict(h,weight={k:np.round(v,3).tolist() for k,v in h["weight"].items()}) for h in out]


def even_spin(body,G,pel,fly,dt):
    """空中の回転の勢いをそろえる小さい向きの直しを、区間ごとに1回の連立方程式で求める。飛び出し・着地の向きは変えない"""
    st = body.state(G,pel,dt)
    H = body.rig.H[body.rig.i["Pelvis"]]
    R,c = np.tile(np.eye(3),(len(pel),1,1)),st["com"]/body.k
    for a,b in runs(fly):
        n = b-a
        if n<5 or a<1 or b>=len(pel):
            continue
        rows,goal = [],[]
        col = lambda f: slice(3*(f-a),3*(f-a)+3)        # 未知数は、空中の各コマの回転ベクトルと、そろえる先の勢い
        for f in range(a,b):
            A = np.zeros((3,3*n+3))
            if f+1<b:
                A[:,col(f+1)] += st["I"][f]/(2*dt)
            if f-1>=a:
                A[:,col(f-1)] -= st["I"][f]/(2*dt)
            A[:,-3:] = -np.eye(3)
            w = .1 if f in (a,b-1) else 1.
            rows.append(w*A)
            goal.append(-w*st["L"][f])
            S = np.zeros((3,3*n+3))                     # 1コマおきに振れる解を選ばない
            for g,v in ((f-1,1.),(f,-2.),(f+1,1.)):
                if a<=g<b:
                    S[:,col(g)] += v*np.eye(3)/dt*.6
            rows.append(S)
            goal.append(np.zeros(3))
        x = np.linalg.lstsq(np.concatenate(rows),np.concatenate(goal),rcond=None)[0]
        R[a:b] = exp(x[:3*n].reshape(n,3))
    return {k:R@v for k,v in G.items()},c+mv(R,H+pel-c)-H


def flying(t,J):
    """跳ぶ区間とその前後 .16 秒で 1、外で 0 へなめらかに落ちる"""
    w = np.zeros(len(t))
    for j in J:
        w = np.maximum(w,ss(j["off"]-.15,j["off"]-.04,t)*(1-ss(j["t"]+.04,j["t"]+.15,t)))
    return w


def touchdown(rig,sh,plant,t,foot,yaw,hands):
    """床につく手の、指先の場所・手の向き・手首の位置を決める。どれも、その間は動かない"""
    arm_ = np.linalg.norm(rig.H[rig.i["Hand.L"]]-rig.H[rig.i["UpperArm.L"]])
    for q in plant:
        k = min(int(np.searchsorted(t,q["t"])),len(t)-1)
        a = np.radians(yaw[k])
        f,l = np.array([np.cos(a),np.sin(a),0]),np.array([-np.sin(a),np.cos(a),0])
        sg = 1 if q["side"]=="L" else -1
        mid = np.r_[(foot["L"]["spot"][k]+foot["R"]["spot"][k])/2,0.]
        q["tip"] = mid+f*(.30*arm_)+l*sg*((.42 if q["both"] else .30)*arm_)
        q["R"] = _palm(rig,q["side"],f*np.cos(np.radians(REACH_DOWN))-l*sg*.12-Z*np.sin(np.radians(REACH_DOWN)))
        # 開いた手の、手首から一番低い指先まで
        G = {"Hand."+q["side"]:q["R"][None],"Hand."+("R" if sg>0 else "L"):np.eye(3)[None],"Pelvis":np.eye(3)[None]}
        fingers(rig,dict(left="open",right="open"),G,np.arange(1),1)
        D,P = rig.fk(G,np.zeros((1,3)))
        ids = [rig.i[f"{n}3.{q['side']}"] for n in ("Index","Middle","Ring") if f"{n}3.{q['side']}" in rig.i]
        ends = np.array([P[i][0]+D[i][0]@(rig.T[i]-rig.H[i]) for i in ids])-P[rig.i["Hand."+q["side"]]][0]
        e = ends[ends[:,2].argmin()]
        q["wrist"] = q["tip"]-e+Z*(.0014*sh.top/1.5)
        for h in hands:                                 # 指は開いて床へ着ける
            side = "left" if sg>0 else "right"
            h["weight"][side] = h["weight"][side]*(1-q["w"])
        hands.append(dict(left="open",right="open",weight=dict(left=q["w"] if sg>0 else 0*t,right=0*t if sg>0 else q["w"])))


def _palm(rig,sd,d):
    """指先を d へ、手の甲を上へ向ける手の回転"""
    rest = rig.H[rig.i["Middle1."+sd]]-rig.H[rig.i["Hand."+sd]]
    d = unit(d)
    n = unit(Z-d[2]*d)
    return frame(d,n)@frame(rest,Z).T


def stoop(rig,G,pel,plant,yaw,t):
    """手が床へ届くまで足りない分の、上体を倒す角度 (前 (F,), 左を上げる (F,)) と、腰を下げる量 (F,)。足りていれば None"""
    D,P = rig.fk(G,pel)
    bow,side,low = np.zeros(len(t)),np.zeros(len(t)),np.zeros(len(t))
    for q in plant:
        S = P[rig.i["UpperArm."+q["side"]]]
        on = q["w"]>.999
        if not on.any():
            continue
        full = .945*(np.linalg.norm(rig.H[rig.i["Forearm.L"]]-rig.H[rig.i["UpperArm.L"]])+np.linalg.norm(rig.H[rig.i["Hand.L"]]-rig.H[rig.i["Forearm.L"]]))
        v = q["wrist"]-S[on]
        short = float((np.linalg.norm(v,axis=1)-full).max())
        if short<=1e-4:
            continue
        up = float(np.linalg.norm(S[on].mean(0)-P[rig.i["Pelvis"]][on].mean(0)))
        a = np.degrees(min(1.05*short/up,.30))           # 腕の短い体では、倒すだけだと背中が丸まりすぎる。腰も一緒に下げる
        low = np.maximum(low,min(.16*short,.05)*q["w"])
        bow = np.maximum(bow,a*q["w"])
        if not q["both"]:
            side = side+(-.30 if q["side"]=="L" else .30)*a*q["w"]
    return None if not bow.any() else (bow,side,low)


def press(rig,G,pel,plant):
    """手首を決めた場所へ置く。着いている間は位置で解き、運ぶ間は関節の向きで元の腕とつなぐ（位置でつなぐと、頭上から床へ下ろす時に手が肩のすぐ横を通って跳ねる）"""
    from ..move.sword import reach
    for q in plant:
        sd,w = q["side"],q["w"]
        D,P = rig.fk(G,pel)
        U,Fo,Ha = (rig.i[n+"."+sd] for n in ("UpperArm","Forearm","Hand"))
        sg = 1 if sd=="L" else -1
        full = np.linalg.norm(rig.H[Fo]-rig.H[U])+np.linalg.norm(rig.H[Ha]-rig.H[Fo])
        # 体がまだ高い間は届かないので、床の点へ腕を向けるだけにする
        # 最後は上から下ろす。低い所を横へ滑ってくると、拍より前に着いて見える
        v = q["wrist"]+q.get("up",1.)*Z*(.032*of(rig).top*np.maximum(1-w,0)**.6)[:,None]-P[U]
        L = np.linalg.norm(v,axis=1)
        a = .90*full
        soft = np.where(L>a,a+(.99*full-a)*(1-np.exp(-np.maximum(L-a,0)/(.99*full-a))),L)
        W = P[U]+v*((L+(soft-L)*np.clip((1-w)*2.2,0,1))/np.maximum(L,1e-9))[:,None]
        pole = mv(D[rig.i["UpperChest"]],unit(np.array(q.get("pole",(-.50,.80,-.30)))*[1,sg,1]))
        A,B,_,_ = reach(rig,sd,P[U],W,pole)
        m = w>0
        for n,R in (("UpperArm.",A),("Forearm.",B),("Hand.",np.broadcast_to(q["R"],A.shape))):
            G[n+sd] = np.where(m[:,None,None],slerp(G[n+sd],R,w),G[n+sd])


def _near(a,b,c,d,ra,rb,n=17):
    """太さの変わる棒どうしのすき間 (F,)。ra・rb: 両端の太さ"""
    v = np.linspace(0,1,n)
    fat = (ra[0]+(ra[1]-ra[0])*v)[:,None]+(rb[0]+(rb[1]-rb[0])*v)[None]
    u = v[None,:,None]
    p,q = a[:,None]+(b-a)[:,None]*u,c[:,None]+(d-c)[:,None]*u
    return (np.linalg.norm(p[:,:,None]-q[:,None],axis=3)-fat[None]).reshape(len(a),-1).min(1)


def part_knees(rig,G,pel,on,dt):
    """運ぶ脚のすねが支える脚へ入る所だけ、股と足首を結ぶ軸のまわりにひざを開く。足首と足の向きは変えない"""
    D,P = rig.fk(G,pel)
    sh = of(rig)
    calf = sh.limb["LowerLeg"]
    shin,knee,need = (1.05*calf,.60*calf),(1.05*calf,1.05*calf),.45*calf
    g = lambda b,sd: P[rig.i[b+"."+sd]]
    F = len(pel)
    for sd,o in (("L","R"),("R","L")):
        H,K,A = g("UpperLeg",sd),g("LowerLeg",sd),g("Foot",sd)
        axis = unit(A-H)
        x,y = g("LowerLeg",o),g("Foot",o)
        z = x+(g("UpperLeg",o)-x)*.35                    # ひざの少し上まで
        def gap(deg_):
            k = H+mv(exp(axis*np.radians(np.broadcast_to(deg_,(F,)))[:,None]),K-H)
            return np.minimum(_near(k,A,x,y,shin,shin),_near(k,A,z,x,shin,knee))
        d0 = gap(0.)
        free = _widen((~on[sd]).astype(float),int(.12/dt))>0     # 離れる少し前から、着いた少し後まで
        short = (d0<need)&free
        if not short.any():
            continue
        tries = np.arange(5.,KNEE_OUT+1,5.)
        up,down = (np.stack([gap(s*a) for a in tries]) for s in (1.,-1.))
        turn = np.zeros(F)
        edge = np.flatnonzero(np.diff(np.r_[0,short.astype(int),0]))
        for a,b in zip(edge[::2],edge[1::2]):
            m = slice(a,b)
            # 外へ開くのを先に選ぶ。内側の方がはっきり空く時だけ、内へ向ける
            score = lambda q: float(np.minimum(q[:,m].max(0),need).mean())
            out,s = (down,-1.) if sd=="L" else (up,1.)
            other = up if sd=="L" else down
            side,s = (other,-s) if score(other)>score(out)+.10*calf else (out,s)
            # 足りる角度を、刻みの間もなめらかに読む。足りなければ、いちばん空く角度
            grow = np.maximum.accumulate(np.concatenate([d0[None,m],side[:,m]]),0)
            best = np.array([np.interp(min(need,x[-1]),x+np.arange(len(x))*1e-9,np.r_[0.,tries]) for x in grow.T])
            w = np.zeros(F)
            w[m] = best
            turn += s*smooth(_widen(w,int(.05/dt)),.03/dt)
        R = exp(axis*np.radians(np.clip(turn,-KNEE_OUT,KNEE_OUT))[:,None])
        for b in ("UpperLeg","LowerLeg"):
            G[b+"."+sd] = R@G[b+"."+sd]


def open_knees(rig,G,pel,dt):
    """深くしゃがんで足首が横へ寝すぎる所だけ、両ひざを外へ開いて足の向きへそろえる"""
    from ..motion_studio.joints import twist
    D,P = rig.fk(G,pel)
    F = len(pel)
    tries = np.arange(0.,TILT_OUT+1,3.)
    for sd,s in (("L",-1.),("R",1.)):
        axis = unit(P[rig.i["Foot."+sd]]-P[rig.i["UpperLeg."+sd]])
        shin,foot = G["LowerLeg."+sd],G["Foot."+sd]
        tilt = np.stack([np.abs(twist(np.swapaxes(exp(axis*np.radians(s*a))@shin,1,2)@foot,np.array([1.,0,0]))) for a in tries])
        if tilt[0].max()<=TILT:
            continue
        fall = np.maximum.accumulate(np.maximum(tilt[0]-tilt,0.),0)
        need = np.maximum(tilt[0]-TILT,0.)
        turn = np.array([np.interp(min(n,x[-1]),x+np.arange(len(x))*1e-9,tries) for n,x in zip(need,fall.T)])
        turn = s*smooth(_widen(turn,int(.06/dt)),.04/dt)
        R = exp(axis*np.radians(turn)[:,None])
        for b in ("UpperLeg","LowerLeg"):
            G[b+"."+sd] = R@G[b+"."+sd]


def fold_thumb(rig,G,hands):
    """こぶしの親指を、曲げた人さし指・中指の上へ渡す（剣を握る手。battle/body.py が使う）"""
    frame = lambda d,n: np.stack([unit(d),unit(np.cross(n,d)),unit(np.cross(d,np.cross(n,d)))],1)
    for sd,side in (("L","left"),("R","right")):
        if f"Thumb1.{sd}" not in G or not any(h[side]=="fist" for h in hands):
            continue
        k = sum(h["weight"][side]*np.ones(len(G["Pelvis"])) for h in hands if h[side]=="fist")
        flip = np.array([1.,1. if sd=="L" else -1.,1.])
        for j,(d,n) in enumerate(FIST_THUMB,1):
            i = rig.i[f"Thumb{j}.{sd}"]
            rest = (rig.H[rig.i[f"Thumb{j+1}.{sd}"]] if j<3 else rig.T[i])-rig.H[i]
            R = frame(np.array(d)*flip,np.array(n)*flip)@frame(rest,np.array(NAIL)*flip).T
            G[f"Thumb{j}.{sd}"] = slerp(G[f"Thumb{j}.{sd}"],G["Hand."+sd]@R,k)


def _raise(sh,pitch):
    """かかとを上げた分、腰が上がる高さ"""
    p = np.radians(np.maximum(pitch,0))
    return sh.ball*np.sin(p)*.9
