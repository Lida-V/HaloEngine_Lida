# Copyright (c) 2026 Lida
"""MP24。検査で故障と出た関節と支持を、体の中心に近い原因から順に直す。

直し方は小さい物から試し、1つごとに checks の同じ検査をかける。ほかの所が悪くなる案、守るコマを変える案、
握り・接地・骨の長さを守れない案は元へ戻し、理由と部位・コマを残す。元の Plan は変えない。

ここで直さない物（呼び分け）：支持足の8mm以内の高さは settle（MP17）、面は patch（MP22）、力と体の支えは creature --mend（MP08）。
"""
import numpy as np
from ..core.coords import m_to_mm,mm_to_m
from ..move import audit
from ..move.tools import deg,exp,knee_angles,knee_keys,log,mv,smooth,ss,Z
from . import checks,contact,ground,joints
from .checks import BAD,NONE
from .joints import label
from .limbs import arm,clone,family,fill,fill_path,hinge_axis,leg,shift,turn

DEPTH = {n:i for i,n in enumerate(["Pelvis","Spine","Chest","UpperChest","Shoulder","UpperLeg","UpperArm","Neck","Head","LowerLeg","Forearm","Foot","Hand"])}
KIND = {"length":0,"jump":1,"spin":1,"pop":1,"fast":1,"reverse":2,"slide":3,"drift":3,"reach":4,"grip":4,"float":5,"sink":5,"range":6}
PULSE_S = .4            # この時間の中で入って戻る段差は、ひとかたまりの外れとみなす【仮】
KEEP_S,KEEP_DEG = .25,20.      # 範囲の直しで、離れた正常なコマに許す変化【仮】
DROP_MM = 25.           # 足を届かせるために腰を下げてよい量【仮】
ROUNDS = 40


class Work:
    """1人・1本の動き。直しの間に変わらない物を持つ。"""
    def __init__(s,stage,p,protect):
        s.s,s.rig,s.k = stage,stage.rig,stage.scale
        s.fps,s.F = p.fps,p.F
        s.cuts = checks.cuts(p)
        s.touch = checks.touching(p)
        s.protect = np.zeros(p.F,bool)
        s.protect[list(protect)] = True
        s.props = [k for k,v in enumerate(getattr(p,"props",None) or []) if v is not None]
        s.prop_side = None
        s.grip = None
        if getattr(stage,"tool",None) is not None and "grasp" in p.report:
            g = p.report["grasp"]
            e = g["events"]
            s.grip = dict(side=g["side"],e=e)

    def cut(s,f):
        return next((k,a,n) for k,a,n in s.cuts if a<=f<a+n)

    def rows(s,p):
        out = []
        for k,a,n in s.cuts:
            out += [dict(frame=f,shot=k,foot_contact="".join(sd for sd in "LR" if s.touch[sd][f])) for f in range(a,a+n)]
        return out

    def held(s,frames,sd):
        """その手が、握っている間のコマ"""
        frames = np.asarray(frames)
        if s.grip is None or s.grip["side"]!=sd:
            return np.zeros(len(frames),bool)
        return (frames>=s.grip["e"]["握る"]) & (frames<=s.grip["e"]["置く"])

    def judge(s,p):
        """直しの案ごとに呼ぶ検査。面だけは最後にまとめて見る。"""
        found = checks.skeleton(s.s,p)
        foot,track = checks.feet(s.s,p,s.rows(p))
        found |= foot
        found["体の支え"] = checks.balance(s.s,p)
        found["手の到達"] = checks.reach(s.s,p)
        return found,track

    def blend(s,a,b,wide):
        """a〜b は1、その外は wide コマでなめらかに0。カットの外へは出ない。"""
        _,lo,n = s.cut(a)
        t = np.arange(s.F)
        g = np.where(t<a,ss(a-wide-1,a,t),np.where(t>b,1-ss(b,b+wide+1,t),1.))
        g[:lo] = 0
        g[lo+n:] = 0
        return g


class Refuse(Exception):
    """その案を作れない理由"""


def local(rig,p,bone,f):
    parent = rig.p[rig.i[bone]]
    return p.D[parent,f].swapaxes(-1,-2)@p.D[rig.i[bone],f]


def set_local(rig,p,bone,frames,q):
    """親に対する回転を q へ。先の骨は一緒に動く。"""
    i = rig.i[bone]
    now = p.D[i,frames]
    turn(rig,p,bone,frames,p.D[rig.p[i],frames]@q@now.swapaxes(-1,-2))


def bridge(w,p,bone,a,b):
    """a〜b コマの、親に対する回転を前後のコマから補間する。骨盤は世界の向きと位置を補間する。"""
    k,lo,n = w.cut(a)
    if a-1<lo or b+1>=lo+n:
        raise Refuse("カットの端なので、前後のコマから補間できない")
    q = clone(p)
    f = np.arange(a,b+1)
    end = lo+n-1
    if bone=="Pelvis":
        i = w.rig.i[bone]
        turn(w.rig,q,bone,f,fill(p.D[i],a,b,lo,end)@p.D[i,f].swapaxes(-1,-2))
        shift(w.rig,q,bone,f,fill_path(p.P[i],a,b,lo,end)-p.P[i,f])
    else:
        set_local(w.rig,q,bone,f,fill(local(w.rig,p,bone,np.arange(p.F)),a,b,lo,end))
    return q,f


def restore_ends(w,p,q,f,bone):
    """幹・脚・腕を直したコマで、着いている足と握っている手を、前後のコマから決めた場所へ戻す。"""
    base,_,sd = bone.partition(".")
    a,b = int(f[0]),int(f[-1])
    _,lo,n = w.cut(a)
    before,after = max(a-1,lo),min(b+1,lo+n-1)
    t = ((f-before)/max(after-before,1))[:,None]
    rig = w.rig
    legs = [x for x in "LR" if (not sd or sd==x) and base in ("Pelvis","UpperLeg","LowerLeg","Foot")]
    for x in legs:
        on = w.touch[x]
        i = rig.i["Foot."+x]
        # 同じ接地の中なら、足は前後のコマの間に留まる
        if on[before:after+1].all():
            goal = p.P[i,before]*(1-t)+p.P[i,after]*t
            R = p.D[i,before]@exp(t*log(p.D[i,before].T@p.D[i,after]))
            turn(rig,q,"Foot."+x,f,R@q.D[i,f].swapaxes(-1,-2))
            short = leg(rig,q,x,f,goal)
            if m_to_mm(short.max()*w.k)>.5:
                q = lower(w,q,q,f,{x:goal})
                leg(rig,q,x,f,goal)
    if w.grip is not None:
        x = w.grip["side"]
        arms = base in ("Pelvis","Spine","Chest","UpperChest") or sd==x and base in ("Shoulder","UpperArm","Forearm","Hand")
        hold = w.held(f,x)
        if arms and hold.any():
            hold_hand(w,p,q,f[hold],x)
    return q


def tool_center(w,p):
    from ..move.cup_contact import grip_data
    return grip_data(w.s,p,w.s.instruction)[4]


def hold_hand(w,p,q,f,sd):
    """握っているコマの手を、直す区間のすぐ外の握り方（物から見た手の位置と向き）へ戻す。"""
    e = w.grip["e"]
    i = w.rig.i["Hand."+sd]
    center = tool_center(w,p)
    a,b = int(f[0]),int(f[-1])
    ok = [x for x in (a-1,b+1) if e["握る"]<=x<=e["置く"]]
    if not ok:
        raise Refuse("握りの全部のコマが直す区間に入り、元の握り方が分からない")
    ref = ok[0]
    # 物は直立したまま運ぶので、物から見た手の位置と向きは世界の軸で一定
    goal = center[f]+(p.P[i,ref]-center[ref])
    turn(w.rig,q,"Hand."+sd,f,p.D[i,ref]@q.D[i,f].swapaxes(-1,-2))
    short = arm(w.rig,q,sd,f,goal)
    if m_to_mm(short.max()*w.k)>.5:
        raise Refuse(f"手首.{sd} が握りの位置へ届かない（{m_to_mm(short.max()*w.k):.1f}mm）")


def pulse(w,found,e):
    """同じ骨で、入る段差と戻る段差が近くにあれば、その間を1つの外れとして返す。"""
    near = [q for q in found["急な動き"]["events"] if q["bone"]==e["bone"] and q["kind"] in ("pop","fast")]
    wide = int(round(PULSE_S*w.fps))
    after = [q["first"] for q in near if 0<q["first"]-e["first"]<=wide]
    return (e["first"],after[-1]-1) if after else None


def fix_length(w,p,e,found,track):
    q = clone(p)
    f = np.arange(e["first"],e["last"]+1)
    i = w.rig.i[e["bone"]]
    k = w.rig.p[i]
    shift(w.rig,q,e["bone"],f,p.P[k,f]+mv(p.D[k,f],w.rig.H[i]-w.rig.H[k])-p.P[i,f])
    yield "骨の長さを元へ戻す",restore_ends(w,p,q,f,e["bone"]),f


def fix_jump(w,p,e,found,track):
    span = (e["first"],e["last"])
    if e["kind"] in ("pop","fast"):
        span = pulse(w,found,e) or span
    a,b = span
    q,f = bridge(w,p,e["bone"],a,b)
    yield "前後のコマから補間",restore_ends(w,p,q,f,e["bone"]),f
    # 戻らない段差は、前後へ広げてなだらかにつなぐ
    for wide in (2,3,4):
        try:
            q,f = bridge(w,p,e["bone"],a-wide,b+wide)
            yield f"前後{wide}コマへ広げて補間",restore_ends(w,p,q,f,e["bone"]),f
        except Refuse:
            return


def fix_reverse(w,p,e,found,track):
    a,b = e["first"],e["last"]
    if b-a+1<=PULSE_S*w.fps:
        for grow in (0,1,2):
            try:
                q,f = bridge(w,p,e["bone"],a-grow,b+grow)
                yield "前後のコマから補間",restore_ends(w,p,q,f,e["bone"]),f
            except Refuse:
                break
    # 長く続く逆曲げは、曲がる軸のまわりに、わずかに曲がった形まで戻す
    base,_,sd = e["bone"].partition(".")
    upper = "UpperLeg" if base=="LowerLeg" else "UpperArm"
    now = knee_angles(w.rig,p.D)[sd] if base=="LowerLeg" else joints.elbow(w.rig,p.D,sd)[0]
    _,lo,n = w.cut(a)
    want = np.zeros(p.F)
    want[lo:lo+n] = np.maximum(2.-now[lo:lo+n],0)
    from scipy.ndimage import maximum_filter1d
    gain = np.maximum(smooth(maximum_filter1d(want,5),1.5),want)*(want>0) + smooth(maximum_filter1d(want,5),1.5)*(want<=0)
    f = np.flatnonzero(gain>1e-3)
    axis = hinge_axis(w.rig,p.D[:,f],upper,sd)
    q = clone(p)
    turn(w.rig,q,e["bone"],f,np.stack([deg(x,v) for x,v in zip(axis,gain[f])]))
    yield "曲がる向きへ戻す",q,f


def lower(w,p,q,frames,targets):
    """足が届くまで腰を下げ、両足と握った手を元の場所へ置き直す。"""
    rig = w.rig
    drop = np.zeros(p.F)
    for sd,goal in targets.items():
        u = rig.i["UpperLeg."+sd]
        L = sum(np.linalg.norm(rig.H[rig.i[b+"."+sd]]-rig.H[rig.i[a+"."+sd]]) for a,b in (("UpperLeg","LowerLeg"),("LowerLeg","Foot")))*.9995
        v = goal-p.P[u,frames]
        flat = (v[:,:2]**2).sum(1)
        if (flat>=L*L).any():
            raise Refuse(f"足首.{sd} が脚の長さより遠い")
        drop[frames] = np.maximum(drop[frames],-v[:,2]-np.sqrt(L*L-flat))
    if drop.max()<=0:
        return q
    if m_to_mm(drop.max()*w.k)>DROP_MM:
        raise Refuse(f"足を届かせるには腰を {m_to_mm(drop.max()*w.k):.0f}mm 下げる必要がある（上限 {DROP_MM:g}mm）")
    from scipy.ndimage import maximum_filter1d
    _,lo,n = w.cut(int(frames[0]))
    part = drop[lo:lo+n]
    part = np.maximum(smooth(maximum_filter1d(part,5),2.),part)
    drop[lo:lo+n] = part
    f = np.flatnonzero(drop>1e-6)
    keep = {sd:q.P[rig.i["Foot."+sd],f].copy() for sd in "LR"}
    hand = None
    if w.grip is not None and w.held(f,w.grip["side"]).any():
        hand = q.P[rig.i["Hand."+w.grip["side"]],f].copy()
    shift(rig,q,"Pelvis",f,-drop[f,None]*Z)
    for sd,goal in keep.items():
        leg(rig,q,sd,f,goal)
    if hand is not None:
        h = w.held(f,w.grip["side"])
        arm(rig,q,w.grip["side"],f[h],hand[h])
    return q


def fix_slide(w,p,e,found,track):
    """着いている間に流れた分を戻す。着く・離れるときの足の転がりは残す。"""
    sd = e["bone"][-1]
    a,b = e["span"]
    on,move,deck = track[sd]
    if any(deck[f] is not None for f in range(a,b+1)):
        raise Refuse("動く足場の上の足は対象外")
    _,lo,n = w.cut(a)
    edge = max(1,int(round(ground.EDGE_S*w.fps)))
    first = a+(edge+1 if a>lo else 1)
    last = b-(edge if b<lo+n-1 else 0)
    v = np.zeros((p.F,3))
    v[first:last+1] = np.nan_to_num(move[first:last+1])*[1,1,0]
    # 世界の動き → 骨格の軸
    v = np.einsum("fji,fj->fi",p.root[:,:3,:3],v)/w.k**2
    path = np.cumsum(v,axis=0)
    total = path[b].copy()
    away = np.zeros((p.F,3))
    away[a:b+1] = path[a:b+1]
    if m_to_mm(np.linalg.norm(total)*w.k)>2.:
        # 行ったきりなら、半分ずつ前後の遊脚へ逃がす
        away[a:b+1] -= total/2
        for f0,step,value in ((a-1,-1,-total/2),(b+1,1,total/2)):
            f = f0
            free = []
            while lo<=f<lo+n and not on[f]:
                free.append(f)
                f += step
            for j,f in enumerate(free):
                away[f] = value*(1-ss(0,len(free)+1,j+1))
    f = np.flatnonzero(np.linalg.norm(away,axis=1)>mm_to_m(.02)/w.k)
    if not len(f):
        raise Refuse("戻す量がない")
    q = clone(p)
    goal = p.P[w.rig.i["Foot."+sd],f]-away[f]
    short = leg(w.rig,q,sd,f,goal)
    if m_to_mm(short.max()*w.k)>.3:
        q = lower(w,p,clone(p),f,{sd:goal})
        leg(w.rig,q,sd,f,goal)
        f = np.flatnonzero((q.D!=p.D).any((0,2,3))|(q.P!=p.P).any((0,2)))
    yield "着いた足を留める",q,f


def fix_height(w,p,e,found,track):
    """8mmを超える浮き・沈み。小さい物は settle（MP17）へ任せる。"""
    sd = e["bone"][-1]
    if e["grade"]!=BAD:
        return
    trace = contact.trace(w.s,p,w.rows(p))
    f = np.array([x for x in range(e["first"],e["last"]+1) if sd in trace[x] and abs(trace[x][sd]["gap_mm"])>contact.LIMIT_MM])
    lift = np.zeros(p.F)
    lift[f] = [trace[x][sd]["gap_mm"] for x in f]
    _,lo,n = w.cut(int(f[0]))
    wide = max(2,int(round(.12*w.fps)))
    for start,step in ((int(f[0]),-1),(int(f[-1]),1)):
        for j in range(1,wide+1):
            x = start+step*j
            if not lo<=x<lo+n or w.touch[sd][x]:
                break
            lift[x] = lift[start]*(1-ss(0,wide+1,j))
    f = np.flatnonzero(lift)
    gap = mm_to_m(lift[f])/w.k
    goal = p.P[w.rig.i["Foot."+sd],f]-gap[:,None]*Z
    q = clone(p)
    short = leg(w.rig,q,sd,f,goal)
    if m_to_mm(short.max()*w.k)>.3:
        q = lower(w,p,clone(p),f,{sd:goal})
        leg(w.rig,q,sd,f,goal)
        f = np.flatnonzero((q.D!=p.D).any((0,2,3))|(q.P!=p.P).any((0,2)))
    yield "靴底を床へ合わせる",q,f


def fix_reach(w,p,e,found,track):
    q = clone(p)
    f = np.arange(e["first"],e["last"]+1)
    hold_hand(w,p,q,f,w.grip["side"])
    yield "手を握りの位置へ戻す",q,f


def around(w,p,sd,angle):
    """丸い物を、同じ握り方のまま軸のまわりに angle 度ずらして持つ。近づく・離れる間になじませる。"""
    e = w.grip["e"]
    q = clone(p)
    t = np.arange(p.F)
    gain = ss(e["手を伸ばす"],e["触れる"],t)*(1-ss(e["離す"],e["手を戻す"],t))
    f = np.flatnonzero(gain>1e-6)
    c = tool_center(w,p)[f]
    R = np.stack([deg(Z,angle*g) for g in gain[f]])
    i = w.rig.i["Hand."+sd]
    goal = c+mv(R,p.P[i,f]-c)
    turn(w.rig,q,"Hand."+sd,f,R)
    short = arm(w.rig,q,sd,f,goal)
    if m_to_mm(short.max()*w.k)>.5:
        raise Refuse(f"握りを {angle:g}度 ずらすと手が届かない")
    return q,f


def unwrap(v):
    """180度の前後で向きが裏返らないよう、回転ベクトルを時間方向につなげる。"""
    out = v.copy()
    for f in range(1,len(v)):
        size = np.linalg.norm(v[f])
        if size>1e-6:
            other = v[f]*(1-2*np.pi/size)
            if np.linalg.norm(other-out[f-1])<np.linalg.norm(v[f]-out[f-1]):
                out[f] = other
    return out


def ease_range(w,p,bone,names,sd,lo,n):
    """手首・足首を、範囲に入るまで休止の向きへ戻す。必要な割合をコマごとに求め、時間方向になめらかにした案を狭い幅から返す。"""
    from scipy.ndimage import minimum_filter1d
    f = np.arange(lo,lo+n)
    v = unwrap(log(local(w.rig,p,bone,f)))
    pitch = checks.of(w.rig).pitch
    def pose(gain):
        q = clone(p)
        set_local(w.rig,q,bone,f,exp(v*gain[:,None]))
        A = joints.angles(w.rig,q.D[:,f],pitch)
        bad = np.zeros(n,bool)
        for name in names:
            a,b = joints.limits(name,None,w.touch[sd][f])
            bad |= (A[name+"."+sd]>b) | (A[name+"."+sd]<a)
        return bad,q
    if pose(np.zeros(n))[0].any():
        raise Refuse("休止の向きへ戻しても範囲に入らない")
    ok = ~pose(np.ones(n))[0]
    low,high = np.zeros(n),np.ones(n)
    for _ in range(8):
        mid = (low+high)/2
        bad,_ = pose(mid)
        high = np.where(bad,mid,high)
        low = np.where(bad,low,mid)
    need = np.where(ok,1.,low)
    # 範囲に入っていて、外れたコマからも離れている所。演技の向きなので、大きくは変えない
    from scipy.ndimage import binary_dilation
    far = ~binary_dilation(~ok,iterations=max(1,int(round(KEEP_S*w.fps))))
    size = np.degrees(np.linalg.norm(v,axis=1))
    skipped = False
    def option(how,gain):
        d = size*(1-gain)%360
        moved = np.minimum(d,360-d)[far].max(initial=0.)
        return None if moved>KEEP_DEG else (how,pose(gain)[1],f[gain<1-1e-6])
    for sec in (.12,.3,.7,None):
        if sec is None:
            how,gain = "カット全体で同じ割合にゆるめる",np.full(n,need.min())
        else:
            wide = max(3,int(round(sec*w.fps))|1)
            how,gain = f"範囲に入る角度までゆるめる（前後{wide//2}コマ）",np.minimum(smooth(minimum_filter1d(need,wide),wide/3),need)
        row = option(how,gain)
        if row is None:
            skipped = True
        else:
            yield row
    if skipped:
        raise Refuse(f"ゆるめると、範囲に入っているコマの向きまで {KEEP_DEG:g}度を超えて変わる")


def fix_range(w,p,e,found,track):
    base,_,sd = e["bone"].partition(".")
    if e["grade"]!=BAD:
        return
    a,b = e["first"],e["last"]
    if base=="Hand" and w.grip is not None and w.grip["side"]==sd:
        # 故障が消えて、はみ出しも7割以下になる、いちばん小さい角度から試す
        def left(q):
            over = [(x["grade"]==BAD,x["over"]) for x in checks.skeleton(w.s,q)["可動範囲"]["events"] if x["bone"]==e["bone"]]
            return max(over,default=(False,0.))
        rows = []
        for angle in sorted((x for x in range(-60,61,10) if x),key=abs):
            try:
                q,f = around(w,p,sd,angle)
            except Refuse:
                continue
            bad,over = left(q)
            rows.append((bad or over>.7*e["over"],over if bad else 0.,abs(angle),angle,q,f))
        if not rows:
            raise Refuse("持ち方をずらせる向きがない")
        for *_,angle,q,f in sorted(rows,key=lambda r:r[:4])[:4]:
            yield f"丸い物の持ち方を {angle:+g}度 ずらす",q,f
        return
    if base not in ("Hand","Foot"):
        raise Refuse(f"{label(e['bone'])} の範囲外は、姿勢全体の作りなので自動では直さない")
    if base=="Foot" and w.touch[sd][a:b+1].any():
        raise Refuse("着いている足の向きは床で決まる。腰と足の置き場所から見直す")
    _,lo,n = w.cut(a)
    names = ["前腕.ひねり","手首.手のひら側","手首.親指側"] if base=="Hand" else ["足首.つま先下げ","足首.傾き"]
    if b-a+1<=.5*w.fps:     # 短い区間の裏返りは、前後の正常な向きを近い側の回り方でつなぐ
        for wide in dict.fromkeys(int(round(x*w.fps)) for x in (0,.04,.08,.125,.21,.33)):
            try:
                q,f = bridge(w,p,e["bone"],a-wide,b+wide)
            except Refuse:
                break
            yield "前後の正常なコマをつなぐ"+(f"（前後{wide}コマへ広げる）" if wide else ""),q,f
    yield from ease_range(w,p,e["bone"],names,sd,lo,n)


FIX = dict(length=fix_length,jump=fix_jump,spin=fix_jump,pop=fix_jump,fast=fix_jump,reverse=fix_reverse,slide=fix_slide,drift=fix_slide,
           reach=fix_reach,grip=fix_reach,float=fix_height,sink=fix_height,range=fix_range)


def queue(found):
    """原因に近い順。骨の長さ → 急な動き → 逆曲げ → 足 → 手 → 範囲。同じ種類では体の中心から。"""
    rows = [(KIND[e["kind"]],DEPTH.get(e["bone"].partition(".")[0],99),e["first"],name,e)
            for name,v in found.items() for e in v["events"] if e["grade"]==BAD and e["kind"] in FIX]
    return sorted(rows,key=lambda r:r[:3])


def name_of(name,e):
    return dict(check=name,kind=e["kind"],bone=e["bone"],joint=e.get("joint",label(e["bone"])),first=e["first"],last=e["last"],frame=e["frame"],text=e["text"])


def blocker(w,blocked,e):
    """直せなかった故障のうち、この部位より体の中心側にあって、コマが重なる物。末端だけを直すと原因が隠れる。"""
    for b in blocked:
        if "cause" not in b and b["bone"]!=e["bone"] and b["first"]<=e["last"]+1 and e["first"]<=b["last"]+1:
            if w.rig.i[e["bone"]] in family(w.rig,b["bone"]):
                return b
    return None


def still_there(found,name,e):
    return [q for q in found[name]["events"] if q["bone"]==e["bone"] and q["kind"]==e["kind"] and q["first"]<=e["last"]+1 and q["last"]>=e["first"]-1
            and q.get("joint")==e.get("joint")]


def weight(found):
    """残った故障の数。原因を直すと、つられて出ていた物も減る。"""
    return sum(e["grade"]==BAD for v in found.values() for e in v["events"])


def changed(p,q):
    return np.flatnonzero((q.D!=p.D).any((0,2,3))|(q.P!=p.P).any((0,2)))


def broken(w,plan,frames,parts):
    """{(部品, コマ): つぶれ・伸びの面の数}"""
    driven = {k:np.broadcast_to(np.ravel(a),(plan.F,)) for k,a in w.s.base.drive(plan.D).items()}
    out = {}
    for f in frames:
        M,keys = audit.frame_data(w.s,plan,plan.shots[w.cut(f)[0]],f,driven)
        for sf in parts:
            _,area,length = sf.measure(sf.vertices(M,keys))
            n = int((area<.1).sum()+(length>2.5).sum())
            if n:
                out[sf.part.name,int(f)] = n
    return out


def surface(w,p,q):
    """変えたコマだけ、全部の面を前後で比べる。戻り値 (前後の面の数, 新しく大きく壊れた部品)"""
    f = changed(p,q)
    parts = [x for x in (audit.Surface(v,w.rig,w.k) for v in w.s.base.parts.values() if len(v.T)) if len(x.tri)]
    old,new = broken(w,p,f,parts),broken(w,q,f,parts)
    bad = [dict(part=k[0],frame=k[1],before=old.get(k,0),after=n) for k,n in new.items() if n>max(checks.FACES,1.5*old.get(k,0))]
    return dict(before=sum(old.values()),after=sum(new.values())),sorted(bad,key=lambda r:-r["after"])


SNAP_MM = 18.           # 24コマ/秒で、前後のコマの中点から外れてよい新しい量【仮。正常な走り・跳びで出る量より小さい】


def snaps(w,p,q):
    """直したことで、ひざ・足・ひじ・手の道筋に新しい折れができていないか。"""
    limit = SNAP_MM*(24/w.fps)**2
    out = []
    for name in [b+"."+sd for sd in "LR" for b in ("LowerLeg","Foot","Forearm","Hand")]:
        i = w.rig.i[name]
        for _,a,n in w.cuts:
            if n<3:
                continue
            old,new = (m_to_mm(np.linalg.norm(np.diff(x.P[i,a:a+n],n=2,axis=0),axis=1)/2*w.k) for x in (p,q))
            from scipy.ndimage import maximum_filter1d
            bad = new>np.maximum(limit,1.4*maximum_filter1d(old,5))
            if bad.any():
                j = int(np.where(bad,new-old,0).argmax())
                out.append(dict(check="急な動き",text=f"{label(name)} の道筋が {a+j+1}コマで {new[j]:.0f}mm 折れる（前は {old[j]:.0f}mm）"))
    return out


def reason_of(worse):
    q = worse[0]
    text = "・".join(dict.fromkeys(x.get("text","") for x in worse[:3]))
    return f"{q['check']}が悪くなる　{text}"


def apply(s,p,protect=()):
    """戻り値 (直した Plan または元の Plan, 記録)。"""
    lost = joints.missing(s.rig)
    info = dict(applied=False,steps=[],blocked=[],rules=dict(守るコマ=sorted(set(protect)),腰を下げる上限mm=DROP_MM))
    if lost:
        info.update(state=NONE,reason="必要な骨がない　"+"・".join(lost))
        return p,info
    w = Work(s,p,protect)
    now,(state,track) = p,w.judge(p)
    info["before"] = {k:v["state"] for k,v in state.items()}
    tried,past,total = set(),[],None
    for _ in range(ROUNDS):
        job = next(((n,e) for *_,n,e in queue(state) if (n,e["kind"],e["bone"],e.get("joint"),e["first"],e["last"]) not in tried),None)
        if job is None:
            if not past:
                break
            # 骨の直しが終わったら面を見る。大きく壊した直しだけを取り消して、残りを続ける
            total,bad = surface(w,p,now)
            if not bad:
                break
            b = bad[0]
            part = [audit.Surface(s.base.parts[b["part"]],w.rig,w.k)]
            k = next(i for i,(_,_,_,made,_) in enumerate(past) if broken(w,made,[b["frame"]],part).get((b["part"],b["frame"]),0)>max(checks.FACES,1.5*b["before"]))
            undone = info["steps"][k]
            info["blocked"].append({**{x:undone[x] for x in ("check","kind","bone","joint","first","last","frame","text")},
                "reasons":[f"{undone['how']}：面が大きく壊れる　{b['part']} {b['frame']}コマ {b['before']}→{b['after']}面"]})
            now,state,track,_,tried = past[k]
            past,info["steps"],total = past[:k],info["steps"][:k],None
            continue
        name,e = job
        tried.add((name,e["kind"],e["bone"],e.get("joint"),e["first"],e["last"]))
        row = name_of(name,e)
        shot = w.cut(e["frame"])[0]
        reasons = []
        done = False
        root = blocker(w,info["blocked"],e)
        if root:
            info["blocked"].append(dict(row,reasons=[f"先に直す {root['joint']}（{root['first']}〜{root['last']}コマ）が直っていない"],cause=root["bone"]))
            continue
        try:
            if p.shots[shot].get("foreshorten"):
                raise Refuse("遠近の誇張を加えたカット")
            if shot in w.props and e["bone"].partition(".")[0] in ("Spine","Chest","UpperChest","Shoulder","UpperArm","Forearm","Hand"):
                raise Refuse("武器などを持つカットの腕と胴は、持ち物から解き直す必要がある")
            for how,q,frames in FIX[e["kind"]](w,now,e,state,track):
                touched = changed(now,q)
                hit = touched[w.protect[touched]]
                if len(hit):
                    reasons.append(f"{how}：守るコマ {'・'.join(map(str,hit[:6]))} が変わる")
                    continue
                after,moved = w.judge(q)
                worse = checks.veto(state,after) or snaps(w,now,q)
                left = still_there(after,name,e)
                size = lambda v:sum(abs(x.get("over",x["value"])) for x in v)
                if worse:
                    reasons.append(f"{how}：{reason_of(worse)}")
                elif left and size(left)>.7*size([e]):
                    reasons.append(f"{how}：{e['text']} が残る")
                else:
                    ids = [w.rig.i[n] for n in joints.NEEDED]
                    gap = m_to_mm(np.linalg.norm(q.P[ids]-now.P[ids],axis=2)*w.k)
                    info["steps"].append(dict(row,how=how,frames=[int(touched[0]),int(touched[-1])] if len(touched) else [],
                        moved_mm=round(float(gap.max()),2),moved_bone=label(joints.NEEDED[int(gap.max(1).argmax())]),
                        faults=[weight(state),weight(after)]))
                    past.append((now,state,track,q,set(tried)))
                    total = None
                    now,state,track = q,after,moved
                    done = True
                    break
        except Refuse as why:
            reasons.append(str(why))
        if not done:
            info["blocked"].append(dict(row,reasons=list(dict.fromkeys(reasons)) or ["試せる直し方がない"]))
    # つられて出ていた物は、原因を直したあとに消える。残っている物だけを保留に書く
    info["blocked"] = [b for b in info["blocked"] if any(x["bone"]==b["bone"] and x["first"]<=b["last"] and b["first"]<=x["last"] and x["grade"]==BAD
                                                        for x in state[b["check"]]["events"])]
    once = {}
    for b in info["blocked"]:       # 面のために直しを取り消すと、同じ故障をもう一度試す
        k = b["check"],b["bone"],b["joint"],b["first"],b["last"]
        once[k] = dict(b,reasons=list(dict.fromkeys(once.get(k,b)["reasons"]+b["reasons"])))
    info["blocked"] = list(once.values())
    info["after"] = {k:v["state"] for k,v in state.items()}
    support = [e for e in state["体の支え"]["events"] if e["grade"]==BAD]
    if support:
        info["blocked"] += [dict(name_of("体の支え",e),reasons=["力と重心の直しは MP08（python -m halo creature <作品> --mend）が受け持つ"]) for e in support]
    if not info["steps"]:
        info["reason"] = "直す故障なし" if not info["blocked"] else "安全に直せる案なし"
        return p,info
    if total is None:       # 回数の上限で止まったとき
        total,bad = surface(w,p,now)
        if bad:
            info.update(steps=[],reason=f"面が大きく壊れる　{bad[0]['part']} {bad[0]['frame']}コマ")
            return p,info
    info["surface"] = total
    f = changed(p,now)
    for key,values in knee_keys(knee_angles(s.rig,now.D)).items():
        if key in p.w:
            x = np.array(p.w[key],float,copy=True)
            x[f] = values[f]
            now.w[key] = x
    from .. import film
    now.A = film.anchors(s.rig,now.D,now.P,now.root,s.spec["character"]["body"]["height"],marks=s.marks)
    info.update(applied=True,frames=f.tolist(),kept=dict(protected=bool(not w.protect[f].any()),camera=True))
    return now,info
