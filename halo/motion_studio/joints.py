# Copyright (c) 2026 Lida
"""MP23・24 共通。最終姿勢の D・P から関節の角度を測り、可動範囲の外・逆曲げ・孤立した回転を部位とコマで返す。

角度は体の向きと体型によらない。ゼロは、腕を下ろして手のひらを体へ向けた直立姿勢（解剖学的な中間位）。
範囲と出典は joints.json。筋の力や、痛み・柔軟性の個人差は扱わない。
"""
import json
from pathlib import Path
import numpy as np
from ..core.coords import m_to_mm
from ..move.tools import between,exp,knee_angles,log,mv,runs,unit,Z
from ..move.audit import angle,local

TABLE = json.loads(Path(__file__).with_name("joints.json").read_text("utf8"))
TOLERANCE = TABLE["tolerance"]
# 角度の名前 → 原因になる骨
BONE = {"首":"Head","胴":"Spine","鎖骨":"Shoulder","肩":"UpperArm","ひじ":"Forearm","前腕":"Hand","手首":"Hand",
        "股":"UpperLeg","ひざ":"LowerLeg","足首":"Foot"}
CHAIN = ["Pelvis","Spine","Chest","UpperChest","Neck","Head"]
ARM = ["Shoulder","UpperArm","Forearm","Hand"]
LEG = ["UpperLeg","LowerLeg","Foot","Toes"]
NEEDED = CHAIN+[b+"."+sd for sd in "LR" for b in ARM+LEG]
NAME = dict(Pelvis="骨盤",Spine="腰",Chest="胸",UpperChest="上胸",Neck="首",Head="頭",Shoulder="鎖骨",UpperArm="肩",
            Forearm="ひじ",Hand="手首",UpperLeg="股",LowerLeg="ひざ",Foot="足首",Toes="つま先")
# 1コマの急変。前後の動きの速さに対する比と、最低の角度・距離【仮。2体・33本の動きで誤検出を調べた値】
SPIN_DEG,SPIN_RATIO,MOVE_MM = 12.,3.,14.
LONGEST = .09       # 孤立とみなす長さの上限 秒
POP_DEG,POP_RATIO = 15.,4.      # 1コマで姿勢が入れ替わり、戻らない段差【仮】
FAST_DEG_S = 2000.  # 親に対する回転の速さの上限【仮】


def label(bone):
    b,_,sd = bone.partition(".")
    return NAME.get(b,b)+("."+sd if sd else "")


def missing(rig):
    return [b for b in NEEDED if b not in rig.i]


def asin(x):
    return np.degrees(np.arcsin(np.clip(x,-1,1)))


def twist(R,axis):
    """R のうち axis まわりの回転（度、−180〜180）。残りの傾きと順序によらない。"""
    v = np.stack([R[...,2,1]-R[...,1,2],R[...,0,2]-R[...,2,0],R[...,1,0]-R[...,0,1]],-1)@axis
    along = np.einsum("...ij,i,j->...",R,axis,axis)
    return np.degrees(np.arctan2(v,np.trace(R,axis1=-2,axis2=-1)-along))


def between_bones(D,rig,a,b):
    return D[rig.i[a]].swapaxes(-1,-2)@D[rig.i[b]]


def elbow(rig,D,sd):
    """ひじの曲げ（度、反対へ折れれば負）と、曲がる面が骨の枠とそろう度合い。"""
    u,f,h = (rig.i[n+"."+sd] for n in ("UpperArm","Forearm","Hand"))
    sg = 1 if sd=="L" else -1
    a,b = mv(D[u],unit(rig.H[f]-rig.H[u])),mv(D[f],unit(rig.H[h]-rig.H[f]))
    c = np.cross(a,b)
    size = np.linalg.norm(c,axis=-1)
    way = np.einsum("...i,...i->...",c,-sg*D[u][...,:,2])
    # ほぼ伸びた腕では向きが決まらない。枠に沿う成分だけを符号つきで使う。
    total = np.degrees(np.arctan2(size,(a*b).sum(-1)))
    return np.where(way<0,-total,total),way/np.maximum(size,1e-9)


def angles(rig,D,foot_pitch=0.):
    """{名前: (F,)}。名前は「股.前へ.L」。測れない所は nan。"""
    out = {}
    chest = "UpperChest"
    for name,a,b in (("首",chest,"Head"),("胴","Pelvis",chest)):
        R = between_bones(D,rig,a,b)
        up = R[...,:,2]
        out[name+".前へ"] = np.degrees(np.arctan2(up[...,0],up[...,2]))
        out[name+".横へ"] = asin(up[...,1])
        out[name+".ひねり"] = twist(R,Z)
    knee = knee_angles(rig,D)
    for sd in "LR":
        sg = 1 if sd=="L" else -1
        bone = lambda n: rig.i[n+"."+sd]
        # 鎖骨
        rest = unit(rig.H[bone("UpperArm")]-rig.H[bone("Shoulder")])
        d = mv(between_bones(D,rig,chest,"Shoulder."+sd),rest)
        out["鎖骨.上げ."+sd] = asin(d[...,2])-asin(rest[2])
        out["鎖骨.前へ."+sd] = asin(d[...,0])-asin(rest[0])
        # 肩。胸に対する上腕。腕を下ろした姿勢を 0 とする
        rest = unit(rig.H[bone("Forearm")]-rig.H[bone("UpperArm")])
        R = between_bones(D,rig,chest,"UpperArm."+sd)@between(rest,-Z).T
        d = -R[...,:,2]
        out["肩.後ろ."+sd] = asin(-d[...,0])
        lift = np.degrees(np.arccos(np.clip(-d[...,2],-1,1)))
        out["肩.上げ."+sd] = lift
        turn = twist(between(np.broadcast_to(-Z,d.shape),d).swapaxes(-1,-2)@R,Z)
        out["肩.ひねり."+sd] = np.where(lift<150,sg*-turn,np.nan)
        out["ひじ.曲げ."+sd],_ = elbow(rig,D,sd)
        # 前腕のひねりと手首
        rest = unit(rig.H[bone("Hand")]-rig.H[bone("Forearm")])
        R = between_bones(D,rig,"Forearm."+sd,"Hand."+sd)
        t = twist(R,rest)
        d = mv(exp(-np.radians(t)[...,None]*rest)@R,rest)
        out["前腕.ひねり."+sd] = sg*t
        # 傾きを回転ベクトルで分ける。90度を超えても折り返さない
        w = np.degrees(log(between(np.broadcast_to(rest,d.shape),d)))
        out["手首.手のひら側."+sd] = -sg*w[...,0]
        out["手首.親指側."+sd] = -sg*w[...,2]
        # 股
        rest = unit(rig.H[bone("LowerLeg")]-rig.H[bone("UpperLeg")])
        R = between_bones(D,rig,"Pelvis","UpperLeg."+sd)@between(rest,-Z).T
        d = -R[...,:,2]
        wide = asin(sg*d[...,1])
        out["股.開き."+sd] = wide
        clear = np.abs(wide)<70
        out["股.前へ."+sd] = np.where(clear,np.degrees(np.arctan2(d[...,0],-d[...,2])),np.nan)
        swing = between(np.broadcast_to(-Z,d.shape),d)
        out["股.ひねり."+sd] = np.where(clear & (d[...,2]<.8),sg*twist(swing.swapaxes(-1,-2)@R,Z),np.nan)
        out["ひざ.曲げ."+sd] = knee[sd]
        # 足首。かかとの高い靴は、休止の時点でつま先が下がっている
        R = between_bones(D,rig,"LowerLeg."+sd,"Foot."+sd)
        toe = R[...,:,0]
        out["足首.つま先下げ."+sd] = np.degrees(np.arctan2(-toe[...,2],toe[...,0]))+foot_pitch
        out["足首.傾き."+sd] = twist(R,np.array([1.,0,0]))
    return out


def limits(name,side_out=None,loaded=None):
    """(下限, 上限)。肩は腕を横へ上げているほど、足首は体重が乗っているほど範囲が変わる。"""
    row = TABLE["range"][name]
    lo,hi = row["limit"]
    if "side_limit" in row and side_out is not None:
        hi = hi+(row["side_limit"]-hi)*side_out
    if "loaded" in row and loaded is not None:
        lo = np.where(loaded,row["loaded"][0],lo)
    return (-np.inf if lo is None else lo),hi


def out_of_range(rig,D,touch,foot_pitch=0.,start=0,tolerance=TOLERANCE):
    """1カット分。範囲外が続く区間ごとに、いちばん外れたコマを返す。

    grade は、逆曲げと、出典のある範囲を15度・【仮】の範囲を30度超えた物が「故障」、それ以下は「注意」【仮】"""
    A = angles(rig,D,foot_pitch)
    events = []
    for key,v in A.items():
        joint,way,*sd = key.split(".")
        name = joint+"."+way
        if name not in TABLE["range"]:
            continue
        sd = sd[0] if sd else ""
        side = np.sin(np.radians(np.clip(A["肩.上げ."+sd],0,90))) if joint=="肩" else None
        lo,hi = limits(name,side,touch.get(sd) if sd else None)
        over = np.maximum(np.nan_to_num(v-hi,nan=-1.),np.nan_to_num(lo-v,nan=-1.))
        row = TABLE["range"][name]
        for a,b in runs(over>tolerance):
            f = a+int(over[a:b].argmax())
            low = v[f]<0 and np.isfinite(np.broadcast_to(lo,v.shape)[f]) and lo_side(v[f],lo,hi,f)
            reverse = name in ("ひじ.曲げ","ひざ.曲げ") and low
            events.append(dict(kind="reverse" if reverse else "range",joint=key,bone=BONE[joint]+("."+sd if sd else ""),
                first=int(start+a),last=int(start+b-1),frame=int(start+f),value=round(float(v[f]),2),
                limit=round(float(np.broadcast_to(lo if low else hi,v.shape)[f]),2),over=round(float(over[f]),2),
                provisional=bool(row.get("provisional") or low and "lower_note" in row)))
            events[-1]["grade"] = "故障" if reverse or over[f]>(30. if events[-1]["provisional"] else 15.) else "注意"
    return events


def lo_side(value,lo,hi,f):
    lo = np.asarray(lo) if np.ndim(lo) else np.full(f+1,lo)
    hi = np.asarray(hi) if np.ndim(hi) else np.full(f+1,hi)
    return lo[f]-value>value-hi[f]


def middle(q,a,b):
    """a〜b コマ（両端を含む）を、その前後のコマから補間した回転。"""
    lo,hi = q[a-1],q[b+1]
    w = log(lo.T@hi)
    t = (np.arange(a,b+1)-a+1)/(b-a+2)
    return lo@exp(t[:,None]*w)


def isolated(size,step,fps):
    """前後のコマから補間した値だけが合わない短い区間を選ぶ。

    size(a,b): 区間の各コマの外れ。step: 隣のコマとの差 (F-1,)。戻り値 [(a,b,最大の外れ,比)]"""
    F = len(step)+1
    longest = max(1,int(round(LONGEST*fps)))
    best = []
    for n in range(1,longest+1):
        for a in range(1,F-n):
            b = a+n-1
            err = size(a,b)
            # 区間の外側だけで、ふだんの速さを測る
            near = np.r_[step[max(0,a-5):a-1],step[b+1:b+5]]
            if not len(near):
                continue
            # なめらかな往復（走りのひざなど）は、入る前・戻った後のコマも速い
            usual = float(max(np.median(near),*step[max(0,a-2):a-1],*step[b+1:b+2]))
            best.append((a,b,float(err.min()),float(err.max()),usual,step[a-1],step[b]))
    return best


def spins(rig,D,P,scale,fps,start=0):
    """孤立した回転 spin・戻らない段差 pop・速すぎる回転 fast（どれも親に対する角度）と、骨盤の跳び jump。"""
    if D.shape[1]<3:
        return []
    q = local(rig,D)
    events = []
    for name in NEEDED:
        # つま先は、床を離れる所で急に戻るのがふつうの動き
        if name not in rig.i or name.startswith("Toes"):
            continue
        r = D[rig.i[name]] if name=="Pelvis" else q[rig.i[name]]
        step = angle(r[:-1],r[1:])
        # 速い所だけを細かく見る
        if step.max()<SPIN_DEG*.8:
            continue
        rows = isolated(lambda a,b:angle(r[a:b+1],middle(r,a,b)),step,fps)
        own = choose(rows,SPIN_DEG,4.,name,"spin","degrees",start)
        busy = {f for e in own for f in range(e["first"]-start,e["last"]-start+2)}
        for j in np.flatnonzero(step>POP_DEG):
            if j+1 in busy:
                continue
            near = np.r_[step[max(0,j-2):j],step[j+1:j+3]]
            usual = float(near.max()) if len(near) else 0.
            fast = step[j]*fps>FAST_DEG_S
            if fast or len(near)>=3 and step[j]>POP_RATIO*usual+4:
                own.append(dict(kind="fast" if fast else "pop",joint=label(name),bone=name,first=int(start+j+1),last=int(start+j+1),
                                frame=int(start+j+1),degrees=round(float(step[j]),2),usual=round(usual,2)))
        events.extend(own)
    i = rig.i.get("Pelvis")
    if i is not None:
        x = m_to_mm(P[i]*scale)
        # 歩く速さは差し引く。残った動きの急な往復だけを見る
        from scipy.ndimage import median_filter
        v = np.diff(x,axis=0)
        step = np.linalg.norm(v-median_filter(v,(9,1),mode="nearest"),axis=1)
        def size(a,b):
            t = ((np.arange(a,b+1)-a+1)/(b-a+2))[:,None]
            return np.linalg.norm(x[a:b+1]-(x[a-1]*(1-t)+x[b+1]*t),axis=1)
        if step.max()>=MOVE_MM*.8:
            events.extend(choose(isolated(size,step,fps),MOVE_MM,4.,"Pelvis","jump","mm",start))
    return events


def choose(rows,least,slack,name,kind,unit_name,start):
    """入る段と戻る段の両方が大きく、区間の中が一様に外れている物だけ。短い区間を優先し、重なりは1つにする。"""
    found = []
    for a,b,low,high,usual,into,back in rows:
        need = max(least,SPIN_RATIO*usual+slack)
        if low>=need*.8 and high>=need and min(into,back)>=need*.8:
            found.append((high/(usual+slack),a,b,high,usual))
    taken = []
    for score,a,b,high,usual in sorted(found,key=lambda r:(-r[0],r[2]-r[1])):
        if all(b<c-1 or a>d+1 for _,c,d,*_ in taken):
            taken.append((score,a,b,high,usual))
    return [dict(kind=kind,joint=label(name),bone=name,first=int(start+a),last=int(start+b),frame=int(start+a),
                 **{unit_name:round(high,2)},usual=round(usual,2)) for _,a,b,high,usual in sorted(taken,key=lambda r:r[1])]


def lengths(rig,P,scale,start=0,limit=.5):
    """体の骨の長さ。休止の長さから limit mm を超えて変わった区間。"""
    events = []
    for name in NEEDED:
        i = rig.i.get(name)
        if i is None or rig.p[i]<0 or name=="Pelvis":
            continue
        p = rig.p[i]
        now = np.linalg.norm(P[i]-P[p],axis=1)
        err = m_to_mm((now-np.linalg.norm(rig.H[i]-rig.H[p]))*scale)
        for a,b in runs(np.abs(err)>limit):
            f = a+int(np.abs(err[a:b]).argmax())
            events.append(dict(kind="length",joint=label(name),bone=name,first=int(start+a),last=int(start+b-1),frame=int(start+f),
                               mm=round(float(err[f]),3)))
    return events
