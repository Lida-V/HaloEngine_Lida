# Copyright (c) 2026 Lida
"""MP23。計算済みの姿勢の写しへ、部位とコマの分かった故障を入れる。検査が見つけられるかを体型ごとに調べるため。

元の Plan は変えない。戻り値の expect は、見つかるべき検査・部位・コマ。
"""
import numpy as np
from .. import film
from ..core.coords import mm_to_m
from ..move.tools import deg,knee_angles,mv,runs,ss,unit,Y,Z
from .joints import elbow,label
from .limbs import arm,clone,leg,shift,turn


def window(p,at,count,shot=None):
    """カットの中に収まる連続コマ。at は割合。"""
    a,n = film.shot_frames(p.shots,p.fps)[shot or 0]
    f = a+int(round((n-1)*at))
    f = min(max(f,a+3),a+n-count-3)
    return np.arange(f,f+count)


def standing(p,sd,least):
    """sd の足が続けて着いている、いちばん長い区間"""
    src = film.clock(p.shots,p.fps)
    on = np.asarray(p.touch[sd],bool)[np.clip(np.rint(src).astype(int),0,p.F-1)]
    spans = [(a,b) for a,b in runs(on) if b-a>=least]
    return max(spans,key=lambda v:v[1]-v[0],default=None)


def knee_back(s,p,sd="L",at=.45,amount=25.):
    q,f = clone(p),window(p,at,5)
    now = knee_angles(s.rig,p.D[:,f])[sd]
    side = p.D[s.rig.i["UpperLeg."+sd],f][:,:,1]
    turn(s.rig,q,"LowerLeg."+sd,f,np.stack([deg(a,-(k+amount)) for a,k in zip(side,now)]))
    return q,dict(check="逆曲げ",bone="LowerLeg."+sd,frames=f.tolist(),text=f"ひざ.{sd} を {amount:g}度 逆に折る")


def elbow_back(s,p,sd="R",at=.5,amount=30.):
    q,f = clone(p),window(p,at,5)
    now = elbow(s.rig,p.D[:,f],sd)[0]
    sg = 1 if sd=="L" else -1
    axis = -sg*p.D[s.rig.i["UpperArm."+sd],f][:,:,2]
    turn(s.rig,q,"Forearm."+sd,f,np.stack([deg(a,-(k+amount)) for a,k in zip(axis,now)]))
    return q,dict(check="逆曲げ",bone="Forearm."+sd,frames=f.tolist(),text=f"ひじ.{sd} を {amount:g}度 逆に折る")


def spin(s,p,bone="Hand.R",at=.55,amount=60.,axis=None):
    q,f = clone(p),window(p,at,1)
    i = s.rig.i[bone]
    if axis is None:
        axis = np.cross(unit(s.rig.T[i]-s.rig.H[i]),Z)
        axis = Y if np.linalg.norm(axis)<.2 else axis
    turn(s.rig,q,bone,f,deg(mv(p.D[i,f],unit(axis)),amount))
    return q,dict(check="急な動き",bone=bone,frames=f.tolist(),text=f"{label(bone)} を1コマだけ {amount:g}度 回す")


def hop(s,p,at=.6,amount=45.):
    """骨盤が1コマだけ横へ跳ぶ。足も一緒に動く。"""
    q,f = clone(p),window(p,at,1)
    shift(s.rig,q,"Pelvis",f,Y*mm_to_m(amount)/s.scale)
    return q,dict(check="急な動き",bone="Pelvis",frames=f.tolist(),text=f"骨盤を1コマだけ {amount:g}mm 横へずらす")


def slide(s,p,sd="L",amount=60.,least=8):
    """着いている足が、区間の中で amount mm 前へ流れて戻る。"""
    span = standing(p,sd,least)
    if span is None:
        raise ValueError(f"{sd} の足が {least} コマ続けて着く区間がありません")
    a,b = span
    n = min(b-a,12)
    a = a+(b-a-n)//2
    f = np.arange(a,a+n)
    gain = ss(0,n*.4,f-a)*(1-ss(n*.6,n-1,f-a))
    q = clone(p)
    i = s.rig.i["Foot."+sd]
    way = p.D[i,f][:,:,0]*[1,1,0]
    leg(s.rig,q,sd,f,p.P[i,f]+unit(way)*(gain*mm_to_m(amount)/s.scale)[:,None])
    return q,dict(check="足の滑り",bone="Foot."+sd,frames=f.tolist(),text=f"着いた足.{sd} を {amount:g}mm 滑らせる")


def sink(s,p,sd="R",amount=30.,least=5):
    span = standing(p,sd,least)
    if span is None:
        raise ValueError(f"{sd} の足が続けて着く区間がありません")
    a,b = span
    f = np.arange(a,b)[(b-a)//2-2:(b-a)//2+3]
    q = clone(p)
    leg(s.rig,q,sd,f,p.P[s.rig.i["Foot."+sd],f]+Z*mm_to_m(amount)/s.scale)
    return q,dict(check="足の高さ",bone="Foot."+sd,frames=f.tolist(),text=f"着いた足.{sd} を {amount:g}mm 浮かせる")


def lean(s,p,at=.5,amount=32.):
    """足を残したまま、腰から上を前へ倒す。"""
    span = standing(p,"L",8) or standing(p,"R",8)
    if span is None:
        raise ValueError("続けて着く足がありません")
    f = np.arange(*span)
    f = f[len(f)//6:len(f)-len(f)//6] if len(f)>12 else f
    q = clone(p)
    axis = p.D[s.rig.i["Pelvis"],f][:,:,1]
    gain = ss(0,5,f-f[0])*(1-ss(len(f)-6,len(f)-1,f-f[0]))
    turn(s.rig,q,"Spine",f,np.stack([deg(a,amount*g) for a,g in zip(axis,gain)]))
    return q,dict(check="体の支え",bone="Spine",frames=f.tolist(),text=f"足を残して上体を {amount:g}度 前へ倒す")


def stretch(s,p,bone="Forearm.L",at=.4,amount=40.):
    q,f = clone(p),window(p,at,4)
    i = s.rig.i[bone]
    way = unit(p.P[i,f]-p.P[s.rig.p[i],f])
    shift(s.rig,q,bone,f,way*mm_to_m(amount)/s.scale)
    return q,dict(check="骨の長さ",bone=bone,frames=f.tolist(),text=f"{label(bone)} までの骨を {amount:g}mm 伸ばす")


def short(s,p,amount=25.):
    """握っている間に、手だけが物から離れる。"""
    g = p.report.get("grasp")
    if g is None:
        raise ValueError("物を持つ課題ではありません")
    sd,e = g["side"],g["events"]
    mid = (e["持ち上げる"]+e["運び終える"])//2
    f = np.arange(mid-2,mid+3)
    q = clone(p)
    i = s.rig.i["Hand."+sd]
    way = unit(p.P[s.rig.i["UpperArm."+sd],f]-p.P[i,f])
    arm(s.rig,q,sd,f,p.P[i,f]+way*mm_to_m(amount)/s.scale)
    return q,dict(check="手の到達",bone="Hand."+sd,frames=f.tolist(),text=f"握った手.{sd} を物から {amount:g}mm 離す")


KINDS = dict(ひざの逆曲げ=knee_back,ひじの逆曲げ=elbow_back,手首の急回転=spin,
             肩の急回転=lambda s,p,**k:spin(s,p,**dict(dict(bone="UpperArm.L",at=.4,amount=40.),**k)),
             股の急回転=lambda s,p,**k:spin(s,p,**dict(dict(bone="UpperLeg.R",at=.35,amount=35.),**k)),
             骨盤の跳び=hop,足滑り=slide,足の浮き=sink,傾きすぎ=lean,骨の伸び=stretch,手が届かない=short)


def inject(s,p,spec):
    """spec は名前、または {"種類": 名前, 引数…}"""
    spec = dict(種類=spec) if isinstance(spec,str) else dict(spec)
    name = spec.pop("種類",None)
    if name not in KINDS:
        raise ValueError(f"故障の種類を選んでください（{'・'.join(KINDS)}）")
    q,expect = KINDS[name](s,p,**spec)
    return q,dict(expect,name=name)
