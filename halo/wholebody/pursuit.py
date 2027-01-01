# Copyright (c) 2027 Lida
"""手の中を軸方向に滑る丸棒を追う。腕の曲げや体幹の移動は全身の求解側に任せる。"""
import numpy as np


def settings(value):
    bounds = dict(delay=.10,max_m=.18,speed=1.8,accel=29.,return_s=.50)
    if not isinstance(value,dict) or set(value)-set(bounds):
        raise ValueError("腕の追従は delay, max_m, speed, accel, return_s で指定します")
    bounds.update(value)
    for key,x in bounds.items():
        if not isinstance(x,(int,float,np.integer,np.floating)) or isinstance(x,bool) or not np.isfinite(x):
            raise ValueError("腕の追従には有限の数値が必要です")
        if x<0. or (x==0. and key!="delay"):
            raise ValueError("追従の遅れは0以上、距離、速さ、加速度と復帰時間は正の値です")
    return bounds


def ease(t):
    u = np.clip(t,0.,1.)
    return u**3*(10.+u*(-15.+6.*u))


def follow(row,hand,baseline,fps,duration,*,delay,max_m,speed,accel,return_s):
    """指だけで再保持できないときの手首の変位。位置、速度、加速度が両端でつながる。"""
    p,R,q,_ = hand
    t = np.arange(len(p))/fps
    offset = np.zeros_like(p,dtype=float)
    info = dict(state="unneeded")
    if row["caught"] is not None:
        return offset,info
    # 手を閉じるまでに柄のどこが掌を通るかを、腕を動かさない試算から求める。
    start = row["loss_s"]+delay
    close = row["start_s"]+duration
    end = min((row["end"]-1)/fps,t[-1])
    floor = next((i/fps for i,e in enumerate(baseline["events"]) if "floor" in e),np.inf)
    if start>=close or close>=min(end,floor):
        return offset,dict(state="late")
    first = row["frame"]
    axis = baseline["rotation"][first,:,0]
    center = p+R@q["center_m"]
    delta = baseline["position_m"]-center
    along = delta@axis
    until = int(np.ceil(close*fps))+1
    span = slice(first,until)
    sideways = np.linalg.norm(delta[span]-along[span,None]*axis,axis=1)
    if sideways.max()>.003 or np.abs(baseline["rotation"][span,:,0]@axis).min()<.995:
        return offset,dict(state="off_axis")
    # 握った所が端に寄りすぎないよう、直線部の半長の55%までを残す。
    half = baseline["length_m"]*.5-baseline["radius_m"]
    shift = np.interp(close,t,along)-np.interp(row["loss_s"],t,along)
    distance = min(max_m,max(0.,abs(shift)-.55*half))
    if not distance:
        return offset,dict(state="short_slip")
    # 5次補間の最大速度は15/8、最大加速度は10/√3。復帰でも同じ制限を守る。
    down = max(1.875*distance/speed,np.sqrt(10.*distance/(np.sqrt(3.)*accel)))
    back = max(down,return_s)
    turn = start+down+.08
    if start+down>end:
        return offset,dict(state="late")
    if row["end"]<len(t) and turn+back>end:
        return offset,dict(state="release")
    amount = distance*ease((t-start)/down)*(1.-ease((t-turn)/back))
    offset = amount[:,None]*(np.sign(shift)*axis)
    return offset,dict(state="planned",start_s=float(start),stroke_s=float(down),
                       return_s=float(turn),distance_m=float(distance),predicted_slip_m=float(abs(shift)))


def verify(x,side,row,data,center,displacement,gap):
    """入力の手首で成立した握り直しを、求解後の掌の位置と棒の相対速度で再検査。"""
    info = row["pursuit"]
    if info["state"]!="planned":
        return
    b = x.body.b
    info["actual_m"] = float(np.linalg.norm(displacement,axis=1).max())
    info["peak_Nm"] = {name:float(np.linalg.norm(x.fine["tau"][:,b.i[name+"."+side]],axis=1).max())
                       for name in ("Hand","Forearm","UpperArm","Scapula")}
    first = row["caught"]
    if first is None:
        info["state"] = "missed"
        return
    # 棒の座標で測れば、握ったままの移動と回転を滑りに数えない。
    end = first+int(np.ceil(.06/x.dt))+1
    center = center[first:end]
    pos = data["position_m"][first:end]
    R = data["rotation"][first:end]
    local = np.einsum("fji,fj->fi",R,center-pos)
    peak = float(np.linalg.norm(np.diff(local,axis=0),axis=1).max()/x.dt)
    info["relative_mm_s"] = 1000.*peak
    g = gap[first:end]
    if peak>.01 or g.min()<-.001 or g.max()>.75:
        info["state"] = "unconfirmed"
        row["caught"] = None
    else:
        info["state"] = "held"
