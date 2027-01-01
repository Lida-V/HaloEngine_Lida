# Copyright (c) 2026 Lida
"""MP06。編集後のコマ列で二次動作を解き、支持・握り・表面を再測定する。"""
from copy import copy,deepcopy
from collections import defaultdict
import re
import numpy as np
from .. import film
from ..core.coords import m_to_mm,mm_to_m
from . import audit,body,cup_contact,payload
from .tools import G9,mv,slerp,acc
from .sway import sway


def chains(base):
    """登録済みの列を優先。取込骨は通し番号・親・接続・重みがそろう末端列に限る。
    専用の設定（contact_chains.json）が無い人物は、名前でなく骨のつながりと重みから見つける。"""
    if not base.chains:
        from ..core import worn
        from ..core.geom import ROOT
        if not (ROOT/"assets/base"/base.info["name"]/"contact_chains.json").is_file():
            return worn.chains(base)[0]
    rig=base.rig
    groups=defaultdict(list)
    rows=deepcopy(base.chains)
    known={b for c in rows for b in c["bones"]}
    weighted={k for p in base.parts.values() for k,w in (p.W or {}).items() if np.any(w>0)}
    for i,name in enumerate(rig.names):
        m=re.fullmatch(r"((Hair|Skirt|Cloth)(?:_.*)?)_(\d+)",name,re.I)
        if m:
            groups[m[1]].append((int(m[3]),i,m[2].lower()))
    for seq in groups.values():
        seq.sort()
        ids=[i for _,i,_ in seq]
        names=[rig.names[i] for i in ids]
        if len(ids)<2 or known.intersection(names) or not set(names)<=weighted:
            continue
        if any(b!=a+1 or rig.p[j]!=i or np.linalg.norm(rig.H[j]-rig.T[i])>1e-4
               for (a,i,_),(b,j,_) in zip(seq,seq[1:])):
            continue
        if rig.p[ids[0]]<0 or any(p in ids and j not in ids for j,p in enumerate(rig.p)):
            continue
        rows.append(dict(kind=seq[0][2],bones=names,inferred=True))
    return rows


def secondary(s,p):
    r=s.rig
    rows=chains(s.base)
    if not rows:
        raise ValueError("揺れを計算できる髪・布の骨列がありません")
    swing={n for c in rows for n in c["bones"]}
    G={n:p.D[i].copy() for i,n in enumerate(r.names) if n not in swing}
    pel=p.P[r.i["Pelvis"]]-r.H[r.i["Pelvis"]]
    cuts=[(a,a+n) for a,n in film.shot_frames(p.shots,p.fps)]
    winds=[q.get("wind",s.spec["world"].get("wind")) for q in p.shots]
    # 再生時間で解く。腕を布から離す処理は握りを外すので全カットで抑止する。
    report=sway(r,rows,G,pel,p.fps,cuts,s.scale,winds,s.base,[True]*len(cuts),
                physics=s.spec.get("physics"),floor_z=p.root[:,2,3])
    out=copy(p)
    out.D,out.P=p.D.copy(),p.P.copy()
    tips=[]
    for c in rows:
        # 取込列は休止形状や縫い目が不明なので変化量を抑える。
        amount=(.35 if c["kind"]=="hair" else .16) if c.get("inferred") else 1.
        for name in c["bones"]:
            i=r.i[name]
            parent=r.p[i]
            out.D[i]=slerp(p.D[i],G[name],amount)
            out.P[i]=out.P[parent]+mv(out.D[parent],r.H[i]-r.H[parent])
        def end(q):
            return q.P[i]+mv(q.D[i],r.T[i]-r.H[i])
        delta=m_to_mm(np.linalg.norm(end(out)-end(p),axis=1)*s.scale)
        tips.append(dict(bone=name,kind=c["kind"],gain=amount,peak_mm=float(delta.max()),
                         peak_frame=int(delta.argmax()),mm=delta.round(4).tolist()))
    return out,dict(solver=report,tips=tips)


def support(s,p):
    """体と運搬物を合わせた支持点。手を離した後は机が負担する。"""
    r=s.rig
    model=body.Body(r,s.scale,None)
    z=r.i["Pelvis"]
    clock=film.clock(p.shots,p.fps)
    dt=1/p.fps
    grip=payload.from_plan(s,p)
    timeline=[]
    for a,n in film.shot_frames(p.shots,p.fps):
        sl=slice(a,a+n)
        at=np.clip(np.rint(clock[sl]).astype(int),a,a+n-1)
        touch={sd:p.touch[sd][at] for sd in "LR"}
        st=model.state(dict(zip(r.names,p.D[:,sl])),p.P[z,sl]-r.H[z],dt)
        pts,on=body.support(model,st,touch)
        raw,ar=body.zmp(st,model,dt)
        pos,force=grip.point[sl],grip.force[sl]
        weight=model.mass*(ar[:,2]+G9)
        total=weight+force[:,2]
        center=(raw*weight[:,None]+pos[:,:2]*force[:,2:]-force[:,:2]*pos[:,2:])/np.maximum(total[:,None],1e-6)
        outside=body.outside(center,pts,on)
        _,_,shares,knee=body.loads(model,st,pts,on,center,ar,dt)
        for i in range(n):
            valid=bool(on[i].any() and total[i]>0 and n>=3)
            timeline.append(dict(frame=a+i,feet="".join(sd for sd in "LR" if touch[sd][i]),
                outside_mm=float(m_to_mm(outside[i])) if valid else None,
                tool_N=float(force[i,2]),vertical_N=float(total[i]) if valid else None,
                feet_N={sd:float(total[i]*shares[sd][i]) for sd in "LR"} if valid and not knee[i] else None))
    return timeline


def attenuate(s,p,trial,rows,gain):
    """親を固定して全コマに同じ率を適用。補正境界で角度が飛ばないようにする。"""
    r=s.rig
    out=copy(trial)
    out.D,out.P=trial.D.copy(),trial.P.copy()
    for row in rows:
        for name in row["bones"]:
            i=r.i[name]
            j=r.p[i]
            out.D[i]=slerp(p.D[i],trial.D[i],gain)
            out.P[i]=out.P[j]+mv(out.D[j],r.H[i]-r.H[j])
    return out


def safe_swing(s,p):
    """変形が悪化した種類だけ揺れを小さくする。改善しなければ元の骨列に戻す。"""
    candidate,detail=secondary(s,p)
    detail["trials"]={}
    rows=chains(s.base)
    for kind in sorted({row["kind"] for row in rows}):
        group=[row for row in rows if row["kind"]==kind]
        names={b for row in group for b in row["bones"]}
        parts=[audit.Surface(part,s.rig,s.scale) for part in s.base.parts.values()
               if len(part.T) and names.intersection(part.W or {})]
        if not parts:
            raise ValueError(f"{kind} の骨に対応する面がありません")
        old=audit.scan(s,p,parts)
        trials=detail["trials"][kind]=[]
        for gain in (1.,.5,.25,.125,.0625,.03125,0.):
            trial=candidate if gain==1. else attenuate(s,p,candidate,group,gain)
            events=audit.scan(s,trial,parts)
            events=[e for e in events if e.get("bone") is None or e["bone"] in names]
            failed=audit.regressions(old,events)
            trials.append(dict(gain=gain,events=len(events),first=events[:2],regression=failed))
            if not failed or gain==0.:
                candidate=trial
                break
        for tip in detail["tips"]:
            if tip["kind"]!=kind:
                continue
            i=s.rig.i[tip["bone"]]
            def end(q):
                return q.P[i]+mv(q.D[i],s.rig.T[i]-s.rig.H[i])
            delta=m_to_mm(np.linalg.norm(end(candidate)-end(p),axis=1)*s.scale)
            tip.update(gain=tip["gain"]*gain,peak_mm=float(delta.max()),
                       peak_frame=int(delta.argmax()),mm=delta.round(4).tolist())
    return candidate,detail



def attention(s,p,mode,*,direction=None,partner=None):
    """演出意図を視線の目標とタイミングへ変換する。感情の推定はしない。"""
    from ..film.face import look_keys
    from ..film.view import angles
    from ..film.dims import strength
    from .tools import ss5
    if mode not in ("手元","置き先"):
        raise ValueError("注目先は手元または置き先を指定")
    g=p.report["grasp"]
    e=g["events"]
    key=p.report["performance"]["key_frame"]
    _,_,_,target,_=cup_contact.grip_data(s,p,s.instruction)
    t=np.arange(p.F)
    lead=max(1,round(.18*p.fps))
    start=max(e["握る"],key-(direction.lead if direction else lead))
    if mode=="置き先":
        mix=ss5(start,key,t)[:,None]
        target=target*(1-mix)+mix*target[e["置く"]]
    eyes=s.marks.eyes if s.marks is not None else None
    yaw,pitch=angles(s.rig,p.D,p.P,p.root,target,eyes)
    if partner:
        weight=np.array(partner["blend"])
        point=np.broadcast_to(partner["point"],(p.F,3))
        y,z=angles(s.rig,p.D,p.P,p.root,point,eyes)
        yaw=yaw*(1-weight)+y*weight
        pitch=pitch*(1-weight)+z*weight
    limit=strength(s.marks)
    outside=(np.abs(yaw)>limit.eye_yaw)|(np.abs(pitch)>limit.eye_pitch)
    yaw=np.clip(yaw,-limit.eye_yaw,limit.eye_yaw)
    pitch=np.clip(pitch,-limit.eye_pitch,limit.eye_pitch)
    keys=look_keys(yaw,pitch,s.marks)
    on=ss5(e["見る"],min(e["手を伸ばす"],e["見る"]+lead),t)-ss5(e["離す"],e["手を戻す"],t)
    p.w=p.w.copy()
    for k,v in keys.items():
        p.w[k]=p.w.get(k,0.)*(1-on)+np.clip(v,0,1)*on
    # この演出を選んだ場合だけ、決めの前後で瞬きを抑える。
    for k in ("eyeBlinkLeft","eyeBlinkRight"):
        if k in p.w and (direction is None or direction.blink):
            p.w[k]=p.w[k]*ss5(1,max(3,lead),abs(t-key))
    return dict(target=mode,start_frame=e["見る"],destination_from=start if mode=="置き先" else None,
                lead_frames=key-start if mode=="置き先" else 0,
                limited_frames=np.flatnonzero(outside & (on>0)).tolist(),
                eye_yaw_deg=yaw.round(3).tolist(),eye_pitch_deg=pitch.round(3).tolist())



def tables(s):
    """直立した道具の初期底面を支える水平な箱。静止・軸平行の天板だけを補正。"""
    origin=s.tool["frames"][0,1:4]
    for obj in s.world.objects:
        if obj is s.tool or obj.get("keys") or obj["type"]!="asset":
            continue
        for name,start,end in obj["spans"]:
            part=s.world.track_parts[name]
            v=part.V[start:end]
            lo,hi=v.min(0),v.max(0)
            if (abs(origin[2]-hi[2])>mm_to_m(1) or (origin[:2]<lo[:2]).any()
                    or (origin[:2]>hi[:2]).any()):
                continue
            tri=part.T[(part.T>=start).all(1)&(part.T<end).all(1)]-start
            if len(tri)!=12 or len(np.unique(v.round(6),axis=0))!=8:
                continue
            if not (np.isclose(v,lo)|np.isclose(v,hi)).all():
                continue
            if not (np.ptp(v[tri],axis=1)<1e-6).any(1).all():
                continue
            yield obj["key"],v,tri,lo,hi


def cloth_delta(v,lo,hi):
    """手前の縁を回り込むように袖を逃がす。角に全頂点を貼り付けない。"""
    from .tools import ss5
    gap=mm_to_m(14)
    width=mm_to_m(24)
    y=v[:,1]-hi[1]
    z=v[:,2]-hi[2]
    d=np.maximum(y,z)
    shift=width*np.logaddexp(0,(gap-d)/width)
    shift*=1-ss5(.03,.12,d)
    shift*=ss5(lo[0]-.08,lo[0],v[:,0])*(1-ss5(hi[0],hi[0]+.08,v[:,0]))
    shift*=ss5(lo[1]-.06,lo[1],v[:,1])*ss5(lo[2]-.12,lo[2]-.02,v[:,2])
    return np.column_stack([np.zeros(len(y)),shift,shift])


def sleeve(s,p):
    """天板と袖の交差を確認。補正を逆スキニングし、実際の再変形後に再判定。"""
    from ..quality.cross import crossing
    from scipy.ndimage import maximum_filter1d
    board=list(tables(s))
    if len(board)!=1:
        return dict(checked=False,reason="対応する天板を1つに絞れません")
    key,points,tri,lo,hi=board[0]
    # 前方が-Yの人物が、手前の縁から向こうへ手を伸ばす場合。
    if not np.all(p.P[s.rig.i["Pelvis"]]@p.root[0,1,:3]+p.root[:,1,3]>hi[1]):
        return dict(checked=False,reason="人物の手前にある天板のみ対応")
    parts=[audit.Surface(v,s.rig,s.scale) for v in s.base.parts.values()
           if "sleeve" in v.name.lower() and v.W and len(v.T)]
    if not parts:
        return dict(checked=False,reason="袖の部品がありません")
    drivers={k:np.broadcast_to(np.ravel(v),(p.F,)) for k,v in s.base.drive(p.D).items()}
    result=[]
    p.w=p.w.copy()
    for sf in parts:
        part=sf.part
        before=[]
        after=[]
        corrected={}
        created=set()
        new_bad=[]
        for shot,(a,n) in zip(p.shots,film.shot_frames(p.shots,p.fps)):
            for f in range(a,a+n):
                M,w=audit.frame_data(s,p,shot,f,drivers)
                v=sf.vertices(M,w)
                if len(crossing(v,sf.tri,points,tri)["i"]):
                    before.append(f)
            mask=np.isin(np.arange(a,a+n),before)
            if not mask.any():
                continue
            blend=maximum_filter1d(mask.astype(float),3)
            blend=np.maximum(blend,.5*maximum_filter1d(mask.astype(float),5))
            for j in np.flatnonzero(blend):
                f=a+int(j)
                M,w=audit.frame_data(s,p,shot,f,drivers)
                v=sf.vertices(M,w)
                delta=cloth_delta(v,lo,hi)*blend[j]
                # 元から細い三角では3頂点を同じだけ移動。隣の面も再検査する。
                _,ra,rs=sf.measure(v)
                for _ in range(8):
                    _,da,ds=sf.measure(v+delta)
                    bad=((da<.1)&(da<ra-1e-5))|((ds>2.5)&(ds>rs+1e-5))
                    if not bad.any():
                        break
                    tri_bad=sf.tri[bad]
                    largest=delta[tri_bad].max(axis=1)
                    np.maximum.at(delta,tri_bad,largest[:,None,:])
                active=(delta[:,2]>1e-6)&~sf.unbound
                A=(sf.weights[active]@M.reshape(len(M),12)).reshape(-1,3,4)[:,:,:3]
                local=np.zeros_like(part.V)
                local[active]=np.linalg.solve(A,delta[active,:,None])[:,:,0]
                name=f'AFXF_MP06_{p.report["performance"]["style"]}_{f}_{part.name}'
                # 同じ場面で別の案を試しても、前案のキーを書き換えない。
                key_base=name
                variant=0
                while name in part.keys and not np.array_equal(part.keys[name],local):
                    variant+=1
                    name=f"{key_base}_{variant}"
                if name not in part.keys:
                    # Base.face はキーの数で顔を選ぶ。コマごとの補正が増えても、顔を袖と取り違えない。
                    s.base.info.setdefault("face",s.base.face.name)
                    part.keys[name]=local
                    created.add(name)
                x=sf.vertices(M,{**w,name:1.})
                if len(crossing(x,sf.tri,points,tri)["i"]):
                    after.append(f)
                _,da,ds=sf.measure(x)
                bad=((da<.1)&(da<ra-1e-4))|((ds>2.5)&(ds>rs+1e-4))
                if bad.any():
                    new_bad.append(dict(frame=f,faces=int(bad.sum())))
                corrected[name]=f
        accept=bool(before and not after and not new_bad)
        for name,f in corrected.items():
            if accept:
                p.w[name]=np.zeros(p.F)
                p.w[name][f]=1.
            elif name in created:
                del part.keys[name]
        result.append(dict(part=part.name,before=before,trial=after,after=after if accept else before,
                           applied=accept,worse=new_bad))
    return dict(checked=True,table=key,parts=result)



def feet(s,p,timeline):
    from ..world.sole_fit import sole
    results={}
    for sd in "LR":
        foot,toe=sole(s.base,sd)
        f,t=[s.rig.i[k+"."+sd] for k in ("Foot","Toes")]
        pts=p.P[f,:,None]+foot@p.D[f].transpose(0,2,1)+toe@p.D[t].transpose(0,2,1)
        pts=pts@p.root[:,:3,:3].transpose(0,2,1)+p.root[:,None,:3,3]
        support=[i for i,row in enumerate(timeline) if sd in row["feet"]]
        heights=[]
        for i in support:
            v=pts[i]
            heights.append(float(m_to_mm(np.min(v[:,2]-s.world.height(v[:,0],v[:,1])))))
        results[sd]=dict(frames=len(support),min_mm=min(heights,default=None),max_mm=max(heights,default=None))
    return results


def run(s,p,focus=None,accent=()):
    """許可した加速は記録する。接触と変形の検査は一切除外しない。"""
    from .intent import Direction
    direction=focus if isinstance(focus,Direction) else None
    if direction:
        focus=direction.target
        info=direction.info
        actual=p.report["grasp"]["events"]
        if (info["fps"]!=p.fps or info["settings"]!=p.report["performance"]["settings"]
            or actual["見る"]!=info["reaction_frame"] or actual["持ち上げる"]!=info["key_frame"]
            or any(actual[k]!=v for k,v in info["fixed"].items())):
            raise ValueError("演技指示と実際の動作・時刻が一致しません")
    if focus not in (None,"手元","置き先"):
        raise ValueError("注目先は手元または置き先を指定")
    if p is not s.current:
        raise ValueError("現在の道具の軌道と同じ演技を指定してください")
    if any(not (type(a) is type(b) is int and 0<=a<=b<p.F) for a,b in accent):
        raise ValueError("加速の許可は出力範囲内の開始・終了コマで指定してください")
    partner=None
    if direction and "partner" in info:
        from .intent import glance
        p,partner=glance(s,p,info["partner"])
    if chains(s.base):
        trial,detail=safe_swing(s,p)
    else:   # 髪・布の骨列がない体（素体だけの試験など）。揺れは未測定
        trial,detail=copy(p),dict(solver=None,tips=[],trials={},reason="揺れを計算できる髪・布の骨列がありません")
    trial.report=deepcopy(p.report)
    r=trial.report["performance"]
    focus_report=attention(s,trial,focus,direction=direction,partner=partner) if focus else None
    if direction:
        r["intent"]=dict(info,attention=focus_report,partner=partner)
    timeline=support(s,trial)
    sole=feet(s,trial,timeline)
    cloth=sleeve(s,trial)
    contact=cup_contact.measure(s,trial,s.hand,s.instruction)
    moving={b for c in chains(s.base) for b in c["bones"]}
    protected=[i for i,k in enumerate(s.rig.names) if k not in moving]
    locked=all(np.array_equal(x[protected],y[protected]) for x,y in ((p.D,trial.D),(p.P,trial.P)))
    surfaces=[audit.Surface(v,s.rig,s.scale) for v in s.base.parts.values() if len(v.T)]
    events=audit.scan(s,trial,surfaces)
    bones=[v for v in events if v.get("bone")]
    high=[]
    for a,n in film.shot_frames(p.shots,p.fps):
        path=s.tool["frames"][a:a+n,1:4]
        values=np.linalg.norm(acc(path,1/p.fps),axis=1)
        high.extend(dict(frame=a+int(j),m_s2=float(values[j]),
                         allowed=any(x<=a+j<=y for x,y in accent)) for j in np.flatnonzero(values>G9))
    checks=dict(protected=locked,grip=contact["ok"],bones=not bones,
                secondary=all(x["gain"]>0 for x in detail["tips"]) if detail["tips"] else None,
                sleeve=not any(v["after"] for v in cloth["parts"]) if cloth["checked"] else None,
                support=all(x["outside_mm"] is not None and x["outside_mm"]<=0 for x in timeline),
                floor=any(q["frames"] for q in sole.values()) and all(
                    q["frames"]==0 or max(abs(q["min_mm"]),abs(q["max_mm"]))<=2 for q in sole.values()))
    trial.report["retake"]=dict(checks=checks,swing=detail,support=timeline,feet=sole,
            contact=contact,sleeve=cloth,events=events,attention=focus_report,acceleration=high,
            allowed=list(accent),frames_checked=p.F,
            needs_review=bool(events or not cloth["checked"] or any(not x["allowed"] for x in high)
                              or not all(checks.values())))
    r["contact"]=contact
    r["bone_events"]=bones
    # 袖が無いモデルなどは未測定と明記し、他の拘束が通れば確認用出力を許可。
    r["ok"]=r["ok"] and all(v is not False for v in checks.values())
    s.current=trial
    return trial

