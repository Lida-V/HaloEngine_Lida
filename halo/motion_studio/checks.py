# Copyright (c) 2026 Lida
"""MP23・24 共通。1人分の最終姿勢を同じ物差しで調べ、検査ごとに 正常・注意・故障・未測定・対象外 を返す。

どの検査も、部位（骨または部品）と、最初・最後・最悪のコマを付ける。測れなかった検査は理由を書き、正常に数えない。
"""
import numpy as np
from .. import film
from ..core.coords import m_to_mm
from ..move import audit,body
from ..move.shape import of
from ..move.tools import G9,runs
from . import contact,ground,joints

OK,NOTE,BAD,NONE,OUT = "正常","注意","故障","未測定","対象外"
ORDER = ["骨の対応","骨の長さ","逆曲げ","可動範囲","急な動き","足の高さ","足の滑り","体の支え","手の到達","面の破綻","髪・布の揺れ","体の作り"]
FOOT_BAD_MM = 8.        # MP17 が動かせる上限と同じ
SUPPORT_MM,SUPPORT_BAD_MM,SUPPORT_S = 30.,60.,.1    # 30mm は move/check.py と同じ。60mm・0.1秒は【仮】
ALWAYS = .9             # この割合以上のコマで出る面の破綻は、動きではなく体の作りの問題とみなす【仮】
FACES = 30              # 同時にこの数を超える面が壊れたら故障、それ以下は注意【仮】。細かい直しは MP22・MP25


def result(events=(),reason=None,state=None,**extra):
    events = sorted(events,key=lambda e:(e["frame"],e["first"]))
    if state is None:
        grades = {e["grade"] for e in events}
        state = BAD if BAD in grades else NOTE if grades else OK
    return dict(state=state,events=events,**({} if reason is None else dict(reason=reason)),**extra)


def cuts(p):
    return [(k,int(a),int(n)) for k,(a,n) in enumerate(film.shot_frames(p.shots,p.fps))]


def touching(p):
    src = np.clip(np.rint(film.clock(p.shots,p.fps)).astype(int),0,p.F-1)
    return {sd:np.asarray(p.touch[sd],bool)[src] for sd in "LR"}


def skeleton(s,p):
    """骨だけで分かる検査。1体・5秒で0.1秒ほどなので、直しの案ごとに呼べる。"""
    lost = joints.missing(s.rig)
    if lost:
        text = "骨がありません "+"・".join(lost)
        return {"骨の対応":result(state=NONE,reason=text),**{k:result(state=NONE,reason=text) for k in ORDER[1:5]}}
    touch = touching(p)
    pitch = of(s.rig).pitch
    turned,moved,length = [],[],[]
    for _,a,n in cuts(p):
        sl = slice(a,a+n)
        turned += joints.out_of_range(s.rig,p.D[:,sl],{k:v[sl] for k,v in touch.items()},pitch,a)
        moved += joints.spins(s.rig,p.D[:,sl],p.P[:,sl],s.scale,p.fps,a)
        length += joints.lengths(s.rig,p.P[:,sl],s.scale,a)
    for e in turned:
        e.update(unit="度",text=f"{e['joint']} {e['value']:g}度（範囲の端 {e['limit']:g}{'【仮】' if e['provisional'] else ''}）")
    word = dict(spin="前後のコマから外れて{v:g}度回る",pop="1コマで{v:g}度入れ替わる",fast="1コマで{v:g}度回る（速すぎる）",jump="前後のコマから{v:g}mm跳ぶ")
    for e in moved:
        v = e.get("degrees",e.get("mm"))
        e.update(grade=BAD,value=v,unit="mm" if "mm" in e else "度",text=e["joint"]+" "+word[e["kind"]].format(v=v))
    for e in length:
        e.update(grade=BAD,value=e["mm"],unit="mm",text=f"{e['joint']} までの骨の長さが {e['mm']:+g}mm 変わる")
    return {"骨の対応":result(bones=len(s.rig.names)),"骨の長さ":result(length),
            "逆曲げ":result([e for e in turned if e["kind"]=="reverse"]),
            "可動範囲":result([e for e in turned if e["kind"]!="reverse"]),"急な動き":result(moved)}


def feet(s,p,rows,trace=None):
    """靴底の高さと滑り。trace は contact.trace の結果（あれば使い回す）。"""
    if trace is None:
        trace = contact.trace(s,p,rows)
    height,none = [],[]
    for sd in "LR":
        gap = np.array([q[sd]["gap_mm"] if sd in q and q[sd]["support"] else np.nan for q in trace])
        if np.isnan(gap).all():
            none.append(sd)
            continue
        size = np.nan_to_num(np.abs(gap))
        for _,a,n in cuts(p):
            for i,j in runs(size[a:a+n]>contact.LIMIT_MM):
                f = a+i+int(size[a+i:a+j].argmax())
                height.append(dict(kind="float" if gap[f]>0 else "sink",bone="Foot."+sd,first=int(a+i),last=int(a+j-1),frame=int(f),
                    value=round(float(gap[f]),3),limit=contact.LIMIT_MM,unit="mm",grade=BAD if size[f]>FOOT_BAD_MM else NOTE,
                    text=f"足首.{sd} の靴底が床から {gap[f]:+.1f}mm"))
    track = ground.steps(s,p,rows)
    slip = ground.slips(track,p.fps)
    for e in slip:
        e.update(grade=BAD,text=f"足首.{e['bone'][-1]} 着いた足が {e['value']:g}{e['unit']} 滑る")
    if len(none)==2:
        why = "足が着くコマがない、または足の面がない"
        return {"足の高さ":result(state=NONE,reason=why),"足の滑り":result(state=NONE,reason=why)},track
    # 片足だけの未測定は、測れた側の結果に書き添える
    extra = dict(not_measured=[f"足首.{sd}" for sd in none]) if none else {}
    return {"足の高さ":result(height,**extra),"足の滑り":result(slip,**extra)},track


def balance(s,p):
    """床を押す力の中心が、着いている足の範囲からどれだけ外へ出るか。"""
    if getattr(p,"daily",None):             # MP29。座面と手も支えに数える
        from ..daily.studio import outside
        out = outside(s,p)
    elif getattr(s,"tool",None) is not None and "grasp" in p.report:
        from ..move.retake import support
        out = np.array([np.nan if q["outside_mm"] is None else q["outside_mm"] for q in support(s,p)])
    else:
        model = body.Body(s.rig,s.scale)
        z = s.rig.i["Pelvis"]
        touch = touching(p)
        out = np.full(p.F,np.nan)
        for _,a,n in cuts(p):
            if n<5:
                continue
            sl = slice(a,a+n)
            st = model.state(dict(zip(s.rig.names,p.D[:,sl])),p.P[z,sl]-s.rig.H[z],1/p.fps)
            pts,on = body.support(model,st,{k:v[sl] for k,v in touch.items()})
            center,acc = body.zmp(st,model,1/p.fps)
            valid = on.any(1) & (acc[:,2]+G9>.35*G9)
            out[sl] = np.where(valid,m_to_mm(body.outside(center,pts,on)),np.nan)
    for _,a,n in cuts(p):       # 両端は加速度を隣から写した値
        out[a:a+min(2,n)] = out[max(a,a+n-2):a+n] = np.nan
    if np.isnan(out).all():
        return result(state=NONE,reason="足で支えるコマがない、またはカットが5コマ未満")
    events = []
    least = max(2,int(round(SUPPORT_S*p.fps)))
    for _,a,n in cuts(p):
        v = np.nan_to_num(out[a:a+n],nan=-1.)
        for i,j in runs(v>SUPPORT_MM):
            if j-i>=least:
                f = i+int(v[i:j].argmax())
                deep = np.sort(v[i:j])[-least]      # 続いた高さで決める
                events.append(dict(kind="support",bone="Spine",first=int(a+i),last=int(a+j-1),frame=int(a+f),value=round(float(v[f]),1),
                    limit=SUPPORT_MM,unit="mm",grade=BAD if deep>SUPPORT_BAD_MM else NOTE,text=f"体を支える点が足の外へ {v[f]:.0f}mm"))
    return result(events,measured=int(np.isfinite(out).sum()))


def reach(s,p):
    """道具を握る課題だけ。変形後の手の面から測る。"""
    if getattr(s,"tool",None) is None or "grasp" not in p.report:
        return result(state=OUT,reason="物を持つ課題ではない")
    from ..move import cup_contact as cup
    if getattr(p,"daily",None):             # MP29。物は手と一緒に回るので、物の向きに合わせて測る
        from ..daily.check import grip
        m = grip(s,p,full=True)
    else:
        m = cup.measure(s,p,s.hand,s.instruction)
    e = p.report["grasp"]["events"]
    a,b = e["握る"],e["置く"]
    gap = np.array([m["gap_mm"][k] for k in ("Hand","Thumb","Index")])[:,a:b+1]
    # 指を回し込む前の掌は離れていてよい。親指と、いちばん近い指が2mm以内かを見る
    far = np.maximum(np.abs(gap[1]),np.abs(np.array([m["gap_mm"][k] for k in cup.DIGITS[1:]])[:,a:b+1]).min(0))
    bone = "Hand."+p.report["grasp"]["side"]
    events = []
    for i,j in runs(far>2.):
        f = a+i+int(far[i:j].argmax())
        events.append(dict(kind="reach",bone=bone,first=int(a+i),last=int(a+j-1),frame=int(f),value=round(float(far[f-a]),2),limit=2.,
                           unit="mm",grade=BAD,text=f"手首.{bone[-1]} 指先が物から {far[f-a]:.1f}mm 離れる"))
    if not m["ok"] and not events:
        f = m["worst"]["frame"]
        events.append(dict(kind="grip",bone=bone,first=a,last=b,frame=int(np.clip(f,a,b)),value=round(m["max_depth_mm"],2),limit=1.,unit="mm",
            grade=NOTE,text=f"握りの確認 向かい合い {m['min_opposition_deg']:.0f}度・深さ {m['max_depth_mm']:.2f}mm・ずれ {m['max_drift_mm'] or 0:.2f}mm"))
    return result(events,max_gap_mm=round(float(far.max()),3),frames=b-a+1)


def still(s,p,event,cache):
    """同じ表情のまま休止の姿勢へ戻しても壊れる面か。まばたき等で出る物を、動きの故障と分ける。"""
    if event["kind"]=="vertex":
        return False
    name,f = event["part"],event["frame"]
    if name not in cache:
        cache[name] = audit.Surface(s.base.parts[name],s.rig,s.scale)
    sf = cache[name]
    M = np.zeros((len(s.rig.names),3,4))
    M[:,:,:3] = np.eye(3)*s.scale
    _,area,length = sf.measure(sf.vertices(M,film.frame_of(p.w,f)))
    k = int(np.searchsorted(sf.faces,event["face"]))
    return bool(area[k]<.1 if event["kind"]=="collapse" else length[k]>2.5)


def surfaces(s,p,found):
    """MP01 の面の検査を部品ごとの区間にまとめる。戻り値 (動きで壊れる面, 動きによらない面)"""
    if found is None:
        none = result(state=NONE,reason="面の検査（audit）を選んでいない")
        return none,dict(none)
    groups,cache = {},{}
    for e in found:
        if "part" in e:
            groups.setdefault((e["part"],e["kind"]),[]).append(e)
    word = dict(collapse="面がつぶれる",stretch="面が伸びる",vertex="点が跳ぶ")
    moved,built = [],[]
    for (part,kind),rows in groups.items():
        always = len({e["frame"] for e in rows})>=ALWAYS*p.F
        hit = np.zeros(p.F,bool)
        hit[[e["frame"] for e in rows]] = True
        for a,b in ([(0,p.F)] if always else runs(hit)):
            near = [e for e in rows if a<=e["frame"]<b]
            w = max(near,key=lambda e:(1-e["ratio"] if kind=="collapse" else e.get("ratio",e.get("mm",0))))
            why = "全コマ" if always else "表情" if still(s,p,w,cache) else None
            count = max(e["count"] for e in near)
            (built if why else moved).append(dict(kind=kind,part=part,first=int(a),last=int(b-1),frame=int(w["frame"]),value=w.get("ratio",w.get("mm")),
                unit="mm" if kind=="vertex" else "倍",count=count,grade=BAD if kind=="vertex" or count>FACES and not why else NOTE,
                **{k:w[k] for k in ("face","vertex") if k in w},text=f"{part} {word[kind]} {count}面"+(f"（{why}で出る）" if why else "")))
    return result(moved),result(built)


def swing(s,p):
    from ..move.retake import chains
    n = len(chains(s.base))
    if n:
        return result(chains=n)
    c = s.spec["character"]
    if s.base.info.get("made_by")!="halo.body" or c["hair"]["style"]!="none" or c["outfit"]["type"]!="none":
        return result(state=NONE,reason="髪・布の揺れを解く骨の列が見つからない体")
    return result(state=OUT,reason="髪も布もない体")


def judge(s,p,rows,*,found=None,trace=None):
    """全部の検査。found は audit の after、trace は contact.trace。戻り値 ({検査: 結果}, 足の動き)"""
    out = skeleton(s,p)
    foot,track = feet(s,p,rows,trace)
    out |= foot
    blocked = out["骨の対応"]["state"]==NONE
    out["体の支え"] = result(state=NONE,reason=out["骨の対応"]["reason"]) if blocked else balance(s,p)
    out["手の到達"] = reach(s,p)
    out["面の破綻"],out["体の作り"] = surfaces(s,p,found)
    out["髪・布の揺れ"] = swing(s,p)
    return {k:out[k] for k in ORDER},track


def overall(found):
    """未測定が残っていれば、故障がなくても正常とは言わない。動きによらない「体の作り」は、動きの合否に入れない。"""
    states = [v["state"] for k,v in found.items() if k!="体の作り"]
    return BAD if BAD in states else NONE if NONE in states else NOTE if NOTE in states else OK


def key(name,e):
    return name,e["kind"],e.get("joint") or e.get("bone") or e["part"]


def worse(before,after,slack=1.02):
    """直した後に、新しく出た・重くなった物。同じ検査・部位で、コマが重なる物どうしを比べる。"""
    bad = []
    for name,now in after.items():
        old = before.get(name,{"events":[],"state":NONE})
        if now["state"]==NONE and old["state"]!=NONE:
            bad.append(dict(check=name,text="直した後に測れなくなった"))
            continue
        for e in now["events"]:
            same = [q for q in old["events"] if key(name,q)==key(name,e) and q["first"]<=e["last"]+1 and e["first"]<=q["last"]+1]
            size = lambda q:abs(q["over"]) if "over" in q else (1-q["value"] if q["kind"]=="collapse" else abs(q["value"]))
            if not same:
                bad.append(dict(e,check=name,change="新しく出た"))
            elif size(e)>max(map(size,same))*slack+1e-3 or e["last"]-e["first"]>sum(q["last"]-q["first"]+1 for q in same)+1:
                bad.append(dict(e,check=name,change="重くなった",before=max(map(size,same))))
    return bad


def serious(e):
    """直しを棄却するほどの悪化か。注意どうしの小さな増減（床との数mmの差など）では戻さない【仮】"""
    if e.get("grade",BAD)==BAD:
        return True
    if "over" in e:
        return e["over"]>10.
    if e["kind"] in ("float","sink"):
        return abs(e["value"])>2.5*e["limit"]      # 5mm。正常な歩きの着地でも4.9mmまで出る
    if e["kind"]=="support":
        return e["value"]>1.5*e["limit"]
    return True


def veto(before,after):
    return [e for e in worse(before,after) if serious(e)]
