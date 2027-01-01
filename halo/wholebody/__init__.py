# Copyright (c) 2027 Lida
"""制作時の全身計算。元の姿勢には書き込まない。"""
from .solve import Body
from .diagnostics import diagnose, transfer


def simulate(rig, scale, D, P, touch, fps, *, free_hands=(), held=None,
             mass=None, strong=1., rate=None, finger_guard=(), grips=None, between_hands=False, carry=None, catch=None, **options):
    """1カット。遊手だけ free_hands に L/R で指定。結果の G, pelvis は rig.fk に渡せる。"""
    import numpy as np
    from .digits import respond
    if not 0 < fps < np.inf:
        raise ValueError("コマ数は正の有限値です")
    free = set(free_hands)
    if not free.issubset({"L","R"}):
        raise ValueError("遊手は L または R です")
    guard = set(finger_guard)
    grips = dict(grips or {})
    if not (guard|set(grips)).issubset({"L","R"}) or free.intersection(grips):
        raise ValueError("左右の手を指定し、握る手は遊手から外してください")
    busy = set(held or {})
    for key in ("extra","push","firm"):
        rows = list(options.get(key) or ())
        options[key] = rows
        busy.update(row[1 if key=="firm" else 0] for row in rows)
    if any("Hand."+side in busy for side in free):
        raise ValueError("物を持つ手、支持する手、固定した手は遊手にできません")
    receiving = set()
    if catch is not None:
        if not isinstance(catch,dict) or catch.get("side") not in ("L","R") or "surface" not in catch:
            raise ValueError("受け止めには side と surface を指定してください")
        receiving.add(catch["side"])
        if carry is not None or grips or receiving & free or "Hand."+catch["side"] in busy:
            raise ValueError("受ける手は遊手・固定・荷重から外し、同じカットの把持物は1つにしてください")
    if options.get("touches"):
        from .reaction import segment
        options["touches"] = tuple(options["touches"])
        if any(segment(t.source)=="Hand."+side for t in options["touches"] for side in free|guard|set(grips)|receiving):
            raise ValueError("胸の接触を解く手は遊手・把持・指の補正から外してください")
    man = Body(rig,scale,mass,strong,held)
    from .grip import grasp, separate
    from .payload import Payload
    loads,poses = {},{}
    for side,spec in grips.items():
        kw = dict(spec)
        load = kw.pop("load",None)
        name = "Hand."+side
        if carry is not None and load is not None:
            raise ValueError("共通の棒に単独の荷重は追加できません")
        if load is not None or carry is not None:
            if name in man.held:
                raise ValueError("同じ手で held と把持物の load は併用できません")
            kw.setdefault("seat",True)
        # 握りは手首基準で一度だけ求める。全身の求解後に新しい手首へ戻す。
        wrist = np.asarray(D)[rig.i[name]]
        rest = np.broadcast_to(np.eye(3),wrist.shape)
        pose,report = grasp(rig,{name:rest},scale,side,**kw)
        poses[side] = pose,report
        if load is not None:
            loads[side] = Payload(man.b,side,report,kw["close"],wrist,**load)
    carried = None
    if carry is not None:
        from .carry import Carried
        carried = Carried(man.b,np.asarray(D),np.asarray(P),poses,grips,fps,carry)
    if catch is not None:
        from .catch import Catch
        carried = Catch(man.b,np.asarray(D),np.asarray(P),fps,**catch)
        poses[catch["side"]] = carried.pose
    x = man.solve(D,P,touch,1/fps,rate=fps if rate is None else rate,carried=carried,
                  payloads=tuple(loads.values()),**options)
    _,points = rig.fk(x.G,x.pelvis)
    x.free_fingers = [side for side in sorted(free) if respond(rig,x.G,points,scale,x.dt,side)]
    x.finger_contact = {}
    for side in sorted(guard|set(poses)):
        if side in poses:
            pose,q = poses[side]
            name = "Hand."+side
            for n,R in pose.items():
                if n!=name:
                    x.G[n] = x.G[name]@R
            if side in loads:
                data = q["load"] = loads[side].report(x)
                q["review"] = sorted(set(q["review"]+data["limited"]+data["slip_risk"]))
            x.finger_contact[side] = q
        else:
            x.G,x.finger_contact[side] = separate(rig,x.G,scale,side)
    x.carry = carried.report(x) if carry is not None else None
    x.catch = carried.report(x) if catch is not None else None
    x.between_hands = None
    if between_hands:
        from .opposing import opposing
        movable = {s for s in guard if s not in poses and "Hand."+s not in busy}
        pad = {s:poses[s][1]["glove_mm"]*.001 for s in grips}
        x.G,x.between_hands = opposing(rig,x.G,points,scale,movable,padding=pad)
    return x


def variant(base, scale, motion, fps, *, free_hands=(), **options):
    """揺れを付ける前の単一カットから別案を返す。持ち物や複数カットは自動変換しない。"""
    from .. import move
    if len(motion.cuts)!=1 or motion.cuts[0]!=(0,motion.D.shape[1]):
        raise ValueError("単一カットの Motion を渡してください")
    if any(p is not None for p in (*motion.props,*motion.balls)):
        raise ValueError("持ち物や球は接触条件を指定して simulate で計算してください")
    if motion.report.get("sway"):
        raise ValueError("揺れを加える前の Motion（do_sway=False）が必要です")
    rig = base.rig
    rig.shape = move.shape.measure(rig,base)
    x = simulate(rig,scale,motion.D,motion.P,motion.touch,fps,free_hands=free_hands,**options)
    D,P = rig.fk(x.G,x.pelvis)
    keys = dict(motion.keys)
    keys.update(move.knees(rig,D,base))
    check = diagnose(x)
    report = dict(motion.report)
    report["source_shots"] = report.get("shots",[])
    report["wholebody"] = check
    # 元の脚の数値や合否を、別案の検査として転記しない。
    report["ok"] = False
    report["shots"] = [dict(motion="wholebody",seconds=len(x.pelvis)/fps,ok=False,
                            result="要確認",issues=list(check["review"]),numbers=check["errors"])]
    alt = move.Motion(D,P,motion.cuts,motion.touch,keys,report,motion.props,x.G,x.pelvis,
                      motion.winds,[],motion.balls)
    return alt,x
