"""リダの挨拶で既存の仕草を保ち、腕の上げ方だけを再探索する。"""
from copy import copy,deepcopy
import numpy as np
from ..motion_studio import design,direct,session
from ..move import audit
from ..core.coords import m_to_mm


def options(edits,peak,end):
    # 既存の自由編集や反対の手は書き換えない。AP09の挨拶に限る。
    if len(edits)<3:
        raise ValueError("再調整できる手振りがありません")
    hand,arm,wrist = edits[-3:]
    side = hand.get("part","")[-1:]
    sign = 1 if side=="R" else -1
    if (side not in ("L","R") or
        [e.get("part") for e in edits[-3:]]!=["Hand."+side,"Forearm."+side,"Hand."+side] or
        [e.get("method") for e in edits[-3:]]!=["goal","joint","joint"] or
        [e.get("space") for e in edits[-3:]]!=["chest","world","world"] or
        hand.get("goal")!=[.17,-.33*sign,.21] or hand.get("swivel")!=46.*sign or
        hand.get("hold")!=[peak-2,end] or hand.get("frame")!=peak-2 or
        arm.get("turn")!=[-16.*sign,0,0] or wrist.get("turn")!=[-10.*sign,0,0] or
        arm.get("frame")!=peak or wrist.get("frame")!=peak+1 or
        [e.get("range") for e in edits[-3:]]!=[[0,end],[peak-4,end],[peak-3,end]] or
        any(set(e)-{"part","method","frame","range","space","goal","swivel","hold","turn"} for e in edits[-3:])):
        raise ValueError("対応する自動作成の挨拶がありません。既存の手の編集を保持します")
    for swivel in (48.,55.,65.):
        for forward,outward,up in ((.24,.38,.18),(.27,.39,.18),(.26,.40,.20),(.25,.41,.21)):
            choice = deepcopy(edits)
            choice[-3].update(goal=[forward,-outward*sign,up],swivel=swivel*sign,
                              frame=peak,hold=[peak,end])
            choice[-2].update(turn=[-9.*sign,0,0],range=[peak-5,end])
            choice[-1].update(turn=[-5.*sign,0,0],range=[peak-4,end])
            yield choice


def prepare(project,request,frames):
    """新規の挨拶は元の腕振りも候補に残す。表情は依頼どおりに保つ。"""
    from ..production import actor
    from ..identity import is_lida
    if not is_lida(project):
        return request,None
    compiled = actor.plan(project,request)[0]
    if compiled["changes"]:
        return request,None
    edits = request["edits"]
    result,log = select(project,compiled["studio"],edits,edits[-2]["frame"],frames-1,allow_original=True)
    return dict(request,edits=result),log


def select(project,studio,edits,peak,end,*,allow_original=False):
    choices = list(options(edits,peak,end))
    path,config,job = design.check(project,studio)
    if job["protect"] or len(job["shots"])!=1:
        raise ValueError("保護コマまたはカットを確認してください")
    stage,plans,main,_ = session.solve(path,config,job,False)
    try:
        solver = direct.Direct(stage,plans,main)
        pose = copy(plans[main])
        tip = stage.rig.i[edits[-3]["part"]]
        names = ["長手袋","手袋のしわ","腕の銀の飾り","Face.Skin"]
        surfaces = {k:audit.Surface(stage.base.parts[k],stage.rig,stage.scale)
                    for k in names if k in stage.base.parts}
        if "長手袋" not in surfaces:
            raise ValueError("長手袋を計測できません")
        def measure(trial):
            states,_,_ = solver.states(solver.check(trial))
            pose.D,pose.P,_ = states[main]
            driven = {k:np.broadcast_to(np.ravel(x),(pose.F,)) for k,x in stage.base.drive(pose.D).items()}
            counts = dict.fromkeys(surfaces,0)
            for f in range(pose.F):
                frame = audit.frame_data(stage,pose,pose.shots[0],f,driven)
                for k,sf in surfaces.items():
                    counts[k] += sum(e["count"] for e in sf.events([sf.measure(sf.vertices(*frame))],f))
            hand = pose.P[tip]*stage.scale
            accel = np.linalg.norm(np.diff(hand,n=2,axis=0),axis=1).max()*pose.fps**2
            return dict(faces=counts,peak_m_s2=float(accel),lift_mm=float(m_to_mm(hand[peak,2]-hand[0,2])))
        base = measure(edits)
        log,rank = [],[]
        for i,choice in enumerate(choices):
            try:
                row = measure(choice)
            except direct.Refused as exc:
                log.append(dict(reason=str(exc)))
                continue
            log.append(dict(row,arm=choice[-3:]))
            if (row["lift_mm"]<.85*base["lift_mm"] or row["peak_m_s2"]>=base["peak_m_s2"] or
                    any(n>base["faces"][k] for k,n in row["faces"].items())):
                continue
            rank.append((sum(n for k,n in row["faces"].items() if k!="Face.Skin"),
                         row["peak_m_s2"],row["faces"]["Face.Skin"],i))
        if not rank and allow_original:
            return edits,dict(before=base,options=log,selected=None)
        if not rank:
            raise ValueError("手首の加速度と腕の変形を両立できる案がありません")
        selected = min(rank)[-1]
        return choices[selected],dict(before=base,options=log,selected=selected)
    finally:
        if stage.R is not None:
            stage.R.clear()
