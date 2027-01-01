"""AP08。補正の目標。部分目標と全身の検査結果は分けて保存する。"""
from math import isfinite

FACE = ("collapse","stretch")
FEET = ("sole_gap_mm","sole_step_mm")


def validate(goal):
    if goal is None:
        return
    if not isinstance(goal,dict) or not goal or set(goal)-{*FACE,*FEET,"framing","visual"}:
        raise ValueError("目標は collapse、stretch、sole_gap_mm、sole_step_mm、framing、visual から指定してください")
    for key,value in goal.items():
        if key in ("framing","visual"):
            if value is not True:
                raise ValueError(key+" には true を指定してください")
        elif key in FACE:
            if type(value) is not int or value<0:
                raise ValueError(key+" は0以上の整数です")
        elif type(value) not in (int,float) or not isfinite(value) or value<0:
            raise ValueError(key+" は0以上の有限値（mm）です")


def targets(plan,goal=None,part=None,framing_only=False):
    validate(goal)
    if part and goal and set(goal)-set(FACE):
        raise ValueError("部品指定では面のつぶれと伸びだけを目標にできます")
    if framing_only:
        if goal and set(goal)!={"framing"}:
            raise ValueError("構図だけの補正には framing を指定してください")
        goal = {"framing":True}
    d = plan["studio"]
    camera = d["video"] and plan["camera"]=="follow"
    visual = bool((goal or {}).get("visual") or (plan.get("visual") and not part and not framing_only))
    if visual and (not camera or d["protect"]):
        raise ValueError("表情の画像評価には保護のない全身追従の動画が必要です")
    if goal and "framing" in goal and not camera:
        raise ValueError("構図目標には全身追従の動画が必要です")
    if goal:
        return dict(goal,visual=True,framing=True) if visual else dict(goal)
    result = dict(collapse=0,stretch=0)
    if not part:
        result["sole_gap_mm"] = 2.
        if "gait" in d["tools"]:
            result["sole_step_mm"] = 5.
        if camera:
            result["framing"] = True
        if visual:
            result["visual"] = True
        result["technical"] = True
    return result


def measure(record,view,part=None):
    events = record["audit"]["after"]
    values = {key:sum(e["count"] for e in events if e["kind"]==key
                     and (part is None or e.get("part")==part)) for key in FACE}
    values.update({key:record["metrics"].get(key) for key in FEET})
    values["framing"] = None
    if view and not view.get("error"):
        values["framing"] = bool(view["pixels"]["ok"] and not view["outside"] and
                                 view["cuts"] and all(.78<=c["peak"]<=.90 for c in view["cuts"]))
    evaluation = (view or {}).get("visual") or {}
    if evaluation:
        values["visual"] = evaluation.get("ok")
    return values


def assess(record,view,limits,part,issues):
    values = measure(record,view,part)
    values["technical"] = not issues
    unmet = []
    for key,limit in limits.items():
        value = values[key]
        if limit is True:
            passed = value is True
        else:
            passed = type(value) in (int,float) and isfinite(value) and 0<=value<=limit
        if not passed:
            unmet.append(key)
    if record.get("glb",{}).get("main",{}).get("result")!="合格":
        unmet.append("glb")
    return dict(values=values,unmet=unmet,met=not unmet)
