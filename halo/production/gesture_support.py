"""手振りの検査結果から、保護したコマを区別して次に試せる操作を示す。"""
from copy import deepcopy
from math import isfinite

from ..motion_studio.contact import LIMIT_MM


def summarize(job,record):
    protected = set(job["studio"].get("protect",[]))
    frames = record.get("timeline",[])
    groups = {"protected":[], "editable":[]}
    missing = 0
    for frame in frames:
        for side in ("L","R"):
            hit = (frame.get("sole") or {}).get(side)
            if not hit or "support" not in hit:
                missing += 1
                continue
            if not hit["support"]:
                continue
            gap = hit.get("gap_mm")
            if gap is None or not isfinite(gap):
                missing += 1
                continue
            key = "protected" if frame["frame"] in protected else "editable"
            groups[key].append((abs(gap),frame["frame"]))
    support = {}
    for key,values in groups.items():
        support[key] = dict(samples=len(values),max_mm=max((v for v,_ in values),default=None),
                            over_frames=sorted({i for v,i in values if v>LIMIT_MM}))
    parts = {}
    for e in record.get("audit",{}).get("after",[]):
        if "part" in e:
            parts[e["part"]] = parts.get(e["part"],0)+1
    complete = (not missing and [f["frame"] for f in frames]==list(range(record["frames"]))
                and sorted(protected)==record.get("audit",{}).get("protected",[]))
    return dict(support=support,limit_mm=LIMIT_MM,complete=complete,events_by_part=parts)


def review(source,job,record):
    """再計画できる別案だけを返す。採用や再実行は行わない。"""
    from .actor import plan
    result = summarize(job,record)
    support = result["support"]
    if not result["complete"]:
        result["reason"] = "支持足の測定または保護コマを確認できません"
        return result
    protected = set(job["studio"].get("protect",[]))
    frames = {x["frame"] for x in record.get("skin_collapses",[])}
    result["skin_frames"] = dict(protected=sorted(frames & protected),editable=sorted(frames-protected))
    if not support["editable"]["over_frames"] and support["protected"]["over_frames"]:
        result["reason"] = "支持差の超過は保護コマに限られます。保護を維持して確認してください"
    candidate = deepcopy(job["direct"])
    step = candidate["steps"][1] if candidate["operation"]=="actor.motion" else candidate
    options = step["options"]
    changes = []
    from .performance import opposite_lock
    if (support["editable"]["over_frames"] and options.get("wave")
            and "refine" not in options and not job["studio"].get("settle")):
        if "constraints" in options and not opposite_lock(options):
            result["reason"] = "手足の固定・最高点指定を保つため、支持足の自動補正は候補に含めません"
        else:
            options["refine"] = True
            changes.append("手振りと支持足")
    if frames-protected and "skin_repair" not in options and not job["studio"].get("skin_repair"):
        options["skin_repair"] = True
        changes.append("肌のつぶれ")
    if not changes:
        return result
    try:
        trial,_,_ = plan(source,candidate)
    except (OSError,ValueError) as exc:
        result["reason"] = str(exc)
        return result
    if trial["inputs"]!=job["inputs"] or trial["studio"].get("protect",[])!=job["studio"].get("protect",[]):
        result["reason"] = "原本または保護条件が変わったため再計画が必要です"
        return result
    reason = result["reason"]+"。" if "reason" in result else ""
    result.update(next_request=candidate,reason=reason+"原本と保護条件を維持して、別版で"+"、".join(changes)+"を調整できます")
    return result
