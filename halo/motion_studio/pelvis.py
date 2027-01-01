# Copyright (c) 2026 Lida
"""歩行・走行の骨盤を両脚のIKより先に調整。支持と元の姿勢を検査する。"""
from copy import deepcopy
import numpy as np
from ..move.act import check_pelvis
from .measure import timeline
from . import contact
from ..move import audit


def validate(d):
    changed = False
    for shot in d["shots"]:
        m = shot.get("motion")
        if not isinstance(m,dict) or "pelvis" not in m:
            continue
        changed |= check_pelvis(m)
    if changed and ("gait" not in d["tools"] or any(d[k] for k in
                    ("task","dialogue","acting","edits","repair","joints","weights","surface",
                     "pierce","touch"))):
        raise ValueError("骨盤調整は gait を選び、運搬・会話・他の補正と分けて試してください")
    return changed


def compare(s,a,b,protect):
    for f in protect:
        if not (np.allclose(a.P[:,f],b.P[:,f],atol=1e-6,rtol=0) and
                np.allclose(a.D[:,f],b.D[:,f],atol=1e-6,rtol=0)):
            return f"保護コマ {f} の変化"
    for j,(x,y) in enumerate(zip(a.report["shots"],b.report["shots"])):
        if y.get("reach_short_mm",0)>max(.1,x.get("reach_short_mm",0)):
            return f"カット {j} 脚の到達距離が {y['reach_short_mm']} mm不足"
        if not y.get("ok",False):
            return f"カット {j} の動作検査に不合格　"+"、".join(map(str,y.get("issues",[])))
    before,after = (contact.trace(s,p,timeline(s,p)) for p in (a,b))
    for f,(old,new) in enumerate(zip(before,after)):
        if set(old)!=set("LR") or set(new)!=set("LR"):
            return f"足裏を確認できないコマ {f}"
        for sd in "LR":
            l,r = old[sd],new[sd]
            if l["support"]!=r["support"] or l["platform"]!=r["platform"]:
                return f"{f} コマ {sd} の支持が変化"
            if r["support"] and (abs(r["gap_mm"])>max(5,abs(l["gap_mm"])) or
                                 (r["step_mm"] or 0)>max(5,l["step_mm"] or 0)):
                return f"{f} コマ {sd} の足裏が悪化"
    left,right = (audit.audit(s,p,protect=protect)[0]["after"] for p in (a,b))
    if audit.regressions(left,right):
        event = next(x for x in right if audit.regressions(left,[x]))
        where = event.get("bone",event.get("part",""))
        detail = " ".join(f"{k}={event[k]}" for k in ("face","vertex","count","degrees","mm","ratio") if k in event)
        return f'{event["frame"]} コマ {where} {event["kind"]} が悪化 {detail}'


def trial(s,m,d):
    raw = deepcopy(m["shots"])
    for shot in raw:
        if isinstance(shot.get("motion"),dict):
            shot["motion"].pop("pelvis",None)
    def solve(shots):
        return s.plan(shots,m["fps"],m["size"])
    original = solve(raw)
    candidate = solve(m["shots"])
    reason = compare(s,original,candidate,d["protect"])
    # 足跡などの場面側の状態も、採用した案で終える。
    result = solve(raw) if reason else candidate
    result.report["pelvis_trial"] = dict(applied=not reason,reason=reason)
    return result
