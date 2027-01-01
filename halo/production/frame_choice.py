"""追従方向と配置を固定し、画面に収まる別の位置を実測で比較する。"""
from copy import copy
import numpy as np

from . import frame_search, frame_visibility, scene_framing


# 人物が画面高の4割に届かない場合も構図を比較する。合否には使わない。
SMALL = .40


def _metrics(stage,motion,start,kinds):
    from ..film.output_match import SEEN
    body = scene_framing.evaluate(stage,motion,start)
    if not body["checked"] or body["outside"]:
        return None
    sight = frame_visibility.evaluate(stage,motion,start,kinds)
    if not sight["complete"]:
        return None
    return frame_search.visible(sight,body["min_height_ratio"],SEEN["part"])


def _rank(row,threshold,reduce_overlap=False):
    h,v = row["height"],row["visible"]
    # 依頼があるときは確認の目安を超えた後も、隠れる割合で比較する。
    if reduce_overlap:
        return v,h
    return min(1.,h/SMALL,v/threshold),min(1.,v/threshold),h


def _better(new,old,threshold,reduce_overlap=False):
    if not new or not new["complete"]:
        return False
    if new["visible"]<min(threshold,old["visible"]) or new["height"]<min(SMALL,old["height"]):
        return False
    if new["height"]<old["height"]*.96:
        return False
    if (new["low_count"]>old["low_count"] or new["low_frames"]>old["low_frames"]
            or new["minima"].keys()!=old["minima"].keys()
            or any(new["minima"][key]<min(threshold,v) for key,v in old["minima"].items())):
        return False
    if reduce_overlap:
        return new["visible"]>=old["visible"]+.01 or old["visible"]<threshold<=new["visible"]
    return (_rank(new,threshold)>_rank(old,threshold)
            and (new["visible"]>=old["visible"]+.01 or new["height"]>=old["height"]+.01
                 or old["visible"]<threshold<=new["visible"]))


def _duplicate(cam):
    trial = copy(cam)
    trial.eye,trial.view,trial.lens = cam.eye.copy(),cam.view.copy(),cam.lens.copy()
    return trial


def choose(stage,motion,start,kinds,actor,objects,front,*,reduce_overlap=False):
    """カメラだけ複製。候補を絞ってから実際の人物と配置物を全コマで再検査する。"""
    from ..film.output_match import SEEN
    from ..film.camera import ROOM
    from .world_frame import solve
    from .scene_tools import _follow_track
    original, = motion.cams
    plan = copy(motion)
    threshold = SEEN["part"]

    def candidate(side,lift):
        trial = _duplicate(original)
        trial.eye[start:] += original.view[start:,0,:3]*side
        trial.eye[start:,2] += lift
        settings = solve(trial,start,actor,objects,stage.height)
        if any(z<stage.height(x,y)+ROOM for x,y,z in trial.eye[start:]):
            raise ValueError("カメラが地面より低くなります")
        _follow_track(motion,trial,start,front=front)
        return trial,dict(settings,side_m=side,lift_m=lift)

    base,settings = candidate(0.,0.)
    plan.cams = [base]
    first = _metrics(stage,plan,start,kinds)
    selected = base
    summary = dict(baseline=first,candidates=[],selected="base",reduce_overlap=reduce_overlap)
    if first and (reduce_overlap or first["height"]<SMALL or first["visible"]<threshold):
        distance = float(np.linalg.norm(base.eye[start:]-base.point[start:],axis=1).mean())
        options = []
        for side,lift in frame_search.offsets(kinds,distance,front):
            try:
                options.append(candidate(side,lift))
            except ValueError:
                continue
        viable = []
        if options:
            for cam,row in frame_search.screen(stage,plan,start,kinds,actor,base,first,options,threshold):
                summary["candidates"].append(row)
                metrics = row["sample"]
                if metrics["height"]>=first["height"]*.90:
                    viable.append((_rank(metrics,threshold,reduce_overlap),cam,row))
        # 候補の可視率は粗い光線標本。上位案は元の構図と同じ精度で、個体別にも比較する。
        best = first
        for _,cam,row in sorted(viable,key=lambda o:o[0],reverse=True)[:3]:
            plan.cams = [cam]
            result = row["verified"] = _metrics(stage,plan,start,kinds)
            if (_better(result,first,threshold,reduce_overlap)
                    and _rank(result,threshold,reduce_overlap)>_rank(best,threshold,reduce_overlap)):
                selected,settings,best = cam,row["camera"],result
                summary.update(selected="alternative",verified=result)
    original.view[start:] = selected.view[start:]
    original.eye[start:] = selected.eye[start:]
    original.lens[start:] = selected.lens[start:]
    return dict(settings,comparison=summary)
