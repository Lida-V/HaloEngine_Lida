"""追従撮影。前の映像と同じコマの人物の投影高に合わせて焦点距離を決める。"""
import math


TOLERANCE_PX = .5


def _ratios(values,frames):
    if (type(values) is not list or len(values)!=frames or not values
            or any(type(v) not in (int,float) or not 0<v<=1 for v in values)):
        raise ValueError("height_ratios は出力コマ数と同じ長さで、各値は0より大きく1以下の数値です")


def validate(options,frames):
    if "height_ratios" not in options:
        return
    if (options.get("full_frame") is not True or options.get("fixed")
            or (options.get("front") is True)==(options.get("rear_follow") is True)
            or options.get("motion","walk") not in ("walk","run")):
        raise ValueError("人物の大きさを合わせるには、全身検査と歩行・走行の正面または後方追従が必要です")
    _ratios(options["height_ratios"],frames)


def reference(details):
    """前の映像の全身検査から、欠落・順序違い・画面外がない場合だけ基準を取り出す。"""
    try:
        frames = details["frames"]
        start = details.get("lead_frames",0)
        view = details["full_frame"]
        rows = view["timeline"]
        if (type(frames) is not int or not 1<=frames<=720 or details["fps"]!=24
                or type(start) is not int or start<0 or details["outside_frames"]!={}
                or view["checked"] is not True or view["outside"]!=[] or view["frames"]!=frames
                or type(rows) is not list or len(rows)!=frames):
            raise ValueError
        heights = [row["height_ratio"] for row in rows]
        _ratios(heights,frames)
        for i,row in enumerate(rows):
            bounds = row["bounds"]
            if (type(row["frame"]) is not int or row["frame"]!=i
                    or type(row["source_frame"]) is not int or row["source_frame"]!=i+start
                    or row["outside_vertices"]!=0 or row["behind"]!=0 or row["outside_parts"]!={}
                    or type(bounds) is not list or len(bounds)!=4
                    or any(type(n) not in (int,float) or not 0<=n<=1 for n in bounds)
                    or bounds[0]>=bounds[2] or bounds[1]>=bounds[3]
                    or not math.isclose(bounds[3]-bounds[1],heights[i],abs_tol=1e-9)):
                raise ValueError
        return heights
    except (AttributeError,KeyError,TypeError,ValueError) as exc:
        raise ValueError("基準にする映像の全コマで、人物の画面内の大きさを確認できません") from exc


def apply(stage,motion,start,targets):
    """視点と向きが同じなら、透視投影後の上下端の差は焦点距離に比例する。"""
    import numpy as np
    from . import scene_framing
    _ratios(targets,motion.F-start)
    view = scene_framing.evaluate(stage,motion,start)
    if not view["checked"]:
        raise ValueError("焦点距離の調整前に人物の大きさを確認できません "+view["error"])
    original = [row["height_ratio"] for row in view["timeline"]]
    if None in original:
        raise ValueError("カメラの後ろに人物の頂点があるため大きさを合わせられません")
    camera, = motion.cams
    lens = camera.lens[start:]*np.asarray(targets)/np.asarray(original)
    if not np.all((8<=lens)&(lens<=400)):
        raise ValueError("人物の大きさを合わせる焦点距離が8〜400 mmの範囲を外れます")
    camera.lens[start:] = lens
    return original


def verify(view,camera,start,height,targets,original):
    """描画後の再投影で全コマを照合。計算したレンズ値だけでは合格にしない。"""
    report = dict(checked=False,ok=False,frames=len(targets),tolerance_px=TOLERANCE_PX,
                  lens_mm=camera.lens[start:].tolist(),target_ratios=targets,
                  unadjusted_ratios=original)
    if not view["checked"] or view["frames"]!=len(targets):
        return report
    actual = [row["height_ratio"] for row in view["timeline"]]
    if None in actual:
        return report
    errors = [abs(a-b) for a,b in zip(actual,targets,strict=True)]
    peak = max(errors)
    return dict(report,checked=True,ok=not view["outside"] and peak*height<=TOLERANCE_PX,
                max_error_ratio=peak,max_error_px=peak*height,max_error_frame=errors.index(peak))
