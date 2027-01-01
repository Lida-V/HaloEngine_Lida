"""AP11。振り角と、書き出した演技の手首の移動・口の開きを照合。"""
import numpy as np

from ..core.coords import m_to_mm


def wave(side, edits, applied, points, replay, start, issues, *, small):
    """手を上げる移動と、上げた後の振り幅を分ける。左右軸は各コマの両肩から取る。"""
    suffix = ".R" if side=="right" else ".L"
    wrist,elbow = "Hand"+suffix,"Forearm"+suffix
    goal = next(e for e in edits if e["method"]=="goal" and e["part"]==wrist)
    first,last = goal["hold"]
    hold = slice(first,last+1)
    arm = points[wrist][hold]-points[elbow][hold]
    axis = points["UpperArm.L"][hold]-points["UpperArm.R"][hold]
    width = np.linalg.norm(axis,axis=1)
    if not np.isfinite(width).all() or np.any(width<1.e-6) or not np.isfinite(arm).all():
        raise ValueError("手振りを検査する肩・肘・手首の位置を確認できません")
    lateral = (arm*axis).sum(axis=1)/width
    lift = points[wrist][start:last+1,2].max()-points[wrist][start,2]
    result = dict(part=wrist,hold=[first,last],lift_mm=float(m_to_mm(lift)),
                  swing_mm=float(m_to_mm(np.ptp(lateral))),peak_deg={})
    if not np.isfinite(lift) or lift<=0 or result["swing_mm"]<=0:
        issues.append("手首の上昇と手を上げた後の左右の動きを確認できません")
    # 手首の回転はGLBからも前腕に対する相対角で復元。上げ下ろしの回転を含めない。
    from scipy.spatial.transform import Rotation
    joint = next(e for e in edits if e["method"]=="joint" and e["part"]==wrist)
    frames = [joint["frame"],joint["range"][1]]
    forearm = replay.matrices[frames,replay.bones.index(elbow),:3,:3]
    hand = replay.matrices[frames,replay.bones.index(wrist),:3,:3]
    full,rest = forearm.transpose(0,2,1)@hand
    wrist_angle = np.rad2deg(Rotation.from_matrix(full@rest.T).magnitude())
    if not np.isclose(wrist_angle,5. if small else 10.,atol=.05):
        issues.append(f"GLBの手首の振り角 {wrist_angle:.2f} 度が指定と一致しません")
    # 前腕には姿勢の揺れや最高点補正も重なるため、各編集単独の回転量は直接編集の記録で検査。
    for bone,angle in ((elbow,8. if small else 16.),(wrist,5. if small else 10.)):
        peak = next((r.get("peak_deg") for e,r in zip(edits,applied)
                     if e["method"]=="joint" and e["part"]==r["part"]==bone),None)
        result["peak_deg"][bone] = peak
        if peak!=angle:
            issues.append(f"{bone} の手振りの角度が {angle} 度と一致しません")
    return result


def mouth(mode, replay, cut, issues):
    """全メッシュの表情キーを対象カットの全コマで検査。未使用のキーはGLBから省かれる。"""
    start,count = cut
    keys = ("mouthSmileLeft","mouthSmileRight","jawOpen","mouthUpperUpLeft",
            "mouthUpperUpRight","mouthLowerDownLeft","mouthLowerDownRight")
    peaks = dict.fromkeys(keys,0.)
    for name,part in replay.parts.items():
        for key,track in zip(part.keys,replay.weights[name].T):
            if key not in peaks:
                continue
            values = track[start:start+count]
            if len(values)!=count or not np.isfinite(values).all() or np.any(values<0):
                raise ValueError(key+" の重みが不正です")
            peaks[key] = max(peaks[key],float(values.max()))
    if min(peaks[k] for k in keys[:2])<=.1:
        issues.append("指定したカットで左右の口角が上がっていません")
    if mode=="closed":
        if any(peaks[k]>1.e-4 for k in keys[2:]):
            issues.append("口を閉じる指定に対して顎または唇を開くキーが有効です")
    elif not .01<peaks["jawOpen"]<=.2:
        issues.append("少し口を開く指定の顎の動きが範囲外です")
    return dict(mode=mode,start=start,frames=count,peak=peaks)
