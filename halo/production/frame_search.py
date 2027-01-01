"""追従撮影の候補を少数のコマで絞る。採用の判定には全コマの測定を使う。"""
import numpy as np
from . import frame_visibility


def offsets(kinds,distance,front):
    """上からと低い位置の両方で横移動。実際の軌道の向きは別途全コマで検査。"""
    rocks = ((0.,.22),(-.6,.2),(.6,.2),(0.,.6),(-.8,.7),(.8,.7))
    if "tree" not in kinds:
        return (*rocks,(0.,1.),(-.5,-.3),(.5,-.3))
    # 正面は平均15度、後方は30度まで。距離に応じて横への候補幅を変える。
    reach = min(3.,distance*(.24 if front else .49))
    # 後退が不要になると距離が縮み、同じ横移動でも正面の許容角を外れ得る。
    # 近い位置でも有効な小さな変位を残す。高低差は目の高さを基準に決める。
    steps = sorted({0.,-.4,.4,-.8,.8,-reach*.5,reach*.5,-reach,reach})
    result = [(side,lift) for lift in (-.6,-.95,-1.2,-1.5) for side in steps]
    result.extend((side,.7) for side in (-.8,.8))
    result.extend((side,1.8) for side in (0.,-.8,.8))
    if "rock" in kinds:
        result.extend(rocks[:4])
    return result


def visible(sight,height,threshold):
    """同じ木がずっと隠れる場合と、隠れる物が次々替わる場合を区別する。"""
    if not sight["checked"] or not sight["objects"]:
        return None
    frames = sight["sample_frames"]
    minima = {}
    low = 0
    low_frames = set()
    worst = (float("inf"),0)
    for item in sight["objects"]:
        rows = item["timeline"]
        if not rows or [r["frame"] for r in rows]!=frames:
            return None
        value,f = min((r["visible"],r["frame"]) for r in rows)
        minima[item["name"]] = value
        worst = min(worst,(value,f))
        for row in rows:
            if row["visible"]<threshold:
                low += 1
                low_frames.add(row["frame"])
    return dict(height=height,visible=worst[0],worst_frame=worst[1],
                frames=len(frames),complete=sight["complete"],minima=minima,
                low_count=low,low_frames=len(low_frames))


def _height(cam,actor,start):
    """外接箱の投影高。候補どうしの比較にだけ使い、本判定では実際の変形後の面を測る。"""
    view = cam.view[start:]
    xyz = np.einsum("fij,fnj->fni",view[:,:3,:3],actor)+view[:,None,:3,3]
    return float(np.min(np.ptp(xyz[:,:,1]/-xyz[:,:,2],axis=1)*cam.lens[start:]/27))


def screen(stage,motion,start,kinds,actor,base,first,candidates,threshold):
    n = motion.F-start
    frames = sorted({0,n//2,n-1,first["worst_frame"]})
    cameras = [cam for cam,_ in candidates]
    estimates = frame_visibility.evaluate_many(stage,motion,start,kinds,cameras,frames,grid=32)
    scale = first["height"]/_height(base,actor,start)
    for (cam,settings),sight in zip(candidates,estimates,strict=True):
        row = visible(sight,scale*_height(cam,actor,start),threshold)
        if row:
            yield cam,dict(camera=settings,sample=row,sample_frames=frames)
