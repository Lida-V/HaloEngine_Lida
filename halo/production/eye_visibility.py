"""輪郭や髪に隠れていない虹彩だけを、撮影画像の明暗と照合する。"""
import numpy as np

from ..core.geom import Tree,unit
from ..film.camera import project


def occluders(mesh,vertices):
    if not all(k in vertices for k in ("Face.Skin","L1 | Iris.L","L1 | Iris.R")):
        return None
    xyz,tri,n = [],[],0
    for k,v in vertices.items():
        # 角膜・ハイライトなどの眼球内レイヤーは遮蔽物にしない。
        if k.startswith(("L1 |","L2 |","L3 |","L4 |")):
            continue
        xyz.append(v)
        tri.append(mesh.parts[k].T+n)
        n += len(v)
    return Tree(np.vstack(xyz),np.vstack(tri))


def evidence(rgb,xy,visible):
    h,w = rgb.shape[:2]
    use = visible&(xy[:,0]>=0)&(xy[:,0]<w)&(xy[:,1]>=0)&(xy[:,1]<h)
    fraction = float(use.mean())
    pixels = np.unique(xy[use].astype(int),axis=0)
    contrast = 0.
    if fraction<.15:
        status = "hidden"
    elif len(pixels)<12 or np.min(np.ptp(pixels,axis=0))<2:
        status = "small"
    else:
        light = rgb[pixels[:,1],pixels[:,0],:3]@[.2126,.7152,.0722]
        dark,bright = np.percentile(light,[15,85])
        contrast = bright-dark
        status = "visible" if contrast>=30 and dark<150 else "uncertain"
    return dict(status=status,visible_fraction=round(fraction,4),pixels=len(pixels),
                contrast=round(float(contrast),2))


def inspect(tree,v,rgb,view,fov):
    origin = np.linalg.inv(view)[:3,3]
    h,w = rgb.shape[:2]
    result = {}
    for side in "RL":
        pts = v["L1 | Iris."+side]
        rays = pts-origin
        distance,_ = tree.ray(origin,unit(rays))
        unblocked = distance>=np.linalg.norm(rays,axis=1)-.0001
        xy = project(view,13.5/np.tan(np.deg2rad(fov)*.5),w/h,pts)*[w,h]
        result[side] = evidence(rgb,xy,unblocked)
    return result


def apply(row,observed):
    pose = row["pose"]
    pose["iris"] = observed
    usable = [k for k,v in observed.items() if v["status"]=="visible"]
    pose["readable"] = [] if pose["status"]=="blink" else usable
    if pose["status"]=="blink" or len(usable)==2:
        return
    pose["landmark_status"] = pose["status"]
    pose["status"] = "one_eye" if usable else "obscured" if all(
        v["status"]=="hidden" for v in observed.values()) else "limited"
    row.update(ok=False,offset=None,loss=2.,flags=["片目のみ確認" if usable else "両目の確認を保留"])


def paired(wide,close):
    """同じ光心からの拡大検査。元の画角で判別できないものを撮影成功に加えない。"""
    if wide["status"]=="blink" or close["status"]=="blink":
        return dict(status="blink",eyes=[],source="none")
    if not all("iris" in p for p in (wide,close)):
        return dict(status="unknown",eyes=[],source="none")
    result = []
    for side in "RL":
        a,b = wide["iris"][side],close["iris"][side]
        if a["status"]=="hidden" or b["status"]!="visible":
            continue
        # 視線の通る割合は距離とカメラ位置を維持すると変わらない。
        if abs(a["visible_fraction"]-b["visible_fraction"])>.02:
            continue
        if a["status"] in ("visible","small"):
            result.append(side)
    if not result:
        return dict(status="obscured" if wide["status"]==close["status"]=="obscured" else "unknown",
                    eyes=[],source="none")
    status = "one_eye" if len(result)==1 else "consistent" if close["status"]=="consistent" else "iris_only"
    return dict(status=status,eyes=result,source="paired" if any(
        wide["iris"][s]["status"]=="small" for s in result) or wide["status"]!=status else "wide")
