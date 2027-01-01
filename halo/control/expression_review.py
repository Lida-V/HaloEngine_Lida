"""VS07　表情キーを一つ外した場合の、見えている顔表面の画面上の移動量。"""
import numpy as np

from ..core.geom import Tree
from ..film.camera import shot_frames
from ..film.output_match import AWAY, Frames, Scene, targets, rays, OPAQUE
from .geometry_review import _inside


def _without(points, current, neutral):
    """現在の三角への交点を同じ重心座標でキーを外した三角へ戻す。"""
    a, b, c = current.transpose(1, 0, 2)
    u, v, x = b-a, c-a, points-a
    n = np.cross(u, v)
    def dot(p, q):
        return np.einsum("ij,ij->i", p, q)
    area2 = dot(n,n)
    if (area2 <= 0).any():
        raise ValueError("画素が当たった面の面積がありません")
    s = dot(np.cross(x,v), n)/area2
    t = dot(np.cross(u,x), n)/area2
    return np.einsum("ij,ijk->ik",np.column_stack((1-s-t,s,t)),neutral)


def _project(points, matrix, size):
    clip = np.c_[points, np.ones(len(points))] @ matrix.T
    if (not np.isfinite(clip).all() or (clip[:,3] <= 0).any()
            or (clip[:,2] < 0).any() or (clip[:,2] > clip[:,3]).any()):
        raise ValueError("対象面がカメラの奥行き範囲を外れます")
    return (clip[:,:2]/clip[:,3,None]*[.5,-.5]+.5)*size


def pixels(scene, name, current, neutral, tri, size, motion_px, mask=None):
    """対象面が最前面にある画素中心だけを調べる。全画面の光線は保持しない。"""
    moved = np.any(current != neutral,axis=1)
    tri = tri[moved[tri].any(axis=1)]
    result = dict(triangles=len(tri), visible=0, moving=0, max_px=0.)
    if not len(tri):
        return result
    matrix = np.asarray(scene.proj,float) @ scene.view
    bounds = _project(current[np.unique(tri)],matrix,size)
    x0,y0 = np.maximum(np.floor(bounds.min(0)),0).astype(int)
    x1,y1 = np.minimum(np.ceil(bounds.max(0)),size).astype(int)
    if x0 >= x1 or y0 >= y1:
        return result
    tree = Tree(current,tri)
    step = max(1,32768//(x1-x0))
    for y in range(y0,y1,step):
        j,i = np.mgrid[y:min(y1,y+step),x0:x1]
        xy = np.column_stack((i.ravel(),j.ravel()))+.5
        uv = (xy/size-.5)*[2.,-2.]
        o,d = rays(scene.view,scene.proj,uv)
        dist,face = tree.ray(o,d)
        k = np.flatnonzero(face>=0)
        if not len(k):
            continue
        k = k[(tree.normal(face[k])*d[k]).sum(1)<0]
        if not len(k):
            continue
        first,owner,_ = scene.first(o[k],d[k],uv[k].min(0)-1.e-6,uv[k].max(0)+1.e-6,np.inf)
        if (owner<0).any() or not np.isfinite(first).all() or (first>dist[k]+1.e-7).any():
            raise ValueError("顔に当たった光線の最前面を測れません")
        k = k[(owner==scene.parts.index(name)) & (first>=dist[k]-1.e-7)]
        if not len(k):
            continue
        vertices = tri[face[k]]
        point = o[k]+d[k]*dist[k,None]
        other = _without(point,current[vertices],neutral[vertices])
        delta = np.linalg.norm(_project(other,matrix,size)-xy[k],axis=1)
        active = delta>=motion_px
        result["visible"] += len(k)
        result["moving"] += int(active.sum())
        result["max_px"] = max(result["max_px"],float(delta.max()))
        if mask is not None:
            mask[j.ravel()[k],i.ravel()[k]] = np.where(active,2,1)
    return result


def measure(movie, keys, frames, motion_px, masks=None):
    stage,plan = movie
    face = stage.base.face
    if face is None or not set(keys).issubset(face.keys):
        raise ValueError("顔に指定した表情キーがありません")
    scene = Scene(Frames(stage,plan))
    q = scene.f.person[scene.f.names.index(face.name)]
    if "Head" not in stage.rig.i or q.weights is None:
        raise ValueError("頭の骨と顔の重みが必要です")
    target, = targets(scene, ["face"])
    if not len(target.points):
        raise ValueError("顔の向きを測れません")
    head, axis = target.forward
    opaque = np.array([m.alpha>=OPAQUE for m in face.mats])[face.mat[q.faces]]
    tri = q.tri[opaque & ~_inside(q)]
    if not len(tri):
        raise ValueError("顔の外側の面がありません")
    result = []
    for f in frames:
        scene.update(f)
        matrix, weights = scene.f.pose(f)
        start = scene.offset[face.name]
        current = scene.V[start:start+len(face.V)]
        forward = matrix[head,:,:3] @ axis
        toward_eye = scene.eye - scene.V[target.points].mean(0)
        scale = np.linalg.norm(forward)*np.linalg.norm(toward_eye)
        if not np.isfinite(scale) or scale<=0:
            raise ValueError("カメラから見た顔の向きを測れません")
        # 後ろから顎の輪郭だけが動く場合は、動きの量を残しつつ採用を止める。
        away = bool(forward @ toward_eye < AWAY*scale)
        for key in keys:
            neutral = q.vertices(matrix,{k:v for k,v in weights.items() if k!=key}).astype(float)
            mask = None
            if masks is not None:
                mask = masks[f,key] = np.zeros(tuple(plan.size[::-1]),np.uint8)
            row = pixels(scene,face.name,current,neutral,tri,plan.size,motion_px,mask)
            result.append(dict(row,frame=f,key=key,weight=float(weights.get(key,0)),away=away))
    return result


def compare(origin, candidate, keys, frames, motion_px, min_pixels):
    report = dict(quality="未確認", motion_px=motion_px, min_pixels=min_pixels)
    try:
        if origin is None or candidate is None:
            raise ValueError("元と候補の両方に映像が必要です")
        p,q = origin[1],candidate[1]
        if (p.F!=q.F or p.fps!=q.fps or tuple(p.size)!=tuple(q.size) or max(frames)>=p.F
                or shot_frames(p.shots,p.fps)!=shot_frames(q.shots,q.fps)):
            raise ValueError("解像度または検査コマを対応付けられません")
        for label,movie in (("before",origin),("after",candidate)):
            report[label] = measure(movie,keys,frames,motion_px)
    except (ValueError, StopIteration, np.linalg.LinAlgError) as exc:
        return dict(report,checked=False,ok=False,error=str(exc) or "カメラがありません")
    failed = [dict(frame=q["frame"],key=q["key"],reason="後ろ向き" if q["away"] else "移動画素が不足")
              for q in report["after"] if q["away"] or q["moving"]<min_pixels]
    return dict(report,checked=True,ok=not failed,failed=failed)
