"""AP08。試写の両目と鼻を画像から読む。GLBは切り出しと誤検出の照合に使う。"""
from pathlib import Path
import numpy as np

from ..core.replay import Replay
from ..film.camera import project
from ..face import net

# 全身で正面寄りに表情を見せるための試作用目安。別の演出には適用しない。
ANGLE = .23
CONF = .50
METHODS = ("face_angle","face_size")


def region(mesh,f,record,*,vertices=None):
    v = vertices if vertices is not None else mesh.vertices(f)
    names = ["L1 | Sclera."+side for side in "RL"]
    if not all(name in v for name in names):
        raise ValueError("両目の白目を特定できません")
    eyes = np.array([v[name].mean(0) for name in names])
    camera = record["camera"]
    view,fov = camera["views"][f]
    w,h = camera["size"]
    view = np.asarray(view)
    depth = -(eyes@view[2,:3]+view[2,3])
    if not np.all(depth>0):
        raise ValueError("目がカメラの後方です")
    t = np.tan(np.deg2rad(fov)*.5)
    ref = project(view,13.5/t,w/h,eyes)*[w,h]
    x,y = ref.mean(0)
    scale = float(np.linalg.norm(eyes[1]-eyes[0])*h/(2*t*depth.mean()))
    if not 1<=scale<=max(w,h):
        raise ValueError("検査用の顔範囲を決められません")
    return ref,scale,(x-1.12*scale,y-1.26*scale,x+1.12*scale,y+.98*scale)


def judge(points,ref,scale,height):
    if points.shape!=(28,3) or not np.isfinite(points).all():
        raise ValueError("目印の出力が不正です")
    eyes = np.array([points[11:17].mean(0),points[17:23].mean(0)])
    nose = points[23]
    confidence = float(min(*eyes[:,2],nose[2]))
    axis = eyes[1,:2]-eyes[0,:2]
    gap = float(np.linalg.norm(axis))
    minimum = max(10.,height*.03)
    drift = float(np.max(np.linalg.norm(eyes[:,:2]-ref,axis=1))/scale)
    offset = float((nose[:2]-eyes[:,:2].mean(0))@axis/max(1.,gap**2))
    # 眼間距離が取れない場合は鼻の偏りを角度の根拠にしない。
    valid = confidence>=CONF and drift<=.32 and axis[0]>1 and gap>.35*scale
    flags = []
    if not valid:
        flags.append("目印が不確か")
    elif abs(offset)>ANGLE:
        flags.append("鼻が両目の中央から偏る")
    if valid and gap<minimum:
        flags.append("両目の間隔が小さい")
    # 推定できない目の間隔が偶然広がっても、改善とみなさない。
    loss = max(0,abs(offset)-ANGLE)+max(0,1-gap/minimum) if valid else 2.
    return dict(confidence=round(confidence,4),gap_px=round(gap,3),minimum_px=round(minimum,3),
                offset=round(offset,4) if valid else None,drift=round(drift,4),
                eyes=eyes[:,:2].round(2).tolist(),nose=nose[:2].round(2).tolist(),
                flags=flags,loss=round(loss,5),ok=not flags)


def read_pose(rgb,mesh,f,record,*,vertices=None,tree=None):
    """画像上の見やすさと、向き・距離を考慮した目印の整合を別々に返す。"""
    v = mesh.vertices(f) if vertices is None else vertices
    ref,scale,box = region(mesh,f,record,vertices=v)
    w,h = record["camera"]["size"]
    center = ref.mean(0)
    boxes = [tuple((np.asarray(box).reshape(2,2)-center).ravel()*s+np.tile(center,2))
             for s in (1.,.90,1.10)]
    pred = net.landmarks28(rgb,boxes)
    if pred is None:
        raise ValueError("アニメ顔の目印推定を起動できません")
    # 画像だけで推定した三つの結果の中央値。GLBの値を画像の目印に代入しない。
    points = np.median(pred,axis=0)
    row = judge(points,ref,scale,h)
    eyes = np.asarray(row["eyes"])
    estimates = np.stack([pred[:,11:17,:2].mean(1),pred[:,17:23,:2].mean(1),pred[:,23,:2]],1)
    spread = float(np.linalg.norm(estimates-np.median(estimates,axis=0),axis=2).max())
    span = float(np.linalg.norm(ref[1]-ref[0]))
    face = mesh.parts.get("Face.Skin")
    blink = max((float(weight) for k,weight in zip(face.keys,mesh.weights["Face.Skin"][f])
                 if k.startswith("eyeBlink")),default=0.) if face is not None else 0.
    pose = dict(projected_gap_px=round(span,3),front_gap_px=round(scale,3),
                spread_px=round(spread,3),blink=round(blink,4),status="unknown",
                eye_error_px=round(float(np.linalg.norm(eyes-ref,axis=1).max()),3))
    if "Nose.Light" in v:
        view,fov = record["camera"]["views"][f]
        view = np.asarray(view)
        tip = v["Nose.Light"].mean(0,keepdims=True)
        if -(tip[0]@view[2,:3]+view[2,3])>0:
            nose = project(view,13.5/np.tan(np.deg2rad(fov)*.5),w/h,tip)[0]*[w,h]
            pose["nose_error_px"] = round(float(np.linalg.norm(nose-row["nose"])),3)
    if blink>.55:
        pose["status"] = "blink"
    elif span<8 or span<.45*scale or (ref[0,0]>=ref[1,0]):
        pose["status"] = "limited"
    elif row["offset"] is not None and spread<=.16*scale and "nose_error_px" in pose:
        pose["status"] = ("consistent" if abs(row["gap_px"]-span)<=.18*span and
                          max(pose["eye_error_px"],pose["nose_error_px"])<=.18*scale else "mismatch")
    elif "nose_error_px" not in pose:
        pose["status"] = "no_reference"
    if pose["status"] in ("unknown","limited","blink"):
        row.update(ok=False,offset=None,loss=2.,flags=["まばたき中" if pose["status"]=="blink" else "目印が不確か"])
    row["pose"] = pose
    if rgb is not None and all(k in v for k in mesh.parts):
        from . import eye_visibility
        if tree is None:
            tree = eye_visibility.occluders(mesh,v)
        if tree is not None:
            view,fov = record["camera"]["views"][f]
            eye_visibility.apply(row,eye_visibility.inspect(tree,v,rgb,np.asarray(view),fov))
    return row,box


def inspect(studio,record,out,*,mesh=None):
    import cv2
    from PIL import Image
    if not net.weights():
        raise ValueError("アニメ顔の目印モデルがありません")
    path = Path(studio)
    mesh = mesh if mesh is not None else Replay(path/"motion.glb")
    size = record["camera"]["size"]
    samples = {}
    for i,(first,n) in enumerate(record["cuts"]):
        for f in np.linspace(first,first+n-1,min(n,7)).round().astype(int):
            samples[int(f)] = i
    if not samples or mesh.frames!=record["frames"]:
        raise ValueError("試写と人物のコマを照合できません")
    movie = cv2.VideoCapture(str(path/"preview.mp4"))
    rows = []
    out.mkdir(parents=True,exist_ok=True)
    try:
        for f in range(record["frames"]):
            ok,image = movie.read()
            if not ok or list(image.shape[1::-1])!=list(size):
                raise ValueError(f"試写の{f}コマの復号か寸法が不一致です")
            if f not in samples:
                continue
            rgb = image[:,:,::-1].copy()
            row,box = read_pose(rgb,mesh,f,record)
            filename = out/f"face-{f:06}.png"
            Image.fromarray(rgb).crop(tuple(round(v) for v in box)).save(filename)
            rows.append(dict(frame=f,cut=samples[f],crop=str(filename),**row))
        if movie.read()[0]:
            raise ValueError("試写に余分なコマがあります")
    finally:
        movie.release()
    return dict(model="animeface",samples=rows,ok=all(x["ok"] for x in rows),
                failed=sum(not x["ok"] for x in rows),loss=round(sum(x["loss"] for x in rows),5))


def evaluate(studio,record,out,view,*,mesh=None):
    if not view or view.get("error") or not view["pixels"]["ok"]:
        return dict(error="試写動画か人物の投影が未確認です")
    try:
        import cv2
        try:
            return inspect(studio,record,out,mesh=mesh)
        except cv2.error as exc:
            return dict(error="試写の復号または画像処理に失敗 "+str(exc))
    except (ValueError,RuntimeError,ArithmeticError,IndexError,ImportError,OSError,KeyError) as exc:
        return dict(error=str(exc))


def actions(view):
    result = (view or {}).get("visual") or {}
    if result.get("error"):
        return []
    actions = []
    for row in result.get("samples",[]):
        if row["ok"] or row.get("pose",{}).get("status") in ("blink","one_eye","obscured"):
            continue
        if row["offset"] is None or abs(row["offset"])>ANGLE:
            actions.append(("face_angle",row["cut"]))
        if row["gap_px"]<row["minimum_px"] or row["offset"] is None:
            actions.append(("face_size",row["cut"]))
    return list(dict.fromkeys(actions))


def adjust(studio,method,cut,view):
    cam = studio["shots"][cut]["camera"]
    if method=="face_angle":
        yaw = cam["yaw"]
        if abs(yaw)<.01:
            return False
        cam["yaw"] = yaw/2 if abs(yaw)>24 else 0
    else:
        peak = view["cuts"][cut]["peak"]
        if not 0<peak<.875:
            return False
        cam["lens"] = round(min(400.,cam["lens"]*.88/peak),5)
    return True


def compare(old,new,method):
    reasons = []
    if old.get("error") or not new or new.get("error"):
        return ["両目と鼻を比較できません"]
    a,b = old["samples"],new["samples"]
    if [(x["cut"],x["frame"]) for x in a]!=[(x["cut"],x["frame"]) for x in b]:
        return ["試写の検査コマが変わりました"]
    if any((x["ok"] and not y["ok"]) or (x["offset"] is not None and y["offset"] is None)
           or y["loss"]>x["loss"]+.025 for x,y in zip(a,b)):
        reasons.append("別のコマで顔の見え方が悪化")
    if method in METHODS and new["loss"]>=old["loss"]-.001:
        reasons.append("試写で顔の見え方が改善していません")
    return reasons
