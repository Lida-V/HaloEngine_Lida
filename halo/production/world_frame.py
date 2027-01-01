"""人物と指定した木・岩を全コマに入れる。配置、追従の向き、時間は変更しない。"""
from itertools import product
import numpy as np

from ..film.camera import aim, ROOM
from . import frame_visibility, frame_wind, scene_framing


MARGIN = .04
_CORNERS = np.array(list(product((False,True),repeat=3)))


def validate(options):
    from .scene_request import _items,follow_mode
    _items(options["frame_objects"],["tree","rock"],"frame_objects")
    if (options.get("full_frame") is not True or "height_ratios" in options
            or not follow_mode(options,options.get("motion","walk"))):
        raise ValueError("木や岩の画角には人物全身と正面か後方の追従を指定し、大きさの固定を外してください")


def require(counts,kinds):
    if any(counts.get(k,0)<1 for k in kinds):
        raise ValueError("撮影時に指定された木または岩の配置がありません")


def check_wind(world,kinds):
    return frame_wind.check(world,kinds)


def operations(job):
    ops = job["operations"]
    pos = ops.index("camera_framing_check")
    ops.insert(pos,"camera.frame_objects")
    if job.get("options",{}).get("reduce_overlap"):
        ops.insert(pos+1,"camera.reduce_overlap")
    # 工程が同じかを復旧時に照合する。旧版の3コマだけの遮蔽結果を流用しない。
    ops.extend(["verify.object_frame","review.object_visibility.all_frames"])


def _points(world,kinds,wind=None):
    for kind,part,sl in frame_visibility.objects(world,kinds):
        yield kind,frame_wind.envelope(part,np.unique(part.T[sl]),wind)


def _box(points):
    return np.where(_CORNERS,points.max(axis=0),points.min(axis=0))


def _layout(eye,base,cloud,aspect,original):
    """全コマ共通の向きの補正量を求める。コマごとにレンズを変えて画面が脈打つのを防ぐ。"""
    view = base.copy()
    view[:,:3,3] = -np.einsum("fij,fj->fi",view[:,:3,:3],eye)
    best = None
    for _ in range(5):
        xyz = np.einsum("fij,fnj->fni",view[:,:3,:3],cloud)+view[:,None,:3,3]
        depth = -xyz[:,:,2]
        if depth.min()<=.03 or depth.max()>=1500:
            break
        xy = xyz[:,:,:2]/depth[:,:,None]
        lo,hi = xy.min(axis=(0,1)),xy.max(axis=(0,1))
        half = np.maximum(abs(lo),abs(hi))
        lens = min(original,13.5*(1-2*MARGIN)/max(half[0]/aspect,half[1],1e-8))
        if best is None or lens>best[0]:
            best = lens,view
        # 画面端の角度を二等分して振り直す。水平線は傾けない。
        mid = np.tan((np.arctan(lo)+np.arctan(hi))*.5)
        if np.max(abs(mid))<1e-5:
            break
        axis = np.einsum("fji,j->fi",view[:,:3,:3],[mid[0],mid[1],-1.])
        view = aim(eye,eye+axis,.5,.5,original,aspect)
    return best


def solve(camera,start,actor,objects,height):
    """全身と各配置物の外接箱から候補を選び、元の追従軌道に同じ後退量を加える。"""
    base = camera.view[start:]
    origin = camera.eye[start:]
    original = float(camera.lens[start:].min())
    corners = np.concatenate([_box(points) for points in objects])
    cloud = np.concatenate((actor,np.broadcast_to(corners,(len(base),*corners.shape))),axis=1)
    if not np.isfinite(cloud).all() or not np.isfinite(base).all() or not np.isfinite(origin).all():
        raise ValueError("構図を決める座標に非有限値があります")
    distance = float(np.linalg.norm(origin-camera.point[start:],axis=1).mean())
    if distance<=0 or not np.isfinite(distance):
        raise ValueError("追従カメラの距離が不正です")
    choice = None
    for back in (0.,.75,1.5,3.,5.,8.,13.,21.,34.):
        eye = origin+base[:,2,:3]*back
        if back and any(z<height(x,y)+ROOM for x,y,z in eye):
            continue
        trial = _layout(eye,base,cloud,camera.aspect,original)
        if trial is None or trial[0]<8.:
            continue
        lens,view = trial
        # 人物の投影高に比例する量で選び、同値なら移動の少ない方を残す。
        size = lens/(distance+back)
        if choice is None or size>choice[0]:
            choice = size,back,lens,eye,view
        if lens==original:
            break
    if not choice:
        raise ValueError("人物と配置物が同時に収まる追従カメラを求められません。配置か撮影方向を確認してください")
    _,back,lens,eye,view = choice
    camera.view[start:] = view
    camera.eye[start:] = eye
    camera.lens[start:] = lens
    return dict(original_lens_mm=original,lens_mm=float(lens),retreat_m=back,margin_ratio=MARGIN)


def fit(stage,motion,start,kinds,*,front,reduce_overlap=False):
    from . import frame_choice
    wind = frame_wind.settings(stage,motion)
    objects = [points for _,points in _points(stage.world,kinds,wind)]
    actor = scene_framing.body_boxes(stage,motion,start)
    return frame_choice.choose(stage,motion,start,kinds,actor,objects,front,reduce_overlap=reduce_overlap)


def verify(stage,motion,start,kinds,adjustment):
    """実際に使用した透視投影と各個体の面に使う頂点で確認。影と地面は含めない。"""
    camera, = motion.cams
    outside = set()
    records = []
    counts = {}
    wind = frame_wind.settings(stage,motion)
    # 無風の部品は頂点を使い回す。風のある木は出力時刻の座標を使う。
    if wind:
        parts = [(kind,part,np.unique(part.T[sl])) for kind,part,sl in frame_visibility.objects(stage.world,kinds)]
    else:
        parts = [(kind,None,points) for kind,points in _points(stage.world,kinds)]
    for kind,part,indices in parts:
        counts[kind] = counts.get(kind,0)+1
        timeline = []
        for f in range(start,motion.F):
            points = indices if part is None else frame_wind.vertices(part,wind,f,motion.fps,ids=indices)
            matrix = camera.proj(f) @ camera.view[f]
            clip = np.einsum("ij,nj->in",matrix[:,:3],points)+matrix[:,3,None]
            if not np.isfinite(clip).all():
                raise ValueError("配置物の投影に非有限値があります")
            x,y,z,w = clip
            n = int(np.count_nonzero((abs(x)>w)|(abs(y)>w)|(z<0)|(z>w)|(w<=0)))
            if n:
                outside.add(f-start)
            bounds = None
            if np.all(w>0):
                u,v = .5+.5*x/w,.5-.5*y/w
                bounds = [float(u.min()),float(v.min()),float(u.max()),float(v.max())]
            timeline.append(dict(frame=f-start,source_frame=f,bounds=bounds,outside_vertices=n))
        records.append(dict(kind=kind,index=counts[kind],vertices=len(points),timeline=timeline))
    require(counts,kinds)
    return dict(checked=True,frames=motion.F-start,counts=counts,objects=records,
                outside=sorted(outside),camera=adjustment,
                wind=wind,limits="描画面の頂点を全コマで投影。風の変位はCPU近似。輪郭線と画面効果は対象外。")


def review(details,kinds):
    """画角の合否と、見た目を人が確認したい箇所を分けて返す。"""
    from ..film.output_match import SEEN
    frame = details["object_frame"]
    if (not frame["checked"] or frame["outside"] or frame["frames"]!=details["frames"]
            or set(frame["counts"])!=set(kinds)):
        raise ValueError("配置物の全コマの投影結果が不正です")
    vis = details["object_visibility"]
    threshold = SEEN["part"]
    low = []
    for entry in vis["objects"]:
        for row in entry["timeline"]:
            if row.get("visible",1)<threshold:
                low.append(dict(object=entry["name"],frame=row["frame"],visible=row["visible"]))
    # 過去の3コマだけを調べた記録と、全コマを検査した新しい記録を区別する。
    extra = {}
    if "complete" in vis:
        expected = [(key,i+1) for key,n in frame["counts"].items() for i in range(n)]
        frames = list(range(frame["frames"]))
        measured = sorted((o["kind"],o["index"]) for o in vis["objects"])
        complete = bool(vis["complete"] and vis["checked"] and not vis["unmeasured"]
                        and sorted(expected)==measured and vis["sample_frames"]==frames
                        and all([r["frame"] for r in o["timeline"] if "visible" in r]==frames
                                for o in vis["objects"]))
        extra = dict(complete=complete,wind=frame.get("wind"))
        if "error" in vis:
            extra["error"] = vis["error"]
    checked = extra.get("complete",vis["checked"])
    return dict(counts=frame["counts"],frames=frame["frames"],camera=frame["camera"],
                sample_frames=vis["sample_frames"],threshold=threshold,low_visibility=low,
                unmeasured=vis["unmeasured"],checked=checked,**extra,
                needs_review=bool(low or not checked),limits=vis["limits"])
