"""街の映像。実際のカメラに人物の表示面を投影し、出力した各コマの構図を調べる。"""
import numpy as np

from ..move.audit import Surface,frame_data


def surfaces(stage):
    # 影だけの面、完全に透明な材質、面で使わない頂点を画面範囲に含めない。
    for part in stage.base.parts.values():
        if not len(part.T):
            continue
        surface = Surface(part,stage.rig,stage.scale)
        visible = np.array([m.alpha>0 for m in part.mats])[part.mat[surface.faces]]
        if not visible.any():
            continue
        if part.wind is not None and not part.W:
            raise ValueError("風で頂点を動かす部品の投影は未対応です "+part.name)
        used = surface.used if visible.all() else np.unique(surface.tri[visible])
        yield surface,used


def measure(parts,matrix,bones,weights):
    """描画時と同じ透視投影。上下左右のほか手前・奥の切断面も検査する。"""
    left,top,right,bottom = np.inf,np.inf,-np.inf,-np.inf
    behind = 0
    outside = {}
    for surface,used in parts:
        points = surface.vertices(bones,weights)
        if len(used)!=len(points):
            points = points[used]
        clip = np.einsum("ij,nj->in",matrix[:,:3],points)+matrix[:,3,None]
        if not np.isfinite(clip).all():
            raise ValueError("投影した頂点に非有限値があります "+surface.part.name)
        x,y,z,w = clip
        count = int(np.count_nonzero((abs(x)>w)|(abs(y)>w)|(z<0)|(z>w)|(w<=0)))
        if count:
            outside[surface.part.name] = count
        if np.any(w<=0):
            behind += int(np.count_nonzero(w<=0))
            continue
        x /= w
        y /= w
        left,right = min(left,x.min()),max(right,x.max())
        top,bottom = min(top,-y.max()),max(bottom,-y.min())
    row = dict(outside_vertices=sum(outside.values()),outside_parts=outside,behind=behind)
    if behind:
        # カメラをまたぐ場合に、手前の頂点だけで高さを小さく見積もらない。
        return dict(row,bounds=None,height_ratio=None)
    bounds = .5+.5*np.array([left,top,right,bottom])
    if not np.isfinite(bounds).all() or bottom<=top or right<=left:
        raise ValueError("人物の画面上の大きさを測定できません")
    return dict(row,bounds=bounds.tolist(),height_ratio=float((bottom-top)*.5))


def evaluate(stage,motion,start):
    """描画に使う補正済みの重みを読み、準備コマを除いて投影する。"""
    try:
        camera, = motion.cams
        shot, = motion.shots
        if (not 0<=start<motion.F or camera.start!=0 or camera.n!=motion.F
                or camera.aspect!=motion.size[0]/motion.size[1]):
            raise ValueError("カメラのコマ範囲または縦横比が映像と異なります")
        parts = list(surfaces(stage))
        if not parts:
            raise ValueError("人物の描画面がありません")
        driven = {k:np.broadcast_to(np.ravel(a),(motion.F,)) for k,a in stage.base.drive(motion.D).items()}
        timeline = []
        for f in range(start,motion.F):
            bones,weights = frame_data(stage,motion,shot,f,driven)
            row = measure(parts,camera.proj(f) @ camera.view[f],bones,weights)
            timeline.append(dict(frame=f-start,source_frame=f,**row))
        heights = [r["height_ratio"] for r in timeline]
        return dict(checked=True,frames=len(timeline),vertices=sum(len(ids) for _,ids in parts),parts=len(parts),
                    outside=[r["frame"] for r in timeline if r["outside_vertices"]],
                    min_height_ratio=None if None in heights else min(heights),
                    max_height_ratio=None if None in heights else max(heights),timeline=timeline,
                    limits="表示面の頂点を計測。遮蔽・テクスチャの透過・輪郭線・画面効果は未検査。")
    except (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError,RuntimeError,ImportError,OSError) as exc:
        return dict(checked=False,error=str(exc))


def body_boxes(stage,motion,start):
    """照準の候補計算用。全身の正確な投影は描画後に evaluate で別に調べる。"""
    from itertools import product
    corners = np.array(list(product((False,True),repeat=3)))
    shot, = motion.shots
    parts = list(surfaces(stage))
    if not parts:
        raise ValueError("画角の計算に必要な人物の描画面がありません")
    driven = {k:np.broadcast_to(np.ravel(a),(motion.F,)) for k,a in stage.base.drive(motion.D).items()}
    result = []
    for f in range(start,motion.F):
        bones,weights = frame_data(stage,motion,shot,f,driven)
        lo,hi = np.full(3,np.inf),np.full(3,-np.inf)
        for surface,used in parts:
            points = surface.vertices(bones,weights)
            if len(used)!=len(points):
                points = points[used]
            lo = np.minimum(lo,points.min(axis=0))
            hi = np.maximum(hi,points.max(axis=0))
        result.append(np.where(corners,hi,lo))
    return np.asarray(result)
