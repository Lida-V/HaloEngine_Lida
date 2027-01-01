"""World Studio で散布した木と岩を個体ごとに分離し、人物と背景による隠れを調べる。"""
import numpy as np


def _slices(part,kind,count):
    """studio_layers._vegetation が Mesh.copies でまとめた面を描画元の順番で切る。"""
    if not len(part.T) or part.T.min()<0 or part.T.max()>=len(part.V) or not np.isfinite(part.V).all():
        raise ValueError("散布した物の形状を検査できません "+part.name)
    if kind=="rock":
        from ..world.mesh import ico
        # nature.rock は角で頂点を分割するが、元の正二十面体の分割後の面数は変えない。
        faces = len(ico(1 if count>80 else 2)[1])
        if len(part.T)!=count*faces:
            raise ValueError("岩の配置数と描画面数が一致しません")
        return [slice(i*faces,(i+1)*faces) for i in range(count)]
    # 木は枝や葉の数が異なる。根元の座標から作った風の位相は1本の全頂点で同じ。
    # 描画器へ渡すときの8ビットへの丸めより前に、同じ値が続く区間を取る。
    if part.wind is None or part.wind.shape!=(len(part.V),4):
        raise ValueError("木を分ける頂点情報がありません")
    phase = part.wind[part.T,2]
    if not np.isfinite(phase).all() or not (phase==phase[:,:1]).all():
        raise ValueError("1つの面に異なる木の位相があります")
    ends = np.r_[0,np.flatnonzero(np.diff(phase[:,0]))+1,len(part.T)]
    if len(ends)!=count+1:
        raise ValueError("木の配置数と判別できた個体数が一致しません")
    return [slice(int(a),int(b)) for a,b in zip(ends,ends[1:])]


def objects(world,kinds):
    """(種類、描画用の部品、三角形のスライス) の列。番号は散布順ではなく部品内の面順。"""
    if (not isinstance(kinds,(tuple,list)) or not kinds or any(k not in ("rock","tree") for k in kinds)
            or len(set(kinds))!=len(kinds)):
        raise ValueError("画面で確認する木または岩を重複せず指定してください")
    counts = (getattr(world,"studio",None) or {}).get("counts",{})
    result = []
    for kind in kinds:
        count = counts.get(kind)
        if type(count) is not int or count<=0:
            raise ValueError("指定した種類の配置がありません "+kind)
        matches = [p for p in world.parts if p.name=="world.studio_"+kind]
        if len(matches)!=1:
            raise ValueError("配置した物の描画部品を特定できません "+kind)
        part, = matches
        result.extend((kind,part,s) for s in _slices(part,kind,count))
    return result


def _frames(size,frames):
    if frames is None:
        return list(range(size))
    selected = list(frames)
    if not selected or any(isinstance(f,bool) or not isinstance(f,(int,np.integer))
                           or not 0<=f<size for f in selected):
        raise ValueError("遮蔽の比較には出力範囲内の整数のコマ番号を指定してください")
    if len(set(selected))!=len(selected):
        raise ValueError("遮蔽の比較に同じコマを重複して指定できません")
    return sorted(map(int,selected))


def evaluate(stage,motion,start,kinds,*,frames=None):
    """出力全コマの光線を比較。候補選びだけ出力先頭を0としたコマ番号で絞れる。

    checked は指定範囲の測定完了、complete は全個体を全出力コマで測定完了した場合。
    """
    return _evaluate(stage,motion,start,kinds,None,frames,48)[0]


def evaluate_many(stage,motion,start,kinds,cameras,frames,*,grid=32):
    """候補順に部分測定を返す。採用時の全コマ検査は evaluate で別に行う。"""
    # 遠近の誇張があるカットだけは人物の骨がカメラ位置に依存する (move.audit.frame_data)。
    if any(shot.get("foreshorten") for shot in getattr(motion,"shots",()) or ()):
        from copy import copy
        selected = None if frames is None else tuple(frames)
        results = []
        for cam in cameras:
            plan = copy(motion)
            plan.cams = [cam]
            results.extend(_evaluate(stage,plan,start,kinds,[cam],selected,grid))
        return results
    return _evaluate(stage,motion,start,kinds,list(cameras),frames,grid)


_ERRORS = (ValueError,TypeError,KeyError,IndexError,AttributeError,ArithmeticError,
           RuntimeError,ImportError,OSError,StopIteration)


def _measure(om,scene,targets,report,frame,f,size,grid):
    for target,record in zip(targets,report["objects"],strict=True):
        row = om.look(scene,target,None,size,grid=grid)
        if "visible" in row and not 0<=row["visible"]<=1:
            raise ValueError("可視率が範囲外です "+record["name"])
        record["timeline"].append(dict(frame=frame,source_frame=f,**row))
        point = dict(name=record["name"],frame=frame)
        if "visible" not in row:
            report["unmeasured"].append(dict(point,state=row["state"]))
        elif row["visible"]==0:
            report["fully_hidden"].append(point)
        elif row["visible"]<1:
            report["partial"].append(dict(point,visible=row["visible"]))


def _evaluate(stage,motion,start,kinds,cameras,frames,grid):
    from ..film import output_match as om
    from . import frame_wind
    batch = cameras is not None
    if not batch:
        cameras = [None]
    reports = [dict(checked=False,complete=False,scope=None,sample_frames=[],
                    objects=[],fully_hidden=[],partial=[],unmeasured=[],
                    limits="各個体の光線標本。草木の風はCPU近似。足元の草の押し分け、粒子、画面効果は未検査。地面に埋まる部分も遮蔽に含む。")
               for _ in cameras]
    if not reports:
        return reports
    try:
        if not isinstance(grid,(int,np.integer)) or grid<2:
            raise ValueError("光線の分割数は2以上の整数で指定してください")
        parts = objects(stage.world,kinds)
        if isinstance(start,bool) or not isinstance(start,(int,np.integer)) or not 0<=start<motion.F:
            raise ValueError("遮蔽を検査するコマがありません")
        size = int(motion.F-start)
        selected = _frames(size,frames)
        scope = "sample" if batch or len(selected)<size else "all"
        for report in reports:
            report.update(frames=size,scope=scope,sample_frames=selected.copy())
        scene = frame_wind.scene(om,stage,motion)
        # 既存の静物の照合と同じ表面を使い、同種の別個体も遮る物に含める。
        targets, masks = [], {}
        # 静物は人物や移動物の三角形を除外しない。光線ごとに使う表を全個体で共用。
        skip = np.zeros(len(scene.tri),bool)
        counts = dict.fromkeys(kinds,0)
        for kind,part,sl in parts:
            counts[kind] += 1
            name = f"{kind}.{counts[kind]}"
            if part.name in scene.offset:
                # 遮蔽物に使う動く頂点を、対象単独の検査にもそのまま使う。
                target = om.Target(name,"part",part.T[sl]+scene.offset[part.name])
            else:
                target = om.Target(name,"part",part.T[sl])
                target.V = part.V
                target.self_ = skip
                if kind not in masks:
                    masks[kind] = scene.holes.faces(part)
                target.still_uv = part.uv if part.uv is not None else np.broadcast_to(0.,(len(part.V),2))
                target.still_mask = masks[kind][sl]
            targets.append(target)
            for report in reports:
                report["objects"].append(dict(name=name,kind=kind,index=counts[kind],timeline=[]))
        for frame in selected:
            f = int(start+frame)
            scene.update(f)
            for cam,report in zip(cameras,reports,strict=True):
                if "error" in report:
                    continue
                try:
                    if batch:
                        # 人物・移動物・風の頂点は共用し、この検査用シーンの視点だけを替える。
                        scene.view,scene.proj,scene.eye = cam.view[f],cam.proj(f),cam.eye[f]
                        if not all(np.isfinite(x).all() for x in (scene.view,scene.proj,scene.eye)):
                            raise ValueError("カメラの座標または投影に有限でない値があります")
                        scene.prepare_rays()
                    _measure(om,scene,targets,report,frame,f,motion.size,grid)
                except _ERRORS as exc:
                    report["error"] = str(exc)
            if all("error" in report for report in reports):
                break
        for report in reports:
            report["checked"] = "error" not in report and not report["unmeasured"]
            report["complete"] = report["checked"] and report["scope"]=="all"
    except _ERRORS as exc:
        for report in reports:
            report.setdefault("error",str(exc))
    return reports
