"""対話AIが選んだ操作と引数を、登録済みの制作処理にだけ渡す。"""
from copy import deepcopy
import json

from . import intent

IDS = ("box.edit","model.edit","actor.create","motion.edit","actor.motion","scene.run","world.edit","world.film")


def box_options(request):
    if set(request)!={"operation","options"} or request["operation"]!="box.edit" or type(request["options"]) is not dict:
        raise ValueError("箱の直接指定は operation=box.edit と options が必要です")
    options = request["options"]
    intent.normalize(options)
    for key in ("lock","views"):
        if key in options and (not options[key] or len(set(options[key]))!=len(options[key])):
            raise ValueError(key+" は空欄や重複を避けて指定してください")
    return deepcopy(options)


def _module(op):
    if op=="world.film":
        from . import world_film as module
    elif op=="world.edit":
        from . import world_edit as module
    elif op=="model.edit":
        from . import model_request as module
    elif op=="actor.create":
        from . import actor_request as module
    elif op=="motion.edit":
        from . import motion_request as module
    elif op=="actor.motion":
        from . import actor_motion as module
    elif op=="scene.run":
        from . import scene_request as module
    else:
        raise ValueError("未登録の操作です。operation は "+", ".join(IDS))
    return module


def describe(op):
    if op=="box.edit":
        return dict(example=dict(operation=op,options=dict(target_mm={"width":180},lock=["height","material"],
                    method="auto",views=["正面","斜め","横","後ろ"])),
                    required=["target_mm"], axes=list(intent.AXES),unit="mm",maximum=1_000_000,
                    lock=[*intent.AXES,"material"],views=list(intent.VIEWS),method=["auto","design","mesh"],
                    constraints=["指定のない軸と材質を保持する。変更する軸の固定は不可。",
                                 "設計値とメッシュを自動選択するには auto を指定する。"])
    return _module(op).describe()


def choice(request):
    from .routing import Choice
    if type(request) is not dict or not isinstance(request.get("operation"),str):
        raise ValueError("operation は操作名を表す文字列です")
    op = request["operation"]
    # JSONとPythonの両方で、NaN・Infinityが計画へ混入しないようにする。
    try:
        json.dumps(request,allow_nan=False)
    except (ValueError,TypeError,RecursionError) as exc:
        raise ValueError("依頼には有限の数値を含むJSONを指定してください") from exc
    if op=="box.edit":
        return Choice(op,deepcopy(request),box_options(request),structured=True)
    return _module(op).choice(request)


def actor_input(raw,request):
    """展開済みの編集と元の指示を両方残す。再開時は元の指示から照合し直す。"""
    from .actor_intent import convert
    op = request.get("operation")
    if op not in ("actor.create","motion.edit","actor.motion"):
        raise ValueError("人物の操作を指定してください")
    if type(raw) is not dict or type(raw.get("character")) is not dict or raw["character"].get("from"):
        raise ValueError("人物の設計を持つ元作品を指定してください")
    module = _module(op)
    if op=="actor.motion":
        return module.convert(raw,request)
    if op=="actor.create":
        expanded = module.prepare(raw,request)
        model,info = convert(raw,expanded)
    else:
        model,info = module.convert(raw,request)
        expanded = info.pop("expanded_request")
        if info["changes"]:
            raise ValueError("動作の編集では人物の設計を変更できません")
    return model,info,expanded


def inspect_source(source,op):
    """入力の現状だけを返す。出力の生成や変更は計画器に任せる。"""
    from pathlib import Path
    from . import _unique
    if op in ("world.edit","world.film"):
        return _module(op).inspect_source(source)
    path = Path(source)
    new = str(source)=="new-actor"
    if new:
        if op not in ("actor.create","actor.motion"):
            raise ValueError("この操作には既存の作品を指定してください")
        path = Path(__file__).resolve().parents[2]/"projects/production/character"
    if path.is_dir():
        path /= "project.json"
    if not path.is_file() or path.suffix.lower()!=".json":
        raise ValueError("対象の作品または設計JSONを確認してください")
    raw = json.loads(path.read_bytes(),object_pairs_hook=_unique)
    if type(raw) is not dict:
        raise ValueError("設計JSONの形式を確認してください")
    if op in ("model.edit","box.edit"):
        from . import model_request,tools
        from .execute import bounds,dimensions
        from ..core.coords import m_to_mm
        if path.name=="project.json" or not raw.get("parts"):
            raise ValueError("小物の設計JSONを指定してください")
        if op=="box.edit":
            tools.check_source(raw)
        parts = []
        for part in model_request._build(raw):
            size,center = bounds(part.V)
            parts.append(dict(part=part.name,size_mm=dimensions(size),center_mm=m_to_mm(center).tolist()))
        return dict(parts=parts)
    if path.name!="project.json" or not isinstance(raw.get("character"),dict):
        raise ValueError("人物のある作品フォルダまたは project.json を指定してください")
    if raw["character"].get("from") and op!="scene.run":
        raise ValueError("参照先の人物作品を指定してください")
    from ..film import shot_frames
    movie = raw.get("movie") or {}
    shots = movie.get("shots") or []
    fps = movie.get("fps",24)
    cuts = [dict(shot=i,start_frame=start,frames=frames,motion=shot.get("motion",{}).get("type","idle"))
            for i,(shot,(start,frames)) in enumerate(zip(shots,shot_frames(shots,fps)))] if shots else []
    state = dict(base=raw["character"].get("base"),fps=fps,cuts=cuts,
                 has_game=raw.get("game") is not None,has_background=bool((raw.get("world") or {}).get("items")))
    ground = (raw.get("world") or {}).get("ground")
    if ground and isinstance(ground,dict) and ground.get("type") not in (None,"none"):
        state.update(has_background=True)
    if op in ("actor.create","actor.motion"):
        from .. import spec
        normalized = spec.normalize(raw)
        # 未指定の色は素材から決まる場合がある。描画結果の色と取り違えない。
        state["design"] = {k:{field:normalized["character"][k].get(field) for field in fields}
                           for k,fields in describe("actor.create")["design"].items()}
        state["design"]["outline_mm"] = normalized["look"]["outline_mm"]
        state["new"] = new
    if op in ("motion.edit","actor.motion") and not cuts:
        from .motion_request import idle_seconds
        state["default_idle_frames"] = {k:shot_frames([{"seconds":idle_seconds(o)}],fps)[0][1]
                                        for k,o in (("gesture",{"bow":True}),("edits",{}))}
    return state


def candidate_ids(text):
    """解釈が未完のときは、対話AIが条件を確かめるための候補だけを返す。"""
    import re
    words = {"motion.edit":r"会釈|お辞儀|おじぎ|バイバイ|ばいばい|[左右]手|関節|コマ|フレーム|手振り|手を振|手首|モーション|姿勢",
             "actor.create":r"人物|キャラクター|衣装|髪型|体型|身長|肩幅|虹彩|目の色|瞳",
             "world.edit":r"地形|自然環境|散布|植生|積雪|半径|[春夏秋冬]の(?:雨|雪|晴れ)|[道川]を(?:引|作|通)",
             "model.edit":r"部品|小物|パーツ|「.+」",
             "box.edit":r"箱|横幅|高さ|奥行",
             "scene.run":r"映像|動画|ゲーム|照明|効果音|VFX"}
    found = [name for name,pattern in words.items() if re.search(pattern,text,re.I)]
    if "world.edit" in found and re.search("撮影|撮っ|映像|動画|カメラ|追従",text):
        found.insert(0,"world.film")
    if "actor.create" in found and "motion.edit" in found:
        found.insert(0,"actor.motion")
    if "model.edit" in found and "box.edit" in found and "箱" not in text:
        found.remove("box.edit")
    return found
