"""自然環境を別版として保存してから、その版で人物を撮影する。"""
from copy import deepcopy
from pathlib import Path
import re

from . import recovery, scene_request, workflow, world_edit


def describe():
    world = world_edit.describe()
    film = scene_request.describe()
    return dict(available=world["available"], required=["options","steps"],
                example=dict(operation="world.film",options=dict(edits=[
                    dict(op="scatter",points=[[4,1]],kind="tree",radius=2)]),
                    steps=[dict(kind="film",seconds=1,options=dict(motion="walk",full_frame=True,front=True))]),
                edits="world.edit の options.edits と同じ。配置を保存してからこの背景を撮影する。",
                film=film["film"],constraints=["地面と人物のある作品。steps は scene.run の film 1件のみ。",
                    "地形、天候、植生は options.edits。動作、カメラ、照明、粒子、音は steps[0].options。",
                    "木や岩も全体を画面に収める場合に限り、撮影の options.frame_objects に対象の種類を列挙。"
                    "例 [\"tree\"]、[\"rock\"]、両方なら [\"tree\",\"rock\"]。full_frame:true と正面か後方の追従が必須。",
                    "木や岩の重なりをできる範囲で減らす依頼は frame_objects と reduce_overlap:true を併用。完全な分離は保証しない。",
                    "天候を設定した作品で撮影の時刻指定は併用不可。"])


def _world(request):
    return dict(operation="world.edit",options=deepcopy(request["options"]))


def _scene(request):
    return scene_request.choice(dict(operation="scene.run",steps=deepcopy(request["steps"])))


def choice(request):
    from .routing import Choice
    if (type(request) is not dict or set(request)!={"operation","options","steps"}
            or request["operation"]!="world.film"):
        raise ValueError("連続制作は world.film と options.edits、steps を指定してください")
    world_edit.choice(_world(request))
    scene = _scene(request)
    if len(scene.request["steps"])!=1 or scene.request["steps"][0]["kind"]!="film":
        raise ValueError("自然環境の編集に続けられるのは撮影1件です")
    return Choice("world.film",deepcopy(request),dict(options=deepcopy(request["options"]),**scene.request),
                  named=scene.named,structured=True)


def inspect_source(source):
    from . import direct
    from .. import spec
    project = world_edit._project(source)
    state = direct.inspect_source(project,"scene.run")
    state["base"] = spec.normalize(world_edit._read(project))["character"]["base"]
    state["environment"] = world_edit.inspect_source(project)
    return state


# 文の分割位置はAIの選択結果から受け取らない。世界座標の読点と秒数を別々に照合する。
_SPLIT = re.compile(r"(?<=[。!、,])|(?<=てから)|(?<=その後)|(?<=続いて)|(?<=て)(?=リダ|人物|その場)")
_MOVIE = re.compile("撮影|撮り|撮っ|撮る|映像|動画|映して|カメラ|追撮|追従")
_EDIT = re.compile(r"半径|植え|植栽|生やし|敷い|地形|道を(?:作|引|通)|家を建|(?:木|岩|低木)[はをに]?.{0,16}(?:配置し|散布|置い|追加し|並べ|動か(?!さず|さない)|増や)|盛り上げ")


def combined(text):
    return bool(_MOVIE.search(text) and (_EDIT.search(text) or re.search(
        r"積雪|天候|季節|冬の雪|草を|川を|道を引|建て|整地|地面を|植生|建物を|地面に",text)))


def guard(text,request):
    from . import dialogue_frame
    dialogue_frame.check(text,request)


def _jobs(plan):
    # 別版で変わる保存場所・素材の版は、環境と映像それぞれの照合で確認する。
    return [{k:v for k,v in j.items() if k not in ("project_file","asset_digest")} for j in plan["jobs"]]


def _plan(project,request):
    scene = _scene(request)
    film = scene.request["steps"][0]["options"]
    if "background" in film.get("keep",[]):
        raise ValueError("背景の維持と自然環境の変更は同時に指定できません")
    if film.get("lighting") and any(row["op"]=="climate" for row in request["options"]["edits"]):
        raise ValueError("天候の変更と映像の照明指定が同じ空を制御します。どちらかを指定してください")
    # 原本の人物、参照素材、画角、出力手段まで検査。ここでは別版を生成しない。
    edit = world_edit.run(project,_world(request),plan_only=True)["plan"]
    if "frame_objects" in film:
        # 配置前の地面にはまだ対象がない。編集後の配置と撮影の両方を事前に照合する。
        from . import world_frame
        kinds = film["frame_objects"]
        world_frame.require(edit["after"]["studio"].get("counts",{}),kinds)
        world_frame.check_wind(world_edit._read(project)["world"],kinds)
        plain = deepcopy(request)
        del plain["steps"][0]["options"]["frame_objects"]
        reduce = plain["steps"][0]["options"].pop("reduce_overlap",None)
        source,env = workflow.plan(project,_scene(plain))
        job = source["jobs"][0]
        job["options"]["frame_objects"] = kinds
        if reduce:
            job["options"]["reduce_overlap"] = True
        world_frame.operations(job)
        source["operations"] = [op for job in source["jobs"] for op in job["operations"]]
    else:
        source,env = workflow.plan(project,scene)
    job = dict(kind="world.film",version=1,request=request,world=edit,
               jobs=_jobs(source),source_sha256=edit["source_sha256"],
               original_assets=source["jobs"][0]["asset_digest"],
               operations=["world.edit","verify.world",*source["operations"]])
    return job,env


def _confirm(project,plan):
    from . import scene_tools
    from .. import spec
    world_edit._confirm(project,plan["world"])
    if scene_tools._inputs(project,spec.normalize(world_edit._read(project)))!=plan["original_assets"]:
        raise ValueError("元の人物または共有素材が変更されました")


def _verify_world(folder,plan,report):
    world = folder/"environment/world"
    if world.resolve()!=folder.resolve()/"environment/world":
        raise ValueError("検査対象の環境が出力先の外を参照しています")
    if (not report.get("ok") or not report.get("checked") or report["plan"]!=plan["world"]
            or report["audit"]["geometry_sha256"]!=plan["world"]["geometry_sha256"]):
        raise ValueError("環境の保存結果が計画と一致しません")
    expected = report["audit"]["files"]
    actual = world_edit.source_files(world)
    paths = [p.relative_to(world).as_posix() for p in actual if p.is_relative_to(world)]
    if recovery.files(world,paths)!=expected:
        raise ValueError("検査済みの自然環境が変更されました")
    return world


def run(source,request,out=None,*,plan_only=False,resume=None,checkpoint=None):
    from .. import spec
    from ..game_review.plan import validate_out_dir
    project = world_edit._project(source)
    previous = None
    if resume is not None:
        path = Path(resume)
        if path.name!="plan.json" or request is not None or path.is_symlink():
            raise ValueError("保存した工程表 plan.json を指定してください")
        previous = path.resolve().parent
        stored = world_edit._read(path)
        request = stored["request"]
    choice(request)
    plan,env = _plan(project,request)
    if previous and plan!=stored:
        raise ValueError("連続制作の原本、素材または工程表が変化しました。再計画してください")
    _confirm(project,plan)
    report = dict(ok=True,executed=False,checked=False,scope="world.film.plan",plan=plan,environment=env)
    if out is None:
        if not plan_only:
            raise ValueError("実行には新規出力先を指定してください")
        return report
    folder = validate_out_dir(project,out)
    _,link = spec.borrow(world_edit._read(project))
    if (link and folder.is_relative_to(link)) or (previous and folder.is_relative_to(previous)):
        raise ValueError("参照する人物作品や前回の出力先の外に保存してください")
    missing = [key for key,v in env.items() if not v["ok"]]
    if missing and not plan_only:
        raise ValueError("連続制作に必要な機能がありません "+", ".join(missing))
    folder.mkdir(parents=True,exist_ok=False)
    recovery.save(folder/"plan.json",plan)
    if plan_only:
        return report
    report.update(scope="world.film",folder=str(folder),ok=False,executed=True,state="hold",completed=[],
                  resume_argv=["produce",str(project),"--resume",str(folder/"plan.json"),"--out","<新規出力先>"])
    try:
        edit = world_edit.run(project,_world(request),folder/"environment")
        if not edit.get("ok"):
            raise ValueError(edit.get("error","環境の制作に失敗しました"))
        world = _verify_world(folder,plan,edit)
        report.update(world=str(world),audit=edit["audit"])
        report["completed"].append("world.edit")
        _confirm(project,plan)
        if checkpoint:
            # 応答待ちの中断や取消から、旧条件の撮影が再開されないようにする。
            try:
                recovery.save(folder/"plan.json",dict(plan,interrupted="awaiting_update"))
                revision = checkpoint(plan,("world.edit",))
                revised = revision["plan"]
                if (revised["world"]!=plan["world"] or revised["original_assets"]!=plan["original_assets"]
                        or _world(revised["request"])!=_world(request)):
                    raise ValueError("確認済みの配置や原本が変わるため撮影できません")
                if not all(v["ok"] for v in revision["environment"].values()):
                    raise ValueError("変更後の撮影に必要な機能がありません")
                _confirm(project,plan)
                _verify_world(folder,plan,edit)
                plan,request = revised,revised["request"]
                report.update(plan=plan,environment=revision["environment"])
                recovery.save(folder/"plan.json",plan)
            except (ValueError,OSError,RuntimeError,ArithmeticError,LookupError,TypeError,ImportError) as exc:
                report.pop("resume_argv",None)
                report["interrupted"] = getattr(exc,"code","unavailable")
                recovery.save(folder/"plan.json",dict(plan,interrupted=report["interrupted"]))
                raise ValueError(str(exc)) from exc
        # 撮影には、保存後の再構築に通った別版だけを渡す。
        take = _scene(request)
        actual,_ = workflow.plan(world/"project.json",take)
        if _jobs(actual)!=plan["jobs"]:
            raise ValueError("編集後の撮影条件が事前計画と一致しません")
        movie = workflow.run(world,take,folder/"scene",False)
        if not movie.get("ok") or not movie.get("checked"):
            raise ValueError(movie.get("error","映像を検査できません"))
        if world_edit._read(folder/"scene/plan.json")!=actual:
            raise ValueError("撮影に使った人物または背景が変わりました")
        _verify_world(folder,plan,edit)
        _confirm(project,plan)
        if "object_review" in movie:
            report["object_review"] = movie["object_review"]
        report["completed"].append("scene.run")
        report.update(ok=True,checked=True,state="ready",selected=str(folder),
                      video=movie["video"],artifacts=movie["artifacts"])
    except (ValueError,OSError,RuntimeError,ArithmeticError,KeyError,TypeError,ImportError) as exc:
        report.update(error=str(exc),selected=None)
    recovery.save(folder/"result.json",report)
    return report
