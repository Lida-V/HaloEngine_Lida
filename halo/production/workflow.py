"""同じ作品から人物の映像と実時間のゲーム検査を組み立てる。"""
from contextlib import redirect_stdout
from copy import deepcopy
import json
from pathlib import Path
import re
import sys

from . import recovery,tools

# 検査したいゲームと、実際に起動・新規制作したいゲームを区別する。
_LOCATION = r"(?:(?:この|同じ)?(?:街|町|広場|ステージ|シーン|作品)|同じ場所)(?:の中で|の|を|で|にて|では)?"
_PLACE = rf"(?:{_LOCATION})?"
_ACTIONS = {
    "walk":r"歩く|歩いている|歩いて|歩かせる|歩行する|歩行",
    "run":r"走る|走っている|走って|走らせる|走行する|走行|駆ける|駆け抜ける|ランニング(?:する)?",
    "idle":r"(?:その場で)?(?:待機(?:している|して|する|いる)?|立ち姿|佇む|たたずむ|静止する|立ち止まる)",
    "jump":r"(?:その場で)?(?:ジャンプ(?:する|している|して)?|跳ぶ|飛び跳ねる|跳躍(?:する)?)",
    "turn":r"(?:その場で)?(?:ターン(?:する|している|して)?|方向転換(?:する)?|向きを変える|振り向く)",
}
_ACTION = "|".join(f"(?P<{name}>{words})" for name,words in _ACTIONS.items())
_FILM = re.compile(_PLACE+rf"(?:人物[がをに])?(?:{_ACTION})(?:様子を|ところを|姿を|シーンの?|の)?"
                   r"(?:映像|動画|ムービー|MP4)(?:を|も|に|で)?"
                   r"(?:(?:作って|作成|出力|制作|書き出|保存|レンダリング|見せて|撮って)(?:して|し|する|したい|したいです|す|してほしい)?)?",re.I)
_GAME = re.compile(_PLACE+r"(?:ゲーム(?:の|で|を)?|プレイの|実時間の)"
                   r"(?:(?:動かした|操作した|プレイした)(?:とき|時)の)?"
                   r"(?:(?:入力応答|操作性?|負荷|動作|接地|接触|当たり判定|保存(?:と|・|後の?|した後[にの]?)再開|保存再開|セーブ(?:と|・|後の)?ロード|再開)"
                   r"(?:と|や|・|、|,)?)*(?:を|も|の)?"
                   r"(?:できるか)?"
                   r"(?:(?:テスト|動作確認|検査|確認|検証|チェック)(?:を?(?:やって|行って|行い)|して|し|する|したい(?:です)?|できますか\??)?|調べて|確かめて|試して)")
# 「さっきと同じ」は呼出側が指定した街を使う。過去の作品を検索しない。
_CONTROLS = re.compile(rf"(?:(?P<place>(?:(?:さっき|先ほど|直前)と(?=同じ))?{_LOCATION})[、,]?)?"
                       r"(?:(?P<game>ゲーム)(?:の(?:方|ほう))?(?P<only>だけ|のみ)?(?:で|の|は)?[、,]?)?"
                       r"(?:移動[と・]ジャンプ|ジャンプ[と・]移動)(?:の操作)?"
                       r"(?:が(?:ちゃんと|正常に|きちんと)?(?:効くか|できるか|反応するか))?"
                       r"(?:だけ|のみ)?[をも]?(?P<test>確かめて|調べて|試して|チェックして|検査して|確認して)"
                       r"(?:みて)?(?:ください|くれる\??|ほしい)?")
_WITHOUT_VIDEO = r"(?:動画|映像)(?:は|も)?(?:いらない|要らない|要りません|不要|なし|作らないで)(?:よ|です|で)?"
_NO_FILM = re.compile(rf"^{_WITHOUT_VIDEO}[、。,]+|[、。,]+{_WITHOUT_VIDEO}$")
_TIME = re.compile(r"(\d+(?:\.\d+)?)秒(?:間)?(?:の|で|ずつ)?")
_JOIN = re.compile(r"[、。,]*(?:それから|その(?:後|あと)に?|続いて|続けて|次に|および|と|から|さらに|あわせて)?[、。,]*")


def _clause(s,*,standalone=False):
    from . import game_sequence
    if sequence := game_sequence.parse(s,_LOCATION,standalone):
        return sequence
    times = list(_TIME.finditer(s))
    for t in times:
        if re.search(r"[a-zA-Z]$",s[:t.start()]) or re.match(r"(?!mp4)[a-z]",s[t.end():],re.I):
            return None
    if len(times)>1:
        return None
    if times:
        left,right = s[:times[0].start()],s[times[0].end():]
        if left.endswith((".", "-", "+")) or "ずつ" in s:
            return None
        # 尺を抜いた結果が偶然単語になっても「歩2秒く」「ゲー3秒ム」は指示にしない。
        if any(m.start()<len(left)<m.end() for m in re.finditer(
                _ACTION+r"|ゲーム|操作|検査|確認|映像|動画|ムービー|広場|ステージ",left+right)):
            return None
    body = _TIME.sub("",s)
    film = _FILM.fullmatch(body)
    controls = _CONTROLS.fullmatch(body)
    if controls:
        if not (controls["place"] or controls["game"]) or (controls["only"] and not standalone):
            return None
        # 検査全体の長さだけを指定できる。「移動と2秒ジャンプ」等は実行しない。
        if times and times[0].start() not in (0,controls.start("test")):
            return None
    if not film and not controls and not _GAME.fullmatch(body):
        return None
    step = dict(kind="film" if film else "game",seconds=float(times[0][1]) if times else 2.0)
    if controls:
        step["verify_jump"] = True
    if film and film.lastgroup!="walk":
        step["options"] = dict(motion=film.lastgroup)
    return step


def parse(text):
    from . import conditions
    return conditions.parse(text,_plain)


def _plain(text):
    from . import scene_intent
    text = re.sub(r"^(?:まずは|まず)[、,]?","",text)
    text = re.sub(r"(?<=[、。,])(?:動画|映像)の(?:あと|後)[でに]?(?=(?:同じ|この)?(?:街|広場|町|ゲーム))","続いて",text)
    # 「動画不要」は操作検査が単独で完結する場合だけ認める。
    if no_film := _NO_FILM.search(text):
        game = _clause(text[:no_film.start()]+text[no_film.end():],standalone=True)
        if game and game["kind"]=="game":
            return {"steps":[game]}
        return None
    simple = _base(text)
    if simple:
        return simple
    # 先にゲームの指示を切り出し、ゲーム側の時刻・効果を映像に移さない。
    if re.search("ゲーム|実時間|プレイ",text):
        for match in _JOIN.finditer(text):
            if not match[0]:
                continue
            pair = (text[:match.start()],text[match.end():])
            for i,part in enumerate(pair):
                game = _clause(part)
                other = pair[1-i]
                if not game or game["kind"]!="game" or re.search("ゲーム|実時間|プレイ",other):
                    continue
                # 「この街でゲームを検査してから、リダの動画も」の背景は共通。
                film = scene_intent.parse(other,lambda body:_base(body,shared_scene=True))
                if film and len(film["steps"])==1:
                    film["steps"].insert(i,game)
                    return film
        return None
    # 「2秒走る動画」は人物の初稿でも作れる。照明・粒子・効果音を指定した場合は
    # 背景付き映像の工程を選び、原本に実際に背景があるかは計画段階で検証する。
    return scene_intent.parse(text,lambda body:_base(body,shared_scene=scene_intent.has_effect(text)))


def _base(text,*,shared_scene=False):
    """全体を一つか二つの独立した依頼で説明できる場合に限る。"""
    s = text.rstrip("。!")
    if not shared_scene and not re.search("街|町|広場|ゲーム|実時間|プレイ|シーン|ステージ|作品",s):
        return None
    one = _clause(s,standalone=True)
    if one:
        return {"steps":[one]}
    for match in _JOIN.finditer(s):
        if not match[0]:
            continue
        first = _clause(s[:match.start()])
        second = _clause(s[match.end():])
        if first and second and first["kind"]!=second["kind"]:
            return {"steps":[first,second]}
    return None


def plan(source,choice):
    from . import conditions,scene_tools
    request,decisions = conditions.select(choice.request,source,_plain)
    jobs = []
    for spec in request["steps"]:
        # ゲームの確認用の素材は、映像に限った演出で変更しない。
        options = spec.get("options",{})
        fx = {k:v for k,v in options.items() if k not in ("sounds","gain","levels")}
        if options.get("sounds"):
            fx["record_contacts"] = "step" in options["sounds"]
        settings = {"options":fx} if fx else {}
        if spec.get("verify_jump"):
            settings["verify_jump"] = True
        if "controls" in spec:
            settings["controls"] = spec["controls"]
        film = scene_tools.plan(source,spec["kind"],spec["seconds"],**settings)
        jobs.append(film)
        if options.get("sounds"):
            from . import scene_sound
            jobs.append(scene_sound.plan(film,options["sounds"],options.get("gain",1.0),
                                         levels=options.get("levels")))
    if len({v["asset_digest"] for v in jobs})!=1:
        raise ValueError("計画中に共通素材が更新されました")
    plan = dict(kind="scene",version=1,request=choice.text,project=str(source.resolve()),jobs=jobs,
                operations=[op for job in jobs for op in job["operations"]],
                recovery={"transient_retries":1,"on_failure":"原本を維持。検査済みの工程から別版へ再開可能"})
    if decisions:
        plan["decisions"] = decisions
    keys = dict.fromkeys(["productionworkflow",*(k for job in jobs for k in job["requires"])])
    return plan,tools.readiness(keys)


def run(source,choice,out,preview,prior=None,*,checkpoint=None,reuse=None):
    from . import scene_tools
    from ..game_review.plan import validate_out_dir
    project = source/"project.json" if source.is_dir() else source
    if project.name!="project.json" or not project.is_file():
        raise ValueError("街を含む作品フォルダまたは project.json が必要です")
    project = project.resolve()
    job,env = plan(project,choice)
    if prior is not None:
        if json.loads(prior.read_bytes())!=job:
            raise ValueError("素材、実行方法または工程が変わりました。改めて計画してください")
    result = dict(scope="scene.plan",ok=True,executed=False,checked=False,plan=job,environment=env)
    if not out:
        if preview:
            return result
        raise ValueError("実行には --out で原本外の新規出力先を指定してください")
    folder = validate_out_dir(project,out)
    from .. import spec
    linked = (spec.normalize(json.loads(project.read_bytes())).get("character") or {}).get("from")
    if linked and folder.is_relative_to(Path(linked).resolve()):
        raise ValueError("参照する人物作品の外に新しい出力先を指定してください")
    if prior and folder.is_relative_to(prior.parent.resolve()):
        raise ValueError("再開時は前回の出力先の外に保存してください")
    missing = [k for k,v in env.items() if not v["ok"]]
    if not preview and missing:
        raise ValueError("実行前提が不足しています "+", ".join(missing))
    folder.mkdir(parents=True,exist_ok=False)
    path = folder/"plan.json"
    recovery.save(path,job,new=True)
    if preview:
        return result
    attempts,completed,issues = [],[],[]
    report = dict(scope="scene",folder=str(folder),selected=str(project),executed=False,checked=False,
                  ok=False,state="hold",steps=completed,attempts=attempts,issues=issues,
                  resume_argv=["produce",str(project),"--resume",str(folder/"plan.json"),"--out","<新規出力先>"])

    def execute(stage,dest,method):
        if stage["kind"]=="sound":
            from . import scene_sound
            film = completed[-1]
            if film["job"]["kind"]!="film" or recovery.load_step(folder,film["job"]) is None:
                raise ValueError("音を付ける検査済み映像がありません")
            with redirect_stdout(sys.stderr):
                return scene_sound.execute(folder/film["folder"],stage,dest)
        options = {"encoder":method} if stage["kind"]=="film" else {}
        with redirect_stdout(sys.stderr):
            return scene_tools.execute(project,stage,dest,**options)

    def unchanged():
        first = job["jobs"][0]
        settings = {"controls":first["controls"]} if "controls" in first else {}
        if scene_tools.plan(project,first["kind"],first["seconds"],**settings)["asset_digest"]!=first["asset_digest"]:
            raise ValueError("制作中に原本が変わりました。出力を保留します")

    try:
        while len(completed)<len(job["jobs"]):
            unchanged()
            if checkpoint and completed:
                pending = dict(job,interrupted="awaiting_update")
                waiting = False
                try:
                    kinds = tuple(step["job"]["kind"] for step in completed)
                    # ホスト待ちの間に切断・強制終了しても、未確認の旧計画を再開しない。
                    recovery.replace_plan(path,job,pending)
                    waiting = True
                    revision = checkpoint(deepcopy(job),kinds)
                    unchanged()
                    if any(recovery.load_step(folder,s["job"]) is None for s in completed):
                        raise ValueError("途中変更中に検査済みの成果物が変わりました")
                    if revision["plan"]!=job:
                        if not all(v["ok"] for v in revision["environment"].values()):
                            raise ValueError("変更後の工程に必要な実行環境がありません")
                        job = revision["plan"]
                    recovery.replace_plan(path,pending,job)
                    if len(completed)==len(job["jobs"]):
                        break
                except (ValueError,RuntimeError,ArithmeticError,ImportError,OSError,KeyError,IndexError,TypeError) as exc:
                    # 途中で取り消した旧工程を、保存済み計画から誤って再開させない。
                    report.pop("resume_argv",None)
                    report["interrupted"] = getattr(exc,"code","unavailable")
                    if waiting:
                        recovery.replace_plan(path,pending,dict(job,interrupted=report["interrupted"]))
                    raise ValueError(str(exc)) from exc
            stage = job["jobs"][len(completed)]
            if stage["kind"]=="sound":
                # 再描画で映像や接地コマが変わったら、旧版の音付き出力は使わない。
                stage = dict(stage,film_hashes=completed[-1]["hashes"])
            # 変更版では、引数・素材・成果物が同じ検査済み工程だけを別フォルダに複製する。
            previous = prior.parent if prior else reuse
            step = recovery.run_step(stage,folder,previous,
                                     attempts,execute,scene_tools.EncodingError)
            completed.append(step)
            issues.extend(step["issues"])
        unchanged()
        for step in completed:
            if recovery.load_step(folder,step["job"]) is None:
                raise ValueError("検査後に成果物が変わりました")
        movie = next((s for s in reversed(completed) if s["job"]["kind"] in ("film","sound")),None)
        for step in completed:
            kinds = step["job"].get("options",{}).get("frame_objects")
            if step["job"]["kind"]=="film" and kinds:
                from . import world_frame
                measured = json.loads((folder/step["folder"]/"measurement.json").read_bytes())
                report["object_review"] = world_frame.review(measured,kinds)
        if movie:
            report["video"] = str(folder/movie["folder"]/movie["artifacts"][0])
        report.update(state="ready",selected=str(folder),checked=True,ok=True,
                      artifacts=[str(folder/s["folder"]/p) for s in completed for p in s["artifacts"]])
    except (ValueError,RuntimeError,ArithmeticError,ImportError,OSError) as exc:
        issues.append(str(exc))
        # 外部で原本が更新された場合、その変更には触れず、元版に戻せたとも報告しない。
        try:
            unchanged()
        except (ValueError,RuntimeError,ImportError,OSError):
            report.update(error=str(exc),selected=None,restored=False,state="source_changed")
        else:
            report.update(error=str(exc),restored=True)
    report["executed"] = any("folder" in row for row in attempts)
    recovery.save(folder/"result.json",report,new=True)
    return report


def resume(source,path,out,preview):
    from .routing import identify
    from . import _unique,scene_request
    saved = json.loads(path.read_bytes(),object_pairs_hook=_unique)
    if "interrupted" in saved:
        raise ValueError("途中で変更・中止された旧計画です。新しい依頼で制作してください。")
    request = saved.get("request")
    if isinstance(request,dict):
        choice = scene_request.choice(request)
    elif isinstance(request,str):
        choice = identify(request)
    else:
        raise ValueError("工程表の制作指示が不正です")
    if not choice or choice.operation!="scene.run":
        raise ValueError("街の映像・ゲーム検査の工程表が必要です")
    if out is not None and str(out)=="<新規出力先>":
        raise ValueError("新規の出力先を指定してください")
    result = run(Path(source),choice,out,preview,path.resolve())
    return dict(result,selection=choice.summary())
