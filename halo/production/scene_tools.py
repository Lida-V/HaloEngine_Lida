"""AP11。街の同じ設計を、人物の動画または実時間の操作検査に使う。"""
from contextlib import redirect_stdout
from fractions import Fraction
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from .. import game_review, spec
from ..film import video
from ..game_review.plan import resolve_project_file, validate_out_dir
from . import recovery, tools


class EncodingError(RuntimeError):
    """映像の書き出し・再読込に限り、同条件の別エンコーダを試せる。"""


def artifacts(kind):
    files = ["game_walk.png","ap10.save"] if kind=="game" else ["walk.mp4","film_walk.png"]
    return [*files,"measurement.json"]


def _encoders():
    try:
        exe = video.ffmpeg()
        video.ffprobe()
    except RuntimeError:
        return []
    # 環境変数で指定済みの方式や非GPLの指定は、再試行でも上書きしない。
    try:
        first = video.pick_encoder(exe)
    except RuntimeError as exc:
        raise ValueError(str(exc)) from exc
    if os.environ.get("HALO_VIDEO_ENCODER","").strip():
        return ["ffmpeg"]
    return ["ffmpeg","mpeg4"] if first!="mpeg4" and "mpeg4" in video._available_encoders(exe) else ["ffmpeg"]


def _inputs(project,config):
    """AP10の共有素材に加えて、直下の設定と呼び出した人物・背景も照合する。"""
    from ..core.base import ROOT
    from ..world.models import asset_path
    c = config["character"]
    base = ROOT/"assets/base"/c["base"]
    paths = {base/"base.json",base/"base.npz"}
    if (base/"base.json").is_file():
        images = json.loads((base/"base.json").read_bytes())["images"]
        paths.update(base/name for name in images.values())
    folders = [project.parent]
    if c.get("from"):
        folders.append(Path(c["from"]))
    for item in config["world"]["items"]:
        if item["type"]=="asset":
            paths.add(asset_path(item.get("file"),project.parent))
    digest = sha256()
    for folder in folders:
        digest.update(game_review.collect_shared_assets(folder)["asset_digest"].encode())
        paths.update(folder.glob("*.json"))
    for path in sorted(paths):
        if not path.is_file():
            raise ValueError(f"場面に必要な素材がありません {path}")
        digest.update(str(path.resolve()).encode())
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def plan(source,kind,seconds,*,options=None,verify_jump=False,controls=None):
    """副作用のない計画。既存カットやゲームの設定は書き換えない。"""
    if kind not in ("film","game"):
        raise ValueError("場面の処理には film または game を指定してください")
    game = kind=="game"
    if type(verify_jump) is not bool or (verify_jump and not game):
        raise ValueError("ジャンプ入力の検査はゲームの工程だけに指定できます")
    minimum,fps = (2,60) if game else (.25,24)
    if controls is not None:
        if not game or verify_jump:
            raise ValueError("操作列はゲーム専用で、標準のジャンプ検査とは併用できません")
        minimum = 1
    if type(seconds) not in (int,float) or not minimum<=seconds<=30:
        raise ValueError(f"{kind} の尺は {minimum}〜30秒です")
    frames = round(seconds*fps)
    if not math.isclose(seconds,frames/fps,abs_tol=1e-8):
        raise ValueError(f"{fps}fpsで指定の尺が整数コマになるようにしてください")
    if controls is not None:
        from . import game_sequence
        game_sequence.validate(controls,seconds)
    project,raw = resolve_project_file(source)
    if project.name!="project.json":
        raise ValueError("街の作品フォルダまたは project.json を指定してください")
    config = spec.normalize(raw)
    # World Studio は樹木や岩を world.studio に置く。人物単体の既定床とは区別する。
    ground = (raw.get("world") or {}).get("ground")
    if not config["world"]["items"] and (game or not ground or config["world"]["ground"]["type"]=="none"):
        raise ValueError("人物映像は背景または地面、ゲーム検査は world.items のある作品を指定してください")
    if not config.get("character"):
        raise ValueError("人物を配置した作品を指定してください")
    if game and config["game"] is None:
        raise ValueError("ゲームの操作と保存再開の検査には game の設定が必要です")
    if game and options is not None and options!={"target":"lida_face"}:
        raise ValueError("ゲーム検査には対象人物だけを指定できます")
    if options and options.get("target") and config["character"]["base"]!=options["target"]:
        raise ValueError("指定された人物と作品の人物が一致しません")
    if options and options.get("target")=="lida_face":
        from ..identity import require_lida
        require_lida(project)
    # show=False でも play.run は非表示の窓を初期化する。
    window = "window" if sys.platform=="win32" else "sdl"
    job = dict(kind=kind,project_file=str(project),seconds=seconds,fps=fps,frames=frames,
               size=[640,360],asset_digest=_inputs(project,config),
               operations=list(game_review.GAME_STEPS if game else game_review.FILM_STEPS),
               requires=["compute","render",window if game else "movie"],
               encoders=[] if game else _encoders())
    if controls is not None:
        from copy import deepcopy
        job["controls"] = deepcopy(controls)
        job["operations"].append("game.controls")
    if verify_jump:
        job["verify_jump"] = True
    if not game:
        activity = (options or {}).get("motion","walk")
        if activity not in ("walk","run","idle","jump","turn"):
            raise ValueError("映像で指定できない動作です")
        speed = {"walk":1.3,"run":2.8}.get(activity,0.)
        action = dict(type=activity)
        if speed:
            action["speed"] = speed
        if activity in ("turn","jump"):
            if seconds<1.:
                raise ValueError("踏切と着地、または90度の向きの変化を収めるには1秒以上が必要です")
            # 踏み切り前・踏み替え前の準備も等速で解く。画面に出すのは指定尺だけ。
            lead = max(0,(36 if activity=="jump" else 34)-frames)
            if lead:
                job["lead_frames"] = lead
                job["operations"].append("crop.preroll")
            action.update(wait=0.)
            if activity=="turn":
                action.update(angle=90,seconds=1.2)
        distance = {"walk":3.4,"run":4.,"idle":3.6,"turn":4.,"jump":4.6}[activity]
        job["shot"] = dict(name=activity,seconds=seconds,motion=action,
                           camera=dict(target="body",yaw=25.,pitch=8.,lens=45.,distance=distance))
        if activity!="walk":
            job["operations"].insert(1,"motion."+activity)
    if options:
        job["options"] = options
    if options and not game:
        if "full_frame" in options and type(options["full_frame"]) is not bool:
            raise ValueError("full_frame は真偽値で指定してください")
        if options.get("full_frame"):
            job["operations"].append("verify.full_frame")
        if options.get("no_vfx") and (raw.get("vfx") or any(
                shot.get("vfx") for shot in (raw.get("movie") or {}).get("shots",[]))):
            raise ValueError("既存のVFXがあります。元作品の効果は消しません")
        if activity=="idle" and options.get("record_contacts"):
            raise ValueError("待機中の人物には足音を付けられません")
        from .scene_request import follow_mode
        mode = follow_mode(options,activity)
        if mode:
            gap = max(distance,2.35*config["character"]["body"]["height"])
            yaw = 0. if mode=="front" else 180.
            job["shot"]["camera"].update(follow=True,yaw_from="body",yaw=yaw,distance=gap)
            job["operations"].insert(1,"camera."+mode)
        if options.get("match_size"):
            raise ValueError("大きさの維持には前の映像の全コマの計測結果が必要です")
        if "height_ratios" in options:
            from . import scene_scale
            scene_scale.validate(options,frames)
            at = job["operations"].index("camera_framing_check")
            job["operations"].insert(at,"camera.match_height")
            job["operations"].append("verify.height_match")
        if options.get("fixed"):
            # 固定で俯角を付けると手前に来た足が下端を越える。体の中心から水平に撮り、
            # 最終位置での距離は身長、横方向の移動量は画角に収まるように決める。
            travel = speed*seconds
            gap = max(3.6,2.5*config["character"]["body"]["height"])
            gap = max(gap,distance)
            angle = min(20.,math.degrees(math.atan(.23*gap/travel))) if travel else 20.
            job["shot"]["camera"].update(follow=False,pitch=0.,yaw=angle,distance=gap+travel)
        for key in ("interval","intervals"):
            if key in options and (not options.get("vfx") or options[key] is None):
                raise ValueError("単一の粒子の表示区間は vfx と一緒に指定してください")
        if options.get("lighting") or options.get("vfx") or options.get("layers"):
            from . import scene_effects
            effect = scene_effects.plan(project,raw,lighting=options.get("lighting"),
                                        vfx=options.get("vfx"),amount=options.get("amount",1.),
                                        seconds=(frames+job.get("lead_frames",0))/fps,
                                        layers=options.get("layers"),motion=activity,speed=speed,
                                        interval=options.get("interval"),intervals=options.get("intervals"),
                                        lead_frames=job.get("lead_frames",0))
            job["effects"] = effect
            job["requires"] = list(dict.fromkeys(job["requires"]+effect["requires"]))
            job["operations"][1:1] = effect["operations"]
        if "frame_objects" in options:
            from . import world_frame
            kinds = options["frame_objects"]
            world_frame.validate(options)
            world_frame.check_wind(config["world"],kinds)
            from . import world_edit
            world_frame.require(world_edit.inspect_source(project)["studio"].get("counts",{}),kinds)
            world_frame.operations(job)
    return job


def _probe(path,job):
    """ffprobe に全コマを復号させる。メタデータ上の予定コマ数では合格にしない。"""
    cmd = [video.ffprobe(),"-v","error","-count_frames","-select_streams","v:0",
           "-show_entries","stream=nb_read_frames,width,height,avg_frame_rate,duration",
           "-of","json",str(path)]
    try:
        result = subprocess.run(cmd,capture_output=True,check=True,timeout=90)
        stream = json.loads(result.stdout)["streams"][0]
        valid = (not result.stderr.strip() and int(stream["nb_read_frames"])==job["frames"]
                 and [stream["width"],stream["height"]]==job["size"]
                 and Fraction(stream["avg_frame_rate"])==job["fps"]
                 and abs(float(stream["duration"])-job["seconds"])<.5/job["fps"])
    except (KeyError,IndexError,TypeError,ValueError,ZeroDivisionError,subprocess.SubprocessError) as exc:
        raise EncodingError("動画を再読込できません") from exc
    if not valid:
        raise EncodingError("再読込した動画の尺、コマ数、映像サイズまたは復号結果が不一致です")
    return stream


def _movement(motion,action,start=0):
    """指示した動作が、計算された軌道と接地に現れているかを計測する。"""
    import numpy as np
    hips = np.asarray(motion.A["hips"])[start:]
    facing = np.asarray(motion.A["facing"])[start:]
    air = ~(np.asarray(motion.touch["L"],bool) | np.asarray(motion.touch["R"],bool))
    air = air[start:]
    if not np.isfinite(facing).all() or not np.isfinite(hips).all():
        raise ValueError("動作の計測に必要な位置または向きが不正です")
    move = float(np.linalg.norm(hips[-1,:2]-hips[0,:2]))
    angle = float(facing[-1]-facing[0])
    name = action["type"]
    if name=="jump" and (not air.any() or air[0] or air[-1] or np.ptp(hips[:,2])<.1):
        raise ValueError("ジャンプの浮上と着地を確認できません")
    if name=="turn" and abs(angle-action["angle"])>15.:
        raise ValueError(f"方向転換が目標角度に届きません {angle:.1f}度")
    if name=="idle" and (move>.2 or air.any()):
        raise ValueError("その場での待機を確認できません")
    if name=="run" and (move<.1 or (motion.F>=24 and not air.any())):
        raise ValueError("走行の移動と浮遊を確認できません")
    return dict(type=name,travel_m=move,vertical_m=float(np.ptp(hips[:,2])),
                facing_delta_deg=angle,airborne_frames=int(air.sum()))


def _rear_track(motion,camera,start):
    return _follow_track(motion,camera,start,front=False)


def _front_track(motion,camera,start):
    return _follow_track(motion,camera,start,front=True)


def _follow_track(motion,camera,start,*,front):
    """各コマの腰の向きと、人物・カメラの実際の水平軌道を照合する。"""
    import numpy as np
    side = "正面" if front else "後方"
    body = np.asarray(motion.A["body"])[start:,:2]
    eye = np.asarray(camera.eye)[start:,:2]
    heading = np.radians(np.asarray(motion.A["facing"])[start:])
    if (body.shape!=eye.shape or len(body)<2 or heading.shape!=(len(body),)
            or not all(np.isfinite(v).all() for v in (eye,body,heading))):
        raise ValueError(f"{side}追従の軌道が不正です")
    axis = np.column_stack((np.sin(heading),-np.cos(heading)))
    if not front:
        axis = -axis
    gap = eye-body
    depth = (gap*axis).sum(axis=1)
    lateral = (gap*axis[:,::-1]*[1,-1]).sum(axis=1)
    off_axis = np.degrees(np.arctan2(abs(lateral),depth))
    # 正面では既定の斜め25度のまま撮影した場合も検出する。
    if depth.min()<=0 or off_axis.max()>30 or (front and off_axis.mean()>15):
        raise ValueError(f"人物の{side}から外れた撮影です")
    # 前に進んだ距離に対しカメラが置き去りになっていないか、途中の停止も調べる。
    travel = body[-1]-body[0]
    length = float(np.linalg.norm(travel))
    offset = float(np.ptp(np.linalg.norm(gap,axis=1)))
    if length<.01 or offset>.45:
        raise ValueError("人物の移動またはカメラとの距離の維持を確認できません")
    advance = float((eye[-1]-eye[0]) @ travel/length)
    if not .35*length<=advance<=1.65*length:
        raise ValueError("カメラが人物の移動に追従していません")
    result = dict(frames=len(body),max_angle_deg=float(off_axis.max()),
                  distance_range_m=offset,subject_travel_m=length,camera_advance_m=advance)
    result["min_front_m" if front else "min_rear_m"] = float(depth.min())
    if front:
        result["mean_angle_deg"] = float(off_axis.mean())
    return result


def _film(project,job,out,encoder):
    import numpy as np
    from PIL import Image
    from ..stage import Stage
    _,raw = resolve_project_file(project)
    start = job.get("lead_frames",0)
    shot = dict(job["shot"],seconds=(start+job["frames"])/job["fps"])
    if job.get("effects"):
        from . import scene_effects
        raw,shot = scene_effects.apply(raw,shot,job["effects"],out)
    stage = Stage(spec.normalize(raw),project.parent,model_target="film")
    size = tuple(job["size"])
    motion = stage.plan([shot],job["fps"],size)
    if motion.F!=start+job["frames"] or not all(np.isfinite(a).all() for a in (motion.D,motion.P,motion.root)):
        raise ValueError("街の歩行の尺または姿勢に異常があります")
    movement = _movement(motion,shot["motion"],start)
    camera, = motion.cams
    options = job.get("options",{})
    if "frame_objects" in options:
        from . import world_frame
        composition = world_frame.fit(stage,motion,start,options["frame_objects"],
                                      front=bool(options.get("front")),
                                      reduce_overlap=options.get("reduce_overlap",False))
    fixed = options.get("fixed")
    if fixed and not (np.allclose(camera.view,camera.view[0],rtol=0,atol=1e-7)
                      and np.allclose(camera.lens,camera.lens[0],rtol=0,atol=1e-7)):
        raise ValueError("カメラを固定する指定と実際の画角が一致しません")
    tracking = {}
    if options.get("front"):
        tracking["front"] = _front_track(motion,camera,start)
    elif options.get("rear_follow"):
        tracking["rear_follow"] = _rear_track(motion,camera,start)
    if any(trace["frames"]!=job["frames"] for trace in tracking.values()):
        raise ValueError("カメラ追従の計測コマ数と映像の尺が一致しません")
    if "height_ratios" in options:
        from . import scene_scale
        original = scene_scale.apply(stage,motion,start,options["height_ratios"])
    outside = {}
    for key in ("face","hips","foot_l","foot_r"):
        xy = camera.screen(motion.A[key])[start:]
        if not np.isfinite(xy).all():
            raise ValueError("歩行のカメラ座標が不正です")
        count = int(np.count_nonzero(((xy<0)|(xy>1)).any(axis=1)))
        if count:
            outside[key] = count

    samples = [] if job.get("effects",{}).get("timed") else None
    picture = out/"film_walk.png"
    if os.path.lexists(picture):
        raise FileExistsError(f"同名の確認図があります {picture}")
    middle = None

    def images():
        nonlocal middle
        for f in range(start,motion.F):
            try:
                frame = stage.draw(motion,f)
            except (RuntimeError,OSError) as exc:
                # 描画エラーが FFmpeg の失敗として再試行されないようにする。
                raise ValueError(f"{f}コマ目の描画に失敗しました {exc}") from exc
            if frame is None or frame.shape!=(size[1],size[0],3) or frame.dtype!=np.uint8:
                raise ValueError(f"{f}コマ目の描画形式が不正です")
            if samples is not None:
                samples.append(scene_effects.measure(motion,job["effects"],f))
            if f==start+job["frames"]//2:
                middle = frame.copy()
            yield frame

    path = out/"walk.mp4"
    try:
        info = video.write(path,images(),job["fps"],encoder=None if encoder=="ffmpeg" else encoder,new=True)
    except (RuntimeError,subprocess.SubprocessError) as exc:
        raise EncodingError(str(exc)) from exc
    if middle is None:
        raise EncodingError("確認図に使う中間コマが出力されませんでした")
    stream = _probe(path,job)
    # 確認図の保存失敗を動画の符号化エラーとして再試行しない。
    with picture.open("xb") as output:
        Image.fromarray(middle).save(output, format="PNG")
    details = dict(frames=motion.F-start,fps=job["fps"],seconds=job["seconds"],size=job["size"],
                   encoder=info["encoder"],decoded=stream,outside_frames=outside,motion=movement)
    if start:
        details.update(lead_frames=start,solved_frames=motion.F)
    details.update(tracking)
    if fixed:
        details["fixed_camera"] = True
    issues = ["映像で顔、腰または足が画面から外れます"] if outside else []
    if options.get("full_frame"):
        from . import scene_framing
        framing = details["full_frame"] = scene_framing.evaluate(stage,motion,start)
        if not framing["checked"]:
            issues.append("全身の構図を確認できません "+framing["error"])
        elif framing["outside"]:
            issues.append(f'人物の頂点が画面の外に出るコマが {len(framing["outside"])} 枚あります')
        if "height_ratios" in options:
            match = details["height_match"] = scene_scale.verify(
                framing,camera,start,size[1],options["height_ratios"],original)
            if not match["checked"]:
                issues.append("全コマの人物の大きさを照合できません")
            elif match["max_error_px"]>match["tolerance_px"]:
                issues.append(f'人物の高さが基準から最大 {match["max_error_px"]:.3f} 画素ずれます')
    if "frame_objects" in options:
        from . import frame_visibility
        kinds = options["frame_objects"]
        checked = world_frame.verify(stage,motion,start,kinds,composition)
        details["object_frame"] = checked
        if checked["outside"]:
            issues.append("指定した木や岩の頂点が画面外に出ています")
        # 角度と遮蔽を分けて記録し、実際に見えるかの判断材料を残す。
        details["object_visibility"] = frame_visibility.evaluate(stage,motion,start,kinds)
    files = ["walk.mp4","film_walk.png"]
    if job.get("effects"):
        details["effects"] = scene_effects.verify(stage,motion,job["effects"],samples)
        if start and "frame" in details["effects"]:
            details["effects"]["source_frame"] = details["effects"]["frame"]
            details["effects"]["frame"] -= start
        files.extend(job["effects"]["artifacts"])
    if job.get("options",{}).get("record_contacts"):
        from . import scene_sound
        details["contacts"] = [dict(event,frame=event["frame"]-start)
                               for event in scene_sound.contacts(stage,motion) if event["frame"]>=start]
    return details,files,issues


def _game(project,job,out):
    script = {"controls":job["controls"]} if "controls" in job else {}
    stats = game_review.run_game_check(project,out,frames=job["frames"],size=tuple(job["size"]),**script)
    if "save_file" in stats and stats["save_file"] != str(out/"ap10.save"):
        raise ValueError(f"今回の進行を所定の場所に保存できませんでした。保存先を確認してください {stats['save_file'] or out}")
    if "representative_image" in stats and stats["representative_image"] != str(out/"game_walk.png"):
        raise ValueError(f"今回の確認図を所定の場所に保存できませんでした。保存先を確認してください {stats['representative_image'] or out}")
    play,geo = stats["play"],stats["geo"]
    issues = []
    if not stats["source_unchanged"] or stats["frames"]!=job["frames"]:
        issues.append("実時間検査の素材またはコマ数が不一致です")
    if script:
        from . import game_sequence
        issues.extend(game_sequence.issues(job["controls"],stats))
        if not play["all_finite"]:
            issues.append("操作検査中の姿勢または位置に異常があります")
    elif not play["all_finite"] or play["travel_m"]<=.3 or not 1<=play["input_lag_frames"]<=5:
        issues.append("操作に対する移動量または入力応答が基準外です")
    if job.get("verify_jump") and not (0 < play.get("jump_lift_m",0) < math.inf):
        issues.append("ジャンプ入力を含む検査で腰の上昇を確認できません")
    if (not play["save_resume_checked"] or not play["save_resume_ok"]
            or (not script and (play["saved_origin_dist_m"] or 0)<.1)):
        issues.append("移動後の保存・再開を確認できません")
    if not geo["samples"] or geo["below_ground_frames"]:
        issues.append("接地の標本が不足するか、地面への沈み込みがあります")
    if stats["perf"]["effective_fps"]<=0:
        issues.append("実時間の描画負荷を確認できません")
    return stats,["game_walk.png","ap10.save"],issues


def execute(source,job,out,*,encoder="ffmpeg"):
    """既存の制作・検査を別の出力先で実行し、呼出側へ検査結果を返す。"""
    if not isinstance(job,dict) or plan(source,job.get("kind"),job.get("seconds"),options=job.get("options"),
                                       verify_jump=job.get("verify_jump",False),controls=job.get("controls"))!=job:
        raise ValueError("計画時から素材・条件・実行環境が変わりました。再計画してください")
    project = Path(job["project_file"])
    out = validate_out_dir(project,out)
    _,raw = resolve_project_file(project)
    config = spec.normalize(raw)
    if config["character"].get("from") and out.is_relative_to(config["character"]["from"]):
        raise ValueError("出力先は参照する人物の作品外に指定してください")
    missing = [k for k,v in tools.readiness(job["requires"]).items() if not v["ok"]]
    if missing:
        raise ValueError("場面の処理に必要な機能を確認してください "+"、".join(missing))
    if job["kind"]=="film" and encoder not in job["encoders"]:
        raise ValueError("この計画で使用できないエンコーダです")
    out.mkdir(parents=True,exist_ok=False)
    with redirect_stdout(sys.stderr):
        if job["kind"]=="game":
            details,files,issues = _game(project,job,out)
        else:
            details,files,issues = _film(project,job,out,encoder)
    if _inputs(project,config)!=job["asset_digest"]:
        raise ValueError("制作中に原本が変わりました。成果物を採用できません")
    artifacts = [p for p in files if (out/p).is_file() and (out/p).stat().st_size]
    if artifacts!=files:
        issues.append("成果物が不足しています")
    recovery.save(out/"measurement.json",details,new=True)
    return dict(executed=True,checked=True,ok=not issues,issues=issues,
                artifacts=[*artifacts,"measurement.json"],details=details)
