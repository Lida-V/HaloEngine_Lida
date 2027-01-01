# Copyright (c) 2026 Lida
"""作品を上書きせず、設計から各ソルバへ渡す入力を作る。"""
from copy import deepcopy
import errno
import json
import math
from pathlib import Path

from .. import film
from ..cli import person
from ..graphics import read_saved_json, save_json_text
from ..spec import normalize


def read(path):
    data = read_saved_json(Path(path), array=None, label="設計")
    if not isinstance(data, dict):
        raise ValueError(f"{path} はJSONオブジェクトで指定してください")
    return data


def encode(data):
    return json.dumps(data, ensure_ascii=False, indent=1, allow_nan=False,
                      default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))


def save(path, data):
    """設計や試算結果を未使用の名前で残す。途中で失敗しても同じ名前で再試行できる。"""
    path = Path(path)
    try:
        text = encode(data)
    except (RecursionError, TypeError) as error:
        raise ValueError("設計をJSONに変換できません") from error
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.lstat()
    except FileNotFoundError:
        # 別案以外に配列の報告もある。保存の直前にも空きと内容を再検査する。
        save_json_text(path, text, None, array=None)
    else:
        raise FileExistsError(errno.EEXIST, "同じ名前の設計があります", str(path))


def source(project):
    path = Path(project).resolve()
    if path.is_dir():
        path /= "project.json"
    return path, read(path)


DEFAULTS = dict(version=1, pace="source", shots=[], tools=["body","contact","audit"], style="自然",
                settings={}, task=None, intent=None, dialogue=None, daily=None, battle=None, acting=None, protect=[], repair=False, joints=False, settle=False,
                weights=None, surface=None, mass_kg=None, ipc_gap_mm=None, video=False, views=False,
                view_frame=None, glb=False, edits=[], pierce=False, touch=False, contacts=[])


def initial(project, *, pace="standard"):
    _, raw = source(project)
    person(normalize(raw))
    shots = (raw.get("movie") or {}).get("shots")
    if not shots:
        shots = [dict(seconds=2.4, motion=dict(type="idle"))]
    return dict(deepcopy(DEFAULTS), pace=pace, shots=shots, ipc_gap_mm=(
        raw["physics"].get("ipc_gap_mm",3) if (raw.get("physics") or {}).get("ipc") else None))


def number(v, lo, hi, label):
    if type(v) not in (int,float) or not math.isfinite(v) or not lo <= v <= hi:
        raise ValueError(f"{label} は {lo}〜{hi}")
    return v


def direct(shot, fps, n):
    """一般カット用の視線反応。合図からの遅れ、見直し、決めの静止は実時間で指定。"""
    d = shot.pop("reaction", None)
    if d is None:
        return
    if not isinstance(d,dict) or set(d)-{"cue","delay","yaw","pitch","hold","return_s"}:
        raise ValueError("reaction の項目を確認してください")
    if shot.get("look") or shot.get("look_at_camera"):
        raise ValueError("既存の視線と reaction は同じカットに指定できません")
    sec = n/fps
    t = number(d.get("cue",0),0,sec,"合図秒")+number(d.get("delay",.15),0,sec,"反応秒")
    f = round(t*fps)
    if f >= n:
        raise ValueError("視線の反応がカット外です")
    shot["look"] = [dict(t=t,yaw=number(d.get("yaw",20),-90,90,"横角"),
                         pitch=number(d.get("pitch",0),-60,60,"縦角"))]
    if d.get("return_s") is not None:
        end = number(d["return_s"],t,sec,"視線を戻す秒")
        if not f < round(end*fps) < n:
            raise ValueError("視線を戻すコマが反応以前かカット外です")
        shot["look"].append(dict(t=end,yaw=0,pitch=0))
    hold = number(d.get("hold",0),0,sec,"静止秒")
    if hold:
        if shot.get("timing") or round(hold*fps)<2 or f+2*round(hold*fps)>=n:
            raise ValueError("静止は timing なし、2コマ以上で、追いつく時間も必要です")
        shot["timing"] = dict(holds=[[t,hold]])


def compile_plan(project,plan):
    from . import pace
    path,raw = source(project)
    config,authored = _validate(deepcopy(raw),plan)
    d,info = pace.apply(authored,config["movie"]["fps"])
    if d is not authored:
        config,d = _validate(raw,d)
    from . import dance
    dance.check(config,d)               # MP31
    if d["edits"] and not d["daily"]:       # 日常動作の長さは解くまで決まらない。解いた後の Direct.check が同じ検査をする
        # MP27。編集のコマは、速度を反映した後の出力コマで数える。
        from .direct import normalize
        m = config["movie"]
        d = dict(d,edits=normalize(dance.expand(d["edits"],m),film.shot_frames(m["shots"],m["fps"]),m["fps"]))
    if d["contacts"] and not d["daily"]:
        # MP26。秒は、速度を反映した後の出力の秒で数える。相手の名前は場面を組んだ後に確かめる。
        from .touch import normalize as contacts
        m = config["movie"]
        d = dict(d,contacts=contacts(d["contacts"],sum(n for _,n in film.shot_frames(m["shots"],m["fps"]))/m["fps"]))
    return path,config,d,authored,info


def check(project,plan):
    """解くときは実際の時刻を返す。編集・保存には inputs を使う。"""
    return compile_plan(project,plan)[:3]


def inputs(project,plan):
    return compile_plan(project,plan)[3]


def _validate(raw,plan):
    from ..performance import PRESETS
    from .pace import MODES
    if not isinstance(plan,dict) or set(plan)-DEFAULTS.keys()-{"support_step","ease_tracks","stride_balance","drape_search","handoff","pins","skin_repair"} or plan.get("version") != 1:
        raise ValueError("設計の版または項目が不正です。--init の設計を確認してください")
    d = deepcopy(DEFAULTS | plan)
    encode(d)
    if d["pace"] not in MODES:
        raise ValueError("pace は standard または source を指定してください")
    if type(d["version"]) is not int:
        raise ValueError("設計の版は整数です")
    for k in ("repair","joints","settle","video","views","glb","pierce","touch"):
        if type(d[k]) is not bool:
            raise ValueError(k+" は真偽値です")
    tools = d["tools"]
    if not isinstance(tools,list) or not tools or any(x not in ("body","contact","muscle","audit","visibility","gait") for x in tools):
        raise ValueError("計測項目を選択してください")
    if type(d.get("skin_repair",False)) is not bool:
        raise ValueError("skin_repair は真偽値です")
    if d.get("skin_repair"):
        if "audit" not in tools or not d["glb"] or d["task"] or d["dialogue"]:
            raise ValueError("肌の局所補正は単独人物の全身検査とGLBの再照合が必要です")
        if d.get("surface") is not None or d.get("pins") or d.get("handoff"):
            raise ValueError("肌の局所補正とほかの表面補正は別々に試してください")
    if "drape_search" in d and (type(d["drape_search"]) is not bool or not isinstance(d["surface"],list)):
        raise ValueError("衣装の探索は表面補正の配列と併用してください")
    if "stride_balance" in d:
        from .stride_balance import validate
        validate(d["stride_balance"],d["protect"])
        if not {"gait","audit"}<=set(tools) or not d["settle"] or any(
                d.get(k) for k in ("pierce","touch","task","dialogue","daily","battle")):
            raise ValueError("接地と軌道の同時補正は固定床の歩行と全身検査が必要です")
    if "ease_tracks" in d:
        from .ease_tracks import validate
        validate(d["ease_tracks"],d["protect"])
        if "gait" not in tools or not d["settle"] or d["pierce"] or d["touch"]:
            raise ValueError("軌道補正には固定床の歩行と接地補正を指定してください")
    if "support_step" in d:
        if type(d["support_step"]) is not bool:
            raise ValueError("support_step は真偽値です")
        if d["support_step"] and ("gait" not in tools or not d["settle"] or d["pierce"] or d["touch"]):
            raise ValueError("支持足の水平補正には gait と settle が必要です。貫通・接触補正とは併用できません")
    if "gait" in tools:
        tools.extend(k for k in ("body","contact") if k not in tools)
    for k in ("task","intent","dialogue","settings"):
        if d[k] is not None and (not isinstance(d[k],dict) or (not d[k] and k!="settings")):
            raise ValueError(k+" の指定が不正です")
    if d["style"] not in tuple(PRESETS) or not isinstance(d["settings"],dict):
        raise ValueError("演技の設定が不正です")
    if not d["task"] and (d["intent"] or d["settings"] or d["style"]!="自然"):
        raise ValueError("意図・運搬の型・細部の指定には task が必要です")
    if d["task"] and d["dialogue"] and not d["intent"]:
        raise ValueError("運搬と会話を併用するときは意図も指定してください")
    for key in ("surface","weights"):
        value = d[key]
        if value is not None:
            names = value if isinstance(value,list) else [value]
            if not names or any(not isinstance(x,str) or not x.strip() for x in names):
                raise ValueError(key+" は部品名または空でない部品名の配列です")
    if d["surface"] is not None:
        if "audit" not in tools or d["dialogue"] or d["task"]:
            raise ValueError("表面補正は通常カットで破綻検査を選択してください")
    if d["repair"] or d["weights"]:
        if "audit" not in tools or d["task"] or d["dialogue"]:
            raise ValueError("手首・重みの修正は通常カットで破綻検査を選択してください。運搬・会話の拘束は保護します")
    if d["joints"] and "audit" not in tools:
        raise ValueError("関節・支持の補正は audit（破綻検査）と一緒に選んでください")
    if not isinstance(d["contacts"],list) or d["contacts"] and not d["touch"]:
        raise ValueError("contacts は touch（接触の検査と補正）と一緒に、配列で指定してください")
    if d["settle"] and (d["task"] or d["dialogue"] or not {"audit","contact"}.issubset(tools)):
        raise ValueError("接地補正は単独の通常カットで contact と audit を選んでください")
    if d["daily"] is not None:              # MP29
        from ..daily.studio import validate as daily
        daily(d)
    if d["battle"] is not None:             # MP30
        from ..battle.studio import validate as battle
        battle(d)
    if d["mass_kg"] is not None:
        number(d["mass_kg"],1,1000,"体重kg")
    physics = raw["physics"] = raw.get("physics") or {}
    gap = d["ipc_gap_mm"]
    if gap is not None:
        if d["task"] or d["dialogue"]:
            raise ValueError("IPC は通常カット専用です。運搬・会話は専用の接触処理を使います")
        physics.update(ipc=True, ipc_gap_mm=number(gap,0,15,"IPC余白mm"))
    else:
        physics.pop("ipc_gap_mm",None)
        physics.pop("ipc",None)
    if not isinstance(d["edits"],list):
        raise ValueError("edits は直接編集の一覧です")
    if not isinstance(d["shots"],list) or not d["shots"] or not all(isinstance(s,dict) for s in d["shots"]):
        raise ValueError("カットが必要です")
    movie = raw.get("movie") or dict(fps=24,size=[960,640])
    raw["movie"] = movie
    movie["shots"] = deepcopy(d["shots"])
    fps = movie.get("fps",24)
    if type(fps) is not int or not 8<=fps<=60:
        raise ValueError("movie.fps は 8〜60 の整数")
    for i, shot in enumerate(movie["shots"]):
        number(shot.get("seconds"),1/fps,120,"秒")
        if shot.get("stretch"):
            film.validate_stretch(shot["stretch"], f"shots[{i}].stretch")
        if shot.get("smear"):
            film.validate_smear(shot["smear"], f"shots[{i}].smear")
    for shot,(_,n) in zip(movie["shots"], film.shot_frames(movie["shots"],fps)):
        if shot.get("reaction") is not None and (d["task"] or d["dialogue"]):
            raise ValueError("運搬・会話の視線は意図・台本から指定します")
        direct(shot, fps, n)
    config = person(normalize(raw))
    m = config["movie"]
    cuts = film.shot_frames(m["shots"],m["fps"])
    total = sum(n for a,n in cuts)
    if not isinstance(d["protect"],list) or any(type(f) is not int or not 0<=f<total
            for f in d["protect"]+([] if d["view_frame"] is None else [d["view_frame"]])):
        raise ValueError(f"保護・確認コマは 0〜{total-1} の整数です")
    if type(d.get("handoff",False)) is not bool or not isinstance(d.get("pins",[]),list):
        raise ValueError("handoff は真偽値、pins は配列です")
    if d.get("handoff") or d.get("pins"):
        if (not {"contact","audit"}<=set(tools) or any(d[k] for k in
                ("task","dialogue","daily","battle","touch","pierce"))):
            raise ValueError("支持点と布の区間補正には単独の通常動作、contact と audit が必要です")
        if any(q.get("foreshorten") or q.get("timing") or q.get("stretch") or q.get("smear") for q in m["shots"]):
            raise ValueError("時間演出・遠近補正・のび縮み・スミアのあるカットでは支持点と布の区間補正は使えません")
        if d.get("pins"):
            from .pin_layer import validate
            validate(d["pins"],cuts,d["protect"])
    from ..acting.scene import check_spec
    check_spec(d,fps)
    if any(isinstance(q.get("motion"),dict) and "pelvis" in q["motion"] for q in movie["shots"]):
        from .pelvis import validate
        validate(d)
    if d["video"] and any(x%2 for x in m["size"]):
        raise ValueError("動画は幅と高さを偶数にしてください")
    return config,d
