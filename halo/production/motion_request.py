"""AP11。人物の既存カットに対する演技の指定を Motion Studio の直接編集に展開する。"""
from copy import deepcopy

from . import actor_intent, performance

_FLAGS = ("bow", "light_bow", "bow_after_wave", "smile", "video", "views", "refine", "skin_repair")
_OPTIONS = ("wave", "wave_size", "mouth", "shot", "peak", "seconds", "fps", "edits", "protect", "keep", "constraints", *_FLAGS)
_FIELDS = dict(joint=("space", "turn", "keep"), finger=("bend", "spread"),
               goal=("space", "follow", "goal", "turn", "swivel", "wrist", "lean", "head", "keep"))
_MAX_EDITS = 64
_AUTO_SKIN_FRAMES = 48   # 肌補正は1コマごとに部品全体の差分をGLBへ保存する。


def idle_seconds(o):
    """既存のカットがない人物に追加する立ち姿の長さ。"""
    if o.get("bow_after_wave"):
        return o.get("seconds",2.)
    return o.get("seconds",.75 if o.get("wave") or o.get("bow") else 2.)


def describe():
    from ..motion_studio import direct
    return dict(
        example=dict(operation="motion.edit", target="lida_face",
                     options=dict(wave="left", peak=13, smile=True, protect=[0], keep=["outfit"],
                                  edits=[dict(part="Head", method="joint", turn=[0, 6, 0],
                                              frame=8, range=[2, 14], hold=[7, 9])])),
        target=["lida_face"], optional_options=list(_OPTIONS), boolean=list(_FLAGS),
        wave=["left", "right"], wave_size=["small"], mouth=["closed", "slightly_open"],
        keep=list(actor_intent.KEEP), seconds=[.25, 30], fps=[8,60],
        edits=dict(max_count=_MAX_EDITS, required=["part", "method", "frame"],
                   optional=["range", "hold"], fields={k:list(v) for k,v in _FIELDS.items()},
                   parts=dict(goal=list(direct.GOALS), joint=list(direct.JOINTS), finger=list(direct.fingers.PARTS))),
        constrained_example=dict(operation="motion.edit",target="lida_face",options=dict(
            wave="right",smile=True,seconds=3,constraints=dict(lock=["Hand.L","Foot.L","Foot.R"],
                                                               highest=dict(part="Hand.R",time=1)))),
        expressive_example=dict(operation="motion.edit",target="lida_face",options=dict(
            wave="right",wave_size="small",smile=True,mouth="closed",seconds=.75,
            constraints=dict(lock=["Hand.L"]))),
        constraints=[
            "wave_size=small は wave で指定した手の前腕と手首の振り角を半分にする。手を上げる目標位置と時刻は同じ。",
            "笑顔（smile=true）に mouth=closed で口を閉じたまま、slightly_open で少し開く。既存の表情・発話・舌の動きは保護。",
            "options.constraints は立ち姿の手振り・会釈1カット。lock で Hand.L、Hand.R、Foot.L、Foot.R の世界位置を指と爪先まで固定。",
            "highest は振る手の最高点。part と開始からの秒 time または frame を指定。任意で世界座標の height_m または goal=[X,Y,Z] [m] を指定。",
            "constraints と edits、highest と peak は併用不可。最高点と固定位置は出力GLBで照合。",
            "原本の主役を別版で編集。カットがない場合だけ seconds で立ち姿の尺を指定可。",
            "wave・bow・edits・口元を指定した笑顔、または既存カットへの skin_repair が必要。手振り、会釈、笑顔は立ち姿に追加。複数カットなら shot を指定。",
            "skin_repair=true で動作に伴う肌の面のつぶれを補正。保護したコマは変更せず、GLBを再確認する。手振り補正との併用可。",
            "refine=true は単一カットの手振りで肘の向きと手の目標を調整し、支持足を補正。下半身の直接編集と併用不可。constraints 併用は反対の手だけを固定し保護コマなしの場合限定。",
            f"片手だけを固定して反対の手を振る新規の立ち姿では refine が既定で有効。{_AUTO_SKIN_FRAMES}コマ以下なら skin_repair も既定で有効。各項目を false で解除。",
            "shot は0始まり。peak・frame・range・hold・protect は全編の通しコマ番号（0始まり）。",
            "fps は作品のフレームレートとの一致条件。未設定の作品は24。既存の動作はリタイミングしない。",
            "peak は手振りの前腕が最大になるコマ。手は2コマ前に目標位置へ達し、手首は1コマ後。会釈のみなら指定コマで頭と胸が最大。",
            "wave と bow の併用時は通常、会釈が先に最大になる。bow_after_wave=true で手を下ろし終えてから会釈する（新規の立ち姿は既定2秒）。light_bow=true で会釈の角度を半分にする。",
            "bow_after_wave は31コマ以上。手振りは最初の約65%（最低26コマ）。peak はその区間の先頭から12コマ以上後、末尾から13コマ以上前。highest との併用は不可。",
            "peak はカット先頭より9コマ以上後、末尾より3コマ以上前。range は1カット内、hold を含め前後2コマ以上で接続。",
            "goal は目標点[m]、space は world か胸基準の chest（手のみ）。joint の turn は親の軸か world の回転[度]。",
            "座標の順は前・左・上。finger の曲げ bend は3関節分の角度、spread は開き[度]。",
            "同じ部位・方式の重複や保護コマへの変更は禁止。各編集の keep は固定する手足の名前。"])


def _frames(value, key):
    if type(value) is not list or any(type(f) is not int or f < 0 for f in value):
        raise ValueError(key+" は0以上の整数コマです")


def _names(value, allowed):
    if (type(value) is not list or any(type(x) is not str or x not in allowed for x in value)
            or len(set(value)) != len(value)):
        raise ValueError("keep の種類または重複を確認してください")


def _edit(e):
    from ..motion_studio import direct
    required = {"part", "method", "frame"}
    if type(e) is not dict or not required <= e.keys() or type(e["method"]) is not str:
        raise ValueError("edits の各編集に part・method・frame が必要です")
    method,part = e["method"],e["part"]
    parts = dict(goal=direct.GOALS, joint=direct.JOINTS, finger=direct.fingers.PARTS)
    if method not in parts or type(part) is not str or part not in parts[method]:
        raise ValueError("method と part の組み合わせを確認してください")
    if e.keys()-required-{"range","hold"}-set(_FIELDS[method]) or any(v is None for v in e.values()):
        raise ValueError(method+" に未対応の項目または空の指定があります")
    _frames([e["frame"]], "frame")
    for key in ("range","hold"):
        if key in e:
            _frames(e[key], key)
            if len(e[key]) != 2 or not e[key][0] <= e["frame"] <= e[key][1]:
                raise ValueError(key+" は frame を含む [始まり, 終わり] です")
    if "keep" in e:
        _names(e["keep"], direct.TIPS)
    for key,limit in (("goal",600),("turn",180),("bend",150)):
        if key in e and (type(e[key]) is not list or len(e[key]) != 3 or any(
                type(v) not in (int,float) or not -limit <= v <= limit for v in e[key])):
            raise ValueError(f"{key} は ±{limit} 以内の3つの数値です")
    for key,lo,hi in (("spread",-60,60),("swivel",-180,180),("head",0,1)):
        if key in e and (type(e[key]) not in (int,float) or not lo <= e[key] <= hi):
            raise ValueError(f"{key} は {lo}〜{hi} の数値です")
    if "lean" in e and type(e["lean"]) is not bool:
        raise ValueError("lean は真偽値です")
    if part == "gaze" and e.get("follow","stay") != "stay":
        raise ValueError("視線の follow は stay です")
    if "goal" not in e and not (any(e.get("turn",[])) or any(e.get("bend",[])) or
                                 e.get("spread") or e.get("swivel")):
        raise ValueError("変化のある角度か目標点を指定してください")


def choice(request):
    from .routing import Choice
    if (type(request) is not dict or request.get("operation") != "motion.edit"
            or request.keys()-{"operation","target","options"} or type(request.get("options")) is not dict
            or request.get("target","lida_face") != "lida_face"):
        raise ValueError("motion.edit では options と任意の target（lida_face）を指定してください")
    o = request["options"]
    if o.keys()-set(_OPTIONS) or any(type(o[k]) is not bool for k in _FLAGS if k in o):
        raise ValueError("motion.edit の指定項目または真偽値を確認してください")
    if "wave" in o and o["wave"] not in ("left","right"):
        raise ValueError("wave は left または right です")
    if "wave_size" in o and (not o.get("wave") or o["wave_size"]!="small"):
        raise ValueError("wave_size は wave と合わせて small を指定してください")
    if "mouth" in o and (not o.get("smile") or o["mouth"] not in ("closed","slightly_open")):
        raise ValueError("mouth は smile=true と合わせて closed または slightly_open を指定してください")
    if "constraints" in o:
        performance.validate(o)
    if o.get("light_bow") and not o.get("bow"):
        raise ValueError("light_bow には bow を指定してください")
    if o.get("bow_after_wave"):
        if not (o.get("wave") and o.get("bow")):
            raise ValueError("bow_after_wave には wave と bow を指定してください")
        if "highest" in o.get("constraints",{}):
            raise ValueError("手振りの後に会釈する場合は手首の最高点を指定できません")
    if "fps" in o and (type(o["fps"]) is not int or not 8<=o["fps"]<=60):
        raise ValueError("fps は8〜60の整数です")
    if "seconds" in o and (type(o["seconds"]) not in (int,float) or not .25 <= o["seconds"] <= 30):
        raise ValueError("seconds は0.25〜30秒です")
    if "edits" in o and (type(o["edits"]) is not list or not 1 <= len(o["edits"]) <= _MAX_EDITS):
        raise ValueError(f"edits は1〜{_MAX_EDITS}件です")
    for edit in o.get("edits",[]):
        _edit(edit)
    if o.get("refine"):
        if not o.get("wave"):
            raise ValueError("refine には手振りの左右を指定してください")
        for edit in o.get("edits",[]):
            if edit.get("keep") or edit["part"].split(".")[0] in ("Pelvis","UpperLeg","LowerLeg","Foot","Toes"):
                raise ValueError("手足の固定や下半身の直接編集は自動接地と併用できません")
    if not (o.get("wave") or o.get("bow")):
        if "peak" in o:
            raise ValueError("peak には手振りか会釈を指定してください")
        if not (o.get("edits") or o.get("mouth")) and (not o.get("skin_repair") or o.get("smile")):
            raise ValueError("編集操作か、既存の動作への肌補正を指定してください")
    if "shot" in o and not (o.get("wave") or o.get("bow") or o.get("smile")):
        raise ValueError("直接編集の対象は shot ではなく通しコマ番号で指定してください")
    _frames([o[k] for k in ("shot","peak") if k in o], "shot・peak")
    protect = o.get("protect",[])
    _frames(protect,"protect")
    if len(protect) != len(set(protect)):
        raise ValueError("protect のコマ番号が重複しています")
    _names(o.get("keep",[]),actor_intent.KEEP)
    return Choice("motion.edit", text=deepcopy(request), request=deepcopy(o),
                  structured=True, named="target" in request)


def _actions(o, actions, start, end):
    from ..film_review.revise import gesture_edits
    if o.get("bow_after_wave"):
        # 目標にはピークの2コマ前に達し、3コマ後まで保持。上げ下げに各10コマ以上を取る。
        wave_end = max(25,round(.65*end))
        peak = o.get("peak",start+max(12,round(.44*wave_end)))-start
        if end-wave_end < 5 or not 12 <= peak <= wave_end-13:
            raise ValueError("手を上げ下げしてから会釈するには尺を延ばすか手振りのピークを調整してください")
        edits = gesture_edits(dict(motion="idle"),actions,peak,wave_end)
        for e in edits:
            if e["part"] in ("Head","UpperChest"):
                e.update(range=[wave_end+1,end],frame=(wave_end+1+end)//2)
            elif e["method"]=="goal":
                e["hold"][1] = peak+3
        edits.sort(key=lambda e:e["frame"])
    else:
        peak = o.get("peak",start+min(end-3,round(.76*end)))-start
        edits = gesture_edits(dict(motion="idle"),actions,peak,end)
        if o.get("bow") and not o.get("wave") and "peak" in o:
            for e in edits:
                e["frame"] = peak
    for e in edits:
        if e["method"]!="joint":
            continue
        if (o.get("light_bow") and e["part"] in ("Head","UpperChest") or
                o.get("wave_size")=="small" and e["part"].startswith(("Forearm.","Hand."))):
            e["turn"] = [.5*x for x in e["turn"]]
    return edits


def _gesture(o, shots, cuts, q):
    i = o.get("shot",0)
    if i >= len(shots) or len(shots) > 1 and "shot" not in o:
        raise ValueError("演技を加えるカットの番号を shot で指定してください")
    shot = shots[i]
    if not isinstance(shot.get("motion"),dict) or shot["motion"].get("type") != "idle":
        raise ValueError("手振り・会釈・笑顔は立ち姿のカットに指定してください")
    start,count = cuts[i]
    if o.get("smile"):
        if any(start < f < start+count for f in q["protect"]):
            raise ValueError("笑顔を加えるカットに保護コマがあります")
        q["performance"] = {str(i): dict(smile=.85)}
        if "mouth" in o:
            q["performance"][str(i)]["mouth"] = o["mouth"]
    actions = {"bow":True} if o.get("bow") else {}
    if o.get("wave"):
        actions[o["wave"]] = True
    if actions:
        for e in _actions(o,actions,start,count-1):
            if ("highest" in o.get("constraints",{}) and e["method"]=="goal"
                    and e["part"].startswith("Hand.") and e["frame"]<10):
                # 9〜11コマの指定では通常の2コマ先行で上腕の回転が急すぎる。
                # 最高点は後段で指定時刻に合わせるので、腕を上げる時間を確保する。
                e["frame"] = e["hold"][0] = 10
            if o.get("refine") and e["method"]=="goal" and e["part"].startswith("Hand."):
                # 胸の外側・前方に手を開いて肘の折れを弱める。前腕と手首の角度・時刻は維持する。
                side = 1 if o["wave"]=="left" else -1
                e.update(goal=[.26,.44*side,.16],swivel=-70.*side)
            e["frame"] += start
            for key in ("range","hold"):
                if key in e:
                    e[key] = [start+x for x in e[key]]
            q["edits"].append(e)


def _check(q, shots, cuts, fps):
    """編集時と同じ時間軸で、つなぎの重みがゼロになる端点も区別する。"""
    from .. import film
    from ..motion_studio import direct
    clock = film.clock(shots,fps)
    if any(f >= len(clock) for f in q["protect"]):
        raise ValueError("protect が作品のコマ数を超えています")
    active = []
    for e in direct.normalize(q["edits"],cuts,fps):
        cut,shot = next((c,s) for c,s in zip(cuts,shots) if c[0] <= e["frame"] < sum(c))
        if e["part"]=="gaze" and (shot.get("look") or shot.get("look_at_camera")):
            raise ValueError("カットに設定済みの視線を保護します")
        mask = direct.weight(e,clock,cut) != 0
        if mask[q["protect"]].any():
            raise ValueError(e["part"]+" の編集が保護コマに重なります")
        for prev,other in active:
            if not (mask & other).any():
                continue
            # 検証済みの最高点補正は元の手振りを重ねた後で適用する。
            if "constraint" in e:
                continue
            same = e["part"] == prev["part"]
            if same and (e["method"] == prev["method"] or all(
                    "turn" in a or a.get("wrist")=="keep" for a in (e,prev))):
                raise ValueError(e["part"]+" の同じ操作が重なります")
            if {e["part"],prev["part"]} == {"Head","gaze"}:
                raise ValueError("視線の目標と頭の回転が重なります")
            if e["part"] in prev.get("keep",[]) or prev["part"] in e.get("keep",[]):
                raise ValueError("同じ部位を固定しながら動かす指定があります")
        active.append((e,mask))


def convert(raw, request):
    from .. import film
    selected = choice(request)
    o = selected.request
    if type(raw) is not dict or type(raw.get("character")) is not dict or type(raw.get("movie",{})) is not dict:
        raise ValueError("人物のある作品を指定してください")
    if selected.named and raw["character"].get("base") != "lida_face":
        raise ValueError("対象の人物がリダではありません")
    movie = raw.get("movie") or {}
    fps = movie.get("fps",24)
    shots = movie.get("shots")
    q = dict(keep=o.get("keep",[]),protect=o.get("protect",[]),edits=[],settle=False,
             video=o.get("video",True),views=o.get("views",True))
    if o.get("skin_repair"):
        q["skin_repair"] = True
    if type(fps) is not int or not 8 <= fps <= 60:
        raise ValueError("movie.fps は8〜60の整数です")
    if "fps" in o and o["fps"]!=fps:
        raise ValueError(f"元の作品は{fps}fpsです。指定したfpsではありません")
    if not shots:
        if not (o.get("wave") or o.get("bow") or o.get("edits") or o.get("mouth")):
            raise ValueError("肌の補正対象となる既存カットがありません")
        seconds = idle_seconds(o)
        if performance.opposite_lock(o):
            o.setdefault("refine",True)
            if o.get("skin_repair",round(seconds*fps)<=_AUTO_SKIN_FRAMES):
                q["skin_repair"] = True
        if "seconds" in o and abs(seconds*fps-round(seconds*fps)) > 1e-7:
            raise ValueError("秒数は整数コマになる値を指定してください")
        q.update(motion="idle", seconds=seconds, camera="front")
        shots = [dict(seconds=seconds, motion=dict(type="idle"))]
    elif "seconds" in o:
        raise ValueError("既存の尺と演出を保護します。seconds はカットのない作品だけで指定できます")
    if type(shots) is not list or any(type(s) is not dict or type(s.get("seconds")) not in (int,float)
                                     or not 1/fps <= s["seconds"] <= 120 for s in shots):
        raise ValueError("カットごとの秒数を確認してください")
    cuts = film.shot_frames(shots,fps)
    if o.get("refine"):
        if len(cuts)!=1:
            raise ValueError("手振りと支持足の同時調整は1カットを指定してください")
        q["settle"] = True
    if "constraints" in o:
        from ..motion_studio import constraints
        if len(cuts)!=1 or shots[0].get("timing"):
            raise ValueError("手足の固定・最高点指定には、時間変更のない立ち姿1カットを指定してください")
        c = performance.resolve(o,fps)
        if "highest" in c:
            o["peak"] = c["highest"]["frame"]
        _gesture(o,shots,cuts,q)
        q["edits"].extend(constraints.edits(c,cuts[0]))
    elif o.get("wave") or o.get("bow") or o.get("smile"):
        _gesture(o,shots,cuts,q)
    q["edits"].extend(o.get("edits",[]))
    model,info = actor_intent.convert(raw,deepcopy(q))
    _check(q,info["studio"]["shots"],cuts,fps)
    info["expanded_request"] = q
    return model,info
