"""制作開始前と街の工程間で、ホストが届けた追加指示だけを反映する。"""
from copy import deepcopy
import re

from . import dialogue_guard as guard, dialogue_controls as controls
from .compound import Hold


_PREFIX = r"(?:やっぱり|やはり|訂正|変更|あと|それから)?[、,]?"
_END = r"(?:に(?:変更して|変更|直して|して|変えて)?|で|にする)?(?:ください|下さい|ね|お願いします)?"
_BOX = re.compile(r"(?:箱の)?"+guard._SIZE.pattern+_END)
_STAGE = (r"(?P<game>(?:ゲームの?(?:操作|動作)?|操作|動作)(?:チェック|検査|確認|テスト)|ゲーム)|"
          r"(?P<film>撮影|映像|動画)")
_DROP = re.compile(r"(?:"+_STAGE+r")(?:だけ|のみ)?[はを]?(?:取り消して|取り消し|取消|やめて|中止して|不要|なし)(?:ください|ね)?")
_CAMERA = re.compile(r"(?:(?:撮影|映像|動画)[はをの])?(?:カメラ(?:だけ)?[はを]?)?(?:(?:リダ|人物)[をの])?"
                     r"(正面|前方|後ろ|背後|後方|固定)(?:から)?(?:追いかける|追う|追従する|追従|撮る)?(?:カメラ)?"+_END)
_DURATION = re.compile(r"(?:"+_STAGE+r")(?:の(?:長さ|尺|時間))?(?:だけ)?[をは]?("+guard._NUMBER+r")秒(?:間)?"+_END)


def _reject(reason):
    raise Hold("needs_choice",reason)


_SMILE = re.compile(r"(?:(?:顔|表情|口元)(?:だけ|のみ)?[はを]?)?(笑顔|にっこり|微笑み|笑顔なし|笑顔をやめて|笑わないで)"+_END)
_PEAK = re.compile(r"(?:手振り|手を振る|会釈)の(?:ピーク|山)(?:だけ)?[はを]?(\d+)(?:コマ|フレーム)"+_END)
_WAVE = re.compile(r"(?:手を振る方[はを]?|振る手[はを]?)?([左右])手(?:で(?:バイバイ|手を振って)|に変更して|に変えて|にして|に)")


def _motion(req,piece,once):
    opts = req["steps"][1]["options"] if req["operation"]=="actor.motion" else req["options"]
    if controls.change_motion(opts,piece,once):
        return
    if match := _SMILE.fullmatch(piece):
        once("smile")
        opts["smile"] = match[1] in ("笑顔","にっこり","微笑み")
        if not opts["smile"]:
            once("mouth")
            opts.pop("mouth",None)
    elif match := _PEAK.fullmatch(piece):
        once("peak")
        if (("会釈" in piece and (not opts.get("bow") or opts.get("wave")))
                or ("会釈" not in piece and not opts.get("wave"))
                or opts.get("constraints",{}).get("highest")):
            _reject("直前の演技とピークの指定が両立しません。")
        opts["peak"] = int(match[1])
    elif match := _WAVE.fullmatch(piece):
        once("wave")
        if not opts.get("wave") or opts.get("constraints") or opts.get("edits"):
            _reject("振る手と、固定する手や手の目標を合わせて指定してください。")
        opts["wave"] = {"右":"right","左":"left"}[match[1]]
    else:
        _reject("変更範囲を特定できません。笑顔と口の開閉、振る手と振り幅、ピークのコマを指定してください。")


def _change(previous,text,completed,*,reference=None,extract=None):
    from . import dialogue_scene
    if previous.get("operation") in ("scene.run","world.film"):
        from . import dialogue_frame
        amended = dialogue_frame.amend(previous,text)
        if amended is not None:
            if "film" in completed:
                _reject("完了した撮影の画角は変更できません。")
            return amended
    if previous.get("operation")=="world.film":
        from .world_film import _scene
        change = _change(_scene(previous).text,text,completed,reference=reference,extract=extract)
        return dict(deepcopy(previous),steps=change["steps"])
    try:
        return _strict(previous,text,completed,reference)
    except dialogue_scene.Unparsed:
        if not extract or previous["operation"]!="scene.run":
            raise
        return dialogue_scene.interpret(previous,guard._simple(text),completed,reference,extract)


def _strict(previous,text,completed,reference):
    """追加文を丸ごと解釈できるときだけ、許可された差分の照合用に期待値を作る。"""
    req = deepcopy(previous)
    seen = set()
    def once(field):
        if field in seen:
            _reject("変更箇所が重複しています。最終的な条件を一つずつ指定してください。")
        seen.add(field)

    if req["operation"]=="scene.run":
        steps = {s["kind"]:s for s in req["steps"]}
    elif req["operation"] not in ("box.edit","motion.edit","actor.motion"):
        _reject("この操作の途中変更は、条件をまとめた新しい指示で指定してください。")
    simple = re.sub(r"(やっぱり|やはり|訂正|変更|あと|それから)[、,]",r"\1",guard._simple(text))
    changes = {}
    if req["operation"]=="scene.run":
        from . import dialogue_scene
        simple,changes = dialogue_scene.separate(steps.get("film"),simple,completed)
        if controls.HEIGHT.search(simple):
            if reference is None or "film" in completed:
                _reject("画面内の大きさを合わせるには全身を検査した映像を --ai-from で指定してください。")
            if "camera" in changes or ("雪" in simple and ("vfx","snow") in changes):
                _reject("同じ撮影条件に変更と維持が重複しています。")
            controls.size_change(req,simple)
            controls.film_options(req)["height_ratios"] = reference()
            return req
        if not simple:
            if req==previous:
                _reject("変更する撮影条件を指定してください。")
            return req
        pieces = re.split(r"[。、,!]+",simple.rstrip("。!"))
    elif req["operation"] in ("motion.edit","actor.motion"):
        pieces = controls.motion_clauses(simple)
    else:
        pieces = re.split(r"[。、,!]+",simple.rstrip("。!"))
    for piece in pieces:
        clause = re.sub("^"+_PREFIX,"",piece)
        if req["operation"] in ("motion.edit","actor.motion"):
            _motion(req,clause,once)
            continue
        if req["operation"]=="box.edit":
            size = _BOX.fullmatch(clause)
            if not size:
                _reject("箱の変更は、変更する軸と仕上がりの寸法を指定してください。")
            axis = guard._AXIS_KEY[size[1]]
            once(axis)
            opts = req["options"]
            if axis not in opts.get("target_mm",{}) or axis in opts.get("lock",[]):
                _reject("固定中または元の編集対象外の軸です。変更後の全条件を確認してください。")
            opts["target_mm"][axis] = float(size[2])*guard.intent.UNITS[size[3]]
            continue
        drop = _DROP.fullmatch(clause)
        duration = _DURATION.fullmatch(clause)
        camera = _CAMERA.fullmatch(clause) or controls.direction(clause)
        if camera:
            if not re.search("カメラ|撮影|映像|動画|追う|追いかける|追従|撮る|撮って|追って",clause):
                _reject("撮影方向の変更か確認してください。")
            kind = "film"
        elif drop or duration:
            kind = "game" if (drop or duration)["game"] else "film"
        else:
            raise dialogue_scene.Unparsed(clause)
        if kind in completed or kind not in steps:
            _reject("既に終わった工程または予定にない工程です。条件をまとめて別版を指定してください。")
        item = "camera" if camera else "duration" if duration else "drop"
        if kind=="film" and (item in changes or drop and changes):
            _reject("同じ撮影条件の維持と変更、または撮影の変更と取り消しが重複しています。")
        once((kind,item))
        if drop:
            if any(k==kind and key!="drop" for k,key in seen):
                _reject("同じ工程を変更しながら取り消すことはできません。")
            req["steps"].remove(steps.pop(kind))
        elif duration:
            if kind=="film" and any(op=="interval" for op,_,_ in changes.values()):
                _reject("撮影時間を確定してから効果の表示区間を指定してください。")
            if kind=="film" and "height_ratios" in steps[kind]["options"]:
                _reject("前の版の全コマの高さを維持したまま撮影時間は変更できません。")
            steps[kind]["seconds"] = float(duration[3])
        else:
            opts = steps[kind]["options"]
            if "リダ" in clause and opts.get("target")!="lida_face":
                _reject("元の撮影対象と人物が一致しません。")
            for name in ("front","rear_follow","fixed"):
                opts.pop(name,None)
            mode = {"正面":"front","前方":"front","固定":"fixed"}.get(camera[1],"rear_follow")
            opts[mode] = True
    if req["operation"] in ("motion.edit","actor.motion") and req==previous:
        _reject("演技の変更点がありません。")
    if not req.get("steps",True):
        raise Hold("cancelled","すべての工程が取り消されました。")
    return req


def _same(a,b):
    # True と 1 が同じ値として通るのを防ぐ。JSONの整数と小数は同じ値なら許可。
    if isinstance(a,dict):
        return type(b) is dict and a.keys()==b.keys() and all(_same(v,b[k]) for k,v in a.items())
    if isinstance(a,list):
        return type(b) is list and len(a)==len(b) and all(_same(x,y) for x,y in zip(a,b))
    return (type(a) is type(b) or (type(a) in (float,int) and type(b) in (float,int))) and a==b


def verify(expected,request):
    if not _same(expected,request):
        raise Hold("mismatch","変更が指示された項目以外は、前の提案の値・項目・順序をそのまま維持してください。")


def same_inputs(before,after):
    if before.get("kind")=="world.film":
        same = before["world"]==after["world"] and before["original_assets"]==after["original_assets"]
    elif before.get("kind")=="actor":
        same = before["inputs"]==after["inputs"]
    elif before.get("kind")=="scene":
        same = before["jobs"][0]["asset_digest"]==after["jobs"][0]["asset_digest"]
    else:
        same = before.get("source_sha256")==after.get("source_sha256")
    if not same:
        raise Hold("source_changed","変更中に原本または参照素材が変わりました。")


class Session:
    """再選択の入力と、ホストが送る制御信号を分離する。"""
    def __init__(self,callback,record,select,confirm,extract=None):
        self.extract = extract
        self.callback = callback
        self.record = record
        self.select = select
        self.confirm = confirm
        self.history = record["updates"] = []

    def poll(self,choice,preview,completed=()):
        try:
            return self._poll(choice,preview,completed)
        except Hold:
            raise
        except TimeoutError as exc:
            raise Hold("timeout","変更の受信・再照合が制限時間を超えました。") from exc
        except Exception as exc:
            # 外部コールバックの切断や任意の例外も「継続」とみなさず、旧工程を止める。
            raise Hold("unavailable","変更の受信・再照合を完了できませんでした。"+str(exc)[:300]) from exc

    def _poll(self,choice,preview,completed):
        while True:
            previous = self.record["request"]
            event = dict(phase="between_steps" if completed else "before_execute",
                         completed=list(completed),request=deepcopy(previous),revision=len(self.history))
            answer = self.callback(event)
            if answer=={"action":"cancel"}:
                raise Hold("cancelled","受け取った中止指示により、未着手の工程を停止しました。")
            if answer=={"action":"continue"}:
                self.confirm()
                return choice,preview
            if (type(answer) is not dict or set(answer)!={"action","text"} or answer["action"]!="revise"
                    or type(answer["text"]) is not str or not 0<len(answer["text"].strip())<=1000):
                raise Hold("invalid_update","制作を続けるか判断できません。変更指示の形式を確認してください。")
            if len(self.history)>=5:
                _reject("途中変更が5回を超えました。最終条件をまとめて指定してください。")
            self.confirm()
            text = answer["text"]
            row = dict(text=text,previous=previous,completed=list(completed),accepted=False)
            self.history.append(row)
            expected = _change(previous,text,completed,extract=self.extract)
            intent = dict(original=self.record["instruction"],updates=[r["text"] for r in self.history],
                          previous=previous,completed=list(completed))
            choice,changed = self.select(intent,expected)
            same_inputs(preview["plan"],changed["plan"])
            if completed and changed["plan"].get("kind")=="scene":
                n = len(completed)
                if changed["plan"]["jobs"][:n]!=preview["plan"]["jobs"][:n]:
                    _reject("検査済みの工程まで変わるため、別版での制作が必要です。")
            self.confirm()
            preview = changed
            row["accepted"] = True
            self.record["request"] = choice.text
