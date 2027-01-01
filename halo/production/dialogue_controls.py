"""対話からの部分変更。顔と手の条件、検査済み映像に対する画面内の高さ指定。"""
from copy import deepcopy
import re

from .compound import Hold


_SMALL = r"(?:小さく|小さめに?|控えめに?|こぢんまりと?|ちょこんと)"
_GESTURE = r"(?:バイバイ|ばいばい|手(?:を|だけを?)?(?:振|ふる|ふっ)|手振り)"
_SIZE = re.compile(rf"手(?:だけ)?[はを]?{_SMALL}(?:振|ふる|ふっ)|{_SMALL}(?:[左右]手(?:だけ)?で)?{_GESTURE}|"
                   rf"(?:手の振り(?:方|幅)|振り幅|手振り|バイバイ)(?:だけ)?[はを]?(?:{_SMALL}|狭く|半分に)")
_CLOSED = r"(?:口|唇)[はを]?(?:閉じて(?!ない)|閉じたまま|閉じた|つむって|結んで|開けずに?|開かずに?|開けないで)"
_OPEN = r"(?:口|唇)[はを]?(?:(?:ほんの)?(?:少しだけ|少し|軽く|うっすら|ちょっと|わずかに)開(?:けて|けたまま|けた|いて|いた)|半開きで)"
_FACE = r"(?:(?:顔|表情|口元)(?:だけ|のみ)?[はを]?[、,]?)?"
_SMILE = r"(?:にっこり(?:笑う|笑って)?|微笑んで|笑って|笑顔|微笑み)"
_EXPRESSION = re.compile(_FACE+rf"(?:(?P<closed>{_CLOSED})|{_OPEN})[、,]?(?P<smile>{_SMILE})?"
                         r"(?:感じ)?(?:に(?:して|変えて|変更して)?)?(?:くれる|ください|ね)?")
_HAND = re.compile(rf"(?:手の振り(?:方|幅)|手振り|振り幅|バイバイ)(?:だけ)?[はを]?"
                   rf"(?P<amount>{_SMALL}|狭く|半分に|標準|普通)(?:に)?(?:して|戻して|変えて)?(?:ください|ね)?")
_KEEP_HAND = re.compile(r"(?:手の振り方|手振り|振り幅|長さ|尺)(?:も(?:長さ|尺|手振り))?[もはを]?"
                        r"(?:そのまま|変えない|変えず)(?:でいいよ|で|でお願い)?")
_PREFIX = re.compile(r"^(?:まだ)?(?:動き|モーション|演技)(?:を|の)?計算(?:してる|している|の)?"
                     r"(?:途中|中)(?:だと思うけど|だけど|に)?[、,]")


def check_motion(text,opts):
    """初回の提案から細かい指定が落ちたり、頼んでいない指定が増えたりするのを防ぐ。"""
    closed = re.search(_CLOSED,text)
    opened = re.search(_OPEN,text)
    if (closed and opened) or re.search(r"(?:口|唇)[をは]?(?:大きく|全開|広く|\d+)|"
                                      r"大きく口[をは]?開|(?:口|唇)[はを]?閉じ(?:ない|てない)",text):
        raise Hold("needs_choice","口元は閉じた笑顔と少し開いた笑顔に対応しています。開き方を確認してください。")
    mouth = "closed" if closed else "slightly_open" if opened else None
    if opts.get("mouth")!=mouth:
        raise Hold("mismatch","口の開き方が原文と一致しません。口を閉じる場合はclosed、少し開く場合はslightly_openです。")
    if re.search(r"(?:小さく|控えめに)(?:しない|せず)|(?:手の振り幅|手振り|振り幅)[をは]?(?:大きく|広げ|\d+)",text):
        raise Hold("needs_choice","手振りは標準と小さめのどちらを使いますか？")
    if bool(_SIZE.search(text))!=("wave_size" in opts):
        raise Hold("mismatch","小さな手振りにはwave_size=smallを指定し、指定がなければ省いてください。")


def motion_clauses(text):
    text = _PREFIX.sub("",text)
    text = re.sub(r"^((?:顔|表情|口元)(?:だけ|のみ)?)[、,](?=口|唇)",r"\1",text)
    text = re.sub(rf"({_CLOSED}|{_OPEN})[、,](?={_SMILE})",r"\1",text)
    return re.split(r"[。、,!?]+",text.rstrip("。!?"))


def change_motion(opts,piece,once):
    if m := _EXPRESSION.fullmatch(piece):
        once("mouth")
        if m["smile"]:
            once("smile")
            opts["smile"] = True
        if not opts.get("smile"):
            raise Hold("needs_choice","口の開閉は笑顔と一緒に指定してください。")
        opts["mouth"] = "closed" if m["closed"] else "slightly_open"
    elif m := _HAND.fullmatch(piece):
        once("wave_size")
        if not opts.get("wave"):
            raise Hold("needs_choice","変更する手振りがありません。")
        if m["amount"] in ("標準","普通"):
            opts.pop("wave_size",None)
        else:
            opts["wave_size"] = "small"
    elif _KEEP_HAND.fullmatch(piece):
        if "手" in piece or "振" in piece:
            for name in ("wave","wave_size","peak"):
                once(name)
    else:
        return False
    return True


_PERSON = r"(?:リダ|人物|キャラ(?:クター)?|全身)"
_VIEW = r"(?:画面(?:の?中|内|に映る|に写る|で)?|映像(?:の?中|内)?|見かけ|映る|写る)"
_DIM = r"(?:大きさ|サイズ|占有率|高さ)"
HEIGHT = re.compile(rf"(?:{_VIEW}の?(?:{_PERSON}の?)?|{_PERSON}の(?:{_VIEW}の?)?){_DIM}")
_PRESERVE = re.compile(
    r"(?:(?:雪(?:の降り方|の量)?|歩き出す瞬間|歩き出し|歩き始め|歩く速さ|尺|長さ)も)*"
    +HEIGHT.pattern+r"[はをもが]?(?:(?:前|元|今|さっき|前の映像|前の版)と)?"
    r"(?:同じ|一致|維持|そのまま|変えず|変えない|合わせ|そろえ|揃え|保って)"
    r"(?:に|で|て|して|にして|にしておいて|でお願い)?(?:ください|ね)?")
_DIRECTION = re.compile(
    r"(?:今度は|次は)?(?:(?:カメラ|撮影方向|カメラの向き|向き)(?:だけ)?[はを]?)?"
    rf"(?:{_PERSON}[をの])?(正面|前方|背後|後方|後ろ|真後ろ)(?:から)?"
    r"(?:[、,]?(?:歩く速さ|歩行速度|走る速さ)に合わせて)?(?:カメラが)?"
    r"(?:後ずさりする|後退する|追いかける|追って|追従する|追従して|追従|撮って|撮影|撮る)?"
    r"(?:に(?:して|変えて|変更して)?|で|版も欲しい)?(?:ください|ね)?")
_CONTEXT = re.compile(r"(?:(?:今できたの|前の版|元の映像)は残して|(?:カメラの)?(?:向き|撮影方向)以外は)")


def direction(clause):
    m = _DIRECTION.fullmatch(clause)
    if m and m[1] not in ("正面","前方") and re.search("後ずさり|後退",clause):
        raise Hold("needs_choice","撮影の向きとカメラの移動方向を確認してください。")
    return m


def size_change(req,text):
    """全節を照合し、測定値そのものは承認済みの映像からだけ取り出す。"""
    if not HEIGHT.search(text):
        return False
    step = next((s for s in req["steps"] if s["kind"]=="film"),None)
    opts = step["options"] if step else {}
    if not opts.get("full_frame"):
        raise Hold("needs_choice","画面内の大きさを合わせるには全身を検査した映像を --ai-from で指定してください。")
    if ("リダ" in text and opts.get("target")!="lida_face"
            or "歩" in text and opts.get("motion")!="walk"
            or "走" in text and opts.get("motion")!="run"
            or "雪" in text and opts.get("vfx")!="snow"
            and not any(r.get("vfx")=="snow" for r in opts.get("layers",[]))):
        raise Hold("needs_choice","維持する人物、動き、降雪が参照映像と合いません。")
    text = re.sub(r"から[、,](?=(?:歩く速さ|歩行速度|走る速さ)に合わせて)","から",text)
    mode = None
    size = False
    for clause in re.split(r"[。、,!?]+",text.rstrip("。!?")):
        if not size and _PRESERVE.fullmatch(clause):
            size = True
        elif not mode and (m := direction(clause)):
            mode = "front" if m[1] in ("正面","前方") else "rear_follow"
        elif not _CONTEXT.fullmatch(clause):
            from .dialogue_scene import Unparsed
            raise Unparsed(clause)
    if not mode or not size:
        raise Hold("needs_choice","人物の大きさを保つ撮影方向を指定してください。")
    for name in ("front","rear_follow","fixed","height_ratios"):
        opts.pop(name,None)
    opts[mode] = True
    return True


def film_options(request):
    if request and request.get("operation") in ("scene.run","world.film") and type(request.get("steps")) is list:
        for s in request["steps"]:
            if type(s) is dict and s.get("kind")=="film" and type(s.get("options")) is dict:
                return s["options"]
    return {}


def public(request):
    """AIには照合済みの測定列を再入力させない。"""
    if "height_ratios" not in film_options(request):
        return request
    data = deepcopy(request)
    opts = film_options(data)
    opts.pop("height_ratios")
    opts["match_size"] = True
    return data


def bind(request,expected):
    opts = film_options(request)
    if "height_ratios" in opts:
        raise Hold("mismatch","測定値の直接指定はできません。前の検査済みの版を参照してください。")
    if "match_size" in opts:
        ratios = film_options(expected).get("height_ratios")
        if opts["match_size"] is not True or not ratios:
            raise Hold("mismatch","大きさを維持する変更依頼と検査済みの参照映像が必要です。")
        request = deepcopy(request)
        opts = film_options(request)
        opts.pop("match_size")
        opts["height_ratios"] = list(ratios)
    return request
