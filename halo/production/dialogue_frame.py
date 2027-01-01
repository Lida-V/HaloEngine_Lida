"""環境の編集と撮影を分け、画面内に収める対象を原文と照合する。"""
from copy import deepcopy
import re

from . import dialogue_guard as guard, dialogue_interval, dialogue_world
from .compound import Hold
from .language import _number


_PERSON = re.compile(r"リダ|lida|人物|キャラ|歩行|歩く|歩かせ|歩いて|走らせ|ジャンプ|カメラ|秒",re.I)
_CONNECT = re.compile(r"(?<=て)(?=その|続けて|今度は|次に|歩く|全身|正面|後ろ)|"
                      r"(?<=たら)(?=[、,]|その|リダ|人物)|(?<=た後に)|(?<=続けて)")
_EDIT = re.compile(r"半径|植え(?:て|る|直)|植栽し|生やし|敷い|地形|道を(?:作|引|通)|家を建|盛り上げ|"
                   r"(?:木|岩|草|花)[はをもが]?(?:\d+[個本株つ])?(?:置い|配置し|増や|追加|移し|移動)")
_OBJECT = re.compile(r"低木|草|樹木|木々?|樹|岩|幹|建物|家|道路|川|橋|背景全体")
_ALL = re.compile(r"配置物|植えたもの|置いたもの|それら|これら|その全部|両方とも")
_VIEW = re.compile(r"画面|画角|フレーム|枠内|構図|カットに|収ま|収め|おさま|おさめ|入れ|入る|入っ|"
                   r"見え|見せ|映[しするっ]|写[しするっ]|切れ|欠け|はみ出|外れ|途切|外さ")
_UNSUPPORTED = re.compile(
    # 「映るのは禁止」と「見切れるのは禁止」は逆の条件。禁止語だけでは照合しない。
    r"(?:映る|映す|写る|写す|見える|入れる|収める|入る)(?:(?:の|こと)(?:は|が|を)?|と)?"
    r"(?:禁止|厳禁|不可|NG|ng|駄目|ダメ|だめ|困る|困り|避け)|"
    r"(?:映し|写し|映っ|写っ|見え|入れ|入っ|収め)て(?:は(?:いけ|なら|困|だめ|駄目|ダメ)|"
    r"(?:ほし|欲し)くな|もらいたくな)|"
    r"重な|重ね|遮[蔽へ]|遮[らりるっ]|隠[さしすせれ]|かくれ|かぶ[らりるっ]|被[らりるっ]|"
    r"どれか|どちらか|いずれか|適当な|[左右]端の|手前の|奥の|一番|[一二三四五六七八九十\d]+(?:番|本目|個目|つ目)|"
    r"少なくとも|一部だけ|いくつか|片方|何本か|何個か|(?:個|本|つ|木|岩)(?:だけ|のみ)|"
    r"(?:画面|画角|フレーム|枠)(?:の)?外(?:に|で|へ)(?!出(?:さ|な))|"
    r"(?:切れ|欠け|外れ|はみ出し)て(?:いて)?(?:も|いい|構わ|かまわ)|"
    r"上半身|胸から上|腰から上|顔だけ|(?:入れ|入ら|収め|収まら|映ら|写ら|見え)(?:な[いく]|ず)|外し|除い|映さ|写さ|"
    r"(?:木|岩|全身)[はも]?(?:不要|いらない)|"
    r"追従(?:は|を)?(?:しない|せず|なし|禁止)|追わず|追わない|固定カメラ|カメラ(?:は|を)?固定")


def _hold(message):
    raise Hold("needs_choice",message)


def _objects(film,edits):
    # 「3本とも」など、配置後に個数だけで指す場合も、配置した種類と本数が一意か調べる。
    placed = {}
    for row in edits:
        if row["op"]=="scatter":
            placed.setdefault(row["kind"],[]).append(row.get("count"))
    film = dialogue_world._KANJI_COUNT.sub(_number,film)
    names = _OBJECT.findall(film)
    counts = dialogue_world._COUNT.findall(re.sub(r"1(?:本|個|つ)(?:も(?=欠け|切れ|外れ|見切れ)|残らず)","",film))
    generic = _ALL.search(film)
    if not (names or counts or generic):
        return set()
    if not _VIEW.search(film) or _UNSUPPORTED.search(film):
        _hold("木や岩の全体を画面に収める条件を確認してください。個体の選択や遮蔽の解消は未対応です。")
    kinds = {dialogue_world._SPECIES.get(n,"tree" if n=="樹" else None) for n in names}
    if generic:
        kinds.update(placed)
    for n,unit in counts:
        candidates = {k for k in placed if unit!="本" or k=="tree"}
        if kinds:
            candidates &= kinds
        matched = {k for k in candidates if None not in placed[k] and sum(placed[k])==int(n)}
        if len(matched)!=1:
            _hold("画面に収める個数と配置する個数、種類を確認してください。")
        kinds.update(matched)
    if not kinds or not kinds<={"tree","rock"} or not kinds<=placed.keys():
        _hold("今回配置する木と岩のどちらを画面内に収めますか？")
    return kinds


_KIND = r"(?:樹木|木々?|岩)"
# 画角から外さない指定と、画角を守りながら遮蔽を減らす希望を分ける。
# 依頼の一部分だけを拾って「絶対に」「手前だけ」「10%未満」を落とさない。
_OCCLUDE = re.compile(r"重な|重ねな|遮[蔽へ]|遮[らりるっ]|隠[さしすせれ]|かくれ|かぶ[らりるっ]|被[らりるっ]")
_EFFORT = r"(?:なるべく|なるたけ|(?:でき|出来)(?:れば|る(?:だけ|限り|かぎり|範囲で))|極力|可能な(?:ら|限り|かぎり|範囲で))"
_SUBJECT = rf"(?:{_KIND}(?:(?:と|や|・|も){_KIND})?|配置物|それら|これら)"
_PRESERVE = (rf"(?:{_SUBJECT}の)?(?:配置|並び|位置|レイアウト)(?:は|を|も)?"
             r"(?:そのまま(?:で|にして)?|(?:変え|動かさ)ず(?:に)?|維持して)|"
             rf"{_SUBJECT}(?:は|を)(?:そのままの位置で|動かさず(?:に)?)")
_PREFERENCE = re.compile(
    r"(?:^|(?<=[、,。!])|(?<=収めて)|(?<=入れて)|(?<=撮って)|(?<=映して)|(?<=写して))"
    rf"(?:あと|追加で|それから)?(?:{_PRESERVE})?[、,]?(?:(?:カメラ|画角|構図)(?:だけ)?で)?"
    rf"(?:(?P<before>{_EFFORT})[、,]?)?(?P<subject>{_SUBJECT})?(?:同士|どうし)?(?:の|が|は|も|を)?"
    rf"(?:お?互いに)?(?:(?P<middle>{_EFFORT})(?:お?互いに)?)?"
    rf"(?:(?:重なり(?:合い)?|隠れ|かぶり|被り|遮蔽)(?:を|は|も)?(?P<after>{_EFFORT})?"
    r"(?:減らして|減らす|少なくして|少なくなるように|抑えて|抑える|避けて|小さくして|軽減して)|"
    r"(?:重なら|重なり合わ|隠れ|かくれ|かぶら|被ら|遮られ)ないように(?:して)?)"
    r"(?:ください|ね|ほしい|お願い)?(?=$|[、,。!])")


def _preference(text):
    """明示のない場合は None。対象の指示がない場合は画角の全種類に適用する。"""
    if not _OCCLUDE.search(text):
        return text,None
    matches = list(_PREFERENCE.finditer(text))
    if len(matches)!=1 or sum(bool(matches[0][k]) for k in ("before","middle","after"))!=1:
        _hold("画面に収める木・岩全体の重なりを、可能な範囲で減らす指定だけに対応しています。")
    match, = matches
    before,after = text[:match.start()],text[match.end():]
    if (re.search(r"(?:必ず|絶対に?|確実に|完全に|手前だけ|一部だけ|のみ|以外)[、,]+$",before)
            or re.search(r"(?:\d+(?:[.]\d+)?(?:%|パーセント|割|画素|px)|ゼロに|完全に解消)",before+after)
            or re.match(r"[、,]+(?:というのは|とは)?(?:やめ|やっぱりやめ|なし|不要|撤回|取り消)",after)):
        _hold("重なりの上限や一部だけの指定、取り消しと併用できません。")
    rest = before+after
    if _OCCLUDE.search(rest):
        _hold("重なりの条件は一つにまとめてください。")
    return rest,{dialogue_world._SPECIES[n] for n in re.findall(_KIND,match["subject"] or "")}


def _coverage(kinds,preference):
    if not kinds or (preference and set(kinds)!=preference):
        _hold("重なりを減らす対象は、画面内に収める木・岩の全種類を指定してください。")


_QTY = r"(?:\d+(?:本|個|つ))"
_NOUN = (rf"(?:植えた|置いた|配置した|追加した|さっきの|その)?"
         rf"(?:{_KIND}(?:を?{_QTY})?|{_QTY}(?:の?{_KIND})?|配置物|それら|これら)"
         r"(?:の(?:根元から)?(?:てっぺん|先端|上端|頂上)まで|の全体)?")
_AMEND = re.compile(
    rf"(?:あと|追加で|それから)?{_NOUN}(?:(?:と|や|も|・){_NOUN})?"
    r"(?:も|とも|は|を|が)?(?:全部|すべて|全て|まとめて|まるごと|丸ごと|一緒に)?"
    r"(?:(?:画面|フレーム|画角|枠)(?:の中|内)?(?:に|から)?)?"
    r"(?:収めて|おさめて|入れて|映して|写して|(?:入る|収まる|見える|見切れない|切れない|"
    r"はみ出さない|外れない|欠けない)ように(?:して)?)(?:ください|ね|ほしい|お願い)?[。!]*")


def amend(previous,text):
    """既存の検査対象を保持し、種類の追加と重なりの軽減だけを扱う。"""
    world = previous.get("operation")=="world.film"
    phrase = dialogue_world._KANJI_COUNT.sub(_number,guard._simple(text))
    if not world and (previous.get("operation")!="scene.run" or not _OCCLUDE.search(phrase)):
        return None
    phrase,preference = _preference(phrase)
    phrase = phrase.strip("、,。!")
    if preference is None and not (_VIEW.search(phrase) and (_OBJECT.search(phrase)
            or dialogue_world._COUNT.search(phrase) or _ALL.search(phrase))):
        return None
    if phrase and (not world or not _AMEND.fullmatch(re.sub("[、,]","",phrase))):
        _hold("画角の追加は木や岩の全体を収める指定だけをまとめてください。")
    result = deepcopy(previous)
    edits = result["options"]["edits"] if world else []
    kinds = _objects(phrase,edits) if phrase else set()
    step = next((s for s in result["steps"] if s["kind"]=="film"),None)
    if step is None:
        _hold("木・岩を画面内に収める撮影が必要です。")
    opts = step["options"]
    if (opts.get("full_frame") is not True or opts.get("fixed") or "height_ratios" in opts
            or bool(opts.get("front"))==bool(opts.get("rear_follow"))):
        _hold("全身を正面または後方から追従する撮影条件を確認してください。")
    names = opts.setdefault("frame_objects",[])
    for row in edits:
        if row["op"]=="scatter" and row["kind"] in kinds and row["kind"] not in names:
            names.append(row["kind"])
    if preference is not None:
        _coverage(names,preference)
        opts["reduce_overlap"] = True
    return result


def _framing(text,step,expected,preference):
    opts = step["options"]
    if re.search(r"数値表示|(?:距離|角度|座標|本数|個数|秒数|cm|mm|メートル).{0,32}(?:字幕|表示|テロップ|重ね書き)",text):
        _hold("映像に距離や座標などの計測値を重ねる機能は未対応です。")
    actual = opts.get("frame_objects",[])
    guard._require(set(actual)==expected and len(actual)==len(expected),"画面内に収める種類 "+str(sorted(expected)))
    if preference is not None:
        _coverage(expected,preference)
        guard._require(opts.get("reduce_overlap") is True,"配置を保ち重なりをなるべく減らす")
    else:
        guard._require("reduce_overlap" not in opts,"重なり軽減の指定なし")
    if expected:
        guard._require(opts.get("full_frame") is True,"人物全身と配置物を同時に検査")
        front = bool(re.search("正面|前方|真ん前|前から|顔側",text))
        rear = bool(re.search("後ろ|うしろ|後方|背後|背面|背中",text))
        if front==rear:
            _hold("正面と後方のどちらから追従するか確認してください。")
        guard._require(opts.get("front" if front else "rear_follow") is True,"追従撮影の方向")


def standalone(text,request):
    """既存の撮影では、景色の説明と「木も画面内へ」の明示を区別する。"""
    step = next((s for s in request["steps"] if s["kind"]=="film"),None)
    if step is None:
        return text
    expected = set()
    # 木漏れ日や岩場は背景の説明で、木や岩そのものを画角に入れる指定ではない。
    text,preference = _preference(text)
    for clause in re.split(r"[。!]",dialogue_world._KANJI_COUNT.sub(_number,guard._simple(text))):
        if not _VIEW.search(clause) or not re.search(
                r"(?:樹木|木々?|岩|配置物)(?=も|が|と|は|を|や|の全体|のてっぺん|[、,\d]|全部|すべて|全て|$)",clause):
            continue
        if _UNSUPPORTED.search(clause) or _ALL.search(clause) or dialogue_world._COUNT.search(clause):
            _hold("既存の環境で画面に収める対象は木・岩の種類で指定してください。")
        names = _OBJECT.findall(clause)
        kinds = {dialogue_world._SPECIES.get(n) for n in names}
        if not kinds or not kinds<={"tree","rock"}:
            _hold("木・岩以外の画角指定は未対応です。")
        expected.update(kinds)
    _framing(text,step,expected,preference)
    return text


def check(text,request):
    """座標の読点を境界と決めつけず、編集内容を照合できた最初の区切りを使う。"""
    from .world_film import _SPLIT,_MOVIE,_world
    text = guard._simple(text)
    if re.search(r"撮影(?:した|の)後|撮ってから|ゲーム|プレイ|撮影しない|撮らない",text):
        _hold("自然環境を編集した後に人物を撮影する依頼か確認してください。")
    reason = None
    for at in sorted({m.end() for pattern in (_SPLIT,_CONNECT) for m in pattern.finditer(text)}):
        first,film = text[:at].rstrip("。、,!"),text[at:].lstrip("。、,!")
        if _PERSON.search(first) or _MOVIE.search(first):
            break
        if not first or not _MOVIE.search(film) or _EDIT.search(film):
            continue
        first = re.sub(r"(植え|置い|並べ|散らし|配置し)(?:たら|た後に)$",r"\1て",first)
        try:
            dialogue_world.check(first,_world(request))
        except Hold as exc:
            reason = exc
            continue
        step, = request["steps"]
        film,preference = _preference(film)
        expected = _objects(film,request["options"]["edits"])
        _framing(film,step,expected,preference)
        if len(guard._TIME.findall(film))>1:
            duration = dialogue_interval.check(film,step)
            if len(guard._TIME.findall(duration))>1:
                _hold("撮影する長さを1つに指定してください。")
        guard._scene(film,dict(operation="scene.run",steps=request["steps"]))
        return
    if reason:
        raise reason
    raise Hold("mismatch","配置と撮影を順番に指定し、対象と撮影条件を確認してください。")
