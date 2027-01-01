"""撮影の追加指示を前の全指定に適用する。変更範囲を原文から独立に照合する。"""
import re

from . import dialogue_interval, scene_intent as intent
from .compound import Hold


# 初回の制作と同じ種類、倍率、単位を使う。「半分」は直前の版に対する倍率。
_FX = intent._FX
_SOUND = intent._SOUND
_NAME = rf"(?:{_FX}|降雪|{_SOUND})"
_FACTOR = rf"(?:{intent._options(intent.LEVEL)}|\d+(?:\.\d+)?(?:%|倍)|倍)"
_REL = r"(?:(?:前|元|今|現状|さっき|現在|これまで|今まで)(?:の(?:量|音量|映像|版))?の)?"
_LIGHT = re.compile(
    rf"(?:(?:照明|時間帯|時間|光|ライティング|空|街|町|映像|動画|全体|映像全体|シーン全体)(?:だけ)?[はをも]?)?"
    rf"({intent._LIGHT})(?:の(?:照明|光|明かり|雰囲気|街|町|感じ))?"
    r"(?:に(?:して|変えて|切り替えて|変更して|設定して|寄せて|したい|する)?|で|にし)?")
_EFFECT = re.compile(
    rf"(?P<name>{_NAME})(?:の?(?:量|音量|強さ|降り方))?[はをも]?"
    rf"(?:(?:今より|前より)?{_REL}(?P<amount>{_FACTOR})(?:に|で|ぐらい|くらい|程度|ほど)?)?"
    r"(?:一緒に|同時に|新たに)?(?P<verb>追加して|追加|加えて|入れて|足して|重ねて|"
    r"付けて|つけて|鳴らして|流して|聞かせて|被せて|舞わせて|降らせて|散らして|"
    r"減らして|増やして|抑えて|して|変更して|変えて|お願い|にして)?")
_KEEP = re.compile(rf"({_NAME}|照明|時間帯|尺|長さ|歩く速さ|歩き方|動き|撮影方向|カメラ|構図)"
                   r"(?:の?(?:量|音量|降り方))?[はをもが]?(?:今のまま|元のまま|変えないで|変えずに?|"
                   r"そのまま|維持|残し|残す|キープ|同じ)(?:で|にして|に|して|て|つつ|ながら|したまま)?")
_OTHER = re.compile(r"(?:あと|他|ほか|それ以外|残り)[はを]?(?:全部)?(?:そのまま|変えずに?|変えないで)(?:で)?")
_DROP = re.compile(rf"({_NAME})[はを]?(?:なし|無し|抜き|外して|消して|やめて|取り除いて)(?:で|にして)?")
_NEXT = rf"(?:{_NAME}|{intent._LIGHT}|照明|カメラ|正面|後方|画面|人物|リダ|撮影|映像|時間帯|構図)"


def _stop(msg):
    raise Hold("needs_choice",msg)


def _key(name):
    if name in intent.SOUND:
        return "sound",intent.SOUND[name]
    if name=="降雪" or name in intent.FX:
        return "vfx","snow" if name=="降雪" else intent.FX[name]
    if name in ("照明","時間帯"):
        return "lighting"
    if name in ("カメラ","撮影方向","構図"):
        return "camera"
    if name in ("尺","長さ"):
        return "duration"
    return "motion"


def _clauses(text):
    # 語尾と次の対象が両方分かる所だけ分割する。条件節や未知の修飾は切り捨てない。
    text = re.sub(rf"(?:に変え|にし|に切り替え|に変更し|減らし|増やし|加え|足し|残し|入れ)(?=[、,。]|{_NEXT})",
                  lambda m:m[0]+"て",text)
    text = re.sub(rf"(て|そのまま|維持したまま|変えずに?|残しつつ|のまま)(?={_NEXT})",r"\1、",text)
    for c in re.split(r"[、,。!]+",text.rstrip("。!?")):
        c = re.sub(r"^(?:それと|それから|さらに|あと(?!は)|そして|ついでに|やっぱり|やはり)(?=.+)","",c)
        yield re.sub(r"(?:ください|下さい|くれる|(?<=て)ほしい|(?<=て)欲しい|ね|お願いします)$","",c)


def _amount(original,word,verb):
    if not word:
        if verb in ("減らして","増やして","抑えて"):
            _stop("変更する量を倍率か割合で指定してください。")
        return original
    factor = 2. if word=="倍" else intent._amount(word)
    if verb=="増やして" and factor<=1 or verb in ("減らして","抑えて") and factor>=1:
        _stop("増減の向きと倍率が一致しません。")
    return round(original*factor,10)


def _edit(options,changes):
    layers = options.get("layers",[])
    if "vfx" in options:
        layers = [options]
    intervals = {row["vfx"]:dialogue_interval.periods(row) for row in layers
                 if "interval" in row or "intervals" in row}
    particles = {row["vfx"]:row.get("amount",1.) for row in layers}
    sounds = {name:options.get("levels",{}).get(name,options.get("gain",1.))
              for name in options.get("sounds",[])}
    touched = set()
    for key,(op,word,verb) in changes.items():
        if key=="lighting" and op=="change":
            if "lighting" in options.get("keep",[]):
                _stop("照明の維持と変更が競合しています。")
            options["lighting"] = word
        if not isinstance(key,tuple):
            continue
        kind,name = key
        values = particles if kind=="vfx" else sounds
        if op in ("keep","drop") and name not in values:
            _stop("維持または削除する効果が前の撮影指定にありません。")
        if op=="keep":
            continue
        touched.add(kind)
        if op=="drop":
            del values[name]
            continue
        if kind=="vfx" and options.get("no_vfx") or kind=="sound" and (
                options.get("silent") or name in options.get("exclude",[])):
            _stop("前の版の禁止条件と追加する効果が競合しています。")
        if name not in values and verb in ("減らして","増やして","抑えて"):
            _stop("増減する効果が前の版にありません。")
        if kind=="vfx" and verb in ("鳴らして","聞かせて") or kind=="sound" and verb in (
                "舞わせて","降らせて","散らして"):
            _stop("音と画面効果のどちらを指定するか確認してください。")
        if op=="interval":
            values.setdefault(name,1.)
            intervals[name] = word
            continue
        value = _amount(values.get(name,1.),word,verb)
        low,high = intent.describe()["amount" if kind=="vfx" else "gain"]
        if not low<=value<=high:
            _stop(f"変更後の倍率 {value:g} は対応範囲 {low:g}〜{high:g} を外れます。")
        values[name] = value
    if "vfx" in touched:
        for k in ("vfx","amount","interval","intervals","layers"):
            options.pop(k,None)
        if len(particles)==1:
            (options["vfx"],amount), = particles.items()
            if options["vfx"] in intervals:
                options.update(dialogue_interval.fields(intervals[options["vfx"]]))
            if amount!=1.:
                options["amount"] = amount
        elif particles:
            options["layers"] = [dict(vfx=name,amount=v) for name,v in particles.items()]
            for row in options["layers"]:
                if row["vfx"] in intervals:
                    row.update(dialogue_interval.fields(intervals[row["vfx"]]))
    if "sound" in touched:
        if "only" in options and set(sounds)!=set(options["only"]):
            _stop("前の版の効果音の限定と両立しません。")
        for k in ("sounds","gain","levels"):
            options.pop(k,None)
        if sounds:
            options["sounds"] = list(sounds)
            levels = {k:v for k,v in sounds.items() if v!=1.}
            if levels:
                options["levels"] = levels


def _add(changes,key,value,step):
    if key in changes:
        op,word,_ = changes[key]
        if op!="interval" or value[0]!="interval":
            _stop("同じ効果に複数の条件があります。維持、変更、削除のどれかを指定してください。")
        value = ("interval",dialogue_interval.validated(word+value[1],step["seconds"]),None)
    changes[key] = value


def separate(step,text,completed):
    """演出を処理し、撮影方向・大きさ・秒数・工程変更の節は専用の検査に渡す。"""
    changes = {}
    rest = []
    for c in _clauses(dialogue_interval.join(text,step)):
        if timed := dialogue_interval.change(c,step):
            key,value = timed
        elif m := _LIGHT.fullmatch(c):
            key,value = "lighting",("change",intent.LIGHT[m[1]],None)
        elif m := _KEEP.fullmatch(c):
            key,value = _key(m[1]),("keep",None,None)
        elif m := _DROP.fullmatch(c):
            key,value = _key(m[1]),("drop",None,None)
        elif (m := _EFFECT.fullmatch(c)) and (m["amount"] or m["verb"]):
            key,value = _key(m["name"]),("change",m["amount"],m["verb"])
        elif _OTHER.fullmatch(c):
            continue
        else:
            rest.append(c)
            continue
        _add(changes,key,value,step)
    if changes:
        if step is None or "film" in completed:
            _stop("演出を変更する未着手の撮影がありません。")
        _edit(step["options"],changes)
    return "、".join(rest),changes


class Unparsed(Hold):
    """節の形式だけが不明。矛盾・競合・原本不一致の保留とは区別する。"""
    def __init__(self,piece):
        super().__init__("needs_choice",f"「{piece[:80]}」の変更範囲を特定できません。変更する条件を確認してください。")


def _segment(text,opts):
    """文の語順で決められない場合の照合。1節に割り当てられる対象は一つ。"""
    if re.fullmatch(r"(?:この|前の|今の|例の|さっきの)(?:版|カット|シーン|動画|映像)(?:で|は|を|の方)?|"
                    r"(?:あと|それから|それと|ついでに|それ以外はそのまま)",text):
        return "context",None
    if re.search(r"(?:やめ|なし|不要|外し|しない|じゃな|ではな|禁止|やっぱり|訂正|ずつ|なら|場合|だけ|のみ|"
                 r"色|赤|青|緑|紫|虹|ピンク|光源|角度|距離|明るさ|ズーム|固定|音楽|BGM|ゲーム|静止|"
                 r"走|ジャンプ|二人|別人|衣装|髪|削除|上書き|切った|せず|抜き|無音|たくない|禁止|文字|字幕|降らない|出さない|消し|取り消|止め|しなく|増やさ|減らさ|しなければ|指示を無視)",text,re.I):
        raise Unparsed(text)
    if "リダ" in text and opts.get("target")!="lida_face":
        _stop("前の撮影対象がリダかどうかを確認してください。")
    if "歩" in text and opts.get("motion")!="walk":
        _stop("前の版の動作と歩行の指定が一致しません。")
    values = re.findall(rf"{_NAME}|{intent._LIGHT}",text)
    front = re.search("正面|前方|前から|前に回|顔が見|顔を見",text)
    rear = re.search("背後|後ろ|後方|背面|背中",text)
    height = re.search("画面|見かけ|映る|写る|占める",text) and re.search("高さ|大きさ|サイズ|占有率",text)
    keep = re.search("そのまま|今のまま|変えず|変えないで|揃え|そろえ|同じ|維持|保っ|キープ|残し",text)
    factors = re.findall(_FACTOR,text)
    if (len(values)+bool(front)+bool(rear)+bool(height)!=1 or len(factors)>1
            or re.search(r"[0-9%倍]",re.sub(_FACTOR,"",text))):
        raise Unparsed(text)
    if height and keep and not factors:
        return "height",None
    if (front or rear) and not factors and not keep:
        return "front" if front else "rear_follow",None
    if not values:
        raise Unparsed(text)
    name, = values
    if name in intent.LIGHT:
        if factors or keep:
            raise Unparsed(text)
        return "lighting",("lighting",("change",intent.LIGHT[name],None))
    key = _key(name)
    if keep and factors:
        _stop("同じ効果の維持と量の変更を同時に指定しています。")
    if not keep and not factors and not re.search(
            "入れ|加え|足し|追加|付け|つけ|鳴ら|流し|聞こえ|聴こえ|聞かせ|重ね|降らせ|散ら|舞|吹かせ",text):
        raise Unparsed(text)
    verb = "減らして" if re.search("減ら|抑え",text) else "増やして" if "増や" in text else None
    return key[1],(key,("keep" if keep else "change",factors[0] if factors else None,verb))


def interpret(previous,text,completed,reference,extract):
    """初回の規則で解けない依頼にのみ使う。AIによる全節の分類と独立した根拠を突き合わせる。"""
    from copy import deepcopy
    from . import dialogue_controls as controls
    req = deepcopy(previous)
    opts = controls.film_options(req)
    if not opts or "film" in completed:
        _stop("変更できる未着手の映像がありません。")
    film = next(step for step in req["steps"] if step["kind"]=="film")
    segments = re.split(r"[、,。!?]+",dialogue_interval.join(text,film).rstrip("。!?"))
    if len(segments)>24 or not all(segments):
        _stop("変更する撮影条件を短く区切ってください。")
    if re.search(r"ドア|扉|通り過ぎ|建物|開閉|看板",text):
        _stop("建物や通過時の動作の変更には対応していません。撮影の条件だけで進めてよいですか？")
    # 時間の節が明確でも、別の節に言い換えがあれば全節を分類し直す。
    # 量の変更を区間の限定と取り違えず、時間を読み取れない節は引き続き保留する。
    evidence = []
    for c in segments:
        part = re.sub(r"(?:ください|下さい|ほしい|お願いします|ね)$","",c)
        if timed := dialogue_interval.change(part,film):
            evidence.append((timed[0][1],timed))
        elif re.search(r"半秒|\d+(?:\.\d+)?(?:秒|コマ|フレーム)|後半|前半|最後だけ|最初だけ",c):
            _stop("表示区間と対象を照合できません。効果ごとに表示区間をまとめて指定してください。")
        else:
            evidence.append(_segment(c,opts))
    names = {name for name,_ in evidence}
    if {"front","rear_follow"}<=names:
        _stop("正面と背後のどちらから撮影しますか？")
    if "height" in names and (not reference or not opts.get("full_frame") or not names&{"front","rear_follow"}):
        _stop("全身の大きさを保つために、検査済みの参照映像と撮影方向が必要です。")
    # 指示の原文・対象・機能表は選択時にも検査時にも渡す。分類の回答には編集値やパスを許さない。
    tags = extract(list(segments))
    if type(tags) is not list or len(tags)!=len(segments):
        _stop("追加指示の全ての節に対応した分類が必要です。")
    # 撮り方を明記した節を別に確認できた場合に限り、顔を見たい「理由」は文脈扱いでもよい。
    for i,(tag,clause) in enumerate(zip(tags,segments,strict=True)):
        if (tag=="context" and evidence[i][0]=="front" and "front" in tags
                and re.fullmatch(r"(?:(?:リダ|人物|キャラ)の)?顔[をが]見たい(?:ので|から)",clause)):
            evidence[i] = ("context",None)
    if tags!=[name for name,_ in evidence]:
        _stop("追加指示の各部分と、AIが選んだ変更項目を照合できません。")
    changes = {}
    for tag,(_,item) in zip(tags,evidence,strict=True):
        if tag in ("front","rear_follow"):
            for old in ("front","rear_follow","fixed"):
                opts.pop(old,None)
            opts[tag] = True
        elif tag=="height":
            opts["height_ratios"] = reference()
        elif item:
            key,value = item
            _add(changes,key,value,film)
    _edit(opts,changes)
    if req==previous:
        _stop("変更する撮影条件を確認してください。")
    return req
