"""街の動作映像に付ける演出。節を丸ごと読める場合だけ制作条件にする。"""
import re

LIGHT = {"朝":"morning","朝日":"morning","朝焼け":"morning","早朝":"morning",
         "夕方":"sunset","夕刻":"sunset","夕日":"sunset","夕暮れ":"sunset","夕焼け":"sunset","夕景":"sunset","夕陽":"sunset",
         "夜":"night","夜間":"night","夜景":"night"}
FX = {"桜":"sakura","桜吹雪":"sakura","桜の花びら":"sakura","花びら":"sakura",
      "雪":"snow","粉雪":"snow","火の粉":"embers"}
SOUND = {"足音":"step","歩く音":"step","風の音":"wind","風音":"wind","風が吹く音":"wind"}
LEVEL = {"少なめ":.5,"少なく":.5,"控えめ":.5,"弱め":.5,"小さめ":.5,"小さく":.5,
         "多め":1.5,"強め":1.5,"大きめ":1.5,"大きく":1.5,"半分":.5,"少し":.5,"ちょっと":.5,"少しだけ":.5,"うっすら":.5,"たっぷり":1.5}
PRESERVE = {"衣装":"outfit","服装":"outfit","服":"outfit","髪型":"hair","髪形":"hair","髪":"hair",
            "顔立ち":"face","体型":"body","背景":"background","照明":"lighting",
            "原本":"original","元データ":"original","元の作品":"original"}


def _options(table):
    return "(?:"+"|".join(sorted(table,key=len,reverse=True))+")"


_LIGHT,_FX,_SOUND,_KEEP = map(_options,(LIGHT,FX,SOUND,PRESERVE))
_SEP = "(?:と|や|・|および)"
_LOCK = re.compile(rf"({_KEEP}(?:{_SEP}{_KEEP})*)[をはも]?(?:元のまま|そのまま|固定|維持|変えず|変えない|変更せず|変更しない|いじらない|触らない)(?:にして|したまま|しつつ|して|する|に|で)?")
_VOLUME = rf"(?:音量[はを]?)?({_options(LEVEL)}|\d+(?:\.\d+)?(?:%|倍))(?:に|で)?"
_END = r"(?:して|したい|入れて|つけて|付けて|追加して|加えて|流して|鳴らして|にして|付き|あり|で|入り)?"
_SOUNDS = rf"({_SOUND}(?:{_SEP}{_SOUND})*)"
_WITHOUT = r"[はをも]?(?:なし|無し|抜き|不要|要らない|いらない|要りません|いりません|入れない|付けない|つけない|入れず|付けず|つけず|使わず)(?:にして|に|で)?"
_VIDEO = r"(?:動画|映像|ムービー|mp4)"
_PLACE = r"(?:街|町|広場|シーン|ステージ)"


def describe():
    return dict(lighting=LIGHT, vfx=FX, sound=SOUND, keep=PRESERVE,
                conditions=["利用可否","既存の素材・ゲーム設定","映像の尺","照明の時刻","動作の種類"],
                branch="制作前に判定。採用した分岐を plan.decisions に保存。実行中の失敗は別に記録。",
                turn="左へ90度、1秒以上",jump="その場で跳び着地、1秒以上",
                amount=[.25,3], gain=[.1,2], levels=LEVEL,
                motion=["walk","run","idle","jump","turn"],
                scope="街の人物映像。照明1種、異なる粒子3種まで、音量は共通または音ごと。ゲーム検査は元の設定。")


def separate_locks(text):
    """節の頭にある保持条件だけを切り出す。後ろの動詞や未知の修飾は残す。"""
    rest,keep = [],[]
    for clause in re.split(r"[、。,]+",text):
        while match := _LOCK.match(clause):
            keep.extend(PRESERVE[k] for k in re.split(_SEP,match[1]))
            clause = clause[match.end():]
        if clause:
            rest.append(clause)
    return "、".join(rest),list(dict.fromkeys(keep))


def _amount(word):
    if word in LEVEL:
        return LEVEL[word]
    return float(word[:-1])/(100 if word.endswith("%") else 1)


_REAR = r"(?:真後ろ|後ろ|後方|背後|背面|背中が見える位置)から"
_CHASE = r"(?:追いかける|追い掛ける|追う|追って|追いかけて|追い(?:かけ)?ながら|追従(?:する|して|しながら|(?=撮影))|ついていく|付いていく|追跡(?:する|して))"
_SUBJECT = r"(?:リダ(?:モデル)?|lida|人物|人|キャラクター|キャラ)"
_BACK = rf"({_SUBJECT})の(?:背中|後ろ姿)を(?=(?:カメラで)?{_CHASE})"


def _rear_camera(text,put):
    """動作を残し、後方追従を指示した部分だけを取り出す。"""
    def follow(m):
        put("rear_follow",True)
        if m["actor"] and re.fullmatch("リダ(?:モデル)?|lida",m["actor"],re.I):
            put("target","lida_face")
        return ("歩く" if m["move"].startswith("歩") else "走る")+(m["time"] or "")
    return re.sub(
        rf"(?P<move>歩く|歩いて(?:いる|る)?|走る|走って(?:いる|る)?)"
        rf"(?:(?P<actor>{_SUBJECT})|ところ|様子|姿)?を?[、,]?(?:カメラで)?{_REAR}"
        rf"(?:(?P<time>\d+(?:\.\d+)?秒間?)(?:だけ)?)?(?:カメラで)?{_CHASE}"
        rf"(?:撮影する|撮影した|撮った|撮る|の)?(?=\d|{_VIDEO})",follow,text,flags=re.I)


def validate_camera(options,motion):
    if options.get("rear_follow") and (options.get("fixed") or motion not in ("walk","run")):
        raise ValueError("後方追従は歩行・走行の映像用です。固定カメラと併用できません")


def has_effect(text):
    return bool(re.search(rf"{_SOUND}|{_FX}|{_LIGHT}|{_REAR}|{_BACK}|(?:後方|背後|真後ろ|後ろ)(?:を追従する|追従)カメラ|VFX|粒子|効果音|無音|ライティング",text,re.I))


_SCENE_ITEM = re.compile(rf"(?:({_LIGHT})|(?:({_options(LEVEL)})の)?({_FX}))")
_ADD_EFFECTS = re.compile(r"(.+?)[をも]?(?:入れて|加えて|追加して|付けて|足して|重ねて)")
_GAIN = re.compile(rf"({_SOUND}(?:{_SEP}{_SOUND})*[はをも]?)({_options(LEVEL)}|\d+(?:\.\d+)?(?:%|倍))"
                   r"の(?:音量|ボリューム)(で|にして|に)")


def _effect_groups(clause):
    """肯定の追加依頼だけを分解し、前置きされた量を直後の粒子に結び付ける。"""
    if m := _GAIN.fullmatch(clause):
        return m[1]+m[2]+m[3]
    if not (addition := _ADD_EFFECTS.fullmatch(clause)):
        return clause
    items = []
    for word in re.split(_SEP,addition[1]):
        if not (m := _SCENE_ITEM.fullmatch(word)):
            return clause
        light,level,particle = m.groups()
        items.append(light or particle+("を"+level if level else ""))
    return "、".join(items)


def _phrases(text):
    """演出の指定を節に分ける。否定や条件を文から切り落とさない。"""
    text = re.sub(rf"((?:様子|ところ|姿)を)[、,](?=(?:\d+(?:\.\d+)?秒間?の?)?{_VIDEO})",r"\1",text)
    text = re.sub(r"(?<=[、。,])必ず(?=無音|音(?:声)?なし)","",text)
    text = re.sub(r"日が暮れた(?=夜の)|日が昇った(?=朝の)","",text)
    text = re.sub(rf"({_PLACE})(?:です|でお願いします)(?=[、。,])",r"\1で、",text)
    text = re.sub(rf"({_VIDEO})(?:を|も)?お願い(?:します|いたします)(?=[、。,]|$)",r"\1",text,flags=re.I)
    text = re.sub(rf"({_VIDEO})が(?:欲しい|ほしい)(?:です)?(?=[、。,]|$)",r"\1",text,flags=re.I)
    text = re.sub(rf"({_VIDEO})[をもは]?(無音|音(?:声)?なし)で(作って|(?:作成|制作|出力|保存)(?:して|する)?)(?=[、。,]|$)",
                  r"\1\3、\2",text,flags=re.I)
    text = re.sub(rf"({_VIDEO})[をもは]?(無音|音(?:声)?なし)で?(?=[、。,]|$)",r"\1、\2",text,flags=re.I)
    text = re.sub(rf"(無音|音(?:声)?なし)の({_VIDEO})([をも]?(?:\d+(?:\.\d+)?秒間?で?)?(?:作って|(?:制作|作成|出力|保存)して))?(?=[、。,]|$)",
                  r"\2\3、\1",text,flags=re.I)
    text = re.sub(rf"({_SOUND})[をもは]必ず(?=付けて|入れて|追加して)",r"\1を",text)
    text = re.sub(rf"({_VIDEO})に(?={_FX}|{_SOUND}|{_LIGHT})",r"\1、",text,flags=re.I)
    text = re.sub(rf"([、。,])(?:それと|あとは|そして|さらに)(?:[、,])?",r"\1",text)
    text = re.sub(rf"(入れて|付けて|加えて|入れず|付けず|降らせて|舞わせて|散らして)(?={_FX}|{_SOUND})",r"\1、",text)
    text = re.sub(rf"(?:音|効果音)は(?={_SOUND})","",text)
    # 隣り合う別項目の境目だけを分ける。量や限定、禁止は次の節に残す。
    text = re.sub(rf"({_LIGHT}で)(?={_FX}|{_SOUND}|無音)",r"\1、",text)
    fixed = r"(?:(?:カメラ|視点|画角)[はを]?(?:固定で|動かさずに?)|固定カメラで)"
    text = re.sub(rf"((?:姿|様子|ところ)を?)(?={fixed})",r"\1、",text)
    text = re.sub(rf"(^|[、。,])({fixed})(?=無音|音(?:声)?なし|{_LIGHT}|{_FX}|{_SOUND}|\d)",
                  r"\1\2、",text)
    # 撮影の直前の無音指定は、その撮影の尺とセットで読み取る。
    text = re.sub(rf"(^|[、。,]|を|{_CHASE})[、,]?((?:無音|音(?:声)?なし)で)"
                  rf"(\d+(?:\.\d+)?秒間?の?{_VIDEO}(?:にして|を作って|を制作して)?)(?=[、。,]|$)",
                  r"\1\3、\2",text)
    text = re.sub(rf"({_SOUND}(?:だけ|のみ))にして(?=[、。,]|$)",r"\1",text)
    text = re.sub(rf"({_SOUND})で(?={_SOUND})",r"\1、",text)
    return text


def parse(text,parse_base):
    """先に演出と保護条件を抽出。残りは従来の映像・ゲームの文法ですべて検査する。"""
    text = re.sub(r"(街|町)(?:なか|中)(?=[をで])",r"\1",text)
    text = re.sub(r"駆けて(?:いく|行く)|(?:走り|駆け)抜ける|駆ける","走る",text)
    text = re.sub(_BACK,r"\1を後ろから",text,flags=re.I)
    # 「撮って」だけでは静止画とも読める。明示した尺を同じ撮影の節に戻す。
    text = re.sub(r"(撮って|撮影して)[、。,]+(?:尺|長さ)[はを](\d+(?:\.\d+)?秒間?)(?:で(?:お願い)?|にして)?$",
                  r"\2\1",text)
    text = re.sub(rf"^(?:({_SUBJECT})の)?(?:後方|背後|真後ろ|後ろ)(?:を追従する|追従)カメラで[、,]?",
                  lambda m:"カメラは"+((m[1]+"を") if m[1] else "")+"後方から追従して、",text,flags=re.I)
    if re.search(_REAR,text):
        # 「歩く人を後ろから追従して撮影して」も動画。静止画・撮影の相談には展開しない。
        text = re.sub(rf"({_CHASE})(\d+(?:\.\d+)?秒間?)?(?:撮影して|撮って)(?=[、。,]|$)",
                      lambda m:m[1]+("して" if m[1]=="追従" else "")+(m[2] or "")+"動画",text)
        text = re.sub(rf"({_REAR})((?:歩く|歩いて(?:いる|る)?|走る|走って(?:いる|る)?){_SUBJECT}を)(?={_CHASE})",
                      r"\2\1",text,flags=re.I)
    text = re.sub(r"(\d+(?:\.\d+)?秒間?)(?:だけ)?(?:撮って|撮影して)(?=[、。,]|$)",r"\1動画",text)
    if not re.search("動画|映像|ムービー|mp4",text,re.I):
        return None
    # 「映像を2秒だけ作って」の限定は直前の尺に掛かる。
    text = re.sub(rf"({_VIDEO}を\d+(?:\.\d+)?秒間?)だけ(?=作って|制作して|作成して)",r"\1",text,flags=re.I)
    text = re.sub(r"^(?:まずは|まず)、?","",text)
    text = re.sub(r"(?<=[、。,])(?:VFX|エフェクト)(?:は|を)(?=[雪桜火粉花])","",text,flags=re.I)
    text = re.sub(r"(待機|ジャンプ|ターン)し(?:て)?いる",r"\1する",text)
    text = _phrases(text)
    text = "、".join(_effect_groups(c) for c in re.split(r"[、。,]+",text))
    # 既存のターンは左90度。反対方向や任意の角度には読み替えない。
    turn = re.compile(r"左(?:へ|に)(?:90度|90°)(?=ターン|方向転換)")
    explicit_turn = bool(turn.search(text))
    text = turn.sub("",text,count=1)
    text,keep = separate_locks(text)
    options,base = {},[]
    levels,particles,amounts = {},[],set()
    if keep:
        options["keep"] = keep
    def put(k,value):
        if k in options:
            raise ValueError("指定が重複または競合しています "+k)
        options[k] = value

    def lit(m):
        put("lighting",LIGHT[m[1]])
        return ""
    def flutter(m):
        for word in re.split(_SEP,m[1]):
            name = FX[word]
            previous = next((p for p in particles if p["vfx"]==name),None)
            if previous is not None:
                # 「桜と雪を入れて、雪は半分に」。指示済みの量は上書きしない。
                if not m[2] or name in amounts or not re.fullmatch(rf"{_FX}(?:の量)?[はを]{_VOLUME}(?:して)?",m[0]):
                    raise ValueError("同じ粒子の量や重ね方が重複しています "+word)
                previous["amount"] = _amount(m[2])
            else:
                particles.append(dict(vfx=name,amount=_amount(m[2]) if m[2] else 1.))
            if m[2]:
                amounts.add(name)
        return ""
    def actor(m):
        put("target","lida_face")
        return ""
    def sounds(m):
        items = options.setdefault("sounds",[])
        for name in re.split(_SEP,m[1]):
            if SOUND[name] in items:
                raise ValueError("効果音が重複しています "+name)
            items.append(SOUND[name])
            if m[2]:
                levels[SOUND[name]] = _amount(m[2])
        return ""

    # 「夕暮れの街」「雪の舞う中を」「リダが歩く」など、主文内の修飾節。
    text = re.sub(r"(動画|映像|ムービー|mp4)に(?:して|したい|まとめて|仕上げて)",r"\1",text,flags=re.I)
    text = re.sub(r"(?<=歩かせて)[、,](?=動画|映像)","",text)
    text = re.sub(r"(街|町|広場)の中を",r"\1を",text)
    text = re.sub(r"歩(?:く|かせる|いて(?:いる)?)(?:様子|ところ|姿)を","歩く様子を",text)
    text = re.sub(r"(?:歩かせて|歩いて)(?:、)?(?:映像|動画)化(?:して)?","歩く動画",text)
    text = re.sub(rf"(降らせ|舞わせ|散らし)ながら(?={_FX})",r"\1て、",text)
    text = re.sub(r"(散らし|降らせ|舞わせ|つけ|付け|入れ)(?=[、。,])",r"\1て",text)
    text = re.sub(r"^(固定カメラで)(?=[^、。,])",r"\1、",text)
    text = re.sub(r"((?:リダ(?:モデル)?|lida)[がにを])(?=(?:雪|桜|火の粉))",actor,text,flags=re.I)
    s = re.sub(rf"({_LIGHT})(?:の|にした|らしい)?(?=(?:同じ|この)?(?:街|町|広場|シーン|ステージ))",lit,text)
    # 動作を人物名より先に置く撮影指示。尺を元の動作に結び、固定指定と名前も残す。
    s = _rear_camera(s,put)
    def filmed(m):
        if m[3]:
            put("fixed",True)
        return m[2]+"が"+(m[4] or "")+m[1]
    s = re.sub(r"(歩く|走る|ジャンプする|待機する|ターンする)(リダ(?:モデル)?|lida|人物)を"
               r"(固定カメラで)?(\d+(?:\.\d+)?秒間?)?(?:撮って|撮影して)?(?=動画|映像)",filmed,s,flags=re.I)
    s = re.sub(r"(リダ(?:モデル)?|lida|人物)の(ターン|ジャンプ|待機|走行|歩行)を(?=\d|動画|映像)",r"\1が\2",s,flags=re.I)
    s = re.sub(rf"({_PLACE})に(?={_FX}[のが](?:降る|降っている|舞う|舞っている)中)",r"\1で",s)
    s = re.sub(rf"({_FX})の中[をで]",r"\1が舞う中",s)
    s = re.sub(rf"({_FX}(?:{_SEP}{_FX})*)[のが](?:{_VOLUME})?(?:舞い散る|舞う|降る|降っている|舞っている)(?:中[をで]?)?",flutter,s)
    s = re.sub(r"(?:リダ(?:モデル)?|lida)[がにを](?=(?:この|同じ|街|町|広場|歩|走|駆|跳|その場|待機|ターン|向き|方向転換|立|佇|たたず|ジャンプ|振り向|\d))",actor,s,flags=re.I)
    s = re.sub(r"(歩か|走ら)せて(?:いる)?(?=動画|映像)",lambda m:"歩く" if m[1]=="歩か" else "走る",s)
    s = re.sub(r"(?:走らせる|走っている|走る)(?:ところ|姿)を","走る様子を",s)
    s = re.sub(r"(ジャンプ|ターン|待機)(?:させる|させて|している|する)(?:様子|ところ|姿)を",r"\1様子を",s)
    s = re.sub(rf"{_SOUNDS}(?:を|は)?(?:{_VOLUME})?(?:付き|入り|あり|つけた|付けた|入れた)[ので]?"
               rf"(?=(?:\d+(?:\.\d+)?秒間?の?)?{_VIDEO})",sounds,s)
    s = re.sub(rf"(様子を|ところを|姿を)[、,](?=(?:\d+(?:\.\d+)?秒間?の?)?{_VIDEO})",r"\1",s)
    s = re.sub(r"(?:それから|あとは|あわせて|さらに|そして)(?=[^、。,])","、",s)
    for c in re.split("[、。,]+",s):
        if not c:
            continue
        m = re.fullmatch(rf"(?:照明|ライティング|時間帯|時間|空)?[はを]?({_LIGHT})(?:の(?:光|照明|明かり|灯り|雰囲気))?(?:にして|に|で|に設定して)?",c)
        if m:
            lit(m)
            continue
        if re.fullmatch(r"(?:カメラ|視点|画角)[はを]?(?:固定|動かさない|動かさず)(?:にして|して|したまま|で|に)?|固定カメラで?",c):
            put("fixed",True)
            continue
        if re.fullmatch(rf"(?:カメラ[はをで]?)?(?:{_SUBJECT}を)?{_REAR}{_CHASE}",c,re.I):
            put("rear_follow",True)
            if re.search(r"リダ|lida",c,re.I):
                put("target","lida_face")
            continue
        if re.fullmatch(r"無音(?:で|にして)?|(?:音(?:声)?|効果音)"+_WITHOUT,c):
            put("silent",True)
            continue
        if re.fullmatch(r"(?:VFX|粒子|エフェクト)"+_WITHOUT,c,re.I):
            put("no_vfx",True)
            continue
        if re.fullmatch(r"(?:BGM|音楽|曲)"+_WITHOUT,c,re.I):
            put("no_music",True)
            continue
        m = re.fullmatch(rf"(?:VFX[はを]?)?({_FX}(?:{_SEP}{_FX})*)(?:の量)?[はをも]?(?:{_VOLUME})?(?:一緒に|同時に)?(?:舞わせて|降らせて|散らして|重ねて|足して|{_END})",c,re.I)
        if m:
            flutter(m)
            continue
        m = re.fullmatch(rf"{_SOUNDS}"+_WITHOUT,c)
        if m:
            options.setdefault("exclude",[]).extend(SOUND[k] for k in re.split(_SEP,m[1]))
            continue
        m = re.fullmatch(rf"(?:音|効果音)?[は]?{_SOUNDS}(?:だけ|のみ)[を]?(?:{_VOLUME})?{_END}",c)
        if m:
            sounds(m)
            put("only",[SOUND[k] for k in re.split(_SEP,m[1])])
            continue
        m = re.fullmatch(rf"{_SOUNDS}[はをも]?(?:{_VOLUME})?{_END}",c)
        if m:
            sounds(m)
            continue
        m = re.fullmatch(rf"(?:音|音量|効果音)[はを]?{_VOLUME}(?:して)?",c)
        if m:
            put("gain",_amount(m[1]))
            continue
        base.append(c)
    # 場所の指定と動作の指定が別の文でも、背景を勝手に補わない。
    if len(base)>1 and re.fullmatch(rf"(?:この|同じ)?{_PLACE}[でを]",base[0]):
        base[:2] = [base[0]+base[1]]
    if len(particles)==1:
        put("vfx",particles[0]["vfx"])
        if particles[0]["amount"]!=1.:
            put("amount",particles[0]["amount"])
    elif particles:
        put("layers",particles)
    if levels:
        if "gain" in options:
            raise ValueError("全体の音量と音ごとの音量が重複しています")
        if len(levels)==len(options["sounds"]) and len(set(levels.values()))==1:
            options["gain"] = next(iter(levels.values()))
        else:
            options["levels"] = levels
    body = "、".join(base)
    body = re.sub(r"(様子|ところ|姿)を?、?(?=\d+(?:\.\d+)?秒間?動画)",r"\1を",body)
    body = re.sub(r"走らせて、?(?=(?:\d+(?:\.\d+)?秒間?の?)?(?:動画|映像))","走る",body)
    body = re.sub(r"(ジャンプ|ターン|待機)(?:させる|させて|して)、?(?=動画|映像)",r"\1",body)
    body = re.sub(r"歩かせて、?(?=(?:\d+(?:\.\d+)?秒間?の?)?(?:動画|映像))","歩く",body)
    request = parse_base(body)
    if not request:
        return None
    film = next((v for v in request["steps"] if v["kind"]=="film"),None)
    if not film:
        return None
    validate_camera(options,film.get("options",{}).get("motion","walk"))
    if explicit_turn and (film.get("options",{}).get("motion")!="turn" or film["seconds"]*24<34):
        raise ValueError("左90度のターン全体を映す場合は準備動作を含めて34コマ以上必要です")
    if "lighting" in options and "lighting" in options.get("keep",[]):
        raise ValueError("照明の変更と維持を同時に指定できません")
    if options.get("no_vfx") and particles:
        raise ValueError("粒子の追加と禁止が同時に指定されています")
    sounds_wanted = set(options.get("sounds",[]))
    if sounds_wanted.intersection(options.get("exclude",[])) or (
            "only" in options and set(options["only"])!=sounds_wanted):
        raise ValueError("効果音の追加と除外または限定が競合しています")
    if "sounds" in options and options.get("silent"):
        raise ValueError("無音と効果音を同時に指定できません")
    if "gain" in options and "sounds" not in options:
        raise ValueError("音量を変える効果音を指定してください")
    if options:
        film.setdefault("options",{}).update(options)
    return request
