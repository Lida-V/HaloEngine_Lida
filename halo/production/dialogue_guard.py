"""AP11。AIが提案した引数を、原文から独立に読める条件と照らす。

制作操作をここで組み立てたり、不一致を推測で補ったりしない。
対象と操作固有の妥当性は通常の計画器、文章全体の意味は対話側でも調べる。
"""
import math
import re
import unicodedata

from . import compound, intent, language, performance
from .compound import Hold


_KEEP = r"(?:そのまま|今のまま|のまま|維持|固定|変えない|変えず|変更しない|触らない|触らず|動かさず|動かさない)"
_DROP = r"(?:は|を|も)?(?:不要|いらない|なし|無し|抜き|付けず|入れず|しない|せず|やめ|ではなく|じゃなく)"
_WAVE = re.compile(r"手(?:を|だけを?)?(?:小さく|小さめに|控えめに)?(?:振(?!ら(?:ない|ず))|ふっ|ふる)|バイバイ|ばいばい")
_SIDE = {"右":"right","左":"left"}
_NAME = re.compile(r"リダ|lida",re.I)
_NUMBER = r"\d+(?:\.\d+)?"
_TIME = re.compile(rf"({_NUMBER})秒")
_LENGTH = rf"({_NUMBER})(mm|cm|m(?![a-z]))"
_AXIS = r"(?:横幅|幅|横|高さ|奥行き?)"
_SIZE = re.compile(rf"({_AXIS})(?:だけ|のみ|のほう|の方)?[をはもが=:]?{_LENGTH}")
_DELTA = re.compile(rf"({_AXIS})[はをもが]?(?:(?:現在|今|元)より|あと)?{_LENGTH}(?:分|だけ)?"
                    r"(広く|広げ|高く|長く|大きく|増や|伸ば|狭く|低く|短く|小さく|減ら|縮め|詰め)")
_REST = re.compile(r"([左右])手[はをも]?(?:下ろし|おろし|下げ)(?:たまま|ておいて|ておく|といて)")
_LOCKED = re.compile(rf"({_AXIS}(?:(?:と|や|・|も){_AXIS})*)[はをも]?(?:今の|現在の)?"
                     rf"(?:{_LENGTH}(?:の(?=そのまま)|から|は|を)?)?(?:絶対に)?{_KEEP}")
_DIR = r"(?:手前|後ろ?|[前奥左右上下])"
_MOVE = re.compile(rf"{_LENGTH}(?:だけ|ずつ)?(上げ|下げ|{_DIR}(?=[へに]))|({_DIR})[へに]{_LENGTH}")
_AXIS_KEY = {**compound._AXES,"横":"width"}


def _simple(text):
    s = re.sub(r"\s+","",unicodedata.normalize("NFKC",text))
    # 「ミリ秒」を長さの「ミリ」に変換する前に、映像の時間を秒に揃える。
    from .dialogue_interval import seconds
    s = language._units(seconds(s)).replace("ミリメートル","mm").replace("センチメートル","cm").replace(
        "ミリ","mm").replace("センチ","cm").replace("メートル","m")
    s = re.sub(r"(?<![\d.])(\d+)(mm|cm|m)半",r"\1.5\2",s)
    # 同じ量をその場で言い直した場合だけ、直後の値に対応させる。
    return re.sub(rf"{_LENGTH}[、,]*(?:あ[、,]*)?(?:ごめん|いや|訂正|ではなく|じゃなく)[、,]*"
                  rf"(?={_LENGTH})","",s)


def _require(test,what):
    if not test:
        raise Hold("mismatch","原文と制作計画で一致しない条件があります。"+what)


def _wave_side(s):
    # 固定した手は、振る手の指定に数えない。「右手を固定し、手を振る」でも補わない。
    active = _REST.sub("",performance._LOCK.sub("",s))
    active = re.sub(r"[左右]手(?:は|を)?(?:下ろしたまま|使わず|振らない|振らず)", "", active)
    active = re.sub(r"[左右]手(?:ではなく|じゃなく)", "", active)
    sides = set(re.findall(r"([左右])手",active))
    if len(sides)!=1 or re.search("画面の|向かって|こちらから見て|こっちから見て",active):
        raise Hold("needs_choice","人物本人から見て、振るのは右手と左手のどちらですか？")
    return _SIDE[sides.pop()]


def precheck(text):
    """推論前に、撤回・相談を左右などの確認より優先する。"""
    s = _simple(text)
    if re.search(r"(?:決める|選ぶ|決まる|検討する)まで(?:は)?(?:編集|作業|制作|実行|変更)(?:は|を)?(?:しない|せず|保留)",s):
        choices = re.split("か[、,]",s.split("か迷")[0])
        if len(choices)==2 and all(0<len(x)<80 for x in choices):
            raise Hold("deferred",f"「{choices[0]}」と「{choices[1]}」のどちらで進めますか？ 決定まで変更しません。")
        raise Hold("deferred","案の選択待ちです。どの案で進めますか？ 決定まで変更しません。")
    if re.search(r"(?:依頼|作業|制作|実行|出力|作成|反映)[はをも]?(?:まだ|一旦|全部)?"
                 r"(?:しないで|禁止|中止|待って|しなくて|取り?消|キャンセル)|"
                 r"(?:待って|中止|やめて)[。、,]*[^。、,]{0,12}演出[はをも]?(?:いったん|一旦)?全部(?:なし|無し)|"
                 r"(?:依頼|作業|制作|指示|今の話)[はをも]?(?:いったん|一旦|やっぱり)?(?:全部|すべて|全て)(?:なし|無し|やめ)|"
                 r"(?:今は|まだ)(?:何も)?(?:作らない|やらない|実行しない|触らない)",s):
        raise Hold("cancelled","実行しない指定があるため制作を開始しません。")
    # 「両立できなければ止めて教えて」は実現できない場合だけの停止条件。
    conditional = re.search(r"(?:守れないなら|両立できなければ|両立しないなら|無理なら)[^。!?]{0,24}止めて教えて[?。!]*$",s)
    if (re.search(r"(?:計画|案|相談|説明|手順|候補|見積もり|見積り|アドバイス)だけ|"
                  r"(?:できますか|可能ですか|どう思う|どう思いますか)[?。!]*$",s)
            or (not conditional and re.search(r"教えて[?。!]*$",s))):
        raise Hold("advice_only","相談または計画だけの依頼です。制作を開始しません。")
    if re.search(r"(?:スマホ|スマートフォン|携帯|端末|PC)の(?:待ち受け|壁紙|ロック画面)(?:に|へ)(?:直接)?設定(?:して|する)",s):
        raise Hold("unsupported","端末の待ち受けや壁紙を直接設定する操作がありません。制作だけを先に実行せず、依頼を保留します。")
    try:
        compound.check_request(s)
    except Hold as exc:
        if exc.code=="needs_choice" and _WAVE.search(s):
            _wave_side(s)
        raise
    if _WAVE.search(s):
        _wave_side(s)
    if "箱" in s:
        if not re.search(_AXIS,s) and re.search(rf"{_LENGTH}(?:分|だけ)?(?:詰め|縮め|伸ば|広げ|短く|長く|狭く)",s):
            raise Hold("needs_choice","箱の幅、奥行き、高さのどれを変更しますか？")
        for lock in _LOCKED.finditer(s):
            for size in _SIZE.finditer(s):
                if lock.start()<=size.start()<lock.end():
                    continue
                if _AXIS_KEY[size[1]] in {_AXIS_KEY[x] for x in re.findall(_AXIS,lock[1])}:
                    raise Hold("conflict","箱の同じ寸法が固定と変更の両方に指定されています。")
    if re.search(r"原本|元データ|元の作品",s) and re.search(r"(?:上書き|削除)して|消して",s):
        raise Hold("conflict","原本の上書きや削除はできません。別版での制作を指定してください。")


def _part_names(plan,rows):
    names = {r["part"] for r in rows} | set(plan.get("preserved_parts",[]))
    aliases = {name:name for name in names}
    for group in ({"取っ手","取手","持ち手","持つところ","持つ部分"},{"本体","胴","水筒"},{"蓋","ふた","フタ"}):
        if len(names & group)==1:
            key, = names & group
            for alias in group:
                aliases.setdefault(alias,key)
    return aliases


def _mentions(s,aliases):
    names = "|".join(map(re.escape,sorted(aliases,key=len,reverse=True)))
    return [(m.start(),aliases[m[0]]) for m in re.finditer(names,s)]


def _motion(m):
    direction = m[3] or m[4]
    axis,sign = compound._DIRECTIONS[{"上げ":"上","下げ":"下","後":"後ろ"}.get(direction,direction)]
    return axis,sign*float(m[1] or m[5])*intent.UNITS[m[2] or m[6]]


def _group(s,pos,mentions,aliases):
    """『AとBをまとめて右へ…、手前へ…』は最後の部品だけでなく各部品を検査。"""
    prior = [(i,n) for i,n in mentions if i<pos]
    all_names = set(aliases.values())
    start = prior[-1][0] if prior else 0
    if len(all_names)==2 and re.search(r"両方(?:とも)?|どちらも|どっちも|まとめて|一緒に",s[start:pos]):
        return all_names
    if not prior:
        return set()
    i,last = prior.pop()
    members = {last}
    while prior:
        start,name = prior.pop()
        word = next(x for x in sorted(aliases,key=len,reverse=True) if s.startswith(x,start))
        if not re.fullmatch(r"」?(?:と|および|及び|・)「?",s[start+len(word):i]):
            break
        members.add(name)
        i = start
    return members if len(members)>1 else set()


def _stack_height(s,mentions,name,upper,before,goal):
    part = r"(?:ふた|蓋|フタ)」?" if upper else r"(?:胴|本体|水筒)」?"
    size = r"厚[さみ]" if upper else "長さ"
    change = r"薄く|厚く|削" if upper else "低く|高く"
    for i,(start,who) in enumerate(mentions):
        if who!=name:
            continue
        clause = s[start:mentions[i+1][0] if i+1<len(mentions) else len(s)]
        if m := re.match(rf"{part}の{size}[はをも]?{_LENGTH}",clause):
            if not re.match("だけ|分|から|長く|短く|伸ば|縮め",clause[m.end():]):
                _require(math.isclose(goal,float(m[1])*intent.UNITS[m[2]],abs_tol=.001),m[0])
        if m := re.match(rf"{part}[はをも]?(?:今より|上側を)?{_LENGTH}({change})",clause):
            delta = float(m[1])*intent.UNITS[m[2]]*(1 if m[3] in ("厚く","高く") else -1)
            _require(math.isclose(goal-before,delta,abs_tol=.001),m[0])


def _stack(s,rows,mentions):
    """元の上下の接合関係から高さを特定できる場合に限り、胴の長さやふたの厚さを照合する。"""
    def gap(lo,hi,center,size):
        return hi[center][2]-lo[center][2]-(hi[size]["height"]+lo[size]["height"])/2
    for lo in rows:
        for hi in rows:
            if lo is hi or abs(gap(lo,hi,"center_mm","before_mm"))>=.001:
                continue
            if any(abs(hi["center_mm"][i]-lo["center_mm"][i])>=.001 for i in (0,1)):
                continue
            if re.search(r"上に(?:載せ|乗せ|のせ)",s):
                _require(abs(gap(lo,hi,"goal_center_mm","goal_mm"))<.001,"部品の上下の接合面")
            for row in (lo,hi):
                _stack_height(s,mentions,row["part"],row is hi,row["before_mm"]["height"],row["goal_mm"]["height"])


def _geometry(s,plan,fit=None):
    rows = plan.get("edits",[plan])
    # 複数部品では直近の部品名にだけ数量を対応させる。
    aliases = _part_names(plan,rows) if "part" in rows[0] else {}
    mentions = _mentions(s,aliases) if aliases else []
    def scope(pos):
        part = next((v for at,v in reversed(mentions) if at<pos),None)
        return [r for r in rows if not part or r.get("part")==part]
    for lock in _LOCKED.finditer(s):
        for axis in re.findall(_AXIS,lock[1]):
            key = _AXIS_KEY[axis]
            for row in scope(lock.start()):
                _require(row["before_mm"][key]==row["goal_mm"][key],"固定した"+axis)
    for m in _DELTA.finditer(s):
        key = _AXIS_KEY[m[1]]
        sign = 1 if m[4] in ("広く","広げ","高く","長く","大きく","増や","伸ば") else -1
        delta = sign*float(m[2])*intent.UNITS[m[3]]
        _require(any(math.isclose(r["goal_mm"][key]-r["before_mm"][key],delta,abs_tol=.001)
                     for r in scope(m.start())),m[0])
    for m in _SIZE.finditer(s):
        tail = s[m.end():]
        # 増減量・訂正前の値を仕上がり寸法として扱わない。
        if _DELTA.match(s,m.start()) or re.match(r"(?:分|だけ|から|ではなく|じゃなく|高く|低く|広く|狭く|増|減|縮|伸)",tail):
            continue
        value = float(m[2])*intent.UNITS[m[3]]
        key = _AXIS_KEY[m[1]]
        _require(any(math.isclose(r["goal_mm"][key],value,abs_tol=.001) for r in scope(m.start())),m[0])
    if aliases:
        if re.search(r"(?:太さ|直径)[はをも]?(?:どっちも|両方とも|どちらも)?"+_KEEP,s):
            for r in rows:
                _require(all(r["before_mm"][k]==r["goal_mm"][k] for k in ("width","depth")),"太さの維持")
        _stack(s,rows,mentions)
        for m in _MOVE.finditer(s):
            axis,mm = _motion(m)
            members = _group(s,m.start(),mentions,aliases)
            if fit and fit["adjusted"] and axis=="z" and mm<0:
                names = {r["part"] for r in scope(m.start())}
                matched = [f for f in fit.get("parts",[fit]) if f["part"] in names]
                _require(len(matched)==1,"下降量を調整する部品")
                item, = matched
                _require(math.isclose(-mm,item["requested_mm"],abs_tol=.001),"希望の下降量")
                mm = -item["applied_mm"]
            k = "xyz".index(axis)
            if members:
                matched = {r["part"] for r in rows if math.isclose(
                    r["goal_center_mm"][k]-r["center_mm"][k],mm,abs_tol=.001)}
                _require(members<=matched,"複数部品の移動 "+m[0])
                continue
            _require(any(math.isclose(r["goal_center_mm"][k]-r["center_mm"][k],mm,abs_tol=.001)
                         for r in scope(m.start())),m[0])
        edited = {r["part"] for r in rows}
        for pos,name in mentions:
            word = next(x for x in sorted(aliases,key=len,reverse=True) if s.startswith(x,pos))
            tail = s[pos+len(word):].lstrip("」")
            if re.match(rf"[はをも]?{_KEEP}",tail):
                _require(name not in edited,"保持する部品 "+name)
            # 下げ幅の調整許可を限定した文は、他の部品の編集を禁止していない。
            if fit and (re.search(r"(?:調整し|減らし|加減し|変更し)て(?:も)?(?:いい|よい|良い)のは「?$",s[:pos])
                        or re.match(r"(?:だけ|のみ)[はをが]?(?:調整|減らして|下げ幅|移動量)",tail)):
                continue
            if re.match("だけ|のみ",tail):
                _require(edited=={name},"編集する部品 "+name)


def _actor(s,request,plan):
    op = request["operation"]
    if _NAME.search(s):
        _require(request.get("target")=="lida_face","人物はリダ")
    motion = request["steps"][1]["options"] if op=="actor.motion" else request["options"]
    if _WAVE.search(s):
        _require(motion.get("wave")==_wave_side(s),"振る手の左右")
    elif re.search("手を振らない|手を振らず|手振りは不要",s):
        _require(not motion.get("wave"),"手振りなし")
    if op=="actor.create":
        return
    from . import dialogue_controls
    dialogue_controls.check_motion(s,motion)
    for rest in _REST.finditer(s):
        _require("Hand."+{"右":"R","左":"L"}[rest[1]] in motion.get("constraints",{}).get("lock",[]),"下ろした手の固定")
    if re.search(r"笑顔(?:は|に)?(?:なし|不要|しない)|笑わず|笑わない",s):
        _require(not motion.get("smile"),"笑顔なし")
    elif re.search("笑顔|笑って|微笑んで|にこっと|にっこり",s):
        _require(motion.get("smile"),"笑顔")
    locks = motion.get("constraints",{})
    for m in performance._LOCK.finditer(s):
        expected = {}
        performance.read(s[m.start():],expected)
        _require(set(expected["constraints"]["lock"])<=set(locks.get("lock",[])),m[0])
    for pattern in performance._HIGH:
        if m := pattern.search(s):
            expected = {}
            performance.read(s[m.start():],expected)
            top = locks.get("highest",{})
            _require(all(top.get(k)==v for k,v in expected["constraints"]["highest"].items()),m[0])
    studio = plan["studio"]
    for m in compound._PROTECT.finditer(s):
        _require(int(m[1] or 0) in studio.get("protect",[]),m[0])
    if len(studio["shots"])==1:
        for m in re.finditer(rf"(?:演技|動き|動作|モーション|尺)[をは]({_NUMBER})秒",s):
            _require(studio["shots"][0]["seconds"]==float(m[1]),"演技の秒数")
        if len(_TIME.findall(s))==1 and re.search(rf"(?:{_NUMBER}秒(?:間)?の(?:動画|映像)|(?:長さ|尺)[をは]{_NUMBER}秒)",s):
            _require(studio["shots"][0]["seconds"]==float(_TIME.search(s)[1]),"動画の秒数")


_STAGES = re.compile(r"(?P<game>ゲーム|実時間プレイ|操作(?:が(?:ちゃんと)?効く|の(?:確認|検査)))|(?P<film>動画|映像|ムービー|mp4|撮って|撮影|映して)",re.I)
_ACTION = {"歩":"walk","前進":"walk","進ん":"walk","進む":"walk","走":"run",
           "待機":"wait","待":"wait","止ま":"wait","停止":"wait","静止":"wait"}
_DIRECTION = r"([左右前後])(?:ろ|方)?[へに]"
_CONTROL = re.compile(rf"(?:{_DIRECTION})?({_NUMBER})秒間?は?(?:その場で|まっすぐ|{_DIRECTION})?"
                      rf"({'|'.join(_ACTION)})")
_ORDER = re.compile(r"(?:て|た)から|した後|撮り終わったら|それが済んだら|その(?:後|あと)|続いて|次に|それから|→|最後に|あと[、,]")
_DIR = {"左":"left","右":"right","前":"forward","後":"backward"}


def _game(s,job):
    controls = job.get("controls",[])
    if controls:
        timed = list(_CONTROL.finditer(s))
        if timed and len(timed)==len(_TIME.findall(s)) and not re.search(r"ジャンプ|跳|走り|ダッシュ|繰り返|もう一度",s):
            _require(len(controls)==len(timed),"ゲームの余分な操作または不足")
        pending = iter(controls)
        for m in timed:
            _require(not (m[1] and m[3] and m[1]!=m[3]),"操作の方向 "+m[0])
            direction = _DIR.get(m[1] or m[3])
            match = any(row["action"]==_ACTION[m[4]] and row["seconds"]==float(m[2])
                        and (not direction or row.get("direction","forward")==direction)
                        for row in pending)
            _require(match,"ゲームの動作順・方向・秒数 "+m[0])
    elif _CONTROL.search(s):
        raise Hold("mismatch","秒数を指定した操作列がありません。")
    elif len(_TIME.findall(s))==1:
        _require(job["seconds"]==float(_TIME.search(s)[1]),"ゲームの秒数")
    jumps = sum(row["action"]=="jump" for row in controls)
    if re.search(r"(?:ジャンプ|跳躍)(?:は|を)?(?:しない|なし|禁止|せず)",s):
        _require(not jumps and not job.get("verify_jump"),"ジャンプなし")
    elif m := re.search(r"(\d+)(?:回|度)(?:ジャンプ|跳躍|跳ん)|(?:ジャンプ|跳躍)を?(\d+)(?:回|度)",s):
        _require(jumps==int(m[1] or m[2]),"ジャンプ回数")


def _scene(s,request):
    from . import dialogue_controls
    if dialogue_controls.HEIGHT.search(s) and re.search("同じ|維持|変えず|変えない|保って|合わせ",s):
        raise Hold("needs_choice","画面内の大きさを合わせるには全身の検査済み映像を --ai-from で指定してください。")
    # 「動画なしでゲーム」の動画を工程に数えない。
    stages = []
    for m in _STAGES.finditer(s):
        if not re.match(_DROP,s[m.end():]) and not re.match(r"用|の(?:とき|時|方|ほう)だけ",s[m.end():]):
            if not stages or m.lastgroup!=stages[-1].lastgroup:
                stages.append(m)
    jobs = {job["kind"]:job for job in request["steps"]}
    _require(all(m.lastgroup in jobs for m in stages),"ゲーム検査または映像の工程不足")
    for kind in ("game","film"):
        if any(re.match(_DROP,s[m.end():]) for m in _STAGES.finditer(s) if m.lastgroup==kind):
            _require(kind not in jobs,"不要な工程 "+kind)
    if _NAME.search(s):
        _require(all(job.get("options",{}).get("target")=="lida_face" for job in jobs.values()),"街の人物はリダ")
    game,film = s,s
    if len(stages)==2:
        first,last = stages
        between = s[first.end():last.start()]
        # 操作列の中の「歩いてから走って」を工程間の接続と取り違えない。
        dividers = list(_ORDER.finditer(between))
        if re.match(r"(?:の|を作る|を撮る|を試す)前に",between):
            _require(list(jobs)==[last.lastgroup,first.lastgroup],"ゲームと撮影の順序")
        elif dividers or re.search("まず|最初に|初めに",s[:first.start()]):
            _require(list(jobs)==[first.lastgroup,last.lastgroup],"ゲームと撮影の順序")
        pos = first.end()+dividers[-1].end() if dividers else last.start()
        game,film = (s[:pos],s[pos:]) if first.lastgroup=="game" else (s[pos:],s[:pos])
    if "game" in jobs:
        _game(game,jobs["game"])
    if "film" in jobs:
        job = jobs["film"]
        opts = job["options"]
        if re.search(r"(?:頭|頭頂|頭の先)から(?:足元|つま先|足先|靴|足の先)まで|全身(?:が入|を入|を収|が収|を映|[もはをが]?(?:画角|画面|フレーム)(?:内)?に(?:入|収|おさ))",film):
            _require(opts.get("full_frame") is True,"全身の画面内検査")
        motion = opts.get("motion","walk")
        if re.search("歩行|歩く|歩いて|歩かせ",film) and not re.search("走|歩かない|歩かせず",film):
            _require(motion=="walk","歩行の映像")
        if re.search("走行|走る|走って|走らせ|駆けて|駆ける",film) and not re.search("歩|走らない|走らせず",film):
            _require(motion=="run","走行の映像")
        from . import dialogue_interval
        duration = dialogue_interval.check(film,job)
        if len(_TIME.findall(duration))==1:
            _require(job["seconds"]==float(_TIME.search(duration)[1]),"映像の秒数")
        for pattern,key in ((r"固定カメラ|(?:カメラ|視点|画角)[はを]?(?:固定|動かさず|動かさない)","fixed"),
                            (r"無音|音(?:声)?(?:なし|無し|抜き|は不要)","silent")):
            if re.search(pattern,film):
                _require(opts.get(key),key)
        if re.search(r"追従(?:は|を)?(?:禁止|なし|不要|しない|せず)|追わず|追わない",film):
            _require(not opts.get("rear_follow"),"後方追従なし")
        elif re.search(r"(?:真?後ろ|背後|後方|背面|背中側)から[^。、,]{0,18}(?:追|ついて|付いて)|"
                       r"背中を[、,]?(?:カメラも?)?[^。]{0,12}(?:追|一緒に|ついて)",film):
            _require(opts.get("rear_follow"),"後方からの追従")
        if re.search(r"正面(?:から|で|のカメラ)|正面撮影|カメラ[はを]正面",film):
            _require(opts.get("front") and not opts.get("rear_follow"),"正面から撮影")
        # 音の列に含まれない音や、ゲームの足音指定を映像へ移さない。
        sounds = set(opts.get("sounds",[]))
        for m in re.finditer(r"(?:足音|風の音|風音)(?:(?:と|や|・|、|,)(?:足音|風の音|風音))*"
                             r"(?:だけ|のみ|を入れ|を付け|はなし|は不要|なし|抜き)",film):
            names = {key for name,key in (("足音","step"),("風","wind")) if name in m[0]}
            if m[0].endswith(("だけ","のみ")):
                _require(sounds==names,"映像の音を限定 "+m[0])
            elif m[0].endswith(("なし","不要","抜き")):
                _require(sounds.isdisjoint(names),"禁止した音 "+m[0])
            else:
                _require(names<=sounds,"必要な音 "+m[0])
        particles = {opts.get("vfx"),*(x["vfx"] for x in opts.get("layers",[]))}
        for name,key in (("雪","snow"),("桜","sakura"),("火の粉","embers")):
            if re.search(name+_DROP,film):
                _require(key not in particles,name+"なし")
            elif (re.search(name+r"(?:の花びら)?(?:[をがもの]?(?:降|舞|散ら|入れ|足し|追加)|の中)",film)
                  or re.search(name+r"[はをも](?:動画|映像|撮影)の(?:とき|時|方|ほう)だけ",s)):
                _require(key in particles,name)


def check(text,request,plan,*,fit=None):
    """検証済みの直接指定と、その指定で作成した実行前の計画を使う。"""
    precheck(text)
    s = _simple(text)
    op = request["operation"]
    if _WAVE.search(s):
        _require(op in ("motion.edit","actor.motion"),"手振りの工程")
    if re.search(r"(?:ゲーム|実時間プレイ|操作が(?:ちゃんと)?効く)",s) and not re.search("ゲーム"+_DROP,s):
        _require(op=="scene.run","ゲームの工程")
    if op=="world.film":
        from . import world_film
        world_film.guard(s,request)
    elif op=="world.edit":
        from . import dialogue_world
        dialogue_world.check(text,request)
    elif op in ("box.edit","model.edit"):
        _geometry(s,plan,fit)
    elif op in ("motion.edit","actor.create","actor.motion"):
        _actor(s,request,plan)
    elif op=="scene.run":
        from . import dialogue_frame
        s = dialogue_frame.standalone(s,request)
        _scene(s,request)
    else:
        raise Hold("mismatch","照合できない制作操作です。")
