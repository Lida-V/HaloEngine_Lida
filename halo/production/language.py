"""AP11。言い換えを既存の文法へ戻し、各節を解釈できた人物指示だけをまとめる。"""
import re
import unicodedata


_DIGITS = str.maketrans("〇零一二三四五六七八九", "00123456789")
_COUNT = re.compile(r"(?<![\d.])([〇零一二三四五六七八九十百千]+)(?:[点.・]([〇零一二三四五六七八九]+))?"
                    r"(?=秒|倍|割|パーセント|%|センチ|ミリ|メートル|cm|mm|m(?![a-z]))", re.I)


def _number(match):
    # 寸法・秒数・倍率の直前だけ。「二十十」等を推測で直さない。
    s = match[1].translate(_DIGITS)
    if not s.isdigit():
        parts = re.fullmatch(r"(?:([1-9]?)千)?(?:([1-9]?)百)?(?:([1-9]?)十)?([1-9]?)",s)
        if not parts:
            return match[0]
        s = str(sum(int(n or 1)*scale for n,scale in zip(parts.groups()[:3],(1000,100,10))
                    if n is not None) + int(parts[4] or 0))
    return s + ("."+match[2].translate(_DIGITS) if match[2] else "")


def _units(text):
    s = _COUNT.sub(_number,text)
    s = re.sub(r"(?<![\d.])(\d+)秒半",r"\1.5秒",s)
    s = re.sub(r"(?<![\d.])半秒","0.5秒",s)
    s = re.sub(r"(?<=\d)パーセント","%",s)
    # 「五割引」「五割増し」等の相対量を単独の倍率にしない。
    return re.sub(r"(?<![\d.])(\d+)割(?=[、。,!にで]|$)",r"\g<1>0%",s)


_LOCK_ITEM = r"(?:服装|服|衣装|髪型|髪形|髪|体型|顔立ち|元データ|原本|背景|照明)"
_JOIN = r"(?:[、,]?(?:と|や|・|及び|および|ならびに)[、,]?|[、,])"
_LOCK_JOIN = rf"(?:{_JOIN}|も[、,]?)"
_LOCK_LIST = rf"{_LOCK_ITEM}(?:{_LOCK_JOIN}{_LOCK_ITEM})*"


def _locks(s):
    """固定対象を従来の名前に揃える。顔立ちと表情は別の指定。"""
    s = re.sub(rf"(?:今の|現在の|元の)?({_LOCK_LIST})(?:のまま|[はをも](?:今のまま|元のまま|現状のまま))",
               r"\1はそのまま",s)
    s = re.sub(rf"({_LOCK_LIST})[はをも]?(?:変更なし|変更無し|キープ(?:したまま|して|する)?|変えることなく)",
               r"\1はそのまま",s)
    s = re.sub(rf"({_LOCK_LIST})(?=[をはも]?(?:そのまま|変更しない|変えない|変えず|固定|維持|触らない))",
               lambda m:re.sub(_LOCK_JOIN,"と",m[1]).replace("服装","衣装").replace("服","衣装"),s)
    return s


_ALIASES = (
    (r"(?<=[、。,])(?:ただし|なお)[、,]?",""),
    (r"変更せずに?|触らずに?|いじらずに?|手を加えずに?","変えず"),
    (r"((?:髪型|衣装|体型|色|高さ|幅|奥行き?|材質)[はを]?)(?:今のまま|元のまま)",r"\1そのまま"),
    (r"変えないまま|変えずに","変えず"),
    (r"笑顔[はを](?:変えず|変えないで|変更しないで)","笑顔を維持して"),
    (r"(設計値|設計寸法|頂点|メッシュ|網目)(?:で|を使って)(?:直して|修正して|編集して|調整して|変更して)(?=[、。,]|$)",r"\1で変更して"),
    (r"横の(?:幅|寸法|サイズ)|横方向の幅","幅"),
    (r"横(?=[をは]?\d+(?:\.\d+)?(?:mm|cm|m|ミリ|センチ|メートル))","幅"),
    (r"((?:幅|高さ|奥行き?|色|材質)[をはも]?(?:固定|維持))して(?=[、。,]|$)",r"\1"),
    (r"に(?:設定して|揃えて|そろえて)","にして"),
    (r"(?<=\d)センチメートル","cm"), (r"(?<=\d)ミリメートル","mm"),
    (r"(?<=\d)メートル","m"),
    (r"肩の幅","肩幅"), (r"目のサイズ","目の大きさ"),
    (r"ボブ(?:ヘアー?|カット)","ボブ"), (r"ポニーテイル","ポニーテール"),
    (r"(?:ウォーキング|歩行)(?:させて|して)","歩いて"),
    (r"(?:ランニング|走行)(?:させて|して)","走って"),
    (r"立ってい?る(?=リダ|[Ll]ida)","立ち姿の"),
    (r"立ったまま待機|立っていて|立って|立たせて|立つ","待機"),
    (r"(ジャンプ|ターン|スピン|待機)させて",r"\1して"),
    (r"(?:めり込み|めりこみ|食い込み|突き抜け)(?=が(?:ない|無い)か|の有無|[をもの]?(?:検査|確認|チェック|調べて))","貫通"),
    (r"(?:足(?:の|が)?滑り|足の?すべり|足が(?:滑る|滑っている|すべる)(?:の)?|フットスライド)","足滑り"),
    (r"歩行(?:中|時)の(?=変形異常|肌の変形|面の(?:つぶれ|潰れ))","歩行の"),
    (r"(挨拶|演技|笑顔)の(?:はじまり|始め|出だし部分)",r"\1の出だし"),
    (r"(?:にっこりし|微笑み|ほほえみ|笑い)ながら|にっこり笑って|微笑んで|ほほえんで","笑顔で"),
    (r"((?:右|左)?手を)(?:振ってほしい|振って欲しい|振るようにして|振らせたい|振ってもらいたい)",r"\1振って"),
    (r"(?:にこっと|にっこり)し(?:て|ながら)","笑顔で"),
    (r"手を(?:振らせて|ふらせて|振ってもらって)","手を振って"),
    (r"(?:おじぎ|お辞儀|会釈)(?:させて)?","会釈"),
    (r"((?:検査|確認|チェック|修正|変更|調整|改善)し|歩かせ|走らせ)(?=[、,。])",r"\1て"),
)


_SECS = r"\d+(?:\.\d+)?秒間?"
_MOTION = r"(?:歩く|歩いて|歩かせて|走る|走って|走らせて|待機|ジャンプ|ターン|スピン)"
_OLD = r"(?:歩く|走る|歩かせる|走らせる|(?:歩いて|走って)もらう|(?:待機|ジャンプ|ターン|スピン)(?:する|させる))"


def _person(s):
    """人物だけの依頼。街の映像・ゲームに人物の文脈を持ち込まない。"""
    if re.search(r"街|町|広場|ステージ|シーン|ゲーム|実時間|プレイ|背景|作品",s):
        return s
    name = re.match(r"^(?:リダ(?:モデル)?|Lida)(?:さん)?(?:には|[がにをのは]|[、,])",s,re.I)
    if name:
        s = s[name.end():]
    # 「歩き方を確認したい」に続く実際の指示が歩行のときだけ同じ目的と認める。
    for noun in ("歩き方","走り方"):
        s = re.sub(rf"^{noun}を(?:確認したい|見たい)(?:です)?[、。,]+(?=(?:{_SECS})?{noun[0]})","",s)
    # 予定の撤回は直前の動作が一つ、代替も動作の場合に限る。条件付きの代替は残す。
    s = re.sub(rf"^(?:{_SECS})?{_OLD}(?:(?:予定|つもり)(?:でした|だった)が|のはやめて|のを取り消して)"
               rf"[、。,]*代わりに[、,]*(?=(?:{_SECS})?{_MOTION})","",s)
    s = re.sub(rf"^(?:{_OLD}の|歩行|走行|待機|ジャンプ|ターン|スピン)(?:ではなく|じゃなくて)[、,]*"
               rf"(?=(?:{_SECS})?{_MOTION})","",s)
    # 寸法変更の文から「この人物」を落とすと、箱の依頼と誤認する。
    s = re.sub(rf"^(?:このキャラクター|このキャラ|この人物)[にをでが](?=(?:{_SECS})?(?:笑顔|会釈|[右左]?手|{_MOTION}))","",s)
    s = re.sub(r"(右手|左手)で(?:手を)?(?=(?:振って|振る|ふって|振らせる))",r"\1を",s)
    s = re.sub(r"手を(右手|左手)で(?=振って|振る|ふって)",r"\1を",s)
    s = re.sub(r"(右手|左手)で(?:あいさつ|挨拶)(?:して|させて|する)",r"\1を振って",s)
    s = re.sub(r"(手を(?:振って|振る|ふって))(?:あいさつ|挨拶)(?:して|させて|する)",r"\1",s)
    s = re.sub(r"会釈しながら(?=(?:右|左)?手を)","会釈して",s)
    s = re.sub(r"((?:右|左)?手を)(?:振らせる|ふらせる|振っている)",r"\1振って",s)
    s = re.sub(r"(歩かせ|走らせ)たい(?:です)?(?=[、。,]|$)",r"\1て",s)
    s = re.sub(r"(歩いて|走って|振って)もらって(?=から)",r"\1",s)
    s = re.sub(r"(待機|ジャンプ|ターン|スピン)(?:している|する|させる)",r"\1",s)
    s = re.sub(r"(歩いて|走って)いる",r"\1",s)
    s = re.sub(rf"({_MOTION})(?:動き|動作|様子|ところ)を(?={_SECS})",r"\1",s)
    s = re.sub(r"(歩いた|走った|待機した)(?:後|あと)(?:で|に)?[、,]*(?=\d)",
               lambda m:{"歩いた":"歩いて","走った":"走って","待機した":"待機"}[m[1]]+"から",s)
    # 同じ手の指示を2回受けたとき、一度の手振りにまとめない。
    waves = re.findall(r"(右|左)?手を?(?:少し)?(?:小さく|軽く)?(?:振って|振る|ふって)",s)
    if len(waves)!=len(set(waves)) or "" in waves and len(waves)>1:
        raise ValueError("手振りの回数と使う手を確認してください")
    return ("リダに" if name else "")+s


def _requests(s):
    """節の境界だけを整え、依頼に含まれる条件・限定・取り消しは残す。"""
    s = re.sub(r"(^|[、。,])(?:すみません|えっと|ええと|あの|恐れ入りますが)[、,]",r"\1",s)
    s = re.sub(r"^(?:今回は|今度は|今回(?!の|も|だけ|しか|に限り))[、,]?","",s)
    request = r"(?:よろしく)?お願い(?:します|いたします|できますか|できませんか|したいです)"
    end = r"(?=[、。,!？?]|$)"
    # 「動画と図まで」は列挙した成果物全部。「1秒まで」「動画だけ」は限定なので扱わない。
    s = re.sub(rf"({_ITEM}(?:{_JOIN}{_ITEM})+)まで[をも]?{request}{end}",r"\1を出力してください",s,flags=re.I)
    s = re.sub(rf"({_ITEM})[をも]?{request}{end}",r"\1を出力してください",s,flags=re.I)
    verbs = (r"(?:確認|検査|検証|チェック|変更|調整|作成|制作|出力|保存|維持|固定|修正|改善|テスト"
             r"|待機|歩行|走行|ターン|ジャンプ|スピン|会釈)")
    s = re.sub(rf"({verbs})を?でき(?:ますか|ませんか){end}",r"\1してください",s)
    s = re.sub(rf"にでき(?:ますか|ませんか){end}","にしてください",s)
    tail = (r"(?:もらえ|いただけ|頂け|くれ)(?:ますか|ませんか|ないでしょうか)"
            r"|(?:くれる|もらえる|くれないか)|(?:もらい|いただき|頂き)たい(?:です)?|(?:ほしい|欲しい)(?:です|な)?|(?:ください|下さい)(?:ませ)?")
    s = re.sub(rf"(?:([てで])(?:{tail})|を?{request})(?:[!?]+|(?=[、。,]|$))",
               lambda m:(m[1] or "")+("、" if m[0][-1] in "!?" and m.end()!=len(s) else ""),s)
    s = re.sub(r"([てで])(?:もらって|いただいて|もらい|いただき)(?=[、,。]|$)",r"\1",s)
    return re.sub(r"[!。]+$","",s)


def _english_to_ja(text: str) -> str | None:
    """日本語文字を含まない英語プロンプトを既存の人物文法（日本語）へ正規化する。"""
    if re.search(r"[ぁ-んァ-ヶ一-龥]", text):
        return None
    s = unicodedata.normalize("NFKC", text).strip()
    if not s or not re.search(r"[a-zA-Z]", s):
        return None
    low = s.lower()
    if re.search(r"[\d]\s+[\d]", low):
        return None
    # 英語の人物指示語彙が含まれない場合は既存処理へ委ねる
    if not re.search(
        r"\b(height|shoulder|arm|arms|hand|hip|waist|leg|legs|eye|eyes|mouth|ear|"
        r"hair|bob|ponytail|twintail|twintails|outfit|dress|gown|bodysuit|"
        r"walk|walking|run|running|idle|stand|standing|jump|turn|spin|"
        r"smile|smiling|wave|waving|bow|bowing|nod|nodding|"
        r"penetration|collision|cross\s*check|front|follow|fixed\s*camera|"
        r"keep|video|views|lida)\b",
        low,
    ):
        return None

    low = re.sub(r"[.!]+$", "", low).strip()
    # 否定・疑問・未対応指示を推測で落とさない
    if re.search(r"\b(don't|do\s+not|without|never|delete|remove|cancel)\b|\?", low):
        return None

    prefix = ""
    m_name = re.match(r"^(?:for\s+)?lida(?:\s+model)?(?:['’]s|\s*,|\s+)", low)
    if m_name:
        prefix = "リダに"
        low = low[m_name.end():].strip()

    # 文の区切り（then / and / , / ;）を揃える
    low = re.sub(r"\s*(?:;|->|→)\s*", "、", low)
    low = re.sub(r",?\s*\bthen\b\s*", "→", low)
    low = re.sub(r"\s*,\s*", "、", low)

    def _conv_clause(c: str) -> str:
        c = c.strip()
        if not c:
            return ""
        # "and" でつながれた動作・表情・寸法を分解
        parts = re.split(r"\s+\band\b\s+", c)
        out_parts = []
        trailing_sec = None
        for idx, p in enumerate(parts):
            p = p.strip()
            if not p:
                continue
            # 末尾に付いた "for 3s" / "3 seconds" を切り出す
            m_sec = re.search(r"(?:\bfor\s+)?(\d+(?:\.\d+)?)\s*(?:seconds?|secs?|s)\b", p)
            sec_txt = ""
            if m_sec:
                sec_txt = f"{m_sec[1]}秒"
                p = (p[:m_sec.start()] + " " + p[m_sec.end():]).strip()
                if not p:
                    out_parts.append(sec_txt)
                    continue
                if idx == len(parts) - 1 and len(parts) > 1 and not re.search(
                    r"\b(walk|walking|run|running|idle|stand|standing|jump|turn|spin)\b", p
                ):
                    trailing_sec = sec_txt
                    sec_txt = ""

            p = re.sub(r"\bplease\b", "", p).strip()
            p = re.sub(r"\bwith\s+video\b|\bexport\s+video\b|\bvideo\b", "動画付き", p)
            p = re.sub(r"\bviews\b|\b4[\s-]?view(?:s)?\b", "確認図", p)
            p = re.sub(r"\bfront\s+(?:full\s*body|camera|view)\b|\bfront\b", "正面から全身", p)
            p = re.sub(r"\bfollow\s+camera\b|\bfollow\b", "追従カメラ", p)
            p = re.sub(r"\bfixed\s+camera\b|\bkeep\s+camera\b", "固定カメラ", p)
            p = re.sub(r"\bkeep\s+(?:the\s+)?(outfit|clothes|clothing)\b", "衣装はそのまま", p)
            p = re.sub(r"\bkeep\s+(?:the\s+)?hair(?:style)?\b", "髪型はそのまま", p)
            p = re.sub(r"\bkeep\s+(?:the\s+)?body\b", "体型はそのまま", p)
            p = re.sub(r"\bkeep\s+(?:the\s+)?face\b", "顔立ちはそのまま", p)
            p = re.sub(r"\b(?:check\s+)?(?:penetration|collision|intersections?)\b|\bcross[\s-]?check\b", "貫通検査", p)
            p = re.sub(r"\bheight\s*(?:is|to|=|:)?\s*(\d+(?:\.\d+)?)\s*(cm|mm|m)\b", r"身長\1\2", p)
            p = re.sub(r"\bshoulder\s+width\s*(?:is|to|=|:)?\s*(\d+(?:\.\d+)?)\s*x?\b", r"肩幅\1倍", p)
            p = re.sub(r"\barm\s+length\s*(?:is|to|=|:)?\s*(\d+(?:\.\d+)?)\s*x?\b", r"腕の長さ\1倍", p)
            p = re.sub(r"\bhand\s+(?:size|scale)\s*(?:is|to|=|:)?\s*(\d+(?:\.\d+)?)\s*x?\b", r"手の大きさ\1倍", p)
            p = re.sub(r"\bhip\s+width\s*(?:is|to|=|:)?\s*(\d+(?:\.\d+)?)\s*x?\b", r"腰幅\1倍", p)
            p = re.sub(r"\bwaist\s+width\s*(?:is|to|=|:)?\s*(\d+(?:\.\d+)?)\s*x?\b", r"ウエスト幅\1倍", p)
            p = re.sub(r"\b(?:arm\s+thickness|arms)\s*(?:is|to|=|:)?\s*(\d+(?:\.\d+)?)\s*x?\b", r"腕の太さ\1倍", p)
            p = re.sub(r"\b(?:leg\s+thickness|legs)\s*(?:is|to|=|:)?\s*(\d+(?:\.\d+)?)\s*x?\b", r"脚の太さ\1倍", p)
            p = re.sub(r"\beye\s+(?:size|scale)\s*(?:is|to|=|:)?\s*(\d+(?:\.\d+)?)\s*x?\b", r"目の大きさ\1倍", p)
            p = re.sub(r"\beye\s+height\s*(?:is|to|=|:)?\s*(\d+(?:\.\d+)?)\s*x?\b", r"目の縦幅\1倍", p)
            p = re.sub(r"\bmouth\s+width\s*(?:is|to|=|:)?\s*(\d+(?:\.\d+)?)\s*x?\b", r"口幅\1倍", p)
            p = re.sub(r"\bear\s+(?:size|scale)\s*(?:is|to|=|:)?\s*(\d+(?:\.\d+)?)\s*x?\b", r"耳の大きさ\1倍", p)
            p = re.sub(r"\b(?:at\s+)?(\d+(?:\.\d+)?)\s*m/s\b", r"秒速\1m", p)
            p = re.sub(r"\b(?:hair(?:style)?\s+)?(bob|long\s+hair|long|ponytail|twintails?|twin\s*tails?)(?:\s+hair(?:style)?)?\b",
                       lambda m: "髪型を" + {
                           "bob": "ボブ", "long": "ロングヘア", "long hair": "ロングヘア",
                           "ponytail": "ポニーテール", "twintail": "ツインテール",
                           "twintails": "ツインテール", "twin tail": "ツインテール",
                           "twin tails": "ツインテール",
                       }[re.sub(r"\s+", " ", m[1])], p)
            p = re.sub(r"\b(?:outfit\s+)?(dress|gown|bodysuit)(?:\s+outfit)?\b",
                       lambda m: "衣装を" + {"dress": "ドレス", "gown": "ガウン", "bodysuit": "ボディスーツ"}[m[1]], p)
            p = re.sub(r"\bwave\s+(?:her\s+|the\s+)?right\s+hand\b|\bright\s+hand\s+wave\b", "右手を振って", p)
            p = re.sub(r"\bwave\s+(?:her\s+|the\s+)?left\s+hand\b|\bleft\s+hand\s+wave\b", "左手を振って", p)
            p = re.sub(r"\bwave(?:\s+(?:her\s+|the\s+)?hand)?\b|\bwaving\b", "手を振って", p)
            p = re.sub(r"\bsmil(?:e|ing)\b", "笑顔で", p)
            p = re.sub(r"\b(?:bow|bowing|nod|nodding)\b", "会釈", p)
            p = re.sub(r"\b(?:walk|walking)\b", "歩いて", p)
            p = re.sub(r"\b(?:run|running)\b", "走って", p)
            p = re.sub(r"\b(?:idle|stand|standing)\b", "待機", p)
            p = re.sub(r"\bjumping\b|\bjump\b", "ジャンプ", p)
            p = re.sub(r"\bturning\b|\bturn\b", "ターン", p)
            p = re.sub(r"\bspinning\b|\bspin\b", "スピン", p)
            p = re.sub(r"\s+", "", p)
            if sec_txt:
                p = sec_txt + p
            if p:
                out_parts.append(p)
        if trailing_sec:
            out_parts.insert(0, trailing_sec)
        return "、".join(out_parts)

    segments = []
    for seq_part in low.split("→"):
        clauses = [_conv_clause(c) for c in seq_part.split("、")]
        clauses = [c for c in clauses if c]
        if clauses:
            segments.append("、".join(clauses))
    if not segments:
        return None
    return prefix + "→".join(segments)


def _chinese_to_ja(text: str) -> str | None:
    """ひらがな・カタカナを含まない簡体字中国語プロンプトを既存の人物文法（日本語）へ正規化する。"""
    if re.search(r"[ぁ-んァ-ヶ]", text):
        return None
    s = unicodedata.normalize("NFKC", text).strip()
    if not s or not re.search(r"[\u4e00-\u9fff]", s):
        return None
    if not re.search(
        r"(?:走|跑|挥|摆|点头|鞠躬|转身|旋转|跳跃|跳|待机|站立|站|微笑|笑|"
        r"发型|头发|短发|波波头|双马尾|马尾|长发|连体衣|礼服|裙子|服装|"
        r"厘米|毫米|肩宽|腰宽|臀宽|臂长|腿粗|臂粗|眼高|嘴宽|耳大小|检查|穿模|莉达|然后|并|跟随|视频|视图)",
        s,
    ):
        return None
    if re.search(r"不要|别|禁止|删除|移除|取消|不含|\?", s):
        return None

    s = re.sub(r"[。！!]+$", "", s).strip()
    prefix = ""
    m_name = re.match(r"^(?:让|给)?莉达(?:模型)?(?:[，,、的\s]+)?", s)
    if m_name:
        prefix = "リダに"
        s = s[m_name.end():].strip()

    s = re.sub(r"\s*(?:;|->|→|然后|接着|再)\s*", "→", s)
    s = re.sub(r"\s*(?:,|，|、)\s*", "、", s)

    def _conv_zh_clause(c: str) -> str:
        c = c.strip()
        if not c:
            return ""
        # "并且/并/同时/和" を分解し、末尾の秒数を共通化できるようにする
        c = re.sub(r"(?:并且|同时|并|以及|而且|和)", "、", c)
        c = re.sub(r"厘米", "cm", c)
        c = re.sub(r"毫米", "mm", c)
        c = re.sub(r"米(?!/s)", "m", c)
        c = re.sub(r"(\d+(?:\.\d+)?)秒钟?", r"\1秒", c)
        c = re.sub(r"带视频|导出视频|输出视频|视频", "動画付き", c)
        c = re.sub(r"4视图|四视图|确认图", "確認図", c)
        c = re.sub(r"正面全身|正面视角|正面", "正面から全身", c)
        c = re.sub(r"跟随镜头|追随镜头|跟随相机", "追従カメラ", c)
        c = re.sub(r"固定镜头|固定相机|保持相机", "固定カメラ", c)
        c = re.sub(r"保持服装|服装不变", "衣装はそのまま", c)
        c = re.sub(r"保持发型|发型不变", "髪型はそのまま", c)
        c = re.sub(r"保持体型|体型不变", "体型はそのまま", c)
        c = re.sub(r"保持脸型|保持五官|脸型不变", "顔立ちはそのまま", c)
        c = re.sub(r"检查穿模|穿模检查|检查碰撞", "貫通検査", c)
        c = re.sub(r"身高(?:设为|调到|改为|为|到|=|:)?(\d+(?:\.\d+)?)(cm|mm|m)", r"身長\1\2", c)
        c = re.sub(r"肩宽(?:设为|为|=|:)?(\d+(?:\.\d+)?)倍?", r"肩幅\1倍", c)
        c = re.sub(r"(?:手臂长度|臂长)(?:设为|为|=|:)?(\d+(?:\.\d+)?)倍?", r"腕の長さ\1倍", c)
        c = re.sub(r"(?:手部大小|手大小)(?:设为|为|=|:)?(\d+(?:\.\d+)?)倍?", r"手の大きさ\1倍", c)
        c = re.sub(r"臀宽(?:设为|为|=|:)?(\d+(?:\.\d+)?)倍?", r"腰幅\1倍", c)
        c = re.sub(r"腰宽(?:设为|为|=|:)?(\d+(?:\.\d+)?)倍?", r"ウエスト幅\1倍", c)
        c = re.sub(r"(?:手臂粗细|臂粗)(?:设为|为|=|:)?(\d+(?:\.\d+)?)倍?", r"腕の太さ\1倍", c)
        c = re.sub(r"(?:腿部粗细|腿粗)(?:设为|为|=|:)?(\d+(?:\.\d+)?)倍?", r"脚の太さ\1倍", c)
        c = re.sub(r"(?:眼睛大小|眼大小)(?:设为|为|=|:)?(\d+(?:\.\d+)?)倍?", r"目の大きさ\1倍", c)
        c = re.sub(r"(?:眼睛高度|眼高)(?:设为|为|=|:)?(\d+(?:\.\d+)?)倍?", r"目の縦幅\1倍", c)
        c = re.sub(r"嘴宽(?:设为|为|=|:)?(\d+(?:\.\d+)?)倍?", r"口幅\1倍", c)
        c = re.sub(r"耳朵大小(?:设为|为|=|:)?(\d+(?:\.\d+)?)倍?", r"耳の大きさ\1倍", c)
        c = re.sub(r"(?:速度)?(\d+(?:\.\d+)?)m/s", r"秒速\1m", c)
        c = re.sub(r"(?:发型)?(?:设为|改为|换成)?(波波头|短发|长发|双马尾|马尾)",
                   lambda m: "髪型を" + {
                       "波波头": "ボブ", "短发": "ボブ", "长发": "ロングヘア",
                       "双马尾": "ツインテール", "马尾": "ポニーテール",
                   }[m[1]], c)
        c = re.sub(r"(?:服装)?(?:设为|改为|换成)?(礼服裙|连体衣|礼服|裙子)",
                   lambda m: "衣装を" + {
                       "礼服裙": "ガウン", "礼服": "ガウン",
                       "连体衣": "ボディスーツ", "裙子": "ドレス",
                   }[m[1]], c)
        # "微笑挥右手3秒" -> "3秒、笑顔で、右手を振って"
        c = re.sub(r"挥(?:动)?右手|右手挥(?:动|手)?", "、右手を振って", c)
        c = re.sub(r"挥(?:动)?左手|左手挥(?:动|手)?", "、左手を振って", c)
        c = re.sub(r"挥(?:动)?手|摆手", "、手を振って", c)
        c = re.sub(r"微笑着?|笑著|笑容", "、笑顔で", c)
        c = re.sub(r"鞠躬|点头|行礼", "、会釈", c)
        c = re.sub(r"行走|走路|走动|走", "歩いて", c)
        c = re.sub(r"奔跑|跑步|跑动|跑", "走って", c)
        c = re.sub(r"待机|站立|站姿|站", "待機", c)
        c = re.sub(r"跳跃|跳", "ジャンプ", c)
        c = re.sub(r"转身|转向", "ターン", c)
        c = re.sub(r"旋转|转圈", "スピン", c)
        c = re.sub(r"\s+", "", c)
        # 節の末尾に付いた秒数を先頭へ移す（例: "笑顔で、右手を振って3秒" -> "3秒、笑顔で、右手を振って"）
        m_tail = re.search(r"(\d+(?:\.\d+)?秒)$", c)
        if m_tail and not c.startswith(m_tail[1]):
            body = c[:m_tail.start()].strip("、")
            c = f"{m_tail[1]}、{body}" if body else m_tail[1]
        c = re.sub(r"、+", "、", c).strip("、")
        return c

    segments = []
    for seq_part in s.split("→"):
        clauses = [_conv_zh_clause(c) for c in seq_part.split("、")]
        clauses = [c for c in clauses if c]
        if clauses:
            segments.append("、".join(clauses))
    if not segments:
        return None
    return prefix + "→".join(segments)


def normalize(text: str) -> str:
    """否定、固定、数量の限定、未対応の語句は残して各操作の文法に渡す。"""
    s = unicodedata.normalize("NFKC",text).strip()
    en = _english_to_ja(s)
    if en is not None:
        s = en
    else:
        zh = _chinese_to_ja(s)
        if zh is not None:
            s = zh
    if re.search(r"[\d〇零一二三四五六七八九十百千]\s+[\d〇零一二三四五六七八九十百千]",s):
        return s  # 既存の寸法・人物文法がエラーにする。「1 2秒」を12秒にしない。
    s = _units(re.sub(r"\s+","",s))
    s = re.sub(r"(?:だいたい|およそ|約)?(\d+(?:\.\d+)?秒間?)(?:ほど|くらい|ぐらい|程度)?",r"\1",s)
    s = _requests(s)
    for pattern,replacement in _ALIASES:
        s = re.sub(pattern,replacement,s)
    return _person(_locks(s))


# GLBは人物制作の標準出力。出力の種類を限定した場合はこの文法に一致させない。
_MEDIA = {"動画":"video","映像":"video","mp4":"video","mp4動画":"video","ムービー":"video","試写動画":"video",
          "確認図":"views","4方向の確認図":"views","四方向の確認図":"views","glb":None}
_ITEM = "(?:"+"|".join(sorted(_MEDIA,key=len,reverse=True))+")"
_EXPORT = re.compile(rf"({_ITEM}(?:{_JOIN}{_ITEM})*)"
                     r"(?:[をもで]?(?:書き出して|出力して|保存して|出して|付けて|つけて|作って|作成して|制作して)|にして|付き|も)"
                     r"(?=[、。,]|$)", re.I)


def actor(text: str) -> dict | None:
    """接頭辞を除いた複合指示。初稿のジェスチャーと試写への修正を混ぜない。"""
    from .actor_intent import parse, shot_for
    from ..film_review.revise import understand
    try:
        s = normalize(text)
    except ValueError:
        return None
    if not s or len(s)>1000 or re.search(r"\d\s+\d",s):
        return None
    s = re.sub(rf"(?:ところ|様子|(?<!立ち)姿)[をの](?=(?:{_SECS}の)?{_ITEM})","、",s,flags=re.I)
    s = re.sub(rf"({_SECS})の(?={_ITEM})",r"、\1、",s,flags=re.I)
    outputs = {}
    for clause in _EXPORT.finditer(s):
        for name in re.split(_JOIN,clause[1].lower()):
            key = _MEDIA[name]
            if key in outputs:
                return None
            outputs[key] = True
    outputs.pop(None,None)
    s = _EXPORT.sub("、",s)
    # 「正面から全身」等の方向を分割しない。次の尺が指定された場合だけ連結する。
    s = re.sub(r"(?:から|それから|その後|そのあと|次に|続いて|続けて)[、,。]*(?=\d+(?:\.\d+)?秒)","→",s)
    gestures = {}
    other = []
    for clause in re.split(r"[、。,]+",s):
        if not clause:
            continue
        duration = re.match(r"\d+(?:\.\d+)?秒間?",clause)
        try:
            actions = understand(clause[duration.end():] if duration else clause)
        except ValueError:
            other.append(clause)
            continue
        if set(actions)-{"right","left","wave","smile","bow"} or gestures.keys() & actions.keys():
            return None
        gestures.update(actions)
        if duration:
            other.append(duration[0])
    try:
        q = parse("、".join(other))
        for shot in q.get("sequence",[]):
            shot_for(shot)
    except ValueError:
        return None
    if gestures:
        if (len({"left","right","wave"} & gestures.keys())>1 or q.get("motion","idle")!="idle"
                or {"sequence","speed"} & q.keys()):
            return None
        q["gestures"] = gestures
    if not q.keys()-{"seconds","speed","camera","video","visual"} or q.keys() & outputs.keys():
        return None
    return dict(q,**outputs)
