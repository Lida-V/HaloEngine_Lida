"""AP11。移動時間を操作ごとに読み、ゲームの検査全体の尺と区別する。"""
import re

from ..game_review.sequence import FPS,KEYS,MINIMUM,issues,validate


def describe():
    return dict(example=[dict(action="walk",seconds=2),dict(action="jump",seconds=1.5)],
                required=["action","seconds"],minimum_seconds=MINIMUM.copy(),
                direction=list(KEYS),fps=FPS,
                instructions=["配列順。walk / run はカメラから見た direction。省略時は前。",
                              "wait は入力を放す。jump は区間の先頭で1回だけ跳び、着地まで調べる。",
                              "game.seconds は各区間の合計で1〜30秒。verify_jump とは併用不可。"])


_SECONDS = r"(\d+(?:\.\d+)?)秒間?"
_DIRECTION = r"(前方|前|後方|後ろ|右|左)(?:へ|に|向きに)"
_MOVE = (r"(?:(?P<walk>歩いて|歩き|歩く|歩いた|歩かせ[てた]|歩けるか|歩行(?:して|し|する)?|進んで|進む|前進(?:して|し|する)?)"
         r"|(?P<run>走って|走り|走る|走った|走らせ[てた]|走れるか|走行(?:して|し|する)?|ダッシュ(?:して|し|する)?)"
         r"|(?P<wait>(?:その場で)?(?:待って|待つ|待った|止まって|停止(?:して|し|する)?|待機(?:して|し|する)?)))")
_TIMED = re.compile(rf"(?:{_DIRECTION})?{_SECONDS}[のは]?(?:{_DIRECTION})?{_MOVE}")
_AFTER = re.compile(rf"(前進|歩行|走行|待機|停止)(?:を)?{_SECONDS}(?:して|し)?")
_NAMES = {"前進":"walk","歩行":"walk","走行":"run","待機":"wait","停止":"wait"}
_COUNT = r"([1-9]\d?|[一二三四五六七八九])(?:回|度)"
_JUMP = re.compile(rf"(?:(?:その場で)?(?:{_COUNT}の?)?(?:ジャンプ|跳躍)(?:を?{_COUNT})?(?:して|する|した|し)?"
                   rf"|(?:{_COUNT})?(?:跳んで|跳ぶ|跳べるか|飛び跳ねて|飛び跳ねる))"
                   r"(?:[、,→]?(?:そのまま|その後[、,]?|そのあと[、,]?)?着地"
                   r"(?:まで|して|する|した|できる|し)?(?:か|こと)?)?")
_SEP = re.compile(r"(?:(?<=て)もらって)?[、,。]*(?:から|(?<=た)ら|次に|その後に?|そのあとに?|続いて|続けて|それから|そこから|→|(?:後|あと)[にで]?)?[、,。]*"
                  r"(?P<final>最後に)?(?:また)?[、,]*")
_HEAD = re.compile(r"(?:動作|操作)?(?:確認|検査|検証|チェック|テスト)[、,。]+")
_FIRST = re.compile(r"^(?:まずは?|先ず|最初に|最初の)[、,]?")
_ACTOR = re.compile(r"(?:リダ(?:モデル)?|lida)(?:さん)?[がをには][、,]?",re.I)
_LAND = re.compile(r"(?:みて)?[、,。]*(?:ちゃんと|きちんと)?(?:地面に)?"
                   r"(?:(?:降りられる|着地できる|着地する)(?:ところ|こと)?(?:まで|か)|着地(?:まで)?)")
_END = re.compile(r"(?:の順(?:番)?で|できるか|するか|の?動作|の?操作)?(?:だけ|のみ)?[をも]?"
                  r"(?:確かめて|調べて|試して|(?:動作)?(?:確認|検査|検証|チェック|テスト)(?:して|し|する)?)"
                  r"(?:みて)?(?:ください|ほしい)?[。!]*$")
_NUMBERS = str.maketrans("一二三四五六七八九","123456789")
_DIRECTIONS = {"前方":"forward","前":"forward","後方":"backward","後ろ":"backward",
               "右":"right","左":"left"}


def parse(s,location,standalone):
    """全文を読める場合だけ採用。単なる演技やゲーム制作を起動試験にしない。"""
    end = _END.search(s)
    if "秒" not in s and "ジャンプ" not in s and "跳" not in s:
        return None
    prefix = re.match(rf"(?:今ある|既存の)?(?:(?P<place>{location})[、,]?)?"
                      r"(?:(?P<game>ゲーム|実時間プレイ)(?:の(?:方|ほう))?(?P<only>だけ|のみ)?"
                      r"(?:の動作検査で|で|の|は|を)?[、,]?)?",s)
    if not (prefix["place"] or prefix["game"]) or (prefix["only"] and not standalone):
        return None
    # 「ゲームの動作確認、…」のように検査が先頭で明記されることもある。
    head = _HEAD.match(s,prefix.end()) if prefix["game"] else None
    # ゲームを明記した操作列は、末尾が操作の依頼なら検査として扱う。
    imperative = bool(prefix["game"] and standalone and s.rstrip("、,。!").endswith(("て","で")))
    if not (head or end or imperative):
        return None
    body = s[head.end() if head else prefix.end():end.start() if end else None].rstrip("、,。!")
    first = _FIRST.match(body)
    if first:
        body = body[first.end():]
    actor = _ACTOR.match(body)
    if actor:
        body = body[actor.end():]
        if not first:
            body = _FIRST.sub("",body)
    body = re.sub("まっすぐ|真っすぐ|真っ直ぐ","前に",body)
    controls = []
    final = False
    pos = 0
    while pos<len(body):
        if match := _TIMED.match(body,pos):
            before,seconds,after = match.group(1,2,3)
            direction = _DIRECTIONS.get(before or after)
            if (before and after) or (direction and match["wait"]):
                return None
            if direction not in (None,"forward") and match[0].endswith(("前進","前進して","前進する","前進し")):
                return None
            item = dict(action=match.lastgroup,seconds=float(seconds))
            if direction not in (None,"forward"):
                item["direction"] = direction
            controls.append(item)
        elif match := _AFTER.match(body,pos):
            controls.append(dict(action=_NAMES[match[1]],seconds=float(match[2])))
        elif match := _JUMP.match(body,pos):
            counts = [n for n in match.groups() if n]
            if len(counts)>1:
                return None
            count = int(counts[0].translate(_NUMBERS)) if counts else 1
            if count>20:
                raise ValueError("ゲーム検査の合計は30秒までです")
            controls.extend(dict(action="jump",seconds=MINIMUM["jump"]) for _ in range(count))
        else:
            return None
        pos = match.end()
        # 着地の確認は直前のジャンプにだけ結び付ける。
        if match.re is _JUMP and (landing := _LAND.fullmatch(body,pos)):
            pos = landing.end()
        if pos<len(body):
            sep = _SEP.match(body,pos)
            if final or sep.end()==len(body) or (not sep[0] and not match[0].endswith(("て","で","り","き","し"))):
                return None
            final = bool(sep["final"])
            pos = sep.end()
    if not controls or (not (head or end) and len(controls)<2):
        return None
    total = sum(item["seconds"] for item in controls)
    validate(controls,total)
    step = dict(kind="game",seconds=round(total*FPS)/FPS,controls=controls)
    if actor:
        step["options"] = dict(target="lida_face")
    return step
