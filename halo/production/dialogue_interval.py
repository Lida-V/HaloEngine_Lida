"""粒子の表示区間。依頼の時間を映像の尺と混ぜず、効果別に照合する。"""
import re
from decimal import Decimal

from . import scene_intent as intent
from .compound import Hold


_NUM = r"\d+(?:\.\d+)?"
_FX = rf"(?:{intent._FX}|降雪)"
_TIME = re.compile(
    rf"(?P<half>前半|後半)(?:の?(?P<span>{_NUM})秒間?)?"
    rf"|(?P<edge>最初|冒頭|初め|ラスト|最後|終わり|末尾|終端)(?:の|に)?(?P<length>{_NUM})秒間?"
    rf"|(?P<start>{_NUM})秒?(?:から|〜|~|–|→|～)(?P<end>{_NUM})秒(?:まで|間)?"
    rf"|(?P<point>{_NUM})秒(?P<side>以降|から最後まで|からラストまで|まで|から(?!{_NUM}))")
# 語順は「雪を前半だけ」「前半だけ雪を」の両方。時間数値の前後に別の対象を挟まない。
_VERB = (r"(?:降らせる|降らせて|降るようにして|舞わせて|散らして|出して|入れて|表示して|"
         r"追加して|見せて|残して|に絞って|に限定して|に限って|にして|に変えて|に変更して|にしてください|にする|に|で)?")
_PARTICLE = rf"(?P<name>{_FX})(?:の(?:表示|演出|エフェクト|降る時間|出る時間|見える時間|演出時間|表示時間|表示区間))?[はをがも]?"
_WHEN = r"(?:映像の|動画の|このカットの|カットの)?@(?:の?間|の?時間帯)?(?:に?(?:だけ|のみ)|限定)?[にはでも]?"
_ORDERS = [re.compile(r"(?:この(?:カット|映像|動画)(?:では|の|は)?)?"+parts+_VERB+r"(?:にして|に変更して|にしてほしい|ほしい|だけ|のみ)?")
           for parts in (_PARTICLE+_WHEN, _WHEN+_PARTICLE)]
_MARKER = re.compile(r"前半|後半|(?:冒頭|最初|最後|ラスト)(?:の)?\d|秒(?:間)?(?:だけ|のみ|まで|以降|から)")
_NEGATIVE = re.compile("以外|なし|無し|やめ|外し|止め|消し|抜き|降らせず|降らせない|禁止|除い|出さない|じゃなく|ではなく|隠し|除く|除外|非表示|映らない|出ない|降らない|見せない")


def seconds(text):
    def convert(m):
        return format(Decimal(m[1])/1000,"f")+"秒"
    return re.sub(rf"(?<![\d.])({_NUM})(?:ミリ秒|ms(?![a-z]))",convert,text,flags=re.I)


_SPLIT = re.compile(
    rf"(^|[。、,!])({_FX})(?:が(?:降る|出る|舞う|映る)時間|の(?:表示|演出|表示時間|表示区間)|を出す時間)?"
    r"[をは](\d+)(?:つ|区間|回|つの区間)に(?:分けて|分割して)(?:ほしいです|ほしい|ください|下さい|ね)?[。:、,]")
_GAP = re.compile(rf"^(?:その)?(?:間|合間|隙間)(?:の?({_NUM})秒間?)?(?=[にはでのも]|だけ|のみ)")


def join(text,step=None):
    """映る対象と時間の間だけをつなぐ。別操作の読点は残す。"""
    text = re.sub(rf"({_FX})(?:が(?:映る|見える|出る|降っている|降ってる|降る|舞っている|舞う|表示される)の|を(?:映す|表示する|降らせる)の)?"
                  rf"([はをも])[、,]?(?=(?:開始|最初|冒頭|最後|前半|後半|{_NUM}(?:秒|〜|~|～)))",r"\1\2",text)
    text = re.sub(rf"(?:開始|スタート)(?:から|後)(?={_NUM}秒)","",text)
    text = re.sub(r"(?<=秒)(?:たったところ|経った時点|のところ|の時点|経過した時点)(?=から|まで)","",text)
    # 「冒頭と末尾の各250ms」は両方に長さを補う。映像そのものの尺とは分ける。
    text = re.sub(rf"(最初|冒頭|初め)(?:と|や|・|および|及び)(最後|末尾|終わり|ラスト|終端)"
                  rf"(?:の|に)?(?:各|それぞれ)?({_NUM})秒間?(?:ずつ)?",r"\1\3秒と\2\3秒",text)
    # 列挙の読点は節の境界にしない。「雪は前半、後半は桜」の別指定は残す。
    matches = list(_TIME.finditer(text))
    for a,b in reversed(list(zip(matches,matches[1:]))):
        mid = text[a.end():b.start()]
        if not re.fullmatch(r"(?:の?間)?(?:と|、|,)(?:、|,|と|それと|そして|さらに|あと|及び|および)?",mid):
            continue
        before = re.split(r"[、。,!]",text[:a.start()])[-1]
        if re.search(_FX,before) and re.match(rf"(?:だけ|のみ)?[はにで]?(?:{_FX})",text[b.end():]):
            continue
        text = text[:a.end()]+"と"+text[b.start():]
    # 「表示を2つに分けて。AとB」のような導入は、指定数と直後の区間数を必ず照合。
    def connect(m):
        following = re.split(r"[、。,!]",text[m.end():],1)[0]
        if not _TIME.match(following) or len(list(_TIME.finditer(following)))!=int(m[3]):
            _stop("指定した分割数と直後の時間指定を照合できません。")
        return m[1]+m[2]+"は"
    text = _SPLIT.sub(connect,text)
    parts = re.split(r"([、。,!])",text)
    for i in range(0,len(parts),2):
        gap = _GAP.match(parts[i])
        if not gap or not re.search(_FX,parts[i]):
            continue
        previous = _read(parts[i-2],step["seconds"],whole=False) if step and i>=2 else None
        if not previous or len(previous[1])!=2:
            _stop("間に効果を表示するには、直前に2つの区間を指定してください。")
        lo,hi = previous[1][0][1],previous[1][1][0]
        if gap[1] and abs(float(gap[1])-(hi-lo))>1e-9:
            _stop("間の長さと前後の表示区間が一致しません。")
        parts[i] = f"{lo}秒から{hi}秒"+parts[i][gap.end():]
    return "".join(parts)


def _stop(message):
    raise Hold("needs_choice",message)


def _span(match,seconds):
    if match["half"]:
        mid = seconds/2
        if match["span"] and float(match["span"])!=mid:
            _stop("指定された長さが映像の半分と一致しません。")
        lo,hi = (0,mid) if match["half"]=="前半" else (mid,seconds)
    elif match["edge"]:
        length = float(match["length"])
        lo,hi = (0,length) if match["edge"] in ("最初","冒頭","初め") else (round(seconds-length,10),seconds)
    elif match["point"]:
        point = float(match["point"])
        lo,hi = (0,point) if match["side"]=="まで" else (point,seconds)
    else:
        lo,hi = float(match["start"]),float(match["end"])
    if not 0<=lo<hi<=seconds:
        _stop(f"表示区間は映像の0〜{seconds:g}秒の中で、開始より後に終了を指定してください。")
    return [lo,hi]


def periods(row):
    """照合・変更中は、区間数にかかわらず [開始,終了] の配列で扱う。"""
    return [row["interval"]] if "interval" in row else row.get("intervals",[])


def fields(spans):
    return dict(interval=spans[0]) if len(spans)==1 else dict(intervals=spans)


def validated(spans,seconds):
    from .scene_effects import display_spans
    try:
        display_spans(fields(spans),seconds)
    except ValueError as exc:
        _stop(str(exc))
    return spans


def _read(piece,seconds,*,whole):
    piece = re.sub(r"(?:もらえる|もらえますか|くれますか|ほしい)$","",piece)
    matches = list(_TIME.finditer(piece))
    if not matches or "@" in piece or _NEGATIVE.search(piece):
        return None
    for m in matches:
        if m.start() and piece[m.start()-1] in "-−.0123456789":
            return None
    for a,b in zip(matches,matches[1:]):
        if not re.fullmatch(r"(?:の?間)?(?:と|や|および|及び|・|それと|そして|さらに|とあと|ともう一度)",piece[a.end():b.start()]):
            return None
    tail = piece[matches[-1].end():]
    if count := re.match(r"(?:の)?(?:計)?(\d+)(?:区間|回|つの区間|か所|箇所)",tail):
        if int(count[1])!=len(matches):
            _stop("指定された区間数と並んでいる時刻の数が一致しません。")
        tail = tail[count.end():]
    masked = piece[:matches[0].start()]+"@"+tail
    for order in _ORDERS:
        found = order.fullmatch(masked) if whole else order.search(masked)
        if found:
            name = found["name"]
            fx = "snow" if name=="降雪" else intent.FX[name]
            spans = validated([_span(m,seconds) for m in matches],seconds)
            return fx,spans,masked
    return None


def change(piece,step):
    """追加指示は節全体を照合する。区間ごとの倍率変更は扱わない。"""
    if step and (answer := _read(piece,step["seconds"],whole=True)):
        name,spans,_ = answer
        return ("vfx",name),("interval",spans,None)
    return None


def check(text,step):
    """初回の撮影依頼用。指定外の時間制限や区間の取り違えを防ぎ、尺の照合用の文を返す。"""
    opts = step["options"]
    rows = opts.get("layers",[opts])
    actual = {row["vfx"]:periods(row) for row in rows if periods(row)}
    expected = {}
    masked = []
    for part in re.split(r"[、。,!]",join(text,step)):
        answer = _read(part,step["seconds"],whole=False)
        if answer:
            key,spans,part = answer
            if len(re.findall(_FX,part))!=1:
                _stop("表示区間を効果ごとに分けて指定してください。")
            expected[key] = validated(expected.get(key,[])+spans,step["seconds"])
        elif re.search(_FX,part) and (_TIME.search(part) or _MARKER.search(part)):
            _stop("効果の表示区間を特定できません。効果と開始・終了を同じ節で指定してください。")
        masked.append(part)
    if expected:
        for part in masked:
            if _TIME.search(part):
                _stop("効果と対応しない時間指定があります。")
            for name in re.findall(_FX,part):
                key = "snow" if name=="降雪" else intent.FX[name]
                if key in expected and (_NEGATIVE.search(part) or re.search(
                        r"維持|そのまま|変えない|変えず|全編|ずっと|常に|終始|全体で",part)):
                    _stop("時間指定と同じ粒子の維持・削除・全編表示は同時に指定できません。")
    if expected!=actual:
        raise Hold("mismatch","粒子と表示区間の組を秒単位で照合してください。指定 "+str(expected))
    return "、".join(masked)
