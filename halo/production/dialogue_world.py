"""自然環境の別版。AIが選んだ操作の対象・順序・座標・寸法を原文に戻して検査する。"""
import re

from .compound import Hold
from .dialogue_guard import _simple, _require
from .dialogue_update import _same
from .language import _number


_SPECIES = {"木":"tree","樹木":"tree","木々":"tree","低木":"bush","草":"grass","岩":"rock"}
_NUMBER = r"[+-]?\d+(?:\.\d+)?"
_POINT = re.compile(rf"[\[(](?:[xX][=:]?)?({_NUMBER})m?[,、](?:[yY][=:]?)?({_NUMBER})m?[\])]")
_METRES = re.compile(rf"({_NUMBER})(cm|mm|m)")
_KANJI_COUNT = re.compile(r"([〇零一二三四五六七八九十百千]+)(?:[点.・]([〇零一二三四五六七八九]+))?(?=個|本|株|つ)")
_COUNT = re.compile(r"(?<![+.\d\-])(\d+)(個|本|株|つ)")
_COUNT_NOTE = re.compile(r"(?:個数|本数|株数|数)(?:は|を|が)?(?:必ず)?(?:ぴったり|ちょうど|正確に|丁度)?"
                         r"(\d+(?:個|本|株|つ))(?:だけ)?(?:にして|でお願い|で|に)?(?:ね|ください)?")
# 一度座標を外してから区切る。座標中のコンマや負符号は消さない。
_SPLIT = re.compile(r"[。!;]|(?:それから|続いて|その後に?|次に|さらに|そのあとに?|そして)|"
                    r"((?:して|させて|置いて|敷いて|引いて|加えて|作って|植えて|建てて|降らせて|進めて|にして)(?:から)?)(?=[、,]|[(@春夏秋冬])|"
                    r"(し|置き|敷き|引き|作り|植え|建て|散らし|降らせ|進め)(?=[、,])")
_FORBID = re.compile(r"取り消|不要|以外|じゃな|ではな|なし|無し|ないで|やめ|せず|しない|禁止(?!区域)|"
                     r"もし|場合|なら|たら|どちら|あるいは|または|代わり|だけど|上書き|元に戻|消さな|除い|伐採|残し|残す|残せ|撤去|抜いて|消す|刈|維持|そのまま|触ら|取り除|減ら|動か|移し|ない|やめ")


def _hold(message):
    raise Hold("needs_choice",message)


def _metres(m):
    return round(float(m[1])*{"m":1,"cm":.01,"mm":.001}[m[2]],10)


def _pieces(s):
    points = []
    def mark(m):
        points.append([float(m[1]),float(m[2])])
        return "@"
    if "@" in s or _FORBID.search(s):
        _hold("自然環境の変更、維持、取り消しの条件を確認してください。")
    s = _POINT.sub(mark,s)
    # 「木を2本、右の(…)に岩を3個置く」のような共通の述語を、数量・中心・半径が
    # どちらにも明記された列挙だけに補う。道の経由点や寸法の区切りでは分けない。
    if s.count("@")>1 and re.search(r"(?:置い|置く|配置し|並べ|散布し)",s):
        s = re.sub(r"((?:木々?|樹木|低木|岩|草)を?\d+(?:本|株|個|つ))[、,](?=(?:左|右)?の?@[^@。]*?半径)",r"\1置いて、",s)
    # 「植えて」など、操作の方向を示す動詞は直前の節に含める。
    start = 0
    for match in _SPLIT.finditer(s+"。"):
        stop = match.end() if match.lastindex else match.start()
        part = s[start:stop].strip("、,")
        start = match.end()
        if not part:
            continue
        n = part.count("@")
        yield part,points[:n]
        del points[:n]


def _evidence(s,points):
    from ..world_studio.model import parse
    distances = list(_METRES.finditer(s))
    dims = {}
    for m in distances:
        before = s[:m.start()]
        key = ("radius" if re.search(r"半径(?:を|は|が|の|約)?$",before)
               else "width" if re.search(r"(?:道幅|川幅|幅)(?:を|は|が|の)?$",before)
               else "width" if re.match("幅|の幅",s[m.end():]) else "value")
        if key in dims:
            _hold("同じ寸法が繰り返されています。各操作の寸法を分けてください。")
        dims[key] = _metres(m)
    rest = _METRES.sub("",s).replace("雪景色","雪")
    counts = _COUNT.findall(rest)
    if counts:
        if len(counts)!=1 or re.search("大体|だいたい|およそ|約|程度|ほど|くらい|ぐらい|以上|以下|ずつ|前後|未満|最低|最大|少なくとも|合計|全部で|合わせて",rest):
            _hold("新しく配置する個数を、操作ごとに正の整数で指定してください。")
        rest = _COUNT.sub("",rest)
        rest = re.sub(r"(?:本数|個数|株数)[はをが]?", "", rest)
    seasons = re.findall("[春夏秋冬]",rest)
    weather = re.findall("雪|晴れ|雨",rest)
    species = re.findall("樹木|低木|木々|木|草|岩",rest)
    if counts and not species:
        _hold("個数を指定できるのは木・草・低木・岩の散布です。")
    ways = re.findall("道路|道|川",re.sub("道幅|川幅","",rest))
    house = re.findall("家|建物|小屋",rest)
    lifting = re.search("盛り上|持ち上|盛って|高く|隆起|上げ|掘り下|下げ|低く",rest)
    days = re.findall(r"(\d+)日",rest)
    if re.search(r"\d",re.sub(r"\d+日","",rest)):
        _hold("座標・距離・経過日数以外の数値を照合できません。")
    if (len(species)+len(ways)+len(house)+bool(seasons or weather)+bool(lifting)+len(days)!=1
            or re.search("橋|湖|池|花|動物|犬|猫|人物|キャラ|リダ|カメラ|動画|映像|音楽|効果音|照明|色|種類|密度|本数|間隔|看板|建て替|フェンス|全消去|削除|取り除|消して|撤去",rest)):
        _hold("編集する対象を操作ごとに確認してください。未対応の操作を含む場合は一括で保留します。")
    if seasons or weather:
        if len(seasons)!=1 or len(weather)!=1 or dims or points:
            _hold("季節と天候を一組にして指定してください。")
        return parse(seasons[0]+"の"+weather[0])
    if days:
        if dims or points or not re.search("進め|経過|成長",rest):
            _hold("植物を成長させる日数を確認してください。")
        return dict(op="grow",days=int(days[0]))
    if ways:
        if len(points)<2 or not set(dims)<={"width"} or "まで" in s and "から" not in s:
            _hold("道や川は始点から終点の順で座標を指定してください。")
        item = dict(op="river" if ways[0]=="川" else "road",points=points,**dims)
        if "石畳" in s:
            item["kind"] = "stone"
        return item
    if len(points)!=1:
        _hold("編集の中心となる座標を一組ずつ指定してください。")
    if house and not dims:
        return dict(op="building",origin=points[0])
    if species and set(dims)=={"radius"}:
        if not re.search("散布|散ら|植え|植栽|生や|置い|置き|配置|ばらま|まいて|敷き|敷い|増や|追加|加え|並べ|生い茂",rest):
            _hold("この範囲に追加で散布する指定か確認してください。")
        if counts:
            n, unit = counts[0]
            if int(n)<1 or (unit in ("本","株") and species[0]=="岩"):
                _hold("散布する種類と個数の単位を確認してください。")
            dims["count"] = int(n)
        return dict(op="scatter",points=points,kind=_SPECIES[species[0]],**dims)
    if lifting and set(dims)=={"radius","value"}:
        if re.search("掘り下|下げ|低く",s):
            dims["value"] = -abs(dims["value"])
        elif dims["value"]<0:
            _hold("地面を上げる量と符号が一致しません。")
        return dict(op="terrain",points=points,mode="lift",**dims)
    _hold("変更する対象と寸法を確認してください。散布には中心と半径が必要です。")


def check(text,request):
    """操作を勝手に補わない。比較用の値だけを生成し、実行にはAIが選んだ引数を使う。"""
    source = _simple(text).replace("−","-").replace("メーター","m")
    parts = []
    for clause,points in _pieces(_KANJI_COUNT.sub(_number,source)):
        note = _COUNT_NOTE.fullmatch(clause)
        if note and parts and not points:
            # 直前の操作に後置された数量だけを付ける。矛盾・別の条件は _evidence で保留する。
            previous,centers = parts[-1]
            parts[-1] = previous+"、"+note[1],centers
        else:
            parts.append((clause,points))
    edits = request["options"]["edits"]
    _require(len(parts)==len(edits),"自然環境の編集件数または操作の区切り")
    for i,((clause,points),actual) in enumerate(zip(parts,edits,strict=True)):
        expected = _evidence(clause,points)
        if actual.get("op")=="terrain" and "mode" not in actual:
            expected.pop("mode",None)
        _require(_same(expected,actual),f"操作{i+1}の種類・対象・座標・寸法・設定。指定 {expected}")
