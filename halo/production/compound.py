"""複合依頼を項目ごとに読み、登録済みの操作に組み立てる。未知の節は残さず保留する。"""
from decimal import Decimal
from pathlib import Path
import json
import re

from . import actor_intent, direct, intent, language, performance
from ..core.coords import mm_to_m


_AXES = {"幅":"width","横幅":"width","奥行":"depth","奥行き":"depth","高さ":"height"}
_DIRECTIONS = {"上":("z",1),"下":("z",-1),"前":("x",1),"手前":("x",1),
               "後ろ":("x",-1),"奥":("x",-1),"左":("y",1),"右":("y",-1)}
_EDGES = {"底面":("height","min"),"底":("height","min"),"下端":("height","min"),
          "天面":("height","max"),"上端":("height","max"),"上面":("height","max"),
          "左端":("width","max"),"右端":("width","min"),
          "前端":("depth","max"),"後端":("depth","min")}
_PUNCT = "、。,;；"
_JOIN = re.compile(r"(?:そして|それから|その後に?|続いて|あわせて|同時に|次に|さらに|最後に|まず)[、。,]*")
_NUMBER = r"\d+(?:\.\d+)?"
_SIZE = rf"(?P<n>{_NUMBER})(?P<unit>mm|ミリ|cm|センチ|m)"
_AXIS = r"横?幅|奥行き?|高さ"
_HOLD = r"(?:そのまま(?:で(?:いいよ?|OK)?|にして|に)?|変えず|維持(?:したまま|して|しつつ|し)?|固定(?:したまま|して|しつつ|し)?|動かさずに?|動かさないで?|保ったまま|保って|変えないで?|変更しないで?)"
_CHANGE = r"(?:に(?:変更して|変更する|変更|調整して|調整する|して|する|変えて|し)?|とする)?"
_SHIFT = r"(?:移動(?:させて|する|して|し)?|ずらして|ずらす|ずらし|動かして|動かす|動かし|移して|移す|移し|寄せて|寄せる)"
_DIR = "|".join(_DIRECTIONS)
_NAME = re.compile(r"「([^「」\r\n]+)」")
_RESIZE = re.compile(rf"(?:(?P<axis>{_AXIS})[をは]?)?(?:今より|現状より)?{_SIZE}(?:だけ)?"
                     r"(?P<action>高く|低く|広く|狭く|増やして|減らして|伸ばして|縮めて)(?:して|する|し)?")
_SET = re.compile(rf"(?P<axis>{_AXIS})[をは]?{_SIZE}(?:に(?P<way>広げて|縮めて|狭めて|伸ばして)|{_CHANGE})")
_MOVE = re.compile(rf"(?P<dir>{_DIR})(?:方向)?[へに]{_SIZE}(?:だけ)?{_SHIFT}?")
_BACK = re.compile(rf"{_SIZE}(?:だけ)?(?P<dir>{_DIR})(?:方向)?[へに]?{_SHIFT}?")
_UP = re.compile(rf"{_SIZE}(?:だけ)?(?P<up>上げて|下げて|上げる|下げる|上げ|下げ)")
_EDGE = re.compile(r"("+"|".join(_EDGES)+rf")(?:の(?:高さ|位置))?[はをも]?(?:{_HOLD}|基準に(?:して)?)")
_ITEM = rf"(?:{_AXIS}|色|材質|位置|中心|直径|形状?|大きさ|サイズ|寸法)"
_LOCK = re.compile(rf"({_ITEM}(?:(?:と|や|・|も){_ITEM})*)[はをも]?{_HOLD}")
_COMMON = re.compile(r"(?:(?:どちら|いずれ|両方と?|二つ|2つ)も|全(?:て|部)の部品(?:は|で)?|共通で)(.+)")
_LEAD = re.compile(r"(?:(?P<label>[ァ-ヴーa-zA-Z0-9_]+)の)?(?P<scope>位置|寸法|サイズ|高さ)を"
                   r"(?:直したい|変えたい|調整したい|変更したい)(?:ので|です)[、。,]*")
_LABELS = {"マグ":"mug","マグカップ":"mug","カップ":"mug","スツール":"stool","ボトル":"bottle","水筒":"bottle"}


class Hold(ValueError):
    def __init__(self,code,reason):
        super().__init__(reason)
        self.code = code


def check_request(text):
    """複合指定が明示的に保留されているときは、解ける節だけで進めない。"""
    # 取消・保留・相談は特定の道具に依存しない。途中の「案を取り消して、…」
    # は寸法の訂正にも使うので、ここでは依頼全体の末尾を確認する。
    end = text.rstrip("。、.,！!？? \t\r\n")
    # 末尾の撤回や回答待ちは、対象の読み取りや左右を尋ねる処理より優先する。
    end = re.sub(r"\s+","",end)
    if re.search(r"(?:取り?消し|キャンセル|中止)(?:で|にして|です|します)?"
                 r"(?:ね|ください|お願いします)?(?:[、。,]*(?:何も|どちらも|両方とも|全部)?"
                 r"(?:実行|制作|作業|変更)しないで(?:ね|ください)?)?$",end):
        raise Hold("cancelled","取り消された依頼です。どの工程も開始しません。")
    if re.search(r"(?:合図|承認|返事|連絡|確認)(?:が(?:来る|ある|出る)|する|を(?:出す|する))まで"
                 r"(?:待って|(?:何も)?(?:実行|変更|制作)しないで|(?:今の[^。、,]{0,12})?(?:その|の)ままにし(?:てお|と)いて)"
                 r"(?:ね|ください)?$",end):
        raise Hold("deferred","再開の合図があるまで全工程を保留します。")
    if re.search(r"カメラ[^。、,]{0,22}固定し(?:つつ|ながら|たまま)[、,]?[^。、,]{0,20}"
                 r"(?<!を)(?:前進|移動|追従)(?:させて|させる|する|して)",end):
        raise Hold("conflict","同じカメラを固定したまま移動できません。固定撮影か追従撮影を選んでください。")
    if re.search(r"(?:やっぱり|やはり)(?:やめて|取り消して)[、,](?:今の[^、,。]{1,18}のまま|そのまま)にして(?:おいて)?$",end):
        raise Hold("cancelled","取り消された依頼です。元の状態を保持します。")
    if re.search(r"(?:まだ|今は)?(?:動かさず|変更せず|作らず)に?(?:教えて|聞かせて)(?:くれる|ください|もらえる|もらえますか)?$",end):
        raise Hold("advice_only","変更前の相談です。制作を開始しません。")
    if re.search(r"(?:やめてお(?:く|きます)|取り消します|取り消して|キャンセル)(?:ね|ください)?$",end):
        raise Hold("cancelled","取り消された依頼です。制作を開始しません。")
    if re.search(r"(?:保留(?:にして(?:おいて)?|で)?|(?:確認|返事|承認)が(?:来る|出る)まで待って)(?:ね|ください)?$",end):
        raise Hold("deferred","指示が保留されています。再開の指示を待ちます。")
    if re.search(r"(?:意見|見解|助言|相談|アドバイス|説明)だけ(?:を?(?:聞かせて|教えて|お願い(?:します)?|して))?(?:ね|ください)?$",end):
        raise Hold("advice_only","相談のみのため変更しません。実際に変更するときは対象と変更内容を指定してください。")
    if re.search(r"(?:先ほど|さっき|直前|前回).*(?:変えた|変更した|編集した|調整した).*(?:元に戻して|元に戻す|元通りにして)(?:ね|ください)?$",end):
        raise Hold("needs_history","変更前の状態を特定できません。戻したい版の制作記録または変更前の原本を指定してください。")
    if re.search(r"片手(?:を振|をふ|で(?:挨拶|手振り|手を振|手をふ))",text) and not re.search("[左右]手",text):
        raise Hold("needs_choice","手を振る側が未指定です。右手・左手を選んでください。色も変更する場合は色コードを指定できます。")
    if not re.search(r"[「」#＃]|コマ|フレーム|ピーク|[左右]手|会釈|お辞儀|おじぎ",text):
        return
    if re.search(r"(?:実行|作業|反映|制作|一切変更|どちらも変更|(?:^|[、。,;；])変更)[はを]?(?:しない|しちゃだめ|禁止|中止|しなくて|保留)|キャンセル|まだ作らない|まだやらない|全部待って|実行は待って",text):
        raise Hold("cancelled","実行しない指定があるため、どの工程も開始しません。")
    if re.search(r"迷っ|未定|決めていない|決めるまで|にするかも|(?:先に|前に)(?:確認|聞いて|質問)|(?:要|事前)確認",text):
        raise Hold("needs_choice","候補が未確定です。対象ごとの変更内容を確認してから計画してください。")
    if ("#" in text or "＃" in text) and re.search(
            r"(?:虹彩|瞳|(?<!コマ)(?<!フレーム)目)(?:の色)?[はをも]?(?:今のまま|固定|維持|そのまま|変えない|変更しない)",text):
        raise Hold("conflict","瞳の色に変更と維持の両方が指定されています。")


def _put(table,key,value):
    if key in table:
        raise Hold("conflict","同じ項目に複数の指示があります "+key)
    table[key] = value


def _mm(m):
    return float(m["n"])*intent.UNITS[intent.ALIAS.get(m["unit"],m["unit"])]


def _move(text):
    start = re.match(r"(?:今の位置から|現在の位置から|今より|あと|さらに)?",text).end()
    return _MOVE.match(text,start) or _UP.match(text,start) or _BACK.match(text,start)


def _part(name,text,common,source):
    text = re.sub(r"^(?:だけ|のみ)?[をはのも]?","",text)
    text = text.lstrip(_PUNCT)
    text = re.sub(r"(?<=(?:手前|前方)に)出して|(?<=前へ)出して","移して",text)
    # 相対移動だけに許す前置き。絶対寸法の「あと5mm」は目標値に変換しない。
    text = re.sub(r"真([上下左右前後])(?=[にへ]\d)",r"\1",text)
    text = re.sub(r"(上[にへ]\d+(?:\.\d+)?(?:mm|ミリ|cm|センチ|m))浮かせて",r"\1動かして",text)
    options = {"part":name}
    fixed = {}
    pivot = {}
    locked = []
    if common:
        text += "、"+common
    while text:
        if m := _EDGE.match(text):
            key,point = _EDGES[m[1]]
            _put(pivot,key,point)
            if "基準" not in m[0]:
                fixed[key] = point
        elif m := _LOCK.match(text):
            for item in re.split("と|や|・|も",m[1]):
                if item in ("形","形状","大きさ","サイズ","寸法"):
                    locked.extend(intent.AXES)
                elif item=="直径":
                    locked.extend(["width","depth"])
                elif item in _AXES:
                    locked.append(_AXES[item])
                elif item in ("位置","中心"):
                    locked.append("position")
                elif item in ("色","材質"):
                    locked.append("material")
                else:
                    raise ValueError("固定する項目を確認してください")
        elif m := _RESIZE.match(text):
            axis = _AXES.get(m["axis"])
            verb = m["action"]
            if verb in ("高く","低く"):
                if axis and axis!="height":
                    raise ValueError("高さを変える対象を確認してください")
                axis = "height"
            if not axis:
                raise ValueError("増減する寸法を指定してください "+name)
            sign = -1 if verb in ("低く","狭く","減らして","縮めて") else 1
            _put(options.setdefault("delta_mm",{}),axis,sign*_mm(m))
        elif m := _SET.match(text):
            key = _AXES[m["axis"]]
            if m["way"]:
                if not source:
                    raise ValueError("拡大・縮小の向きを確認するため原本を指定してください")
                sizes = {p["part"]:p["size_mm"] for p in direct.inspect_source(source,"model.edit")["parts"]}
                if name not in sizes or (_mm(m)>sizes[name][key])!=(m["way"] in ("広げて","伸ばして")):
                    raise Hold("conflict","部品名または指定寸法と拡大・縮小の向きが一致しません "+name)
            _put(options.setdefault("target_mm",{}),key,_mm(m))
        elif m := _move(text):
            direction = (m["up"][0] if "up" in m.groupdict() else m["dir"])
            key,sign = _DIRECTIONS[direction]
            _put(options.setdefault("offset_mm",{}),key,sign*_mm(m))
        else:
            raise ValueError(f"部品「{name}」の指定を解釈できません　{text[:60]}")
        text = text[m.end():].lstrip(_PUNCT)
        if join := _JOIN.match(text):
            text = text[join.end():]
    if locked:
        options["lock"] = list(dict.fromkeys(locked))
    for axis,side in pivot.items():
        if axis in fixed and "xyz"[intent.AXES.index(axis)] in options.get("offset_mm",{}):
            raise Hold("conflict","固定した端を同じ方向に移動できません "+name)
        if axis in options.get("target_mm",{}) or axis in options.get("delta_mm",{}):
            options.setdefault("anchor",{})[axis] = side
        elif axis not in options.get("lock",[]):
            options.setdefault("lock",[]).append(axis)
    return options


def _named_parts(text,source):
    """かぎ括弧がないときだけ、原本で一意に決まる通称も受け取る。"""
    if source is None:
        return None
    path = Path(source)
    if path.suffix.lower()!=".json" or path.name=="project.json" or not path.is_file():
        return None
    from . import _unique
    data = json.loads(path.read_bytes(),object_pairs_hook=_unique)
    if not isinstance(data,dict) or not isinstance(data.get("parts"),list) or len(data["parts"])<2:
        return None
    names = {p.get("name") for p in data["parts"] if isinstance(p,dict) and isinstance(p.get("name"),str)}
    if not names or "" in names:
        return None
    labels = {label for label,stem in _LABELS.items() if stem==path.stem.casefold()}
    body = {"本体","胴",*labels}
    handles = {"取っ手","取手","持ち手"}
    lookup = {name:{name} for name in names}
    for forms,candidates in (({"本体",*(label+"本体" for label in labels)},body & names),
                             (handles,handles & names)):
        if candidates:
            for form in forms:
                lookup.setdefault(form,candidates)
    # 最長名を優先し、語中や別の名前の一部を取らない。
    pattern = "|".join(map(re.escape,sorted(lookup,key=lambda n:(-len(n),n))))
    word = re.compile(rf"(^|[、。,；;\sと・])({pattern})(?=だけ|のみ|[のはをもと・、,])")
    if not word.match(text):
        return None
    def quote(m):
        if len(lookup[m[2]])!=1:
            raise Hold("needs_choice","部品を一意に決められません。原本の部品名を指定してください "+m[2])
        name, = lookup[m[2]]
        return m[1]+"「"+name+"」"
    return word.sub(quote,text)


_SIZE_SEARCH = re.compile(_SIZE)
_SAME = re.compile(r"同じ(?:分だけ|だけ|量だけ|距離だけ|量|距離)")
_PAIR = r"(?:両方と?も|どちらも|2つとも|二つとも)"
_GROUP = re.compile(rf"^[をはのも]?(?:({_PAIR})|それぞれ|まとめて|一緒に|同時に)?[、,]?")


def _edits(clauses,common,aligned,source):
    """列挙した名前に同じ変更を配り、量の参照は直前の単独の増減・移動に限る。"""
    edits = []
    start = 0
    for i,(_,clause) in enumerate(clauses):
        if clause in ("と","および","及び","・"):
            continue
        if start!=i:
            if any(start-1<=j<=i for j in aligned):
                raise Hold("needs_choice","位置を合わせる相手を部品ごとに指定してください")
            marker = _GROUP.match(clause)
            if marker[1] and i-start!=1:
                raise Hold("needs_choice","両方の指定と対象の部品数が一致しません")
            clause = clause[marker.end():]
        if _SAME.search(clause):
            last = edits[-1] if edits else {}
            amounts = [v for field in ("delta_mm","offset_mm") for v in last.get(field,{}).values()]
            if len(amounts)!=1 or "target_mm" in last or _SIZE_SEARCH.search(clause) or len(_SAME.findall(clause))!=1:
                raise Hold("needs_choice","同じ量の参照先を確定できません。移動量または寸法の増減を指定してください")
            # 正負は参照先から借りず、今回の動詞と方向で決める。
            clause = _SAME.sub(format(Decimal(str(abs(amounts[0]))),"f")+"mm",clause)
        for name,_ in clauses[start:i+1]:
            edits.append(_part(name,clause,common,source))
        start = i+1
    if start!=len(clauses):
        raise Hold("needs_choice","列挙した部品の変更内容がありません")
    return edits


_DISTRIBUTE = re.compile(r"(?P<names>「[^「」]+」(?:[と・、,]?「[^「」]+」)+)を"
                         r"(?P<dir>左右|前後|上下)に(?:振り分け|分け|広げ)(?:たい(?:です)?|て)[。,、]")
_KEEP_PART = re.compile(r"「?([^「」、。,;；]+?)」?[はをも](?:いじらない|変えない|変更しない|触らない|動かさずに?|変えずに?|そのまま)(?:で|にして)?(?:ください)?ね?")
_KEEP_REST = re.compile(rf"[、。,;；](?:ほか|他|それ以外)(?:の部品|のパーツ)?[はをも](?:全部|すべて|全て)?{_HOLD}ね?$")


def _scope(text,source):
    """先に列挙した変更対象と、後で個別に指定する部品名を照合する。"""
    if source is None:
        return text,None,set()
    for label,stem in _LABELS.items():
        if stem!=Path(source).stem.casefold():
            continue
        if re.match(re.escape(label)+r"(?:には?|は)触らずに?[、。,；;]",text):
            raise Hold("target_mismatch","指定した原本は変更禁止です。編集したい対象の設計ファイルを指定してください。")
        if text.startswith(label+"の"):
            rest = text[len(label)+1:]
            if rest.startswith("「") or _named_parts(rest,source):
                text = rest
            break
    group = _DISTRIBUTE.match(text)
    if group:
        text = text[group.end():].strip()
    if not (group or re.search("いじらない|触らない|変えない|変更しない|動かさず|変えず|そのまま",text)):
        return text,None,set()
    # 保護する部品も編集時と同じ名前で照合し、色・寸法の固定とは区別する。
    keep = set()
    clauses = re.split(r"([、。,;；]+)",text)
    names = None
    for i in range(0,len(clauses),2):
        clause = clauses[i].strip()
        if not _KEEP_PART.fullmatch(clause):
            continue
        named = clause if "「" in clause else _named_parts(clause,source)
        if not named or not (m := _KEEP_PART.fullmatch(named)):
            continue
        if names is None:
            names = {p["part"] for p in direct.inspect_source(source,"model.edit")["parts"]}
        if m[1] not in names or clauses[i].count("「")!=clauses[i].count("」"):
            raise ValueError("保護する部品名を確認してください "+m[1])
        keep.add(m[1])
        clauses[i] = ""
    return "".join(clauses).strip(_PUNCT),group,keep


def _check_scope(edits,group,keep):
    names = {e["part"] for e in edits}
    if names & keep:
        raise Hold("conflict","変更する部品と保護する部品が重なります")
    if group:
        declared = _NAME.findall(group["names"])
        if len(declared)!=len(names) or names!=set(declared):
            raise Hold("needs_choice","先に指定した部品と個々の変更対象が異なります")
        axis = _DIRECTIONS[group["dir"][0]][0]
        offsets = [e.get("offset_mm",{}).get(axis,0) for e in edits]
        if not all(offsets) or min(offsets)>=0 or max(offsets)<=0:
            raise Hold("conflict","振り分ける方向と個々の指定を確認してください")


def parts(text,source=None):
    text = text.strip()
    # 箱の通常の寸法変更は中心固定。片端を保つ指定は原本の部品を照合して部品編集へ。
    if source and re.match(r"^(?:この)?箱の(?:底|天面|上面|[上下前後左右]端)",text):
        inspected = direct.inspect_source(source,"box.edit")
        if len(inspected["parts"])!=1 or inspected["parts"][0]["part"]!="箱":
            raise Hold("target_mismatch","端を固定する箱の設計を確認してください。")
        text = re.sub(r"^(?:この)?箱の","「箱」の",text)
    # 作品名と原本が一致する場合だけ、先頭の材質保護を編集する全部品に適用する。
    material = re.match(r"([ァ-ヴー]+)の(?:色|材質)[はをも]"+_HOLD+r"[、。,;；]+",text)
    if material and source and _LABELS.get(material[1])==Path(source).stem.casefold():
        text = text[material.end():]
    else:
        material = None
    text,group,keep = _scope(text,source)
    if "「" not in text and "」" not in text:
        text = _named_parts(text,source)
        if text is None:
            if group or keep:
                raise Hold("needs_choice","変更する部品と量を指定してください")
            return None
    names = list(_NAME.finditer(text))
    intro = text[:names[0].start()].strip() if names else ""
    lead = _LEAD.fullmatch(intro)
    if lead and lead["label"]:
        label = lead["label"]
        if source is None or Path(source).stem.casefold() not in (label.casefold(),_LABELS.get(label)):
            raise ValueError("前置きの小物名と対象の設計ファイルを照合できません")
    if source and intro.endswith("の") and _LABELS.get(intro[:-1])==Path(source).stem.casefold():
        intro = ""
    if not names or not lead and not re.fullmatch(r"(?:(?:小物|部品|パーツ)の?|まず[、,]?)?",intro):
        raise ValueError("対象の部品名を「」で囲み、部品ごとに寸法や移動量を指定してください")
    clauses = []
    common = ""
    aligned = []
    keep_rest = False
    for i,match in enumerate(names):
        end = names[i+1].start() if i+1<len(names) else len(text)
        clause = language.normalize(text[match.end():end]).strip(_PUNCT)
        # 編集対象の列挙後だけ受け付ける。保持指定の後に別の編集が続いた場合は保留する。
        if i+1==len(names) and (rest := _KEEP_REST.search(clause)):
            keep_rest = True
            clause = clause[:rest.start()].rstrip(_PUNCT)
        # 「底の位置と幅・奥行きはそのまま」を、端と寸法の独立した保持条件にする。
        clause = re.sub(rf"((?:{'|'.join(_EDGES)})(?:の(?:位置|高さ))?)と(?:今の)?"
                        rf"((?:{_AXIS})(?:(?:と|・|や)(?:{_AXIS}))*[はをも]?{_HOLD})",
                        r"\1は固定、\2",clause)
        clause = re.sub(rf"({_AXIS})(?:だけ|のみ)(?=[をは]?\d)",r"\1",clause) if len(names)==1 and len(_SIZE_SEARCH.findall(clause))==1 else clause
        if len(names)>1 and re.match("だけ|のみ",clause):
            raise ValueError("一つの部品だけを変更する指定と複数部品の編集が混在しています")
        if i+1<len(names):
            if linked := re.search(r"(?:それ|これ|その変更)に合わせて$",clause):
                aligned.append(i)
                clause = clause[:linked.start()].rstrip(_PUNCT)
            clause = re.sub(r"(?:してから|した後に?|したあとに?|それから|その後に?|続けて|続いて|そして|次に|さらに|あわせて|同時に|最後に)$","",clause).rstrip(_PUNCT)
        elif len(names)>1:
            last = re.split("[、。,;；]",clause)
            if len(last)>1 and (shared := _COMMON.fullmatch(last[-1])):
                if re.match(_PAIR,last[-1]) and len(names)!=2:
                    raise Hold("needs_choice","両方の固定条件と部品数が一致しません")
                common = shared[1]
                if not (_LOCK.fullmatch(common) or _EDGE.fullmatch(common)):
                    raise ValueError("共通の固定条件を確認してください")
                clause = "、".join(last[:-1])
        clauses.append((match[1],clause))
    edits = _edits(clauses,common,aligned,source)
    _check_scope(edits,group,keep)
    if material:
        for edit in edits:
            locks = edit.setdefault("lock",[])
            if "material" not in locks:
                locks.append("material")
    if keep_rest:
        # 他部品は model.edit の preserved_parts。対象部品も指定外の寸法と材質を固定する。
        for edit in edits:
            resized = {*edit.get("target_mm",{}),*edit.get("delta_mm",{})}
            locks = edit.setdefault("lock",[])
            locks.extend(k for k in (*intent.AXES,"material") if k not in resized and k not in locks)
    for previous in aligned:
        edits[previous+1]["align_with"] = edits[previous]["part"]
    if lead:
        axes = {k for e in edits for field in ("target_mm","delta_mm") for k in e.get(field,{})}
        shifted = any("offset_mm" in e for e in edits)
        scope = lead["scope"]
        if (scope=="位置" and (axes or not shifted)) or (scope!="位置" and not axes) or (scope=="高さ" and axes!={"height"}):
            raise ValueError("前置きと個別の編集対象が一致しません")
    options = edits[0] if len(edits)==1 else dict(edits=edits)
    return direct.choice(dict(operation="model.edit",options=options))


# 現在の作品の主役を対象にする。「リダ」の明記があれば計画時と再開時に照合する。
_DESIGN_SCOPE = {"顔立ち":"face","体型":"body","髪型":"hair","衣装":"outfit"}
_DESIGN_LEAD = re.compile(r"(顔立ち|体型|髪型|衣装)[をは](?:調整|変更|編集|修正)したい(?:です)?")
_PERSON = re.compile(r"(?:リダ(?:モデル)?|lida)(?:さん)?(?:には|[のにがをは])",re.I)
_COLOR = re.compile(rf"(?:虹彩|瞳|目)(?:の色)?(?:だけ|のみ)?[をはも]?(#[0-9a-fA-F]{{6}})(?:で|{_CHANGE})")
_BODY = "|".join((*actor_intent.BODY,*actor_intent.FACE))
_SCALE = re.compile(rf"({_BODY})[をは]?(?:今の|現在の|元の)?({_NUMBER})倍{_CHANGE}")
_HEIGHT = re.compile(rf"身長[をは]?{_SIZE}{_CHANGE}")
_HAIR = re.compile(r"(?:髪型|髪形|髪)[をは]?("+"|".join(actor_intent.HAIR)+")"+_CHANGE)
_OUTFIT = re.compile(r"(?:衣装|服装|服)[をは]?("+"|".join(actor_intent.DRESS)+")"+_CHANGE)
_DURATION = re.compile(rf"(?:(?:全体|長さ|尺|動作|挨拶|演技)(?:の長さ)?[をはで]?)?({_NUMBER})秒間?(?:かけて|で|にして|に)?")
_FPS = re.compile(r"(?:フレームレート[はを]?)?(\d+)fps(?:で|の)?",re.I)
_FRAME = r"(?:コマ|フレーム)(?:目)?"
_BOW_PEAK = re.compile(rf"(?:(?:いちばん|一番|最も)(?:深く)?(?:頭を下げる|会釈する)の[はが]|会釈の(?:ピーク|頂点|最大|山)[はを]?)(\d+){_FRAME}(?:で|{_CHANGE})")
_BOW_AT = re.compile(rf"(\d+){_FRAME}[でにが](?:頭が(?:いちばん|一番|最も)下がる(?:ように(?:して)?)?|(?:いちばん|一番|最も)深く(?:なる(?:ように)?|会釈して|頭を下げて))")
_PEAK = re.compile(rf"(?:(?:手振り|動き|手|挨拶)の)?(?:ピーク|頂点|最大|山)[はを]?(\d+){_FRAME}(?:で|に置いて|{_CHANGE})")
_AT = re.compile(rf"(\d+){_FRAME}[でをにが](?:手振りの)?(?:ピーク|頂点|最大)(?:を迎える(?:ように)?|{_CHANGE})")
_PROTECT = re.compile(rf"(?:(?:その)?(\d+){_FRAME}|(?:最初|冒頭|開始|先頭)の?(?:コマ|フレーム|姿勢|ポーズ))(?:の(?:姿勢|ポーズ))?[はをも]?"
                      r"(?:そのままにして|(?:固定|保護|維持)(?:したまま|して|する|し|で)?|そのままで?|残したまま|残して|動かさず|変えず|変えないで?|変更しないで?|触らず)")
_WAVE = re.compile(r"([左右])手(?:を(?:振って|振る|ふって|ふる|振りながら|振り)|で(?:手を振って|挨拶|あいさつ|手振り|バイバイ|ばいばい))"
                   r"(?:を?(?:して|させて|する))?")
_BOW = re.compile(r"(?:軽く)?会釈(?:を?(?:させたい(?:です)?|させて|しながら|して|する|し|も))?")
_SKIN = re.compile(r"(?:全身の)?肌の(?:つぶれ|潰れ|変形(?:異常)?|曲げ崩れ)(?:も|を)?(?:直して|修正して|補正して|改善して)")
_REFINE = re.compile(r"(?:手振りを自然に(?:して)?|(?:足元|支持足|足裏)の(?:ずれ|ズレ|沈み)(?:も|を)?(?:直して|補正して|修正して))")
_ADD = re.compile(r"(?:動き|演技|モーション)(?:も|を)?(?:入れて|加えて|付けて|追加して|足して|つけて)")
_SMILE = re.compile(r"(?:表情[はを])?(?:笑顔(?:で|にして|のまま|を付けて|も)?|(?:にっこり|にこやかに)?笑う|笑って|微笑んで)")
_MEDIA = re.compile(r"(動画|映像|確認図|回転図|一周図)(?:は|を|も)?(なしで?|不要|いりません|要りません|出さず|付き|出して|出力して|保存して)")
_CLAUSE = re.compile(r"[、。,;；]+|(?:それから|その後に?|続いて|そして|次に|さらに|最後に|まず)[、,]*")


def _performance(text,look,motion):
    bow_peak = hand_peak = False
    while text:
        if m := _CLAUSE.match(text):
            pass
        elif m := _COLOR.match(text):
            _put(look,"eyes",dict(iris=m[1]))
        elif m := _HEIGHT.match(text):
            _put(look.setdefault("body",{}),"height",mm_to_m(_mm(m)))
        elif m := _SCALE.match(text):
            section,fields = ("body",actor_intent.BODY) if m[1] in actor_intent.BODY else ("face",actor_intent.FACE)
            _put(look.setdefault(section,{}),fields[m[1]],float(m[2]))
        elif m := _HAIR.match(text):
            _put(look,"hair",dict(style=actor_intent.HAIR[m[1]]))
        elif m := _OUTFIT.match(text):
            _put(look,"outfit",dict(type=actor_intent.DRESS[m[1]]))
        elif m := performance.read(text,motion):
            pass
        elif m := _FPS.match(text):
            _put(motion,"fps",int(m[1]))
        elif m := _DURATION.match(text):
            _put(motion,"seconds",float(m[1]))
        elif m := _SKIN.match(text):
            _put(motion,"skin_repair",True)
        elif m := _REFINE.match(text):
            motion["refine"] = True
        elif m := _WAVE.match(text):
            _put(motion,"wave","left" if m[1]=="左" else "right")
        elif m := _SMILE.match(text):
            _put(motion,"smile",True)
        elif m := _BOW.match(text):
            _put(motion,"bow",True)
            if m[0].startswith("軽く"):
                motion["light_bow"] = True
        elif m := _BOW_PEAK.match(text) or _BOW_AT.match(text) or _PEAK.match(text) or _AT.match(text):
            bow_peak = m.re in (_BOW_PEAK,_BOW_AT)
            hand_peak = "手振りの" in m[0] or m[0].startswith("手の")
            _put(motion,"peak",int(m[1]))
        elif m := _PROTECT.match(text):
            motion.setdefault("protect",[]).append(int(m[1] or 0))
        elif m := _MEDIA.match(text):
            key = {"動画":"video","映像":"video","確認図":"views"}.get(m[1],"spin")
            _put(look,key,m[2] in ("付き","出して","出力して","保存して"))
        else:
            return text
        text = text[m.end():]
        if m.re in (_BOW,_WAVE) and (add := _ADD.match(text)):
            text = text[add.end():]
    if "refine" in motion and "wave" not in motion:
        raise Hold("needs_choice","接地補正する手振りの左右を指定してください")
    if hand_peak and "wave" not in motion:
        raise Hold("needs_choice","手振りの時刻を指定する場合は手の左右を指定してください")
    if bow_peak and ("wave" in motion or "bow" not in motion):
        raise ValueError("会釈の時刻を指定する場合は、手振りと分けて会釈を指定してください")
    return ""


_BEFORE_BOW = re.compile(rf"(?P<wave>{_WAVE.pattern})(?<!ながら)[{_PUNCT}]*"
                         rf"(?:から|その(?:後|あと)に?|次に|続いて|それから|最後に)[{_PUNCT}]*(?=(?:軽く)?会釈)")


def person(text):
    """既存の単独の演技・街の依頼と区別し、設計と部分編集を1回ずつ選ぶ。"""
    from .scene_intent import separate_locks
    # 色名の既定値も計画の changes に残る。指定コードはそのまま使う。
    colors = {"青":"#307DE8","赤":"#D94246","緑":"#319A64","紫":"#8452BB","茶":"#825334"}
    text = re.sub(r"((?:瞳|虹彩|目)(?:の色)?[をは])([青赤緑紫茶])色?(?=に(?:変えて|して|変更して))",
                  lambda m:m[1]+colors[m[2]],text)
    design = re.search(rf"#|身長|{_BODY}|髪(?:型|形)?[をは](?:{'|'.join(actor_intent.HAIR)})|衣装[をは](?:{'|'.join(actor_intent.DRESS)})",text)
    text = performance.group_coordinates(text)
    constrained = performance.mentioned(text)
    # 「バイバイしてから」などの順序指定を、接続語「から」を除く前に読む。
    text = re.sub(r"手を(?:振|ふ)った(?:後|あと)[にで]?","手を振ってから",text)
    text,after_wave = _BEFORE_BOW.subn(r"\g<wave>、",text)
    standing_wave = re.match(r"立ち姿の(?:リダ|lida)",text,re.I) and _WAVE.search(text)
    frames = (constrained or after_wave or standing_wave or _REFINE.search(text) or _SKIN.search(text)
              or re.search(rf"ピーク|頂点|コマ|フレーム|[0-9]fps|バイバイ|ばいばい|(?:最初|冒頭|先頭|開始)の(?:姿勢|ポーズ)"
                           rf"|(?:動き|動作|演技|モーション)[をは]{_NUMBER}秒",text,re.I))
    details = design and (re.search(r"(?:今の|現在の|元の)\d+(?:\.\d+)?倍",text) or _DESIGN_LEAD.search(text) or re.search(r"回転図|一周図",text))
    # 既存の動作を指定した肌補正では、新しい演技を追加しない。
    existing = re.match(r"^(?:リダ[のに])?(?:既存の|今の|この|現在の)(?:動作|モーション|演技|カット)[ので](?=(?:全身の)?肌[のが])",text)
    if existing:
        tail = re.sub(r"^肌が(?:つぶれ|潰れ)て(?:い)?る(?:部分|ところ)(?:だけ)?","肌のつぶれ",text[existing.end():])
        text = text[:existing.end()]+tail
    if existing and _SKIN.search(text):
        request = {"skin_repair":True}
        remaining = text[existing.end():]
        m = _SKIN.match(remaining)
        if not m:
            raise ValueError("肌補正の対象を特定できません")
        remaining = remaining[m.end():].strip("、。,;； ")
        while remaining:
            if keep := re.match(r"(?:動き|モーション|演技|尺|カメラ)(?:[と、](?:動き|モーション|演技|尺|カメラ))*[はをも](?:そのまま(?:にして|で)?|変えずに?|維持して|固定して)(?=[、。,;；]|$)",remaining):
                remaining = remaining[keep.end():].strip("、。,;； ")
                continue
            lock = _PROTECT.match(remaining)
            if not lock:
                raise ValueError("肌補正で未確定の条件があります　"+remaining[:72])
            request.setdefault("protect",[]).append(int(lock[1] or 0))
            remaining = remaining[lock.end():].strip("、。,;； ")
        where = dict(target="lida_face") if text.startswith("リダ") else {}
        return direct.choice(dict(operation="motion.edit",options=request,**where))
    if not ("#" in text or details or (design or frames) and re.search(r"[左右]手|会釈",text)):
        return None
    target = {}
    requested = set()
    clauses = []
    for clause in re.split("[、。,;；]+",text):
        # 手振り・会釈を加えられるのは立ち姿のカットだけ。人物名と左右は残す。
        clause = re.sub(r"^立ち姿の(?=リダ|lida)","",clause,flags=re.I)
        if name := _PERSON.match(clause):
            clause = clause[name.end():]
            target["target"] = "lida_face"
        if scope := _DESIGN_LEAD.fullmatch(clause):
            requested.add(_DESIGN_SCOPE[scope[1]])
            continue
        if constrained:
            clause = re.sub(rf"({_NUMBER}秒間?)の(?:動き|動作|演技|モーション)(?:[をはで])?",r"\1、",clause)
        clause = re.sub(r"(?:自分|本人)の(?=[左右]手)","",clause)
        clause = re.sub(r"((?:姿勢|ポーズ|コマ|フレーム)[はをも]?)(?:元|今)のまま(?:残して|にして|で)?",r"\1そのまま",clause)
        clause = re.sub(rf"(?:動き|動作|演技|モーション)[をは]({_NUMBER}秒間?)(?:で(?:作って|制作して|作成して)|にして)?$",r"\1",clause)
        clause = re.sub(r"(?<=振る)(?:動き|動作)を$","",clause)
        clause = re.sub(r"(?<=振る)(?:動き|動作)の(?=山|ピーク|頂点)","手振りの",clause)
        clause = re.sub(r"手の振りがピークになるようにして$","手振りのピークにして",clause)
        clause = re.sub(r"保ったまま","維持したまま",clause)
        clause = re.sub(r"(?<=振る)ところまで(?:を?お願い(?:します)?)?$","",clause)
        clauses.append(re.sub(r"(?<=[てで])ね$","",clause))
    text,keep = separate_locks("、".join(clauses))
    if name := _PERSON.match(text):
        text,more = separate_locks(text[name.end():])
        keep = list(dict.fromkeys(keep+more))
        target["target"] = "lida_face"
    # 「から」は完了した編集の後だけで接続語として扱う。範囲や否定を落とさない。
    text = re.sub(r"(?:に変更した|にした|に変えた)(?:あと|後)に?","にして、",text)
    text = re.sub(r"(?<=して)から|(?<=変えて)から","、",text)
    text = re.sub(r"に(?:変え|変更し|し)たら、?(?:そのまま)?(?=(?:軽く)?会釈|笑顔|[左右]手)","にして、",text)
    text = re.sub(r"会釈を(?=、|$)","会釈",text)
    text = re.sub(r"(?:足元|支持足|足裏)の(?:ずれ|ズレ|沈み)と(肌の(?:つぶれ|潰れ|変形(?:異常)?|曲げ崩れ))(を?(?:直して|修正して|補正して))",r"足元のずれを直して、\1\2",text)
    look,motion = {},{}
    if after_wave:
        motion["bow_after_wave"] = True
    unknown = _performance(text,look,motion)
    if unknown:
        if constrained or "#" in text or requested or _REFINE.search(text) or _SKIN.search(text) or design and re.search(r"[左右]手|会釈",text):
            raise ValueError("人物と動作の指示が未確定です　"+unknown[:72])
        return None
    if not requested <= look.keys() | ({"face"} if "eyes" in look else set()):
        raise Hold("needs_choice","調整する項目と変更量を指定してください")
    if not look.keys() & {"eyes","body","face","hair","outfit"}:
        if not motion.keys() & {"wave","bow"} or "spin" in look:
            return None
        motion.update(look)
        if keep:
            motion["keep"] = keep
        return direct.choice(dict(operation="motion.edit",options=motion,**target))
    if "eyes" in look and not look.keys() & {"body","face","hair","outfit"}:
        look.setdefault("spin",False)
    if keep:
        look["keep"] = keep
    first = dict(operation="actor.create",options=look)
    if not motion:
        return direct.choice(dict(**first,**target))
    if not motion.keys() & {"wave","bow"}:
        raise ValueError("動作を特定できません。手振りの左右または会釈を指定してください")
    return direct.choice(dict(operation="actor.motion",steps=[first,dict(operation="motion.edit",options=motion)],**target))
