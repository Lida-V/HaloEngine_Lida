"""AP11。明示した条件を対象作品・実行環境に照らし、採用した分岐を工程表へ固定する。"""
import json
import math
import re
import subprocess

from . import scene_intent as words, tools

# 利用可否と既存の設定は別の問い。否定形で真偽を逆転するのは明記した表現だけ。
_FEATURES = {"音響":"sound","音":"sound","効果音":"sound","音声":"sound",
             "VFX":"vfx","粒子":"vfx","照明":"lighting","ゲーム":"game",
             **words.SOUND,**words.FX}
_CAN = r"(使える|使えたら|使えない|利用可能|利用できる|利用できない|使用できる|使用できない|使えれば|使えなければ|可能|対応している|有効)"
_IF = r"(?:のであれば|場合には?|場合は?|ならば?|であれば|だったら|でなければ)"
_FEATURE = re.compile(rf"({words._options(_FEATURES)})[がをは]?{_CAN}({_IF})?(.*)",re.I)
_HAS = re.compile(r"(?:既存の|元の)?(ゲーム設定|ゲーム|VFX|粒子|背景|人物|照明設定)(?:が|は)?(ある場合は?|ない場合は?|あるなら|ないなら|あれば|なければ)(.*)",re.I)
_ELSE = re.compile(r"^(?:そうでなければ|そうでない(?:場合は?|なら)|それ以外(?:のとき|の場合に?|ならば?)?は?|なければ|無理なら|ダメなら|不可なら|できなければ|使えなければ|使えない(?:場合は?|なら)|利用できなければ|対応していなければ|代わりに)(.*)")
_SECONDS = re.compile(r"(?:尺|長さ|映像|動画)?[がは]?(\d+(?:\.\d+)?)秒(以上|以下|未満|より長い|より短い)(?:ならば?|の場合は?|であれば)(.*)")
_MOTIONS = {"歩行":"walk","歩く":"walk","走行":"run","走る":"run","待機":"idle",
            "ジャンプ":"jump","方向転換":"turn","ターン":"turn"}
_MOTION = re.compile(rf"(?:動作[がは])?({words._options(_MOTIONS)})(?:ならば?|の場合は?|場合は?)(.*)")
_LIGHT = re.compile(rf"(?:時刻|時間帯|照明)?[がは]?({words._LIGHT})(?:ならば?|の場合は?|であれば)(.*)")
_LOGIC = re.compile(r"(?P<both>かつ|且つ|AND|&&)|(?P<either>または|又は|もしくは|あるいは|OR|\|\|)",re.I)
_ENDS = re.compile(r"ならば?|の場合には?|の場合は?|場合には?|場合は?|であれば|だったら|れば|たら")
_NEGATIVE = re.compile(r"(.+?)(?:では?なければ|じゃなければ|(?:では?ない|以外)(?:ならば?|の場合は?|場合は?))(.*)")
_MAX_DEPTH = 4
_MAX_TESTS = 16
_MAX_TERMS = 8


def _atom(text,*,negative_suffix=True):
    part = re.sub(r"^もし(?:も)?","",text)
    if negative_suffix and (m:=_NEGATIVE.fullmatch(part)):
        positive = _atom(m[1]+"なら",negative_suffix=False)
        if positive and not positive[1]:
            test = positive[0]
            return dict(test,negate=not test.get("negate",False)),m[2]
    if m := _FEATURE.fullmatch(part):
        if not m[3] and not m[2].endswith(("れば","たら")):
            return None
        negative = m[2].endswith(("ない","なければ"))
        key = "VFX" if m[1].upper()=="VFX" else m[1]
        return dict(kind="available",key=_FEATURES[key],negate=negative!=(m[3]=="でなければ")),m[4]
    if m := _HAS.fullmatch(part):
        return dict(kind="present",key=m[1].upper(),negate=m[2].startswith(("ない","なければ"))),m[3]
    if m := _SECONDS.fullmatch(part):
        length = float(m[1])
        if not math.isfinite(length):
            raise ValueError("尺の条件を確認してください")
        return dict(kind="duration",key=m[2],seconds=length),m[3]
    if m := _MOTION.fullmatch(part):
        return dict(kind="motion",key=_MOTIONS[m[1]]),m[2]
    if m := _LIGHT.fullmatch(part):
        return dict(kind="lighting",key=words.LIGHT[m[1]]),m[2]


def _outside(text,pattern):
    """丸括弧の内側にある区切りは、その内側を読むときに扱う。"""
    depth = 0
    i = 0
    while i<len(text):
        if text[i]=="(":
            depth += 1
        elif text[i]==")":
            depth -= 1
        elif not depth and (m:=pattern.match(text,i)):
            yield m
            i = m.end()
            continue
        if not 0<=depth<=_MAX_DEPTH:
            raise ValueError("条件の括弧の対応または深さを確認してください")
        i += 1
    if depth:
        raise ValueError("条件の括弧が閉じていません")


def _expression(text,depth=0):
    if depth>_MAX_DEPTH:
        raise ValueError("条件式の入れ子が深すぎます")
    operators = list(_outside(text,_LOGIC))
    if operators:
        if len({m.lastgroup for m in operators})!=1:
            raise ValueError("かつ・またはを併用するときは括弧でまとめてください")
        args = []
        start = 0
        for op in operators:
            args.append(_expression(text[start:op.start()],depth+1))
            start = op.end()
        args.append(_expression(text[start:],depth+1))
        return dict(kind="and" if operators[0].lastgroup=="both" else "or",tests=args)
    if group:=re.fullmatch(r"\((.+)\)(?:ならば?|の場合は?|であれば)?",text):
        return _expression(group[1],depth+1)
    # 「夜で、かつ、2秒以上なら」のように、途中の項の「なら」は省略できる。
    term = re.sub(r"で(?:あり|あって)?$","",text)
    term = re.sub(r"では?なく$","ではない",term)
    term = re.sub(r"があり$","がある",term)
    term = re.sub(r"がなく$","がない",term)
    match = _atom(term) or _atom(term+"なら")
    if not match or match[1]:
        raise ValueError("条件式の項を解釈できません "+text)
    return match[0]


def _head(text):
    simple = _atom(text)
    if simple and not _LOGIC.match(simple[1]):
        return simple
    if not (_LOGIC.search(text) or text.startswith("(")):
        return None
    part = re.sub(r"^もし(?:も)?","",text)
    for end in _outside(part,_ENDS):
        if not _LOGIC.match(part,end.end()):
            expr = part[:end.end()]
            if len(_LOGIC.findall(expr))>=_MAX_TERMS:
                raise ValueError("複合条件の項が多すぎます")
            return _expression(expr),part[end.end():]


def _action(s):
    if not s:
        raise ValueError("条件に続く処理を明記してください")
    if s in ("何もしない","追加しない","そのまま","省略","省略して"):
        return ""
    if s in ("停止","中止","止めて","実行しない","制作しない","中止して"):
        return None
    return s


def split(text):
    if len(text)>1000:
        raise ValueError("条件を含む指示は1000文字以内で指定してください")
    text = re.sub(r"(使える|使えない|利用可能)場合に限り",r"\1なら",text)
    text = re.sub(rf"[、,]*({_LOGIC.pattern})[、,]*",r"\1",text,flags=re.I)
    return _clauses(text,1,[])


def _clauses(text,depth,tests):
    parts = []
    start = 0
    for sep in _outside(text,re.compile(r"[、。,]+")):
        if sep.start()>start:
            parts.append(text[start:sep.start()])
        start = sep.end()
    if start<len(text):
        parts.append(text[start:])
    common,clauses = [],[]
    i = 0

    def value(s,level):
        nonlocal i
        if not s and i<len(parts):
            s = parts[i]
            i += 1
        if not s or _ELSE.fullmatch(s):
            raise ValueError("条件の処理または代替処理がありません")
        if nested:=_head(s):
            return branch(nested,level+1)
        if s.startswith("(") and s.endswith(")"):
            inner,children = _clauses(s[1:-1],level+1,tests)
            if not children:
                return _action(inner)
            if inner or len(children)!=1:
                raise ValueError("括弧内は1つの分岐にしてください")
            child, = children
            child.pop("position")
            return child
        return _action(s)

    def branch(match,level):
        nonlocal i
        if level>_MAX_DEPTH or len(tests)>=_MAX_TESTS:
            raise ValueError("条件の深さまたは分岐数が上限を超えています")
        test,body = match
        tests.append(test)
        start = i
        yes = value(body,level)
        no = ""
        if i<len(parts) and (other:=_ELSE.fullmatch(parts[i])):
            i += 1
            no = value(other[1],level)
        elif isinstance(yes,dict) and any(_ELSE.fullmatch(s) for s in parts[start:i]):
            raise ValueError("代替処理の対象が曖昧です。内側の条件を括弧で囲んでください")
        return dict(test=test,yes=yes,no=no)

    while i<len(parts):
        s = parts[i]
        i += 1
        match = _head(s)
        # 「足音を入れて、無理なら無音」は直前の効果だけを可否の対象にする。
        if not match and i<len(parts) and _ELSE.fullmatch(parts[i]):
            name = re.fullmatch(rf"({words._SOUND}|{words._FX})(?:[をは]?(?:付けて|つけて|入れて|追加して|降らせて|散らして|舞わせて))?",s)
            if name:
                match = dict(kind="available",key=_FEATURES[name[1]],negate=False),s
        if not match:
            if _ELSE.fullmatch(s):
                raise ValueError("どの条件の代替処理か確認してください")
            common.append(s)
            continue
        clauses.append(dict(branch(match,depth),position=len(common)))
    return "、".join(common),clauses


def _compose(base,actions):
    """元の節に戻す。映像の条件をゲームの後ろへ移すと適用先が変わる。"""
    parts = base.split("、")
    for position,action in reversed(actions):
        if action:
            parts.insert(position,action)
    return "、".join(parts)


def _leaves(node):
    if isinstance(node,dict):
        yield from _leaves(node["yes"])
        yield from _leaves(node["no"])
    elif node:
        yield node


def parse(text,plain):
    base,clauses = split(text)
    if not clauses:
        return plain(text)
    request = plain(base)
    if not request or not any(j["kind"]=="film" for j in request["steps"]):
        raise ValueError("条件分岐には対象となる街の人物映像を明記してください")
    # 不採用側の未知の処理も捨てない。固定条件・対象・動作を枝で置き換えない。
    for clause in clauses:
        for extra in _leaves(clause):
            candidate = plain(_compose(base,[(clause["position"],extra)]))
            if not candidate or not any(j["kind"]=="film" for j in candidate["steps"]):
                raise ValueError("条件に続く処理を解釈できません "+extra)
            before,after = [next(j for j in item["steps"] if j["kind"]=="film")
                            for item in (request,candidate)]
            keys = ("keep","target","motion")
            if before["seconds"]!=after["seconds"] or any(
                    before.get("options",{}).get(k)!=after.get("options",{}).get(k) for k in keys):
                raise ValueError("条件による対象・維持項目・尺・動作の変更は未対応です")
            opts = after.get("options",{})
            amounts = [opts.get("amount",1.),*(v["amount"] for v in opts.get("layers",[]))]
            gains = [opts.get("gain",1.),*opts.get("levels",{}).values()]
            if any(not .25<=n<=3 for n in amounts) or any(not .1<=n<=2 for n in gains):
                raise ValueError("条件に続く粒子の量または効果音の音量が範囲外です")
    return dict(request,branches=clauses,common=base)


def audio_ready():
    """指定された保存環境が実際にAACを書き込めるか、一覧だけで確かめる。"""
    from ..film import video
    if not all(x["ok"] for x in tools.readiness(("sound","movie")).values()):
        return False
    try:
        exe = video.ffmpeg()
        video.ffprobe()
        data = subprocess.run([str(exe),"-hide_banner","-encoders"],timeout=8,capture_output=True,check=True)
    except (OSError,RuntimeError,subprocess.SubprocessError):
        return False
    return bool(re.search(rb"(?m)^\s*A\S*\s+aac\s",data.stdout))


def _evaluate(test,source,raw,film,cache=None):
    if cache is None:
        cache = {}
    kind = test["kind"]
    if kind in ("and","or"):
        # 各項を記録する。短絡で診断を飛ばすと再開時に環境の変化を検出できない。
        items = []
        for child in test["tests"]:
            passed,actual = _evaluate(child,source,raw,film,cache)
            items.append(dict(matched=passed,actual=actual))
        return (all if kind=="and" else any)(x["matched"] for x in items),items
    key = test["key"]
    negate = test.get("negate",False)
    options = film.get("options",{})
    motion = options.get("motion","walk")
    world = raw.get("world") or {}
    vfx = bool(raw.get("vfx") or any(s.get("vfx") for s in (raw.get("movie") or {}).get("shots",[])))
    if kind=="motion":
        return (motion==key)!=negate,motion
    if kind=="duration":
        a,b = film["seconds"],test["seconds"]
        flag = {"以上":a>=b,"以下":a<=b,"未満":a<b,"より長い":a>b,"より短い":a<b}[key]
        return flag!=negate,a
    if kind=="lighting":
        actual = options.get("lighting")
        if not actual:
            times = {item.get("time") for item in world.get("items",[]) if item.get("type")=="place"}
            if len(times)==1:
                actual = {"evening":"sunset","morning":"morning","night":"night"}.get(times.pop())
        if not actual:
            raise ValueError("場面の時刻を確定できません。照明か時間帯を指定してください")
        return (actual==key)!=negate,actual
    if kind=="present":
        flag = {"ゲーム設定":raw.get("game") is not None,"ゲーム":raw.get("game") is not None,
                "背景":bool(world.get("items")),"人物":raw.get("character") is not None,
                "照明設定":(source.parent/"lighting.json").is_file(),"VFX":vfx,"粒子":vfx}[key]
    elif key in ("sound","step","wind"):
        if "audio" not in cache:
            cache["audio"] = audio_ready()
        flag = cache["audio"] and (key!="step" or motion!="idle")
    elif key=="game":
        import sys
        flag = raw.get("game") is not None and all(
            x["ok"] for x in tools.readiness(("compute","render","window" if sys.platform=="win32" else "sdl")).values())
    elif key=="lighting":
        flag = (tools.readiness(["render"])["render"]["ok"] and not (source.parent/"climate.json").exists()
                and (raw.get("look") or {}).get("preset")!="clay")
        if flag and (source.parent/"lighting.json").is_file():
            from .. import spec
            flag = not any(x["id"]=="sun" for x in spec.read_design(source.parent,"lighting").get("lights",[]))
    else:
        flag = not vfx and tools.readiness(["render"])["render"]["ok"]
    return bool(flag)!=negate,bool(flag)


def select(request,source,plain):
    if not request.get("branches"):
        return request,[]
    raw = json.loads(source.read_bytes())
    film = next(j for j in request["steps"] if j["kind"]=="film")
    selected = []
    decisions = []
    cache = {}

    def choose(branch,depth=1):
        if depth>_MAX_DEPTH:
            raise ValueError("条件の入れ子が深すぎます")
        passed,actual = _evaluate(branch["test"],source,raw,film,cache)
        chosen = branch["yes" if passed else "no"]
        if chosen is None:
            raise ValueError("条件に従って制作を停止します "+str(branch["test"]))
        entry = dict(test=branch["test"],actual=actual,matched=passed)
        decisions.append(entry)
        if depth>1:
            entry["depth"] = depth
        if isinstance(chosen,dict):
            chosen = choose(chosen,depth+1)
        entry["selected"] = chosen or "省略"
        return chosen

    for branch in request["branches"]:
        chosen = choose(branch)
        if chosen:
            selected.append((branch["position"],chosen))
    result = plain(_compose(request["common"],selected))
    if not result:
        raise ValueError("選択された条件の組み合わせを実行できません")
    return result,decisions
