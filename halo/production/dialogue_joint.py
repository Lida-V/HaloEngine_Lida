"""AP11。直列・分岐している部品の接合を、原本の寸法と固定端から解く。"""
from copy import deepcopy
from itertools import combinations
import math
import re

from . import compound, dialogue_guard as guard, language
from .compound import Hold
from .intent import AXES
from .model_request import ANCHORS


_ON = re.compile(r"上に(?:載せ|乗せ|のせ)(?!ない|ず)|(?:ぴったり|密着させて)(?:かぶせ|被せ)(?!ない|ず)")
_JOINT = r"(?:接合(?:面|部)?|接触(?:面)?|つなぎ目|継ぎ目|合わせ目|密着)"
_JOIN = re.compile(_JOINT+r"(?:の位置)?(?:だけ|のみ)?[はをもが]?(?:両方(?:とも)?|どちらも|全て|すべて|全部)?"
                   r"(?:そのまま|今のまま|保(?!たず|たない)|(?:維持|固定)(?!しない|せず|不要)|合わせ(?!ず|ない)|変えず|変えない|動かさず|動かさない|ずらさず|させ(?!ず|ない)|したまま)|"
                   r"(?:接し|くっつけ|くっつい|つなげ|密着し)たまま|"
                   r"(?:隙間|すき間|すきま|(?<!時)間)[がはを]?(?:できない|できるのも困る|なく|なし|空かない|空けず|開けず|開かない|空けない|開けない|作らず|作らない)")
_POINT = r"("+"|".join(compound._EDGES)+r"|中心|位置)(?:の(?:高さ|位置))?"
_EDGE = re.compile(_POINT+r"[はをも]?"
                   r"(?:(?:今|元|現在)の(?:位置|高さ|ところ)(?:から|に|で)?)?(?:絶対に)?"
                   rf"(?:{guard._KEEP}|置いたまま|保(?:って|ち)|基準に)(?!しない|せず|不要)")
_HOLD_PLANE = re.compile(_JOINT+r"(?:の位置[はをもが]?|[はをもが]?(?=動かさ|ずらさ))")


def _same(a,b):
    return math.isclose(a,b,rel_tol=0,abs_tol=1.e-6)


def _word_end(s,start,aliases):
    return start+max(len(x) for x in aliases if s.startswith(x,start))


def expand(text,parts):
    """実在する連番だけを列挙に直し、寸法と固定の照合でも同じ対象を使う。"""
    s = guard._simple(text)
    if not (_JOIN.search(s) or _ON.search(s)):
        return text
    families = {}
    names = {r["part"] for r in parts}
    for name in sorted(names):
        if m := re.fullmatch(r"(.+?)([0-9]+)",name):
            families.setdefault(m[1],[]).append(name)
    for root,items in families.items():
        if len(items)<2 or root in names:
            continue
        prefix = re.escape(root)
        count = r"(\d+|[二三四五六七八九])(?:本|枚|個|つ)"
        pattern = rf"(?<!\d){count}の{prefix}(?!\d)|{prefix}{count}|{prefix}(\d+)[〜~～](?:{prefix})?(\d+)(?!\d)"
        def group(match):
            if amount := match[1] or match[2]:
                if int(amount.translate(language._DIGITS))!=len(items):
                    raise Hold("needs_choice",f"「{root}」は{len(items)}件です。対象の部品名を指定してください。")
                targets = items
            else:
                a,b = map(int,(match[3],match[4]))
                if not 0<b-a<len(items) or any(root+str(i) not in items for i in range(a,b+1)):
                    raise Hold("needs_choice",f"「{root}」の番号の範囲を確認してください。")
                targets = [root+str(i) for i in range(a,b+1)]
            return "・".join(targets)
        s = re.sub(pattern,group,s)
        for match in re.finditer(prefix+r"\d+",s):
            if match[0] not in names:
                raise Hold("needs_choice",f"「{match[0]}」がありません。部品の番号を確認してください。")
    return s


def _connected(names,links):
    if len(names)<2:
        return False
    seen = {next(iter(names))}
    while True:
        nearby = {n for a,b in links if a in seen or b in seen for n in (a,b)}
        if nearby<=seen:
            return seen==names
        seen.update(nearby)


def _topology(s,parts,edits):
    """接続候補を外接面から取り出す。実際の三角形同士の接触は check で照合する。"""
    aliases = guard._part_names({},parts.values())
    mentions = guard._mentions(s,aliases)
    names = {name for _,name in mentions}
    if len(names)<2 and len(parts)==2:
        names = set(parts)
    if len(names)<2:
        raise Hold("needs_choice","接合を維持する部品を名前で指定してください。")
    if not edits.keys()<=names:
        raise Hold("mismatch","接合する部品と編集対象が異なります。")
    # 形状検査の128組上限を超えれば全接合を保証できない。
    if len(names)>129:
        raise Hold("needs_choice","接合する対象を絞ってください。")
    links = {}
    for a,b in combinations(sorted(names),2):
        ca,cb = (parts[n]["center_mm"] for n in (a,b))
        sa,sb = (parts[n]["size_mm"] for n in (a,b))
        gaps = [abs(ca[j]-cb[j])-(sa[k]+sb[k])/2 for j,k in enumerate(AXES)]
        for i,k in enumerate(AXES):
            if (min(sa[k],sb[k])>0 and _same(gaps[i],0)
                    and all(v < -1.e-6 for j,v in enumerate(gaps) if j!=i)):
                links[(a,b) if ca[i]<cb[i] else (b,a)] = k
    if len(links)>128 or not _connected(names,links):
        raise Hold("needs_choice","原本で接合する部品がつながりません。部品と接する方向を確認してください。")
    axes = set(links.values())
    axis = next(iter(axes)) if len(axes)==1 else "mixed"
    order = sorted(names)
    if axis!="mixed":
        order.sort(key=lambda n:parts[n]["center_mm"][AXES.index(axis)])
    rank = {n:i for i,n in enumerate(order)}
    links = dict(sorted(links.items(),key=lambda pair:tuple(rank[n] for n in pair[0])))
    return axis,order,links,mentions,aliases


def _connections(s,axis,order,mentions,aliases,links):
    """一組だけの接合指定を、名前の出た全部品へ拡大しない。"""
    links = set(links)
    chosen,fixed = set(),set()
    for m in _JOIN.finditer(s):
        if count := re.search(r"(\d+|[二三四五六七八九])(?:つの?|個の?)?(?:部品|パーツ|段)(?:すべて|全部)?の?$",s[:m.start()]):
            if int(count[1].translate(language._DIGITS))!=len(order):
                raise Hold("needs_choice","接合する部品の数と原文の部品名が一致しません。")
        prior = [p for p,n in mentions if p<m.start()]
        members = set()
        if prior:
            start = prior[-1]
            if re.fullmatch(r"」?(?:[のはをもが]|の間[には]?)?",s[_word_end(s,start,aliases):m.start()]):
                members = guard._group(s,m.start(),mentions,aliases)
        target = {(a,b) for a,b in links if a in members and b in members} if members else links
        if members and not _connected(members,target):
            raise Hold("needs_choice","指定した部品が原本で隣り合っていません。接合する組を確認してください。")
        chosen.update(target)
        if _HOLD_PLANE.match(s,m.start()):
            fixed.update(target)
    for m in _ON.finditer(s):
        prior = [(p,n) for p,n in mentions if p<m.start()]
        if axis!="height" or prior and s[:m.start()].endswith("の") and prior[-1][1]==order[-1]:
            raise Hold("needs_choice","上下に載せる指定と原本の部品の並びが異なります。")
        if len(order)==2:
            chosen.update(links)
        elif len(prior)>=2 and s[:m.start()].endswith("の"):
            lowers = guard._group(s,m.start(),mentions,aliases) or {prior[-1][1]}
            if len(prior)>len(lowers):
                start,upper = prior[-len(lowers)-1]
                end = prior[-len(lowers)][0]
                if re.fullmatch(r"」?[をはも]「?",s[_word_end(s,start,aliases):end]):
                    chosen.update((n,upper) for n in lowers)
    if chosen!=links:
        raise Hold("needs_choice","どの組を接合するか確認してください。")
    return fixed


def _fixed_edges(s,aliases):
    # 「台座の底と天板の上面を固定」は両端の指定。
    names = "|".join(map(re.escape,sorted(aliases,key=len,reverse=True)))
    previous = re.compile(_POINT+rf"(?:と|や|・)(?:「?(?:{names})」?の)?$")
    for edge in _EDGE.finditer(s):
        yield edge
        while edge := previous.search(s,0,edge.start()):
            yield edge


def _anchors(s,axis,order,mentions,aliases,parts):
    for edge in _fixed_edges(s,aliases):
        key,point = compound._EDGES.get(edge[1],(axis,"center"))
        if key!=axis:
            continue
        # 『ふたの下端』と単独の『底』を区別。後者は組全体の端を指す。
        part = None
        for start,name in reversed(mentions):
            if start>=edge.start():
                continue
            if re.fullmatch(r"」?[のはをも]?",s[_word_end(s,start,aliases):edge.start()]):
                part = name
            break
        if part is not None:
            members = guard._group(s,edge.start(),mentions,aliases) or {part}
            for n in order:
                if n in members:
                    yield n,point
        elif point!="center":
            ends = {n:parts[n]["center_mm"][AXES.index(axis)]+ANCHORS[point]*parts[n]["size_mm"][axis]
                    for n in order}
            target = (min if point=="min" else max)(ends.values())
            for n,pos in ends.items():
                if _same(target,pos):
                    yield n,point
        elif edge[1]=="中心":
            raise Hold("needs_choice","中心を固定する部品を指定してください。")


def _change(edit,axis,before):
    return edit.get("target_mm",{}).get(axis,before)-before+edit.get("delta_mm",{}).get(axis,0)


def _dimensions(s,parts,mentions,aliases,edits,links):
    """「脚0・脚1の高さ」では末尾の1本だけでなく、列挙した各寸法を照合する。"""
    for start,name in mentions:
        end = _word_end(s,start,aliases)
        m = re.match(rf"」?(?:の|は|を)?(?:全部|すべて|全て)?(?:の)?({guard._AXIS}|厚み|厚さ)[をはも]?{guard._LENGTH}",s[end:])
        if not m or re.match(r"(?:分|だけ|から|ではなく|じゃなく|高く|低く|広く|狭く|増|減|縮|伸|削|薄く|厚く)",s[end+m.end():]):
            continue
        members = guard._group(s,end,mentions,aliases) or {name}
        if m[1] in ("厚さ","厚み"):
            if set(links.values())!={"height"}:
                continue
            key = "height"
        else:
            key = guard._AXIS_KEY[m[1]]
        value = float(m[2])*guard.intent.UNITS[m[3]]
        for member in members:
            before = parts[member]["size_mm"][key]
            actual = before+_change(edits.get(member,{}),key,before)
            guard._require(math.isclose(value,actual,abs_tol=.001),member+" "+m[0])


def _offsets(order,links,delta,pins):
    """接触面の法線ごとに、両側の中心移動の差を積算する。分岐で平行な脚を足し合わせない。"""
    graph = {n:[] for n in order}
    for lo,hi in links:
        diff = (delta[lo]+delta[hi])/2
        graph[lo].append((hi,diff))
        graph[hi].append((lo,-diff))
    result = {}
    for origin in order:
        if not graph[origin] or origin in result:
            continue
        relative = {origin:0.}
        pending = [origin]
        while pending:
            here = pending.pop()
            for other,step in graph[here]:
                pos = relative[here]+step
                if other in relative:
                    if not _same(pos,relative[other]):
                        raise Hold("conflict",f"「{here}」と「{other}」の接合で寸法の合計が合いません。")
                    continue
                relative[other] = pos
                pending.append(other)
        # どの固定端から計算しても基準部品の位置は同じでなければならない。
        offsets = [d-relative[n] for n,d in pins if n in relative]
        if not offsets and not any(delta[n] for n in relative):
            offsets = [0.]
        if not offsets:
            raise Hold("needs_choice",f"「{origin}」につながる部品の固定する端を指定してください。")
        shift = offsets[0]
        if not all(_same(shift,x) for x in offsets):
            lo,hi = next((a,b) for a,b in links if a in relative)
            before = links[lo,hi]+relative[lo]+delta[lo]/2
            raise Hold("conflict",f"指定した固定位置と寸法を同時に満たせません。「{lo}」と「{hi}」の接合面に換算すると、"
                       f"必要な面の位置は {before+min(offsets):g} mm と {before+max(offsets):g} mm です。")
        result.update({n:v+shift for n,v in relative.items()})
    return result


def _solve(s,parts,order,links,fixed,mentions,aliases,edits):
    directions = {}
    for move in guard._MOVE.finditer(s):
        direction,mm = guard._motion(move)
        names = guard._group(s,move.start(),mentions,aliases)
        if not names:
            names = {next((n for pos,n in reversed(mentions) if pos<move.start()),None)}
        if not names<=set(order):
            raise Hold("needs_choice","移動量を指定する部品を確認してください。")
        for name in names:
            directions.setdefault((name,direction),[]).append(mm)
    planes = []
    mixed = len(set(links.values()))>1
    for i,axis in enumerate(AXES):
        key = "xyz"[i]
        edges = {(a,b):parts[a]["center_mm"][i]+parts[a]["size_mm"][axis]/2
                 for (a,b),value in links.items() if value==axis}
        delta = {}
        for n in order:
            size = parts[n]["size_mm"][axis]
            delta[n] = _change(edits.get(n,{}),axis,size)
            if axis=="height" and edges:
                guard._stack_height(s,mentions,n,any(hi==n for lo,hi in edges),size,size+delta[n])
        anchors = list(_anchors(s,axis,order,mentions,aliases,parts))
        pins = [(n,-ANCHORS[a]*delta[n]) for n,a in anchors]
        pins.extend((a,-delta[a]/2) for a,b in edges if (a,b) in fixed)
        for n in order:
            if n not in edits or "position" in edits[n].get("lock",[]):
                pins.append((n,0.))
            pins.extend((n,v) for v in directions.get((n,key),[]))
        if _ON.search(s) and edges and not pins:
            # 「上に載せて」の既定基準は土台の底面。並列の脚なら同じ高さの底を全て保つ。
            bottom = {n:parts[n]["center_mm"][i]-parts[n]["size_mm"][axis]/2 for n in order}
            low = min(bottom.values())
            pins.extend((n,delta[n]/2) for n,h in bottom.items() if _same(h,low))
        solved = _offsets(order,edges,delta,pins)
        for name,edit in edits.items():
            if name not in solved:
                # 移動を指定しない軸は中心を保つ。別の枝の平行移動は補わない。
                pivot = edit.get("anchor",{}).get(axis,"center")
                offset = edit.get("offset_mm",{}).get(key,0)-ANCHORS[pivot]*delta[name]
                constraints = [x for n,x in pins if n==name]
                if not constraints and delta[name] and edges:
                    raise Hold("needs_choice",f"「{name}」の接合方向と寸法変更の方向が異なります。固定位置を指定してください。")
                constraints = constraints or [0.]
                if not all(_same(offset,x) for x in constraints):
                    raise Hold("mismatch",f"「{name}」の接合方向以外に未指定の移動があります。")
                continue
            if "align_with" in edit or "position" in edit.get("lock",[]):
                continue
            if delta[name] and axis not in edit.get("anchor",{}):
                pivot = next((a for n,a in anchors if n==name),"min")
                edit.setdefault("anchor",{})[axis] = pivot
            pivot = edit.get("anchor",{}).get(axis,"center")
            needed = solved[name]+ANCHORS[pivot]*delta[name]
            vec = edit.setdefault("offset_mm",{})
            if _same(needed,0):
                vec.pop(key,None)
            elif not _same(vec.get(key,0),needed):
                vec[key] = needed
            if not vec:
                del edit["offset_mm"]
        for (lo,hi),before in edges.items():
            plane = dict(parts=[lo,hi],before_mm=before,plane_mm=before+solved[lo]+delta[lo]/2)
            if mixed:
                plane["axis"] = axis
            planes.append(plane)
    return planes


def resolve(text,parts,request):
    """寸法は提案どおり。固定端から一意に決まる接合方向の移動量だけを補う。"""
    s = guard._simple(text)
    if not (_JOIN.search(s) or _ON.search(s)):
        return request,None
    if re.search(r"(?:隙間|すき間|すきま)[はをが]?(?:空けて|開けて|作って)|離して|浮かせて|接(?:合|触)しない",s):
        raise Hold("conflict","面を接したまま離すことはできません。")
    candidate = deepcopy(request)
    options = candidate["options"]
    edits = {e["part"]:e for e in options.get("edits",[options])}
    by_name = {p["part"]:p for p in parts}
    axis,order,links,mentions,aliases = _topology(s,by_name,edits)
    _dimensions(s,by_name,mentions,aliases,edits,links)
    fixed = _connections(s,axis,order,mentions,aliases,links)
    planes = _solve(s,by_name,order,links,fixed,mentions,aliases,edits)
    joint = dict(axis=axis,adjusted=request!=candidate)
    if len(planes)==1:
        joint.update(planes[0])
    else:
        joint.update(parts=order,planes=planes)
    return candidate,joint


def check(result,joint,*,saved=False):
    """利用するのは計画時の三角形か、_audit が GLB から読み直した三角形。"""
    data = result["audit"] if saved else result
    pairs = {frozenset(p["parts"]):p for p in data["assembly"]["pairs"]}
    table = data if saved else data["plan"]
    rows = {r["part"]:r for r in table.get("edits",[table])}
    measures = []
    planes = joint.get("planes",[joint])
    if not _connected(set(joint["parts"]),[p["parts"] for p in planes]):
        raise ValueError("接合する組が不足しています。")
    if not data["assembly"]["complete"]:
        raise ValueError("編集する部品と周りの部品の接触を全て確認できません。")
    for pair in pairs.values():
        before,after = pair["before"]["state"],pair["after"]["state"]
        if (before=="contact" and after!="contact") or (after=="crossing" and before!="crossing"):
            lo,hi = pair["parts"]
            raise ValueError(f"「{lo}」と「{hi}」の接触が変わります。部品と指定寸法を確認してください。")
    for plane in planes:
        lo,hi = plane["parts"]
        axis = plane.get("axis",joint["axis"])
        found = pairs.get(frozenset((lo,hi)))
        if not found or any(found[k]["state"]!="contact" for k in ("before","after")):
            raise ValueError(f"「{lo}」と「{hi}」の実際の面が変更前後とも接することを確認できません。")
        positions = []
        for name,side in ((lo,.5),(hi,-.5)):
            if name in table.get("preserved_parts",[]):
                continue
            row = rows[name]
            center = row["center_mm" if saved else "goal_center_mm"]
            size = row["actual_mm" if saved else "goal_mm"]
            positions.append(center[AXES.index(axis)]+side*size[axis])
        if (not positions
                or not all(math.isclose(p,plane["plane_mm"],rel_tol=0,abs_tol=.001) for p in positions)):
            raise ValueError(f"「{lo}」と「{hi}」の接合面の位置が指定した固定端と寸法に一致しません。")
        measures.append((plane,positions[0]))
    if saved:
        for plane,value in measures:
            plane["saved_mm"] = value
