"""対話から小物を下げるとき、希望量と置いたときの制約を区別する。"""
from copy import deepcopy
import math
from pathlib import Path
import re

from .compound import Hold
from .intent import UNITS


_BASE = re.compile(r"(?:底(?:面)?(?:より|から|の)?下(?:に|へ)?(?:は)?(?:出(?:ない|さない|さず)|はみ出さない)|"
                   r"底(?:面)?(?:より|から)(?:はみ出さない|はみ出ない|出さない|低くしない)|"
                   r"底(?:面)?(?:を|より)?(?:越えず|超えず|越えない|超えない)|"
                   r"(?:机|床|テーブル)(?:に|と)(?:めり込まない|食い込まない|ぶつからない))")
_FIXED = re.compile(r"きっちり|きっかり|ぴったり|厳密|正確に|厳守|(?:加減|調整|変更|妥協)(?:は)?(?:しない|せず|禁止|不可|なし)|"
                    r"(?:下げ幅|移動量|下降量|数値|指定量|mm|cm)(?:は|を|で)?(?:固定|そのまま|変えず|変えない)")
_ALLOW = re.compile(r"(?:調整|加減|減ら|変更)(?:して|し|しても|してくれても)?(?:構いません|かまいません|いい|良い|OK|よい|可)|"
                    r"(?:範囲|ところ|所)(?:内)?で(?:一番|最も|最大|できるだけ|なるべく)|"
                    r"(?:可能な|できる)(?:範囲で|だけ)(?:下げ|低く)|(?:範囲|ところ|所)までで(?:いい|よい)")
_OVER = (r"(?:下(?:に|へ)(?:はみ)?出(?:る|す|そうな)|底(?:面)?(?:を|から|より)(?:超え|越え|はみ出|出)(?:る|す|そうな))"
         r"(?:もの|物|部品|パーツ|方|ほう|側)(?:だけ|のみ)")
_STOP = re.compile(r"(?:底(?:面)?|床)(?:の(?:高さ|位置))?(?:まで)?で(?:止め|とめ|抑え|おさえ)(?!ない|ず)")
_PAIR = re.compile(r"どちらも|どっちも|両方(?:とも)?|双方(?:とも)?")
_ALL = re.compile(r"それぞれ|全て|すべて|"+_OVER)
_DOWN = re.compile(r"(?:(?:下(?:へ|に))(?P<a>\d+(?:\.\d+)?)(?P<u>mm|cm|m)|"
                   r"(?P<b>\d+(?:\.\d+)?)(?P<v>mm|cm|m)(?:だけ|ずつ)?(?:下げ|下へ|下に))")
_LISTED = re.compile(r"」?[をはも]?(?:きっちり|ぴったり|できれば)?(?P<b>\d+(?:\.\d+)?)(?P<v>mm|cm|m)[、,・]「?")
_EXCLUDE = re.compile(r"下げない|下げず|下に(?:は)?(?:ずらさない|移動しない)|下げるな(?:[。!]|$)")


def _bottom(part):
    return part["center_mm"][2]-part["size_mm"]["height"]/2


def _instructions(s,parts,targets,base):
    """依頼順と提案順が違っても、下降量・許可・固定を部品名で対応付ける。"""
    from .dialogue_guard import _part_names
    aliases = _part_names({},parts.values())
    names = "|".join(map(re.escape,sorted(aliases,key=len,reverse=True)))
    mentions = []
    for m in re.finditer(names,s):
        part = aliases[m[0]]
        if re.match(r"」?(?:の底|底面)",s[m.end():]):
            if part in targets or _bottom(parts[part])!=_bottom(base):
                raise Hold("needs_choice",f"指定の「{part}」の底と未編集部品の最低点が一致しません。基準を確認してください。")
            base = parts[part]
        else:
            mentions.append((m.start(),m.end(),part))
    single = next(iter(targets)) if len(targets)==1 else None
    moves = {}
    # 「Aを6mm、Bを下へ4mm」のような列挙は、末尾の動詞に連なる部分だけ補う。
    linked = False
    end = len(s)
    for start,after,part in reversed([(0,0,single),*mentions]):
        clause = s[after:end]
        end = start
        matches = list(_DOWN.finditer(clause))
        if linked and (quantity:=_LISTED.fullmatch(clause)):
            matches.append(quantity)
        linked = bool(matches)
        if not matches:
            continue
        if part is None or len(matches)!=1 or part in moves:
            raise Hold("needs_choice","部品ごとに下げたい量を1つずつ指定してください。")
        m = matches[0].groupdict()
        moves[part] = float(m.get("a") or m["b"])*UNITS[m.get("u") or m["v"]]
    if moves.keys()!=targets:
        raise Hold("mismatch","下降量を指定した部品と変更する部品が一致しません。")
    allowed,fixed = set(),set()
    unclear = "下げ幅を調整してよい部品と、指定量を守る部品を確認してください。"
    # 無主語の別文へ、直前の部品の許可を持ち越さない。
    scopes = [(0,{single} if single else set())]
    scopes.extend((start,{part}) for start,_,part in mentions)
    scopes.extend((m.start(),targets) for m in _ALL.finditer(s))
    scopes.extend((m.start(),targets if len(targets)==2 else set()) for m in _PAIR.finditer(s))
    scopes.extend((m.start(),set()) for m in re.finditer(r"[。!?]",s) if not single)
    scopes.sort(key=lambda x:x[0])
    for (start,scope),(end,_) in zip(scopes,scopes[1:]+[(len(s),set())]):
        clause = s[start:end]
        if _FIXED.search(clause):
            if not scope:
                raise Hold("needs_choice",unclear)
            fixed.update(scope)
        permit = _ALLOW.search(clause) or _STOP.search(clause)
        if not permit:
            continue
        # 「調整していいのはAだけ」の対象は直前の部品や「両方」とは異なる。
        tail = s[start+permit.end():]
        if tail.startswith("のは"):
            only = re.match(rf"のは「?({names})」?(?:だけ|のみ)",tail)
            if not only or aliases[only[1]] not in targets:
                raise Hold("needs_choice",unclear)
            scope = {aliases[only[1]]}
            fixed.update(targets-scope)
        if not scope:
            raise Hold("needs_choice",unclear)
        allowed.update(scope)
    return moves,allowed-fixed,base


def _fit(moving,base,wanted,shift,constrained,allowed):
    part = moving["part"]
    before = _bottom(moving)-_bottom(base)
    if not math.isfinite(wanted) or wanted<=0:
        raise Hold("needs_choice","下げる量は正の有限値で指定してください。")
    amount = wanted
    if constrained and wanted>before:
        if not allowed:
            raise Hold("needs_choice",f"「{part}」は希望の{wanted:g} mmでは底から出ます。下げ幅は最大{max(0,before):.3f} mmです。調整してよいですか？")
        # GLBの丸めで境界を越えないよう、下げ幅を0.001 mm単位で切り捨てる。
        amount = math.floor(before*1000)/1000
        if amount<=0:
            raise Hold("needs_choice","今の底面を保ったまま下げられる余地がありません。")
    if not any(math.isclose(-shift["z"],v,abs_tol=.001) for v in (amount,wanted)):
        raise Hold("mismatch",f"希望は{wanted:g} mm、底面の条件を適用した下降量は{amount:g} mmです。")
    return dict(part=part,base=base["part"],before_mm=before,requested_mm=wanted,
                applied_mm=amount,adjusted=amount!=wanted,constrained=constrained,
                predicted_gap_mm=before-amount)


def resolve(s,parts,request):
    """未編集部品の最低点を共通の基準にする。許可のある真下への移動だけを緩める。"""
    constrained = bool(_BASE.search(s) or _STOP.search(s))
    if _EXCLUDE.search(s):
        raise Hold("needs_choice","下げない指定があります。変更する方向を確認してください。")
    opts = request["options"]
    edits = opts.get("edits",[opts])
    if not _DOWN.search(s):
        if constrained:
            raise Hold("needs_choice","底面を守る部品と、それぞれの下降量を指定してください。")
        return request,None
    if not constrained and len(edits)>1:
        return request,None
    targets = {e["part"] for e in edits}
    by_name = {p["part"]:p for p in parts}
    others = [p for p in parts if p["part"] not in targets]
    if (not others or not targets<=by_name.keys() or
            any(set(e)-{"part","offset_mm","lock"} or set(e.get("offset_mm",{}))!={"z"} or
                e["offset_mm"]["z"]>=0 for e in edits)):
        if constrained:
            raise Hold("mismatch","基準を残し、指定した部品だけを下げる編集が必要です。")
        return request,None
    base = min(others,key=_bottom)
    moves,allowed,base = _instructions(s,by_name,targets,base)
    fits = [_fit(by_name[e["part"]],base,moves[e["part"]],e["offset_mm"],constrained,e["part"] in allowed)
            for e in edits]
    applied = deepcopy(request)
    changes = applied["options"]
    for change,fit in zip(changes.get("edits",[changes]),fits,strict=True):
        change["offset_mm"]["z"] = -fit["applied_mm"]
    return applied,fits[0] if len(fits)==1 else dict(parts=fits,adjusted=any(f["adjusted"] for f in fits))


def _saved_bottoms(out):
    from ..core.glb import Glb
    from ..core.coords import glb_to_skel,m_to_mm
    from . import _unique
    import json
    folder = Path(out)
    data = json.loads((folder/"model.json").read_bytes(),object_pairs_hook=_unique)
    glb = Glb(folder/"model.glb")
    heights = {}
    for part,mesh in zip(data["parts"],glb.j["meshes"],strict=True):
        if part["name"]!=mesh["name"] or mesh["name"] in heights:
            raise ValueError("保存した部品名が一致しません。")
        primitive, = mesh["primitives"]
        points = glb_to_skel(glb.acc(primitive["attributes"]["POSITION"]).astype(float))
        heights[part["name"]] = float(m_to_mm(points[:,2].min()))
        if not math.isfinite(heights[part["name"]]):
            raise ValueError("保存した部品の下端が有限値ではありません。")
    return heights


def _saved_gap(heights,fit):
    # 同じ底に置いた場合、移動前の座標と差分の加算で 10⁻¹⁶ mm 程度の残差が出る。
    gap = heights[fit["part"]]-heights[fit["base"]]
    return 0.0 if abs(gap)<1e-10 else gap


def assess(result,fit,out=None):
    """作品の採否を、操作の実行・再読込の成否と分ける。"""
    assembly = result.get("audit",{}).get("assembly",result.get("assembly",{}))
    reasons = list(result.get("issues",[]))
    if assembly.get("review"):
        reasons.extend(p["review"] for p in assembly["pairs"] if "review" in p)
        reasons.extend(p["reason"] for p in assembly.get("below_base",[]))
        if not assembly["complete"]:
            reasons.append("部品どうしの接触に未検査の組があります。")
    if fit:
        rows = fit.get("parts",[fit])
        if out is not None and result.get("checked"):
            try:
                heights = _saved_bottoms(out)
                moved = {row["part"] for row in rows}
                base = min(z for part,z in heights.items() if part not in moved)
                failures = []
                for row in rows:
                    row.pop("saved_gap_mm",None)
                    gap = _saved_gap(heights,row)
                    if (abs(heights[row["base"]]-base)>.001 or not math.isfinite(gap)
                            or abs(gap-row["predicted_gap_mm"])>.001):
                        failures.append(f"保存した「{row['part']}」の下端と計画が一致しません。")
                    elif row["constrained"] and gap<0:
                        failures.append(f"保存した「{row['part']}」が指定の底面より下に出ています。")
                    else:
                        row["saved_gap_mm"] = gap
                if failures:
                    raise ValueError("".join(failures))
            except (ValueError,KeyError,IndexError,OSError,TypeError,ArithmeticError) as exc:
                result["ok"] = False
                reasons.append("底面の再検査に失敗しました。"+str(exc))
        for row in rows:
            if row["predicted_gap_mm"]<0 and not assembly.get("below_base"):
                reasons.append(f"「{row['part']}」が底面より下に出ます。指定量は変更していません。")
    return dict(needs_review=bool(reasons or assembly.get("review") or not result.get("ok")),
                reasons=list(dict.fromkeys(reasons)))
