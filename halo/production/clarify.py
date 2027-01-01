"""制作前の一問一答。元の指示を保持し、回答欄だけを補って再解釈する。"""
from hashlib import sha256
import json
from pathlib import Path
import re
import unicodedata

# 試しの値は文法と操作の照合にだけ使い、計画や実行引数として返さない。
_HAND = re.compile(r"片手(?=を[振ふ]|で(?:手を[振ふ]|挨拶|手振り|バイバイ|ばいばい))")
_ASK_HAND = re.compile(r"[。！!、,]\s*(?:どっち|どちら)の手(?:にする|を振る|を使う)か[はを]?"
                       r"(?:作る前に|制作前に|実行前に|先に)?(?:私に)?(?:聞いて|確認して)(?:ね|ください)?[。！!\s]*$")
_AMOUNT = re.compile(r"少しだけ|少し|ちょっと|何ミリか|数ミリ")
_FIELDS = {
    "hand": (_HAND, "右手", ("actor.motion","motion.edit","actor.gesture"),
             "振る手は右手と左手のどちらですか？", ["右手","左手"]),
    "distance": (_AMOUNT, "1mm", ("model.edit",),
                 "どのくらい動かしますか？　単位を付けてください。", ["3mm","0.5cm"]),
}


def _resolve(text,field,value):
    # 原文には確認依頼も保存。回答で解決する手の質問が末尾にある場合だけ除く。
    if field=="hand":
        text = _ASK_HAND.sub("",text)
    return _FIELDS[field][0].sub(value,text,count=1)


def _pending(source,text):
    from . import routing,direct
    if not source or not isinstance(text,str) or not 0<len(text)<=1000:
        return None
    path = Path(source)
    if path.is_dir():
        path /= "project.json"
    if not path.is_file() or path.suffix.lower()!=".json":
        return None
    slots = [field for field,(pattern,*_) in _FIELDS.items() for _ in pattern.finditer(text)]
    if len(slots)!=1:
        return None
    field = slots[0]
    _,probe,ops,question,examples = _FIELDS[field]
    # 「少し」を目標寸法や倍率と解釈しない。明示された方向の移動だけを対象にする。
    if field=="distance" and not re.search(r"(?:上げ|下げ|ずら|動か|移動|寄せ|移し)",text):
        return None
    choice = routing.identify(_resolve(text,field,probe),source)
    if not choice or choice.operation not in ops:
        return None
    if field=="distance" and not choice.request.get("offset_mm"):
        return None
    state = direct.inspect_source(source,choice.operation)
    from ..identity import is_lida
    if choice.named and not is_lida(path):
        return None
    item = dict(version=1,query=text,field=field,operation=choice.operation,
                source=str(path.resolve()),source_sha256=sha256(path.read_bytes()).hexdigest())
    item["id"] = sha256(json.dumps(item,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    return dict(item,question=question,examples=examples)


def offer(result,source,text):
    """入力を照合できなければ元の停止理由を残す。"""
    selection = result["selection"]
    if selection.get("reason_code") not in (None,"invalid_request","needs_choice"):
        return result
    try:
        state = _pending(source,text)
    except (ValueError,TypeError,KeyError,IndexError,OSError,RuntimeError,ArithmeticError,AttributeError):
        return result
    if state:
        result["clarification"] = state
        result["answer_template"] = ["produce",str(source),"--request","<検索結果JSON>",
                                     "--answer","<回答>","--plan"]
        selection.update(status="blocked",reason_code="needs_choice",reason=state["question"])
        result["recommended"] = None
    return result


def _value(field,answer):
    if not isinstance(answer,str) or not 0<len(answer)<=96:
        raise ValueError("質問への回答だけを指定してください")
    s = unicodedata.normalize("NFKC",answer).strip().rstrip("!。")
    if re.fullmatch(r"(?:やめる|やめて|キャンセル|取り消し|中止|保留|まだ決めない)(?:で|します)?",s):
        raise ValueError("回答が保留または取消のため、制作を開始しません")
    end = r"(?:で(?:お願い(?:します)?)?|にして(?:ください)?|です|を使って)?"
    if field=="hand":
        match = re.fullmatch(r"([左右])手?"+end,s)
        if match:
            return match[1]+"手"
    else:
        match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(mm|cm|m|ミリ(?:メートル)?|センチ(?:メートル)?)"+end,s)
        if match and float(match[1])>0:
            return match[1]+match[2]
    raise ValueError(_FIELDS[field][3]+" 追加の変更は別の依頼で指定してください。")


def resume(source,state,answer,*,out=None,preview=False):
    """保存結果のコマンド列や計画を実行せず、確認時の原文と現在の原本から計画する。"""
    from . import routing
    if not isinstance(state,dict) or not state.get("id") or not isinstance(state.get("query"),str):
        raise ValueError("質問を含む --find の検索結果を指定してください")
    text = state["query"]
    current = _pending(source,text)
    if not current or current!=state:
        raise ValueError("原本・依頼・質問が変わりました。--find で検索し直してください")
    field = current["field"]
    value = _value(field,answer)
    resolved = _resolve(text,field,value)
    choice = routing.identify(resolved,source)
    if not choice or choice.operation!=current["operation"]:
        raise ValueError("回答後に制作方法が変わりました。元の依頼を確認してください")
    result = routing.invoke(source,choice,out,preview=preview)
    result["clarified"] = dict(id=current["id"],query=text,field=field,value=value,resolved=resolved)
    return result
