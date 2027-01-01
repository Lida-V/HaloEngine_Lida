"""AP01. AIの構造化指定と、寸法変更に限定した日本語を同じ要求へ変換する。"""
import math
import re
import unicodedata

AXES = ("depth", "width", "height")  # portable.views の正面は +X
LABELS = ("奥行き", "幅", "高さ")
VIEWS = ("正面", "斜め", "横", "後ろ")
METHODS = {"設計値": "design", "設計寸法": "design", "頂点": "mesh", "メッシュ": "mesh", "網目": "mesh"}
ALIAS = {"横幅":"幅", "横の長さ":"幅", "奥行":"奥行き", "斜め前":"斜め", "側面":"横", "背面":"後ろ",
         "ミリメートル":"mm", "センチメートル":"cm", "メートル":"m", "ミリ":"mm", "センチ":"cm"}
UNITS = {"mm":1, "cm":10, "m":1000}
FIELD = "奥行き|幅|高さ"
CHANGE = re.compile(rf"({FIELD})(?:だけ|のみ)?(?:を|は|に|の|=)?(\d+(?:\.\d+)?)(mm|cm|m)")
LOCK = re.compile(rf"((?:{FIELD}|色|材質)(?:(?:と|や|、|・|も|および)(?:{FIELD}|色|材質))*)(?:を|は|も)?(?:絶対に)?"
                  r"(?:そのまま|今のまま|元のまま|維持|固定|変えないで|変えない|変えず|変更しない|触らず)"
                  r"(?:がいいです|にしたまま|したまま|しつつ|のまま|して|にして)?")
FILLER = re.compile(r"この箱|箱|この小物|してください|ください|変更して|変更|調整して|にして|にする|にしたい|見せて|見たい|表示して|表示|から|だけ|のみ|つぎは|次は|今度は|やっぱり|[のにをとはで、。,.]")

_SIZE = r"\d+(?:\.\d+)?(?:mm|cm|m)"
_METHOD = "(?:"+"|".join(METHODS)+")"
_REVISION = re.compile(
    rf"(?P<axis>{FIELD})(?P<limit>だけ|のみ)?[をは]?{_SIZE}"
    rf"(?:に?(?:して)?[、。,]+(?:いや|いえ|訂正|やっぱり|やはり)|ではなく|じゃなく|"
    rf"にする(?:話|予定|案|指示)[はを](?:取り消して|撤回して|やめて)(?=[、。,]+(?P=axis)))"
    rf"[、。,]*(?:やっぱり|やはり)?(?:(?P=axis)[をは]?)?(?P<new>{_SIZE})")
_DEFERRED = re.compile(
    rf"({FIELD})(だけ|のみ)?[をは]?(?:変えたい|変更したい|調整したい)(?:です)?[、。,]+"
    rf"(?:({_METHOD})で(?:直す|変更する|調整する|編集する)(?:形|方法)で[、。,]*)?({_SIZE})")
_SHARED = re.compile(rf"((?:{FIELD})(?:(?:と|・|および)(?:{FIELD}))+)[はを]?(?:両方|どちらも|ともに|同じく)?({_SIZE})")


# 単体の箱に対する相対量。数値直後の「に」は絶対寸法なので含めない。
_DELTA = re.compile(
    rf"(?P<boundary>^|[、。,])(?:(?:この)?箱[はのを]?)?(?P<axis>奥行き?|横幅|幅|高さ)?"
    r"(?P<only>だけ|のみ)?[をは]?(?:今|現在|現状|元の寸法|いま)より"
    r"(?P<number>\d+(?:\.\d+)?)(?P<unit>mm|cm|m|ミリ|センチ)(?:だけ|分)?"
    r"(?P<direction>幅広に|幅狭に|広く|狭く|高く|低く|深く|浅く|増やす|減らす|増やして|減らして)"
    r"(?:して|し|する)?(?=[、。,]|$)")
_AXES_BY_WORD = {"幅広に":"幅","幅狭に":"幅","広く":"幅","狭く":"幅",
                 "高く":"高さ","低く":"高さ","深く":"奥行き","浅く":"奥行き"}


def box_dimensions(text,source):
    """「今より」の差分は同じ原本から絶対寸法に直す。固定・重複は通常の解析で検査。"""
    if "より" not in text or "箱" not in text or not _DELTA.search(text):
        return text
    if source is None:
        raise ValueError("相対寸法の計算には元の箱が必要です")
    from .direct import inspect_source
    sizes = inspect_source(source,"box.edit")["parts"][0]["size_mm"]

    def absolute(m):
        axis = ALIAS.get(m["axis"],m["axis"])
        inferred = _AXES_BY_WORD.get(m["direction"])
        if axis and inferred and axis!=inferred or not (axis or inferred):
            raise ValueError("増減する寸法と方向を確認してください")
        key = axis or inferred
        current = sizes[AXES[LABELS.index(key)]]
        amount = float(m["number"])*UNITS[ALIAS.get(m["unit"],m["unit"])]
        decrease = m["direction"] in ("幅狭に","狭く","低く","浅く","減らす","減らして")
        goal = current-amount if decrease else current+amount
        if not 0<goal<=1.e6 or math.isclose(current,goal,abs_tol=1.e-9,rel_tol=0):
            raise ValueError("箱の変更後の寸法と増減量を確認してください")
        return m["boundary"]+key+(m["only"] or "")+f"{goal:.10f}mm"

    return _DELTA.sub(absolute,text)


def _dimensions(s):
    """明示的な訂正と、同じ寸法を複数軸に指定した場合だけ省略を補う。"""
    if re.search(_SIZE+r"(?:から|以上|以下|未満|より|以内|まで|程度|くらい|ぐらい)",s):
        raise ValueError("範囲や元の寸法は指定できません。変更後の寸法を指定してください")
    s = _REVISION.sub(lambda m:m["axis"]+(m["limit"] or "")+m["new"],s)
    s = _DEFERRED.sub(lambda m:(m[3] or "")+m[1]+(m[2] or "")+m[4],s)
    s = _SHARED.sub(lambda m:"、".join(axis+m[2] for axis in re.findall(FIELD,m[1])),s)
    s = re.sub(rf"({_SIZE})に(?:できますか|してもらえますか|(?:揃え|そろえ|変え)られますか|変えて|直して|作り直して|調整して|変更したいです)\??(?=[、。,]|$)",r"\1にして",s)
    return s


def parse(text):
    if re.search(r"\d\s+\d",text):
        raise ValueError("数字の間に空白があります。寸法を確認してください")
    s = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text)).lower()
    s = re.sub("|".join(ALIAS), lambda m: ALIAS[m[0]], s.replace("奥行き","奥行"))
    s = _dimensions(s)
    # 消費できなかった語を黙って捨てない。否定・相対指定・用途の誤認を避ける。
    q = dict(target_mm={}, lock=[], views=[], method="auto")
    def protect(m):
        for field in re.findall(FIELD+"|色|材質", m[1]):
            q["lock"].append(AXES[LABELS.index(field)] if field in LABELS else "material")
        return ""
    s = LOCK.sub(protect, s)
    for m in CHANGE.finditer(s):
        axis = AXES[LABELS.index(m[1])]
        if axis in q["target_mm"]:
            raise ValueError("同じ寸法の指定が重複しています")
        q["target_mm"][axis] = float(m[2]) * UNITS[m[3]]
    if len(q["target_mm"]) > 1 and re.search(r"(だけ|のみ)", s):
        raise ValueError("変更する軸の指定が矛盾しています")
    s = CHANGE.sub("", s)
    for label, method in METHODS.items():
        if label in s:
            if q["method"] != "auto":
                raise ValueError("編集方法は一つに絞ってください")
            q["method"] = method
            s = s.replace(label, "")
    for view in VIEWS:
        if view in s:
            q["views"].append(view)
            s = s.replace(view, "")
    unknown = FILLER.sub("", s)
    if unknown:
        raise ValueError(f"解釈できない指定「{unknown}」。幅・高さ・奥行きを単位付きで指定してください")
    return q


def normalize(request):
    q = parse(request) if isinstance(request, str) else request
    if not isinstance(q, dict) or set(q) - {"target_mm","lock","views","method"}:
        raise ValueError("依頼には target_mm, lock, views, method が使えます")
    target = q.get("target_mm")
    if not isinstance(target, dict) or not target or set(target) - set(AXES):
        raise ValueError("幅を20cmに、または target_mm で width / height / depth を指定してください")
    for value in target.values():
        if type(value) not in (int, float) or not 0 < value <= 1e6 or not math.isfinite(value):
            raise ValueError("目標寸法は0より大きく100万mm以下の数値です")
    locks, views = q.get("lock", []), q.get("views", [])
    for items, valid in ((locks, AXES+("material",)), (views, VIEWS)):
        if not isinstance(items, list) or not all(x in valid for x in items):
            raise ValueError("指定できる項目は " + "・".join(valid))
    if set(target).intersection(locks):
        raise ValueError("同じ寸法の変更と固定は両立しません")
    method = q.get("method","auto")
    if method not in ("auto", "design", "mesh"):
        raise ValueError("編集方法は auto / design / mesh から指定してください")
    return dict(target_mm=target, lock=[k for k in (*AXES, "material") if k not in target],
                explicit_lock=locks, views=list(dict.fromkeys(views)) or ["正面","斜め"], method=method)
