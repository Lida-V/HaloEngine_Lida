# Copyright (c) 2026 Lida
"""髪を、どの方式で作るかを選ぶ所。方式は2つ。作り始めに選び、途中でも替えられる。

  python -m halo hair --ways                                    2つの方式のメリット・デメリットと、選び方
  python -m halo hair projects/lida --ways                       それに加えて、今の髪がどちらの方式か・今の髪で作れる髪型
  python -m halo hair projects/lida --style 姫カット --way VHBM     方式を選んで、見本から作り始める
  python -m halo hair projects/lida --way VHBM                   今の髪の方式を替える（見た目は変わらない。--undo 1 で戻る）

{"op":"way","to":"VHBM"}   今の髪を、結べる髪にする（見た目は変わらない）
{"op":"way","to":"固定"}    今の形のまま、結ぶ仕組みを外す。結んでいる髪は、結んだ形で固まる"""
import copy, json

FIXED, VHBM = "固定", "VHBM"
NAMES = {"固定": FIXED, "ワイヤーメッシュ": FIXED, "ワイヤーメッシュ方式": FIXED, "ワイヤー": FIXED, "fixed": FIXED, "wire": FIXED, "wiremesh": FIXED, "vhbm": VHBM, "仮想理美容": VHBM, "結べる": VHBM, "結ぶ": "結ぶ", "tie": "結ぶ", "下ろす": "下ろす", "untie": "下ろす"}
GUIDE = {
    FIXED: {
        "方式": "ワイヤーメッシュ方式（固定）",
        "作り方": "束を1本ずつ、線（中心や縁）と幅で書き、面を張る。今見えている形を、そのまま作る",
        "メリット": ["設定画の形に、束ごとに合わせられる。絵にいちばん近づく", "短い髪・はね毛・団子・三つ編みを含めて、どんな髪型も作れる", "設定画から、束の下書きを自動で起こせる（--learn）", "直した束だけが動き、ほかの束は変わらない"],
        "デメリット": ["束が頭の途中から始まるので、そのままでは結べない・ほどけない", "別の髪型にするたびに、束を作り直す", "同じキャラクターの「結んだ姿」と「下ろした姿」で、髪の長さや量がそろわない"],
        "向いている髪": ["ショートボブ・ウルフなどの短い髪", "髪型が1つに決まっているキャラクター", "三つ編み・編み込み・飾りの多い髪"]},
    VHBM: {
        "方式": "VHBM（既成毛髪構造基盤型・仮想理美容モデリング法）",
        "作り方": "根元から毛先まで通した髪を用意し、美容師の手順で、結ぶ・丸める・切る・ほどく",
        "メリット": ["ポニーテール・ツインテール・低い結び・お団子を、名前だけで何度でも替えられる（--arrange）", "ほどくと、結ぶ前の形へ完全に戻る", "どの髪型でも、髪の長さと色が同じまま続く", "結び目の高さ・尾の太さ・お団子の大きさを、あとから変えられる", "尾の揺れも、自動で付け直す"],
        "デメリット": ["結べるだけの長さが要る。短い髪では、作れる髪型が減る", "結んだ所は絵から写さず計算で作るので、設定画の細かい筋やはね毛に合わせるには、手直しが要る", "結んだ束への手直しは、結び直すと消える", "三つ編みにする手順は、まだない"],
        "向いている髪": ["肩より長い髪", "場面や衣装で髪型を替えるキャラクター", "結んだ姿と下ろした姿の両方が要るとき"]},
}
BOTH = "どちらか迷ったら、固定で設定画に合わせて仕上げ、そのあと --way VHBM で結べる髪にする。見た目は変わらず、両方のメリットが使える（リダの髪はこの作り方）"


def norm(way):
    """方式の呼び名をそろえる。None はそのまま"""
    if way is None: return None
    w = NAMES.get(str(way).strip()) or NAMES.get(str(way).strip().lower())
    if w is None: raise ValueError(f"髪の方式は「固定」（ワイヤーメッシュ方式）か「VHBM」です（今は {way!r}）。結んだ髪の見本では「結ぶ」「下ろす」も選べます。違いは halo hair --ways")
    return w


def route(name):
    """見本を VHBM で作る道：「結ぶ」（結んだ見本を、通しの束で結び直す）・「下ろす髪」（固定で作ってから、結べる髪にする）。できないときは (None, 理由)"""
    from . import styles
    from .learn import RECIPES
    t = styles.find(name); f = RECIPES / f"{t['name']}.json"; M = {l.get("make") for l in json.loads(f.read_text("utf8"))["leaves"]} if f.is_file() else set(); fit = next((q for q in t["ops"] if q["op"] == "fit"), {})
    if "tube" in M and M & {"slick", "combed"}: return "結ぶ", ""
    if fit.get("knots") or any(q["op"] in ("hang", "bun", "drill", "tail", "gathered") for q in t["ops"]): return None, "編んだ形・丸めた形を絵から起こした見本で、通しの束に戻せない"
    return "下ろす髪", ""


def now(doc):
    """(方式, 結んでいるか)"""
    R = doc.get("rest") or {}; B = [l for l in doc.get("locks", []) if "born" in l]; return (VHBM if R or B else FIXED), any("tie" in l["way"] for l in B)


def able(doc, hair):
    """この髪で作れる髪型 {名前: "作れる" か理由}。髪は変えない"""
    from . import arrange
    out = {}
    for n in arrange.STYLES:
        try: arrange.run(copy.deepcopy(doc), {"op": "arrange", "style": n}, hair); out[n] = "作れる"
        except ValueError as e: out[n] = "作れない：" + str(e).split("（")[0]
    return out


def run(doc, q, hair):
    """{"op":"way","to":…}"""
    from . import strands
    x = set(q) - {"op", "to", "note"}
    if x or "to" not in q: raise ValueError('way は {"op":"way","to":"VHBM"} か {"op":"way","to":"固定"} です' + (f"（知らない項目：{'、'.join(sorted(x))}）" if x else ""))
    to = norm(q["to"]); way, tied = now(doc)
    if to not in GUIDE: raise ValueError(f"今の髪を{to}のは --arrange です（例 --arrange お団子、--arrange 下ろす）。--way で替えられるのは、方式の 固定 と VHBM です")
    if not doc["locks"]: raise ValueError("髪の束が1つもありません。先に --style か --learn で髪を作ってください")
    if to == way: return {"方式": GUIDE[to]["方式"], "変化": "もうこの方式です", **({"作れる髪型": able(doc, hair)} if to == VHBM else {})}
    if to == VHBM:
        new = copy.deepcopy(doc); strands.rest(new, {"op": "rest"}, hair); a = able(new, hair)
        if "作れる" not in a.values(): raise ValueError("この髪は、VHBM にできません。どの髪型も結べる長さがありません（" + next(iter(a.values())) + "）。固定のまま使ってください")
        doc.clear(); doc.update(new); return {"方式": GUIDE[VHBM]["方式"], "見た目": "変わらない", "作れる髪型": a, "次に": "--arrange お団子 のように、名前だけで結べます"}
    for l in doc["locks"]:
        if "born" in l: [l.pop(k, None) for k in ("born", "length", "way")]
    doc.pop("rest", None); return {"方式": GUIDE[FIXED]["方式"], "見た目": "変わらない" + ("（結んだ形のまま固めた。ほどけなくなる）" if tied else ""), "次に": "--undo 1 で、結べる髪に戻せます"}


def style(doc, q, hair):
    """見本から作る。way に方式を書ける"""
    from . import strands, styles
    w = norm(q.get("way")); q = {k: v for k, v in q.items() if k != "way"}; extra = {}; new = {k: copy.deepcopy(v) for k, v in doc.items() if k not in ("rest", "view")}      # 前の髪の、結ぶための記録と向きの補正は引き継がない（残すと、新しい髪を前の髪の長さで結ぼうとする）
    if w == VHBM:
        how, why = route(q.get("name"))
        if how is None: raise ValueError(f"見本「{q['name']}」は、VHBM で作れません：{why}。--way 固定 で作ってください")
        r = styles.apply(new, {**q, **({"way": "結ぶ"} if how == "結ぶ" else {})}, hair)
        if how != "結ぶ": extra = {k: v for k, v in run(new, {"op": "way", "to": VHBM}, hair).items() if k == "作れる髪型"}
    else: r = styles.apply(new, {**q, **({"way": w} if w else {})}, hair)
    doc.clear(); doc.update(new); return {**r, "方式": GUIDE[now(doc)[0]]["方式"], **extra, **({"案内": tip()} if w is None else {})}


def put(project, **q):
    """設定画のシートが無い作品へ、方式を選んで見本を付ける。シートがあれば None（髪の作業台で付ける）"""
    from . import styles
    from .data import load, save
    from .desk import _bare
    from .versions import _base
    from pathlib import Path
    w = norm(q.get("way")); how = None
    if w == VHBM:
        how, why = route(q["name"])
        if how is None: raise ValueError(f"見本「{q['name']}」は、VHBM で作れません：{why}。--way 固定 で作ってください")
    r = styles.put(project, **{**q, "way": "結ぶ" if how == "結ぶ" else None if w == VHBM else w})
    if r is None: return None
    f = Path(r["書いた所"]); d = load(f)
    if how == "下ろす髪": h = _bare(_base(f.parent)); h.C = h.head.C; r["作れる髪型"] = run(d, {"op": "way", "to": VHBM}, h)["作れる髪型"]; save(f, d)
    return {**r, "方式": GUIDE[now(d)[0]]["方式"], **({"案内": tip()} if w is None else {})}


def tip(): return "方式を書かなかったので、固定（ワイヤーメッシュ方式）で作った。結ぶ・ほどく髪にするなら --way VHBM。メリット・デメリットは --ways"


def guide(project=None):
    """作り始めに読む案内"""
    from . import styles
    from .data import load
    T = styles.files(); can = {n: route(n) for n in T}; out = {"髪の方式": [{"選ぶ名前": k, **v} for k, v in GUIDE.items()], "迷ったら": BOTH,
           "選び方": {"見本から作る": "halo hair 作品 --style 名前 --way 固定 ／ VHBM", "設定画から作る": "halo hair --learn 名前 --art 絵.png で見本にしてから、上と同じ（絵から起こすのは固定。付けるときに VHBM を選べる）", "今の髪の方式を替える": "halo hair 作品 --way VHBM ／ 固定（見た目は変わらない）"},
           "見本": {"どちらでも作れる": [n for n in T if can[n][0]], "固定だけ": {n: can[n][1] for n in T if not can[n][0]}}}
    if project:
        from .build import Hair
        from .versions import _base, _home
        f = _home(project); h = Hair(_base(f), load(f / "hair.json")); d = h.doc; way, tied = now(d); e = copy.deepcopy(d)
        if way == FIXED:
            try: a = run(e, {"op": "way", "to": VHBM}, h)["作れる髪型"]; say = "VHBM に替えられます（--way VHBM）"
            except ValueError as x: a, say = {}, str(x)
        else: a, say = able(e, h), "結んだ形です。--arrange 下ろす で戻せます" if tied else "--arrange 名前 で結べます"
        out = {"今の髪": {"作品": str(project), "方式": GUIDE[way]["方式"], "結んでいる": tied, "できること": say, **({"作れる髪型": a} if a else {})}, **out}
    return out
