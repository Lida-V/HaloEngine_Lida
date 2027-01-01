# Copyright (c) 2026 Lida
"""髪の設計値（作品の hair.json）。読み込み・検査・頭が変わったときの合わせ直し。

位置は mm。原点は頭の中心（目印 head_center）、x 前・y 本人の左・z 上。根元 → 毛先の順。

{"format": "halo-hair", "version": 1, "color": {"root": "#c9c2ce", "tip": "#ece9ec"}, "head": {…作った時の頭の面。save が書く…},
 "locks": [
  {"id": "前髪 左外", "kind": "lock", "zone": "A", "level": "large", "order": 1, "points": [[x,y,z],…], "width": [mm,…], "thick": 9, "mirror": false},
  {"id": "前髪 左外 細1", "parent": "前髪 左外", "u": [.12,.34], "t": [.18,1], "move": [[0,0,0],[0,-7,12]]},
  {"id": "覆い", "kind": "sheet", "zone": "C1", "lines": [[[x,y,z],…],…], "split": 1, "groove": 1.5},
  {"id": "編み込み", "kind": "braid", "points": […], "width": 31, "turns": 3.3, "mirror": true}]}

kind   lock 房（中心線＋幅）／ sheet 面（流れの線を並べて張る。線の所が溝、split から先は房に分かれる）／ leaf 手本の絵から起こした束（流れの線 lines を、片方の縁から反対の縁まで並べる。毛先は細くとじる。pic に絵の場所を書くと、線・影・つやを絵から写す）／ braid 編み込み／ panel 束（幅のある面。谷が走り、毛先が何本もの爪に割れる。項目は panel.py）
parent を書くと子の束。親の横の u（0〜1）、根元からの t（0〜1）の範囲に沿い、move（mm）だけずれる。親を動かすと付いて行く
zone   A 前髪・B こめかみ・C1 頭頂の覆い・C2 後ろの中段・D うなじ      level large・mid・small（輪郭線の太さが変わる）
sink   根元から 0〜0.6 の割合を、頭の面から under（mm）の深さへ沈める。覆いの下へ入れるときは、覆いの厚みの分だけ under を大きくする
root   房の付け根の形。round 丸い（既定）・point 細くとがる（子の束の既定）・flat 平らな切り口。round と point は厚みも薄くなり、下の面になじむ
weave  編み込みの作り。leaf（既定）か plait（3本の房が上下を入れ替わりながら通る）。plait の turns は1本の房が左右を往復する回数、relief は毛筋の深さ mm、taper は両端の細る割合
ease   0〜1（既定 0）。面（sheet）の裏側の、溝の始まり方。0 は、割れ始め（split）の高さで全部の溝が一度に始まる。0.6 なら、溝ごとに始まりをずらし、すき間・厚み・面の向きを、割れた長さの6割かけてゆっくり変える。
       体から離れて内側が見える長い髪に書く。表側の形・毛先・点の数は変わらない
seam   根元から 0〜1 の割合まで、隣の束との境に輪郭線を出さない（外形の線は残る）。境を淡い影で見せたい前髪などに
shade  0〜1。首の後ろや重なりの下など、奥まった束を影の色（paint の recess）へ沈める。束（panel）と編み込みは負も書け、paint の form で、かぶりの影に入った生え際などを明るく戻す
cast   0〜1（既定 1）。paint の form で、上に重なる束の影をこの束へ描く濃さ。揺れて離れる束の下では、影だけが残って斑に見えるので弱める
thin   網目の段を要る所だけ残す（設計値のいちばん外の項目。既定 0 は全部の段を残す）。省いても形が動かないと認める mm。0.15 が目安（thin.py）
volume 髪全体のかさ（設計値のいちばん外の項目。既定 1）。頭の骨格から浮いている分を、この倍率にする。元の点は変えずに、組む時だけ掛ける。肩から下へ行くほど効きを弱める
sway   揺れの骨（設計値のいちばん外の項目）。どの束を、どの高さから、何列・何節で揺らすか（項目は sway.py）
view   見る向きごとの寄せ（設計値のいちばん外の項目）。斜めから見たときだけ、前髪の先などを手前の頬の側へ回す（項目は around.py）
edit   点の直接編集 [{"at": [t, u], "by": [前, 左, 上] mm, "r": [t の幅, u の幅]}, …]。組んだ後の点を、at のまわりだけなだらかに動かす。どの種類の束にも書ける（編み込みは "piece" に葉の番号も）
over   重なりの順 ["前髪 中", …]（束（panel）だけ。名前の頭で、先に書いた束を指す）。頭のまわりで、書いた束の面より必ず外に来るように押し出す。隣どうしの束が食い込んで、縁がちぎれて見えるのを防ぐ
on     付け根を載せる束の id（先に書いた物）。sink の範囲が、頭でなくその束の表面＋under（mm、負なら中）に沿い、そこから生えて見える"""
import copy, json
from pathlib import Path
import numpy as np
ZONES = dict(A="前髪", B="こめかみ", C1="頭頂の覆い", C2="後ろの中段", D="うなじ")
LEVELS = ("large", "mid", "small")
SECTIONS = dict(flat=(1.25, .75), round=(1., 0.), edge=(1.9, .75), hug=(1.25, 2.3))      # ふちの薄さ、頭の丸みへの沿い。hug は断面を深く丸め、両端を頭の側へ回り込ませる（顔のわきを包む横髪）
# 名前: (下限, 上限, 既定)。数1つで書く項目
NUM = {"lock": dict(crease=(0, 6, 0), order=(-20, 20, 0), sink=(0, .6, .2), under=(-20, 80, 3.5), groove=(0, .6, .16), thick=(.2, 60, None), twist=(-720, 720, 0), seam=(0, 1, 0), shade=(0, 1, 0), cast=(0, 1, 1)),
       "child": dict(order=(-20, 20, 2), sink=(0, .6, 0), under=(-20, 80, 3.5), groove=(0, .6, .05), thick=(.2, 60, None), twist=(-720, 720, 0), scale=(.05, 5, 1), seam=(0, 1, 0), shade=(0, 1, 0), cast=(0, 1, 1)),
       "panel": dict(order=(-20, 20, 0), sink=(0, .6, .06), under=(-20, 80, 1), thick=(.4, 40, 4), twist=(-720, 720, 0), seam=(0, 1, 0), shade=(-1, 1, 0), cast=(0, 1, 1), relief=(0, 12, 2.2), bulge=(-10, 30, 2), tuck=(0, 20, 2), taper=(0, 1, .55), fork=(0, .95, .7), lead=(0, 1, .3), round=(0, 1, 0), rows=(24, 400, 68), clear=(-1, 1, 0), cel=(0, 1, 0)),
       "sheet": dict(order=(-20, 20, 0), flat=(0, 1, 0), sink=(0, .6, 0), groove=(0, 10, 1.2), thick=(.5, 40, 4), split=(0, 1, 1), ease=(0, 1, 0), bulge=(0, 20, 1.5), seam=(0, 1, 0), shade=(0, 1, 0), cast=(0, 1, 1)),
       "leaf": dict(order=(-20, 20, 0), thick=(.4, 40, 3.5), bulge=(-10, 30, 1.6), tuck=(0, 20, 1.2), relief=(0, 8, 1.), sink=(0, .6, 0), seam=(0, 1, 0), shade=(-1, 1, 0), cast=(0, 1, 1), rows=(16, 200, 44), clear=(-1, 1, 0), soft=(0, 1, .7), flat=(0, 1, 0), face=(-1, 1, 0), calm=(0, 1, 0), carve=(0, 12, 0), grain=(0, 60, 0), bake=(0, .6, .33), lit=(0, 5, 1.8), body=(0, 1.5, 0), swell=(0, .95, .15), fin=(-1, 1, 0)),
       "braid": dict(order=(-20, 20, 0), width=(4, 120, 31), turns=(.5, 40, 3.3), relief=(0, 8, 0), taper=(0, .5, .12), seam=(0, 1, 0), shade=(-1, 1, 0), cast=(0, 1, 1))}
LISTS = {"lock": {"points", "width", "thick", "twist"}, "child": {"u", "t", "move", "thick", "twist"}, "sheet": {"lines", "tips"}, "leaf": {"lines", "pic", "to"}, "braid": {"points"}, "panel": {"points", "width", "twist", "arc", "ribs", "cuts", "tips", "drift", "over"}}
WORDS = {"id", "kind", "zone", "level", "mirror", "section", "parent", "closed", "note", "from", "root", "on", "edit", "weave", "dye", "born", "length", "way"}      # born・length・way は、結ぶ作り方の束が持つ、根元・長さ・今の形（strands.py）
ROOTS = ("round", "point", "flat")


def kind(q): return "child" if q.get("parent") else q.get("kind", "lock")


def _num(v, lo, hi, w):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v) or not lo <= v <= hi: raise ValueError(f"{w} は {lo}〜{hi} の数で書いてください（今は {v!r}）")
    return v


def _pts(v, w, least=2):
    try: P = np.asarray(v, float)
    except Exception: raise ValueError(f"{w} は [x,y,z] の並びです") from None
    if P.ndim != 2 or P.shape[1] != 3 or len(P) < least or not np.isfinite(P).all(): raise ValueError(f"{w} は [x,y,z] が {least} 点以上要ります")
    if np.abs(P).max() > 3000: raise ValueError(f"{w} が 3 m を超えています。単位は mm です")
    if (np.linalg.norm(np.diff(P, axis=0), axis=1) < .05).any(): raise ValueError(f"{w} に、ほぼ同じ位置の続いた点があります")
    return P


def normalize(doc):
    """検査して既定値を埋めた写しを返す。間違いは、場所つきの ValueError"""
    d = copy.deepcopy(doc); x = set(d) - {"format", "version", "seed", "color", "paint", "head", "locks", "note", "volume", "sway", "thin", "view", "rest"}
    if x: raise ValueError(f"hair.json に知らない項目があります：{'、'.join(sorted(x))}")
    if d.get("format") != "halo-hair" or d.get("version") != 1: raise ValueError('hair.json の format は "halo-hair"、version は 1 です')
    v = d.get("volume", 1.)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not .2 <= v <= 2: raise ValueError(f"hair.json の volume は 0.2〜2 の数です（今は {v!r}）")
    v = d.get("thin", 0)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not (v == 0 or .02 <= v <= 2): raise ValueError(f"hair.json の thin は 0（段を抜かない）か 0.02〜2 mm です（今は {v!r}）")
    from .paint import check; check(d.get("paint")); d.setdefault("seed", 1); d["color"] = {"root": "#c9c2ce", "tip": "#ece9ec", **d.get("color", {})}; seen = {}
    for i, q in enumerate(d.setdefault("locks", [])):
        w = f"locks[{i}]"; n = q.get("id")
        if not isinstance(n, str) or not n.strip() or n in seen: raise ValueError(f"{w}.id は、重ならない名前にしてください（今は {n!r}）")
        w = f"locks[{i}]「{n}」"; k = kind(q)
        if k not in NUM: raise ValueError(f"{w}.kind は lock・sheet・braid・panel・leaf のどれかです")
        x = set(q) - WORDS - set(NUM[k]) - LISTS[k]
        if x: raise ValueError(f"{w} に知らない項目があります：{'、'.join(sorted(x))}（{k} で使えるのは {'、'.join(sorted(set(NUM[k]) | LISTS[k]))}）")
        if k == "child":
            p = seen.get(q["parent"])
            if p is None: raise ValueError(f"{w}.parent「{q['parent']}」がありません。親を先に書いてください")
            if kind(p) == "braid": raise ValueError(f"{w}：編み込みは親にできません")
            q.setdefault("zone", p["zone"]); q.setdefault("mirror", p["mirror"])
            if q["mirror"] != p["mirror"]: raise ValueError(f"{w}.mirror は親とそろえてください")
        q.setdefault("zone", "A"); q.setdefault("level", "small" if k == "child" else "large"); q.setdefault("mirror", False); q.setdefault("section", "flat")
        for a, ok in (("zone", ZONES), ("level", LEVELS), ("section", SECTIONS)):
            if q[a] not in ok: raise ValueError(f"{w}.{a} は {'・'.join(ok)} のどれかです（今は {q[a]!r}）")
        if k in ("lock", "child"):
            q.setdefault("root", "point" if k == "child" else "round")
            if q["root"] not in ROOTS: raise ValueError(f"{w}.root は {'・'.join(ROOTS)} のどれかです（今は {q['root']!r}）")
            if q.get("on") is not None and q["on"] not in seen: raise ValueError(f"{w}.on「{q['on']}」がありません。載せる先の束を先に書いてください")
        elif k == "panel":
            q.setdefault("root", "round")
            if q["root"] not in ROOTS or q.get("on"): raise ValueError(f"{w}：panel の root は {'・'.join(ROOTS)} のどれかで、on は使えません")
            _panel(q, w); o = q.get("over")
            if o is not None and (not isinstance(o, list) or not all(isinstance(x, str) and x and any(k.startswith(x) for k in seen) for x in o)): raise ValueError(f"{w}.over は、先に書いた束の名前の頭を並べてください（今は {o!r}）")
        elif {"root", "on"} & set(q): raise ValueError(f"{w}：root と on は房に使う項目です")
        if "weave" in q and (k != "braid" or q["weave"] not in ("leaf", "plait")): raise ValueError(f'{w}.weave は、編み込みに "leaf"（葉を重ねた形）か "plait"（3本の房を本当に編む）で書きます')
        if q.get("dye") is not None:
            from .paint import dyes
            try: dyes(q["dye"])
            except Exception: raise ValueError(f'{w}.dye は、この束だけの色 "#rrggbb" か、根元 0〜毛先 1 の色の並び [[0, "#f2cfa4"], [1, "#c43a4a"]] です（今は {q["dye"]!r}）') from None
        if not isinstance(q["mirror"], bool): raise ValueError(f"{w}.mirror は true か false です")
        for a, (lo, hi, de) in NUM[k].items():
            v = q.setdefault(a, de)
            if v is None or isinstance(v, list) and a in LISTS[k]: continue
            _num(v, lo, hi, f"{w}.{a}")
        if not isinstance(q["order"], int): raise ValueError(f"{w}.order は整数です")
        if k in ("lock", "braid", "panel"): n_ = len(_pts(q.get("points", []), f"{w}.points"))
        if k in ("lock", "panel"):
            for a, lo, hi in (("width", 0, 400), ("thick", 0, 60), ("twist", -720, 720), ("arc", -60, 120)):
                v = q.get(a)
                if a == "width" and v is None: raise ValueError(f"{w}.width（点ごとの幅 mm）がありません")
                if isinstance(v, list):
                    if len(v) != n_: raise ValueError(f"{w}.{a} は点と同じ {n_} 個にしてください（今は {len(v)} 個）")
                    [_num(z, lo, hi, f"{w}.{a}[{j}]") for j, z in enumerate(v)]
                elif v is not None: _num(v, lo, hi, f"{w}.{a}")
        if k == "child":
            for a, de in (("u", [.3, .7]), ("t", [.2, 1.])):
                v = q.setdefault(a, de)
                if not isinstance(v, list) or len(v) != 2 or not 0 <= v[0] < v[1] <= 1: raise ValueError(f"{w}.{a} は 0〜1 の [始まり, 終わり] です")
            if "move" in q: _pts(np.asarray(q["move"], float) + np.arange(len(q["move"]))[:, None] * 1., f"{w}.move", 1)
        if k == "leaf":
            L = q.get("lines"); g = q.get("pic")
            if not isinstance(L, list) or len(L) < 3 or len({len(l) for l in L}) != 1: raise ValueError(f"{w}.lines は、同じ点数の流れの線を3本以上並べてください")
            for j, l in enumerate(L): _pts(l, f"{w}.lines[{j}]", 4)
            if g is not None and (set(g) - {"both"} != {"sheet", "row", "view", "L", "R"} or np.shape(g["L"]) != np.shape(g["R"]) or np.ndim(g["L"]) != 2): raise ValueError(f'{w}.pic は {{"sheet","row","view","L","R"}} です')
        if k == "sheet":
            L = q.get("lines")
            if not isinstance(L, list) or len(L) < 2: raise ValueError(f"{w}.lines は、流れの線を2本以上並べてください")
            for j, l in enumerate(L): _pts(l, f"{w}.lines[{j}]")
            s = len(L) - (0 if q.setdefault("closed", False) else 1); v = q.get("tips")
            if v is not None and (not isinstance(v, list) or len(v) != s or not all(isinstance(z, (int, float)) and .2 <= z <= 1 for z in v)): raise ValueError(f"{w}.tips は、分かれる房ごとの長さ 0.2〜1 を {s} 個並べてください")
        for j, e in enumerate(q.get("edit") or []):
            ok = isinstance(e, dict) and not set(e) - {"at", "by", "r", "piece", "note"} and np.shape(e.get("at")) == (2,) and np.shape(e.get("by")) == (3,) and np.shape(e.get("r", [.1, .3])) == (2,) and min(e.get("r", [1])) > 0 and np.abs(e["by"]).max() <= 200
            if not ok: raise ValueError(f'{w}.edit[{j}] は {{"at": [t, u], "by": [前, 左, 上] mm, "r": [t の幅, u の幅]}} です（今は {e!r}）')
        seen[n] = q
    if d.get("sway"): from .sway import check as swings; d["sway"] = swings(d["sway"], list(seen))
    if d.get("view"): from .around import check as turns; d["view"] = turns(d["view"], list(seen))
    return d


def without(doc, gone):
    """gone(束) が真の束を外した設計（元は変えない）。外した束だけを指していた重なりの順（over）と揺れの組（sway）も消す"""
    L = [l for l in doc["locks"] if not gone(l)]; out, seen = [], []
    for l in L:
        if l.get("over"): l = {**l, "over": [x for x in l["over"] if any(k.startswith(x) for k in seen)]}; l["over"] or l.pop("over")
        out.append(l); seen.append(l["id"])
    d = dict(doc, locks=out)
    if d.get("sway"): d["sway"] = [dict(q, of=o) for q in d["sway"] for o in [[x for x in q["of"] if any(k.startswith(x) for k in seen)]] if o]      # 揺れの組からも外す
    if d.get("view"): d["view"] = [dict(q, of=o) for q in d["view"] for o in [[x for x in q["of"] if any(k.startswith(x) for k in seen)]] if o]
    return d


def _panel(q, w):
    c, r = q.setdefault("cuts", 0), q.setdefault("ribs", 0); n = int(c) + 1 if isinstance(c, (int, float)) else len(c) + 1
    if isinstance(c, (int, float)): _num(c, 0, 12, f"{w}.cuts")
    elif any(np.shape(x) != (2,) or not (0 < x[0] < 1 and 0 < x[1] < .95) for x in c) or len({x[0] for x in c}) < len(c): raise ValueError(f"{w}.cuts は [横の位置 0〜1, 割れ始め 0〜0.95] を並べてください")
    if isinstance(r, (int, float)): _num(r, 0, 30, f"{w}.ribs")
    elif any(np.shape(x) != (4,) or not 0 < x[0] < 1 for x in r): raise ValueError(f"{w}.ribs は [横の位置, 深さの割合, 始まり, 終わり] を並べてください")
    for a, lo, hi in (("tips", .3, 1), ("drift", -200, 200)):
        v = q.get(a)
        if isinstance(v, list):
            if len(v) != n: raise ValueError(f"{w}.{a} は、割れ目の数＋1 の {n} 個を書いてください（今は {len(v)} 個）")
            [_num(z, lo, hi, f"{w}.{a}") for z in v]
        elif v is not None: _num(v, lo, hi, f"{w}.{a}"); a == "tips" and q.update(tips=[v] * n)


def _check_documents(value, history):
    for doc in value if history else (value,):
        if not isinstance(doc, dict) or not isinstance(doc.get("locks"), list):
            raise ValueError("髪の設計値には束の一覧が必要です")
        try:
            normalize(doc)
        except (TypeError, AttributeError, KeyError, IndexError) as error:
            raise ValueError("髪の設計値の形式を確認してください") from error


def _write(path, text, before, *, history):
    import time
    from .. import graphics
    if before is not None:
        old = graphics.read_saved_json(path, array=history, label="髪の履歴" if history else "髪の設計値")
        _check_documents(old, history)
    def validate(value):
        _check_documents(value, history)

    for k in range(12):
        try:
            graphics.save_json_text(path, text, before, array=history, validate=validate)
            return
        except PermissionError as error:
            # Windowsの共有違反だけを再試行する。最初に見た版は更新しない。
            if getattr(error, "winerror", None) not in (32, 33) or k == 11:
                raise
            if graphics.save_state(path) != before:
                raise ValueError(f"待機中に保存先が変更されました（{path}）") from error
            time.sleep(.25)


def write(path, text):
    """作業台の取り消し履歴を、別の保存や壊れた履歴に重ねずに書く。"""
    from ..graphics import save_state
    path = Path(path)
    _write(path, text, save_state(path), history=path.name == "hair_undo.json")


def load(path):
    # 制作工程の依存検査では配列も読み込む。保存時は設計値と履歴を区別する。
    from ..graphics import read_saved_json
    return read_saved_json(Path(path), array=None, label="髪の設計値")


def save(path, doc, head=None):
    """head を渡すと、作った時の頭の面も書く。点1つを1行にまとめ、手で直しやすくする"""
    import re
    from ..graphics import save_state
    path = Path(path)
    before = save_state(path)
    d = dict(doc)
    if head is not None: d = follow(d, head)[0]; d["head"] = shape(head)      # 前の頭で書いた点は、今の頭へ合わせてから書く（表だけ替えると、差の分だけ髪がずれる）
    r = lambda v: round(v, 5) if isinstance(v, float) else [r(x) for x in v] if isinstance(v, (list, tuple)) else {k: r(x) for k, x in v.items()} if isinstance(v, dict) else v
    n = r"-?[\d.e+-]+"
    t = json.dumps(r(d), ensure_ascii=False, indent=1, allow_nan=False)
    t = re.sub(rf"\[\s+({n}(?:,\s+{n})*)\s+\]", lambda m: "[" + re.sub(r"\s+", " ", m[1]) + "]", t)
    _write(path, t + "\n", before, history=False)


# ---- 頭の面の表。頭の形が後で変わったとき、同じ向きの面の差だけ点を動かす
def shape(head): return dict(step=5, r=(head.R[::2, ::3] * 1000).round(1).tolist())      # 向き5度おきの半径 mm


def _radius(R, d):
    """表 R（方位×高さ）→ 向き d の半径 mm。面の無い下の方は、いちばん近い高さの値"""
    R = np.asarray(R, float); n, m = R.shape; R = R.copy()
    for r in R: k = np.flatnonzero(r > 1); r[: k[0]] = r[k[0]] if len(k) else 0
    a = (np.arctan2(d[:, 1], d[:, 0]) + np.pi) / (2 * np.pi) * (n - 1); b = (np.arcsin(np.clip(d[:, 2], -1, 1)) + np.pi / 2) / np.pi * (m - 1); i, j = np.minimum(a.astype(int), n - 2), np.minimum(b.astype(int), m - 2); u, v = a - i, b - j; return (R[i, j] * (1 - v) + R[i, j + 1] * v) * (1 - u) + (R[i + 1, j] * (1 - v) + R[i + 1, j + 1] * v) * u


def puff(d, head):
    """volume を掛けた写し。頭の面から外へ出ている分だけを縮める（または広げる）。首から下は、頭の下端での量を、肩の下までに 0 へ弱める"""
    k = float(d.get("volume", 1.))
    if k == 1: return d
    d = copy.deepcopy(d); R = shape(head)["r"]; low = -50.
    def fix(P):
        P = np.asarray(P, float); Q = P.copy(); Q[:, 2] = np.maximum(Q[:, 2], low); l = np.maximum(np.linalg.norm(Q, axis=1), 1e-6); u = Q / l[:, None]; far = np.maximum(l - _radius(R, u) - 4., 0) * (k - 1); g = u * far[:, None]; below = P[:, 2] < low; g[below, 2] = 0; t = np.clip((low - P[:, 2]) / 210, 0, 1); f = 1 - t * t * (3 - 2 * t); return P + g * f[:, None], 1 + far * f / l
    for q in d["locks"]:
        if "points" in q:
            q["points"], w = (lambda r: (r[0].tolist(), r[1]))(fix(q["points"]))
            if isinstance(q.get("width"), list): q["width"] = (np.asarray(q["width"], float) * w).tolist()
        if "lines" in q: q["lines"] = [fix(l)[0].tolist() for l in q["lines"]]
    return d


def unpuff(P, doc, head):
    """組んだ形の点（mm、頭の中心が 0）→ 設計値に書く点。volume を掛けると P に戻る"""
    k = float(doc.get("volume", 1.)); P = np.asarray(P, float)
    if k == 1: return P
    Q = P.copy()
    for _ in range(40): Q = Q + .8 * (P - np.asarray(puff(dict(volume=k, locks=[dict(points=Q)]), head)["locks"][0]["points"]))
    return Q


def stored(doc):
    """結んでいる間、rest の中へしまってある束（下ろした形と、切る前・沈める前の形）"""
    return [q for m in (doc.get("rest") or {}).values() for q in (*(l for _, l in m.get("locks", [])), *m.get("long", {}).values())]


def follow(doc, head, fade=150.):
    """今の頭へ合わせ直した写しと、5 mm 以上動いた束 {id: 最大 mm}。頭より下は fade（mm）かけて差を弱める。head は、頭か、頭の面の表（hair.json の head）。結んでいる間しまってある束（rest）も、一緒に合わせる"""
    d = copy.deepcopy(doc); old = d.get("head"); to = head if isinstance(head, dict) else shape(head)
    if not old: d["head"] = to; return d, {}
    new = to["r"]; moved = {}
    if np.shape(new) == np.shape(old["r"]) and np.abs(np.subtract(new, old["r"])).max() < .15: return d, {}
    def fix(P):
        P = np.asarray(P, float); l = np.maximum(np.linalg.norm(P, axis=1), 1e-6); u = P / l[:, None]; g = _radius(new, u) - _radius(old["r"], u); f = np.exp(-np.maximum(0, -P[:, 2] - 90) / fade); return P + u * (g * f)[:, None], float(np.abs(g * f).max())
    for q in (*d["locks"], *stored(d)):
        far = []
        for a in ("points", "lines"):
            if a == "points" and a in q: q[a], x = (lambda r: (r[0].tolist(), r[1]))(fix(q[a])); far.append(x)
            if a == "lines" and a in q: L = [fix(l) for l in q[a]]; q[a] = [l[0].tolist() for l in L]; far += [l[1] for l in L]
        if far and max(far) >= 5: moved[q["id"]] = round(max(far), 1)
    d["head"] = to; return d, moved
