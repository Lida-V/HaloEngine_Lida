# Copyright (c) 2026 Lida
"""作品の overlap.json を読み、書き間違いを場所つきで知らせる。

{"moves": {"斬る": [2.6, "S002"]},                      動きを足す（名前: [秒, 素材の名前か動きの指定]）
 "open": {"bones": ["UpperArm.L", "UpperArm.R"], "need_mm": {"長手袋": 6}, "most_deg": 5, "except": ["蹴る"]},   腕などを体から離す（省ける）
 "film": true,                                           作品の動画・静止画・GLB でも布を解く（省くと解かない。halo/overlap/movie.py）
 "groups": [{
   "name": "腰",
   "move":  ["段2", "段1"],          計算で動かす布
   "still": ["腰布"],                 今の動きのままにする布。動かす布がよける相手になる
   "hard":  {"parts": ["花びら"], "on": "長手袋", "band_cm": [16, 21], "root": "留め具", "dodge": ["花びら"], "avoid": ["長手袋"]},
                                      布として解かず、形を保つ飾り。on の布の、軸に沿って band_cm の所の動きで運び、dodge の物は1枚ずつ付け根（root に近い端）から曲げて avoid と体をよける
   "ride":  ["銀の飾り"],             動かす布・硬い飾りに載って付いて行く飾り
   "order": [["段2", "段1"]],         [内, 外]。立ち姿で前後が入れ替わっている2枚を、この順にそろえる。内に "体" と書ける
   "rest_still": "keep",              立ち姿をほどくとき、still の布も動かしてよいか。keep 動かさない（既定）・move 動かす
   "axis":  [["UpperArm.L", "Forearm.L", "Hand.L"], …],   「外」を決める軸。省くと腰を通る縦の線
   "skin":  {"bones": ["UpperLeg"]} か {"except": […]},   当てる肌を骨の名前の頭で選ぶ。省くと布の近くの肌
   "skin_with": ["下ばき"],           肌と同じように当てる、体に沿った部品
   "hold":  {"edge_cm": [1, 3]} か {"near": "留め具", "cm": [1, 2]},   縫い付けた所（目標へ強く引く所）。上の縁から、または部品からの距離
   "cling": {"parts": ["タイツ"]} か {"parts": ["チュニック"], "mm": [8, 20]},   move のうち、肌に付いて動く服（水着・下着・ヨガウェア）。mm を書くと、肌からの距離が小さい方より近い所だけが付き、大きい方より遠い所は布として解く
   "pull":  [0.02, 0.3],              目標へ引く強さ（ふつうの所, 縫い付けた所）
   "fine":  ["段1"],                  面を減らす前の細かい網目で表示する布
   "thick_mm": 1.1,                   裏地の厚みの上限
   "lead":  1.0,                      立ち姿から1コマ目へ移る秒
   "solver": {"sub": 20},             計算の値（halo/overlap/solver.py の SET）
   "views": {"": [[-25, 12, 2.6, -0.74]], "蹴る": [[-120, 30, 2.9, -0.7]]}      図の向き [横の角度, 上下, 距離 m, 頭からの高さ m]。"" はふだん
 }]}"""
import json
from pathlib import Path
FILE = "overlap.json"
SKIN = "体"      # order で肌を指す名前
TOP = {"film", "note", "moves", "open", "groups"}
KEYS = {"note", "name", "move", "still", "hard", "ride", "order", "rest_still", "axis", "skin", "skin_with", "hold", "cling", "pull", "fine", "thick_mm", "lead", "solver", "views"}
HARD = {"parts", "on", "band_cm", "root", "dodge", "avoid", "out_deg", "side_deg"}
OPEN = {"bones", "need_mm", "most_deg", "except"}


def number(v, low, high): return isinstance(v, (int, float)) and not isinstance(v, bool) and low <= v <= high


def names(q, key, where, parts=None):
    """部品の名前の一覧。parts を渡すと、無い名前で止める"""
    L = q.setdefault(key, [])
    if not isinstance(L, list) or not all(isinstance(n, str) and n for n in L): raise ValueError(f"{where}: {key} は部品の名前を並べてください（今は {L!r}）")
    if len(set(L)) < len(L): raise ValueError(f"{where}: {key} に同じ名前が2つあります")
    lost = [n for n in L if parts is not None and n not in parts]
    if lost: raise ValueError(f"{where}: {key} の {'・'.join(lost)} が人物にありません")
    return L


def pair(v, where, what, low, high):
    if not isinstance(v, list) or len(v) != 2 or not all(number(x, low, high) for x in v) or v[0] >= v[1]: raise ValueError(f"{where}: {what} は [小さい方, 大きい方]（{low}〜{high}）です（今は {v!r}）")


def group(q, parts=None, bones=None):
    """組1つを検査して、省いた値を埋めた写しを返す"""
    from .solver import SET
    if not isinstance(q, dict): raise ValueError("groups の中は {\"name\", \"move\", …} の形で書いてください")
    q = json.loads(json.dumps(q)); w = f"{FILE} の組「{q.get('name')}」"; odd = set(q) - KEYS
    if not isinstance(q.get("name"), str) or not q["name"].strip() or set(q["name"]) & set('/\\:*?"<>|.'): raise ValueError(f"{FILE}: 組の name を、フォルダ名に使える文字で書いてください（今は {q.get('name')!r}）")
    if odd: raise ValueError(f"{w}: 知らない項目 {'・'.join(sorted(odd))}（使えるのは {'・'.join(sorted(KEYS))}）")
    for k in ("move", "still", "ride", "skin_with", "fine"): names(q, k, w, parts)
    h = q.setdefault("hard", None)
    if h is not None:
        if not isinstance(h, dict) or set(h) - HARD: raise ValueError(f"{w}: hard に使えるのは {'・'.join(sorted(HARD))} です")
        for k in ("parts", "dodge", "avoid"): names(h, k, f"{w} hard", parts)
        if not h["parts"]: raise ValueError(f"{w} hard: parts に硬い飾りの名前を書いてください")
        if h.get("on") not in q["still"] + q["move"]: raise ValueError(f"{w} hard: on は、飾りを運ぶ布です。still か move の名前を書いてください（今は {h.get('on')!r}）")
        if h["on"] in q["move"]: raise ValueError(f"{w} hard: on の「{h['on']}」は move にあります。硬い飾りは、still の布に付けてください")
        if set(h["dodge"]) - set(h["parts"]): raise ValueError(f"{w} hard: dodge は parts の中から選んでください")
        if set(h["avoid"]) - set(q["still"]): raise ValueError(f"{w} hard: avoid は still の中から選んでください")
        h["avoid"] = h["avoid"] or list(q["still"]); pair(h.setdefault("band_cm", [0, 500]), w + " hard", "band_cm", -50, 500); pair(h.setdefault("out_deg", [-55, 38]), w + " hard", "out_deg", -90, 90)
        if not number(h.setdefault("side_deg", 35), 0, 90): raise ValueError(f"{w} hard: side_deg は 0〜90 度です")
        if not isinstance(h.setdefault("root", None), (str, type(None))) or h["root"] and parts is not None and h["root"] not in parts: raise ValueError(f"{w} hard: root の部品がありません（今は {h['root']!r}）")
        if h["dodge"] and not h["root"]: raise ValueError(f"{w} hard: dodge を使うには、付け根の目印になる部品を root に書いてください")
    hard = h["parts"] if h else []; seen = {}
    for k, L in (("move", q["move"]), ("still", q["still"]), ("hard", hard), ("ride", q["ride"]), ("skin_with", q["skin_with"])):
        for n in L:
            if n in seen: raise ValueError(f"{w}: 「{n}」を {seen[n]} と {k} の両方に書いています")
            seen[n] = k
    if not q["move"] and not hard: raise ValueError(f"{w}: move（計算で動かす布）か hard（硬い飾り）を書いてください")
    cloth = q["move"] + q["still"] + hard
    if set(q["fine"]) - set(cloth): raise ValueError(f"{w}: fine の {'・'.join(sorted(set(q['fine']) - set(cloth)))} が、move・still・hard にありません")
    for o in q.setdefault("order", []):
        if not isinstance(o, list) or len(o) != 2 or o[0] == o[1] or o[1] not in cloth or o[0] not in cloth + [SKIN]: raise ValueError(f"{w}: order は [内の布, 外の布] を並べてください（今は {o!r}）")
        if all(n in q["still"] + [SKIN] for n in o) and q.get("rest_still") != "move": raise ValueError(f"{w}: order の {o} は両方とも動かさない布です。rest_still を \"move\" にするか、外してください")
    if q.setdefault("rest_still", "keep") not in ("keep", "move"): raise ValueError(f"{w}: rest_still は keep か move です")
    a = q.setdefault("axis", None)
    if a is not None:
        if not isinstance(a, list) or not a or not all(isinstance(c, list) and len(c) >= 2 for c in a): raise ValueError(f"{w}: axis は、骨の名前を2つ以上並べた線の一覧です")
        lost = [n for c in a for n in c if bones is not None and n not in bones]
        if lost: raise ValueError(f"{w}: axis の骨 {'・'.join(map(str, lost))} がありません")
    s = q.setdefault("skin", None)
    if s is not None and (not isinstance(s, dict) or len(s) != 1 or not set(s) <= {"bones", "except"} or not all(isinstance(v, list) and v and all(isinstance(n, str) for n in v) for v in s.values())): raise ValueError(f"{w}: skin は {{\"bones\": […]}} か {{\"except\": […]}} です")
    h = q.setdefault("hold", None)
    if h is not None:
        if isinstance(h, dict) and set(h) == {"edge_cm"}: pair(h["edge_cm"], w, "hold の edge_cm", 0, 50)
        elif isinstance(h, dict) and set(h) == {"near", "cm"}:
            pair(h["cm"], w, "hold の cm", 0, 50)
            if parts is not None and h["near"] not in parts: raise ValueError(f"{w}: hold の near「{h['near']}」が人物にありません")
        else: raise ValueError(f"{w}: hold は {{\"edge_cm\": [1, 3]}} か {{\"near\": 部品, \"cm\": [1, 2]}} です")
    c = q.setdefault("cling", None)
    if c is not None:
        if not isinstance(c, dict) or set(c) - {"parts", "mm"}: raise ValueError(f"{w}: cling は {{\"parts\": [服], \"mm\": [8, 20]}} です（mm は省ける）")
        names(c, "parts", f"{w} cling", parts)
        if not c["parts"] or set(c["parts"]) - set(q["move"]): raise ValueError(f"{w} cling: parts は move の中から選んでください（今は {c['parts']!r}）")
        if c.setdefault("mm", None) is not None: pair(c["mm"], w + " cling", "mm", 0, 100)
    pair(q.setdefault("pull", [.02, .3]), w, "pull", 0, 1)
    if not number(q.setdefault("thick_mm", 1.1), .1, 10): raise ValueError(f"{w}: thick_mm は 0.1〜10 です")
    if not number(q.setdefault("lead", 1.), .2, 5): raise ValueError(f"{w}: lead は 0.2〜5 秒です")
    v = q.setdefault("solver", {})
    if not isinstance(v, dict) or set(v) - set(SET): raise ValueError(f"{w}: solver に使えるのは {'・'.join(SET)} です")
    v = q.setdefault("views", {})
    if not isinstance(v, dict) or not all(isinstance(L, list) and L and all(isinstance(x, list) and len(x) == 4 and all(number(y, -400, 400) for y in x) for x in L) for L in v.values()): raise ValueError(f"{w}: views は {{\"\": [[横の角度, 上下, 距離, 高さ], …]}} です")
    return q


def read(folder, base=None):
    """→ (設定, [組]). base を渡すと、部品と骨の名前も確かめる"""
    f = Path(folder) / FILE
    if not f.is_file(): raise FileNotFoundError(f"{f} がありません。書き方は halo/overlap/spec.py の先頭と docs/布の重なり.md にあります")
    try: J = json.loads(f.read_text("utf8"))
    except ValueError as e: raise ValueError(f"{f.name} を JSON として読めません：{e}") from None
    if not isinstance(J, dict) or set(J) - TOP or not isinstance(J.get("groups"), list) or not J["groups"]: raise ValueError(f"{f.name} は {{\"groups\": [組, …]}} の形です。使えるのは {'・'.join(sorted(TOP))}")
    parts, bones = (base.parts, base.rig.i) if base is not None else (None, None); L = [group(q, parts, bones) for q in J["groups"]]; n = [q["name"] for q in L]; both = {}
    if len(set(n)) < len(n): raise ValueError(f"{f.name}: 同じ name の組があります")
    for q in L:
        for p in q["move"] + (q["hard"]["parts"] if q["hard"] else []) + q["ride"]:
            if p in both: raise ValueError(f"{f.name}: 「{p}」を、組「{both[p]}」と「{q['name']}」の両方で動かしています")
            both[p] = q["name"]
    if not isinstance(J.setdefault("film", False), bool): raise ValueError(f"{f.name}: film は true か false です（今は {J['film']!r}）")
    o = J.setdefault("open", None)
    if o is not None:
        if not isinstance(o, dict) or set(o) - OPEN: raise ValueError(f"{f.name}: open に使えるのは {'・'.join(sorted(OPEN))} です")
        if not isinstance(o.get("bones"), list) or not o["bones"] or bones is not None and set(o["bones"]) - set(bones): raise ValueError(f"{f.name}: open の bones は、回す骨の名前です（今は {o.get('bones')!r}）")
        cloth = {p for q in L for p in q["move"] + q["still"] + (q["hard"]["parts"] if q["hard"] else [])}
        if not isinstance(o.get("need_mm"), dict) or not o["need_mm"] or set(o["need_mm"]) - cloth or not all(number(v, 0, 50) for v in o["need_mm"].values()): raise ValueError(f"{f.name}: open の need_mm は {{組にある布: 空けたい mm}} です")
        if not number(o.setdefault("most_deg", 5), .1, 30): raise ValueError(f"{f.name}: open の most_deg は 0.1〜30 度です")
        names(o, "except", f"{f.name} open")
    m = J.setdefault("moves", {})
    if not isinstance(m, dict) or not all(isinstance(v, list) and len(v) == 2 and number(v[0], .3, 60) and isinstance(v[1], (str, dict)) for v in m.values()): raise ValueError(f"{f.name}: moves は {{名前: [秒, 素材の名前か動きの指定]}} です")
    return J, L


def cloths(g): return g["move"] + (g["hard"]["parts"] if g["hard"] else []) + g["still"]      # 計算の表に入る布（この順）


def moved(g): return g["move"] + (g["hard"]["parts"] if g["hard"] else []) + g["ride"]         # 表示が変わる部品
