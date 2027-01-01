# Copyright (c) 2026 Lida
"""髪型の名前だけで、今の髪を結ぶ・丸める・下ろす（VHBM の手順をまとめた操作。部品は strands.py の rest・tie・cut・untie）。

{"op":"arrange","style":"お団子"}
style  ポニーテール・ツインテール・低い結び・お団子・下ろす。何度替えてもよい。いつも下ろした形へ戻してから結び直し、"下ろす" で完全に元へ戻る
side   低い結びを寄せる側 "左"（既定）・"右"・"真ん中"
cut    残した横髪を切る高さ。"あご"・"肩"・"胸"・"腰" か、頭の中心からの mm（例 -165）。書かなければ切らない
braid  true で、頭のまわりに編み込みを巻く（ポニーテールと低い結びだけ）
tie    結び方の直し。strands.py の tie の項目を書いた所だけ差し替える。例 {"bun":{"r":60}}、{"knot":[0,45]}

自分で決めること
  結ぶ髪と残す髪  束の形から分ける。顔の横より前へ垂れる束（前髪・横髪・もみあげ）を残し、ほかを全部結ぶ
  根元の線        生え際から、残した前髪の付け根のすぐ後ろまでを結ぶ線
  通り道と太さ    頭の大きさに合わせる。体と服からは、結ぶ操作がよける
  揺れ            結んだ尾に骨の列を付け直し、残した髪の揺れはそのまま使う。下ろすと元の揺れに戻る
結ぶ範囲を自分で決めたいときは、先に {"op":"rest","of":[…],"edge":[…]} を書いておく。その後の arrange は、それを使う"""
import copy

import numpy as np
from .cover import Maker, hairline, ss
from .data import kind

TAIL = dict(size=[[0, 1.], [.05, 1.5], [.2, 2.6], [.45, 3.1], [.68, 2.6], [.86, 1.5], [1, .35]], flare=3, spin=.16, claw=.36, jit=.12)
SLIM = dict(TAIL, size=[[0, 1.], [.05, 1.5], [.2, 2.5], [.45, 2.9], [.68, 2.4], [.86, 1.4], [1, .35]])
LOW = dict(TAIL, size=[[0, 1.], [.05, 1.5], [.2, 2.4], [.45, 2.8], [.68, 2.3], [.86, 1.4], [1, .35]])
HEAD = 110.4     # 下の表の mm を決めた頭の大きさ（頭の面の、中心からの距離の平均 mm）
ROWS = [["生え際", 0, 18], ["中", .42, 11], ["頂", .78, 7]]
STYLES = {      # knot 結び目の向き・via 尾の通り道 [前, 左, 高さ] mm・top 揺れ始める高さ mm・stay 首を回したとき体の側へ残る度合い
    "ポニーテール": dict(ties=[dict(knot=[0, 30], off=20, r=19, out=[0, 36], via=[[-205, 0, 18], [-240, 0, -60], [-240, 4, -200], [-224, -4, -380], [-238, -10, -560], [-275, 6, -760], [-300, 14, -900]], band=0, tail=TAIL)], top=60, stay=.35, braid=[dict(az=[106, 6], z=[[0, -12], [.5, 10], [1, 52]], mirror=True)]),
    "ツインテール": dict(ties=[dict(knot=[58, 30], off=20, r=15, out=[66, 28], via=[[-78, 150, 80], [-70, 172, 14], [-40, 170, -90], [14, 158, -205], [62, 150, -320], [84, 158, -470], [80, 176, -640], [64, 186, -810]], band=0, tail=SLIM)], pair=True, top=60, stay=.4, grow=dict(seam=[0, 180], seams=8, gap=.9, rows=[["生え際", 0, 20]])),
    "低い結び": dict(ties=[dict(knot=[26, -46], off=16, r=17, out=[40, -46], via=[[-74, 88, -126], [-58, 118, -168], [-22, 136, -212], [26, 134, -278], [60, 124, -372], [72, 122, -490], [66, 128, -620], [52, 136, -780]], band=0, tail=LOW)], top=-60, stay=.6, braid=[dict(az=[106, 34], z=[[0, -12], [.5, -34], [1, -76]], turns=3.2), dict(az=[-106, 18], z=[[0, -12], [.45, -30], [1, -80]], turns=4.2)]),
    "お団子": dict(ties=[dict(knot=[0, 80], r=16, bun=dict(way="巻く", r=68, flat=.74, twist=2.5, n=7))]),
}
MID = [[-128, 0, -118], [-150, 0, -170], [-156, 0, -260], [-160, 0, -380], [-172, 0, -520], [-190, 0, -680], [-200, 0, -820]]      # 低い結びを真ん中にしたときの通り道
NAMES = (*STYLES, "下ろす"); KEYS = {"op", "style", "side", "cut", "braid", "tie", "note"}; SHORT = 130.      # これより短く残った横髪は、骨を1列2節に減らす mm


def _points(l):
    P = [l["points"]] if "points" in l else l.get("lines")
    return None if P is None else np.asarray(P, float).reshape(len(P), -1, 3)


def _az(P): return np.abs(np.degrees(np.arctan2(P[..., 1], -P[..., 0])))      # 0 真後ろ・90 真横・180 正面


def stays(doc):
    """結ばずに残す束の名前。顔の横より前へ垂れる束だけを残す（名前でなく、形で決める）"""
    out = set()
    for l in doc["locks"]:
        if kind(l) == "child":
            if l["parent"] in out: out.add(l["id"])
            continue
        P = _points(l)
        if P is None or kind(l) == "braid": continue
        low = P[P[..., 2] < 0]; low = low if len(low) else P.reshape(-1, 3)
        if _az(low).mean() > 106 and _az(P[:, 0]).mean() > 100 and P[:, -1, 0].mean() > 20: out.add(l["id"])
    return out


def short(ids, keep):
    """名前の並びを、束のまとまりの名前へ縮める（まとまりごと結ぶとき）"""
    out = []
    for i in ids:
        a = i.split(" ")[0]; a = a if not any(k == a or k.startswith(a + " ") for k in keep) else i
        if a not in out: out.append(a)
    return out


def edge(doc, hair, keep):
    """結ぶ髪の根元の線 [[向き, 仰角], …]。横と後ろは生え際、残した髪がある前の側は、その付け根のすぐ後ろまで上げる"""
    s = Maker(doc, {"op": "rest", "id": "根元"}, hair); A = np.arange(0, 181, 12.); H = np.ravel(hairline(A, s)).astype(float)
    P = [(p.V - hair.C) * 1000 for p in getattr(hair, "pieces", ()) if p.id.replace(" 鏡", "").split("/")[0] in keep] or [_points(l).reshape(-1, 3) for l in doc["locks"] if l["id"] in keep and _points(l) is not None]
    low = []; flat = {l["id"] for l in doc["locks"] if kind(l) in ("panel", "sheet")}      # 前へ垂れる束ごとの、根元の高さ。いちばん低い根元よりも下から結ぶ髪を始めないと、その束の付け根だけが段になって残り、間に地肌が出る。面（panel・sheet）の束は、重なりの順で上に載るので数えない
    for X in [(p.V - hair.C) * 1000 for p in getattr(hair, "pieces", ()) if p.id.replace(" 鏡", "").split("/")[0] in keep - flat] or [_points(l).reshape(-1, 3) for l in doc["locks"] if l["id"] in keep - flat and _points(l) is not None]:
        r = np.linalg.norm(X, axis=1); u = X / r[:, None]; X = X[(r - s.rad(u) < 30) & (X[:, 2] > -60)]
        if len(X):
            el = np.degrees(np.arcsin(X[:, 2] / np.linalg.norm(X, axis=1))); i = int(el.argmax())
            if _az(X[i]) > 150 and el[i] > 20: low.append(float(el[i]))
    if P:
        P = np.concatenate(P); r = np.linalg.norm(P, axis=1); u = P / r[:, None]; P = P[(r - s.rad(u) < 22) & (P[:, 2] > -60)]
    if len(P):
        a, el = _az(P), np.degrees(np.arcsin(P[:, 2] / np.linalg.norm(P, axis=1))); front = min(el[a > a.max() - 12].max() - 10, min(low, default=90.) - 7); back = float(np.clip(a.min(), 90, 150)); H = H + np.maximum(front - H, 0) * ss(back, max(back + 30, 168), A)
    return [[float(x), round(float(np.interp(abs(x), A, H)), 1)] for x in np.arange(-180, 180, 12.)]


def auto(doc, hair):
    """rest に渡す値。結ぶ束 of と、根元の線 edge を、今の髪から決める"""
    keep = stays(doc); ids = [l["id"] for l in doc["locks"] if l["id"] not in keep]
    if not ids: raise ValueError("結べる束がありません。どの束も、顔の前へ垂れる髪と読みました。rest の of に、結ぶ束の名前を書いてください")
    return dict(of=short(ids, keep), edge=edge(doc, hair, keep))


def _mix(a, b):
    """b に書いた所だけ、a を差し替える"""
    return {**a, **{k: _mix(a[k], v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v for k, v in b.items()}}


def _flip(t):
    """左右を入れ替えた結び方"""
    t = copy.deepcopy(t); t["knot"][0] *= -1; t["out"] = [-t["out"][0], t["out"][1]]; t["via"] = [[x, -y, z] for x, y, z in t["via"]]; t["tail"] = dict(t["tail"], spin=-t["tail"]["spin"]); return t


def _scale(t, k):
    t = copy.deepcopy(t)
    for a in ("off", "r"):
        if a in t: t[a] = round(t[a] * k, 1)
    if "via" in t: t["via"] = [[round(v * k, 1) for v in p] for p in t["via"]]
    if "bun" in t: t["bun"]["r"] = round(t["bun"]["r"] * k, 1)
    return t


def _height(v, s):
    names = ("目", "あご", "肩", "胸", "腰")
    if isinstance(v, str):
        if v not in names[1:]: raise ValueError(f"arrange の cut は {'・'.join(names[1:])} か、頭の中心からの mm です（今は {v!r}）")
        return float(s.at_[v])
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not -900 <= v <= -40: raise ValueError(f"arrange の cut は -900〜-40 mm か、{'・'.join(names[1:])} です（今は {v!r}）")
    return float(v)


def _sway(doc, name, st, two, before):
    """結んだ尾の揺れ。お団子は揺らさない"""
    of = list(dict.fromkeys(" ".join(l["id"].split(" ")[:2]) for l in doc["locks"] if "born" in l)); rest = [q for q in doc.get("sway") or [] if not any(l["id"].startswith(a) for a in q["of"] for l in doc["locks"] if "born" in l)]
    if not before: return      # 揺れの無い髪には、付けない
    rows = [] if "top" not in st else [dict(name="尾", of=of, top=st["top"], cols=1, joints=6, off=30, stay=st["stay"], **({"mirror": True} if two else {}))]; low = {l["id"]: float(_points(l)[:, -1, 2].mean()) for l in doc["locks"] if _points(l) is not None}
    for q in rest:
        z = [v for i, v in low.items() if any(i.startswith(a) for a in q["of"])]
        if z and q["top"] - min(z) < SHORT: q = {**q, "cols": 1, "joints": min(2, q.get("joints", 3))}
        rows.append(q)
    doc.pop("sway", None)
    if rows: doc["sway"] = rows


def loosen(doc, hair):
    """結んである髪を全部ほどく → 結べる束の名前（まだ覚えていなければ None）"""
    from . import strands
    R = doc.get("rest") or {}
    if any("locks" in m for m in R.values()): strands.untie(doc, {"op": "untie"}, hair)
    if R: return next(iter(R))
    B = [l for l in doc["locks"] if "born" in l]
    if not B: return None
    if any("tie" in l["way"] for l in B): strands.untie(doc, {"op": "untie"}, hair)
    return B[0]["id"].split(" ")[0]


def run(doc, q, hair):
    from . import strands
    from .cover import run as cover
    x = set(q) - KEYS; name = q.get("style")
    if x: raise ValueError(f"arrange に無い項目です：{'、'.join(sorted(x))}（使えるのは {'、'.join(sorted(KEYS - {'op'}))}）")
    if name not in NAMES: raise ValueError(f"arrange の style は {'・'.join(NAMES)} のどれかです（今は {name!r}）")
    side = q.get("side", "左"); fix = q.get("tie") or {}
    if side not in ("左", "右", "真ん中") or "side" in q and name != "低い結び": raise ValueError("side は、低い結びの寄せる側です。左・右・真ん中 のどれかを書きます")
    if not isinstance(fix, dict) or set(fix) - strands.KEYS["tie"] or {"ids", "from"} & set(fix): raise ValueError(f"arrange の tie に使えない項目があります：{'、'.join(sorted((set(fix) - strands.KEYS['tie']) | ({'ids', 'from'} & set(fix))))}（ids と from は、髪型の側で決めます）")
    st = STYLES.get(name, {})
    if q.get("braid") and "braid" not in st: raise ValueError("braid は、ポニーテールと低い結びだけです")
    if name == "下ろす" and (fix or "cut" in q): raise ValueError("下ろす には、tie と cut を書けません")
    new = copy.deepcopy(doc); n = loosen(new, hair)      # 途中で止まっても、元の設計を壊さない
    if name == "下ろす":
        if n is None: return dict(髪型=name, 変化="結んでいない髪です")
        done = dict(髪型=name)
    else:
        done = dict(髪型=name)
        if n is None: n = "毛"; done.update({k: v for k, v in strands.rest(new, {"op": "rest", "id": n}, hair).items() if k in ("結ぶ束", "残す束")})
        m = (new.get("rest") or {}).get(n); own = m and m["grow"]
        if m is not None: m["grow"] = {**own, **copy.deepcopy(st.get("grow", {}))}      # 二つ結びの間だけ、分け目に沿う束を足す
        elif st.get("pair") and not any("分け目" in l["id"] for l in new["locks"]): raise ValueError('二つ結びには、分け目に沿う束が要ります。通しの束を作るときに {"op":"strands", …, "seam":[0,180]} を書いてください')
        s = Maker(new, {"op": "tie", "id": n}, hair); k = float(s.rad(_ball()).mean()) / HEAD; k = 1. if abs(k - 1) < .02 else k; before = bool(new.get("sway")); T = []
        for t in st["ties"]:
            t = _scale(t, k)
            if side == "真ん中": t.update(knot=[0, t["knot"][1]], out=[0, t["out"][1]], via=[[round(v * k, 1) for v in p] for p in MID])
            t = _mix(t, fix); t = _flip(t) if side == "右" else t
            T += [dict(t, id=f"{n} 結び 左", **{"from": [[0, 180]]}), dict(_flip(t), id=f"{n} 結び 右", **{"from": [[-180, 0]]})] if st.get("pair") else [t]
        for t in T:
            r = strands.tie(new, {"op": "tie", "ids": [n], "id": f"{n} 結び", "pull": .96, **t}, hair); done["結び目から毛先まで"] = r["結び目から毛先まで"]
        if m is not None: m["grow"] = own
        for i, b in enumerate(st["braid"] if q.get("braid") else ()): cover(new, {"op": "belt", "id": f"{n} 編み込み" + (" 右" if i else ""), "width": 34, "turns": 3.4, "relief": 1.1, "taper": .1, "lift": 9, "zone": "C1", "order": 6, **b}, hair)
        if q.get("cut") is not None:
            z = _height(q["cut"], s); L = [l["id"] for l in new["locks"] if "born" not in l and not l["id"].startswith(n + " ") and _points(l) is not None and _points(l)[:, -1, 2].mean() < z]
            if L: strands.cut(new, {"op": "cut", "ids": L, "z": z, "curl": 12}, hair); done["切った束"] = L
        _sway(new, name, st, bool(st.get("pair")), before)
    doc.clear(); doc.update(new); return done


def _ball(n=400):
    """球の面にほぼ等しく並ぶ向き（顔の側と首の側を除く）"""
    i = np.arange(n) + .5; z = 1 - 2 * i / n; a = np.pi * (1 + 5 ** .5) * i; r = np.sqrt(1 - z * z); U = np.stack([r * np.cos(a), r * np.sin(a), z], 1); return U[(U[:, 2] > -.35) & ~((U[:, 0] > .3) & (U[:, 2] < .35))]
