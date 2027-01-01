# Copyright (c) 2026 Lida
"""deco.json を1か所ずつ直す。命令は1つの辞書で、どれも「飾り」に名前を書く（つかむときは要らない）。

羽根1枚   {"飾り": "背中の羽", "羽根": "風切羽 3", "先": [前後, 左右, 高さ mm], "曲げ": […], "長さ": 1.1（倍）, "幅": 0.9（倍）, "ねじり": 10（度を足す）, "浮き": 2, "とがり": .4, "裂け目": [[位置, 深さ, 側]], "抜く": true, "側": "左"（書かなければ両方）}
見本      {"飾り": "背中の羽", "見本": 58, "先": [前後, 左右, 高さ を足す], "表": [x, y, z], "ふくらみ": .1}   その所の近くの羽根がまとめて動く
層        {"飾り": "背中の羽", "層": "大雨覆い", "かぶり": 2.0, "長さ": [[0, .6], [100, .5]], …}
羽飾り    {"飾り": "頭の羽", "羽根": 3, "先": [横, 縦 を足す。画素], "途中": […], "付け根": […], "幅": 1.1（倍）, "外": 4（mm を足す）}
動かす    {"飾り": "冠", "動かす": [前後, 左右, 高さ mm]}      大きさ {"飾り": "頭の花", "大きさ": 1.1}
値        {"飾り": "冠", "値": {"丸み": 2, "溝": .6}}（どの項目でも。None で消す）
つかむ    {"つかむ": [横, 縦], "へ": [横, 縦]}（見ている図の 0〜1）   絵の上でつまんだ羽根・飾りを、その面の中で動かす"""
import copy
import numpy as np
ADD, MUL = ("先", "曲げ"), ("長さ", "幅")


def _plus(a, b): return [round(float(x) + float(y), 3) for x, y in zip(a or [0] * len(b), b)]


def _find(L, name, key, what):
    for x in L:
        if x.get(key) == name: return x
    raise ValueError(f"{what}「{name}」がありません（{'、'.join(str(x.get(key)) for x in L)}）")


def apply(doc, op):
    """→ (直した写し, 何をしたか)"""
    doc = copy.deepcopy(doc); op = dict(op)
    if "飾り" not in op: raise ValueError(f"どの飾りかを 飾り に書いてください（{'、'.join(x['名'] for x in doc['飾り'])}）")
    q = _find(doc["飾り"], op.pop("飾り"), "名", "飾り"); k = q["種類"]; m = lambda s: f"{q['名']}：{s}"
    if "値" in op: [q.pop(a, None) if v is None else q.__setitem__(a, v) for a, v in op["値"].items()]; return doc, m("値 " + "、".join(op["値"]))
    if "動かす" in op:
        d = op["動かす"]
        if k == "翼":
            for a in q["骨組み"]: a[1:] = _plus(a[1:], d)
            for a in q["見本"]: a["先"] = _plus(a["先"], d)
        else: q["位置"] = _plus(q["位置"], d)
        return doc, m(f"{d} mm 動かした")
    if "大きさ" in op:
        if "倍率" not in q: raise ValueError(f"{q['名']}: 翼の大きさは、見本と骨組みで変えてください")
        q["倍率"] = round(q["倍率"] * op["大きさ"], 5); return doc, m(f"大きさ {op['大きさ']} 倍")
    if "見本" in op:
        s = op.pop("見本"); x = min(q["見本"], key=lambda a: abs(a["所"] - s)); x.update({a: _plus(x.get(a), v) if a in ADD else v for a, v in op.items()}); return doc, m(f"見本 {x['所']}")
    if "層" in op: n = op.pop("層"); x = _find(q["層"], n, "名", "層"); x.update(op); return doc, m(f"層 {n}")
    if "羽根" in op and k == "羽飾り":
        i = int(str(op.pop("羽根")).split()[-1]) - 1
        if not 0 <= i < len(q["羽根"]): raise ValueError(f"{q['名']} の羽根は 1〜{len(q['羽根'])}")
        x = q["羽根"][i]; x[:] = [*x, 0][:6] if len(x) == 5 else x
        for a, v in op.items():
            if a in ("付け根", "途中", "先"): j = ("付け根", "途中", "先").index(a); x[j] = _plus(x[j], v)
            elif a == "幅": x[3] = round(x[3] * v, 2)
            elif a == "外": x[5] = round(x[5] + v, 2)
            elif a == "段": x[4] = v
            else: raise ValueError(f"羽飾りの羽根に「{a}」はありません（付け根・途中・先・幅・外・段）")
        return doc, m(f"羽根 {i + 1}")
    if "羽根" in op and k == "翼":
        n, side = op.pop("羽根"), op.pop("側", None); L = q.setdefault("直し", []); x = next((a for a in L if a["羽根"] == n and a.get("側") == side), None)
        if x is None: x = {"羽根": n, **({"側": side} if side else {})}; L.append(x)
        for a, v in op.items(): x[a] = _plus(x.get(a), v) if a in ADD else round(x.get(a, 1.) * v, 4) if a in MUL else round(x.get(a, 0) + v, 3) if a in ("ねじり", "浮き") else v
        return doc, m(f"{n}{'（' + side + '）' if side else ''}")
    raise ValueError(f"{q['名']}（{k}）に、その直し方はありません：{'、'.join(op)}。使えるのは halo/deco/ops.py の先頭")


def drag(doc, look, cam, op, zoom, one_side=False):
    """つかむ → 直しの命令。look は今の形の view.Look"""
    a, b = op["つかむ"], op["へ"]; g = look.pick(cam, *a, zoom)
    if g is None: raise ValueError(f"{a} に飾りがありません")
    h = cam["h"] * zoom[2] * 1000; d = g["右"] * (b[0] - a[0]) * h - g["上"] * (b[1] - a[1]) * h; n, _, sd = g["部品"].partition("."); q = _find(doc["飾り"], n, "名", "飾り"); d = d * [1, -1, 1] if sd == "R" else d; r = [round(float(v), 1) for v in d]
    if q["種類"] == "翼" and g["羽根"] and g["羽根"] != "腕": return {"飾り": n, "羽根": g["羽根"], "先": r, **({"側": "左" if sd == "L" else "右"} if one_side else {})}
    if q["種類"] == "羽飾り": from .bloom import _axes; _, rr, u, _n = _axes(q); s = q["倍率"]; return {"飾り": n, "羽根": g["羽根"], "先": [round(float(d @ rr) / s, 1), round(-float(d @ u) / s, 1)]}
    return {"飾り": n, "動かす": r}
