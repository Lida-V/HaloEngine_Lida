# Copyright (c) 2026 Lida
"""python -m halo deco <モデルの JSON> の中身：物に載せた彫り飾り（halo/deco/carve.py）を、1つずつ見て直す。人物は要らない。

  --list                 飾りの名前・形・置き場所
  --check                面からのはみ出し・飛び移り・つぶれた面を、飾りの名前つきで返す
  --only 名前            その飾りを正面から寄って描く（書かなければ全体を4方向）。--mode clay で無地だけ、--views 0,45 で向き（0 が正面 +X、90 が本人の左 +Y の側）
  --undo 回数            直しを戻す
直す命令（--do）。どれも「飾り」に名前を書く
  {"飾り": "鍔の葉", "値": {"size": [30, 70], "lobes": 5}}    どの項目でも。null で消す
  {"飾り": "鍔の葉", "動かす": [前後, 左右, 高さ mm]}          軸のまわりの物は [角度, 高さ mm]。線に沿う物は線ごと動く
  {"飾り": "鍔の葉", "大きさ": 1.1}    {"飾り": "鍔の葉", "回す": 15}（度）
  {"飾り": "鍔の葉", "写す": "鍔の葉 2", "値": {…}}    {"飾り": "鍔の葉", "消す": true}
  {"細かさ": 0.4}      全部の飾りの細かさ（1 が標準。小さいほど面が減る）。1つだけなら {"飾り": …, "値": {"fine": 0.4}}
  {"面の数": 50000}     物ぜんぶがこの数以下になる、いちばん細かい形にする（遠くの物・ゲーム用）
  {"足す": {"name": …, "motif": …}, "部品": "彫り"}      新しい飾り（部品が1つなら 部品 は省ける）"""
import copy
import json
from pathlib import Path
import numpy as np
from . import carve
from .data import Edit
from .view import Preview


def load(path):
    from ..graphics import read_saved_json
    try: q = read_saved_json(Path(path), label="彫り飾りの設計")
    except json.JSONDecodeError as e: raise ValueError(f"{Path(path).name} {e.lineno}行目: JSON として読めません（{e.msg}）") from e
    return _model(q, Path(path))


def _model(q, path):
    if not isinstance(q.get("parts"), list) or not all(isinstance(p, dict) for p in q["parts"]) or not carved(q):
        raise ValueError(f"{path.name} には彫り飾り（carve）の部品がありません。書き方は halo/deco/carve.py の先頭")
    for part in carved(q):
        spec = part["carve"]
        if (not isinstance(spec, dict) or not isinstance(spec.get("items"), list)
                or not all(isinstance(z, dict) and isinstance(z.get("motif"), str) for z in spec["items"])):
            raise ValueError(f"{path.name} の彫り飾りの項目を確認してください")
    return q


def carved(q): return [p for p in q.get("parts", ()) if "carve" in p]
def _name(z, i): return z.get("name") or f"{z['motif']} {i + 1}"


def _find(q, name):
    A = [(p, i, z) for p in carved(q) for i, z in enumerate(p["carve"]["items"])]
    for p, i, z in A:
        if _name(z, i) == name: return p, i, z
    raise ValueError(f"飾り「{name}」がありません（{'、'.join(_name(z, i) for _, i, z in A)}）")


def apply(q, op, folder="."):
    """→ (直した写し, 何をしたか)"""
    q, op = copy.deepcopy(q), dict(op); num = lambda v: round(float(v), 4)
    if set(op) & {"細かさ", "面の数"}:
        if len(op) > 1: raise ValueError("細かさ・面の数 は、ほかの直しと分けて書いてください")
        k, v = next(iter(op.items()))
        if k == "面の数": v, n = fit(q, v, folder); said = f"細かさ {v}（{n:,}面）"
        else: said = f"細かさ {v}"
        for p in carved(q): p["carve"]["fine"] = v; [z.pop("fine", None) for z in p["carve"]["items"]]
        return q, said
    if "足す" in op:
        P = carved(q); n = op.get("部品"); p = next((x for x in P if x["name"] == n), None) if n else P[0] if len(P) == 1 else None
        if p is None: raise ValueError(f"どの部品に足すかを 部品 に書いてください（{'、'.join(x['name'] for x in P)}）")
        p["carve"]["items"].append(op["足す"]); return q, f"{p['name']} に {_name(op['足す'], len(p['carve']['items']) - 1)} を足した"
    if "飾り" not in op: raise ValueError("どの飾りかを 飾り に書いてください")
    n = op.pop("飾り"); p, i, z = _find(q, n); L = p["carve"]["items"]; did = []
    if not op or set(op) - {"値", "動かす", "大きさ", "回す", "写す", "消す"}: raise ValueError(f"{n}: 使える直し方は 値・動かす・大きさ・回す・写す・消す（halo/deco/prop.py の先頭）")
    if op.get("消す"): L.pop(i); return q, f"{n} を消した"
    if "写す" in op: z = copy.deepcopy(z); z["name"] = op["写す"]; L.insert(i + 1, z); did.append(f"{op['写す']} を作った")
    if "値" in op: [z.pop(k, None) if v is None else z.__setitem__(k, v) for k, v in op["値"].items()]; did.append("値 " + "、".join(op["値"]))
    if "動かす" in op:
        d = op["動かす"]; want = 2 if "axis" in z else 3
        if "rim" in z: raise ValueError(f"{n}: 縁（rim）に付いた飾りは動かせません。path で線を書いてください")
        if len(d) != want: raise ValueError(f"{n}: 動かす は {'[角度, 高さ]' if want == 2 else '[前後, 左右, 高さ]'}")
        if "path" in z: z["path"] = [[num(a + b) for a, b in zip(x, d)] for x in z["path"]]
        else: z["at"] = [num(a + b) for a, b in zip(z["at"], d)]
        did.append(f"{d} 動かした")
    if "大きさ" in op: z["scale"] = num(z.get("scale", 1) * op["大きさ"]); did.append(f"大きさ {op['大きさ']} 倍")
    if "回す" in op: z["turn"] = num(z.get("turn", 0) + op["回す"]); did.append(f"{op['回す']} 度回した")
    return q, f"{n}：{'・'.join(did)}"


def fit(q, most, folder="."):
    """物ぜんぶの面の数が most 以下になる、いちばん大きい細かさ → (細かさ, 面の数)"""
    from .. import poly
    if type(most) is not int or most < 1: raise ValueError("面の数 は1以上の整数")
    def count(f):
        z = copy.deepcopy(q)
        for p in carved(z): p["carve"]["fine"] = f; [i.pop("fine", None) for i in p["carve"]["items"]]
        return sum(len(p.T) for p in poly.build(z, Path(folder) / "model.json"))
    lo, hi = .05, 1.; a, b = count(lo), count(hi)
    if b <= most: return hi, b
    if a > most: raise ValueError(f"いちばん粗くしても {a:,}面です（{most:,}面まで減らせません）。飾りを減らすか、唐草の waves・葉の lobes を小さくしてください")
    for _ in range(9):
        m = round((lo * hi) ** .5, 3)
        if m in (lo, hi): break
        n = count(m); lo, a, hi = (m, n, hi) if n <= most else (lo, a, m)
    return lo, a


def save(path, q):
    """前の内容を <名前>.log へ積んでから書く"""
    Edit(Path(path), 0, _model).commit(q)


def undo(path, n):
    edit = Edit(Path(path), n, _model)
    edit.commit()
    return edit.count


def _shots(parts, only, views):
    """[(向き, 見下ろし, 中心, 広さ)]"""
    if not only:
        V = np.concatenate([p.V for p in parts]); c = (V.max(0) + V.min(0)) / 2; w = float(np.linalg.norm(V - c, axis=1).max()) * 2.1; return [(90 + v, 10, c, w) for v in (views or (0, 45, 90, 180))]
    P = next(((p, p.pieces.index(only)) for p in parts if only in getattr(p, "pieces", ())), None)
    if P is None: raise ValueError(f"飾り「{only}」がありません（{'、'.join(n for p in parts for n in getattr(p, 'pieces', ()))}）")
    p, i = P; X = p.V[p.piece == i]; at, n = max(p.spots[i], key=lambda s: float(s[1] @ np.array([1., .15, .1])))      # いちばん正面を向いた写し
    size = float(np.linalg.norm(np.ptp(X, 0))) if len(p.spots[i]) == 1 else max(np.linalg.norm(X[np.linalg.norm(X - at, axis=1) <= min(np.linalg.norm(at - o[0]) for o in p.spots[i] if o[0] is not at) * .75 + 1e-4] - at, axis=1).max(initial=.003) * 2, .005); w = size * 1.7 if len(p.spots[i]) > 1 else size * 1.15
    return [(90 + float(np.degrees(np.arctan2(n[1], n[0]))) + v, float(np.clip(np.degrees(np.arctan2(n[2], np.hypot(n[0], n[1]))), -60, 70)) + 6, at, w) for v in (views or (0, 40, -40))]


def draw(parts, out, only=None, views=None, looks=("toon", "clay"), size=600):
    from PIL import Image
    from .. import spec as S
    from ..core.render import Renderer, orbit, perspective
    preview = out if isinstance(out, Preview) else Preview(None, out)
    d = S.normalize({}); R = Renderer(); [R.add(p) for p in parts]; sky = dict(d["world"]["sky"], clouds=0., stars=0., top="#cfd6e4", horizon="#eceef3", sun_color="#ffffff"); rows = []
    for k in looks: rows.append(np.concatenate([R.frame(orbit(np.asarray(c, float), y, e, w / 2 / np.tan(np.radians(9)))[1], perspective(18, 1.), dict(sky, sun_yaw=float((y - 38 + 180) % 360 - 180)), dict(d["look"], preset=k, bloom=0.), (size, size), head=np.asarray(c, float), focus=np.asarray(c, float), radius=w * 1.2, vignette=0.) for y, e, c, w in _shots(parts, only, views)], 1))
    return preview.save(Image.fromarray(np.concatenate(rows)))


def run(path, do=(), undo_n=0, list_=False, views=None, mode="side", size=600, only=None, check=False, out=None):
    from .. import poly
    path = Path(path); r = {}
    edit = Edit(path, undo_n, _model) if do or undo_n else None
    if undo_n: r["戻した"] = edit.count
    q = edit.doc if edit else load(path)
    done = []
    for op in do: q, said = apply(q, op, path.parent); done.append(dict(した=said, 命令=op))
    parts = poly.build(copy.deepcopy(q), path) if done or check or not list_ else None      # 組めない直しは、ここで止まって保存しない
    if done: r["直した"] = done
    if list_: r["飾り"] = [dict(部品=p["name"], 名=_name(z, i), 形=z["motif"], 置き方="軸のまわり" if "axis" in z else "線" if {"path", "rim"} & set(z) else "平ら", 所=z.get("at") if "path" not in z else f"{len(z['path'])}点の線", 相手=z.get("on", p["carve"].get("on")), 数=int((z.get("repeat") or {}).get("n", 1)) * (2 ** len(z["mirror"]) if set(z.get("mirror") or "") and z["mirror"] != "turn" else 2 if z.get("mirror") else 1)) for p in carved(q) for i, z in enumerate(p["carve"]["items"])]
    if parts: r["面の数"] = sum(len(p.T) for p in parts)
    if check: r["検査"] = [f for p in parts if hasattr(p, "fit") for f in carve.faults(p)]; r["合格"] = not r["検査"]
    preview = None
    if parts and not (check and not (only or out)):
        preview = Preview(path.parent, out or path.parent / f"{path.stem}.png")
    if edit: edit.commit(q if done else None)
    if preview:
        r["図"] = draw(parts, preview, only and only[0] if not isinstance(only, str) else only,
                      views, ("clay",) if mode == "clay" else ("toon", "clay"), size)
    return r
