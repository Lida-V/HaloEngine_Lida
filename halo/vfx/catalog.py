# Copyright (c) 2026 Lida
"""プリセットと名前による部分変更。設計にカタログ用の項目を保存しない。"""
from copy import deepcopy
from functools import lru_cache
import json
import re
from unicodedata import normalize
from . import ART, PRESETS, INTS, validate


@lru_cache(maxsize=1)
def catalog():
    rows = json.loads((ART/"catalog.json").read_text(encoding="utf-8-sig"))
    if [r["file"] for r in rows] != [n+".json" for n in PRESETS]:
        raise ValueError("VFXカタログと登録名が一致しません")
    return dict(zip(PRESETS, rows))


def search(query=""):
    result = []
    terms = normalize("NFC", query).casefold().split()
    for name, r in catalog().items():
        words = [name, r["title"], *r["tags"], *r["controls"]]
        haystack = normalize("NFC", " ".join(words)).casefold()
        if all(w in haystack for w in terms):
            result.append(dict(name=name, title=r["title"], tags=r["tags"],
                               peak=r["peak"], controls=list(r["controls"])))
    return result


def check_controls(d):
    """作品の "controls": [{"name":"霧の色","targets":[{"layer":"mist","field":"colors"}]}]。使う人へ見せる調整"""
    from .stack import get, layer
    rows, seen = d["controls"], set()
    if not isinstance(rows, list) or len(rows) > 64:
        raise ValueError("vfx.controls は64件までの配列")
    for r in rows:
        if not isinstance(r, dict) or set(r)-{"name", "targets", "unit"} or not isinstance(r.get("name"), str) or not r["name"].strip() or r["name"] in seen:
            raise ValueError("vfx.controls には、重ならない name と targets が必要です")
        seen.add(r["name"])
        if not isinstance(r.get("targets"), list) or not r["targets"]:
            raise ValueError(f"調整「{r['name']}」の targets は [{{layer, field}}] の配列")
        for t in r["targets"]:
            if not isinstance(t, dict) or set(t) != {"layer", "field"} or not all(isinstance(v, str) for v in t.values()):
                raise ValueError(f"調整「{r['name']}」の targets は layer と field")
            if get(layer(d, t["layer"], exact=True), t["field"]) is None:
                raise ValueError(f"調整「{r['name']}」の {t['layer']}.{t['field']} が設計にありません")


def describe(d):
    layers = {q["name"]: q for q in d["layers"]}
    def matches(row,prefix):
        return all(t["field"] in layers.get(prefix+t["layer"], {})
                   for targets in row["controls"].values() for t in targets)
    rows = [(r,prefix) for r in catalog().values() for prefix in ("","main.") if matches(r,prefix)]
    info = dict(layers=list(layers), controls={},
                particle_seeds={q["name"]:dict(seed=q.get("seed",i),locked="seed" in q)
                                for i,q in enumerate(d["layers"]) if q["type"]=="particles"})
    if len(rows) == 1:
        row,prefix = rows[0]
        info.update(deepcopy(row))
        for targets in info["controls"].values():
            for t in targets:
                t["layer"] = prefix+t["layer"]
                t["value"] = deepcopy(layers[t["layer"]][t["field"]])
    for label,name,field,unit in [("最後の放電","discharge","life","秒"),
                                  ("亀裂の本数","cracks","rays","本"),
                                  ("衝撃波の大きさ","burst","radius","m"),
                                  ("衝撃波の半径","shock","radius","m"),
                                  ("波が消える時間","shock","draw_out","秒"),
                                  ("噴煙の濃さ","plume","density","倍率"),
                                  ("炎の乱れ","plume","turbulence","強さ"),
                                  ("噴射の設計","plume","jets","配列"),
                                  ("膜の角度","shell","sector","度"),
                                  ("閃光の縦横比","burst","star_aspect","倍率")]:
        if field in layers.get(name,{}) and "material" not in layers[name]:
            info["controls"][label] = [dict(layer=name,field=field,unit=unit,value=layers[name][field])]
    for r in d.get("controls", []):
        from .stack import get
        info["controls"][r["name"]] = [dict(t, unit=r.get("unit", ""), value=deepcopy(get(layers[t["layer"]], t["field"]))) for t in r["targets"]]
    if "burst" in layers and "material" not in layers["burst"]:      # 材質つきの作例は、カタログの見せ場をそのまま使う
        info["peak"] = layers["burst"].get("start",0)+.28
    return info


def parse(text):
    # 数値のない定型句も、記録には実際に適用した数値を残す。
    text = text.strip().removesuffix("。")
    phrase = normalize("NFC", text)
    if re.fullmatch(r"(?:結界の)?外周だけ(?:を)?大きく(?:して)?", phrase):
        text = "外周の半径=1.25倍"
    if re.fullmatch(r"最後の放電だけ(?:を)?(?:延ばす|延ばして|長く|長くして)", phrase):
        text = "最後の放電=1.25倍"
    m = re.fullmatch(r"(.+?)\s*(?:=|を)\s*(.+)", text.strip())
    if not m:
        raise ValueError("操作名=値、層名.項目=値、操作名を1.3倍、操作名を半減 のいずれかを指定")
    key, value = m.groups()
    key = re.sub(r"(?:だ|た\u3099)け$", "", key)
    if value.endswith("倍にする"):
        value = value[:-3]
    elif value.endswith("倍に"):
        value = value[:-1]
    if value in ("半減", "半分", "半分に", "半分にする"):
        value = "0.5倍"
    scale = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(?:倍|x)", value)
    if scale:
        return key, float(scale[1]), True
    if value.startswith("+"):
        raise ValueError(f"足すときは {key}+={value[1:]} と書きます")
    if re.fullmatch(r"-?\.\d+", value):                    # .3 も数として読む
        return key, float(value), False
    if re.fullmatch(r"[A-Za-z][A-Za-z_]*|#[0-9A-Fa-f]{6}", value) and value not in ("true", "false", "null"):      # kind=grid や color=#ff8800 も、そのまま読む
        return key, value, False
    if re.fullmatch(r"[^\W\d_A-Za-z]\w*", value):               # 素材=結晶 のような名前
        return key, value, False
    try:
        return key, json.loads(value), False
    except ValueError as e:
        raise ValueError(f"{key} の値はJSONか倍率で指定") from e


WHOLE = ("target", "height", "yaw", "pitch", "frames", "columns", "size", "fps", "seed", "backdrop", "clock", "depth_sort")


def _scale(v, k, name):
    """数・[x,y,z]・曲線 [[時刻,値],…]・道 [[秒,x,y,z],…] に倍率を掛ける"""
    n = lambda x: type(x) in (int, float)
    if n(v):
        return v*k
    if isinstance(v, list) and v and all(map(n, v)):
        return [round(x*k, 6) for x in v]
    if isinstance(v, list) and v and all(isinstance(x, list) and len(x) in (2, 4) and all(map(n, x)) for x in v):
        return [[x[0], *(round(c*k, 6) for c in x[1:])] for x in v]
    raise ValueError(f"{name} は、数・配列・曲線のほかに倍率を指定できません")


def _add(v, k, name):
    n = lambda x: type(x) in (int, float)
    if n(v) and n(k):
        return round(v+k, 6)
    if isinstance(v, list) and isinstance(k, list) and len(v) == len(k) and all(map(n, [*v, *k])):
        return [round(a+b, 6) for a, b in zip(v, k)]
    raise ValueError(f"{name} に足せません。今の値は {v}")


def adjust(d, requests):
    """原本を保ち、全変更が有効な場合だけ新しい設計と変更の記録を返す。

    操作名=値 / 層.項目=値 / 1.3倍 / +=0.2。層の所は jet_*,ring やひな形の名前（まとまり）でもよい。全体は height=6"""
    if not requests:
        return d, []
    from .stack import get, _put, pick, resolve, named, shown
    result = deepcopy(d)
    controls = describe(result)["controls"]
    layers = {q["name"]: q for q in result["layers"]}
    changes, sized = [], set()
    for text in requests:
        plus = re.fullmatch(r"\s*([^=]+?)\s*([+-])=\s*(.+?)\s*", text)
        label, value, relative = parse(plus[1]+"="+plus[3]) if plus else parse(text)
        targets = controls.get(resolve(controls, label))
        whole = label.removeprefix("全体.")
        if targets is None and whole in WHOLE:
            targets = [dict(layer=None, field=whole)]
        if targets is None:
            # 層名と項目はどちらも「.」を含める。入力の区切りで切り、長い層名から照合する。
            for i in reversed([j for j, ch in enumerate(label) if ch == "."]):
                name = resolve(layers, label[:i])
                if name:
                    names, field = [name], label[i+1:]
                    break
            else:
                head, _, field = label.partition(".")
                if not field:
                    raise ValueError(f"調整先 {label} がありません。層.項目、全体の {' / '.join(WHOLE)}"+(f"、または {' / '.join(controls)}" if controls else ""))
                names = pick(result, head)
            if not field or field in ("type", "name"):
                raise ValueError(f"調整先 {label} がありません。--info で確認してください")
            targets = [dict(layer=n, field=named(layers[n], field)) for n in names]
        for t in targets:
            q, field = result if t["layer"] is None else layers[t["layer"]], t["field"]
            old = deepcopy(get(q, field))
            new = deepcopy(value)
            if plus:
                if relative:
                    raise ValueError(f"{text} は、足す数を書きます。例 {label}+=0.2")
                default = 0 if old is None and field == "start" else old
                new = _add(default, new if plus[2] == "+" else _scale(new, -1, label), label)
            elif relative:
                new = _scale(shown(q, field) if old is None and t["layer"] is not None else old, value, label)
                if field.rpartition(".")[2] in INTS:                # 個数は四捨五入
                    new = max(1, int(new+.5)) if type(new) in (int, float) else new
            if t["layer"] is None:
                result[field] = new
                sized.add(field)
            else:
                _put(q, field, new)
            changes.append(dict(layer=t["layer"] or "全体", field=field, before=old, after=new))
    n = result["frames"]
    if "frames" in sized and "columns" not in sized and type(n) is int and 2 <= n <= 512 and n % result["columns"]:
        from .recipes import grid                        # 長さだけを変えたときは、並べ方を合わせる
        fit = grid(result, n)
        for k in ("frames", "columns", "size"):
            if fit[k] != result[k]:
                changes.append(dict(layer="全体", field=k, before=result[k], after=fit[k]))
        result = fit
    return validate(result), changes


def differ(a, b, fields=("colors", "glow", "material.soft")):
    """塗り直しや画風で変わった所を、取り消せる形の記録にする"""
    from .stack import get
    new = {q["name"]: q for q in b["layers"]}
    return [dict(layer=q["name"], field=f, before=deepcopy(get(q, f)), after=deepcopy(get(new[q["name"]], f)))
            for q in a["layers"] for f in fields if q["name"] in new and get(q, f) != get(new[q["name"]], f)]


def lock_particles(d):
    """層番号に依存する旧設計の乱数を、無効な層も含めて明記する。"""
    result = deepcopy(d)
    changes = []
    for i,q in enumerate(result["layers"]):
        if q["type"]=="particles" and "seed" not in q:
            q["seed"] = i
            changes.append(dict(layer=q["name"],field="seed",before=None,after=i))
    return validate(result), changes


def revert(d, changes):
    """変更した項目が後から書き換わっていたら復元を止める。"""
    from .stack import get, _put, _drop
    result = deepcopy(d)
    layers = {q["name"]:q for q in result["layers"]}
    if not isinstance(changes,list) or not changes:
        raise ValueError("変更履歴が必要です")
    for c in reversed(changes):
        if (not isinstance(c,dict) or set(c)!={"layer","field","before","after"}
                or not isinstance(c["layer"],str) or not isinstance(c["field"],str)):
            raise ValueError("変更履歴の形式が違います")
        q = result if c["layer"]=="全体" and "全体" not in layers else layers.get(c["layer"],{})
        field = c["field"]
        if field in ("type","name") or get(q,field) != c["after"]:
            raise ValueError("現在の設計と変更履歴が一致しません")
        if c["before"] is None:
            _drop(q,field)
        else:
            _put(q,field,c["before"])
    return validate(result)
