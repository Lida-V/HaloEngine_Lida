# Copyright (c) 2026 Lida
"""置く物の設計値の一覧と確認。範囲外・知らない項目は、分かる言葉で断る。"""
from ..spec import N, C, E, B, SpecError, table
from .placement import SOLID

KIND = {"tree": "広葉樹", "cherry": "桜", "pine": "針葉樹", "rock": "岩", "pillar": "石の柱", "arch": "石のアーチ", "crystal": "水晶", "lamp": "灯り", "fence": "柵", "stairs": "石段（奥 +Y へ上る）", "house": "家", "tower": "塔", "bench": "長椅子", "torii": "鳥居", "flowers": "花", "grass": "草むら", "petals": "舞う物", "water": "池・湖", "path": "道（奥 +Y へ延びる）", "asset": "自作モデル（halo model の JSON）・GLB", "place": "場所の一式"}
COMMON = {"turn": N(-360, 360, 0., "向き 度（0=正面 −Y を向く。正で +X 側へ）"), "scale": N(.05, 20, 1., "大きさ（倍）"), "seed": N(0, 9999, 0, "ばらつきの種")}
def G(default, spacing, count=1): return {"count": N(1, 400, count, "数"), "arrange": E(["scatter", "line", "ring"], default, "並べ方：散らす・一列（奥へ）・輪（中心を向く）"), "spacing": N(.3, 60, spacing, "一列の間隔 m"), "jitter": N(0, 1, .25 if default == "scatter" else 0., "大きさのばらつき")}
RULES = {
    "tree": {**G("scatter", 7.), "height": N(1.5, 30, 6.5, "高さ m"), "color": C("#6fae4e", "葉の色"), "trunk": C("#7a5a45", "幹の色"), "full": N(.5, 1.5, 1., "葉の塊の大きさ（倍）")},
    "cherry": {**G("scatter", 7.), "height": N(1.5, 20, 5.6, "高さ m"), "color": C("#f6bfd2", "花の色"), "trunk": C("#5e4640", "幹の色"), "full": N(.5, 1.5, 1., "花の塊の大きさ（倍）")},
    "pine": {**G("scatter", 6.), "height": N(1.5, 40, 9., "高さ m"), "color": C("#3f7a5c", "葉の色"), "trunk": C("#6b4c3c", "幹の色"), "full": N(.5, 1.5, 1., "枝の広がり（倍）")},
    "rock": {**G("scatter", 3.), "size": N(.1, 12, 1.1, "大きさ m"), "color": C("#9a9aa2", "色"), "moss": N(0, 1, .4, "上面の苔（雪では雪）")},
    "pillar": {**G("line", 3.6), "height": N(.6, 20, 4.2, "高さ m"), "color": C("#dcd8ce", "色"), "broken": N(0, .9, 0., "折れて失われた割合")},
    "arch": {**G("line", 5.), "width": N(1., 12, 2.6, "口の幅 m"), "height": N(1.8, 14, 3.9, "高さ m"), "depth": N(.3, 4, .9, "奥行き m"), "color": C("#d8d2c4", "色")},
    "crystal": {**G("scatter", 2.5), "height": N(.1, 12, 1.4, "高さ m"), "color": C("#7fd0ff", "色"), "glow": N(0, 2, .45, "光り方"), "shards": N(1, 16, 7, "1株の本数")},
    "lamp": {**G("line", 7.), "style": E(["street", "toro", "post"], "street", "形：街灯・石灯籠・木の柱の提灯"), "height": N(.5, 8, 0., "高さ m（書かなければ形ごと）"), "color": C("#ffce85", "光の色"), "body": C("#3a4150", "本体の色"), "light": N(0, 3, 1., "明るさ（まわりを照らす）")},
    "fence": {**G("line", 6.), "length": N(1, 80, 6., "長さ m（左右 X へ延びる）"), "height": N(.3, 3, .95, "高さ m"), "style": E(["wood", "stone"], "wood", "形"), "color": C("#e9e2d2", "色")},
    "stairs": {**G("line", 10.), "steps": N(1, 80, 8, "段の数"), "width": N(.6, 14, 2.6, "幅 m"), "rise": N(.08, .3, .155, "1段の高さ m"), "tread": N(.2, .8, .34, "1段の奥行き m"), "terrace": N(0, 60, 0., "上の平らな土地の奥行き m（0 なら石段だけ）"), "terrace_width": N(0, 80, 0., "上の平らな土地の幅 m（0 なら奥行きと同じ）"), "color": C("#b9b5ac", "色")},
    "house": {**G("line", 14.), "style": E(["cottage", "shrine", "lodge"], "cottage", "形：洋風の家・社・木造宿"), "width": N(3, 16, 6.2, "幅 m"), "depth": N(3, 14, 5., "奥行き m"), "floors": N(1, 3, 1, "階の数"), "color": C("#f3e9d6", "壁の色"), "roof": C("#b5563f", "屋根の色"), "wood": C("#7b5238", "木の色"), "lit": N(0, 2, -1., "窓の明かり（書かなければ空の暗さに合わせる）")},
    "tower": {**G("line", 20.), "height": N(4, 60, 15., "壁の高さ m（屋根を除く）"), "width": N(2, 14, 5.4, "直径 m"), "top": E(["cone", "battlement"], "cone", "頂の形：とんがり屋根・胸壁"), "color": C("#cfc7b8", "壁の色"), "roof": C("#4a6fa5", "屋根の色"), "lit": N(0, 2, -1., "窓の明かり（書かなければ空の暗さに合わせる）")},
    "bench": {**G("line", 3.), "width": N(.5, 5, 1.5, "幅 m"), "color": C("#a9754b", "板の色")},
    "torii": {**G("line", 3.), "height": N(1.5, 20, 4.4, "高さ m"), "color": C("#d1452f", "色"), "cap": C("#2c2a33", "笠木・根元の色")},
    "flowers": {"count": N(1, 20000, 500, "花の数"), "height": N(.05, 1.5, .28, "丈 m"), "color": C("#ffffff", "花びらの色"), "color2": C("#ffd9e6", "混ぜる色"), "center": C("#f5c542", "中心の色"), "patch": N(0, 1, .6, "群れてかたまる度合い")},
    "grass": {"style": E(["tuft","fern"],"tuft","草・シダ"), "count": N(1, 20000, 1500, "株の数"), "height": N(.04, 2, .32, "丈 m"), "color": C("#8fc062", "色"), "patch": N(0, 1, .5, "群れてかたまる度合い")},
    "petals": {"count": N(1, 6000, 350, "数"), "kind": E(["sakura", "leaf", "snow", "firefly"], "sakura", "種類"), "size": N(.004, .3, .0, "大きさ m（書かなければ種類ごと）"), "height": N(.5, 40, 6., "舞う高さの範囲 m"), "speed": N(0, 4, 1., "落ちる速さ（倍）"), "wind": N(-5, 5, .5, "横の流れ m/秒（+X へ）"), "color": C("#f9c3d6", "色")},
    "water": {"size": N(.8, 120, 7., "半径 m"), "stretch": N(.3, 3, 1.3, "左右の伸び（倍）"), "wobble": N(0, 1, .35, "岸の曲がり"), "depth": N(.1, 10, 1.2, "深さ m"), "color": C("#4f9cc0", "色"), "lilies": N(0, 200, 0, "睡蓮の葉の数"), "stones": N(0, 200, 14, "岸の石の数")},
    "path": {"length": N(1, 200, 16., "長さ m"), "width": N(.4, 12, 1.8, "幅 m"), "curve": N(-40, 40, 0., "途中の曲がり m"), "kind": E(["dirt", "stone", "gravel"], "dirt", "種類：土・敷石・砂利"), "color": C("#c9ab82", "色")},
    "asset": {**G("line", 3.), "height": N(0, 60, 0., "高さ m（0 なら原寸）に合わせてから scale 倍"),
              "platform": B(False, "play で上向きの面（水平から45度まで）に乗れる足場にする。下から通過可")},
    "place": {"time": E(["morning", "day", "evening", "night"], "day", "時刻")},
}
DEFAULT_RADIUS = {"petals": (0, 9), "flowers": (3, 18), "grass": (3, 22)}
FREE = {"name": "名前（place）", "file": "モデルの JSON または GLB のパス（asset）", "to": "終わりの位置 [x, y]（path）"}
AUTO = {("lamp", "height"): 0., ("house", "lit"): -1., ("tower", "lit"): -1., ("petals", "size"): 0.}   # 「書かなければ」の印。範囲の確認をしない


def _pair(p, v, what):
    if not (isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(a, (int, float)) and not isinstance(a, bool) for a in v)): raise SpecError(f"{p}: [{what}] の2つの数で書いてください")
    return float(v[0]), float(v[1])


def check(i, it):
    """1つの item を確かめ、書かれていない値を初期値で埋める"""
    t = it.get("type"); p = f"world.items[{i}]"
    if t not in RULES: raise SpecError(f"{p}.type: {t!r} は使えません。使えるのは {', '.join(RULES)}")
    p += f"（{t} {KIND[t]}）"; own = {k for k, v in dict(place=("name",), asset=("file",), path=("to","points")).items() if k == t for k in v}; rules = {**COMMON, **RULES[t]}; know = {"type", "at", "radius", *own, *rules}; bad = [k for k in it if k not in know]
    if t in SOLID or t == "place":
        know.update(("id", "layout"))
        bad = [k for k in bad if k not in know]
    if bad: raise SpecError(f"{p}: 知らない項目 {', '.join(sorted(bad))}。使えるのは {', '.join(sorted(know - {'type'}))}")
    given = {k: v for k, v in it.items() if k in rules}; auto = [k for k in rules if (t, k) in AUTO and k not in given]; out = table(p, {k: r for k, r in rules.items() if k not in auto}, given); out.update({k: None for k in auto}); out["type"] = t; out["given"] = set(it)
    out["at"] = _pair(p + ".at", it.get("at", (0, 0)), "x, y")
    if max(abs(v) for v in out["at"]) > 600: raise SpecError(f"{p}.at: 原点から 600 m までに置いてください")
    r = it.get("radius"); r = DEFAULT_RADIUS.get(t, (6, 40)) if r is None else _pair(p + ".radius", r, "内側, 外側")
    if not 0 <= r[0] < r[1] <= 600: raise SpecError(f"{p}.radius: 0 ≦ 内側 ＜ 外側 ≦ 600 で書いてください")
    out["radius"] = tuple(r)
    for k in ("count", "steps", "floors", "seed", "shards", "lilies", "stones"):
        if k in out: out[k] = int(round(out[k]))
    if t == "asset" and (not isinstance(it.get("file"), str) or not it["file"].strip() or "\0" in it["file"]):
        raise SpecError(f"{p}.file: モデルの JSON または GLB のパスが必要です")
    if t == "place" and not it.get("name"): raise SpecError(f"{p}.name: 場所の名前が必要です")
    if t=="path" and "points" in it:
        from .routes import points,sample
        if {"at","turn","curve","length","to"} & it.keys():
            raise SpecError(f"{p}.points: at、turn、curve、length、to との併用はできません")
        out["points"]=points(it["points"],p+".points")
        sample(out["points"],.32,out["width"]*out["scale"],p+".points")
        out["at"]=tuple(out["points"][0])
    if t=="grass" and out["style"]=="fern" and "count" not in it:out["count"]=24
    if t=="grass" and out["style"]=="fern" and out["count"]>400:
        raise SpecError(f"{p}: シダは1群400株までです。count を指定してください")
    if "to" in it: out["to"] = _pair(p + ".to", it["to"], "x, y")
    for k in ("name", "file"):
        if k in it: out[k] = it[k]
    return out


def describe():
    """設計値の一覧（Markdown）"""
    L = ["すべての部品で使える項目：`at` [x, y] m、`radius` [内側, 外側] m（散らす範囲）、" + "、".join(f"`{k}` {r[4]}（{r[1]}〜{r[2]}、初期 {r[3]}）" for k, r in COMMON.items())]
    for t, rules in RULES.items():
        L += [f"\n### {t}　{KIND[t]}\n", "| 項目 | 範囲 | 初期値 | 意味 |", "|---|---|---|---|"]
        for k, (kind, a, b, d, x) in rules.items(): L.append(f"| `{k}` | {f'{a}〜{b}' if kind == 'num' else ' / '.join(a) if kind == 'enum' else '#RRGGBB' if kind == 'color' else 'true / false'} | {'自動' if (t, k) in AUTO else d} | {x} |")
        if t in ("asset", "path", "place"): L.append({"asset": "\n`file`：halo model の JSON または GLB のパス（必須、作品フォルダ基準）。全体の底面中央を at の地面に合わせます。", "path": "\n`to`：終わりの位置 [x, y]。または `points` で始点から終点までの通過点を指定。", "place": "\n`name`：場所の名前（必須）"}[t])
    L.append("\n配置物と place は id（識別名）と layout（複製ごとの at・lift・turn・scale）に対応。python -m halo layout 作品 --list で対象を確認。")
    return "\n".join(L)
