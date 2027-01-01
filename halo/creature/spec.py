# Copyright (c) 2026 Lida
"""身体の構造の定義（JSON）を読み、組み立てる前に全部の間違いを場所つきで挙げる。

長さ m、質量 kg、力 N、角度 度。座標は骨格座標（正面 +X、本人の左 +Y、上 +Z）。
節の中の場所は、割合 0〜1（付け根→先）か、休止姿勢での付け根からの差 [x,y,z] で書く。

{"schema":1, "name":"…", "basis":"数値の根拠（推定値か計測値か）",
 "root":{"segment":"胴","at":[0,0,.5]},
 "segments":[{"id","length","dir":[x,y,z],"mass","com":割合か差,"radius":m または "inertia":[軸まわり,横]}],
 "joints":[{"id","parent","child","at":場所,"dof":[{"id","axis":[x,y,z],"range":[下限,上限]}]}],   dof が空なら固定
 "supports":[{"id","segment","kind":"foot/hand/tail/other","points":[場所…],"friction":.6,"max_load":N}],
 "muscles":[{"id","path":[{"segment","at"}…],"rest_length":m,"max_force":N,"fiber":m,"speed":10}],  両端が付着点、間が経由点。
   関節に巻き付く所は、その関節の親と子の点の間に {"joint","dof","arm":m} を挟む。角度で変わるときは "arm":[[度,m],…]。
   正の arm は、引くと自由度が正へ回る。fiber は筋の線維の長さ、speed は1秒に縮める線維の長さの倍数（省くと力は長さと速さによらない）
 "floor":{"forward":度,"left":度}                                                               床の傾き（前・左が高いとき正）。座標は床に合わせる
 "wings":[{"id","segment","span":[場所,場所],"chord":[付け根 m,先 m],"front":[x,y,z]}],         翼の面。front は前の縁の向き
 "flap":{"period","joints":{関節:{自由度:[中央の度,振れ幅の度,位相]}},"speed":m/秒,"pitch":度}}     羽ばたきの1周期
 "poses":{"名前":{"root":[x,y,z],"pitch":度,"joints":{関節:{自由度:度}},"feet":{支持:[x,y]},"balance":true か縁までの余裕 m}},
 "gait":{"pose","period","stride","duty","lift","phase":{支持:0〜1},"frames"}}

id が .L で終わる項目に "mirror":true を書くと、左右反転した .R も作る。軸は、同じ角度で左右対称に動く向きにする。
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent/"samples"
KINDS = ("foot", "hand", "tail", "other")

KEYS = dict(
    top=("schema name basis root segments joints".split(), "supports muscles poses gait floor wings flap".split()),
    floor=([], "forward left".split()),
    wings=("id segment span chord front".split(), "strips axis mirror".split()),
    flap=("period joints".split(), "speed climb pitch frames".split()),
    root=("segment at".split(), []),
    segments=("id length dir mass com".split(), "radius inertia mirror".split()),
    joints=("id parent child at dof".split(), ["mirror"]),
    dof=("id axis range".split(), []),
    supports=("id segment kind points friction".split(), "max_load mirror".split()),
    muscles=("id path".split(), "rest_length max_force fiber speed mirror".split()),
    path=("segment at".split(), []),
    wrap=("joint dof arm".split(), []),
    poses=([], "root pitch joints feet balance".split()),
    gait=("pose period stride duty lift phase".split(), ["frames"]),
)


class CreatureError(ValueError):
    """errors に「場所: 理由」を全部持つ。"""
    def __init__(self, errors):
        self.errors = list(errors)
        super().__init__(f"身体の定義に{len(self.errors)}件の間違い\n" + "\n".join(self.errors))


class Check:
    def __init__(self):
        self.errors = []

    def bad(self, where, why):
        # 左右反転した側の同じ間違いは、元の項目を直せば消えるので繰り返さない。
        if f"{where.replace('）の右', '）')}: {why}" not in self.errors:
            self.errors.append(f"{where}: {why}")

    def keys(self, value, kind, where):
        """知らない項目と足りない項目を挙げる。使える辞書なら True。"""
        if not isinstance(value, dict):
            self.bad(where, "{…} で書いてください")
            return False
        need, more = KEYS[kind]
        for k in value:
            if k not in need and k not in more:
                self.bad(f"{where}.{k}", f"知らない項目です。使えるのは {' '.join(need+more)}")
        lost = [k for k in need if k not in value]
        for k in lost:
            self.bad(f"{where}.{k}", "必要な項目がありません")
        return not lost

    def text(self, v, where):
        if isinstance(v, str) and v.strip():
            return True
        self.bad(where, "空でない文字で書いてください")
        return False

    def number(self, v, where, low=None, high=None, above=None):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
            self.bad(where, f"{v!r} は有限の数ではありません")
        elif above is not None and v <= above:
            self.bad(where, f"{v} は {above} より大きくしてください")
        elif low is not None and v < low:
            self.bad(where, f"{v} は {low} 以上にしてください")
        elif high is not None and v > high:
            self.bad(where, f"{v} は {high} 以下にしてください")
        else:
            return True
        return False

    def vector(self, v, where, n=3, unit=False):
        if not isinstance(v, (list, tuple)) or len(v) != n:
            self.bad(where, f"{n}個の数の列にしてください")
            return False
        if not all([self.number(x, f"{where}[{i}]") for i, x in enumerate(v)]):
            return False
        if unit and np.linalg.norm(v) < 1e-9:
            self.bad(where, "長さ0の向きです")
            return False
        return True

    def place(self, v, where):
        if isinstance(v, (list, tuple)):
            return self.vector(v, where)
        return self.number(v, where, 0, 1)


def _mirror(kind, item):
    """左の項目から右を作る。回転の軸は鏡に映すと向きが逆になるので、同じ角度で対称に動く符号へそろえる。"""
    def name(x):
        return x[:-2]+".R" if isinstance(x, str) and x.endswith(".L") else x

    def flip(v):
        return [v[0], -v[1], v[2]] if isinstance(v, list) and len(v) == 3 else v

    r = {k: v for k, v in item.items() if k != "mirror"}
    for k in ("id", "parent", "child", "segment"):
        if k in r:
            r[k] = name(r[k])
    for k in ("dir", "com", "at"):
        if k in r:
            r[k] = flip(r[k])
    if kind == "joints" and isinstance(r.get("dof"), list):
        r["dof"] = [dict(d, axis=[-d["axis"][0], d["axis"][1], -d["axis"][2]])
                    if isinstance(d, dict) and isinstance(d.get("axis"), list) and len(d["axis"]) == 3
                    and all(isinstance(x, (int, float)) for x in d["axis"]) else d for d in r["dof"]]
    if kind == "supports" and isinstance(r.get("points"), list):
        r["points"] = [flip(v) for v in r["points"]]
    if kind == "wings":
        for k in ("span", "front"):
            if isinstance(r.get(k), list):
                r[k] = flip(r[k]) if k == "front" else [flip(v) for v in r[k]]
    if kind == "muscles" and isinstance(r.get("path"), list):
        r["path"] = [p if not isinstance(p, dict) else dict(p, joint=name(p["joint"])) if "joint" in p
                     else dict(p, segment=name(p.get("segment")), at=flip(p.get("at"))) for p in r["path"]]
    return r


def _items(c, raw, kind):
    """(場所, 項目) の列。鏡の項目は元の行の場所で示す。"""
    rows = raw.get(kind, [])
    if not isinstance(rows, list):
        c.bad(kind, "[…] の列で書いてください")
        return []
    out, seen = [], set()
    for n, item in enumerate(rows):
        where = f"{kind}[{n}]"
        if not c.keys(item, kind, where) or not c.text(item["id"], where+".id"):
            continue
        where += f"（{item['id']}）"
        pair = [(where, {k: v for k, v in item.items() if k != "mirror"})]
        if item.get("mirror") not in (None, True, False):
            c.bad(where+".mirror", "true か false にしてください")
        elif item.get("mirror"):
            if not item["id"].endswith(".L"):
                c.bad(where+".mirror", "id が .L で終わる項目だけ左右反転できます")
            else:
                try:
                    pair.append((where+"の右", _mirror(kind, item)))
                except TypeError:
                    pass  # 数でない座標は元の項目の検査で場所を示す。
        for w, x in pair:
            if x["id"] in seen:
                c.bad(w+".id", f"「{x['id']}」が重複しています")
                continue
            seen.add(x["id"])
            out.append((w, x))
    return out


def _segments(c, rows):
    for w, s in rows:
        c.number(s["length"], w+".length", above=0)
        c.vector(s["dir"], w+".dir", unit=True)
        c.number(s["mass"], w+".mass", low=0)
        c.place(s["com"], w+".com")
        if ("radius" in s) == ("inertia" in s):
            c.bad(w, "radius（円柱とみなす太さ）か inertia（慣性）のどちらか一方を書いてください")
        elif "radius" in s:
            c.number(s["radius"], w+".radius", above=0)
        elif c.vector(s["inertia"], w+".inertia", 2):
            axial, across = s["inertia"]
            if min(axial, across) < 0:
                c.bad(w+".inertia", "負の慣性です")
            elif axial > 2*across+1e-12:
                c.bad(w+".inertia", f"軸まわり {axial} は横 {across} の2倍を超えられません")
    if rows and not c.errors and sum(s["mass"] for _, s in rows) <= 0:
        c.bad("segments", "質量の合計が0です")


def _known(c, name, table, where, what):
    if name in table:
        return True
    c.bad(where, f"「{name}」という{what}はありません")
    return False


def _joints(c, rows, segments, root):
    parent = {}
    for w, j in rows:
        ok = _known(c, j["parent"], segments, w+".parent", "節") & _known(c, j["child"], segments, w+".child", "節")
        c.place(j["at"], w+".at")
        if ok:
            if j["parent"] == j["child"]:
                c.bad(w+".child", "親と子が同じ節です")
            elif j["child"] in parent:
                c.bad(w+".child", f"「{j['child']}」の親が2つあります（先の親は「{parent[j['child']]}」）")
            elif j["child"] == root:
                c.bad(w+".child", f"起点の節「{root}」に親を付けています")
            else:
                parent[j["child"]] = j["parent"]
        if not isinstance(j["dof"], list) or len(j["dof"]) > 3:
            c.bad(w+".dof", "0〜3個の列にしてください")
            continue
        seen = set()
        for n, d in enumerate(j["dof"]):
            q = f"{w}.dof[{n}]"
            if not c.keys(d, "dof", q):
                continue
            if c.text(d["id"], q+".id"):
                if d["id"] in seen:
                    c.bad(q+".id", f"「{d['id']}」が重複しています")
                seen.add(d["id"])
            c.vector(d["axis"], q+".axis", unit=True)
            if c.vector(d["range"], q+".range", 2):
                a, b = d["range"]
                if a >= b:
                    c.bad(q+".range", f"可動域が逆転しています（下限 {a} が上限 {b} 以上）")
                elif a < -180 or b > 180:
                    c.bad(q+".range", "-180〜180度の中で書いてください")
    # 親をたどって起点へ着くか。輪と、離れた節を分けて示す。
    for s in segments:
        path, at = [], s
        while at != root and at in parent and at not in path:
            path.append(at)
            at = parent[at]
        if at in path:
            if s == min(path[path.index(at):]):
                c.bad("joints", f"親子が輪になっています（{' → '.join(path[path.index(at):]+[at])}）")
        elif at != root and s == at:
            c.bad("joints", f"節「{s}」が起点「{root}」につながっていません")


def _path(c, path, table, w):
    points = [v for v in path if not (isinstance(v, dict) and "joint" in v)] if isinstance(path, list) else []
    if len(points) < 2:
        c.bad(w, "付着点を2つ以上書いてください")
        return
    used, before = [], None
    for n, v in enumerate(path):
        q = f"{w}[{n}]"
        if not isinstance(v, dict) or "joint" not in v:
            if c.keys(v, "path", q):
                c.place(v["at"], q+".at")
                if _known(c, v["segment"], table["segments"], q+".segment", "節"):
                    used.append(v["segment"])
            before = v
        elif c.keys(v, "wrap", q):
            _arm(c, v["arm"], q+".arm")
            if not _known(c, v["joint"], table["joints"], q+".joint", "関節"):
                continue
            j = table["joints"][v["joint"]]
            _known(c, v["dof"], {d.get("id") for d in j["dof"] if isinstance(d, dict)} if isinstance(j["dof"], list) else (), q+".dof", "自由度")
            after = next((x for x in path[n+1:] if isinstance(x, dict) and "joint" not in x), None)
            ends = [x.get("segment") if isinstance(x, dict) else None for x in (before, after)]
            if set(ends) != {j["parent"], j["child"]}:
                c.bad(q, f"「{v['joint']}」に巻き付くには、前後の点を「{j['parent']}」と「{j['child']}」に置いてください")
    if len(used) == len(points) and len(set(used)) == 1:
        c.bad(w, "全部の点が同じ節にあり、関節をまたいでいません")


def _arm(c, v, w):
    """腕の長さ。1つの数か、角度の順に並べた [[度, m], …]"""
    if not isinstance(v, list):
        if c.number(v, w) and v == 0:
            c.bad(w, "0 では力が伝わりません")
        return
    if len(v) < 2:
        c.bad(w, "角度ごとの腕は [[度, m], [度, m]] のように2つ以上書いてください")
        return
    if not all([c.vector(x, f"{w}[{n}]", 2) for n, x in enumerate(v)]):
        return
    if any(b[0] <= a[0] for a, b in zip(v, v[1:])):
        c.bad(w, "角度は小さい順に並べてください")
    if all(x[1] == 0 for x in v):
        c.bad(w, "0 では力が伝わりません")


def _wings(c, rows, table):
    for w, m in rows:
        _known(c, m["segment"], table["segments"], w+".segment", "節")
        c.vector(m["front"], w+".front", unit=True)
        if not isinstance(m["span"], list) or len(m["span"]) != 2:
            c.bad(w+".span", "付け根と先の2つの場所を書いてください")
        else:
            for n, v in enumerate(m["span"]):
                c.place(v, f"{w}.span[{n}]")
        if c.vector(m["chord"], w+".chord", 2) and (min(m["chord"]) < 0 or max(m["chord"]) <= 0):
            c.bad(w+".chord", "0 以上の幅を書いてください")
        if "strips" in m and (type(m["strips"]) is not int or not 1 <= m["strips"] <= 60):
            c.bad(w+".strips", "1〜60 の整数にしてください")
        if "axis" in m:
            c.number(m["axis"], w+".axis", 0, 1)


def _flap(c, g, joints, wings):
    if not c.keys(g, "flap", "flap"):
        return
    c.number(g["period"], "flap.period", above=0)
    for k in ("speed", "climb"):
        if k in g:
            c.number(g[k], "flap."+k)
    if "pitch" in g:
        c.number(g["pitch"], "flap.pitch", -90, 90)
    if "frames" in g and (type(g["frames"]) is not int or not 16 <= g["frames"] <= 2000):
        c.bad("flap.frames", "16〜2000 の整数にしてください")
    if not wings:
        c.bad("flap", "羽ばたくには wings（翼の面）が要ります")
    if not isinstance(g["joints"], dict):
        c.bad("flap.joints", "{関節:{自由度:[中央,振れ幅,位相]}} で書いてください")
        return
    for j, turn in g["joints"].items():
        q = f"flap.joints.{j}"
        if not _known(c, j, joints, q, "関節"):
            continue
        dof = {d["id"] for d in joints[j]["dof"]}
        if not isinstance(turn, dict):
            c.bad(q, "{自由度:[中央,振れ幅,位相]} で書いてください")
            continue
        for d, v in turn.items():
            if _known(c, d, dof, f"{q}.{d}", "自由度"):
                c.vector(v, f"{q}.{d}")


def _poses(c, raw, joints, supports):
    poses = raw.get("poses", {})
    if not isinstance(poses, dict):
        c.bad("poses", "{名前:{…}} で書いてください")
        return {}
    for name, p in poses.items():
        w = f"poses.{name}"
        if c.keys(p, "poses", w):
            read_pose(c, p, joints, supports, w)
    return poses


def read_pose(c, p, joints, supports, w):
    if "root" in p:
        c.vector(p["root"], w+".root")
    if "pitch" in p:
        c.number(p["pitch"], w+".pitch", -180, 180)
    if "balance" in p and not isinstance(p["balance"], bool):
        c.number(p["balance"], w+".balance", above=0)
    for kind in ("joints", "feet"):
        if not isinstance(p.get(kind, {}), dict):
            c.bad(f"{w}.{kind}", "{名前:…} で書いてください")
            return
    if p.get("balance") and not p.get("feet"):
        c.bad(w+".balance", "feet に支える場所を書いた姿勢でだけ使えます")
    for j, turn in p.get("joints", {}).items():
        q = f"{w}.joints.{j}"
        if not _known(c, j, joints, q, "関節"):
            continue
        dof = {d["id"]: d for d in joints[j]["dof"]}
        if not isinstance(turn, dict):
            c.bad(q, "{自由度:度} で書いてください")
            continue
        for k, v in turn.items():
            if _known(c, k, dof, f"{q}.{k}", "自由度") and c.number(v, f"{q}.{k}"):
                a, b = dof[k]["range"]
                if not a <= v <= b:
                    c.bad(f"{q}.{k}", f"{v}度は可動域 {a}〜{b}度の外です")
    for s, xy in p.get("feet", {}).items():
        if _known(c, s, supports, f"{w}.feet.{s}", "支持"):
            c.vector(xy, f"{w}.feet.{s}", 2)


def _gait(c, g, poses, supports):
    if not c.keys(g, "gait", "gait"):
        return
    c.number(g["period"], "gait.period", above=0)
    c.number(g["stride"], "gait.stride")
    if c.number(g["duty"], "gait.duty", above=0) and g["duty"] >= 1:
        c.bad("gait.duty", "着いている割合は1より小さくしてください")
    c.number(g["lift"], "gait.lift", low=0)
    n = g.get("frames", 120)
    if isinstance(n, bool) or not isinstance(n, int) or not 24 <= n <= 1000:
        c.bad("gait.frames", "24〜1000の整数にしてください")
    if not isinstance(g["phase"], dict) or not g["phase"]:
        c.bad("gait.phase", "{支持:0〜1} で書いてください")
        return
    for s, v in g["phase"].items():
        if _known(c, s, supports, f"gait.phase.{s}", "支持") and c.number(v, f"gait.phase.{s}", 0) and v >= 1:
            c.bad(f"gait.phase.{s}", "0以上1未満にしてください")
    if _known(c, g["pose"], poses, "gait.pose", "姿勢") and isinstance(poses[g["pose"]], dict):
        feet = poses[g["pose"]].get("feet", {})
        if set(feet) != set(g["phase"]):
            c.bad("gait.phase", f"姿勢「{g['pose']}」の feet と同じ支持を書いてください（{' '.join(feet) or 'なし'}）")


def validate(raw):
    """間違いが1つでもあれば CreatureError。戻り値は左右をそろえた定義（元の辞書は変えない）。"""
    c = Check()
    if not c.keys(raw, "top", "定義"):
        raise CreatureError(c.errors)
    if raw["schema"] != 1 or isinstance(raw["schema"], bool):
        c.bad("schema", "1 にしてください")
    c.text(raw["name"], "name")
    c.text(raw["basis"], "basis")
    rows = {k: _items(c, raw, k) for k in ("segments", "joints", "supports", "muscles", "wings")}
    table = {k: {x["id"]: x for _, x in v} for k, v in rows.items()}
    if not table["segments"]:
        c.bad("segments", "節が1つもありません")
    _segments(c, rows["segments"])
    root = None
    if c.keys(raw["root"], "root", "root"):
        c.vector(raw["root"]["at"], "root.at")
        if _known(c, raw["root"]["segment"], table["segments"], "root.segment", "節"):
            root = raw["root"]["segment"]
    if root is not None:
        _joints(c, rows["joints"], table["segments"], root)
    for w, s in rows["supports"]:
        _known(c, s["segment"], table["segments"], w+".segment", "節")
        if s["kind"] not in KINDS:
            c.bad(w+".kind", f"{' '.join(KINDS)} から選んでください")
        if not isinstance(s["points"], list) or not s["points"]:
            c.bad(w+".points", "1点以上の列にしてください")
        else:
            for n, v in enumerate(s["points"]):
                c.place(v, f"{w}.points[{n}]")
        c.number(s["friction"], w+".friction", low=0)
        if "max_load" in s:
            c.number(s["max_load"], w+".max_load", above=0)
    for w, m in rows["muscles"]:
        _path(c, m["path"], table, w+".path")
        for k in ("rest_length", "max_force", "fiber", "speed"):
            if k in m:
                c.number(m[k], f"{w}.{k}", above=0)
        if "fiber" in m and not {"rest_length", "max_force"} <= set(m):
            c.bad(w+".fiber", "rest_length と max_force も書いてください")
        if "speed" in m and "fiber" not in m:
            c.bad(w+".speed", "fiber も書いてください")
    _wings(c, rows["wings"], table)
    if "floor" in raw and c.keys(raw["floor"], "floor", "floor"):
        for k, v in raw["floor"].items():
            c.number(v, "floor."+k, -60, 60)
    if c.errors:  # 骨組みが読めないうちに姿勢を調べると、同じ原因を何度も挙げてしまう。
        raise CreatureError(c.errors)
    poses = _poses(c, raw, table["joints"], table["supports"])
    if "gait" in raw:
        _gait(c, raw["gait"], poses, table["supports"])
    if "flap" in raw:
        _flap(c, raw["flap"], table["joints"], table["wings"])
    if c.errors:
        raise CreatureError(c.errors)
    return dict(raw, poses=poses, **{k: [x for _, x in v] for k, v in rows.items()})


def _pairs(pairs):
    d = dict(pairs)
    if len(d) != len(pairs):
        twice = sorted({k for k, _ in pairs if sum(k == x for x, _ in pairs) > 1})
        raise CreatureError([f"JSON: 同じ項目を2回書いています（{' '.join(twice)}）"])
    return d


def names():
    return sorted(p.stem for p in HERE.glob("*.json"))


def read(source):
    """見本の名前か JSON のパスを読んで検査する。"""
    p = HERE/f"{source}.json"
    p = p if p.is_file() else Path(source)
    if not p.is_file():
        raise CreatureError([f"{source}: ファイルがありません。見本は {' '.join(names())}"])
    try:
        raw = json.loads(p.read_text("utf8"), object_pairs_hook=_pairs)
    except json.JSONDecodeError as e:
        raise CreatureError([f"{p.name} {e.lineno}行{e.colno}文字目: JSON として読めません（{e.msg}）"]) from None
    return validate(raw)
