"""音場の名前・強さ・聞く環境。配布前の検査でも読むので、標準ライブラリだけで書く。"""
import math
import re

# 吸音率 250 Hz・1 kHz・4 kHz。一般的な建築音響の表にある範囲の代表値で、特定の製品の測定値ではない。
MATERIALS = {
    "stone": (.02, .03, .05), "concrete": (.01, .02, .03), "rock": (.05, .07, .10), "marble": (.01, .01, .02),
    "wood": (.15, .10, .08), "plaster": (.12, .05, .05), "tile": (.01, .015, .02), "glass": (.20, .08, .03),
    "metal": (.04, .05, .05), "carpet": (.08, .35, .60), "curtain": (.25, .60, .70), "tatami": (.15, .30, .45),
    "grass": (.15, .45, .70), "soil": (.20, .40, .60), "sand": (.20, .45, .60), "snow": (.45, .90, .95),
    "water": (.01, .01, .03), "brick": (.03, .04, .07), "foliage": (.15, .35, .60), "open": (1., 1., 1.)}
FACES = ("x0", "x1", "y0", "y1", "floor", "ceiling")

# 囲まれた場所は size・材質・extra（物や人の吸音面積 m2）から残響時間を計算する。
# 屋外は rt（低・中・高の秒）、level（基準距離での響きの振幅）、wait（最初の響きまでの秒）を直接持つ。
PLACES = {
    "simulate": dict(names=("シミュレーション", "場面", "計算"), faces=(), rt=None),      # 場面の形と材質から計算する（simulate.py）
    "free": dict(names=("響きなし", "無響"), faces=(), rt=None),
    "field": dict(names=("野外", "屋外", "野原", "草原"), size=(60, 60, 30), faces=("floor",), floor="grass",
                  rt=(.5, .4, .25), level=.025, wait=.02),
    "snowfield": dict(names=("雪原", "雪山"), size=(60, 60, 30), faces=("floor",), floor="snow",
                      rt=(.4, .3, .15), level=.01, wait=.02),
    "forest": dict(names=("森", "森林", "林"), size=(40, 40, 20), faces=("floor",), floor="soil",
                   rt=(1.1, 1., .55), level=.055, wait=.03),
    "street": dict(names=("街", "街路", "市街", "路地"), size=(12, 80, 30), faces=("floor", "x0", "x1"), walls="plaster",
                   floor="concrete", rt=(1.5, 1.3, .8), level=.14, wait=.03),
    "valley": dict(names=("谷", "峡谷", "山"), size=(120, 200, 80), faces=("floor",), floor="soil",
                   rt=(2.8, 2.4, 1.2), level=.09, wait=.35),
    "room": dict(names=("部屋", "室内", "居間"), size=(5, 4, 2.5), walls="plaster", floor="wood", ceiling="plaster",
                 extra=(5, 9, 10)),
    "bathroom": dict(names=("浴室", "風呂"), size=(2.2, 2., 2.3), walls="tile", floor="tile", ceiling="plaster",
                     extra=(.8, 1., 1.2)),
    "dojo": dict(names=("道場", "和室"), size=(12, 9, 4), walls="wood", floor="tatami", ceiling="wood", extra=(4, 6, 8)),
    "corridor": dict(names=("廊下", "通路"), size=(2.5, 24, 3), walls="stone", floor="stone", ceiling="stone", extra=(8, 10, 12)),
    "dungeon": dict(names=("地下牢", "石室", "ダンジョン", "地下"), size=(8, 6, 3), walls="stone", floor="stone", ceiling="stone",
                    extra=(5, 7, 9)),
    "hall": dict(names=("大広間", "ホール", "広間"), size=(22, 14, 9), walls="marble", floor="marble", ceiling="plaster",
                 extra=(110, 140, 150)),
    "cathedral": dict(names=("聖堂", "大聖堂", "教会"), size=(60, 25, 22), walls="stone", floor="stone", ceiling="stone",
                      extra=(500, 600, 650)),
    "cave": dict(names=("洞窟", "洞穴", "鍾乳洞"), size=(30, 14, 9), walls="rock", floor="rock", ceiling="rock",
                 extra=(20, 45, 80)),
    "arena": dict(names=("闘技場", "競技場", "アリーナ"), size=(60, 50, 18), walls="stone", floor="sand", ceiling="open")}
STYLES = {"リアル": 0., "写実": 0., "real": 0., "自然": .2, "natural": .2, "標準": .35, "standard": .35, "ゲーム": .6, "game": .6,
          "アニメ": .8, "anime": .8, "演出": .8, "drama": .8, "誇張": 1.}
OUTPUTS = {"ヘッドホン": "headphones", "イヤホン": "headphones", "headphones": "headphones",
           "スピーカー": "speakers", "speakers": "speakers"}
NIGHT = {"夜": 1., "夜間": 1., "小音量": 1., "night": 1.}
KEYS = ("place", "style", "output", "night", "loudness", "ceiling", "duck", "important", "delay", "reverb", "early",
        "room", "areas", "head_radius", "temperature", "humidity", "extent", "simulate", "toward", "decay", "adjust")
SIMULATE = ("points", "spacing", "radius", "probes", "rays", "materials")

# 音ごとの調整。1 は計算どおり、0 はその計算を効かせない。gain と keep は dB。
AMOUNTS = ("distance", "air", "walls", "doppler", "delay", "early", "reverb")
TONES = {"そのまま": {},
         "はっきり": dict(distance=.7, air=.5, walls=.4, early=.6, reverb=.5, keep=-18.),
         "主役": dict(distance=.4, air=.2, walls=.15, doppler=.6, delay=0., early=.5, reverb=.35, keep=-8., center=.3, important=True),
         "響かせる": dict(early=1.3, reverb=1.7),
         "計算なし": dict(sim=0.)}
TARGETS = {"物理": "physics", "人物": "actor", "環境": "environment", "効果音": "effects", "ゲーム": "game",
           "打撃": "hit", "足音": "step", "着地": "land", "摩擦": "slide", "転がり": "roll", "衣擦れ": "cloth", "金具": "gear",
           "水音": "splash", "録音": "clip", "爆発": "blast", "破片": "debris"}
KNOWN = {*TARGETS.values(), "get", "stomp", "hurt", "win", "lose"}
_NAMES = {n: k for k, p in PLACES.items() for n in (k, *p["names"])}

# 物理どおり（0）と、演出（1）の両端。間は直線でつなぐ。
# 演出では当たりをはっきり聞かせるため、響き（wet・rt・early）は計算より控える。響かせたい音は TONES の「響かせる」で足す。
REAL = dict(fall=1., cap=4., doppler=1., delay=1., cue=1., itd=1., width=1., air=1., near=1., wet=1., rt=1., early=1.,
            duck=3., clear=1., extent=1.)
DRAMA = dict(fall=.7, cap=3., doppler=1.5, delay=0., cue=1.3, itd=1.15, width=1.35, air=1.4, near=1.6, wet=.4, rt=.8,
             early=.8, duck=9., clear=.55, extent=1.6)


def place(name, path="hearing.place"):
    if not isinstance(name, str) or name not in _NAMES:
        raise ValueError(f"{path}: {name!r} は未登録です。使用可能 " + "、".join(p["names"][0] for p in PLACES.values()))
    return _NAMES[name]


def places():
    return {k: list(p["names"]) for k, p in PLACES.items()}


def words(text):
    """「洞窟 演出 スピーカー 夜」のような短い指示を設定へ直す。知らない言葉は止める。"""
    out = {}
    def put(key, value, word):
        if key in out: raise ValueError(f"hearing: 「{word}」と重なる指定があります")
        out[key] = value
    for w in filter(None, re.split(r"[\s・、,，/＋+]+", text.strip())):
        if w in _NAMES: put("place", w, w)
        elif w in STYLES: put("style", STYLES[w], w)
        elif w in OUTPUTS: put("output", OUTPUTS[w], w)
        elif w in NIGHT: put("night", 1., w)
        else: raise ValueError(f"hearing: 「{w}」は分かりません。場所 " + "・".join(p["names"][0] for p in PLACES.values())
                               + "、強さ リアル・自然・標準・ゲーム・アニメ・演出・誇張、聞く環境 ヘッドホン・スピーカー・夜")
    if not out: raise ValueError("hearing: 場所や強さを指定してください")
    return out


def _num(v, path, lo, hi):
    if type(v) not in (int, float) or not math.isfinite(v) or not lo <= v <= hi:
        raise ValueError(f"{path}: {lo}〜{hi} の有限な数を指定してください")
    return float(v)


def _only(d, keys, path):
    if not isinstance(d, dict): raise ValueError(f"{path}: 辞書か短い指示の文字列を指定してください")
    for k in d:
        if k not in keys: raise ValueError(f"{path}.{k}: 未定義です。使用可能 " + ", ".join(keys))


def _room(base, room, path):
    """名前の付いた場所に、大きさ・材質の上書きを重ねる。"""
    p = dict(PLACES[base], key=base)
    if room is None: return p
    _only(room, ("size", "walls", "floor", "ceiling", "extra", "box"), path)
    if p.get("rt"):
        raise ValueError(f"{path}: 屋外の場所には使えません。部屋・洞窟などを選んでください")
    if "rt" in p: raise ValueError(f"{path}: 響きなしには使えません")
    if "box" in room:
        b = room["box"]
        if not isinstance(b, list) or len(b) != 2 or any(not isinstance(v, list) or len(v) != 3 for v in b):
            raise ValueError(f"{path}.box: [[x,y,z],[x,y,z]] が必要です")
        lo, hi = ([_num(x, path + ".box", -1e6, 1e6) for x in v] for v in b)
        if "size" in room: raise ValueError(f"{path}: size と box は同時に使えません")
        p["box"], p["size"] = (lo, hi), tuple(h - l for l, h in zip(lo, hi))
    if "size" in room:
        if not isinstance(room["size"], list) or len(room["size"]) != 3: raise ValueError(f"{path}.size: [幅, 奥行, 高さ] m")
        p["size"] = tuple(room["size"])
    p["size"] = tuple(_num(v, path + ".size", 1.5, 300) for v in p["size"])
    for k in ("walls", "floor", "ceiling"):
        if k in room:
            if room[k] not in MATERIALS: raise ValueError(f"{path}.{k}: " + ", ".join(MATERIALS))
            p[k] = room[k]
    if "extra" in room:
        if not isinstance(room["extra"], list) or len(room["extra"]) != 3: raise ValueError(f"{path}.extra: 低・中・高の吸音面積 m2")
        p["extra"] = tuple(_num(v, path + ".extra", 0, 1e5) for v in room["extra"])
    elif "size" in room or "box" in room:       # 人や家具の吸音は床面積に比例させる
        was, now = PLACES[base]["size"], p["size"]
        p["extra"] = tuple(v * now[0] * now[1] / (was[0] * was[1]) for v in p.get("extra", (0, 0, 0)))
    return p


def tone(value, path):
    """調整1つ。名前だけでも、名前に値を重ねても書ける。"""
    if isinstance(value, str): value = {"use": value}
    _only(value, ("use", "sim", *AMOUNTS, "gain", "keep", "center", "important"), path)
    name = value.get("use", "そのまま")
    if name not in TONES: raise ValueError(f"{path}.use: " + "・".join(TONES))
    out = dict(TONES[name])
    for k, v in value.items():
        if k == "use": continue
        if k == "important":
            if type(v) is not bool: raise ValueError(f"{path}.important: true / false")
            out[k] = v
        else: out[k] = _num(v, f"{path}.{k}", *dict(gain=(-40, 24), keep=(-60, 6), center=(0, 1)).get(k, (0, 2)))
    if "sim" in out:          # 全体の効き具合。項目を書いた所はその値を優先する
        s = out.pop("sim")
        for k in AMOUNTS: out[k] = out[k]*s if k in out and k not in value else out.get(k, s)
    return out


def tuned(h, e, bus):
    """合図1つに掛かる調整。系統 → 種類 → 録音の名前 → 合図の hear の順に重ねる。"""
    rows, out = h["adjust"], {}
    for k in (bus, e["kind"], "clip:"+str(e["clip"]) if "clip" in e else None):
        if k in rows: out.update(rows[k])
    if "hear" in e: out.update(tone(e["hear"], "hear"))
    return out


def _simulate(h, base):
    """計算の設定。計算しない場所では None。"""
    if base != "simulate":
        if "simulate" in h: raise ValueError("hearing.simulate: place をシミュレーションにしてください")
        return None
    q = h.get("simulate", {})
    _only(q, SIMULATE, "hearing.simulate")
    out = dict(spacing=_num(q.get("spacing", 4.), "hearing.simulate.spacing", .5, 50),
               radius=_num(q.get("radius", 12.), "hearing.simulate.radius", 0, 200), points=None, materials={})
    for k, d, lo, hi in (("probes", 20, 1, 128), ("rays", 2048, 256, 16384)):
        v = q.get(k, d)
        if type(v) is not int or not lo <= v <= hi: raise ValueError(f"hearing.simulate.{k}: {lo}〜{hi} の整数")
        out[k] = v
    if "points" in q:
        p = q["points"]
        if not isinstance(p, list) or not 1 <= len(p) <= 128 or any(not isinstance(v, list) or len(v) != 3 for v in p):
            raise ValueError("hearing.simulate.points: [x,y,z] を1〜128個")
        out["points"] = [[_num(x, "hearing.simulate.points", -1e6, 1e6) for x in v] for v in p]
    m = q.get("materials", {})
    if not isinstance(m, dict): raise ValueError("hearing.simulate.materials: 部品や材質の名前と音の材質の辞書")
    for k, v in m.items():
        if v not in MATERIALS: raise ValueError(f"hearing.simulate.materials.{k}: " + ", ".join(MATERIALS))
    out["materials"] = dict(m)
    return out


def resolve(value):
    """sound.json の hearing → 計算に使う値の辞書。元の指定は変えない。"""
    h = words(value) if isinstance(value, str) else value
    _only(h, KEYS, "hearing")
    base = place(h.get("place", "free"))
    style = h.get("style", .35)
    if isinstance(style, str):
        if style not in STYLES: raise ValueError("hearing.style: 0〜1 か " + "・".join(STYLES))
        style = STYLES[style]
    style = _num(style, "hearing.style", 0, 1)
    out = {k: REAL[k] + (DRAMA[k] - REAL[k]) * style for k in REAL}
    output = h.get("output", "headphones")
    if output not in OUTPUTS: raise ValueError("hearing.output: headphones（ヘッドホン）か speakers（スピーカー）")
    out.update(style=style, output=OUTPUTS[output], place=base)
    night = h.get("night", 0)
    if type(night) is bool: night = float(night)
    out["night"] = _num(night, "hearing.night", 0, 1)
    loud = h.get("loudness", -16.)
    out["loudness"] = None if loud is None else _num(loud, "hearing.loudness", -40, -8)
    out["ceiling"] = _num(h.get("ceiling", -1.), "hearing.ceiling", -12, 0)
    for k, lo, hi in (("duck", 0, 24), ("delay", 0, 1)):
        if k in h: out[k] = _num(h[k], "hearing." + k, lo, hi)
    out["wet"] *= _num(h.get("reverb", 1.), "hearing.reverb", 0, 4)
    out["early"] *= _num(h.get("early", 1.), "hearing.early", 0, 4)
    out["extent"] *= _num(h.get("extent", 1.), "hearing.extent", 0, 10)
    out["rt"] *= _num(h.get("decay", 1.), "hearing.decay", .1, 4)
    adjust = h.get("adjust", {})
    if not isinstance(adjust, dict): raise ValueError("hearing.adjust: 音の種類と調整の辞書が必要です")
    out["adjust"] = {}
    for k, v in adjust.items():
        key = TARGETS.get(k, k)
        if key not in KNOWN and not (key.startswith("clip:") and len(key) > 5):
            raise ValueError(f"hearing.adjust.{k}: 未定義です。使用可能 " + "・".join(TARGETS) + "、clip:録音の名前")
        if key in out["adjust"]: raise ValueError(f"hearing.adjust.{k}: 同じ音を2回指定しています")
        out["adjust"][key] = tone(v, "hearing.adjust."+k)
    out["simulate"] = _simulate(h, base)
    out["toward"] = None
    if "toward" in h:
        t = h["toward"]
        _only(t, ("place", "amount", "room"), "hearing.toward")
        if base != "simulate": raise ValueError("hearing.toward: シミュレーションの場所でだけ使えます")
        goal = place(t.get("place"), "hearing.toward.place")
        if goal in ("simulate", "free"): raise ValueError("hearing.toward.place: 寄せたい場所の名前を指定してください")
        out["toward"] = (_room(goal, t.get("room"), "hearing.toward.room"), _num(t.get("amount", .5), "hearing.toward.amount", 0, 1))
    imp = h.get("important", 5)
    if type(imp) is not int or not 1 <= imp <= 10: raise ValueError("hearing.important: 1〜10 の整数（10は対象なし）")
    out["important"] = imp
    out["head_radius"] = _num(h.get("head_radius", .0875), "hearing.head_radius", .06, .12)
    out["temperature"] = _num(h.get("temperature", 20.), "hearing.temperature", -20, 50)
    out["humidity"] = _num(h.get("humidity", 50.), "hearing.humidity", 10, 100)
    rooms = [_room(base, h.get("room"), "hearing.room")]
    boxes = []
    areas = h.get("areas", [])
    if not isinstance(areas, list) or len(areas) > 8: raise ValueError("hearing.areas: 8個までの配列")
    for i, a in enumerate(areas):
        p = f"hearing.areas[{i}]"
        _only(a, ("min", "max", "place", "room"), p)
        ends = []
        for k in ("min", "max"):
            if not isinstance(a.get(k), list) or len(a[k]) != 3: raise ValueError(f"{p}.{k}: [x,y,z] が必要です")
            ends.append([_num(v, f"{p}.{k}", -1e6, 1e6) for v in a[k]])
        if any(x >= y for x, y in zip(*ends)): raise ValueError(p + ": min < max が必要です")
        if place(a.get("place"), p + ".place") == "simulate": raise ValueError(p + ".place: シミュレーション以外の場所を指定してください")
        rooms.append(_room(place(a.get("place"), p + ".place"), a.get("room"), p + ".room"))
        boxes.append(ends)
    out["rooms"], out["areas"] = rooms, boxes
    return out


REPLACED = dict(hrtf="off", head_radius=0, paths=False, bounces=1, mesh_edges=False, surfaces=0, edge_paths=1, wet=0, decay=.65, room=6)


def validate(cfg):
    """従来の聞こえ方の指定と二重に掛からないかも見る。tracking は自動で有効にする。"""
    if "hearing" not in cfg: return
    resolve(cfg["hearing"])
    space = cfg.get("space", {})
    if not isinstance(space, dict): return
    both = [k for k, off in REPLACED.items() if space.get(k, off) != off]
    if both: raise ValueError("hearing を使うときは sound.space の " + "・".join(both) + " を外してください（役割が重なります）")
