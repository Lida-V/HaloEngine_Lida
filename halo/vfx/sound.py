# Copyright (c) 2026 Lida
"""VFX の設計から効果音を作る（AU113）。斬撃は弧の半径・幅・振り抜く秒から、雷は描いた道筋から、
溜めは集まり終わる時刻から、というように、絵と同じ値をシミュレーションへ渡す。録音は使わない。

    plan(設計) → [{"t": 効果の始まりからの秒（当たり・山の時刻）, "sound": halo.sfx の設計, "gain", "at": 場所, "部品"}]
"""
from pathlib import Path
import numpy as np

STYLE = .75


def _end(q):
    return float(q.get("start", 0)+q.get("life", .5))


def _span(rows):
    a = min(float(q.get("start", 0)) for q in rows)
    return a, max(max(_end(q) for q in rows)-a, .15)


def _spot(rows):
    for q in rows:
        if "origin" in q:
            v = q["origin"]
            return [float(x[0] if isinstance(x, (list, tuple)) else x) for x in v]
    return [0., 0., .8]


def cut(rows, name="剣を振る", **k):
    """弧 → 刃の長さ・速さ・振る時間"""
    arcs = [q for q in rows if q["type"] == "arc" and q.get("draw_in")]
    if not arcs:
        a, n = _span(rows)
        return [(a+.05, dict(kind=name, **k))]
    q = max(arcs, key=lambda q: q["radius"]*q.get("sweep", 180))
    length = float(np.clip(q["width"], .3, 3.))
    T = float(np.clip(q["draw_in"], .07, 1.2))
    return [(float(q.get("start", 0))+T*.6, dict(kind=name, length=length, reach=float(np.clip(q["radius"]-length, 0, 3)), arc=float(np.clip(abs(q.get("sweep", 160)), 40, 400)), duration=T, **k))]


def strike(rows, sky=True):
    """稲妻の線 → 放電の道。空からの雷には、雷鳴も足す"""
    lines = [q for q in rows if q["type"] == "stroke" and len(q.get("points", ())) > 3]
    a, n = _span(rows)
    if lines:
        q = max(lines, key=lambda q: (q.get("life", 0)*q.get("width", 0), len(q["points"])))
        t = float(q.get("start", 0))
        P = np.asarray(q["points"], float)
        way = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
        out = [(t, dict(kind="電撃", path=P-P.mean(0), length=float(np.clip(way, .3, 60)), distance=2.5, seconds=float(np.clip(n+.2, .35, 2)), look=dict(charge=0)))]
    else:
        t, out = a, [(a, dict(kind="電撃", look=dict(charge=0)))]
    return out+([(t, dict(kind="落雷", distance=22, seconds=2.6))] if sky else [])


def lasting(kind, low=.4, high=8., **k):
    def go(rows):
        a, n = _span(rows)
        return [(None, a, dict(kind=kind, seconds=float(np.clip(n, low, high)), **k))]
    return go


def once(kind, u=0., **k):
    """u は、部品の長さの中で鳴る所（0＝出だし）"""
    def go(rows):
        a, n = _span(rows)
        return [(a+u*n, dict(kind=kind, **k))]
    return go


def gather(rows):
    a, n = _span(rows)
    T = float(np.clip(n*.86, .15, 9))
    return [(a+T, dict(kind="光の溜め", gather=T, seconds=T+.3))]


# ひな形の題 → 音。書いていない題（ゆがみなど）は鳴らさない
PARTS = {
    "斬撃": cut, "動いた跡": lambda r: cut(r, "棒を振る"), "閃光": once("軽い打撃", look=dict(edge=1.4)), "針の光": once("きらめき"),
    "火花": once("鐘", seconds=.5, a=dict(length=.05, width=.008, thick=.002), b=dict(material="鋼", length=.2)),
    "破片": once("ガラスが割れる"), "衝撃の輪": lasting("突風", .3, 1.2, speed=42.), "風圧": lasting("突風", .4, 2., speed=48.),
    "光線": once("光線", .05), "光の柱": once("光線", .08, pitch=110.), "稲妻": strike, "電撃": lambda r: strike(r, False),
    "水晶": once("氷が砕ける", .04), "魔法陣": lasting("結晶の響き", 1., 6.), "竜巻": lasting("突風", .8, 8., speed=38., whirl=4.),
    "炎": lasting("炎"), "体から炎": lasting("炎", width=.6), "煙": lasting("煙が広がる"), "霧": lasting("霧が漂う"), "火の粉": lasting("火の粉"), "雨": lasting("雨"), "雪": lasting("雪が舞う"),
    "花びら": lasting("花びらが舞う"), "木の葉": lasting("葉が舞う"), "濡れる床": once("水しぶき", litres=1., speed=1.5), "しぶき": once("水しぶき"), "泡": once("水しぶき", litres=.3, speed=1.),
    "きらめき": once("きらめき"), "ひび割れ": once("岩が砕ける", energy=300., size=.7), "凍る床": once("凍りつく", .5), "燃え広がる床": lasting("炎"),
    "爆発": once("爆発"), "もくもく": once("爆発", tnt=.4), "噴き上げ": once("岩が砕ける", .03), "溜め": gather, "渦を巻く光": gather,
    "弾": once("突風", .1, seconds=.5, speed=40.), "岩": once("岩が砕ける", .3, size=.7, energy=600.), "降る立体": once("剣の打ち合い", .3), "せり上がる立体": once("岩が砕ける", .08),
    "砕ける立体": once("岩が砕ける", .2, size=.6), "並ぶ立体": once("きらめき", .1), "障壁": once("光線", 0., pitch=220., look=dict(charge=0)),
    "消滅": gather, "体が現れる": gather, "体の光": once("光線", .28), "体の閃光": once("重い一撃"), "体の走査": lasting("光の溜め", .5, 6.),
    "描き上がる紋様": lasting("光の溜め", .4, 5.), "追う弾": once("光線", .05, pitch=260., look=dict(charge=0, weight=.4)), "追う立体": once("剣を振る", .1), "跳ねる火花": once("水晶が砕ける", energy=1.),
}
# 登録済みの作品：題（tags）でなく名前で決める。時刻は 0〜 の秒か、peak（見せ場）
WORKS = {
    "crescent": [("cut", None)], "slash": [("cut", None)], "aether": [("cut", None), ("peak", dict(kind="きらめき"))], "iai": [("cut", None), ("peak", dict(kind="剣を受け流す"))],
    "pyre": [(0., dict(kind="火球", seconds=2.2))], "tide": [("peak", dict(kind="水の一撃", look=dict(charge=0)))], "seal": [("gather", None)], "wisp": [("peak", dict(kind="きらめき"))],
    "impact": [("peak", dict(kind="重い一撃")), ("peak", dict(kind="岩が砕ける", energy=400.))], "bud": [("gather", None)], "pierce": [("peak", dict(kind="重い一撃")), ("peak", dict(kind="突風", seconds=.7, speed=48.))],
    "moonwing": [("peak", dict(kind="きらめき"))], "frost": [("peak", dict(kind="氷が砕ける"))], "bolt": [("strike", None)], "shroud": [], "sakura": [("peak", dict(kind="突風", seconds=2., speed=20.))],
    "blast": [("peak", dict(kind="爆発"))], "gale": [("peak", dict(kind="突風", seconds=1.8, speed=36., whirl=3.))], "aura": [("peak", dict(kind="光線", pitch=120.))], "ray": [("peak", dict(kind="光線"))],
    "volley": [("peak", dict(kind="爆発", tnt=.15, seconds=1.4))],
}


# くり返す（loop）配置で、鳴り続ける音に替える題。ほかは、周ごとに1回ずつ鳴らす
STAY = {"炎": "炎", "火球": "炎", "突風": "突風", "結晶の響き": "結晶の響き", "雨": "雨", "雪が舞う": "雪が舞う", "煙が広がる": "煙が広がる", "霧が漂う": "霧が漂う",
        "花びらが舞う": "花びらが舞う", "葉が舞う": "葉が舞う", "火の粉": "火の粉", "光の溜め": "結晶の響き"}
LONGEST = 600.                                                         # 終わりの無い配置を鳴らし続ける長さ 秒


def plan(design, name=None, style=STYLE):
    """設計（層の入った dict）→ 鳴らす音の一覧。name は登録名"""
    layers = [q for q in design["layers"] if not q.get("muted")]
    out = []

    def put(rows, part, at):
        for row in rows:
            t, start, s = row if len(row) == 3 else (row[0], None, row[1])
            out.append(dict(t=t, start=start, sound=dict(dict(style=style, seed=7+len(out)*13), **s), gain=1., at=at, 部品=part))

    if name in WORKS:
        from .catalog import catalog
        peak = catalog()[name]["peak"]
        for when, s in WORKS[name]:
            rows = cut(layers) if when == "cut" else strike(layers) if when == "strike" else \
                [(peak, dict(kind="光の溜め", gather=max(.15, peak), seconds=peak+.35))] if when == "gather" else [(peak if when == "peak" else when, s)]
            put(rows, name, list(map(float, design.get("target", [0, 0, 1]))))
        return out
    groups = {}
    for q in layers:
        if "group" in q:
            groups.setdefault(q["group"], []).append(q)
    for g, rows in groups.items():
        make = PARTS.get(g.split("#")[0].split(" ")[0].rstrip("0123456789_"))
        if make is None:
            continue
        put(make(rows), g, _spot(rows))
    # 同じ音が同時に重なる所は、2つ目から弱くする
    seen = {}
    for r in out:
        k = r["sound"]["kind"]
        near = sum(abs((r["t"] if r["t"] is not None else r["start"])-t) < .12 for t in seen.get(k, []))
        r["gain"] = .6**near
        seen.setdefault(k, []).append(r["t"] if r["t"] is not None else r["start"])
    return out


def render(design, name=None, style=STYLE, seconds=None):
    """効果1つ分の音 → ((N,2), 一覧)。溜めが始まりより前に出る分は、頭を切る"""
    from .. import sfx
    from ..sfx.common import SR
    rows, notes = [], []
    for r in plan(design, name, style):
        s = sfx.make(r["sound"])
        t = r["t"] if r["t"] is not None else r["start"]+s.mark
        rows.append(dict(t=t, sound=s, gain=r["gain"]*.85, pan=np.clip(r["at"][0]/4, -.6, .6)))
        notes.append(dict(部品=r["部品"], 音=s.info["name"], 秒=round(float(t), 3), spl=s.info["spl"]))
    n = seconds or max([.3]+[r["t"]-r["sound"].mark+len(r["sound"].x)/SR for r in rows])
    return sfx.limit(sfx.mix(rows, n)), notes


def read(source, folder=None):
    """登録名・作品の JSON → (設計, 登録名か None)"""
    from . import PRESETS
    from . import read as load
    key = str(source)
    key = key[:-5] if key.endswith(".json") and key[:-5] in PRESETS else key
    if key in PRESETS:
        return load(key), key
    return load(Path(folder or ".")/key), None


def attach(cfg, folder, samples):
    """sound.json の vfx_audio が有効な作品で、場面の vfx の音を作り、時刻と場所つきで鳴る物へ足す"""
    if not cfg.get("vfx_audio"):
        return
    if "_vfx_sounds" in cfg:                                         # 同じ設計で開き直したときは、作った音を使う
        samples.update(cfg["_vfx_sounds"])
        return
    import json
    from .. import sfx
    spec = json.loads((Path(folder)/"project.json").read_text("utf-8-sig"))
    made = cfg["_vfx_sounds"] = {}
    todo, at = [(0., q) for q in spec.get("vfx", [])], 0.
    for shot in (spec.get("movie") or {}).get("shots", []):
        todo += [(at, q) for q in shot.get("vfx") or []]
        at += float(shot.get("seconds", 0))
    shots = [float(x.get("seconds", 0)) for x in (spec.get("movie") or {}).get("shots", [])]
    whole = max(sum(shots), LONGEST)

    def keep(x, gain):
        """波形を登録する。同じ波形は1つだけ持ち、時刻を変えて何度でも使う"""
        key = f"#vfx{len(samples)}"
        made[key] = samples[key] = np.ascontiguousarray(x, np.float32)
        cfg["clips"][key] = dict(gain=1, trim=0, mode="layer")
        return key

    def add(key, t, gain, pos):
        cfg["events"].append(dict(t=float(t), kind="clip", clip=key, gain=float(gain), pos=pos))

    def cut(x, room):
        """room 秒で、0.12秒かけて閉じる"""
        n = int(room*sfx.SR)
        if len(x) <= n:
            return x
        x, k = x[:n].copy(), min(n, int(.12*sfx.SR))
        x[n-k:] *= np.linspace(1, 0, k)
        return x

    for base, q in todo:
        if "demolition" in q or q.get("crater") or q.get("source") in ("impact", "explosion", "burst"):    # 破壊・陥没は、これまでの発音（production.cues）が受け持つ
            continue
        design, name = read(q["source"], folder)
        begin = base+float(q.get("t", 0))
        last = min(whole, begin+float(q["seconds"])) if "seconds" in q else whole      # 効果を止める時刻
        if last <= max(0., begin):
            continue
        lap = _lap(design) if q.get("loop") else None
        for r in plan(design, name):
            pos = (np.asarray(q.get("at", [0, 0, 0]), float)+q.get("scale", 1)*np.asarray(r["at"], float)).tolist()
            kind = sfx.find(r["sound"]["kind"])
            if lap and kind in STAY:                                   # 途切れない1枚を、重ねながら並べる
                d = {k: v for k, v in r["sound"].items() if k in ("seed", "style", "width", "fierce", "speed", "whirl", "scale")} if STAY[kind] == kind else dict(style=r["sound"].get("style", STYLE), seed=r["sound"]["seed"])
                s, step = sfx.endless(dict(d, kind=STAY[kind]))
                x, t, tile = s.x.mean(1), max(0., begin), None
                while t < last-.05:
                    if last-t < len(x)/sfx.SR:
                        add(keep(cut(x, last-t), 1), t, r["gain"], pos)
                    else:
                        tile = tile or keep(x, 1)
                        add(tile, t, r["gain"], pos)
                    t += step
                continue
            shots_ = sfx.takes(r["sound"], 3) if lap and lap < 60 else [sfx.make(r["sound"])]     # くり返しが機械的に聞こえないよう、3通りを回す
            keys, turn = {}, 0
            while True:
                s = shots_[turn % len(shots_)]
                t = begin+turn*(lap or 0)+(r["t"]-s.mark if r["t"] is not None else r["start"])
                if t >= last-.02:
                    break
                x, room = s.x.mean(1), last-max(t, 0.)
                skip = int(-t*sfx.SR) if t < 0 else 0
                if len(x)-skip >= 64:
                    whole_take = not skip and ("seconds" not in q or len(x)/sfx.SR <= room)
                    k = turn % len(shots_)
                    if whole_take and k not in keys:
                        keys[k] = keep(x, 1)
                    add(keys[k] if whole_take else keep(cut(x[skip:], room if "seconds" in q else 1e9), 1), max(t, 0.), r["gain"], pos)
                turn += 1
                if not lap:
                    break


def _lap(design):
    """くり返す1周の長さ。絵の側と同じ長さにする"""
    return design["frames"]/design["fps"]
