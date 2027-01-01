# Copyright (c) 2026 Lida
"""VX29 1つの放出源（層）を、部品の積み重ねとして見て直す。編集画面・命令・AIは、全部この表を使う。

部品（Module）は、層の設計の項目をひとまとまりにした物。外しても値は層の "off" に残り、入れ直すと戻る。
  view(層)                         → 付いている部品と、項目ごとの今の値
  addable(層)                      → 足せる部品
  add / remove(設計, 層名, 部品)     → 新しい設計
  put(設計, 層名, 項目, 値)          → 新しい設計。項目は "width"・"material.gain"・"shape.speed" のように書く
どの操作も元の設計を変えず、値の誤りは validate が場所つきで止める。"""
from copy import deepcopy
from unicodedata import normalize
from dataclasses import dataclass, field
from . import FIELDS, validate, land, light, maps, material, model, refract, shape, skin, solid

ALL = ("particles", "arc", "stroke", "shell", "gas")
WORN = ("body",)                         # 人物の体に掛ける層（body.py）


@dataclass(frozen=True)
class Field:
    """widget: num 数 / int 整数 / vec 向き3つ / pair 2つ組 / range [最小,最大] / curve 時間の曲線 / gradient 色の帯 /
    color 色1つ / choice 選択 / stops 時間に沿った色 / flag 入切 / table 行の並び。lo・hi はつまみの範囲（書ける範囲は validate が決める）"""
    path: str
    label: str
    widget: str = "num"
    lo: float = 0.
    hi: float = 1.
    default: object = 0.
    unit: str = ""
    choices: tuple = ()
    time: str = ""                       # 曲線の横軸。life 一生の割合 / sec 秒

    def spec(s):
        """AIが値を書くための説明：書き方の例、つまみの範囲、単位"""
        form = dict(num="数", int="整数", vec="[x,y,z]", pair="[a,b]", range="[最小,最大]", flag="真偽値", color="#RRGGBB", gradient="#RRGGBB の配列（暗い所→明るい所）",
                    stops="[[一生の割合,色],…]", table="配列").get(s.widget) or (" / ".join(s.choices) if s.choices else "数、または "+("[[一生の割合,値],…]" if s.time == "life" else "[[秒,値],…]"))
        out = dict(path=s.path, label=s.label, form=form, default=s.default)
        if s.widget in ("num", "int", "vec", "pair", "range", "curve"):
            out["usual"] = [s.lo, s.hi]
        if s.unit:
            out["unit"] = s.unit
        return out


@dataclass(frozen=True)
class Module:
    id: str
    title: str
    group: str
    kinds: tuple
    fields: tuple
    base: bool = False                   # 外せない部品
    start: dict = field(default_factory=dict)      # 足したときに書く値
    needs: tuple = ()                    # 先に要る部品
    clash: tuple = ()                    # 一緒に使えない部品


F, P = Field, ("particles",)
LINE = ("arc", "stroke")
mat = lambda k: "material."+k
LIFE = lambda path, label, hi, default: F(path, label, "curve", 0, hi, default, time="life")
_ONCE = [[0, 1], [.6, 1], [1, 0]]

MODULES = (
    # ---- 発生
    Module("emit", "発生", "発生", P, (
        F("count", "数", "int", 1, 400, 80, "個"), F("start", "始まる時刻", "num", 0, 5, 0., "秒"),
        F("emit", "出し続ける時間", "num", 0, 5, 0., "秒"), F("life", "寿命", "num", .05, 6, 1., "秒"),
        F("seed", "散り方の番号", "int", 0, 999, None)), True),
    Module("bursts", "まとめて出す", "発生", P, (F("bursts", "[秒, 個数] の並び", "table", default=[[0, 20]]),), start={"bursts": [[0, 20]]}),
    Module("vary", "ばらつき", "発生", P, (
        F("vary.life", "寿命の倍率", "range", .05, 2, [.62, 1.], "倍"), F("vary.width", "大きさの倍率", "range", .05, 3, [.34, 1.2], "倍")),
        start={"vary": {"life": [.62, 1.], "width": [.34, 1.2]}}),
    Module("place", "場所と初速", "発生", P, (
        F("origin", "場所", "vec", -5, 5, [0, 0, 0], "m"), F("radius", "散らばる半径", "num", 0, 3, 0., "m"),
        F("speed", "横へ飛ぶ速さ", "num", 0, 12, 2., "m/秒"), F("lift", "上へ飛ぶ速さ", "num", 0, 12, 3., "m/秒"),
        F("velocity", "全体に足す速度", "vec", -10, 10, [0, 0, 0], "m/秒")), True),
    Module("shape", "放出の形", "発生", P, (
        F("shape.type", "形", "choice", default="cone", choices=shape.TYPES), F("shape.radius", "半径", "num", 0, 3, .2, "m"),
        F("shape.size", "箱の辺・線の長さ", "vec", 0, 5, [1., 1., 0.], "m"), F("shape.angle", "開き", "num", 0, 180, 20., "度"),
        F("shape.shell", "表面だけに寄せる", "num", 0, 1, 0.), F("shape.toward", "飛ぶ向き", "choice", default="out", choices=shape.TOWARD),
        F("shape.speed", "速さ", "range", -5, 15, [1., 2.], "m/秒"), F("shape.tilt", "傾き", "vec", -180, 180, [0, 0, 0], "度"),
        F("shape.even", "等間隔に並べる", "flag", default=False), F("shape.begin", "弧をなぞる始まり（sweep）", "num", -360, 360, 0., "度"), F("shape.turn", "弧をなぞる角度（sweep）", "num", -360, 360, 180., "度")),
        start={"shape": {"type": "cone", "radius": .2, "angle": 20, "speed": [1., 3.]}}, clash=("surface",)),
    Module("surface", "面から出す", "発生", P, (F("surface", "頂点と三角の面", "table", default=None),), clash=("shape",)),
    Module("time", "時刻", "発生", ("arc", "stroke", "shell"), (
        F("start", "始まる時刻", "num", 0, 5, 0., "秒"), F("life", "続く時間", "num", .05, 6, 1., "秒"),
        F("origin", "場所", "vec", -5, 5, [0, 0, 0], "m")), True),
    Module("reveal", "伸びる・縮む", "発生", LINE, (
        F("draw_in", "伸びきるまで", "num", .01, 2, .2, "秒"), F("draw_out", "消えるまで", "num", .01, 2, .2, "秒"),
        F("erase_from", "消え始める側", "choice", default="start", choices=("start", "end"))), start={"draw_in": .15}),
    # ---- 形（弧・線・殻・気体）
    Module("arc", "弧の形", "形", ("arc",), (
        F("radius", "半径", "num", .01, 5, 1., "m"), F("width", "幅", "num", .001, 2, .055, "m"), F("sweep", "開き", "num", -720, 720, 360, "度"),
        F("angle", "始まりの角度", "num", -360, 360, 0., "度"), F("tilt", "傾き", "vec", -180, 180, [0, 0, 0], "度"),
        F("growth", "広がる割合", "num", 0, 1, .8), F("spin", "回る速さ", "num", -720, 720, 0., "度/秒"),
        F("jagged", "縁の乱れ", "num", 0, 1, 0.), F("sides", "角の数", "int", 3, 12, None)), True),
    Module("line", "線の形", "形", ("stroke",), (
        F("points", "通る点", "table", default=[[0, 0, 0], [0, 0, 1]]), F("width", "太さ", "num", .001, 1, .03, "m"),
        F("jitter", "ぎざぎざ", "num", 0, 1, 0.), F("flicker", "ちらつき", "num", 0, 60, 0., "回/秒"), F("warp", "うねり", "num", 0, 2, 0.),
        F("tilt", "傾き", "vec", -180, 180, [0, 0, 0], "度"), F("spin", "回る速さ", "num", -720, 720, 0., "度/秒"),
        F("seed", "形の番号", "int", 0, 999, 0)), True),
    Module("smooth", "なめらかにつなぐ", "形", ("stroke",), (F("smooth", "通る点を曲線でつなぐ", "flag", default=False),), start={"smooth": True}),
    Module("fractal", "折れを細かく重ねる", "形", ("stroke",), (F("rough", "細かい折れの強さ（0で大きなうねり、1でささくれ）。振れ幅は、ぎざぎざの値", "num", 0, 1, .5),), start={"rough": .5, "jitter": .2}),
    Module("trace", "動いた跡にする", "形", ("stroke",), (F("trace", "何秒前までの跡か。配置の anchor（hand_r・blade_tip など）が通った道を線にする", "num", .02, 3, .35, "秒"),), start={"trace": .35}),
    Module("branch", "枝分かれ", "形", ("stroke",), (
        F("branches", "枝の数", "int", 0, 16, 0), F("branch_length", "枝の長さ", "num", 0, 1, .33), F("rays", "放射の本数", "int", 1, 16, 1),
        F("depth", "奥行きの散り", "num", 0, 1, .32)), start={"branches": 4}),
    Module("shell", "殻の形", "形", ("shell",), (
        F("radius", "半径", "num", .01, 5, 1., "m"), F("growth", "広がる割合", "num", 0, 1, .8), F("stretch", "縦横の比", "vec", .1, 3, [1, 1, 1], "倍"),
        F("tilt", "傾き", "vec", -180, 180, [0, 0, 0], "度"), F("rim", "縁だけ光る度合い（0.1で中まで詰まった塊、0.9で中が透ける玉）", "num", 0, 1, .92), F("cover", "覆う割合", "num", 0, 1, 1.),
        F("sector", "開き", "num", 1, 360, 360, "度"), F("angle", "始まりの角度", "num", -360, 360, 0., "度"), F("warp", "表面のうねり", "num", 0, .8, 0.)), True),
    Module("flowline", "表面の流れと溶け", "形", ("stroke", "shell"), (
        F("scroll", "流れる速さ", "num", -10, 10, 0.), F("dissolve", "溶けた割合", "num", 0, 1, 0.)), start={"scroll": 1.}),
    Module("gas", "気体", "形", ("gas",), (
        F("start", "始まる時刻", "num", 0, 5, 0., "秒"), F("life", "続く時間", "num", .05, 6, 1., "秒"), F("emit", "噴く時間", "num", .01, 5, .75, "秒"),
        F("origin", "箱の中心", "vec", -5, 5, [0, 0, 0], "m"), F("span", "箱の大きさ", "num", .2, 6, 2., "m"), F("cells", "細かさ", "int", 16, 64, 32),
        F("radius", "噴出口の半径", "num", .01, 1, .12, "m"), F("velocity", "噴く速度", "vec", -10, 10, [0, 0, 2], "m/秒"), F("lift", "浮き上がる力", "num", 0, 30, 8.),
        F("swirl", "渦", "num", -20, 20, 6.), F("turbulence", "乱れ", "num", 0, 30, 0.), F("cooling", "薄まる速さ", "num", 0, 8, 2.),
        F("density", "濃さ", "num", .1, 30, 7.), F("bands", "色の段", "int", 0, 8, 0)), True),
    Module("jets", "追加の噴射", "形", ("gas",), (F("jets", "噴射の並び", "table", default=[]),),
        start={"jets": [{"t": 0, "duration": .2, "at": [0, 0, 0], "velocity": [0, 0, 3], "radius": .2}]}),
    # ---- 動き
    Module("force", "重力・風・空気の抵抗", "動き", P, (
        F("gravity", "重力", "vec", -15, 15, [0, 0, -9.81], "m/秒²"), F("drag", "空気の抵抗", "num", 0, 12, 0.), F("wind", "風", "vec", -10, 10, [0, 0, 0], "m/秒"),
        F("swirl", "縦の軸まわりに回す速さ（全部が同じ向きに回る）", "num", -15, 15, 0., "rad/秒")), True),
    Module("turbulence", "風の乱れ", "動き", P, (
        F("turbulence.power", "強さ", "num", 0, 20, 3.), F("turbulence.span", "渦の大きさ", "num", .05, 4, .6, "m"), F("turbulence.rate", "変わる速さ", "num", 0, 4, .8)),
        start={"turbulence": {"power": 3, "span": .6, "rate": .8}}),
    Module("field", "引き寄せと渦", "動き", P, (
        F("field.center", "中心", "vec", -5, 5, [0, 0, 0], "m"), F("field.pull", "引く力（負で押す）", "num", -40, 40, 0.), F("field.vortex", "中心のまわりへ押す力（近づきながら渦を巻く）", "num", -40, 40, 0.)),
        start={"field": {"center": [0, 0, 1], "pull": 6, "vortex": 8}}),
    Module("spiral", "渦を巻いて吸い込む", "動き", P, (
        F("spiral.center", "吸い込む所（層の場所から）", "vec", -3, 3, [0, 0, 0], "m"), F("spiral.axis", "渦の軸", "vec", -1, 1, [0, 0, 1]), F("spiral.turns", "回る数（負で逆回り）", "num", -12, 12, 1.5, "周"),
        F("spiral.end", "最後に残る距離の割合（1より大きいと外へ巻き出す）", "num", .001, 5, .03), F("spiral.ease", "溜めの強さ（大きいほど、終わりで一気に）", "num", .2, 6, 1.6)),
        start={"spiral": {"turns": 1.5}}, clash=("stream", "surface", "field")),
    Module("path", "発生源の移動", "動き", P+("arc", "stroke", "shell"), (
        F("keys", "[秒, x, y, z] の並び", "table", default=[[0, 0, 0, 0], [1, 1, 0, 0]]), F("follow", "粒も一緒に動く", "num", 0, 1, 0.)),
        start={"keys": [[0, 0, 0, 0], [1, 1, 0, 0]]}),
    Module("stream", "道に沿って流す", "動き", P, (
        F("stream.speed", "進む速さ", "range", 0, 3, [.3, .85], "倍"), F("stream.radius", "道からの広がり", "num", 0, 2, .35, "m"), F("stream.turns", "道のまわりを回る数（粒ごとに違う。昇る・流れるらせん向き）", "range", -4, 4, [-1., 1.], "回/秒"),
        F("stream.grip", "道に付く強さ（2でゆるく漂う、15で道に貼り付く）", "num", .1, 20, 7.), F("stream.release", "道を離れて散り始める時（一生の割合。1で最後まで付く）", "range", 0, 1, [.4, .9]), F("stream.back", "出だしのずれ", "num", 0, 1, .15, "秒")),
        start={"stream": {"speed": [.3, .85], "radius": .35, "turns": [-1., 1.], "grip": 7, "release": [.4, .9], "back": .15}}, needs=("path",)),
    Module("motion", "速さの変化", "動き", P, (
        F("motion.speed", "進む速さの倍率", "curve", 0, 2, [[0, 1], [1, 1]], "倍", time="life"), F("motion.limit", "速さの上限", "num", .1, 20, None, "m/秒"),
        F("motion.inherit", "発生源・親の速度を受け継ぐ", "num", 0, 1, 0.)), start={"motion": {"speed": [[0, 1], [1, .2]]}}),
    Module("floor", "床に当たる", "動き", P, (
        F("floor", "床の高さ", "num", -3, 3, 0., "m"), F("bounce", "はね返り", "num", 0, 1, .35), F("friction", "こすれ", "num", 0, 1, .2)), start={"floor": 0.}),
    Module("flow", "気体に流される", "動き", P, (F("flow", "流される強さ", "num", 0, 15, 4.),), start={"flow": 4}),
    Module("children", "子の粒を生む", "動き", P, (F("children", "きっかけと子の層", "table", default=[]),)),
    Module("orient", "進む向きへ向ける", "動き", ("arc", "stroke", "shell"), (F("orient", "向ける物", "choice", default="path", choices=("path",)), F("up", "上の向き", "vec", -1, 1, [0, 0, 1])),
        start={"orient": "path"}, needs=("path",)),
    # ---- 見た目
    Module("color", "色", "見た目", ALL, (
        F("colors", "暗い所 → 明るい所", "gradient", default=["#202020", "#ffffff"]), F("opacity", "濃さ", "num", 0, 1, 1.), F("glow", "にじむ光", "num", 0, 2, .75)), True),
    Module("tint", "色の時間変化", "見た目", P, (F("tint", "生まれ → 消える時に掛ける色", "stops", default=[[0, "#ffffff"], [1, "#ffffff"]]),),
        start={"tint": [[0, "#ffffff"], [.45, "#ffffff"], [1, "#5a4a50"]]}, clash=("model", "petal")),
    Module("size", "大きさ", "見た目", P, (F("width", "大きさ", "num", .002, 1.5, .018, "m"),), True),
    Module("sprite", "粒の模様", "見た目", P, (
        F(mat("map"), "模様", "choice", default="glow", choices=material.SPRITES), F(mat("blend"), "重ね方", "choice", default="add", choices=("add", "over")),
        F(mat("gain"), "明るさ", "num", 0, 4, 1.), LIFE(mat("size"), "大きさの変化", 2, [[0, 1], [1, 1]]), LIFE(mat("fade"), "濃さの変化", 1, [[0, 1], [.7, 1], [1, 0]]),
        F(mat("wear"), "削れて消える変化", "curve", -.5, 1.5, [[0, 0], [1, 0]], time="life"), F(mat("soft"), "削れ方のやわらかさ", "num", .01, 1, .25),
        F(mat("turn"), "回る速さ", "num", -720, 720, 0., "度/秒"), F(mat("flip"), "裏返る速さ", "num", -720, 720, 0., "度/秒"), F(mat("aspect"), "縦長の比", "num", .1, 12, 1.),
        F(mat("align"), "飛ぶ向きにそろえる", "flag", default=0), F(mat("pivot"), "回る中心", "num", -1, 1, 0.), F(mat("scatter"), "置く範囲", "vec", 0, 5, [0, 0, 0], "m"),
        F(mat("play"), "煙と炎の連番（blast・smoke・fire）の使う範囲", "range", 0, 1, [0, 1])),
        start={"material": {"map": "glow", "size": [[0, 1], [1, .4]], "fade": _ONCE}}, clash=("model", "petal")),
    Module("band", "面の模様", "見た目", LINE, (
        F(mat("map"), "模様", "choice", default="wisp", choices=material.BANDS), F(mat("blend"), "重ね方", "choice", default="add", choices=("add", "over")),
        F(mat("tile"), "模様の細かさ", "pair", 0, 8, [1., 1.]), F(mat("scroll"), "模様の流れ", "pair", -5, 5, [0., 0.], "/秒"),
        F(mat("gain"), "明るさ", "curve", 0, 4, 1., time="sec"), F(mat("erode"), "削れて消える変化", "curve", -.5, 1.5, 0., time="sec"), F(mat("soft"), "削れ方のやわらかさ", "num", .01, 1, .25),
        F(mat("taper"), "[尾, 先] の細り", "pair", 0, 3, [.9, .55]), F(mat("thin"), "細くなって消える", "num", 0, 1, 0.), F(mat("tail"), "尾の薄さ", "num", 0, 3, 0.)),
        start={"material": {"map": "wisp", "tile": [2, .6], "scroll": [-.6, 0], "erode": [[0, 0], [.5, 1]]}}),
    Module("soil", "地面の質感（氷・濡れ・焦げ）", "見た目", ("arc",), (
        F(mat("surface"), "質感", "choice", default="ice", choices=material.SURFACES), F(mat("rough"), "縁のむら", "num", 0, 1, .45)), start={"material": {"surface": "ice", "blend": "over"}}, needs=("band",)),
    Module("spread", "中心から広がる", "見た目", ("arc",), (F(mat("spread"), "広がった割合", "curve", 0, 1.2, [[0, 0], [1, 1]], time="sec"),), start={"material": {"spread": [[0, 0], [1, 1]]}}, needs=("band",)),
    Module("detail", "2枚目の模様", "見た目", P+LINE, (
        F(mat("detail"), "模様", "choice", default="cloud", choices=maps.NAMES), F(mat("mix"), "混ぜる量", "num", 0, 1, .4), F(mat("warp"), "ゆがませる量", "num", 0, 1, 0.),
        F(mat("detail_tile"), "細かさ", "pair", 0, 8, [1., 1.]), F(mat("detail_scroll"), "流れ", "pair", -5, 5, [0., 0.], "/秒")),
        start={"material": {"detail": "cloud", "mix": .4, "warp": .1, "detail_tile": [2, 1]}}, needs=("sprite", "band")),
    Module("core", "芯と縁の光", "見た目", P+LINE, (
        F(mat("core_gain"), "芯の明るさ", "num", 0, 5, 0.), F(mat("core"), "芯の位置（煙と炎の連番では、縁のぼかし 0〜1）", "num", -1, 1, .45), F(mat("core_width"), "芯の幅", "num", .01, 1, .12), F(mat("inner"), "内側の濃さ（連番では煙の濃さ）", "num", .1, 4, 1.4),
        F(mat("edge_gain"), "縁の明るさ", "num", 0, 5, 0.), F(mat("night"), "煙の連番を暗い場面で見せる明るさ", "num", 0, 1, 1.), F(mat("edge"), "縁の幅", "num", .001, 1, .2), F(mat("edge_color"), "縁の色", "color", default="#ffffff")),
        start={"material": {"core_gain": 1., "core": .45, "core_width": .15}}, needs=("sprite", "band")),
    Module("model", "立体の粒", "見た目", P, (
        F("model.kind", "形", "choice", default="petal", choices=model.KINDS), F("model.bend", "反り", "range", -1.5, 1.5, [0., .6]), F("model.tumble", "転がる速さ", "range", 0, 6, [.4, 1.2], "回/秒"),
        F("model.twist", "ねじれ", "num", 0, 2, .3), F("model.sway", "揺れる振れ幅", "num", 0, 2, .35), F("model.flutter", "ひらひら落ちる", "num", 0, 2, 0.), F("model.settle", "寝て落ちる", "num", 0, 4, 0.),
        F("model.vary", "色のばらつき", "num", 0, 1, .25), F("model.back", "裏の明るさ", "num", 0, 1, .45), F("model.shine", "光の透け", "num", 0, 1, .25), F("model.gloss", "つや", "num", 0, 2, .1),
        F("model.rib", "すじ", "num", 0, 1, 1.), F("model.accent", "差し色", "color", default="#F2B83C"), F("model.shade", "陰で掛ける色", "vec", 0, 1, [.9, .7, .8]),
        F("model.scatter", "置く範囲", "vec", 0, 5, [0, 0, 0], "m"), F("model.grow", "現れる割合", "num", 0, .9, .06), F("model.shrink", "消える割合", "num", 0, .9, .22), F("shadow", "落とす影", "num", 0, 1, 0.)),
        start={"model": {"kind": "petal"}}, clash=("sprite", "trail", "star", "petal", "light", "refract", "soft")),
    Module("blob", "つながる塊", "見た目", P, (
        F("model.merge", "くっつきやすさ", "num", 0, 1, .55), F("model.grow", "ふくらむ割合", "num", 0, .9, .2), F("model.shrink", "しぼむ割合", "num", 0, .95, .45), F("model.detail", "形の細かさ", "int", 12, 48, 30),
        F("model.ink", "輪郭線の太さ", "num", 0, 6, 1.), F("model.ink_color", "輪郭線の色", "color", default="#3a2c4a"), F("model.shade", "陰で掛ける色", "vec", 0, 1, [.62, .55, .74]), F("model.rim", "縁の明るさ", "num", 0, 2, .25),
        F("model.light", "光でできた姿", "num", 0, 1, 0.), F("model.gloss", "つや", "num", 0, 2, .1)),
        start={"model": {"kind": "blob"}}, clash=("model", "own", "sprite", "trail", "star", "petal", "light", "refract", "soft")),
    Module("own", "自作モデル", "見た目", P, (
        F("model.kind", "モデル", "choice", default="歯車", choices=solid.names()), F("model.aim", "向き", "choice", default="tumble", choices=solid.AIM), F("model.point", "向ける側", "vec", -1, 1, [0, 0, 1]),
        F("model.pivot", "置く基準", "table", default="center"), F("model.turn", "はじめの傾き", "vec", -180, 180, [0, 0, 0], "度"), F("model.yaw", "回す角度", "range", -180, 360, [0, 360], "度"), F("model.lean", "倒す角度", "range", 0, 90, [0, 0], "度"),
        F("model.spin", "回る速さ", "range", -4, 4, [.3, .9], "回/秒"), F("model.spin_axis", "回る軸", "vec", -1, 1, [0, 0, 1]), F("model.orbit", "並びごと回す", "num", -2, 2, 0., "回/秒"),
        F("model.appear", "現れ方", "choice", default="scale", choices=solid.APPEAR), F("model.appear_time", "現れる時間", "num", 0, 3, .2, "秒"),
        F("model.vanish", "消え方", "choice", default="scale", choices=solid.VANISH), F("model.vanish_time", "消える時間", "num", 0, 3, .3, "秒"), F("model.edge", "溶ける縁の幅", "num", 0, .5, .12),
        F("model.flash", "光から実体へ", "num", 0, 2, 0., "秒"), F("model.light", "光でできた姿", "num", 0, 1, 0.), F("model.rim", "縁の明るさ", "num", 0, 2, .35), F("model.gloss", "つや", "num", 0, 2, .5),
        F("model.ink", "輪郭線の太さ", "num", 0, 4, 1.2, "画素"), F("model.ink_color", "輪郭線の色", "color", default="#1c1a2c"), F("model.shade", "陰で掛ける色", "vec", 0, 1, [.52, .50, .68]),
        F("model.vary", "明るさのばらつき", "num", 0, 1, 0.), F("model.scatter", "置く範囲", "vec", 0, 5, [0, 0, 0], "m"), F("model.detail", "三角の数の目安", "int", 200, 9000, 3600), F("shadow", "落とす影", "num", 0, 1, 0.)),
        start={"model": {"kind": "歯車"}}, clash=("model", "sprite", "trail", "star", "petal", "light", "refract", "soft")),
    # VX38 くっきりした絵柄から、結晶・ガラス・氷・水・金属まで。書かない値は、素材の名前に従う
    Module("finish", "素材の質感", "見た目", P, (
        F("model.finish", "素材", "choice", default="そのまま", choices=tuple(solid.FINISH)), F("model.clear", "透け", "num", 0, 1, 0.), F("model.bend", "屈折", "num", -.6, .6, .1), F("model.haze", "曇り", "num", 0, 1, 0.),
        F("model.depth", "色の深さ", "num", 0, 3, .5), F("model.inner", "中の光", "num", 0, 3, 0.), F("model.split", "虹", "num", 0, 1, 0.), F("model.reflect", "映り込み", "num", 0, 2, 0.),
        F("model.metal", "金属らしさ（-1 はモデルに従う）", "num", -1, 1, -1.), F("model.tone", "なめらかさ（-1 は見た目に従う）", "num", -1, 1, -1.), F("model.clear_parts", "部品ごとの透けやすさ", "table", default={})),
        start={"model": {"finish": "結晶"}}, needs=("own",)),
    Module("shatter", "砕く", "動き", P, (
        F("model.break.at", "砕ける時（生まれてからの秒か floor）", "table", default=1.), F("model.break.pieces", "かけらの数", "int", 2, 160, 36), F("model.break.speed", "飛び散る速さ", "range", 0, 12, [1.2, 4.], "m/秒"),
        F("model.break.push", "押す向き", "vec", -6, 6, [0, 0, 1.2], "m/秒"), F("model.break.source", "当たる所（モデルの中）", "vec", -1, 1, [0, 0, 0]), F("model.break.wave", "割れが伝わる時間", "num", 0, 1, .06, "秒"),
        F("model.break.spin", "かけらの回り", "range", 0, 6, [.4, 2.], "回/秒"), F("model.break.gravity", "かけらの重さ", "num", 0, 20, 9.8), F("model.break.drag", "空気の抵抗", "num", 0, 6, .6), F("model.break.bounce", "床での跳ね返り", "num", 0, 1, .28),
        F("model.break.inherit", "元の速さを受け継ぐ", "num", 0, 1, .35), F("model.break.inside", "断面の色", "color", default="#6a5f78"), F("model.break.heat", "断面の光", "num", 0, 3, 0.), F("model.break.seed", "割れ方の番号", "int", 0, 99, 3)),
        start={"model": {"break": {"at": 1., "pieces": 36}}}, needs=("own",)),
    Module("trail", "尾を引く", "見た目", P, (F("trail", "尾の長さ", "int", 0, 24, 8, "刻み"),), start={"trail": 8}, clash=("model", "own")),
    Module("star", "星の光条", "見た目", P, (
        F("star", "星になる割合", "num", 0, 1, .3), F("star_aspect", "光条の縦横比", "num", .1, 12, 2.), F("star_axis", "光条の向き", "vec", -1, 1, None), F("star_velocity", "飛ぶ向きへ伸ばす", "flag", default=False)),
        start={"star": .3}, clash=("model",)),
    Module("sequence", "模様を順に替える", "見た目", P, (F("sequence", "模様の並び", "table", default=["puff"]),), start={"sequence": ["puff", "shard"]}, needs=("sprite",)),
    Module("petal", "折り目の花びら（旧）", "見た目", P, (F("petal", "使う", "flag", default=True),), start={"petal": True}, clash=("sprite", "model")),
    Module("curves", "項目の時間変化", "見た目", ALL, (F("curves", "項目ごとの [秒, 値]", "table", default={}),), start={"curves": {"opacity": [[0, 1], [1, 0]]}}),
    # ---- 周り
    Module("light", "周りを照らす", "周り", ALL+WORN, (
        F("light.power", "強さ", "num", 0, 4, 1.), F("light.range", "届く距離", "num", .1, 15, 3.5, "m"), F("light.color", "光の色", "color", default=None),
        F("light.spread", "広い光にする", "flag", default=True), F("light.shadow", "影を落とさせる", "flag", default=False), F("light.block", "裏へ回さない", "flag", default=False)),
        start={"light": {"power": .5, "range": 4}}, clash=("model",)),
    Module("refract", "空気の歪み", "周り", ALL, (
        F("refract.bend", "形に沿うずれ", "num", -.3, .3, 0., "m"), F("refract.noise", "ゆらぎ", "num", 0, .2, 0., "m"), F("refract.size", "ゆらぎの細かさ", "num", .01, 1, .18, "m"),
        F("refract.flow", "ゆらぎの流れ", "vec", -5, 5, [0, 0, .6], "m/秒"), F("refract.keys", "強さの変化", "curve", 0, 2, [[0, 1], [1, 0]], time="sec")),
        start={"refract": {"noise": .02, "size": .18}}, clash=("model",)),
    Module("drape", "地面に沿う", "周り", ("particles", "arc", "stroke"), (F("drape.height", "貼る厚み・ずれが消える高さ", "num", .05, 3, .35, "m"),), start={"drape": {}}),
    Module("gust", "草をなびかせる風", "周り", ALL, (
        F("gust.power", "強さ", "num", 0, 4, 1.5), F("gust.reach", "届く距離", "num", .5, 15, 4., "m"), F("gust.speed", "広がる速さ", "num", .5, 30, 9., "m/秒"), F("gust.width", "波の幅", "num", .1, 4, .9, "m"),
        F("gust.lay", "倒れたまま残る割合", "num", 0, 1, 0.), F("gust.hold", "倒れている秒", "num", 0, 6, 1., "秒"), F("gust.recover", "起きるまで", "num", .1, 6, 2.5, "秒"), F("gust.swirl", "渦", "num", -3, 3, 0.),
        F("gust.dir", "向き [x,y]", "table", default=None), F("gust.delay", "遅らせる", "num", 0, 3, 0., "秒")),
        start={"gust": {"power": 1.5, "reach": 4, "lay": .4}}),
    Module("soft", "物との境目をなじませる", "周り", ("particles", "arc", "stroke", "shell"), (F("soft", "なじむ距離", "num", 0, 1, .15, "m"),), start={"soft": .15}, clash=("model",)),
    # ---- 人物の体（人物のいる場面でだけ見える）
    Module("worn", "掛ける時間", "発生", WORN, (F("start", "始まる時刻", "num", 0, 5, 0., "秒"), F("life", "長さ", "num", .05, 6, 1., "秒"),
        F("toward", "進む向き", "choice", default="up", choices=("up", "down", "front", "back", "left", "right")), F("colors", "色", "gradient", default=["#000000", "#ffffff"])), True),
    Module("melt", "溶ける・現れる", "見た目", WORN, (LIFE("melt.amount", "消えた量", 1, [[0, 0], [1, 1]]), F("melt.pattern", "模様", "choice", default="noise", choices=("noise", "blocks")),
        F("melt.size", "模様の大きさ", "num", .01, .3, .07, "m"), F("melt.edge", "光る縁の幅", "num", 0, .3, .07), F("melt.lean", "進む向きのそろい方", "num", 0, 1, .45),
        F("melt.heat", "縁の手前が光に変わる幅", "num", 0, 1, 0.), F("melt.gain", "縁の明るさ", "num", 0, 6, 2.), F("melt.color", "縁の色", "color", default=None)), start={"melt": {"amount": [[0, 0], [1, 1]]}}),
    Module("wash", "全身を1色に", "見た目", WORN, (LIFE("wash.amount", "量", 1, 1.), F("wash.form", "元の明暗を残す", "num", 0, 1, .25), F("wash.gain", "明るさ", "num", 0, 6, 1.), F("wash.color", "色", "color", default=None)),
        start={"wash": {"amount": [[0, 1], [.35, 1], [1, 0]]}}),
    Module("outline", "体の縁が光る", "見た目", WORN, (LIFE("outline.amount", "量", 1, 1.), F("outline.power", "細さ", "num", .5, 8, 2.6), F("outline.gain", "明るさ", "num", 0, 6, 1.6), F("outline.color", "色", "color", default=None)),
        start={"outline": {"amount": [[0, 0], [.15, 1], [.8, 1], [1, 0]]}}),
    Module("lines", "体の上を走る光", "見た目", WORN, (LIFE("lines.amount", "量", 1, 1.), F("lines.kind", "形", "choice", default="vein", choices=("vein", "scan", "grid")), F("lines.size", "大きさ", "num", .01, .8, .06, "m"),
        F("lines.speed", "流れる速さ", "num", -4, 4, 1.), F("lines.cover", "光る広さ", "num", .01, 1, .5), F("lines.gain", "明るさ", "num", 0, 6, 1.6), F("lines.color", "色", "color", default=None)),
        start={"lines": {"amount": [[0, 0], [.15, 1], [.8, 1], [1, 0]], "kind": "vein"}}),
    Module("ignite", "飾りや羽が灯る", "見た目", WORN, (LIFE("ignite.amount", "量", 1, 1.), LIFE("ignite.reach", "光が届いた割合（0 起点〜1.3 全身）", 2, 1.3), F("ignite.from", "起点", "choice", default="chest", choices=skin.POINTS),
        F("ignite.gain", "明るさ", "num", 0, 6, 1.6), F("ignite.width", "先端の明るい帯", "num", .01, .6, .1), F("ignite.speed", "脈の速さ", "num", -4, 4, 1.), F("ignite.pulse", "脈の強さ", "num", 0, 4, 1.2), F("ignite.color", "色", "color", default=None)),
        start={"ignite": {"amount": [[0, 0], [.1, 1], [.8, 1], [1, 0]], "reach": [[0, 0], [.4, 1.6]]}, "where": {"metal": 1., "gem": 1.5, "trim": .9, "wing": .6}}),
    Module("where", "光らせる所を選ぶ", "見た目", WORN, tuple(F(f"where.{k}", n, "num", 0, 2, 0.) for k, n in skin.NAMES.items()), start={"where": {"metal": 1., "gem": 1.5, "trim": .9, "wing": .6}}),
    Module("dim", "まわりを暗く落とす", "周り", WORN, (LIFE("dim.amount", "暗さ", 1, .6), F("dim.color", "残す色合い", "color", default=None)), start={"dim": {"amount": [[0, 0], [.15, .9], [.8, .9], [1, 0]]}}),
    Module("skin", "体の面から出す", "発生", P, (*(F(f"skin.where.{k}", n, "num", 0, 4, 0.) for k, n in skin.NAMES.items()), F("skin.order", "生まれる順", "choice", default=None, choices=("out", "up", "down", "front")), F("skin.layer", "合わせる体の層（先端に沿うとき）", "choice", default=None), F("skin.lead", "先回りする時間", "num", -1, 1, 0., "秒"), F("skin.from", "起点", "choice", default="chest", choices=skin.POINTS),
        F("skin.out", "面から離れる速さ", "num", -3, 3, 0., "m/秒"), F("skin.lift", "面から浮かせる距離", "num", -.5, .5, 0., "m"), F("skin.spot", "起点の1点から出す", "flag", default=False), F("skin.stick", "体に付いて動く", "flag", default=False)), start={"skin": {"order": "out", "out": .4}}),
    Module("area", "体の一部だけ", "周り", WORN, (F("area", "目印と半径", "table", default={"at": "hand_r", "radius": .35}),), start={"area": {"at": "hand_r", "radius": .35}}),
)
BY_ID = {m.id: m for m in MODULES}
HIDDEN = {"name", "type", "enabled", "muted", "off"}         # 部品でなく、層の見出しで扱う項目


def get(q, path, default=None):
    for k in path.split("."):
        if not isinstance(q, dict) or k not in q:
            return default
        q = q[k]
    return q


def _put(q, path, value):
    *way, last = path.split(".")
    for k in way:
        if not isinstance(q.get(k), dict):
            q[k] = {}
        q = q[k]
    q[last] = value


def _drop(q, path):
    *way, last = path.split(".")
    up = q
    for k in way:
        up = up.get(k)
        if not isinstance(up, dict):
            return
    up.pop(last, None)
    if way and not up:
        _drop(q, ".".join(way))


def _merge(q, more):
    for k, v in more.items():
        if isinstance(v, dict) and isinstance(q.get(k), dict):
            _merge(q[k], v)
        else:
            q.setdefault(k, deepcopy(v))


def modules(kind):
    return [m for m in MODULES if kind in m.kinds]


def has(q, m):
    if m.base:
        return True
    if m.id in ("model", "own"):                           # 花びらなどの型か、自作モデルか
        return "model" in q and q["model"].get("kind") != "blob" and solid.own(q["model"]) == (m.id == "own")
    if m.id == "blob":
        return q.get("model", {}).get("kind") == "blob"
    if m.id in ("sprite", "band"):                         # 模様の土台。ほかの material の部品と分ける
        return "material" in q
    if m.id == "drape":                                    # 高さを書かない "drape": {} も、沿う
        return "drape" in q
    return any(get(q, f.path) is not None for f in m.fields)


def _models(q):
    """名前で選べるモデルと、いま使っている物（パスで書いた物も）"""
    return sorted({*solid.names(), q["model"]["kind"]})


def _followed(d):
    from .body import leads
    return [x["name"] for x in d["layers"] if leads(x)] if d else []


def _value(q, m, f):
    """いまの値。自作モデルで書いていない項目は、選んだ素材の値"""
    if m.id in ("own", "finish") and get(q, f.path) is None and f.path.startswith("model.") and f.path.count(".") == 1:
        k = f.path[6:]
        return solid.get(q["model"], k) if k in solid.DEFAULT else f.default
    return get(q, f.path, f.default)


def shown(q, path):
    """書いていない項目も、画面に出る値で返す。項目に無ければ None"""
    rows = [(m, f) for m in modules(q["type"]) for f in m.fields if f.path == path]
    rows.sort(key=lambda r: not has(q, r[0]))
    return _value(q, *rows[0]) if rows else get(q, path)


def named(q, key):
    """画面の項目名（透け、虹など）を、設計の項目へ直す。付いている部品を先に見て、決まらなければそのまま返す"""
    if get(q, key) is not None or any(f.path == key for m in modules(q["type"]) for f in m.fields):
        return key
    key = normalize("NFC", key)
    rows = [(has(q, m), f.path) for m in modules(q["type"]) for f in m.fields if normalize("NFC", f.label.split("（")[0]) == key]
    for on in (True, False):
        found = {p for h, p in rows if h == on}
        if found:
            if len(found) > 1:
                raise ValueError(f"「{key}」が複数あります。{' / '.join(sorted(found))} のどれかを書いてください")
            return found.pop()
    return key


def view(q, d=None):
    """付いている部品を上から順に。項目の値が無いものは省略時の値で返し、written で分ける"""
    rows = []
    for m in modules(q["type"]):
        if has(q, m):
            rows.append(dict(id=m.id, title=m.title, group=m.group, base=m.base, fields=[
                dict(path=f.path, label=f.label, widget=f.widget, value=deepcopy(_value(q, m, f)),
                     written=get(q, f.path) is not None, lo=f.lo, hi=f.hi, unit=f.unit, choices=_followed(d) if f.path == "skin.layer" else _models(q) if m.id == "own" and f.path == "model.kind" else list(f.choices), time=f.time) for f in m.fields
                if not ("shape" in q and f.path in ("radius", "speed", "lift"))]))      # 放出の形が受け持つ項目は出さない
    return rows


def why_not(q, m, d=None):
    """この層に足せない理由。足せるなら空。d は作品全体"""
    if m.id == "flow" and d and not any(x["type"] == "gas" and x.get("enabled", True) for x in d["layers"]):
        return "先に「気体」の層が必要です"
    on = [x.id for x in modules(q["type"]) if has(q, x)]
    need = [x for x in m.needs if q["type"] in BY_ID[x].kinds]
    lack = [x for x in need if x not in on]
    if lack:
        return "先に「"+"」「".join(BY_ID[x].title for x in lack)+"」が必要です"
    hit = [x for x in on if (x in m.clash or m.id in BY_ID[x].clash) and not BY_ID[x].base]
    if hit:
        return "「"+"」「".join(BY_ID[x].title for x in hit)+"」と一緒に使えません"
    if m.id in ("children", "surface"):
        return "" if m.id in q.get("off", {}) else "値が必要です。--set で書いてください"
    return ""


def addable(q, d=None):
    return [dict(id=m.id, title=m.title, group=m.group, why=why_not(q, m, d)) for m in modules(q["type"]) if not has(q, m)]


def resolve(names, key):
    """入力だけを照合する。Macで濁点が分かれても、設計内の元の名前と参照は保つ。"""
    if not isinstance(key, str):
        raise ValueError("名前は文字列で指定してください")
    if key in names:
        return key
    wanted = normalize("NFC", key)
    matches = [name for name in names if normalize("NFC", name) == wanted]
    if len(matches) > 1:
        raise ValueError(f"名前 {key!r} の候補が複数あります。元の名前を指定してください")
    return matches[0] if matches else None


def layer(d, name, *, exact=False):
    by_name = {q["name"]: q for q in d["layers"]}
    key = name if exact else resolve(by_name, name)
    if key in by_name:
        return by_name[key]
    raise ValueError(f"層 {name} がありません。あるのは {' / '.join(q['name'] for q in d['layers'])}")


def module(q, key):
    key = normalize("NFC", key)
    for m in modules(q["type"]):
        if key in (m.id, m.title):
            return m
    raise ValueError(f"部品 {key} は {q['type']} の層にありません。使えるのは {' / '.join(m.title for m in modules(q['type']))}")


def add(d, name, key):
    d = deepcopy(d)
    q = layer(d, name)
    m = module(q, key)
    if has(q, m):
        raise ValueError(f"{name} には「{m.title}」が付いています")
    why = why_not(q, m, d)
    if why:
        raise ValueError(f"{name} に「{m.title}」を足せません。{why}")
    saved = q.get("off", {}).pop(m.id, None)
    if "off" in q and not q["off"]:
        del q["off"]
    if m.id == "shape":                                  # 今の速さと広がりを引き継ぎ、二重の指定を残さない
        out = {"speed": [0., round(float(max(q.pop("speed", 2.), q.pop("lift", 3.))), 3)], "radius": q.pop("radius", 0) or .1}
        saved = saved or {"shape": dict(m.start["shape"], **out)}
    if m.id == "blob":                                   # くっつける玉は64個まで
        q["count"] = min(q.get("count", 80), 40)
    _merge(q, saved or m.start)
    return validate(d)


def remove(d, name, key):
    """外す。値は off に取っておく。この部品が無いと成り立たない部品も一緒に外す"""
    d = deepcopy(d)
    q = layer(d, name)
    m = module(q, key)
    if m.base:
        raise ValueError(f"「{m.title}」は外せません")
    if not has(q, m):
        raise ValueError(f"{name} に「{m.title}」は付いていません")
    for x in modules(q["type"]):
        if x.id != m.id and has(q, x) and m.id in x.needs and not any(
                y != m.id and q["type"] in BY_ID[y].kinds and has(q, BY_ID[y]) for y in x.needs):
            d = remove(d, name, x.id)
            q = layer(d, name)
    keep = {}
    for f in m.fields:
        v = get(q, f.path)
        if v is not None:
            _put(keep, f.path, v)
            _drop(q, f.path)
    if m.id == "blob":                                   # 型ごと外し、ただの粒へ戻す
        q.pop("model", None)
        keep.setdefault("model", {})["kind"] = "blob"
    if m.id == "drape":
        q.pop("drape", None)
        keep.setdefault("drape", {})
    if m.id == "shape":                                  # 形を外したら、近い速さの指定へ戻す
        q |= dict(speed=keep["shape"].get("speed", [1, 2])[1], lift=0, radius=keep["shape"].get("radius", .2))
    q.setdefault("off", {})[m.id] = keep
    return validate(d)


def put(d, name, path, value):
    d = deepcopy(d)
    q = layer(d, name)
    if path in HIDDEN-{"enabled", "muted"}:
        raise ValueError(f"{path} はここでは変えられません")
    if value is None:
        _drop(q, path)
    else:
        _put(q, path, value)
    return validate(d)


def unique(d, name):
    used, n, base = {q["name"] for q in d["layers"]}, 2, name
    while resolve(used, name):
        name, n = f"{base}_{n}", n+1
    return name


def _parts(d, fn):
    """要素の表（parts）があれば、層の増減に合わせる。空になった要素は消す"""
    if "parts" in d:
        rows = [p | dict(layers=fn(p["layers"])) for p in d["parts"]]
        rows = [p for p in rows if p["layers"]]
        known = {n for p in rows for n in p["layers"]}
        lost = [q["name"] for q in d["layers"] if q["name"] not in known]
        if lost:
            rows.append(dict(role="余韻", name=unique(dict(layers=[dict(name=p["name"]) for p in rows]), "追加"), layers=lost))
        d["parts"] = rows
        if not rows or len(rows) > 8:
            del d["parts"]
    return d


def relink(layers, names):
    """ほかの層を名前で指す所（子の粒、体の先端）を、付け替えた名前に合わせる。names は 元の名前 → 新しい名前"""
    for q in layers:
        for r in [*q.get("children", []), *([q["skin"]] if "layer" in q.get("skin", {}) else [])]:
            r["layer"] = names.get(r["layer"], r["layer"])


def insert(d, layers, after=None):
    """層を足す。名前が重なるときは番号を付ける。粒の散り方は、前からある層も新しい層も固定する"""
    from .catalog import lock_particles
    d = lock_particles(d)[0] if d["layers"] else deepcopy(d)
    at = len(d["layers"]) if after is None else [q["name"] for q in d["layers"]].index(layer(d, after)["name"])+1
    names, before, moved = [], {x.get("seed") for x in d["layers"]}, {}
    for i, q in enumerate(layers):
        q = deepcopy(q)
        q["name"] = unique(d, q["name"])
        if q["type"] == "particles":
            used, old = {x.get("seed") for x in d["layers"]} | {x["seed"] for x in layers if "seed" in x}, q.get("seed")
            if old is None or old in before:               # 同じ乱数だった層どうし（形と、その光）は、そろえたまま移す
                q["seed"] = moved[old] if old in moved else next(n for n in range(len(used)+1) if n not in used)
                if old is not None:
                    moved[old] = q["seed"]
        d["layers"].insert(at+i, q)
        names.append(q["name"])
    relink([q for q in d["layers"] if q["name"] in names], dict(zip((q["name"] for q in layers), names)))
    return validate(_parts(d, lambda x: x)), names


def delete(d, name):
    d = deepcopy(d)
    q = layer(d, name)
    name = q["name"]
    if len(d["layers"]) == 1:
        raise ValueError("最後の1層は消せません")
    from .catalog import lock_particles
    parents = [x["name"] for x in d["layers"] if any(r["layer"] == name for r in x.get("children", []))]
    if parents:
        raise ValueError(f"{name} は {'・'.join(parents)} の子です。先に「子の粒を生む」を外してください")
    follow = [x["name"] for x in d["layers"] if x["name"] != name and x.get("skin", {}).get("layer") == name]
    if follow:
        raise ValueError(f"{name} の先端に {'・'.join(follow)} が合わせてあります。先にその層を消すか、生まれる順（skin.order）を変えてください")
    d = lock_particles(d)[0]
    d["layers"] = [x for x in d["layers"] if x["name"] != q["name"]]
    return validate(_parts(d, lambda x: [n for n in x if n != name]))


def pick(d, text):
    """層の選び方 → 層の名前の並び。名前・jet_*・コンマ区切り・ひな形の名前（group）"""
    from fnmatch import fnmatchcase
    out = []
    names = [q["name"] for q in d["layers"]]
    groups = dict.fromkeys(q["group"] for q in d["layers"] if q.get("group"))
    for w in (x.strip() for x in text.split(",")):
        if not w:
            raise ValueError("層の指定が空です")
        exact = resolve(names, w)
        group = None if exact else resolve(groups, w)
        key = normalize("NFC", w)
        hit = [exact] if exact else [q["name"] for q in d["layers"]
                                    if (group and q.get("group") == group) or key == q.get("role")
                                    or fnmatchcase(normalize("NFC", q["name"]), key)]
        if not hit:
            raise ValueError(f"層 {w!r} がありません。層は {' / '.join(q['name'] for q in d['layers'])}"+(f"、まとまりは {' / '.join(groups)}" if groups else ""))
        out += [n for n in hit if n not in out]
    return out


def copy(d, name, new):
    """すぐ手前に複製する"""
    q = layer(d, name)
    name = q["name"]
    d = insert(d, [q], name)[0]
    names = [x["name"] for x in d["layers"]]
    return rename(d, names[names.index(name)+1], new) if new else d


def move(d, name, step):
    """描く順を変える。後ろの層ほど手前に描く"""
    from .catalog import lock_particles
    d = lock_particles(d)[0]
    i = [q["name"] for q in d["layers"]].index(layer(d, name)["name"])
    j = min(max(i+step, 0), len(d["layers"])-1)
    d["layers"].insert(j, d["layers"].pop(i))
    return validate(d)


def rename(d, old, new):
    d = deepcopy(d)
    q = layer(d, old)
    old = q["name"]
    if not isinstance(new, str) or not new.strip() or resolve([x["name"] for x in d["layers"]], new):
        raise ValueError(f"名前 {new!r} は空か、使用中です")
    q["name"] = new
    relink(d["layers"], {old: new})
    for r in d.get("controls", []):
        for t in r["targets"]:
            if t["layer"] == old:
                t["layer"] = new
    return validate(_parts(d, lambda names: [new if n == old else n for n in names]))


def reach():
    """表から届かない設計の項目。空であること（試験用）"""
    lost = {}
    for kind, spec in FIELDS.items():
        have = {f.path.split(".")[0] for m in modules(kind) for f in m.fields}
        gone = set(spec)-have
        if gone:
            lost[kind] = sorted(gone)
    paths = {f.path for m in MODULES for f in m.fields}
    inside = dict(material={"map", "detail", "blend", "edge_color", "taper", "scatter", *material.PAIR, *material.ONE, *material.TIMED, *material.LIFE},
                  model={"kind", "accent", "shade", *model.KEYS, *solid.DEFAULT, *solid.SHARED, "break"}, light={*light.DEFAULT, "color"}, refract={*refract.LIMITS, "flow", "keys"},
                  shape=set(shape.SHAPE), vary=set(shape.VARY), motion={"speed", "limit", "inherit"})
    paths |= {p.rsplit(".", 1)[0] for p in paths if p.count(".") > 1}
    inside["model.break"] = set(solid.BREAK)
    for name, keys in inside.items():
        gone = {k for k in keys if f"{name}.{k}" not in paths}
        if gone:
            lost[name] = sorted(gone)
    return lost
