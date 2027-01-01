# Copyright (c) 2026 Lida
"""シミュレーションから効果音を作る（AU111）。録音は使わない。

    make({"kind": "剣の打ち合い", "style": .7}) → Sound(x, mark, info)

style は 0（リアル：計算した音そのまま）〜1（演出：アニメ・ゲーム調）。間の値も使える。
solid.py 固い物　air.py 空気・火・電気・水　form.py 3Dモデルの形の響き　lasting.py 雨・漂う物・こすれる物　ground.py 足音　style.py 演出の層
"""
from copy import deepcopy
from dataclasses import dataclass, field
import difflib
import math
import time
import numpy as np
from . import air, ambience, cloth, form, ground, lasting, shoe, solid, style
from .common import MATERIALS, SR, put, spl

BLADE = dict(material="鋼", length=.95, width=.032, thick=.0055, at=.62)

# 種類ごとの、計算する関数・値の既定（値, 下限, 上限）・演出の性格
PHYSICS = {
    "swing": (air.swing, dict(length=(.75, .1, 4), reach=(.75, 0, 3), thick=(.005, .001, .3), arc=(160, 10, 400), duration=(.17, .05, 3), tone=(4.5, 1, 30), pieces=(10, 3, 24), lean=(4, 0, 90))),
    "gust": (air.gust, dict(speed=(26, 2, 90), seconds=(1.6, .2, 12), scale=(1, .1, 10), whirl=(.6, 0, 12), loop=(0, 0, 1))),
    "clash": (solid.clash, dict(a=None, b=None, speed=(9, .2, 40), push=(120, 0, 2000), slide=(0, 0, 12), slide_seconds=(.28, .02, 2), hold=(1, 0, 20), seconds=(2.2, .2, 8))),
    "blow": (solid.blow, dict(mass=(3.2, .1, 60), body=(62, 2, 500), speed=(8, .3, 40), stiff=(1, .1, 8), cloth=(.6, 0, 1), seconds=(.5, .1, 3))),
    "step": (ground.footstep, dict(floor=("石",), shoe=("靴",), mass=(58, 5, 600), speed=(1.1, .1, 8), run=(0, 0, 1), contact=(.62, .06, 2), slide=(0, 0, 2), seconds=(.8, .1, 3))),
    "shatter": (solid.shatter, dict(material=("ガラス",), size=(.5, .03, 6), thick=(.005, .001, .5), energy=(12, .05, 60000), height=(1., 0, 8), bounce=(.38, 0, .8), spread=(1.6, .5, 60), grow=(0, 0, 8), most=(170, 12, 400), seconds=(2.2, .3, 10))),
    "fire": (air.fire, dict(width=(.8, .05, 12), fierce=(1, .1, 6), ignite=(.12, 0, 2), crackle=(.5, 0, 6), seconds=(2.2, .3, 20), loop=(0, 0, 1))),
    "rain": (lasting.rain, dict(rain=(20, .2, 200), area=(12, .5, 400), onto=("地面",), seconds=(3, .3, 20), loop=(0, 0, 1))),
    "drift": (lasting.drift, dict(speed=(3, .2, 40), size=(1, .02, 20), dull=(1500, 100, 20000), touch=(0, 0, 2000), grain_ms=(2, .2, 20), seconds=(3, .3, 20), loop=(0, 0, 1))),
    "rub": (lasting.rub, dict(material=("天晶",), body=("器",), pitch=(330, 40, 4000), mass=(.3, .01, 200), thick=(.004, .0005, .2), speed=(.15, .001, 5), press=(1, .01, 5000), rough=(.05, 0, 2), damp=(0, 0, 400), voices=(1, 1, 5), seconds=(2.5, .3, 12), loop=(0, 0, 1))),
    "rustle": (cloth.rustle, dict(fabric=("綿",), area=(1.2, .02, 40), speed=(2.2, .05, 15), bend=(5, 0, 60), seconds=(1.1, .1, 60))),
    "wind": (ambience.wind, dict(leaf=("広葉",), wind=(3, .2, 25), gust=(.5, 0, 1), count=(16, 0, 120), near=(6, .5, 80), height=(8, .2, 40), seconds=(6, .5, 60), loop=(0, 0, 1))),
    "thunder": (air.thunder, dict(length=(900, .1, 8000), distance=(160, .3, 8000), power=(28, .01, 2000), pulse=(2.2, .02, 40), repeat=(3, 1, 60), gap=(.07, .002, 1), seconds=(4.5, .1, 20))),
    "blast": (air.blast, dict(tnt=(1.2, .0005, 5000), distance=(14, 1, 5000), height=(1.2, .1, 200), seconds=(2.6, .3, 15))),
    "splash": (air.splash, dict(litres=(6, .02, 3000), speed=(4, .2, 25), seconds=(1.5, .2, 8))),
    "swarm": (air.swarm, dict(gather=(1.2, .1, 10), seconds=(1.7, .15, 12), grains=(22, 1, 80), pitch=(330, 60, 2400), pull=(1.4, .1, 3), core=(.22, .05, .9), release=(.12, .01, 4), power=(1, .05, 10))),
}
CHOICES = {"floor": ground.FLOORS, "onto": ("地面", "水", "葉"), "fabric": tuple(cloth.FABRICS), "leaf": ambience.LEAVES}
WHOLE = ("loop", "voices", "pieces", "repeat", "grains", "most", "count")

LOOK = dict(charge=0., weight=.6, edge=.6, shine=.3, tail=.5)
MORE = dict(charge_seconds=(.32, .05, 3), weight_seconds=(.42, .08, 3), tail_seconds=(1.1, .1, 8), pitch=(52, 25, 200), shine_hz=(1900, 300, 8000))


def _p(kind, note, look=None, exaggerate=None, tags=(), **k):
    return dict(kind=kind, note=note, look=look or {}, exaggerate=exaggerate or {}, tags=tags, values=k)


# すぐ使える名前。exaggerate は、演出を強めるほど物理の値そのものに掛ける倍率
PRESETS = {
    "剣を振る": _p("swing", "刀剣の風切り", dict(weight=.25, edge=.5, shine=.35, tail=.35, pitch=70), dict(thick=1.5, duration=1.25), ("斬撃", "刀", "居合")),
    "大剣を振る": _p("swing", "幅の広い重い刃", dict(weight=.7, edge=.35, shine=.15, tail=.45, pitch=48), dict(thick=1.6), ("大剣", "斧"), length=1.5, reach=.6, thick=.013, duration=.30, tone=3.2),
    "拳を振る": _p("swing", "腕の風切り", dict(weight=.3, edge=.25, shine=0, tail=.2, pitch=75), dict(duration=.85), ("パンチ", "素振り"), length=.45, reach=.40, thick=.014, arc=95, duration=.12, tone=1.3),
    "棒を振る": _p("swing", "丸い棒の低い風切り", dict(weight=.3, edge=.2, shine=0, tail=.25), {}, ("杖", "槍", "棍"), length=1.5, reach=.4, thick=.026, duration=.32, tone=6),
    "突風": _p("gust", "吹き抜ける風", dict(weight=.35, edge=.1, shine=0, tail=.5), dict(scale=1.4), ("風", "竜巻", "衝撃波")),
    "剣の打ち合い": _p("clash", "刃と刃が当たる", dict(weight=.45, edge=.9, shine=.8, tail=.6, pitch=62), dict(speed=1.3), ("受け", "鍔迫り合い", "金属"), a=dict(BLADE), b=dict(BLADE, length=.92, thick=.006, at=.48)),
    "剣を受け流す": _p("clash", "当たって刃が滑る", dict(weight=.25, edge=.8, shine=1., tail=.6, pitch=66), {}, ("受け流し", "滑り"), a=dict(BLADE), b=dict(BLADE, length=.92, at=.44), speed=6, slide=3.2, slide_seconds=.36),
    "剣を抜く": _p("clash", "鞘から刃が滑り出る", dict(weight=.1, edge=.5, shine=.9, tail=.5), {}, ("抜刀", "鞘"), a=dict(BLADE, at=.2), b=dict(material="木", length=.8, width=.05, thick=.012, at=.95), speed=.6, push=30, slide=2.6, slide_seconds=.42),
    "盾で受ける": _p("clash", "厚い鉄板に刃が当たる", dict(weight=.9, edge=.7, shine=.45, tail=.7, pitch=50), {}, ("盾", "ガード"), a=dict(BLADE), b=dict(material="鋼", length=.75, width=.55, thick=.004, at=.42), speed=10),
    "物をたたく": _p("clash", "固い棒で物をたたく。b に model を書くと、その形で鳴る", dict(weight=.4, edge=.6, shine=.3, tail=.5, pitch=58), {}, ("当たる", "ノック", "箱"), a=dict(material="木", length=.3, width=.025, thick=.025, at=.9), b=dict(material="木", length=.6, width=.3, thick=.015, at=.4), speed=4, push=0, hold=.05, seconds=3.5),
    "木を打つ": _p("clash", "木刀どうし", dict(weight=.5, edge=.6, shine=0, tail=.3, pitch=72), {}, ("木刀", "拍子木"), a=dict(material="木", length=1., width=.03, thick=.025, at=.7), b=dict(material="木", length=1., width=.03, thick=.025, at=.5), speed=8),
    "鐘": _p("clash", "青銅の板を打つ", dict(weight=.2, edge=.3, shine=.9, tail=.9), {}, ("金属", "ベル"), a=dict(material="青銅", length=.42, width=.09, thick=.012, at=.5), b=dict(material="木", length=.3, width=.03, thick=.03, at=.8), speed=3, push=0, hold=0, seconds=4.),
    "殴る": _p("blow", "こぶしが体に入る", dict(weight=1., edge=.8, shine=0, tail=.25, pitch=54, weight_seconds=.32), dict(speed=1.35), ("打撃", "パンチ", "ヒット")),
    "重い一撃": _p("blow", "体重の乗った蹴りや柄", dict(weight=1., edge=.75, shine=0, tail=.5, pitch=42, weight_seconds=.6), dict(speed=1.3), ("蹴り", "強打"), mass=9, speed=10, stiff=1.6),
    "軽い打撃": _p("blow", "素早い当て", dict(weight=.45, edge=.9, shine=0, tail=.12, pitch=85, weight_seconds=.18), {}, ("ジャブ",), mass=1.4, speed=8, stiff=2.2, seconds=.35),
    "倒れる": _p("blow", "体が床に落ちる", dict(weight=.8, edge=.2, shine=0, tail=.3, pitch=46), {}, ("転倒", "落下"), mass=40, body=300, speed=2.6, stiff=.6, cloth=1., seconds=.7),
    "歩く足音": _p("step", "石の床を靴で1歩。floor と shoe で変わる", dict(weight=.25, edge=.35, shine=0, tail=.12, pitch=62, weight_seconds=.16), dict(speed=1.25), ("足音", "歩行")),
    "走る足音": _p("step", "短く強い1歩", dict(weight=.4, edge=.45, shine=0, tail=.14, pitch=58, weight_seconds=.18), dict(speed=1.25), ("走り", "ダッシュ"), run=1., speed=2.2, contact=.24, seconds=.5),
    "踏み込み": _p("step", "強く踏んで足が滑る", dict(weight=.35, edge=.6, shine=0, tail=.14, pitch=56, weight_seconds=.2), dict(speed=1.3), ("ダン", "震脚"), shoe="ブーツ", run=.6, speed=3.2, contact=.40, slide=.12),
    "着地": _p("step", "跳んで両足で着く", dict(weight=.45, edge=.45, shine=0, tail=.14, pitch=52, weight_seconds=.24), dict(speed=1.2), ("ジャンプ", "飛び降り"), shoe="ブーツ", run=1., speed=3.6, mass=110, contact=.42),
    "忍び足": _p("step", "音を抑えた1歩", dict(weight=.05, edge=.05, shine=0, tail=.05), {}, ("忍ぶ",), shoe="裸足", speed=.4, contact=.9, seconds=1.),
    "ガラスが割れる": _p("shatter", "窓が割れて散る", dict(weight=.3, edge=.8, shine=.7, tail=.5), dict(energy=1.5), ("破片", "割れる")),
    "氷が砕ける": _p("shatter", "氷の塊が砕ける", dict(weight=.5, edge=.8, shine=.9, tail=.6, pitch=58), {}, ("氷", "砕氷"), material="氷", size=.7, thick=.03, energy=40, bounce=.2),
    "凍りつく": _p("shatter", "氷が育ち、ひびが走る", dict(charge=0., weight=.1, edge=.4, shine=1., tail=.7), {}, ("凍結", "冷気"), material="氷", size=.8, thick=.012, energy=5, grow=1.1, height=.05, bounce=.1),
    "水晶が砕ける": _p("shatter", "澄んだ結晶が散る", dict(weight=.25, edge=.6, shine=1., tail=.8), {}, ("宝石", "結晶"), material="水晶", size=.5, thick=.008, energy=9, bounce=.5),
    "岩が砕ける": _p("shatter", "石の塊が割れて転がる", dict(weight=1., edge=.5, shine=0, tail=.6, pitch=40, weight_seconds=.8), dict(energy=1.6), ("瓦礫", "地割れ", "破壊"), material="石", size=1.4, thick=.10, energy=2600, bounce=.22, height=.8, seconds=2.8, most=70),
    "木が割れる": _p("shatter", "板が折れて散る", dict(weight=.6, edge=.7, shine=0, tail=.35, pitch=60), {}, ("木箱", "折れる"), material="木", size=.8, thick=.018, energy=600, bounce=.25, most=45),
    "炎": _p("fire", "燃え上がる炎", dict(weight=.5, edge=.25, shine=0, tail=.35, pitch=46, weight_seconds=.7), dict(fierce=1.8), ("火", "炎上")),
    "火球": _p("fire", "一気に燃える大きな玉", dict(charge=.5, weight=.9, edge=.4, shine=.1, tail=.55, pitch=42, weight_seconds=.8), dict(fierce=2.), ("炎の技", "着火"), width=1.8, fierce=2.2, ignite=.07, crackle=.2, seconds=1.6),
    "焚き火": _p("fire", "はぜる薪", dict(weight=0, edge=.1, shine=0, tail=.1), {}, ("たき火", "薪"), width=.5, fierce=.6, ignite=0, crackle=2.4, seconds=5.),
    "落雷": _p("thunder", "近くに落ちる雷", dict(charge=0, weight=1., edge=1., shine=.15, tail=.7, pitch=38, weight_seconds=1.1, tail_seconds=2.), dict(distance=.6), ("雷", "稲妻"), distance=45, length=700, power=60, pulse=1.4, seconds=3.6),
    "遠雷": _p("thunder", "遠くで響く雷", dict(weight=.4, edge=0, shine=0, tail=.8, tail_seconds=2.6), {}, ("雷鳴",), distance=2600, length=3200, power=22, pulse=9, repeat=4, gap=.22, seconds=9.),
    "電撃": _p("thunder", "手もとから走る放電", dict(charge=.3, weight=.6, edge=.9, shine=.45, tail=.4, pitch=56), dict(repeat=1.4), ("放電", "雷撃", "スパーク"), distance=2.4, length=1.8, power=5, pulse=.07, repeat=34, gap=.016, seconds=.85),
    "爆発": _p("blast", "中くらいの爆発", dict(weight=1., edge=.6, shine=0, tail=.8, pitch=34, weight_seconds=1.2, tail_seconds=1.9), {}, ("爆風", "破裂")),
    "大爆発": _p("blast", "建物ほどの爆発", dict(charge=.4, weight=1., edge=.5, shine=0, tail=1., pitch=29, weight_seconds=1.9, tail_seconds=3.), {}, ("大破",), tnt=60, distance=70, height=4, seconds=4.5),
    "雨": _p("rain", "本降りの雨", dict(weight=0, edge=0, shine=0, tail=.1), {}, ("雨音",)),
    "土砂降り": _p("rain", "たたきつける雨", dict(weight=.1, edge=0, shine=0, tail=.1), {}, ("豪雨", "嵐"), rain=90, area=20),
    "雪が舞う": _p("drift", "音を吸われた静かな空気", dict(weight=0, edge=0, shine=.15, tail=.2), {}, ("雪", "吹雪"), speed=2.2, size=.9, dull=800, touch=40, grain_ms=1.2),
    "煙が広がる": _p("drift", "ふくらむ煙の低い息", dict(weight=.2, edge=0, shine=0, tail=.2), {}, ("煙", "蒸気"), speed=6, size=.35, dull=1500),
    "霧が漂う": _p("drift", "床をはう冷たい空気", dict(weight=0, edge=0, shine=.1, tail=.3), {}, ("霧", "もや", "冷気の流れ"), speed=2.6, size=.6, dull=700),
    "葉が舞う": _p("drift", "葉が触れ合うさらさら", dict(weight=0, edge=0, shine=0, tail=.1), {}, ("木の葉", "落ち葉"), speed=4, size=.05, dull=4500, touch=240, grain_ms=3),
    "花びらが舞う": _p("drift", "軽い花びらと風", dict(weight=0, edge=0, shine=.35, tail=.3), {}, ("花びら", "桜吹雪"), speed=3, size=.06, dull=3200, touch=60, grain_ms=2.2),
    "火の粉": _p("fire", "小さくはぜる火の粒", dict(weight=0, edge=.1, shine=.1, tail=.15), {}, ("残り火", "熾火"), width=.2, fierce=.3, ignite=0, crackle=3),
    "衣ずれ": _p("rustle", "布が大きく振れて戻る", dict(weight=.1, edge=.05, shine=0, tail=0), dict(speed=1.25), ("布", "身ごなし", "服")),
    "マントを翻す": _p("rustle", "広い布が空気をはらむ", dict(weight=.35, edge=.1, shine=0, tail=.1, pitch=60), dict(speed=1.35), ("マント", "翻す", "ばさっ"), area=3.2, speed=5.5, bend=9, seconds=1.),
    "羽ばたき": _p("rustle", "羽の重なりが開いて閉じる", dict(weight=.4, edge=.05, shine=0, tail=.1, pitch=58), dict(speed=1.3), ("翼", "羽"), fabric="羽", area=4., speed=6., bend=8, seconds=.9),
    "森の風": _p("wind", "広葉樹の葉ずれが、突風で寄せては引く", dict(weight=0, edge=0, shine=0, tail=0), {}, ("葉ずれ", "木々", "森"),),
    "松風": _p("wind", "針葉を過ぎる風の鳴り", dict(weight=0, edge=0, shine=0, tail=0), {}, ("松", "針葉樹"), leaf="針葉", wind=4, height=12),
    "草原の風": _p("wind", "草の上を渡る風", dict(weight=0, edge=0, shine=0, tail=0), {}, ("草", "野原"), leaf="草", wind=3.5, count=40, near=2, height=.6),
    "そよ風": _p("wind", "草木の無い所の風", dict(weight=0, edge=0, shine=0, tail=0), {}, ("風の音",), wind=4, count=0),
    "結晶の響き": _p("rub", "結晶の器をなでて、鳴り続ける", dict(weight=.1, edge=0, shine=.4, tail=.9, tail_seconds=2.), {}, ("魔法陣", "グラスハープ", "共鳴"), press=1.6, voices=3, seconds=4),
    "扉がきしむ": _p("rub", "重い木の扉。くっついてはすべる", dict(weight=.1, edge=.1, shine=0, tail=.4), {}, ("きしみ", "ギギ", "軋む"), material="木", body="板", pitch=145, mass=2.5, thick=.03, speed=.014, press=160, rough=.4, damp=70),
    "刃をこする": _p("rub", "刃どうしが押し合って鳴く", dict(weight=.1, edge=.2, shine=.6, tail=.5), {}, ("つばぜり合い", "金属の鳴き"), material="鋼", body="棒", pitch=640, mass=.6, thick=.005, speed=.25, press=14, rough=.5, damp=6, seconds=1.6),
    "水しぶき": _p("splash", "水面に落ちる", dict(weight=.4, edge=.3, shine=.2, tail=.4), {}, ("水", "着水")),
    "水の一撃": _p("splash", "大量の水がぶつかる", dict(charge=.35, weight=.9, edge=.35, shine=.3, tail=.6, pitch=44, weight_seconds=.8), {}, ("水の技", "波"), litres=160, speed=8, seconds=2.2),
    "光の溜め": _p("swarm", "光が集まって高まる", dict(weight=0, edge=0, shine=0, tail=.6, tail_seconds=1.4), dict(grains=1.6), ("溜め", "詠唱", "チャージ")),
    "きらめき": _p("swarm", "光の粒が散る", dict(weight=0, edge=.1, shine=.5, tail=.8, tail_seconds=1.6), dict(grains=1.4), ("回復", "取得", "魔法"), gather=.16, seconds=1.4, grains=26, pitch=880, pull=.5, release=.38),
    "光線": _p("swarm", "撃ち出される太い光", dict(charge=.5, weight=.9, edge=.6, shine=.4, tail=.6, pitch=44, weight_seconds=.9), dict(grains=1.3), ("ビーム", "レーザー"), gather=.05, seconds=1.4, grains=30, pitch=150, pull=1.8, release=.45, core=.12, power=3),
}


@dataclass
class Sound:
    x: np.ndarray                    # (標本, 2) 単精度、絶対値は1以下
    mark: float                      # 当たり・山の時刻 秒。映像の合図をここへ合わせる
    info: dict = field(default_factory=dict)


def find(name):
    """名前・別名・種類から選ぶ。近い物が1つに決まらないときは候補を返して止まる"""
    if name in PRESETS:
        return name
    hits = [k for k, p in PRESETS.items() if name in p["tags"] or name == p["kind"]]
    if len(hits) >= 1:
        return hits[0]
    near = [k for k, p in PRESETS.items() if name and (name in k or any(name in t for t in p["tags"]))]
    if len(near) == 1:
        return near[0]
    near = near or difflib.get_close_matches(name, [*PRESETS, *PHYSICS], 4, .3)
    raise ValueError(f"効果音の種類 {name!r} がありません。近い物：{'、'.join(near) or '、'.join(list(PRESETS)[:8])}")


def _num(v, path, lo, hi):
    if type(v) not in (int, float) or not math.isfinite(v) or not lo <= v <= hi:
        raise ValueError(f"{path}: {lo}〜{hi} の数を指定してください（{v!r}）")
    return v


def settle(q):
    """設計を検査し、既定と演出の誇張を入れて、計算へ渡す値にそろえる → (種類, 物理の値, 演出)"""
    if not isinstance(q, dict) or not isinstance(q.get("kind"), str):
        raise ValueError("効果音の設計には kind（種類の名前）が必要です")
    name = find(q["kind"])
    p = PRESETS[name]
    fn, rows = PHYSICS[p["kind"]]
    extra = {"path", "blade"} if p["kind"] == "swing" else {"path"} if p["kind"] == "thunder" else {"track"} if p["kind"] == "rustle" else set()
    allowed = {"kind", "seed", "style", "look", "gain", *rows, *extra}
    for k in q:
        if k not in allowed:
            raise ValueError(f"{name}.{k}: 使えない項目です。使えるのは {'、'.join(sorted(allowed-{'kind'}))}")
    how = _num(q.get("style", .5), "style", 0, 1)
    seed = q.get("seed", 1)
    if type(seed) is not int or seed < 0:
        raise ValueError("seed は0以上の整数です")
    v = dict(seed=seed)
    for k, row in rows.items():
        if row is None:                                             # 打ち合う物
            if isinstance(q.get(k), dict) and ("model" in q[k] or "form" in q[k]):       # 3Dモデルの形から解く
                v[k] = dict(q[k]) if "form" in q[k] else form.settle(dict(q[k]), f"{name}.{k}")
                if "form" not in v[k]:
                    v[k] = dict(form=form.load(v[k]), at=v[k]["at"])
                continue
            part = {**deepcopy(p["values"][k]), **(q.get(k) or {})}
            for n, lo, hi in (("length", .03, 8), ("width", .003, 3), ("thick", .0005, .5), ("at", 0, 1)):
                _num(part.get(n), f"{k}.{n}", lo, hi)
            if set(part) != {"material", "length", "width", "thick", "at"} or part["material"] not in MATERIALS:
                raise ValueError(f"{k}: material は {'、'.join(MATERIALS)}。ほかは length・width・thick・at")
            v[k] = part
        elif len(row) == 1:
            v[k] = q.get(k, p["values"].get(k, row[0]))
            if k == "shoe":                                         # 名前か、測った寸法
                v[k] = shoe.settle(v[k])
                continue
            allow = tuple(lasting.RUBBED if k == "material" else lasting.BODIES) if p["kind"] == "rub" else CHOICES.get(k, tuple(MATERIALS))
            if not isinstance(v[k], str) or v[k] not in allow and ground.ALIAS.get(v[k]) not in allow:
                raise ValueError(f"{k}: {'、'.join(allow)} から選んでください")
        else:
            x = p["values"].get(k, row[0])
            if k in p["exaggerate"]:
                x *= p["exaggerate"][k]**how
            x = _num(q[k], k, *row[1:]) if k in q else min(max(x, row[1]), row[2])
            v[k] = int(round(x)) if k in WHOLE else float(x)
    if "blade" in extra and q.get("blade") is not None:                 # 武器の3Dモデルか、測った断面
        b = q["blade"]
        if not isinstance(b, dict) or not ("model" in b or "at" in b and "wide" in b):
            raise ValueError(f"{name}.blade: {{\"model\": 3Dモデル}} の形で書いてください")
        if "model" in b:
            b = form.settle(dict(b), f"{name}.blade")
            b = form.profile(form.pick(b, bare=True), kg=b.get("kg"))
            if "length" not in q:
                v["length"] = float(min(max(b["length"], .1), 4))
        if "thick" in q:
            raise ValueError(f"{name}: blade を書いたときの厚みは、形から測ります。thick は書けません")
        v["blade"], v["swell"] = b, p["exaggerate"].get("thick", 1.)**how
    if extra and q.get("path") is not None:
        v["path"] = q["path"]
    if extra and q.get("track") is not None:
        v["track"] = q["track"]
    look = {**LOOK, **{k: d for k, (d, _, _) in MORE.items()}, **p["look"]}
    mine = q.get("look") or {}
    if not isinstance(mine, dict) or set(mine)-set(look):
        raise ValueError(f"look: 使えるのは {'、'.join(look)}")
    for k, x in mine.items():
        look[k] = _num(x, "look."+k, *(MORE[k][1:] if k in MORE else (0, 2)))
    look["amount"] = how
    return name, fn, v, look


def loudness(db, how=0.):
    """音の大きさの差は実物だと100 dBを超えるので、作品の中で聞こえる幅へ縮める。120 dB でほぼ最大。
    演出を強めるほど差をさらに縮め、小さな音も前へ出す"""
    real = min(-1., max(-22., -3+.34*(db-120)))
    real += .35*min(0., db-64)                                         # 雪や霧のような静かな物は、さらに下げる
    return 10**((real+max(0., -4.5-real)*.6*how)/20)


def make(q):
    """設計 → Sound。同じ設計なら毎回まったく同じ音"""
    start = time.perf_counter()
    name, fn, v, look = settle(q)
    got = fn(v)
    x = got["x"]
    if not np.isfinite(x).all():
        raise ValueError(f"{name}: 計算が発散しました。値を見直してください")
    db = spl(x)
    if v.get("loop"):                                               # つないで使う輪。演出の層も、終わりの始末もしない
        look.update(charge=0, weight=0, edge=0, shine=0, tail=0)
    # 計算した長さの終わりでまだ鳴っている音は、最後の4割でなだらかに閉じる
    m = int(len(x)*.4)
    e = np.abs(x[-max(64, len(x)//50):]).max()
    if m > 64 and e > 1e-3*np.abs(x).max() and not v.get("loop"):
        x[-m:] *= (.5+.5*np.cos(np.pi*np.arange(m)/m))[:, None]
    top = loudness(db, look["amount"])
    y, mark = style.dress(got, v, look)
    # 前後の直流を取り、無音まで減った終わりを切る
    y = style.sosfilt(style.butter(1, 22, "high", fs=SR, output="sos"), y, axis=0)
    e = np.abs(y).max(1)
    last = np.flatnonzero(e > 3e-4*e.max())
    y = y[:min(len(y), (last[-1] if len(last) else 0)+480)]
    m = min(480, len(y))
    y[-m:] *= np.linspace(1, 0, m)[:, None]
    g = _num(q.get("gain", 1.), "gain", 0, 4)
    y = y/max(1e-12, np.abs(y).max())*min(1., top*g)
    info = {k: val for k, val in got.items() if k not in ("x", "mark", "bodies")}
    info.update(name=name, kind=PRESETS[name]["kind"], style=look["amount"], seconds=round(len(y)/SR, 3), mark=round(float(mark), 4),
                spl=round(db, 1), peak=round(float(np.abs(y).max()), 3), make_seconds=round(time.perf_counter()-start, 3))
    return Sound(y.astype(np.float32), float(mark), info)


def endless(q, seconds=None, cross=.7):
    """鳴り続ける音の1枚。step 秒ごとに重ねて並べると、つなぎ目なく続く → (Sound, step)。
    出だしと終わりは、足すと大きさが変わらない形（2乗の和が1）で薄くしてある"""
    seconds = seconds or (5. if PRESETS[find(q["kind"])]["kind"] == "rub" else 8.)
    s = make(dict(q, seconds=seconds, loop=1))
    n, k = len(s.x), int(cross*SR)
    u = .5*np.pi*np.arange(k)/k
    # 音程のある音は、波の山がそろう所でつなぐ（ずれていると、つなぎ目で打ち消し合う）
    m = s.x.mean(1).astype(float)
    head, room = m[:k], int(.2*SR)
    tail = m[n-k-room:n]
    fit = np.fft.irfft(np.fft.rfft(tail, 2*len(tail))*np.conj(np.fft.rfft(head, 2*len(tail))))[:room+1]
    power = np.convolve(tail**2, np.ones(k), "valid")[:room+1]
    fit /= np.sqrt(np.maximum(power*(head**2).sum(), 1e-20))
    at = int(np.argmax(fit))
    same = 1+float(np.clip(fit[at], 0, 1))                             # 1：別の音どうし　2：同じ波どうし
    x = s.x[:n-room+at].copy()
    x[:k] *= np.sin(u)[:, None]**same
    x[-k:] *= np.cos(u)[:, None]**same
    return Sound(x.astype(np.float32), 0., s.info), (len(x)-k)/SR


def mix(rows, seconds):
    """[{"t": 当たりの時刻, "sound": 設計か Sound, "gain", "pan"}] → (N, 2)。音の当たり（mark）を t に合わせる"""
    out = np.zeros((int(math.ceil(seconds*SR)), 2))
    for row in rows:
        s = row["sound"] if isinstance(row["sound"], Sound) else make(row["sound"])
        put(out, s.x.astype(float), row["t"]-s.mark, float(np.clip(row.get("pan", 0), -1, 1)), row.get("gain", 1.))
    return out


def limit(x, top=.89):
    """重なって大きくなった所だけを、5ミリ秒先を見て滑らかに下げる。小さい所は変えない"""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    p = np.abs(x).max(1)
    if p.max() <= top:
        return x
    k = SR//200
    g = np.minimum(1, top/np.maximum(maximum_filter1d(p, 2*k+1), 1e-9))
    g = np.minimum(gaussian_filter1d(-maximum_filter1d(-g, 2*k+1), k/2.5), g)
    return x*g[:, None]


def takes(q, count):
    """同じ設計の、少しずつ違う音。くり返し鳴らしても機械的に聞こえない"""
    return [make(dict(q, seed=q.get("seed", 1)+i)) for i in range(count)]
