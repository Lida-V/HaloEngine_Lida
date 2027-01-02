# Copyright (c) 2026 Lida
"""場所（部品の組み合わせ）と、時刻ごとの空・光の組。get() の戻り値は、そのまま spec の world に書ける。"""
import copy
SKIES = {
    "morning": dict(top="#6ea6dc", horizon="#fbe6d2", clouds=.45, stars=0., sun_yaw=-62, sun_pitch=20, sun_color="#ffe3bd", sun_power=3., haze=.50),
    "day": dict(top="#3f86d6", horizon="#d3ebf8", clouds=.55, stars=0., sun_yaw=-38, sun_pitch=46, sun_color="#fff3de", sun_power=3.2, haze=.32),
    "evening": dict(top="#5b5fa8", horizon="#ffb98a", clouds=.55, stars=.12, sun_yaw=-68, sun_pitch=13, sun_color="#ffab6b", sun_power=2.8, haze=.42),
    "night": dict(top="#0b1436", horizon="#24386b", clouds=.30, stars=1., sun_yaw=-40, sun_pitch=48, sun_color="#a9c3ff", sun_power=1.7, haze=.38),
}


def _hill(s):
    return dict(ground=dict(type="grass", color="#7fb255", size=170, hills=7, flat=9, seed=4), items=[
        dict(type="path", at=[-6, -74], to=[5, 74], curve=-1.5, width=1.5), dict(type="cherry", at=[-5.6, 6.2], height=6.8, seed=s + 1), dict(type="cherry", at=[7.4, 11], height=6., seed=s + 2), dict(type="bench", at=[-4.2, 2.4], turn=28),
        dict(type="cherry", count=20, radius=[13, 42], seed=s + 3), dict(type="tree", count=9, radius=[28, 58], seed=s + 4), dict(type="rock", count=9, radius=[7, 34], size=.8, seed=s + 5), dict(type="fence", at=[8.2, 3.2], turn=62, length=9),
        dict(type="flowers", count=2600, radius=[2.2, 26], color="#ffffff", color2="#ffc9dc", seed=s), dict(type="flowers", count=900, radius=[4, 30], color="#8fb8ff", color2="#c9b0ff", height=.22, seed=s + 9), dict(type="grass", count=1500, radius=[3, 26], seed=s), dict(type="petals", count=420, radius=[0, 11], height=6)])


def _shrine(s):
    return dict(ground=dict(type="grass", color="#6f9f56", size=130, hills=9, flat=11, seed=9), items=[
        dict(type="path", at=[0, -74], to=[0, 14.2], width=2.6, kind="stone"), dict(type="stairs", at=[0, 14.4], steps=16, width=3.4, terrace=19, terrace_width=24), dict(type="path", at=[0, 19.9], to=[0, 25.4], width=2.6, kind="stone"),
        dict(type="torii", at=[0, -7], count=2, spacing=16.5, height=4.6), dict(type="lamp", style="toro", at=[-2.6, -3], count=4, spacing=4.6), dict(type="lamp", style="toro", at=[2.6, -3], count=4, spacing=4.6), dict(type="lamp", style="toro", at=[-3.4, 22.5]), dict(type="lamp", style="toro", at=[3.4, 22.5]),
        dict(type="house", style="shrine", at=[0, 31.5], width=6.4, depth=4.6), dict(type="cherry", at=[-8.4, 5], height=6.4, seed=s + 1), dict(type="cherry", at=[8.8, 8.6], height=5.6, seed=s + 2), dict(type="pine", count=34, radius=[14, 52], height=11, seed=s + 3), dict(type="tree", count=12, radius=[12, 44], color="#5f9a4a", seed=s + 4),
        dict(type="rock", count=10, radius=[6, 28], size=.9, seed=s), dict(type="flowers", count=700, radius=[4, 22], color="#8f9cf0", color2="#c7a4ee", height=.34, seed=s), dict(type="grass", count=1400, radius=[4, 26], seed=s, color="#82b45c"), dict(type="petals", count=260, radius=[0, 11])])


def _plaza(s):
    return dict(ground=dict(type="stone", color="#cbc4b4", size=150, hills=5, flat=17, seed=3), items=[
        dict(type="path", at=[0, -80], to=[0, -16.6], width=3.2, kind="stone", color="#c4bcab"), dict(type="pillar", count=12, arrange="ring", radius=[0, 13.4], turn=15, height=4.8, color="#e4dfd2"), dict(type="arch", at=[0, 15.6], width=3., height=5.4, depth=1.1, color="#ddd6c6"), dict(type="arch", at=[0, -15.8], width=3., height=4.8, color="#ddd6c6"),
        dict(type="tower", at=[-17, 25], height=17, turn=30), dict(type="house", at=[20, 19], turn=-52, floors=2, seed=1), dict(type="house", at=[26, 4], turn=-84, color="#e8d9c0", roof="#7a5b8c", seed=2), dict(type="house", at=[-26, 6], turn=78, color="#f2ead9", roof="#4f7a74", seed=3),
        dict(type="lamp", at=[-5.4, -5.4], count=3, spacing=5.4), dict(type="lamp", at=[5.4, -5.4], count=3, spacing=5.4), dict(type="bench", at=[-8.6, 1.4], turn=90), dict(type="bench", at=[8.6, 1.4], turn=-90), dict(type="crystal", at=[0, 7.4], height=2.6, shards=9, seed=s),
        dict(type="tree", count=15, radius=[19, 48], seed=s + 2), dict(type="flowers", count=1200, radius=[16, 30], color="#ffe08a", color2="#ff9f8a", seed=s), dict(type="grass", count=1200, radius=[16, 34], seed=s), dict(type="petals", kind="leaf", count=90, radius=[0, 14], color="#d9a24a")])


def _lake(s):
    return dict(ground=dict(type="grass", color="#6fa35a", size=170, hills=8, flat=8, seed=12), items=[
        dict(type="water", at=[2, 23], size=15, stretch=1.7, lilies=70, stones=60, seed=s + 3, depth=1.8), dict(type="path", at=[-74, -12], to=[74, -14], curve=-7, width=1.6), dict(type="lamp", style="post", at=[-4.6, 1.4], turn=0), dict(type="lamp", style="post", at=[5.2, .8], turn=180), dict(type="bench", at=[1.6, 3.2], turn=180),
        dict(type="tree", at=[-8.8, 3.6], height=7.4, seed=s + 1), dict(type="house", at=[-23, -15], turn=130, seed=4), dict(type="pine", count=30, radius=[13, 62], seed=s + 2, height=10), dict(type="tree", count=16, radius=[11, 52], seed=s + 5), dict(type="rock", count=8, radius=[6, 30], seed=s),
        dict(type="flowers", count=1100, radius=[3, 22], color="#cfe0ff", color2="#b6a4ff", seed=s), dict(type="grass", count=1800, radius=[3, 26], seed=s), dict(type="petals", kind="firefly", count=150, radius=[0, 15], height=3.2)])


def _snow(s):
    return dict(ground=dict(type="snow", size=150, hills=8, flat=9, seed=6), items=[
        dict(type="path", at=[-9, -72], to=[5.4, 11], curve=5, width=1.7, color="#c9cfdb"), dict(type="house", at=[6.2, 17.4], turn=-14, roof="#8a4a45", floors=1, seed=2), dict(type="house", at=[-15, 15], turn=38, roof="#46618a", color="#e8e2d8", seed=5), dict(type="lamp", at=[-1.9, -2.6], count=3, spacing=6.4), dict(type="fence", at=[-5.6, 7.2], turn=8, length=8),
        dict(type="pine", count=46, radius=[10, 58], height=9.5, seed=s + 1), dict(type="rock", count=10, radius=[6, 32], seed=s), dict(type="bench", at=[-3.6, 3.4], turn=20), dict(type="petals", kind="snow", count=1500, radius=[0, 13], height=8)])


def _beach(s):
    return dict(ground=dict(type="sand", size=180, hills=4, flat=9, seed=8), items=[
        dict(type="water", at=[0, 74], size=64, stretch=2.2, wobble=.22, depth=5, color="#3fa9c4", stones=40, seed=s), dict(type="arch", at=[-9, 5.4], turn=34, width=3.2, height=4.6, color="#cdb38c"), dict(type="pillar", at=[-4.6, 8.4], broken=.45, height=5, color="#d8c39c"), dict(type="pillar", at=[6.8, 7.2], broken=.2, height=5, color="#d8c39c", seed=2), dict(type="pillar", at=[10.4, 4.6], broken=.7, height=5, color="#d8c39c", seed=5),
        dict(type="rock", count=20, radius=[7, 46], size=1.5, color="#b99c78", moss=0, seed=s), dict(type="crystal", count=4, radius=[6, 15], height=1.1, color="#8fe3e0", seed=s), dict(type="grass", count=260, radius=[6, 34], color="#b7b06a", height=.4, patch=.9, seed=s)])


PLACES = {"花の丘": _hill, "神社の参道": _shrine, "石造りの広場": _plaza, "湖畔": _lake, "雪の村": _snow, "砂浜の遺跡": _beach}
ALIAS = {
    "flower_hill": "花の丘",
    "shrine": "神社の参道",
    "plaza": "石造りの広場",
    "lakeside": "湖畔",
    "night_lakeside": "夜の湖畔",
    "夜の湖畔": "湖畔",
    "snow_village": "雪の村",
    "beach": "砂浜の遺跡",
    # Simplified Chinese aliases
    "花海之丘": "花の丘",
    "花丘": "花の丘",
    "神社参道": "神社の参道",
    "石造广场": "石造りの広場",
    "石广场": "石造りの広場",
    "湖边": "湖畔",
    "夜晚湖畔": "夜の湖畔",
    "夜湖畔": "夜の湖畔",
    "雪村": "雪の村",
    "雪之村": "雪の村",
    "沙滩遗迹": "砂浜の遺跡",
    "海滩遗迹": "砂浜の遺跡",
}
TIME_ALIASES = {
    "朝": "morning",
    "昼": "day",
    "夕方": "evening",
    "夜": "night",
    # Simplified Chinese aliases
    "早晨": "morning",
    "早上": "morning",
    "上午": "morning",
    "白天": "day",
    "中午": "day",
    "傍晚": "evening",
    "黄昏": "evening",
    "夜晚": "night",
    "晚上": "night",
}


def get(name, time="day", seed=0):
    """場所の一式 {"sky", "ground", "items"}。time は morning / day / evening / night"""
    raw_name = name
    raw_time = time
    if isinstance(time, str):
        time = TIME_ALIASES.get(time.strip(), TIME_ALIASES.get(time.strip().lower(), time))
    k = ALIAS.get(name, name)
    seen = {name}
    while k in ALIAS and k not in PLACES and k not in seen:
        seen.add(k)
        k = ALIAS[k]
    if k not in PLACES:
        raise KeyError(
            f"場所 {raw_name!r} はありません / Unknown place {raw_name!r} / 未找到场景 {raw_name!r}. "
            f"使えるのは {', '.join(PLACES)}（英字名 {', '.join(a for a in ALIAS if a.isascii())}）"
        )
    if time not in SKIES:
        raise KeyError(
            f"時刻 {raw_time!r} はありません / Unknown time {raw_time!r} / 未知时段 {raw_time!r}. "
            f"使えるのは {', '.join(SKIES)}"
        )
    if (raw_name == "夜の湖畔" or ALIAS.get(raw_name) == "夜の湖畔") and time == "day":
        time = "night"
    r = PLACES[k](int(seed))
    if time not in ("night", "evening"): r["items"] = [i for i in r["items"] if i.get("kind") != "firefly"]
    return copy.deepcopy(dict(sky=SKIES[time], **r))
