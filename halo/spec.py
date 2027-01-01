# Copyright (c) 2026 Lida
"""設計値の一覧と確認。ここに無い名前・範囲外の値は、組み立ての前に止める。"""
import json, math, re
from pathlib import Path

N = lambda lo, hi, d, t: ("num", lo, hi, d, t)
C = lambda d, t: ("color", None, None, d, t)
E = lambda opts, d, t: ("enum", opts, None, d, t)
B = lambda d, t: ("bool", None, None, d, t)

FACE = {
    "eye_scale": N(.85, 1.15, 1., "目の大きさ（倍）"), "eye_height": N(.90, 1.08, 1., "目の縦の開き（倍）"),
    "eye_raise": N(-4, 4, 0., "目の高さ mm"), "eye_apart": N(-2.5, 2.5, 0., "目の間隔 片側 mm"), "eye_tilt": N(-8, 8, 0., "つり目(+)・たれ目(-) 度"),
    "brow_raise": N(-4, 4, 0., "眉の高さ mm"), "nose_out": N(-3, 2, 0., "鼻先の前後 mm"), "nose_raise": N(-2.5, 2.5, 0., "鼻の高さ位置 mm"),
    "mouth_width": N(.75, 1.3, 1., "口の幅（倍）"), "mouth_raise": N(-3, 3, 0., "口の高さ mm"),
    "jaw_width": N(-5, 5, 0., "あごの幅 片側 mm"), "cheek_width": N(-4, 4, 0., "頬の幅 片側 mm"), "chin_length": N(-5, 5, 0., "あごの長さ mm"), "chin_out": N(-3, 3, 0., "あご先の前後 mm"),
    "ear_scale": N(.7, 1.15, 1., "耳の大きさ（倍）"),
}
BODY = {
    "height": N(1.2, 2.0, 1.58, "身長 m（髪を除く）"), "bust": N(.5, 1.3, 1., "胸の前への出（倍）"), "legs": N(.8, 1.25, 1., "脚の太さ（倍）"), "arms": N(.8, 1.25, 1., "腕の太さ（倍）"),
    "skin": C("#ffe9de", "肌の色（元の色に掛ける）"),
    **{"at_" + n: ("num", lo, hi, None, f"{t}の高さ（身長に対する割合。書かなければ素体のまま）") for n, lo, hi, t in (("knee", .2, .42, "ひざ"), ("hip", .38, .64, "股の関節"), ("waist", .5, .75, "くびれ"), ("bust", .6, .82, "胸の先"), ("shoulder", .66, .86, "肩の関節"), ("chin", .72, .9, "あご先"))},
    "shoulder_width": N(.7, 1.3, 1., "肩幅（倍）"), "waist_width": N(.7, 1.3, 1., "くびれの幅（倍）"), "hip_width": N(.7, 1.3, 1., "腰の幅（倍）"), "arm_length": N(.7, 1.3, 1., "腕の長さ（倍）"), "hand_scale": N(.7, 1.4, 1., "手の大きさ（倍）"),
}
EYES = {"iris": C(None, "瞳の色（書かなければ素体の色）"), "iris_light": C(None, "瞳の下側の明るい色（書かなければ素体の色）"), "lash": C(None, "まつ毛（書かなければ素体の色）"), "brow": C(None, "眉（書かなければ素体の色）"), "nose_mark": E(["line", "plane", "sides", "stem", "none"], "plane", "正面で鼻を見せる印")}
def W(text): return ("word", None, None, None, text)      # 名前（英数字と _ -）。省ける
HAIR = {
    "style": E(["long", "bob", "twintail", "ponytail", "chart", "none"], "long", "髪型（chart は、絵から読んだ設計図 assets/hair/<chart>.json）"), "chart": W("髪の設計図の名前"), "color": C("#d9cfe8", "根元の色"), "tip": C("#9fb4e6", "毛先の色"),
    "length": N(.05, 1.1, .55, "後ろ髪の長さ m"), "bangs": N(.5, 1.3, 1., "前髪の長さ（倍）"), "side": N(.05, .7, .28, "横髪の長さ m"), "volume": N(.6, 1.6, 1., "ふくらみ（倍）"),
    "wave": N(0, 1, .25, "毛先の波"), "strands": N(12, 60, 34, "後ろ髪の房の数"), "ahoge": B(True, "跳ね毛"), "braid": B(False, "後頭部を回る編み込み"), "seed": N(0, 9999, 3, "ばらつきの種"),
}
OUTFIT = {
    "fabric": E(["auto", "cotton", "linen", "wool", "denim", "satin", "velvet", "knit", "leather", "enamel"], "auto", "主の布（写実の質感。色と形は変わらない）"), "fabric_sub": E(["auto", "cotton", "linen", "wool", "denim", "satin", "velvet", "knit", "leather", "enamel"], "auto", "ブラウスなど副の布（同上）"),
    "type": E(["dress", "gown", "bodysuit", "none"], "dress", "衣装の型（gown は段フリルのドレス。gown_ の付く項目はこの型だけに効く）"), "main": C("#2f3f78", "主の色"), "sub": C("#f4f1ee", "ブラウスの色"), "accent": C("#d6ae5c", "縁・飾りの色"), "ribbon": C("#b8405e", "リボンの色"),
    "skirt_length": N(.15, .85, .34, "スカート丈 m"), "skirt_flare": N(.05, .5, .15, "すその広がり m"), "pleats": N(0, 40, 20, "ひだの数"),
    "sleeve": E(["none", "short", "long"], "long", "袖"), "sleeve_puff": N(0, .06, .022, "袖のふくらみ m"), "socks": E(["none", "knee", "thigh"], "thigh", "靴下"), "sock_color": C("#2a2d44", "靴下の色"),
    "boots": E(["short", "knee"], "short", "靴"), "boot_color": C("#3a2a2e", "靴の色"),
    "gown_main": C("#fbf9ff", "ドレスの布の色"), "gown_sub": C("#d9dcf0", "胴着のわき・襟の色"), "gown_hem": C("#aab6ea", "いちばん下の段の色"), "gown_silver": C("#c9c8d2", "金具の色"), "gown_gem": C("#3f9be8", "宝石の色"), "gown_heel": N(0, .09, .05, "かかとの高さ m"), "gown_seed": N(0, 9999, 3, "ひだのばらつきの種"),
}
WINGS = {"on": B(False, "背中の羽"), "size": N(.4, 1.6, 1., "大きさ（倍）"), "spread": N(.6, 1.5, 1., "風切羽の長さ（倍）"), "color": C("#ffffff", "羽の色"), "tip": C("#c6cdf0", "羽の先の色"), "motion": N(0, 3, 1., "待機の羽ばたきの大きさ（倍）")}
CROWN = {"tiara": B(False, "ティアラと額の鎖"), "flowers": B(False, "左右の花"), "head_wings": B(False, "左右の小さい羽"), "silver": C("#cfced8", "金具の色"), "gem": C("#3f9be8", "宝石の色"), "flower": C("#ffdfe3", "花の色"), "wing": C("#ffffff", "小さい羽の色"), "wing_tip": C("#c6cdf0", "小さい羽の先の色")}
SKY = {"top": C("#4f8fd8", "空の上"), "horizon": C("#d8ecf7", "地平線"), "clouds": N(0, 1, .5, "雲の量"), "stars": N(0, 1, 0., "星"), "sun_yaw": N(-180, 180, -35, "太陽の向き 度（0=正面から照らす）"), "sun_pitch": N(2, 88, 42, "太陽の高さ 度"), "sun_color": C("#fff2dc", "太陽の色"), "sun_power": N(0, 12, 3.2, "太陽の強さ"), "haze": N(0, 1, .35, "遠くの霞")}
GROUND = {"type": E(["grass", "stone", "sand", "snow", "none"], "grass", "地面"), "color": C("#7fae5a", "地面の色"), "size": N(10, 600, 160, "広さ m"), "hills": N(0, 40, 6, "起伏 m"), "flat": N(1, 100, 10, "平らな中心の半径 m"), "seed": N(0, 9999, 1, "種")}
WIND = {"speed": N(0, 20, 0., "風の速さ m/秒"), "yaw": N(-180, 180, 0., "吹いてくる向き 度（0=正面から）"), "gust": N(0, 1, .4, "強さのむら")}
LOOK = {"preset": E(["toon", "real", "clay"], "toon", "見た目"), "outline_mm": N(0, 4, .9, "輪郭線の太さ mm"), "shade_depth": N(0, 1, .55, "影の濃さ"), "shade_soft": N(0, .5, .03, "影の境目のぼかし"), "angle_fix": N(0, 1, 1., "カメラの角度に合わせた形の補正（顔・髪）。1=あり、0=なし（real 時は未指定で 0）"), "face_shadow": N(0, 1, .3, "前髪などが顔に落とす影の濃さ"), "contact": N(0, 1, .6, "物の近くの柔らかい陰"), "bounce": N(0, 1, .5, "近くの面からの照り返し"), "reflect": N(0, 1, 1., "床や水面に、画面に写っている物を映す強さ（写実）"), "aperture": N(0, 22, 0., "絞りのF値。小さいほど、ピントの外がぼける。0 でぼかさない"), "sky": E(["paint", "physical"], "paint", "空の作り方（physical は太陽の高さと霞から大気を計算。top・horizon は明るさだけ使う）"), "bloom": N(0, 1, .25, "光のにじみ"), "saturation": N(.5, 1.6, 1.05, "彩度")}
PHYSICS = {"gravity_scale": N(0, 5, 1., "重力の倍率（既定 1.0）"), "stiffness": N(.05, 5, 1., "戻るばねの強さ倍率（既定 1.0）"), "damping": N(.05, 5, 1., "空気抵抗・減衰の倍率（既定 1.0）"), "wind_scale": N(0, 5, 1., "風の影響の倍率（既定 1.0）")}
LOOK["face_fill"] = N(0, 1, .24, "写実で逆光時に顔へ返す光の強さ（0で切る）")
PHYSICS.update(ipc=B(False, "髪・布と身体の接触をIPCで補正する"),
               ipc_gap_mm=N(0,15,3., "身体との余白 mm。ipc が有効なときだけ使用"))
EDIT_OPS = ("grab", "push", "smooth", "scale", "turn", "follow")
EDIT_KEYS = {
    "grab": {"op", "r", "core", "mirror", "parts", "on", "view", "at", "to", "move", "solver"},
    "push": {"op", "r", "core", "mirror", "parts", "on", "view", "at", "mm"},
    "smooth": {"op", "r", "core", "mirror", "parts", "on", "view", "at", "amount", "times"},
    "scale": {"op", "r", "core", "mirror", "parts", "on", "view", "at", "by"},
    "turn": {"op", "r", "core", "mirror", "parts", "on", "view", "at", "deg", "axis"},
    "follow": {"op", "r", "mirror", "parts", "on", "c", "w", "views", "box", "amount", "most", "size"},
}
PART_JSON_KEYS = {"sheet", "person", "crop", "of", "closeup", "regions"}
PART_REGION_KEYS = {"color", "part"}
BODY_PRESETS = ("standard", "small", "tall")
ITEMS = ["tree", "cherry", "pine", "rock", "pillar", "arch", "crystal", "lamp", "fence", "stairs", "house", "tower", "bench", "torii", "flowers", "grass", "petals", "water", "path", "asset", "place"]
GROUND["profile"]=E(["default","forest","stream","coast","alpine","kibune"],"default","自然環境の地形")
GROUND["fine_trees"]=B(False,"近景と中景の針葉樹を枝単位で作る")
FINISH = {
    "seed": N(0, 999999, 1, "材質の種（整数）"),
    "detail": N(0, 1, 1., "近景の微細な繊維・粒の強さ"),
    "relief": N(0, 2, 1., "法線に反映する凹凸の高さ倍率"),
    "dirt": N(0, 1, 0., "溝にたまる汚れ"),
    "wear": N(0, 1, 0., "摩耗による擦れ、磨き"),
    "wet": N(0, 1, 0., "水分と水膜"),
    "age": N(0, 1, 0., "色あせ、酸化などの経年変化"),
    "cloth_scale": N(.25, 4, 1., "糸の太さの倍率"),
    "leather_scale": N(.25, 4, 1., "革のシボの寸法倍率"),
    "velvet_scale": N(.25, 4, 1., "毛束の寸法倍率"),
    "metal_scale": N(.25, 4, 1., "研磨筋の寸法倍率"),
}
SURFACES = {
    **FINISH,
    "fabric": E(["cloth", "leather", "velvet"], "cloth", "背景の布の種類"),
    "ring_mm": N(.5, 20, 4., "木の年輪の間隔 mm"),
    "grain_axis": E(["x", "y", "z"], "x", "木材の繊維方向（物の座標）"),
    "rock_scale": N(.25, 4, 1., "岩の層・割れの寸法倍率"),
    "bark_scale": N(.25, 4, 1., "樹皮の裂け目の寸法倍率"),
    "soil_scale": N(.25, 4, 1., "土の粒・塊の寸法倍率"),
    "puddles": N(0, 1, 0., "平地の窪みに溜まる水量。terrain、snow、ice 用"),
    "rain": N(0, 1, 0., "雨粒と池・水たまりに落ちる雨の強さ"),
    "fluid": B(False, "局所の浅水と落下する雨粒を個別に計算"),
    "fluid_gpu": B(False, "浅水の流量と水深をDirect3D 11の倍精度計算で更新"),
    "fluid_resident": B(False, "浅水・降雨・足跡の変位・立体砕波をGPUに保持して描画する"),
    "breakers": N(0, 1, 0., "崩れる波頭の強さ。0で無効"),
    "wave_mm": N(0, 300, 0., "初期に左側から入れる波の高さ mm"),
    "fluid_x": N(-600, 600, 0., "浅水を計算する範囲の中心 X m"),
    "fluid_y": N(-600, 600, 0., "浅水を計算する範囲の中心 Y m"),
    "fluid_size": N(2, 32, 8., "浅水を計算する正方形の一辺 m"),
    "fluid_cells": N(32, 192, 96, "浅水の一辺の分割数（整数）"),
    "fluid_depth_mm": N(0, 120, 3., "池の外の初期水深 mm"),
    "splash": N(0, 1, 1., "歩行で水たまりから跳ねるしぶきの強さ"),
    "ice_clarity": N(0, 1, 0., "氷を通して直下の地層が見える量"),
    "ice_ior": N(1, 2, 1.31, "氷の屈折率"),
    "ice_objects": B(True, "透明な氷に埋めた不透明物の色と奥行きを屈折に使う"),
    "ice_span": N(0, 64, 8., "画面外の透過用に注視点の周囲を真上から見る一辺 m。0で画面内のみ"),
    "ice_geometry": B(True, "氷の下で上からも見えない不透明物の面まで追跡"),
    "ground_material": E(["auto", "terrain", "snow", "ice"], "auto", "既存の地面、地層、積雪、氷の選択"),
    "topsoil_mm": N(10, 1500, 110, "地層の表土の厚さ mm"),
    "subsoil_mm": N(10, 3000, 300, "表土と岩盤の間の粘土の厚さ mm"),
    "cover_mm": N(0, 2000, 85, "表土を覆う雪または氷の厚さ mm"),
    "exposure_mm": N(0, 8000, 0, "全面で露出させる層の深さ mm（形は維持）"),
    "footprints": B(False, "人物が踏んだ場所に足跡を描く（terrain・snow・ice）"),
    "deform_footprints": B(False, "足跡に合わせて地面の網目と接地高を変形。footprints も自動で有効"),
    "footprint_gpu": B(False, "地面の再分割と変形した地面への接地をGPUで計算する"),
    "footprint_depth_mm": N(1, 120, 30, "自動で描く足跡の深さ mm"),
    "footprint_life": N(.25, 300, 24, "足跡が消えるまでの秒数（最後の1/3で薄れる）"),
}
CUT_AT = {"x": N(-100, 100, 0, "中心 X m"), "y": N(-100, 100, 0, "中心 Y m")}
CUTS = {
    "pit": {**CUT_AT, "radius": N(.1, 10, 1, "半径 m"), "depth_mm": N(1, 3000, 400, "穴の深さ mm")},
    "footprint": {**CUT_AT, "turn": N(-360, 360, 0, "つま先の向き（+Y からの角度）"),
                  "depth_mm": N(1, 120, 30, "踏み込みの深さ mm")},
}
SHOT = ("name", "seconds", "camera", "motion", "motion_start", "speed", "place", "turn", "expression", "say", "look_at_camera", "look", "caption", "fx", "timing", "transition", "out", "wind", "foreshorten", "wings")
SHOT += ("vfx", "tongue", "stretch", "smear", "hand_life", "touch", "dress")
STILL = SHOT + ("size", "t")
EXPR = {"smile": "笑顔", "joy": "目を閉じた笑い", "angry": "怒り", "sad": "悲しみ", "surprised": "驚き", "shy": "照れ", "blink": "まばたき", "wink_l": "左ウインク", "wink_r": "右ウインク", "a": "あ", "i": "い", "u": "う", "e": "え", "o": "お", "tehe": "てへぺろ", "beh": "べー"}


class SpecError(ValueError): pass


def default_base():
    """素体を書かないときの既定。elyse → elyse_body63 → lida_base の順に存在するものを使う"""
    from .core.base import ROOT
    for name in ("elyse", "elyse_body63"):
        if (ROOT / f"assets/base/{name}/base.json").is_file():
            return name
    return "lida_base"


def _one(path, rule, v):
    kind, a, b, _, text = rule
    if v is None and rule[3] is None: return None
    if kind == "num":
        if isinstance(v, bool) or not isinstance(v, (int, float)): raise SpecError(f"{path}: 数値が必要です（{text}）")
        if not a <= v <= b: raise SpecError(f"{path}: {v} は範囲外です。{a}〜{b}（{text}）")
    elif kind == "color":
        if not (isinstance(v, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", v)): raise SpecError(f"{path}: #RRGGBB で書いてください（{text}）")
    elif kind == "enum":
        if v not in a: raise SpecError(f"{path}: {v!r} は使えません。使えるのは {', '.join(a)}（{text}）")
    elif kind == "word":
        if not (isinstance(v, str) and re.fullmatch(r"[A-Za-z0-9_-]+", v)): raise SpecError(f"{path}: 英数字の名前で書いてください（{text}）")
    elif not isinstance(v, bool): raise SpecError(f"{path}: true か false で書いてください（{text}）")
    return v


def table(path, rules, given):
    if given is None: given = {}
    if not isinstance(given, dict): raise SpecError(f"{path}: オブジェクトが必要です")
    bad = set(given) - set(rules)
    if bad: raise SpecError(f"{path}: 知らない項目 {', '.join(sorted(bad))}。使えるのは {', '.join(rules)}")
    return {k: _one(f"{path}.{k}", r, given.get(k, r[3])) for k, r in rules.items()}


def _number(v):
    try:
        return type(v) in (int, float) and math.isfinite(v)
    except OverflowError:
        return False


def _filename(path, name):
    if (not isinstance(name, str) or not name.strip() or name != name.rstrip(" .")
            or re.search(r'[<>:"/\\|?*\x00-\x1f]', name)
            or re.match(r"(?i)^(?:con|prn|aux|nul|com[1-9¹²³]|lpt[1-9¹²³]|conin\$|conout\$) *(?:\.|$)", name)):
        raise SpecError(f"{path}: ファイル名に使える名前を指定してください（例 key）")
    return name


def _shot_output(path, s, still=False):
    if not isinstance(s, dict): raise SpecError(f"{path}: カットはオブジェクトで書いてください")
    if not still or "seconds" in s:
        if not _number(s.get("seconds")) or not 0 < s["seconds"] <= 120:
            raise SpecError(f"{path}.seconds: 0より大きく120秒以下")
    if still:
        if "t" in s and (not _number(s["t"]) or not 0 <= s["t"] <= 120):
            raise SpecError(f"{path}.t: 0〜120秒")
        size = s.get("size", [1280, 720])
        if not isinstance(size, (list, tuple)) or len(size) != 2 or any(type(v) != int or not 16 <= v <= 8192 for v in size):
            raise SpecError(f"{path}.size: [幅, 高さ] を16〜8192の整数で指定してください")


def _shot(path, s, still=False):
    _shot_output(path, s, still)
    if "vfx" in s:
        from .vfx import cues
        try:
            cues(s["vfx"])
        except ValueError as e:
            raise SpecError(f"{path}.{e}") from e
    opts = STILL if still else SHOT
    bad = set(s) - set(opts)
    if bad: raise SpecError(f"{path}: 知らない項目 {sorted(bad)}。使えるのは {', '.join(opts)}")
    m = s.get("motion")
    if isinstance(m, dict) and "type" not in m: raise SpecError(f'{path}.motion.type がありません。素材を使うときは "motion": "P002" のように名前だけを書いてください')
    if "dress" in s or isinstance(m, dict) and m.get("type") == "dressing":
        from .dressing import scene as dressing
        try: dressing.check(s, path)
        except ValueError as e: raise SpecError(str(e)) from e
    expr = s.get("expression", [])
    if not isinstance(expr, list): raise SpecError(f"{path}.expression: 表情の配列が必要です")
    for i, e in enumerate(expr):
        if not isinstance(e, dict) or set(e) - {"t", "over"} - set(EXPR):
            raise SpecError(f"{path}.expression[{i}]: 使えるのは t, over, {', '.join(EXPR)}")
        for key, value in e.items():
            field = f"{path}.expression[{i}].{key}"
            if key in ("t", "over"):
                if not _number(value) or value < 0:
                    raise SpecError(f"{field}: 0以上の有限の秒数が必要です")
            elif not _number(value) or not 0 <= value <= 1:
                raise SpecError(f"{field}: 表情の強さは0〜1の数値です")
    if "hand_life" in s and (not _number(s["hand_life"]) or not 0 <= s["hand_life"] <= 1):
        raise SpecError(f"{path}.hand_life: 手首と指の自動の動き。0〜1の数値です（0 で足さない）")
    if "touch" in s:
        w = s["touch"]
        if not isinstance(w, list) or not all(isinstance(q, dict) and set(q) == {"hand", "at", "from", "to"} and q["hand"] in ("left", "right") and q["at"] in ("cheek", "waist", "chest", "arm")
                                              and _number(q["from"]) and _number(q["to"]) and q["from"] < q["to"] for q in w) or len({q["hand"] for q in w}) != len(w):
            raise SpecError(f'{path}.touch: 手を置く所の配列です。[{{"hand": "left か right", "at": "cheek（頬）・waist（腰）・chest（胸）・arm（反対の腕）", "from": 秒, "to": 秒}}]。同じ手は1つまで')
    if "tongue" in s:
        from .face import tongue
        try: tongue.check(s["tongue"])
        except ValueError as e: raise SpecError(f"{path}.tongue{e}") from e
    if "stretch" in s:
        from .film import effects
        try:
            effects.validate_stretch(s["stretch"], f"{path}.stretch")
        except ValueError as e:
            raise SpecError(str(e)) from e
    if "smear" in s:
        from .film import effects
        try:
            effects.validate_smear(s["smear"], f"{path}.smear")
        except ValueError as e:
            raise SpecError(str(e)) from e
    if "wind" in s:
        table(f"{path}.wind", WIND, s["wind"])
    if "wings" in s:
        from .deco import scene
        try: scene.check(f"{path}.wings", s["wings"])
        except ValueError as e: raise SpecError(str(e)) from e
    if "camera" in s:
        from .film import camera
        if not isinstance(s["camera"], dict): raise SpecError(f"{path}.camera: オブジェクトが必要です")
        try:
            cam = camera._merge(s["camera"])
            to = cam.get("to")
            if to is not None and not isinstance(to, (dict, list)):
                raise SpecError(f"{path}.camera.to: オブジェクトかその配列が必要です")
            if isinstance(to, dict) and (not _number(to.get("t", 1.)) or to.get("t", 1.) <= 0):
                raise SpecError(f"{path}.camera.to.t: 正の有限の時刻が必要です")
            if isinstance(to, list):
                for i, key in enumerate(to):
                    if not isinstance(key, dict) or not _number(key.get("t", 1.)):
                        raise SpecError(f"{path}.camera.to[{i}]: カメラの指定と有限の時刻が必要です")
            for t, k in camera._keys(cam):
                if not math.isfinite(t): raise ValueError("camera.to.t: 有限の秒数が必要です")
                for key in camera.NUM:
                    if key in k and not _number(k[key]): raise ValueError(f"camera.{key}: 有限の数値が必要です")
                if not 8 <= k["lens"] <= 400: raise ValueError("camera.lens: 8〜400 mm")
                if min(k.get("size", 1), k.get("distance", 1)) <= 0: raise ValueError("camera.size, distance: 0より大きい値")
        except SpecError:
            raise
        except (TypeError, ValueError, AttributeError) as e:
            raise SpecError(f"{path}.camera: {e}") from e


def _vec(path, v, n, lo=None, hi=None):
    """長さ n の有限数値配列を検査（list / tuple / ndarray 対応）"""
    if isinstance(v, (str, bytes, dict)):
        raise SpecError(f"{path}: 長さ {n} の数値配列が必要です")
    try:
        seq = list(v)
    except TypeError as e:
        raise SpecError(f"{path}: 長さ {n} の数値配列が必要です") from e
    if len(seq) != n:
        raise SpecError(f"{path}: 長さ {n} の配列が必要です（実際は {len(seq)}）")
    for j, x in enumerate(seq):
        xv = x.item() if hasattr(x, "item") else x
        if not _number(xv):
            raise SpecError(f"{path}[{j}]: 有限の数値が必要です")
        if (lo is not None and xv < lo) or (hi is not None and xv > hi):
            raise SpecError(f"{path}[{j}]: {xv} は範囲外です。{lo}〜{hi}")
    return seq


def _pts3(path, v):
    """(m, 3) の有限数値点群を検査"""
    if isinstance(v, (str, bytes, dict)):
        raise SpecError(f"{path}: (N, 3) の数値配列が必要です")
    try:
        rows = list(v)
    except TypeError as e:
        raise SpecError(f"{path}: (N, 3) の数値配列が必要です") from e
    if not rows:
        raise SpecError(f"{path}: 1点以上の配列が必要です")
    for j, row in enumerate(rows):
        _vec(f"{path}[{j}]", row, 3)
    return rows


def _str_list(path, v, color=False):
    if not isinstance(v, (list, tuple)) or not v:
        raise SpecError(f"{path}: 1件以上の文字列配列が必要です")
    for j, item in enumerate(v):
        if color:
            if not (isinstance(item, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", item)):
                raise SpecError(f"{path}[{j}]: #RRGGBB で書いてください")
        elif not (isinstance(item, str) and item.strip()):
            raise SpecError(f"{path}[{j}]: 空でない文字列が必要です")


def _body_dim_rules():
    """halo.body.shape.Dims から許容キーと範囲を組み立てる"""
    from dataclasses import fields
    from .body.shape import Dims
    specific = {
        "height": (0.5, 3.0), "heads": (2.0, 12.0), "legs": (0.2, 0.8),
        "bust": (0.0, 2.0), "muscle": (0.0, 1.5), "eye_y": (-0.5, 0.5),
    }
    return {f.name: specific.get(f.name, (0.1, 4.0)) for f in fields(Dims)}


def validate_edits(ops, *, allow_cli=False):
    """edits.json（または edit --do の操作一覧）を実行前に検証する。"""
    if not isinstance(ops, (list, tuple)):
        raise SpecError("edits: 操作オブジェクトの配列が必要です")
    for i, q in enumerate(ops):
        p = f"edits[{i}]"
        if not isinstance(q, dict):
            raise SpecError(f"{p}: オブジェクトが必要です")
        op = q.get("op")
        if op not in EDIT_OPS:
            raise SpecError(f"{p}.op: {op!r} は使えません。使えるのは {', '.join(EDIT_OPS)}")
        allowed = EDIT_KEYS[op] if allow_cli else EDIT_KEYS[op] - {"view", "to", "views"}
        bad = set(q) - allowed
        if bad:
            raise SpecError(f"{p}: 知らない項目 {', '.join(sorted(bad))}。{op} で使えるのは {', '.join(sorted(allowed))}")
        if not allow_cli and "r" not in q:
            raise SpecError(f"{p}.r: 保存する操作には半径（mm）が必要です")
        if "r" in q:
            r = q["r"].item() if hasattr(q["r"], "item") else q["r"]
            if not _number(r) or not 0 < r <= 1000:
                raise SpecError(f"{p}.r: 0より大きく1000以下の数値（mm）が必要です")
        else:
            r = 45.0 if op == "follow" else 30.0
        if "core" in q:
            c = q["core"].item() if hasattr(q["core"], "item") else q["core"]
            if not _number(c) or not 0 <= c < r:
                raise SpecError(f"{p}.core: 0以上かつ r({r}) 未満の数値（mm）が必要です")
        if "mirror" in q and not isinstance(q["mirror"], bool):
            raise SpecError(f"{p}.mirror: true か false で書いてください")
        if "parts" in q and q["parts"] is not None:
            _str_list(f"{p}.parts", q["parts"])
        if "view" in q and q["view"] is not None:
            vw = q["view"]
            if not isinstance(vw, (list, tuple)) or len(vw) != 2 or not isinstance(vw[0], str) or not vw[0].strip() or type(vw[1]) is not int or vw[1] < 0:
                raise SpecError(f"{p}.view: [シート名, コマ番号(0以上の整数)] で指定してください")
        if op == "follow":
            has_cw = "c" in q or "w" in q
            has_views = "views" in q
            if allow_cli and (has_cw or "on" in q or not has_views):
                raise SpecError(f'{p}.views: edit --do の follow は画面を指定してください。指定例 {{"op":"follow","views":{{"body8":[0]}}}}')
            if has_cw:
                if "c" not in q or "w" not in q:
                    raise SpecError(f"{p}: follow には c と w の両方が必要です")
                cs, ws = _pts3(f"{p}.c", q["c"]), _pts3(f"{p}.w", q["w"])
                if len(cs) != len(ws):
                    raise SpecError(f"{p}: c ({len(cs)}) と w ({len(ws)}) の点数が一致しません")
            elif allow_cli and has_views:
                vw = q["views"]
                if not isinstance(vw, dict) or not vw:
                    raise SpecError(f"{p}.views: {{シート名: [コマ番号, ...]}} のオブジェクトが必要です")
                for sh, idx_list in vw.items():
                    if not isinstance(sh, str) or not sh.strip() or not isinstance(idx_list, (list, tuple)) or not idx_list or any(type(x) is not int or x < 0 for x in idx_list):
                        raise SpecError(f"{p}.views.{sh}: 0以上の整数の配列が必要です")
            else:
                raise SpecError(f"{p}: follow には {'c と w または views' if allow_cli else 'c と w'} が必要です")
            if "box" in q:
                bx = _vec(f"{p}.box", q["box"], 4, 0.0, 1.0)
                if bx[2] <= 0 or bx[3] <= 0:
                    raise SpecError(f"{p}.box: 幅と高さは0より大きい値が必要です")
            if "amount" in q and (not _number(q["amount"]) or not 0 < q["amount"] <= 5):
                raise SpecError(f"{p}.amount: 0より大きく5以下の数値が必要です")
            if "most" in q and (not _number(q["most"]) or not 0 < q["most"] <= 500):
                raise SpecError(f"{p}.most: 0より大きく500以下の数値（mm）が必要です")
            if "size" in q and (type(q["size"]) is not int or not 64 <= q["size"] <= 4096):
                raise SpecError(f"{p}.size: 64〜4096の整数が必要です")
            continue
        if "at" not in q:
            raise SpecError(f"{p}.at: 位置が必要です")
        if q.get("view") is not None:
            _vec(f"{p}.at", q["at"], 2, 0.0, 1.0)
        else:
            _vec(f"{p}.at", q["at"], 3)
        if op == "grab":
            if "solver" in q:
                if q["solver"] != "arap":
                    raise SpecError(f"{p}.solver: arap を指定するか省略してください")
                auto_pick = allow_cli and q.get("view") is not None and not q.get("parts")
                if not auto_pick and len(q.get("parts") or ()) != 1:
                    raise SpecError(f"{p}.parts: arap は部品名を1つ、完全な名前で指定してください")
            if "move" in q:
                _vec(f"{p}.move", q["move"], 3, -2000.0, 2000.0)
            elif allow_cli and "to" in q and q.get("view") is not None:
                _vec(f"{p}.to", q["to"], 2, 0.0, 1.0)
            else:
                raise SpecError(f"{p}: grab には {'move（[dx,dy,dz] mm）または view と to（[u,v]）' if allow_cli else 'move（[dx,dy,dz] mm）'} が必要です")
        elif op == "push":
            if "mm" not in q or not _number(q["mm"]) or not -200 <= q["mm"] <= 200:
                raise SpecError(f"{p}.mm: -200〜200 の有限数値が必要です")
        elif op == "smooth":
            if "amount" in q and (not _number(q["amount"]) or not 0 <= q["amount"] <= 1):
                raise SpecError(f"{p}.amount: 0〜1 の有限数値が必要です")
            if "times" in q and (type(q["times"]) is not int or not 1 <= q["times"] <= 200):
                raise SpecError(f"{p}.times: 1〜200 の整数が必要です")
        elif op == "scale":
            if "by" not in q:
                raise SpecError(f"{p}.by: [sx, sy, sz] の倍率が必要です")
            _vec(f"{p}.by", q["by"], 3, 0.01, 100.0)
        elif op == "turn":
            if "deg" not in q or not _number(q["deg"]) or not -360 <= q["deg"] <= 360:
                raise SpecError(f"{p}.deg: -360〜360 の角度（度）が必要です")
            if q.get("axis") not in ("x", "y", "z"):
                raise SpecError(f"{p}.axis: 'x'・'y'・'z' のいずれかが必要です")
    return ops


def validate_body_json(d):
    """body.json のキー・型・範囲を実行前に検証する。"""
    if not isinstance(d, dict):
        raise SpecError("body.json: オブジェクトが必要です")
    if "name" not in d:
        raise SpecError("body.json.name: 素体名が必要です")
    _filename("body.json.name", d["name"])
    if "preset" in d and d["preset"] not in BODY_PRESETS:
        raise SpecError(f"body.json.preset: {d['preset']!r} は使えません。使えるのは {', '.join(BODY_PRESETS)}")
    rules = _body_dim_rules()
    extra = set(d) - {"name", "preset"} - set(rules)
    if extra:
        raise SpecError(f"body.json: 知らない寸法 {', '.join(sorted(extra))}。使えるのは {', '.join(sorted(rules))}")
    for k, v in d.items():
        if k in ("name", "preset"): continue
        lo, hi = rules[k]
        if not _number(v):
            raise SpecError(f"body.json.{k}: 有限の数値が必要です")
        if not lo <= v <= hi:
            raise SpecError(f"body.json.{k}: {v} は範囲外です。{lo}〜{hi}")
    return d


def validate_parts_json(d):
    """parts.json のキー・型・範囲を実行前に検証する。"""
    if not isinstance(d, dict) or not d:
        raise SpecError("parts.json: 1件以上のパーツ定義を持つオブジェクトが必要です")
    sections = {"face": FACE, "body": BODY, "eyes": EYES, "hair": HAIR, "outfit": OUTFIT, "wings": WINGS, "crown": CROWN}
    for name, q in d.items():
        p = f"parts.json.{name}"
        _filename(p, name)
        if not isinstance(q, dict):
            raise SpecError(f"{p}: オブジェクトが必要です")
        bad = set(q) - PART_JSON_KEYS
        if bad:
            raise SpecError(f"{p}: 知らない項目 {', '.join(sorted(bad))}。使えるのは {', '.join(sorted(PART_JSON_KEYS))}")
        if not isinstance(q.get("sheet"), str) or not q["sheet"].strip():
            raise SpecError(f"{p}.sheet: シート画像の相対パス（文字列）が必要です")
        if "person" in q and q["person"] is not None:
            ps = q["person"]
            if not isinstance(ps, dict):
                raise SpecError(f"{p}.person: オブジェクトが必要です")
            bad_p = set(ps) - {"base", "surfaces"} - set(sections)
            if bad_p:
                raise SpecError(f"{p}.person: 知らない項目 {', '.join(sorted(bad_p))}。使えるのは base, surfaces, {', '.join(sections)}")
            if "surfaces" in ps:
                _surfaces(f"{p}.person.surfaces", FINISH, ps["surfaces"])
            if "base" in ps and (not isinstance(ps["base"], str) or not ps["base"].strip()):
                raise SpecError(f"{p}.person.base: 空でない文字列が必要です")
            for sk, rules in sections.items():
                if sk not in ps or ps[sk] is None: continue
                sv = ps[sk]
                if not isinstance(sv, dict):
                    raise SpecError(f"{p}.person.{sk}: オブジェクトが必要です")
                bad_s = set(sv) - set(rules)
                if bad_s:
                    raise SpecError(f"{p}.person.{sk}: 知らない項目 {', '.join(sorted(bad_s))}。使えるのは {', '.join(rules)}")
                for rk, rv in sv.items():
                    _one(f"{p}.person.{sk}.{rk}", rules[rk], rv)
        if "crop" in q and q["crop"] is not None:
            c = _vec(f"{p}.crop", q["crop"], 4, 0.0, 1.0)
            if not (c[0] < c[2] and c[1] < c[3]):
                raise SpecError(f"{p}.crop: [x0, y0, x1, y1] で x0 < x1 かつ y0 < y1 が必要です")
        if "of" in q and q["of"] is not None:
            _str_list(f"{p}.of", q["of"])
        if "closeup" in q and q["closeup"] is not None:
            _str_list(f"{p}.closeup", q["closeup"], color=True)
        if "regions" in q and q["regions"] is not None:
            regs = q["regions"]
            if not isinstance(regs, dict):
                raise SpecError(f"{p}.regions: オブジェクトが必要です")
            for rname, rdef in regs.items():
                rp = f"{p}.regions.{rname}"
                if not isinstance(rdef, dict):
                    raise SpecError(f"{rp}: オブジェクトが必要です")
                bad_r = set(rdef) - PART_REGION_KEYS
                if bad_r:
                    raise SpecError(f"{rp}: 知らない項目 {', '.join(sorted(bad_r))}。使えるのは color, part")
                if "color" not in rdef:
                    raise SpecError(f"{rp}.color: #RRGGBB の配列が必要です")
                _str_list(f"{rp}.color", rdef["color"], color=True)
                if "part" not in rdef:
                    raise SpecError(f"{rp}.part: 部品名の配列が必要です")
                _str_list(f"{rp}.part", rdef["part"])
    return d


def validate_likeness_json(rows):
    """顔照合は全カットの検査後にまとめて開始する。face は画素座標。"""
    if not isinstance(rows, list) or not rows:
        raise SpecError("likeness.json: 1件以上の照合設定を配列で指定してください")
    names = set()
    for i, row in enumerate(rows):
        p = f"likeness.json[{i}]"
        if not isinstance(row, dict):
            raise SpecError(f"{p}: オブジェクトが必要です")
        bad = set(row) - {"name", "image", "face", "yaw", "pitch"}
        if bad:
            raise SpecError(f"{p}: 知らない項目 {', '.join(sorted(bad))}。使えるのは name, image, face, yaw, pitch")
        name = _filename(p + ".name", row.get("name"))
        if name.casefold() in names:
            raise SpecError(f"{p}.name: 出力名 {name!r} が重複しています。異なる名前にしてください")
        names.add(name.casefold())
        if not isinstance(row.get("image"), str) or not row["image"].strip():
            raise SpecError(f"{p}.image: 画像のパスを文字列で指定してください")
        x0, y0, x1, y1 = _vec(p + ".face", row.get("face"), 4)
        if x0 >= x1 or y0 >= y1:
            raise SpecError(f"{p}.face: [左, 上, 右, 下] の順で幅と高さを正にしてください")
        for k in ("yaw", "pitch"):
            if k in row:
                lo, hi = _vec(p + "." + k, row[k], 2)
                if lo > hi or hi - lo > 360 or hi + 1 == hi:
                    raise SpecError(f"{p}.{k}: [最小角, 最大角] の順で1回転以内の探索範囲を指定してください")
    return rows


def validate_lighting(d):
    from .lighting import validate
    return validate(d)


_DESIGNS = {
    "lighting": (validate_lighting, '{"version":1,"lights":[{"id":"sun","type":"directional","yaw":45}]}'),
    "body": (validate_body_json, '{"name":"sample","height":1.6}'),
    "edits": (validate_edits, '[{"op":"grab","at":[0,0,1],"r":25,"move":[5,0,0]}]'),
    "parts": (validate_parts_json, '{"head":{"sheet":"design/head.png"}}'),
    "likeness": (validate_likeness_json, '[{"name":"正面","image":"design/front.png","face":[10,20,80,90],"yaw":[-20,20]}]'),
}


def _unique_fields(pairs):
    result = {}
    for k, value in pairs:
        if k in result:
            raise SpecError(f"項目 {k!r} が重複しています。値を1つにしてください")
        result[k] = value
    return result


def read_design(folder, kind):
    """使うファイルだけを読み、検査した値そのものを組み立てに渡す。"""
    validate, example = _DESIGNS[kind]
    path = Path(folder) / (kind + ".json")
    try:
        value = json.loads(path.read_text("utf-8-sig"), object_pairs_hook=_unique_fields)
        return validate(value)
    except json.JSONDecodeError as e:
        reason = f"{e.lineno}行{e.colno}列でJSONの形式が不正です（{e.msg}）"
    except (OSError, ValueError) as e:
        reason = str(e)
    if not reason.startswith(path.name):
        reason = f"{path.name}: {reason}"
    raise SpecError(f"{reason}。指定例 {example}")


def read_part(folder, name):
    parts = read_design(folder, "parts")
    if name not in parts:
        raise SpecError(f"parts.json: {name!r} は未定義です。使えるのは {', '.join(parts)}")
    return parts[name]


def _surfaces(path, rules, value):
    if not isinstance(value, dict): raise SpecError(f"{path}: オブジェクトが必要です")
    value = dict(value)
    cuts = value.pop("cuts", []) if rules is SURFACES else []
    cfg = table(path, rules, value)
    if rules is SURFACES:
        if cfg["fluid_resident"] and not cfg["fluid_gpu"]:
            raise SpecError(f"{path}.fluid_resident: fluid_gpu=true が必要です")
        if (cfg["fluid_gpu"] or cfg["breakers"] or cfg["wave_mm"]) and not cfg["fluid"]:
            raise SpecError(f"{path}: fluid_gpu, breakers, wave_mm の使用には fluid=true が必要です")
        if type(cfg["fluid_cells"]) is not int:
            raise SpecError(f"{path}.fluid_cells: 整数が必要です")
        if cfg["deform_footprints"]:
            if not value.get("footprints", True):
                raise SpecError(f"{path}.deform_footprints: footprints=false と併用できません")
            cfg["footprints"] = True
        if cfg["puddles"] and cfg["ground_material"] == "auto":
            raise SpecError(f"{path}.puddles: ground_material に terrain, snow, ice を指定してください")
        if cfg["ice_clarity"] and cfg["ground_material"] != "ice":
            raise SpecError(f"{path}.ice_clarity: ground_material に ice を指定してください")
    if type(cfg["seed"]) is not int: raise SpecError(f"{path}.seed: 整数が必要です")
    if not isinstance(cuts, list) or len(cuts) > 64:
        raise SpecError(f"{path}.cuts: 64件以内の配列にしてください")
    if cuts and cfg["ground_material"] == "auto":
        raise SpecError(f"{path}.cuts: ground_material で terrain, snow, ice のいずれかを指定してください")
    if cfg.get("footprints") and cfg["ground_material"] == "auto":
        raise SpecError(f"{path}.footprints: ground_material で terrain, snow, ice のいずれかを指定してください")
    for i, cut in enumerate(cuts):
        at = f"{path}.cuts[{i}]"
        if not isinstance(cut, dict) or cut.get("type") not in tuple(CUTS):
            raise SpecError(f"{at}.type: pit または footprint を指定してください")
        fields = dict(cut)
        kind = fields.pop("type")
        cfg.setdefault("cuts", []).append(dict(type=kind, **table(at, CUTS[kind], fields)))
    return cfg


def borrow(d):
    """character.from（人物を別の作品から呼ぶ）を、呼び先の設計値へ置き換える → (設計値, 呼び先のフォルダか None)

    呼び先の form.json・models/・hair.json・deco.json・edits.json も一緒に使う。場面・小物・カットは、呼ぶ側の作品の物。
    見た目のうち輪郭線の太さと影の濃さは人物に合わせて決めた値なので、呼ぶ側に書いていなければ呼び先の値を使う。"""
    c = d.get("character")
    from .identity import LIDA, require_lida, retired_sample
    if isinstance(c, dict) and "from" not in c:
        # 配布時に既定の素体が変わる見本も、置き換えるのは廃止した組み合わせだけ。
        design = c if "base" in c else dict(c, base=default_base())
        if retired_sample(design):
            c = {"from":"lida"}
    if not isinstance(c, dict) or "from" not in c: return d, None
    who = c["from"]
    if not isinstance(who, str) or not who.strip(): raise SpecError("character.from: 作品の名前（projects の中のフォルダ名）か、フォルダの絶対パスを書いてください")
    if set(c) != {"from"}: raise SpecError(f"character.from は、ほかの項目 {sorted(set(c) - {'from'})} と一緒に書けません。人物を変えるときは、呼び先の作品を直してください")
    p = Path(who)
    if not p.is_absolute():
        if p.name != who or who in (".", ".."): raise SpecError(f"character.from: {who!r} は使えません。projects の中のフォルダ名か、絶対パスを書いてください")
        from .core import projects as _projects
        p = _projects.find_named_project(who, root=Path(__file__).resolve().parents[1])
    if not (p / "project.json").is_file(): raise SpecError(f"character.from: {who!r} の作品（{p / 'project.json'}）がありません")
    q = json.loads((p / "project.json").read_text("utf-8-sig"))
    if not isinstance(q.get("character"), dict): raise SpecError(f"character.from: {who!r} に人物がいません")
    if "from" in q["character"]: raise SpecError(f"character.from: {who!r} も別の作品の人物を呼んでいます。元の作品を直接書いてください")
    if p.resolve() == LIDA.resolve():
        require_lida(p/"project.json")
    elif retired_sample(q["character"]):
        return borrow(dict(d, character={"from":"lida"}))
    look = {k: v for k, v in (q.get("look") or {}).items() if k in ("outline_mm", "shade_depth")} if isinstance(d.get("look"), (dict, type(None))) else {}
    return dict(d, character=q["character"], look=look | (d.get("look") or {})) if look else dict(d, character=q["character"]), p.resolve()


def _check_top(d):
    if not isinstance(d, dict): raise SpecError("project.json はオブジェクトで書いてください")
    top = {"halo", "name", "character", "world", "look", "physics", "movie", "stills", "game", "vfx"}
    if set(d) - top: raise SpecError(f"知らない項目 {sorted(set(d) - top)}。使えるのは {sorted(top)}")


def _character(c, fallback):
    if not isinstance(c, dict): raise SpecError("character: オブジェクトが必要です")
    fields = {"face": FACE, "body": BODY, "eyes": EYES, "hair": HAIR, "outfit": OUTFIT,
              "wings": WINGS, "crown": CROWN}
    if set(c) - fields.keys() - {"base", "surfaces"}:
        raise SpecError("character に知らない項目があります。使えるのは base, face, body, eyes, hair, outfit, wings, crown, surfaces")
    result = dict(base=c.get("base", fallback))
    for name, rules in fields.items():
        result[name] = table(f"character.{name}", rules, c.get(name))
    if "surfaces" in c:
        result["surfaces"] = _surfaces("character.surfaces", FINISH, c["surfaces"])
    return result


def _physics(given):
    result = table("physics", PHYSICS, given)
    # 従来の設計とキャッシュのキーを変えない。
    if not result["ipc"]:
        if "ipc_gap_mm" in (given or {}):
            raise SpecError("physics.ipc_gap_mm を使う場合は physics.ipc を true にしてください")
        del result["ipc"], result["ipc_gap_mm"]
    return result


def _world(w, *, check_only=False):
    """配布前も地形・空・風・部品・地表の整合を検査する。描画・計算用の部品は起動時だけ読む。"""
    if w is None: w = {}
    if not isinstance(w, dict): raise SpecError("world: オブジェクトが必要です")
    if not isinstance(w.get("items", []), list): raise SpecError("world.items: 部品の配列が必要です")
    if set(w) - {"sky", "ground", "items", "wind", "surfaces", "instancing", "river", "brushes", "studio"}: raise SpecError("world に知らない項目があります。使えるのは sky, ground, items, wind, surfaces, instancing, river, brushes, studio")
    items = []
    for i, it in enumerate(w.get("items", [])):
        if not isinstance(it, dict): raise SpecError(f"world.items[{i}]: オブジェクトが必要です")
        if it.get("type") not in ITEMS: raise SpecError(f"world.items[{i}].type: {it.get('type')!r} は使えません。使えるのは {', '.join(ITEMS)}")
        items.append(it)
    sky_input = w.get("sky")
    volume = isinstance(sky_input, dict) and "volume" in sky_input
    if volume:
        sky_input = sky_input.copy()
        clouds = sky_input.pop("volume")
        if not check_only:
            from .integration.clouds import check
            try:
                layers = check(clouds)
            except ValueError as e:
                raise SpecError(f"world.sky.volume: {e}") from e
    world = dict(sky=table("world.sky", SKY, sky_input), ground=table("world.ground", GROUND, w.get("ground")), items=items, wind=table("world.wind", WIND, w.get("wind")))
    if volume and not check_only:
        world["sky"]["volume"] = layers
    if "studio" in w and not check_only:
        from .world.studio_layers import validate
        world["studio"] = validate(w["studio"])
    if "brushes" in w:
        if world["ground"]["type"] == "none":
            raise SpecError("地形ブラシには地面が必要です")
        if not check_only:
            from .world.sculpt import check as check_brushes
            world["brushes"] = check_brushes(w["brushes"])
    if "river" in w:
        if world["ground"]["profile"] != "stream" or world["ground"]["type"] == "none":
            raise SpecError("world.river は地面のある stream で使用してください")
        if not check_only:
            from .world.routes import river_cfg
            world["river"] = river_cfg(w["river"])
    if type(world["ground"]["seed"]) is not int:
        raise SpecError("world.ground.seed: 整数が必要です")
    if "surfaces" in w:
        world["surfaces"] = _surfaces("world.surfaces", SURFACES, w["surfaces"])
        if world["surfaces"].get("cuts") and world["ground"]["type"] == "none":
            raise SpecError("world.surfaces.cuts: 地面が必要です")
        if world["surfaces"].get("footprints") and world["ground"]["type"] == "none":
            raise SpecError("world.surfaces.footprints: 地面が必要です")
        if world["ground"]["type"] == "none":
            for k in ("rain", "puddles", "ice_clarity", "fluid"):
                if world["surfaces"][k]:
                    raise SpecError(f"world.surfaces.{k}: 地面が必要です")
    if "instancing" in w:
        world["instancing"] = _one("world.instancing", B(False, "草・樹木・岩のGPUインスタンス描画"), w["instancing"])
    return world


def normalize(d):
    _check_top(d)
    out = {"name": _filename("name", d.get("name", "untitled"))}
    d, home = borrow(d)
    if "vfx" in d:
        from .vfx import cues
        try:
            out["vfx"] = cues(d["vfx"])
        except ValueError as e:
            raise SpecError(str(e)) from e
    c = d.get("character")
    if c is not None:
        c = _character(c, default_base())
        if home is not None: c["from"] = str(home)
    out["character"] = c
    out["world"] = _world(d.get("world"))
    look = table("look", LOOK, d.get("look"))
    if isinstance(d.get("look"), dict) and "angle_fix" not in d["look"] and look["preset"] == "real":
        look["angle_fix"] = 0.0
    out["look"] = look
    out["physics"] = _physics(d.get("physics"))
    out["game"] = None
    if d.get("game") is not None: from . import game; out["game"] = game.check(d["game"])
    out.update(_outputs(d))
    return out


def check_sample(d):
    """配布前は開発機の素体や別作品を読まない。人物の参照先は収録一覧で照合する。"""
    _check_top(d)
    c = d.get("character")
    if c is not None and not (isinstance(c, dict) and "from" in c):
        _character(c, None)
    _world(d.get("world"), check_only=True)
    table("look", LOOK, d.get("look"))
    _physics(d.get("physics"))
    check_outputs(d)


def check_outputs(d):
    """配布前に標準ライブラリだけで出力条件を検査する。設計には既定名を書き込まない。"""
    _filename("name", d.get("name", "untitled"))
    _outputs(d, check_only=True)


def _outputs(d, *, check_only=False):
    check_shot = _shot_output if check_only else _shot
    out = {}
    m = d.get("movie")
    if m is not None:
        if not isinstance(m, dict): raise SpecError("movie: オブジェクトが必要です")
        if not isinstance(m.get("shots", []), list): raise SpecError("movie.shots: カットの配列が必要です")
        fps, size = m.get("fps", 24), m.get("size", [1280, 720])
        if not (isinstance(fps, int) and 8 <= fps <= 60): raise SpecError("movie.fps: 8〜60 の整数")
        if not isinstance(size, (list, tuple)) or len(size) != 2 or any(not isinstance(x, int) or x % 2 or not 64 <= x <= 4096 for x in size): raise SpecError("movie.size: [幅, 高さ] を64〜4096の偶数で")
        if not m.get("shots"): raise SpecError("movie.shots が空です")
        names = set()
        for i, s in enumerate(m["shots"]):
            p = f"movie.shots[{i}]"
            check_shot(p, s)
            label = s.get("name", f"s{i + 1:02d}")
            if not check_only:
                s.setdefault("name", label)
            name = _filename(f"{p}.name", label).casefold()
            if name in names: raise SpecError(f"{p}.name: 同じ名前があります")
            names.add(name)
        out["movie"] = dict(fps=fps, size=size, shots=m["shots"], audio=m.get("audio"))
    out["stills"] = []
    names = set()
    if not isinstance(d.get("stills", []), list): raise SpecError("stills: 静止画の配列が必要です")
    for i, s in enumerate(d.get("stills", [])):
        p = f"stills[{i}]"
        check_shot(p, s, still=True)
        name = _filename(f"{p}.name", s.get("name", f"still{i + 1:02d}"))
        if name.casefold() in names: raise SpecError(f"{p}.name: {name!r} は重複しています。別の名前を指定してください")
        names.add(name.casefold())
        out["stills"].append(dict(s, name=name))
    return out


def describe():
    lines = []; from . import game
    for title, rules in (("character.face 顔", FACE), ("character.body 体", BODY), ("character.eyes 目", EYES), ("character.hair 髪", HAIR), ("character.outfit 衣装", OUTFIT), ("character.surfaces 衣装の立体材質（real、指定時のみ）", FINISH), ("character.wings 羽", WINGS), ("character.crown 頭の飾り", CROWN), ("world.sky 空と光", SKY), ("world.ground 地面", GROUND), ("world.wind 風", WIND), ("world 描画", {"instancing": B(False, "草・樹木・岩のGPUインスタンス描画")}), ("world.surfaces 立体材質（real、指定時のみ）", SURFACES), ("physics 物理（揺れもの）", PHYSICS), ("look 見た目", LOOK), ("game 遊び（halo play）", game.GAME), ("game.goal 勝つ条件（ほかに reach: [x, y]）", game.GOAL), ("game.items（ほかに at・around・radius）", game.ITEM), ("game.foes（ほかに at・around・radius）", game.FOE)):
        lines += [f"\n### {title}\n", "| 項目 | 範囲 | 初期値 | 意味 |", "|---|---|---|---|"]
        for k, (kind, a, b, d, t) in rules.items():
            lines.append(f"| `{k}` | {f'{a}〜{b}' if kind == 'num' else ' / '.join(a) if kind == 'enum' else '#RRGGBB' if kind == 'color' else 'true / false'} | {'素体の色' if d is None else d} | {t} |")
    lines += ["\n### world.surfaces.cuts\n", "ground_material が terrain, snow, ice のときに使える固定の掘削と足跡。64件まで。"]
    for kind, fields in CUTS.items():
        lines.append(f"- `type` = `{kind}`　" + "、".join(f"`{k}` {t} ({a}〜{b}、初期値 {d})" for k, (_, a, b, d, t) in fields.items()))
    lines += ["\n### world.items の type\n", ", ".join(f"`{x}`" for x in ITEMS), "\n### 表情の名前\n", ", ".join(f"`{k}`（{v}）" for k, v in EXPR.items())]
    return "\n".join(lines)
