# Copyright (c) 2026 Lida
"""MP32。作者が指定した役（性格・癖）と感情を、動作によらない影響量の時系列へ変換する。

役と感情は別の表に置く。どちらかを替えても、もう一方の指定は変わらない。
値は演出の初期値で、心理の測定値ではない。根拠は制作Wikiの「性格・感情・癖の演じ分け」に記す。
"""
from zlib import crc32
import numpy as np
from ..move.tools import ss5

TRAITS = ("外向", "落ち着き", "慎重", "強気")

# 影響の種類と、その種類が持つ量 {量: (下限, 上限)}。角度は度、時間は割合、ほかは倍率の増減。
CHANNELS = {
    "姿勢": {"胸": (-22, 10), "頭": (-24, 12), "かしげ": (-14, 14), "肩上げ": (-5, 16), "肩前": (-8, 12),
           "揺れ": (0, 2.4), "呼吸": (0, 4), "片肩": (0, 14)},
    "手の軌道": {"脇": (0, 14), "ひじ": (-10, 42), "振り": (-.45, .45), "高さ": (-.6, .7), "肘張り": (-.8, 1.6),
              "握り": (0, 1), "ほぐし": (0, 1)},
    "手先": {"力み": (-1, 1.2), "指開き": (-8, 14), "いじり": (0, 1.2), "手首": (-14, 24)},
    "間": {"ため": (0, .45), "緩み": (0, .85), "余韻": (-.3, .5)},
    "視線": {"伏せ": (-4, 12), "そらし": (0, 2), "泳ぎ": (0, 8), "見直し": (0, 1), "まばたき": (-.8, 2)},
    "表情": {},
}
WHERE = {k: c for c, row in CHANNELS.items() for k in row}

# 性格の軸が +1 のときの影響量。-1 では符号が逆になる。
TRAIT = {
    "外向": {"胸": 7, "頭": 4, "脇": 7, "振り": .2, "高さ": .32, "ひじ": -8, "そらし": -.8, "肘張り": .45, "握り": -.2,
           "指開き": 4,
           "余韻": .1},
    "落ち着き": {"肩上げ": -8, "揺れ": -1.2, "泳ぎ": -5, "まばたき": -.6, "緩み": -.4, "そらし": -.5, "肘張り": -.2,
            "いじり": -.5, "力み": -.15},
    "慎重": {"ため": .26, "緩み": .4, "余韻": .3, "見直し": .9, "高さ": -.18, "振り": -.06},
    "強気": {"胸": 6, "頭": 7, "肩前": -6, "脇": 4, "肘張り": .7, "伏せ": -4, "そらし": -.3, "ため": -.08,
           "力み": .15},
}
# よく使う組み合わせの呼び名。軸の値を直接書いてもよい。
ROLES = {
    "内気": {"外向": -.9, "落ち着き": -.5, "慎重": .5, "強気": -.8},
    "快活": {"外向": .9, "落ち着き": .2, "慎重": -.6, "強気": .4},
    "沈着": {"外向": -.2, "落ち着き": .9, "慎重": .7, "強気": .5},
    "勝ち気": {"外向": .4, "落ち着き": -.3, "慎重": -.5, "強気": 1.},
}
# 感情の強さが 1 のときの影響量と表情。
EMOTION = {
    "平静": ({}, {}),
    "不安": ({"胸": -8, "頭": -5, "肩上げ": 9, "肩前": 6, "ひじ": 34, "振り": -.12, "呼吸": 1.2, "握り": .6, "ため": .24,
            "力み": .55, "いじり": 1., "指開き": -5,
            "緩み": .65, "高さ": -.2, "泳ぎ": 6, "そらし": .7, "まばたき": .9, "伏せ": 2}, {"sad": .45, "surprised": .12}),
    "悲しみ": ({"胸": -15, "頭": -17, "肩上げ": -3, "肩前": 7, "振り": -.25, "高さ": -.4, "肘張り": -.4, "ため": .3, "緩み": .35, "余韻": .4,
             "力み": -.8, "手首": 14, "指開き": -3,
             "伏せ": 9, "そらし": .4, "まばたき": -.2}, {"sad": .85}),
    "喜び": ({"胸": 5, "頭": 5, "脇": 7, "振り": .25, "高さ": .45, "肘張り": .5, "余韻": .25, "揺れ": 1., "呼吸": .4, "そらし": -.5,
            "指開き": 9, "手首": -8},
           {"smile": .95}),
    "怒り": ({"胸": 2, "頭": -7, "肩上げ": 6, "肩前": 4, "ひじ": 16, "脇": 8, "肘張り": .9, "高さ": .1, "振り": .15, "呼吸": .9, "握り": 1.,
            "力み": .9, "そらし": -1.5, "まばたき": -.6}, {"angry": .9}),
    "照れ": ({"胸": -4, "頭": -9, "かしげ": 9, "肩上げ": 5, "肩前": 5, "ひじ": 24, "緩み": .4, "高さ": -.15, "伏せ": 6, "そらし": 1.2, "まばたき": .4,
            "力み": .35, "いじり": .8, "指開き": -6, "握り": .3}, {"shy": .9}),
}
# 癖。いつも出る量か、行動のきっかけごとに出る量。
HABIT = {
    "首をかしげる": (True, {"かしげ": 9}),
    "肩をすくめる": (True, {"肩上げ": 13}),
    "手を握る": (True, {"握り": 1.}),
    "息をつく": (True, {"胸": 5, "肩上げ": 5}),
    "体を揺らす": (False, {"揺れ": 1.7}),
    "見直す": (False, {"見直し": 1.}),
    "目をそらす": (False, {"そらし": 1.}),
}


def number(v, lo, hi, label):
    if type(v) not in (int, float) or not np.isfinite(v) or not lo <= v <= hi:
        raise ValueError(f"{label} は {lo}〜{hi} の数値で指定してください")
    return float(v)


def table(v, allowed, label):
    if not isinstance(v, dict) or set(v)-set(allowed):
        raise ValueError(f"{label} に使えるのは {'・'.join(allowed)}")
    return v


def validate(spec, people, seconds):
    """項目・範囲・役の名前を先に確かめ、省略した値を補った写しを返す。"""
    from . import fatigue
    table(spec, ("役", "感情", "疲労", "影響"), "演技")
    out = dict(役={}, 感情={}, 疲労={}, 影響=dict.fromkeys(CHANNELS, 1.))
    for k, v in table(spec.get("影響", {}), CHANNELS, "影響").items():
        out["影響"][k] = number(v, 0, 1.5, "影響の"+k)
    for key in ("役", "感情", "疲労"):
        rows = spec.get(key, {})
        if not isinstance(rows, dict) or set(rows)-set(people):
            raise ValueError(f"{key} の人物は {'・'.join(people)} から指定してください")
        for who, row in rows.items():
            out[key][who] = {"役": role, "感情": feelings, "疲労": fatigue.validate}[key](row, who, seconds)
    return out


def role(row, who, seconds):
    table(row, ("性格", "癖", "強さ", "そらす向き"), who+" の役")
    traits = row.get("性格", {})
    if isinstance(traits, str):
        if traits not in ROLES:
            raise ValueError(f"性格の呼び名は {'・'.join(ROLES)}。軸の値でも指定できます")
        traits = ROLES[traits]
    traits = {k: number(v, -1, 1, "性格の"+k) for k, v in table(traits, TRAITS, "性格").items()}
    side = row.get("そらす向き", ("左", "右")[crc32(who.encode()) % 2])
    if side not in ("左", "右"):
        raise ValueError("そらす向きは左・右（本人から見た向き）")
    habits = row.get("癖", [])
    if not isinstance(habits, list):
        raise ValueError("癖は列で指定してください")
    done = []
    for h in habits:
        table(h, ("型", "強さ", "秒"), "癖")
        if h.get("型") not in HABIT:
            raise ValueError(f"癖の型は {'・'.join(HABIT)}")
        at = h.get("秒")
        if at is not None:
            if not HABIT[h["型"]][0] or not isinstance(at, list) or not at:
                raise ValueError("秒を指定できるのは、きっかけで出る癖だけです")
            at = [number(t, 0, seconds, "癖の秒") for t in at]
        done.append(dict(型=h["型"], 強さ=number(h.get("強さ", 1.), 0, 1.5, "癖の強さ"), 秒=at))
    return dict(性格=traits, 癖=done, 強さ=number(row.get("強さ", 1.), 0, 1.5, "役の強さ"), 向き=side)


def feelings(rows, who, seconds):
    if not isinstance(rows, list):
        raise ValueError(who+" の感情は列で指定してください")
    from . import ground
    out = []
    for e in rows:
        table(e, ("型", "強さ", "開始秒", "終了秒", "土台"), "感情")
        if e.get("型") not in EMOTION:
            raise ValueError(f"感情の型は {'・'.join(EMOTION)}")
        a = number(e.get("開始秒", 0.), 0, seconds, "感情の開始秒")
        b = number(e.get("終了秒", seconds), 0, seconds, "感情の終了秒")
        if b <= a:
            raise ValueError("感情の終了秒は開始秒より後にしてください")
        out.append(dict(型=e["型"], 強さ=number(e.get("強さ", 1.), 0, 1.5, "感情の強さ"), 開始秒=a, 終了秒=b, 土台=ground.check(e.get("土台", "なし"), e["型"])))
    return out


def retime(spec, seconds):
    """設計の時計を替えるとき、作品の時刻だけを写す。体の癖の速さや息の速さは実時間のまま。"""
    from copy import deepcopy
    d = deepcopy(spec)
    for row in (d.get("役") or {}).values():
        for h in row.get("癖", []):
            if h.get("秒") is not None:
                h["秒"] = [seconds(t) for t in h["秒"]]
    for rows in (d.get("感情") or {}).values():
        for e in rows:
            for k in ("開始秒", "終了秒"):
                if k in e:
                    e[k] = seconds(e[k])
    return d


def burst(t, at):
    """一呼吸で出て戻る山。きっかけの少し前に動き始める。"""
    return ss5(at-.12, at+.18, t)-ss5(at+.5, at+.95, t)


def notch(t, stops, dead=0., reach=.55):
    """保護した時刻の前後 dead 秒は 0、そこから reach 秒かけて 1 に戻る。"""
    w = np.ones(len(t))
    for x in stops:
        w *= ss5(dead, dead+reach, np.abs(t-x))
    return w


def away(t, stops, dead=.1, reach=.55):
    """stops のどれかから dead 秒以内は 0、そこから reach 秒かけて 1 に戻る。続いた時刻でも、傾きは1つ分のまま。"""
    return ss5(dead, dead+reach, np.abs(t[:, None]-np.asarray(stops, float)).min(1))


class Effects:
    """量 → (F,)。表情は face。すべて 0 の量は持たないので、指定なしは空になる。"""
    def __init__(self, F, fps):
        self.F, self.fps = F, fps
        self.t = np.arange(F)/fps
        self.x = {}
        self.face = {}

    def add(self, row, w, face=None):
        for k, v in row.items():
            self.x[k] = self.x.get(k, 0.)+v*np.broadcast_to(w, (self.F,))
        for k, v in (face or {}).items():
            self.face[k] = self.face.get(k, 0.)+v*np.broadcast_to(w, (self.F,))

    def finish(self, gain, keep):
        """影響の強さ・保護・範囲をまとめて掛ける。"""
        self.x = {k: np.clip(v*gain[WHERE[k]], *CHANNELS[WHERE[k]][k])*keep for k, v in self.x.items()}
        self.x = {k: v for k, v in self.x.items() if v.any()}
        self.face = {k: np.clip(v*gain["表情"], 0, 1)*keep for k, v in self.face.items()}
        self.face = {k: v for k, v in self.face.items() if v.any()}
        return self

    def __call__(self, k):
        return self.x.get(k, np.zeros(self.F))

    def peak(self, k, a=0, b=None):
        v = self(k)[a:b]
        return float(v[np.abs(v).argmax()]) if len(v) else 0.

    def without(self, channels, cuts=()):
        """channels を全体から、cuts [(始まり, コマ数, channels)] をその区間だけから外した写し"""
        out = Effects(self.F, self.fps)
        out.x = {k: v for k, v in self.x.items() if WHERE[k] not in channels}
        out.face = {} if "表情" in channels else self.face
        for a, n, names in cuts:
            quiet = lambda v: np.where((np.arange(self.F) >= a) & (np.arange(self.F) < a+n), 0., v)
            out.x = {k: quiet(v) if WHERE[k] in names else v for k, v in out.x.items()}
            if "表情" in names:
                out.face = {k: quiet(v) for k, v in out.face.items()}
        if cuts:
            out.x, out.face = ({k: v for k, v in d.items() if v.any()} for d in (out.x, out.face))
        return out


def resolve(spec, who, F, fps, moments, protect=(), state=None, dead=0., sighs=()):
    """who の影響量。moments: 行動のきっかけの秒。state: MP33 の疲労の時系列。sighs: 疲れて一息つく秒。"""
    fx = Effects(F, fps)
    t = fx.t
    r = spec["役"].get(who)
    if r:
        for axis, v in r["性格"].items():
            fx.add({k: q*v for k, q in TRAIT[axis].items()}, r["強さ"])
        for h in r["癖"]:
            timed, row = HABIT[h["型"]]
            w = 1.
            if timed:
                w = np.clip(sum(burst(t, x) for x in (moments if h["秒"] is None else h["秒"])), 0, 1)
            fx.add(row, w*h["強さ"]*r["強さ"])
    for e in spec["感情"].get(who, ()):
        row, face = EMOTION[e["型"]]
        # 作品の端から端までの感情は、最初と最後のコマでも消さない。
        a, b = e["開始秒"], e["終了秒"]
        w = np.ones(F)
        if a > 0:
            w = w*ss5(a, min(a+.7, b), t)
        if round(b*fps) < F:
            w = w*(1-ss5(max(b-.7, a), b, t))
        fx.add(row, w*e["強さ"], face)
    if state is not None:
        fx.add(*state.effects())
        fx.add(*state.sigh(sighs))
    return fx.finish(spec["影響"], notch(t, [f/fps for f in protect], dead))


def default_moments(cuts, fps):
    """行動の区切りが無いカットは、一定の間隔を置いて癖を出す。"""
    out = []
    for a, n in cuts:
        x = .9
        while x < n/fps-.7:
            out.append(a/fps+x)
            x += 2.6
    return out
