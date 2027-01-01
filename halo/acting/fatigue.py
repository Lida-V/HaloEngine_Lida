# Copyright (c) 2026 Lida
"""MP33。作者が指定した作業の回数と休止から、疲れの演出量を時刻の式で求める。

状態は前のコマから積み上げず、作品の時刻だけから計算する。巻き戻しや途中からの再開で値が変わらない。
身体負荷の推定（MP08・MP20）とは別の値で、動作から疲れを推定することもしない。
"""
import numpy as np
from ..move.tools import ss5

PARTS = ("姿勢", "息継ぎ", "持ち替え", "間")
HANDS = ("右", "左")
# 疲れが 1 のときの影響量。体は両手の作業の合計、腕はいま使う手の作業だけで決まる。
BODY = {
    "腕": {"胸": -11, "頭": -13, "肩前": 5, "振り": -.2, "伏せ": 5, "力み": -.6, "手首": 10},
    "腰": {"胸": -18, "頭": -8, "肩前": 4, "振り": -.15, "伏せ": 4},
    "全身": {"胸": -14, "頭": -15, "肩前": 7, "振り": -.25, "伏せ": 7, "力み": -.8, "手首": 12},
}
ARM = {
    "腕": {"片肩": 11, "高さ": -.45, "肘張り": .6},
    "腰": {"片肩": 3, "高さ": -.15},
    "全身": {"片肩": 8, "高さ": -.35, "肘張り": .4},
}
SIGH = {"胸": 7, "頭": 6, "肩上げ": 12}
PAUSE = {"ため": .34, "緩み": .5, "余韻": .45}
REST_HZ = .25            # 安静の呼吸 15回/分
BUSY_HZ = .42            # 疲れが 1 のときに加わる速さ【仮】
BREATH_S = 45.           # 呼吸が落ち着く時定数【仮】
SLOW = 10.               # 回復は疲労の約1/10の速さ（Frey-Law ほか 2012 の部位別の比 9.7〜15.3）


def validate(row, who, seconds):
    from .roles import number, table
    table(row, ("量", "部位", "経過", "このカット", "要素", "溜まる回数", "1回の秒", "戻る秒"), who+" の疲労")
    kind = row.get("部位", "腕")
    if kind not in BODY:
        raise ValueError(f"疲労の部位は {'・'.join(BODY)}")
    now = row.get("このカット", "作業")
    if now not in ("作業", "休止"):
        raise ValueError("このカットは作業・休止から指定してください")
    many = number(row.get("溜まる回数", 10), 1, 1000, "溜まる回数")
    each = number(row.get("1回の秒", 4), .2, 600, "1回の秒")
    back = row.get("戻る秒")
    history = row.get("経過", [])
    if not isinstance(history, list):
        raise ValueError("経過は列で指定してください")
    steps = []
    for q in history:
        table(q, ("回数", "休止秒", "手"), "経過")
        if ("回数" in q) == ("休止秒" in q) or ("手" in q and "回数" not in q) or q.get("手", "右") not in HANDS:
            raise ValueError("経過は {回数, 手} か {休止秒} で1つずつ指定してください")
        if "回数" in q:
            steps.append(dict(回数=number(q["回数"], 0, 100000, "回数"), 手=q.get("手")))
        else:
            steps.append(dict(休止秒=number(q["休止秒"], 0, 864000, "休止秒")))
    share = dict.fromkeys(PARTS, 1.)
    for k, v in table(row.get("要素", {}), PARTS, "疲労の要素").items():
        share[k] = number(v, 0, 1.5, "疲労の"+k)
    return dict(量=number(row.get("量", 1.), 0, 1.5, "疲労の量"), 部位=kind, 経過=steps, このカット=now, 要素=share,
                溜まる回数=many, **{"1回の秒": each},
                戻る秒=number(back, 1, 864000, "戻る秒") if back is not None else SLOW*many*each)


class State:
    """カットの始まりの値と、そこからの式。at(t) は任意の時刻を単独で計算できる。"""
    def __init__(self, spec, hand, t):
        self.spec, self.hand = spec, hand
        self.work = spec["溜まる回数"]*spec["1回の秒"]
        level = dict(体=0., 息=0., 右=0., 左=0.)
        for q in spec["経過"]:
            if "回数" in q:
                keep = np.exp(-q["回数"]/spec["溜まる回数"])
                used = q["手"] or hand or "右"
                for k in ("体", "息", used):
                    level[k] = 1-(1-level[k])*keep
                # 使わない手は、その間に休む。
                other = "左" if used == "右" else "右"
                level[other] *= np.exp(-q["回数"]*spec["1回の秒"]/spec["戻る秒"])
            else:
                for k in level:
                    level[k] *= np.exp(-q["休止秒"]/(BREATH_S if k == "息" else spec["戻る秒"]))
        self.start = level
        self.t = np.asarray(t, float)
        self.now = self.at(self.t)

    def at(self, t):
        t = np.asarray(t, float)
        s, out = self.spec, {}
        rest = s["このカット"] == "休止"
        for k, x in self.start.items():
            if rest or (k in HANDS and k != self.hand):
                out[k] = x*np.exp(-t/(BREATH_S if k == "息" else s["戻る秒"]))
            else:
                out[k] = 1-(1-x)*np.exp(-t/self.work)
        # 呼吸の位相も速さの積分を式で持つ。再開した時刻から数え直さない。
        x = self.start["息"]
        area = x*BREATH_S*(1-np.exp(-t/BREATH_S)) if rest else t-(1-x)*self.work*(1-np.exp(-t/self.work))
        out["位相"] = REST_HZ*t+BUSY_HZ*s["量"]*s["要素"]["息継ぎ"]*area
        return out

    def effects(self):
        s, x = self.spec, self.now
        q = {k: v*s["量"] for k, v in s["要素"].items()}
        arm = x[self.hand] if self.hand else x["体"]
        row = {}
        def add(rows, w):
            for k, v in rows.items():
                row[k] = row.get(k, 0.)+v*w
        add(BODY[s["部位"]], x["体"]*q["姿勢"])
        add({k: v for k, v in ARM[s["部位"]].items() if self.hand or k != "片肩"}, arm*q["姿勢"])
        add({"呼吸": 3.}, x["息"]*q["息継ぎ"])
        add({"ほぐし": 1.}, arm*q["持ち替え"])
        add(PAUSE, x["体"]*q["間"])
        return row, 1., {"a": .16*x["息"]*q["息継ぎ"]}

    def sigh(self, times):
        """作業の区切りで、胸と肩を持ち上げて大きく息をつく。上体の重さが足の外へ出ない速さで吸う。"""
        w = np.zeros(len(self.t))
        for x in times:
            w = np.maximum(w, ss5(x-.4, x+.3, self.t)*(1-ss5(x+.35, x+1.15, self.t)))
        amount = self.now["息"]*self.spec["量"]*self.spec["要素"]["息継ぎ"]
        return SIGH, w*amount, {"a": .3*w*amount}

    def report(self):
        return dict(手=self.hand, 始まり={k: round(float(v), 4) for k, v in self.start.items()},
                    終わり={k: round(float(np.ravel(v)[-1]), 4) for k, v in self.now.items() if k != "位相"},
                    呼吸_毎分=[round(60*(REST_HZ+BUSY_HZ*self.spec["量"]*self.spec["要素"]["息継ぎ"]*float(np.ravel(self.now["息"])[i])), 1)
                           for i in (0, -1)])


def swap(spec, hand):
    """持ち替えの案。使っている手の疲れが、もう一方より 0.35 以上大きいときに勧める。"""
    x = State(spec, hand, [0.]).start
    other = "左" if hand == "右" else "右"
    return dict(手=other, 差=round(x[hand]-x[other], 3)) if spec["量"]*spec["要素"]["持ち替え"]*(x[hand]-x[other]) >= .35 else None
