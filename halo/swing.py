# Copyright (c) 2026 Lida
"""取り込んだ人物の髪と裾を、歩き・走りでも揺らす。

髪型や服の設計を持たない取り込み素体（エリースなど）は、揺れる骨があっても揺れの列が登録されていないので、場面の計算だけでは固く付いたまま動く。
場面の動きを解いた後に、踊りと同じ計算（halo/dance/finish.py）で骨の列から揺らす。体・手足の骨は1つも変えない。
揺れの列を登録してある人物は場面の計算で揺れているので、何もしない。踊りのあるカット列は、Motion Studio が後で揺らす。
ゲームの操作中は live() の列を play.py が1コマずつ解く。"""
import numpy as np

from .dance import finish

GAITS = ("walk", "run")
GAIN = dict(skirt=.40)      # 踊り（.55）より控えめ。強いと、後ろの裾の合わせ目から裏地の濃い色がのぞく（work/MP31/stride/lining.py）
WALKS = "01_歩き"           # 歩く素材の分類


def live(base):
    """ゲームの操作中に揺らす列 → (列, 計算へ寄せる割合)。割合は、揺れの列を登録してある人物では None（計算のまま使う）"""
    if base.chains:
        return base.chains, None
    rows = finish.rows(base)
    if not rows:
        return None, None
    g, k = dict(finish.GAIN, **GAIN), np.zeros((len(rows), max(len(c["bones"]) for c in rows)))
    for a, c in zip(k, rows):
        n = len(c["bones"])
        a[:n] = [g.get(c["kind"], .5)*finish.ROOT[min(e, len(finish.ROOT)-1)] for e in range(n)]
    return rows, k


def gait(shot):
    """歩く・走るカットか"""
    m = shot.get("motion")
    if isinstance(m, dict):
        return m.get("type") in GAITS
    if not isinstance(m, str):
        return False
    from .move import clips
    return clips.path(m).is_file() and clips.load(m).get("category") == WALKS


def walk(stage, plan):
    """→ Plan。歩く・走るカットが1つでもあれば、続けて見て髪が急に固まらないよう、全部のカットを揺らす"""
    from . import drawn, stage as plain
    if type(stage) not in (plain.Stage, drawn.Stage):       # 運搬・日常動作・戦闘などの場面は、自分で髪と裾を揺らす
        return plan
    if getattr(plan, "sim_plan", {}).get("effective_mode") == "off":
        return plan
    if (stage.base is None or stage.base.chains or getattr(stage, "own_swing", False) or "dance_swing" in plan.report
            or finish.dancing(plan) or not any(map(gait, plan.shots))):
        return plan
    return finish.apply(stage, plan, GAIN, still=True)[0]
