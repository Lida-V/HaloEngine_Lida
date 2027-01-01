# Copyright (c) 2026 Lida
"""Motion Studio の設計項目 daily と、日常動作の計算をつなぐ。"""
import numpy as np

from . import check, route
from .stage import DailyStage

MAIN = "主役"
SEAT_MM, HAND_MM = 20., 8.       # 触れてよい所の、許す深さ。座面は体の重さで沈む分、手は腹がつぶれる分【仮】


def people(q):
    """この場面にいる人の名前。演じ分けの指定に使う"""
    who = q.get("相手") if isinstance(q, dict) else None
    return [MAIN]+([who.get("名前", "相手")] if isinstance(who, dict) else [])


def validate(d):
    """設計の検査。場面を組み立てる前に呼ぶ"""
    for key, label in (("task", "運搬"), ("dialogue", "会話"), ("intent", "意図"), ("repair", "手首の修正"), ("weights", "重みの修正"),
                       ("surface", "表面補正"), ("settle", "接地補正"), ("protect", "保護コマ")):
        if d[key]:
            raise ValueError(f"日常動作（daily）は {label}（{key}）と一緒に使えません")
    if d["ipc_gap_mm"] is not None:
        raise ValueError("日常動作は IPC と一緒に使えません")
    if any(q.get("reaction") or q.get("timing") or q.get("speed", 1) != 1 for q in d["shots"]):
        raise ValueError("日常動作の時間は手順から決めるので、カットの速さ・静止・視線反応は指定できません")
    route.validate(d["daily"])


def solve(config, folder, d, cast, render):
    s = DailyStage(config, folder, d["daily"], plan_only=not render)
    try:
        acting = {n: cast for n in people(d["daily"]) if any(n in cast[k] for k in ("役", "感情", "疲労"))} if cast else None
        plans = s.solve(acting)
    except Exception:
        if s.R is not None:
            s.R.clear()
        raise
    if d["touch"]:                              # 接触の補正へ、触れてよい相手と区間を渡す
        d["contacts"] = [*d["contacts"], *allowed(s, plans)]
    p = plans[MAIN]
    if s.actors:
        p.report["acting"] = {n: a.report() for n, a in s.actors.items()}
    return s, plans, MAIN, None


def allowed(s, plans):
    """この動きで触れてよい所。座面と腰・もも・裾、背もたれと背中、手をついたひじ掛けか座面、持っている物と手"""
    r, p = s.steps, plans[MAIN]
    end = p.F/p.fps
    out = []
    def add(who, part, to, a, b, deep, hold=False):
        a, b = max(0., float(a)), min(end, float(b))
        if b > a:
            out.append(dict(人物=who, 部位=part, 相手=to, 開始秒=round(a, 4), 終了秒=round(b, 4), 許す深さmm=deep, 離れてよいmm=None, 握る=hold))
    if hasattr(r, "seat"):
        key = r.q["椅子"]["物"]
        sit = [v["時"] for v in r.m["段"] if v["種"] == "座る"]
        off = [v["時"] for v in r.m["段"] if v["種"] == "立つ"]
        for i, (_, touch, _) in enumerate(sit):
            last = off[i][1] if i < len(off) else end
            for part in ("腰", "もも", "裾", "胴"):
                add(MAIN, part, key, touch-.35, last+.40, SEAT_MM)
        for sd, name in (("L", "左"), ("R", "右")):
            for row in r.m["手"][sd]:
                if row["所"] == "座面":
                    for part in ("手", "前腕"):
                        add(MAIN, name+part, key, row["時"][0], row["時"][3], HAND_MM)
    if s.tool is not None:
        key = s.tool["key"]
        for who, q in plans.items():
            e, hold = q.report["grasp"]["events"], q.grip["持ち方"]
            for sd in hold.hands if hold is not None else q.grip["手"].side:
                if who == MAIN and sd == q.report["grasp"]["side"]:
                    continue                       # 渡す人の使う手は、握りの記録から補正の側が読む
                add(who, ("左" if sd == "L" else "右")+"手", key, e["触れる"]/q.fps, e["握る"]/q.fps, HAND_MM)
                add(who, ("左" if sd == "L" else "右")+"手", key, e["握る"]/q.fps, min(e["置く"], q.F-1)/q.fps, HAND_MM, True)
    return out


def note(r, s, plans):
    """結果に、支えの切り替え・荷重・検査を加える"""
    got = check.everyone(s, plans)
    r["daily"] = got
    main = got["人物"][MAIN]["荷重"]
    for f, row in enumerate(r["timeline"]):
        row["support"] = main["支え"][f]
        row["load_N"] = {k: v[f] for k, v in main["荷重N"].items()}
        row["outside_mm"] = main["外れmm"][f]
    for text in got["案"]:
        r["warnings"].append("手順の見直し　"+text)
    for n, v in got["人物"].items():
        for q in v["不合格"]:
            r["warnings"].append(f"{n} {q['項目']}　{q['理由']}")
            if n == MAIN and q["秒"] is not None:
                r["timeline"][min(len(r["timeline"])-1, round(q["秒"]*r["fps"]))]["alerts"].append(q["理由"])


def outside(s, p):
    """checks.balance 用。座面と手も支えに数えた、支えの外れ mm"""
    return np.r_[check.longer(p, check.support(s, p, s.steps, p.daily)), 0.]
