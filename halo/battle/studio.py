# Copyright (c) 2026 Lida
"""Motion Studio の設計項目 battle と、戦闘動作の計算をつなぐ。"""
from . import check, score
from .stage import BattleStage


def validate(d):
    """設計の検査。場面を組み立てる前に呼ぶ"""
    for key, label in (("task", "運搬"), ("dialogue", "会話"), ("daily", "日常動作"), ("intent", "意図"), ("acting", "演じ分け"), ("repair", "手首の修正"), ("joints", "関節の補正"),
                       ("weights", "重みの修正"), ("surface", "表面補正"), ("settle", "接地補正"), ("protect", "保護コマ")):
        if d[key]:
            raise ValueError(f"戦闘動作（battle）は {label}（{key}）と一緒に使えません")
    if d["ipc_gap_mm"] is not None:
        raise ValueError("戦闘動作は IPC と一緒に使えません")
    if any(q.get("reaction") or q.get("timing") or q.get("speed", 1) != 1 for q in d["shots"]):
        raise ValueError("戦闘動作の時間は指示から決めるので、カットの速さ・静止・視線反応は指定できません")
    score.read(d["battle"])


def solve(config, folder, d, render, progress=lambda m: None):
    s = BattleStage(config, folder, d["battle"], plan_only=not render)
    try:
        plans = s.solve(progress)
    except Exception:
        if s.R is not None:
            s.R.clear()
        raise
    return s, plans, s.main, None


def note(r, s, plans, progress=lambda m: None):
    """結果に、当たり・握り・貫通の検査を加える"""
    r["battle"] = got = check.everyone(s, plans, deep=s.d["検査"] == "全部", say=progress)
    if s.d["検査"] != "全部":
        r["warnings"].append("速報のため、体・人・地面の貫通は未検査。仕上げの前に「検査」を外して流してください")
    r["battle"]["時間割"] = {n: [{k: v for k, v in q.items() if k != "止め"} for q in f.log] for n, f in s.fighters.items()}
    if s.spaced:
        got["間合い"] = [{k: v for k, v in q.items() if k not in ("値", "攻め")} for q in s.spaced]
    for n, v in got["人物"].items():
        for q in v["不合格"]:
            r["warnings"].append(f"{n} {q['項目']}　{q['理由']}")
            if n == s.main and q.get("秒") is not None:
                r["timeline"][min(len(r["timeline"])-1, round(q["秒"]*r["fps"]))]["alerts"].append(q["理由"])
