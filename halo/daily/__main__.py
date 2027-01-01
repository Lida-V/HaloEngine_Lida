# Copyright (c) 2026 Lida
"""日常動作を1回で作る。

  python -m halo.daily projects/daily projects/daily/座って取って渡す.json --route       手順と時刻だけ（数秒）
  python -m halo.daily projects/daily projects/daily/座って取って渡す.json --out 新規フォルダ [--video] [--glb]
"""
import argparse
import json
from pathlib import Path


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("project")
    a.add_argument("instruction", type=Path)
    a.add_argument("--route", action="store_true", help="届くか・どの順に動くかだけを調べる")
    a.add_argument("--out", type=Path)
    a.add_argument("--video", action="store_true")
    a.add_argument("--glb", action="store_true")
    v = a.parse_args()
    q = json.loads(v.instruction.read_text("utf-8-sig"))
    from ..motion_studio import design, session
    if v.route:
        from ..spec import normalize
        from .stage import DailyStage
        path, raw = design.source(v.project)
        r = DailyStage(normalize(raw), path.parent, q).route()
        print(json.dumps(dict(秒=r.m["秒"], 手順=r.order, 出来事={k: round(float(x), 3) for k, x in r.events.items()}, 案=r.notes), ensure_ascii=False, indent=1))
        return
    plan = design.initial(v.project)
    plan.update(daily=q, video=v.video, glb=v.glb)
    r = session.run(v.project, plan, v.out, lambda m: print(m, flush=True))
    got = json.loads((Path(r["out"])/"result.json").read_text("utf8"))["daily"]
    print(r["out"], "合格" if got["ok"] else "要確認", *r["warnings"], sep="\n  ")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as e:
        raise SystemExit(str(e))
