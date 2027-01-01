# Copyright (c) 2026 Lida
"""戦闘動作を1回で作る。

  python -m halo.battle projects/battle projects/battle/剣_受けられる.json --plan        時間割と間合いだけ（数秒）
  python -m halo.battle projects/battle projects/battle/剣_受けられる.json --out 新規フォルダ [--video] [--glb] [--sheet]
"""
import argparse
import json
from pathlib import Path


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("project")
    a.add_argument("instruction", type=Path)
    a.add_argument("--plan", action="store_true", help="届くか・いつ当たるかだけを調べる")
    a.add_argument("--out", type=Path)
    a.add_argument("--video", action="store_true")
    a.add_argument("--glb", action="store_true")
    a.add_argument("--sheet", action="store_true", help="4方向の色と無地・手もと・影の確認図も作る")
    v = a.parse_args()
    q = json.loads(v.instruction.read_text("utf-8-sig"))
    from ..motion_studio import design, session
    if v.plan:
        from ..spec import normalize
        from .stage import BattleStage
        path, raw = design.source(v.project)
        s = BattleStage(normalize(raw), path.parent, q)
        P = s.draft()
        near = lambda x: round(float(x), 2) if not isinstance(x, (str, dict, list, tuple)) else [near(y) for y in x] if isinstance(x, (list, tuple)) else x
        print(json.dumps({n: [{k: near(y) for k, y in r.items()} for r in f.log] for n, f in P.items()}, ensure_ascii=False, indent=1))
        return
    plan = design.initial(v.project, pace="source")
    plan.update(battle=q, video=v.video, glb=v.glb)
    r = session.run(v.project, plan, v.out, lambda m: print(m, flush=True))
    if v.sheet:
        from ..spec import normalize
        from . import view
        from .stage import BattleStage
        path, raw = design.source(v.project)
        s = BattleStage(normalize(raw), path.parent, q, plan_only=False)
        s.solve()
        for p in view.sheet(s, Path(r["out"])):
            print(p.name)
    got = json.loads((Path(r["out"])/"result.json").read_text("utf8"))["battle"]
    print(r["out"], "合格" if got["ok"] else "要確認", *r["warnings"], sep="\n  ")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as e:
        raise SystemExit(str(e))
