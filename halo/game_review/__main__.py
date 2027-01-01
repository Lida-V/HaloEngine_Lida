# Copyright (c) 2026 Lida
"""CLI: python -m halo.game_review <project> [--intent ...] [--mode game|film|compare] [--plan] [--out <dir>]"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .compare import DEFAULT_FILM_INTENT, DEFAULT_GAME_INTENT, compare_workflows
from .measure import run_film_baseline, run_game_check
from .plan import GameReviewError, build_plan, resolve_project_file, validate_out_dir


def main() -> None:
    p = argparse.ArgumentParser(description="AP10: ゲーム実時間検証と映像工程の切替・比較")
    p.add_argument("project", type=Path, help="作品フォルダまたは project.json")
    p.add_argument("--intent", type=str, default=None, help="日本語の制作・検証依頼文")
    p.add_argument("--mode", choices=["game", "film", "compare"], default=None, help="明示モード")
    p.add_argument("--plan", action="store_true", help="計測を実行せず計画JSONだけ表示")
    p.add_argument("--frames", type=int, default=90, help="ゲーム計測フレーム数（既定90）")
    p.add_argument("--out", type=Path, default=None, help="出力先フォルダ（原本外）")
    args = p.parse_args()

    try:
        if args.mode == "compare":
            if args.plan:
                g_plan = build_plan(args.project, args.intent or DEFAULT_GAME_INTENT, mode="game")
                f_plan = build_plan(args.project, args.intent or DEFAULT_FILM_INTENT, mode="film")
                print(json.dumps({"game_plan": g_plan, "film_plan": f_plan}, ensure_ascii=False, indent=2))
                return
            if args.out is None:
                p.error("--mode compare の実行には --out が必要です")
            res = compare_workflows(
                args.project,
                args.out,
                game_intent=args.intent or DEFAULT_GAME_INTENT,
                film_intent=DEFAULT_FILM_INTENT,
                frames=args.frames,
            )
            print(json.dumps(res, ensure_ascii=False, indent=2))
            return

        intent = args.intent or (DEFAULT_FILM_INTENT if args.mode == "film" else DEFAULT_GAME_INTENT)
        plan = build_plan(args.project, intent, mode=args.mode)
        if args.plan:
            print(json.dumps(plan, ensure_ascii=False, indent=2))
            return
        if args.out is None:
            p.error("実行には --out が必要です（計画のみ表示は --plan）")
        proj_file, _ = resolve_project_file(args.project)
        validate_out_dir(proj_file, args.out)
        if plan["mode"] == "game":
            res = run_game_check(proj_file, args.out, frames=args.frames)
        else:
            res = run_film_baseline(proj_file, args.out)
        print(json.dumps({"plan": plan, "result": res}, ensure_ascii=False, indent=2))
    except GameReviewError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
