# Copyright (c) 2026 Lida
"""AP10 比較実行: 同じ作品からゲーム実時間検証と映像工程を比較・可視化・記録する。"""
from __future__ import annotations

import json
from pathlib import Path
import platform
from typing import Any

from .measure import run_film_baseline, run_game_check
from .plan import GameReviewError, build_plan, resolve_project_file, validate_out_dir
from .report import render_compare_png, render_review_html

DEFAULT_GAME_INTENT = "同じ街を自分で歩いて探索し、WASD操作・当たり判定・負荷を確認したい"
DEFAULT_FILM_INTENT = "同じ街を歩く2秒の映像にして、画角と尺を確認したい"


def compare_workflows(
    project_path: str | Path,
    out_dir: str | Path,
    *,
    game_intent: str = DEFAULT_GAME_INTENT,
    film_intent: str = DEFAULT_FILM_INTENT,
    frames: int = 90,
    film_frames: int = 30,
    film_fps: int = 15,
    size: tuple[int, int] = (640, 360),
    views_dir: str | Path | None = None,
) -> dict[str, Any]:
    """同一作品で game と film を計画・実行し、差分と共通素材再利用100%を証明する。"""
    proj_file, _ = resolve_project_file(project_path)
    out = validate_out_dir(proj_file, out_dir)
    out.mkdir(parents=True, exist_ok=True)

    game_plan = build_plan(proj_file, game_intent, mode="game")
    film_plan = build_plan(proj_file, film_intent, mode="film")

    g_assets = game_plan["shared_assets"]
    f_assets = film_plan["shared_assets"]
    g_map = {x["path"]: x["sha256"] for x in g_assets["files"]}
    f_map = {x["path"]: x["sha256"] for x in f_assets["files"]}
    union_keys = set(g_map.keys()) | set(f_map.keys())
    matched = sum(1 for k in union_keys if g_map.get(k) == f_map.get(k))
    reuse_ratio = (matched / len(union_keys)) if union_keys else 1.0
    if reuse_ratio < 1.0:
        raise GameReviewError(f"共通素材SHA-256が game/film 間で一致しません: ratio={reuse_ratio}")

    g_ids = list(game_plan["step_ids"])
    f_ids = list(film_plan["step_ids"])
    shared_checks = [s for s in g_ids if s in f_ids]
    game_only = [s for s in g_ids if s not in f_ids]
    film_only = [s for s in f_ids if s not in g_ids]

    game_metrics = run_game_check(proj_file, out / "game", frames=frames, size=size)
    film_metrics = run_film_baseline(proj_file, out / "film", frames=film_frames, fps=film_fps, size=size)

    # views_dir が指定されていればそこへ出力、未指定なら out/views
    png_dir = Path(views_dir).resolve() if views_dir is not None else (out / "views")
    png_path = png_dir / "game_vs_film_compare.png"
    html_path = out / "review.html"
    json_path = out / "comparison.json"

    comparison: dict[str, Any] = {
        "schema_version": 1,
        "os": platform.system() or "Unknown",
        "project_file": str(proj_file),
        "shared_asset_reuse_ratio": round(reuse_ratio, 4),
        "shared_asset_count": g_assets["count"],
        "shared_asset_digest": g_assets["asset_digest"],
        "step_diff": {
            "shared_checks": shared_checks,
            "game_only_checks": game_only,
            "film_only_checks": film_only,
        },
        "game_plan": {
            "mode": game_plan["mode"],
            "priority": game_plan["priority"],
            "step_ids": g_ids,
            "excluded_steps": game_plan["excluded_steps"],
            "classification": game_plan["classification"],
        },
        "film_plan": {
            "mode": film_plan["mode"],
            "priority": film_plan["priority"],
            "step_ids": f_ids,
            "excluded_steps": film_plan["excluded_steps"],
            "classification": film_plan["classification"],
        },
        "game_metrics": game_metrics,
        "film_metrics": film_metrics,
        "outputs": {
            "comparison_json": str(json_path),
            "review_html": str(html_path),
            "compare_png": str(png_path),
        },
    }

    render_compare_png(
        comparison,
        game_metrics.get("representative_image"),
        film_metrics.get("representative_image"),
        png_path,
    )
    try:
        import os
        rel_png = Path(os.path.relpath(png_path, html_path.parent)).as_posix()
    except ValueError:
        rel_png = png_path.as_posix()
    render_review_html(comparison, html_path, rel_png)
    json_path.write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")
    return comparison
