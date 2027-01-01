# Copyright (c) 2026 Lida
"""AP10: ゲームと実時間（同じ作品からゲーム実時間検証と映像工程を比較・切替）。"""
from .plan import (
    FILM_PRIORITY,
    FILM_STEPS,
    GAME_PRIORITY,
    GAME_STEPS,
    GameReviewError,
    build_plan,
    check_os_prerequisites,
    classify_intent,
    collect_shared_assets,
)
from .measure import run_film_baseline, run_game_check
from .compare import compare_workflows

__all__ = [
    "GameReviewError",
    "GAME_PRIORITY",
    "FILM_PRIORITY",
    "GAME_STEPS",
    "FILM_STEPS",
    "classify_intent",
    "collect_shared_assets",
    "check_os_prerequisites",
    "build_plan",
    "run_game_check",
    "run_film_baseline",
    "compare_workflows",
]
