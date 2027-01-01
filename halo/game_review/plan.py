# Copyright (c) 2026 Lida
"""AP10 計画立案: 日本語意図の分類・共通素材SHA-256収集・工程/検査切替・前提確認。"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import re
import sys
from typing import Any

GAME_PRIORITY: list[str] = ["PLAY", "GEO", "PERF"]
FILM_PRIORITY: list[str] = ["GEO", "MOVE", "CAM", "VIDEO"]

GAME_STEPS: list[str] = [
    "shared_asset_check",
    "realtime_play_prep",
    "input_control_check",
    "contact_ground_check",
    "realtime_perf_check",
    "save_resume_check",
]

FILM_STEPS: list[str] = [
    "shared_asset_check",
    "offline_motion_solve",
    "camera_framing_check",
    "offline_render_movie",
    "duration_and_frame_check",
]

_STEP_DESC: dict[str, str] = {
    "shared_asset_check": "共通素材（project.json・人物・街・参照資産）のSHA-256照合と再利用",
    "realtime_play_prep": "実時間プレイ環境初期化（操作・衝突・物理刻み120Hz）",
    "input_control_check": "移動・旋回・走行・跳躍の入力応答と移動量計測",
    "contact_ground_check": "足元と地形の接触・浮き・めり込み検査",
    "realtime_perf_check": "起動時間・フレーム時間中央値/p95/最大・16.67ms超過率計測",
    "save_resume_check": "F2/F3相当の進行保存・再開と位置一致確認",
    "offline_motion_solve": "全コマの歩行・姿勢をオフライン事前計算",
    "camera_framing_check": "画角・人物の収まり・構図確認",
    "offline_render_movie": "固定カメラでの代表フレーム／連番レンダリング",
    "duration_and_frame_check": "目標尺（秒）・コマ数・欠落0の検証",
}

_EXCLUDE_REASON_FOR_GAME: dict[str, str] = {
    "offline_motion_solve": "ゲーム用途では入力に応じて姿勢を実時間合成するため、全コマ事前計算は不要",
    "camera_framing_check": "自由視点カメラを前提とするため、固定映像用フレーミング評価は除外",
    "offline_render_movie": "実時間フレーム応答を測るため、オフライン連番動画出力は除外",
    "duration_and_frame_check": "尺固定の動画ではなく対話操作セッションのため除外",
}

_EXCLUDE_REASON_FOR_FILM: dict[str, str] = {
    "realtime_play_prep": "映像用途では対話操作・ゲーム進行ループを起動しないため除外",
    "input_control_check": "キー入力応答ではなく事前設計モーションを使うため除外",
    "contact_ground_check": "操作中の動的当たり判定はゲーム工程で検証する（映像はオフライン足接地）",
    "realtime_perf_check": "16.67ms実時間予算ではなく品質・尺・欠落0を優先するため除外",
    "save_resume_check": "プレイ進行の保存・再開は映像出力には不要",
}

_GAME_KEYWORDS: tuple[str, ...] = (
    "自分で歩",
    "操作",
    "wasd",
    "キーボード",
    "探索",
    "遊び",
    "遊べる",
    "ゲーム",
    "プレイ",
    "当たり判定",
    "接触",
    "負荷",
    "fps",
    "フレームレート",
    "実時間",
    "リアルタイム",
    "ジャンプ",
    "走って",
    "歩け",
    "保存",
    "再開",
    "応答",
)

_FILM_KEYWORDS: tuple[str, ...] = (
    "映像",
    "動画",
    "ムービー",
    "映画",
    "カット",
    "mp4",
    "画角",
    "尺",
    "カメラワーク",
    "試写",
    "レンダリング",
    "オフライン",
    "鑑賞",
    "視聴",
    "秒の",
    "秒に",
)

_ALLOWED_REQUEST_KEYS = {
    "mode",
    "frames",
    "fps",
    "seconds",
    "quality",
    "save_resume",
    "notes",
    "lock",
    "camera",
}


class GameReviewError(ValueError):
    """AP10 ゲーム・実時間レビューの入力・整合エラー。"""


def resolve_project_file(project_path: str | Path) -> tuple[Path, dict[str, Any]]:
    """作品パスを解決し、project.json の存在と必須項目 character を検証する。"""
    p = Path(project_path).resolve()
    proj_file = p / "project.json" if p.is_dir() else p
    if not proj_file.is_file():
        raise GameReviewError(f"作品ファイルが見つかりません: {proj_file}")
    try:
        raw = json.loads(proj_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GameReviewError(f"作品 JSON を読み込めません ({proj_file}): {exc}") from exc
    if not isinstance(raw, dict):
        raise GameReviewError(f"作品 JSON はオブジェクトが必要です: {proj_file}")
    if not raw.get("character"):
        raise GameReviewError(f"作品 JSON に必須項目 'character' がありません: {proj_file}")
    return proj_file, raw


def validate_out_dir(project_file: Path, out_dir: str | Path) -> Path:
    """原本保護: --out が原本フォルダ自身またはその配下なら拒否する。"""
    out = Path(out_dir).resolve()
    proj_dir = project_file.parent.resolve()
    if out == proj_dir or proj_dir in out.parents:
        raise GameReviewError(f"出力先 --out は原本フォルダ外を指定してください: out={out} source={proj_dir}")
    return out


def validate_params(
    *,
    frames: Any = None,
    fps: Any = None,
    seconds: Any = None,
) -> None:
    """フレーム数・fps・秒数の有限性・範囲を厳密検証する。"""
    if frames is not None:
        if isinstance(frames, bool) or not isinstance(frames, int) or frames <= 0 or frames > 36000:
            raise GameReviewError(f"frames は 1〜36000 の整数が必要です: {frames!r}")
    if fps is not None:
        if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(float(fps)) or float(fps) <= 0.0 or float(fps) > 240.0:
            raise GameReviewError(f"fps は 0 より大きく 240 以下の有限数値が必要です: {fps!r}")
    if seconds is not None:
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(float(seconds)) or float(seconds) <= 0.0 or float(seconds) > 600.0:
            raise GameReviewError(f"seconds は 0 より大きく 600 以下の有限数値が必要です: {seconds!r}")


def validate_request(request: Any) -> dict[str, Any]:
    """任意リクエスト辞書の未知キーと値を検証する。"""
    if request is None:
        return {}
    if not isinstance(request, dict):
        raise GameReviewError(f"request は dict が必要です: {type(request).__name__}")
    extra = sorted(set(request.keys()) - _ALLOWED_REQUEST_KEYS)
    if extra:
        raise GameReviewError(f"request に未知のキーがあります: {extra}")
    if "mode" in request and request["mode"] not in ("game", "film"):
        raise GameReviewError(f"request.mode は 'game' または 'film' が必要です: {request['mode']!r}")
    validate_params(
        frames=request.get("frames"),
        fps=request.get("fps"),
        seconds=request.get("seconds"),
    )
    if "save_resume" in request and not isinstance(request["save_resume"], bool):
        raise GameReviewError(f"request.save_resume は bool が必要です: {request['save_resume']!r}")
    return dict(request)


def _extract_duration_s(text: str) -> float | None:
    m = re.search(r"(\d+(?:\.\d+)?)\s*秒", text)
    if not m:
        return None
    val = float(m.group(1))
    return val if math.isfinite(val) and val > 0.0 else None


def classify_intent(
    intent_text: str,
    request: dict[str, Any] | None = None,
    mode: str | None = None,
) -> dict[str, Any]:
    """日本語依頼を game / film に分類し、明示指定・根拠語・仮定を分離して返す。"""
    if not isinstance(intent_text, str):
        raise GameReviewError(f"intent_text は文字列が必要です: {type(intent_text).__name__}")
    req = validate_request(request)
    if mode is not None and mode not in ("game", "film"):
        raise GameReviewError(f"mode は 'game' または 'film' が必要です: {mode!r}")

    req_mode = req.get("mode")
    if mode is not None and req_mode is not None and mode != req_mode:
        raise GameReviewError(f"用途が矛盾しています: mode={mode!r} vs request.mode={req_mode!r}")

    explicit_mode = mode if mode is not None else req_mode
    lowered = intent_text.lower()
    game_hits = [kw for kw in _GAME_KEYWORDS if kw in lowered]
    film_hits = [kw for kw in _FILM_KEYWORDS if kw in lowered]
    detected_sec = _extract_duration_s(intent_text)

    assumptions: list[str] = []
    conflicts: list[str] = []
    overridden = False

    if explicit_mode is not None:
        chosen = explicit_mode
        if explicit_mode == "game" and film_hits and not game_hits:
            overridden = True
            conflicts.append(f"本文は映像寄り（根拠語: {film_hits}）だが明示指定 game を優先")
        elif explicit_mode == "film" and game_hits and not film_hits:
            overridden = True
            conflicts.append(f"本文はゲーム寄り（根拠語: {game_hits}）だが明示指定 film を優先")
    else:
        g_score = len(game_hits)
        f_score = len(film_hits)
        if g_score == 0 and f_score == 0:
            raise GameReviewError(
                "依頼文からゲーム実時間／映像用途を判別できません。"
                "操作・探索・当たり判定・負荷、または映像・動画・尺などの語を含めるか mode を明示してください。"
            )
        if g_score > f_score:
            chosen = "game"
            if f_score > 0:
                conflicts.append(f"映像関連語も含む（{film_hits}）が、ゲーム関連語が優勢のため game を選択")
                assumptions.append("操作・負荷検証を優先し、動画尺固定は適用しない")
        elif f_score > g_score:
            chosen = "film"
            if g_score > 0:
                conflicts.append(f"操作関連語も含む（{game_hits}）が、映像関連語が優勢のため film を選択")
                assumptions.append("オフライン映像出力と尺検証を優先する")
        else:
            raise GameReviewError(
                f"ゲーム語（{game_hits}）と映像語（{film_hits}）が同数で曖昧です。mode を明示してください。"
            )

    if chosen == "game":
        if "frames" not in req:
            assumptions.append("既定計測フレーム数は90コマ（60fps固定刻み換算1.5秒）")
        if "save_resume" not in req:
            assumptions.append("F2/F3相当の進行保存・再開チェックを有効化")
    else:
        if "seconds" not in req and detected_sec is None:
            assumptions.append("尺の明示がないため既定2.0秒（軽量基準）で検証")
        elif detected_sec is not None and "seconds" not in req:
            assumptions.append(f"本文の '{detected_sec:g}秒' を目標尺として記録（軽量基準測定とは別管理）")

    return {
        "mode": chosen,
        "intent": intent_text,
        "explicit_mode": explicit_mode,
        "overridden": overridden,
        "evidence": {
            "game_hits": game_hits,
            "film_hits": film_hits,
        },
        "detected_duration_s": detected_sec,
        "conflicts": conflicts,
        "assumptions": assumptions,
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_shared_assets(project_path: str | Path) -> dict[str, Any]:
    """作品フォルダの共通素材ファイルと SHA-256 を決定論順で収集する。"""
    proj_file, raw = resolve_project_file(project_path)
    proj_dir = proj_file.parent
    candidates: set[Path] = {proj_file}

    # project.json が参照するローカル相対パスを収集
    def _walk(obj: Any) -> None:
        if isinstance(obj, str):
            if obj and not obj.startswith(("http://", "https://")) and ("/" in obj or "\\" in obj or "." in obj):
                cand = (proj_dir / obj).resolve()
                try:
                    cand.relative_to(proj_dir)
                except ValueError:
                    return
                if cand.is_file():
                    candidates.add(cand)
        elif isinstance(obj, dict):
            for v in obj.values():
                _walk(v)
        elif isinstance(obj, list):
            for v in obj:
                _walk(v)

    _walk(raw)

    # 代表的な資産サブディレクトリも読取専用でスキャン
    for sub in ("models", "face", "design", "sounds", "lighting", "vfx", "textures"):
        sd = proj_dir / sub
        if sd.is_dir():
            for fp in sorted(sd.rglob("*")):
                if fp.is_file() and "__pycache__" not in fp.parts:
                    candidates.add(fp.resolve())

    files: list[dict[str, Any]] = []
    agg = hashlib.sha256()
    total_bytes = 0
    for fp in sorted(candidates, key=lambda x: x.relative_to(proj_dir).as_posix()):
        rel = fp.relative_to(proj_dir).as_posix()
        digest = _sha256_file(fp)
        sz = fp.stat().st_size
        total_bytes += sz
        agg.update(f"{rel}:{digest}\n".encode("utf-8"))
        files.append({"path": rel, "sha256": digest, "bytes": sz})

    return {
        "project_file": str(proj_file),
        "project_dir": str(proj_dir),
        "count": len(files),
        "total_bytes": total_bytes,
        "asset_digest": agg.hexdigest(),
        "files": files,
    }


def check_os_prerequisites(mode: str) -> dict[str, Any]:
    """現在OSでの実行前提を読取専用で確認する。"""
    if mode not in ("game", "film"):
        raise GameReviewError(f"mode は 'game' または 'film' が必要です: {mode!r}")
    is_win = sys.platform == "win32"
    render_env = os.environ.get("HALO_RENDER", "d3d11" if is_win else "sdl")
    mods = {m: importlib.util.find_spec(m) is not None for m in ("numpy", "scipy", "PIL", "halo.play", "halo.stage")}
    return {
        "os": platform.system() or "Unknown",
        "platform": sys.platform,
        "python": platform.python_version(),
        "render_backend": render_env,
        "modules": mods,
        "ready": all(mods.values()),
        "notes": [] if is_win else ["非Windows環境では HALO_RENDER=sdl を自動利用"],
    }


def build_plan(
    project_path: str | Path,
    intent: str,
    *,
    mode: str | None = None,
    request: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """依頼意図に応じて game / film の工程表・優先検査・除外理由を構築する。"""
    assets = collect_shared_assets(project_path)
    cls_info = classify_intent(intent, request=request, mode=mode)
    chosen = cls_info["mode"]
    req = validate_request(request)

    if chosen == "game":
        priority = list(GAME_PRIORITY)
        steps = list(GAME_STEPS)
        excluded = [{"step": s, "reason": r} for s, r in _EXCLUDE_REASON_FOR_GAME.items()]
    else:
        priority = list(FILM_PRIORITY)
        steps = list(FILM_STEPS)
        excluded = [{"step": s, "reason": r} for s, r in _EXCLUDE_REASON_FOR_FILM.items()]

    return {
        "schema_version": 1,
        "project_file": assets["project_file"],
        "mode": chosen,
        "priority": priority,
        "steps": [{"id": s, "description": _STEP_DESC[s]} for s in steps],
        "step_ids": steps,
        "excluded_steps": excluded,
        "classification": cls_info,
        "request": req,
        "shared_assets": assets,
        "prerequisites": check_os_prerequisites(chosen),
        "assumptions": list(cls_info["assumptions"]),
    }
