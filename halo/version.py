# Copyright (c) 2026-2027 Lida
"""4-digit semantic versioning (`MAJOR.MINOR.PATCH.BUILD`) for LidaHaloEngine.

Single source of truth: repository root `VERSION` file (default fallback: `"1.0.0.0"`).
1st digit (`MAJOR`) changes are strictly locked and require explicit permission from Lida.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

VERSION_FORMAT = "MAJOR.MINOR.PATCH.BUILD"
DEFAULT_VERSION = "1.2.0.2"
_VERSION_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)\.(\d+)$")
_ROOT = Path(__file__).resolve().parents[1]

VERSION_RULES: dict[str, Any] = {
    "format": VERSION_FORMAT,
    "major_requires_lida_approval": True,
    "digits": {
        "major": {
            "position": 1,
            "example": "X.0.0.0",
            "en": "Major overhaul, breaking architectural/schema changes, or commercial license generation shift (v1 -> v2). Resets minor/patch/build to 0. REQUIRES explicit approval from Lida.",
            "ja": "大型刷新・破壊的変更または商用ライセンス世代移行（v1 -> v2）。下位3桁を 0 にリセット。Lida本人の明示的な許可が必須。",
            "zh": "大型升级、破坏性架构/结构变更或商用许可证世代迁移（v1 -> v2）。后三位重置为 0。必须获得 Lida 本人的明确批准。",
            "requires_lida_approval": True,
        },
        "minor": {
            "position": 2,
            "example": "1.X.0.0",
            "en": "Adding minor brand-new features (e.g., new languages, a brand-new studio, or a new standalone subsystem/feature). Resets patch/build to 0.",
            "ja": "軽微な「新規機能」の追加（新言語、まったく新しいスタジオ、新しい独立機能の追加など）。下位2桁を 0 にリセット。",
            "zh": "新增轻量级“全新功能”（如新语言、全新工作室或新的独立功能/子系统）。后两位重置为 0。",
            "requires_lida_approval": False,
        },
        "patch": {
            "position": 3,
            "example": "1.2.X.0",
            "en": "Updates, enhancements, UI/CLI integrations, performance improvements, or bug fixes to existing features. Resets build to 0.",
            "ja": "既存機能の更新・改良・UI/CLI統合・性能改善・不具合修正。最下位桁を 0 にリセット。",
            "zh": "现有功能的更新、改进、UI/CLI 整合、性能优化或缺陷修复。最末位重置为 0。",
            "requires_lida_approval": False,
        },
        "build": {
            "position": 4,
            "example": "1.2.0.X",
            "en": "Micro-fixes, binary/shader rebuilds, text/URL/doc/license tweaks, or ZIP repackaging with no feature changes.",
            "ja": "細かな修正・バイナリ/シェーダー再ビルド・文言/URL/ドキュメント/ライセンス表記の微修正・ZIP再梱包。",
            "zh": "细微修复、二进制/着色器重建、文案/URL/文档/许可证微调或 ZIP 重新打包（无功能变更）。",
            "requires_lida_approval": False,
        },
    },
}


def parse_version(text: str) -> tuple[int, int, int, int]:
    """Validate and parse a 4-digit `MAJOR.MINOR.PATCH.BUILD` string."""
    raw = str(text or "").strip()
    m = _VERSION_RE.match(raw)
    if not m:
        raise ValueError(
            f"Invalid version format {text!r}; expected 4-digit {VERSION_FORMAT} (e.g. 1.0.0.0) / "
            f"バージョン形式が不正です（{VERSION_FORMAT} の4桁で指定してください）"
        )
    return tuple(int(g) for g in m.groups())  # type: ignore[return-value]


def format_version(parts: tuple[int, int, int, int]) -> str:
    """Format a 4-tuple of non-negative ints as `MAJOR.MINOR.PATCH.BUILD`."""
    if len(parts) != 4 or any(type(x) is not int or x < 0 for x in parts):
        raise ValueError(
            f"Version parts must be 4 non-negative integers, got {parts!r}"
        )
    return f"{parts[0]}.{parts[1]}.{parts[2]}.{parts[3]}"


def read_version(root: str | Path | None = None) -> str:
    """Read and validate root `VERSION` file (falls back to `DEFAULT_VERSION` if absent)."""
    base = Path(root) if root is not None else _ROOT
    vfile = base / "VERSION"
    if not vfile.is_file():
        return DEFAULT_VERSION
    text = vfile.read_text(encoding="utf-8-sig").strip()
    return format_version(parse_version(text))


def info(root: str | Path | None = None) -> dict[str, Any]:
    """Return structured JSON-serializable version metadata."""
    ver = read_version(root=root)
    major, minor, patch, build = parse_version(ver)
    return {
        "version": ver,
        "major": major,
        "minor": minor,
        "patch": patch,
        "build": build,
        "format": VERSION_FORMAT,
        "major_requires_lida_approval": True,
        "rules": VERSION_RULES,
    }


__version__ = read_version()
