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
DEFAULT_VERSION = "1.1.0.0"
_VERSION_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)\.(\d+)$")
_ROOT = Path(__file__).resolve().parents[1]

VERSION_RULES: dict[str, Any] = {
    "format": VERSION_FORMAT,
    "major_requires_lida_approval": True,
    "digits": {
        "major": {
            "position": 1,
            "example": "X.0.0.0",
            "en": "Breaking architectural/schema changes or commercial license generation shift (v1 -> v2). Resets minor/patch/build to 0. REQUIRES explicit approval from Lida.",
            "ja": "破壊的変更または商用ライセンス世代移行（v1 -> v2）。下位3桁を 0 にリセット。Lida本人の明示的な許可が必須。",
            "zh": "破坏性架构变更或商用许可证世代迁移（v1 -> v2）。后三位重置为 0。必须获得 Lida 本人的明确批准。",
            "requires_lida_approval": True,
        },
        "minor": {
            "position": 2,
            "example": "1.X.0.0",
            "en": "Backward-compatible new features, CLI commands, Studio features, options, templates, or languages. Resets patch/build to 0.",
            "ja": "後方互換の新機能・CLIコマンド・Studio機能・設定項目・テンプレート・言語追加。下位2桁を 0 にリセット。",
            "zh": "向后兼容的新功能、CLI 命令、Studio 功能、配置项、模板或语言支持。后两位重置为 0。",
            "requires_lida_approval": False,
        },
        "patch": {
            "position": 3,
            "example": "1.0.X.0",
            "en": "Backward-compatible bug fixes, mesh/contact fixes, performance improvements, UI/i18n/error improvements. Resets build to 0.",
            "ja": "後方互換の不具合修正・網目や接触修正・高速化・UI/多言語/エラー改善。最下位桁を 0 にリセット。",
            "zh": "向后兼容的缺陷修复、网格/接触修正、性能优化以及 UI/多语言/错误提示改进。最末位重置为 0。",
            "requires_lida_approval": False,
        },
        "build": {
            "position": 4,
            "example": "1.0.0.X",
            "en": "Binary/shader rebuilds, doc/license/sample adjustments, or repackaging with no behavioral change.",
            "ja": "挙動変更のないバイナリ/シェーダー再ビルド、ドキュメント/ライセンス/サンプル調整、再パッケージング。",
            "zh": "不改变行为的二进制/着色器重建、文档/许可证/示例调整或重新打包。",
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
