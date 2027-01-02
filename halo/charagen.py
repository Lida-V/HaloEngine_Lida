# Copyright (c) 2026-2027 Lida
"""手続き型キャラクター自動生成（彫刻済みリダ素体 lida_base 専用・クラシックトゥーン固定）。

Procedural character generator using ONLY `lida_base` (the sculpted body & face base baked from canonical `projects/lida`).

HARD RIGHTS/SECURITY POLICY:
  - Allowed base body ONLY: `lida_base` (aliases: `default`, `detail`, `standard`).
    Stature profiles (`small` / `petite` / `tall`) are applied on top of `lida_base`.
  - Strictly blocks `lida_face` (internal assembly input for canonical `projects/lida`),
    `lida`, `lida_head`, `lida_look`, ALL scrapped `std_*` bases, and `elyse*`.
  - Strictly blocks Lida's outfit (`gown`, `gown_*`, `projects/lida/models`, `dress.py`, `"lida"` outfit),
    Lida's wings (`wings.on=True`, `crown.head_wings=True`, `crown.tiara=True`, `deco.json`),
    and Lida's hair (`lida`, `lida.json`, `chart="lida"`).
  - Enforces the classic previous toon shader (`look.preset="toon"`, `bloom=0.0`, `shade_depth=0.45`,
    `shade_soft=0.03`, `outline_mm=0.9`). Lida's `luster.json` / `gloss` shader is strictly disabled.

CLI:
  python -m halo charagen --list
  python -m halo charagen ../LidaHaloProjects/my_hero --preset athletic --base tall --seed 42
  python -m halo charagen ../LidaHaloProjects/my_hero --poly low --hair bob --outfit casual --preview
  python -m halo charagen ../LidaHaloProjects/crowd --poly crowd --count 5 --seed 10
  python -m halo charagen ../LidaHaloProjects/hero --max-tris 140000 --morph waist=0.35 hips=0.2 --glb out.glb --sliders
"""
from __future__ import annotations

import colorsys
import json
import random
import re
import unicodedata
from pathlib import Path
from typing import Any

from .body import morph as _morph
from .core.geom import ROOT
from .core import projects as _projects

# ---------------------------------------------------------------------------
# i18n helper
# ---------------------------------------------------------------------------


def _i18n():
    try:
        from . import i18n as _m
        return _m
    except Exception:
        return None


def _get_lang() -> str:
    m = _i18n()
    return m.get_lang() if m is not None and hasattr(m, "get_lang") else "ja"


def _is_en() -> bool:
    return _get_lang() == "en"


def _t(ja: str, en: str, zh: str | None = None, **fmt: Any) -> str:
    m = _i18n()
    if m is not None and hasattr(m, "t"):
        return m.t(ja, en=en, zh=zh, **fmt)
    lang = _get_lang()
    text = en if lang == "en" else (zh if lang == "zh" and zh is not None else ja)
    return text.format(**fmt) if fmt else text


def _bilingual(ja: str, en: str, zh: str | None = None) -> str:
    lang = _get_lang()
    if lang == "zh" and zh:
        return f"{zh} / {en}"
    return f"{en} / {ja}"


# ---------------------------------------------------------------------------
# Constants, LOD Tiers & Strict Allow/Block Lists
# ---------------------------------------------------------------------------

ALLOWED_BASE_IDS: frozenset[str] = frozenset({"lida_base"})

BASE_ALIASES: dict[str, str] = {
    "lida_base": "lida_base",
    "default": "lida_base",
    "detail": "lida_base",
    "standard": "lida_base",
}

# Stature profiles built on top of `lida_base`
STATURE_ALIASES: dict[str, dict[str, Any]] = {
    "small": {
        "height": (1.42, 1.50),
        "default_height": 1.46,
        "morph_bias": {"leg_length": -0.22, "shoulders": -0.14, "bust": -0.16, "hips": -0.08},
    },
    "petite": {
        "height": (1.42, 1.50),
        "default_height": 1.46,
        "morph_bias": {"leg_length": -0.22, "shoulders": -0.14, "bust": -0.16, "hips": -0.08},
    },
    "tall": {
        "height": (1.70, 1.80),
        "default_height": 1.74,
        "morph_bias": {"leg_length": 0.25, "shoulders": 0.08, "waist": 0.10},
    },
}

HEIGHT_MIN = 1.35
HEIGHT_MAX = 1.92

CLASSIC_TOON_LOOK: dict[str, Any] = {
    "preset": "toon",
    "bloom": 0.0,
    "shade_depth": 0.45,
    "shade_soft": 0.03,
    "outline_mm": 0.9,
}

# 5-tier LOD configuration on single `lida_base` (pure Python/NumPy/SciPy slim.npz — no meshoptimizer needed)
POLY_TIERS: tuple[str, ...] = ("crowd", "low", "medium", "high", "ultra")
POLY_CONFIG: dict[str, dict[str, Any]] = {
    "crowd": {
        "base": "lida_base",
        "force_base": True,
        "slim_tol_mm": 2.2,
        "target_tris": (120_000, 190_000),
        "est_tris": 185_000,
        "hair_strands": (12, 12),
        "pleats": (4, 4),
        "sleeve": "none",
        "socks": "none",
        "boots": "short",
        "allow_template_hair": False,
        "auto_hairs": ("bob", "ponytail"),
        "auto_outfits": ("bodysuit", "casual"),
        "thin": {"cloth": 2.2, "fine": 1.4, "hidden": 3.0},
        "label_en": "Crowd (lida_base + 2.2mm slim.npz, Head/Hand protected)",
        "label_ja": "群衆 (lida_base + 2.2mm slim.npz削減, 顔・手保護)",
    },
    "low": {
        "base": "lida_base",
        "force_base": True,
        "slim_tol_mm": 1.3,
        "target_tris": (140_000, 215_000),
        "est_tris": 210_000,
        "hair_strands": (12, 16),
        "pleats": (6, 10),
        "sleeve": "short",
        "socks": "knee",
        "boots": "short",
        "allow_template_hair": False,
        "auto_hairs": ("bob", "ponytail", "twintail"),
        "auto_outfits": ("bodysuit", "dress", "casual"),
        "thin": {"cloth": 1.3, "fine": 0.9, "hidden": 2.5},
        "label_en": "Low (lida_base + 1.3mm slim.npz, Head/Hand protected)",
        "label_ja": "軽量 (lida_base + 1.3mm slim.npz削減, 顔・手保護)",
    },
    "medium": {
        "base": "lida_base",
        "force_base": True,
        "slim_tol_mm": 0.6,
        "target_tris": (165_000, 240_000),
        "est_tris": 235_000,
        "hair_strands": (20, 28),
        "pleats": (10, 16),
        "sleeve": None,
        "socks": None,
        "boots": None,
        "allow_template_hair": True,
        "auto_hairs": None,
        "auto_outfits": None,
        "thin": {"cloth": 0.6, "fine": 0.4, "hidden": 1.5},
        "label_en": "Medium (lida_base + 0.6mm slim.npz, Head/Hand protected)",
        "label_ja": "中量 (lida_base + 0.6mm slim.npz削減, 顔・手保護)",
    },
    "high": {
        "base": "lida_base",
        "force_base": False,
        "slim_tol_mm": None,
        "target_tris": (220_000, 275_000),
        "est_tris": 265_000,
        "hair_strands": (28, 38),
        "pleats": (14, 24),
        "sleeve": None,
        "socks": None,
        "boots": None,
        "allow_template_hair": True,
        "auto_hairs": None,
        "auto_outfits": None,
        "thin": {"cloth": 0.3, "fine": 0.2, "hidden": 0.8},
        "label_en": "High (lida_base default, light template thin)",
        "label_ja": "高品質 (lida_base 既定, 軽削減)",
    },
    "ultra": {
        "base": "lida_base",
        "force_base": False,
        "slim_tol_mm": None,
        "target_tris": (250_000, 320_000),
        "est_tris": 295_000,
        "hair_strands": (34, 48),
        "pleats": (20, 32),
        "sleeve": None,
        "socks": None,
        "boots": None,
        "allow_template_hair": True,
        "auto_hairs": None,
        "auto_outfits": None,
        "thin": None,
        "label_en": "Ultra (film quality, lida_base, no thin)",
        "label_ja": "最高品質 (映像向け, lida_base, 削減なし)",
    },
}

PRESETS: tuple[str, ...] = (
    "random",
    "balanced",
    "slender",
    "athletic",
    "petite",
    "tall_model",
    "curvy",
    "cool",
    "energetic",
    "classic",
)

PARAMETRIC_HAIRS: tuple[str, ...] = ("long", "bob", "twintail", "ponytail", "none")

HAIR_TEMPLATE_ALIASES: dict[str, str] = {
    "short_bob": "ショートボブ",
    "wolf_cut": "ウルフ",
    "mash_short": "マッシュショート",
    "center_part_long": "センター分けロング",
    "soft_wave": "ゆるふわウェーブ",
    "hime_cut": "姫カット",
    "one_eye_long": "片目隠しロング",
    "flicked_medium": "外ハネミディアム",
    "ponytail_tpl": "ポニーテール",
    "side_tail": "サイドテール",
    "half_up": "ハーフアップ",
    "low_chignon": "ローシニヨン",
    "twintail_tpl": "ツインテール",
    "drill_twin": "縦ロールツイン",
    "twin_buns": "ツイン団子",
    "twin_braids": "三つ編みおさげ",
}
HAIR_TEMPLATE_JA_TO_EN: dict[str, str] = {v: k for k, v in HAIR_TEMPLATE_ALIASES.items()}

PARAMETRIC_OUTFITS: tuple[str, ...] = ("dress", "bodysuit", "none")

OUTFIT_TEMPLATE_ALIASES: dict[str, str] = {
    "casual": "普段着",
    "travel": "旅装",
    "blouse": "ブラウス",
    "kimono": "着物",
}
OUTFIT_TEMPLATE_JA_TO_EN: dict[str, str] = {v: k for k, v in OUTFIT_TEMPLATE_ALIASES.items()}

MORPH_KEYS: tuple[str, ...] = tuple(s.key for s in _morph.SLIDERS)
DIALOG_MORPH_KEYS: tuple[str, ...] = (
    "weight",
    "muscle",
    "shoulders",
    "waist",
    "hips",
    "bust",
    "thighs",
    "leg_length",
)
MORPH_LABELS_EN: dict[str, str] = {
    "weight": "Weight",
    "muscle": "Muscle",
    "shoulders": "Shoulders",
    "torso": "Torso",
    "waist": "Waist",
    "hips": "Hips",
    "seat": "Seat",
    "thighs": "Thighs",
    "calves": "Calves",
    "arms": "Arms",
    "leg_length": "Leg Length",
    "bust": "Bust",
    "bust_height": "Bust Height",
    "bust_gap": "Bust Gap",
}

BLOCKED_ITEMS: dict[str, list[str]] = {
    "bases": ["lida_face", "lida", "lida_head", "lida_look", "std_full", "std_full_small", "std_full_tall", "std_body*", "std_face*", "elyse", "elyse_body63"],
    "outfits": ["gown", "gown_*", "projects/lida/models", "dress.py", "lida"],
    "accessories": ["wings (wings.on=true)", "head_wings (crown.head_wings=true)", "tiara (crown.tiara=true)", "deco.json"],
    "hairs": ["lida", "lida.json", "chart=lida"],
    "shaders": ["luster.json", "gloss"],
}

_FORBIDDEN_REF_RE = re.compile(
    r"(?:projects[/\\]lida|dress\.py|deco\.json|luster\.json|gown_|"
    r"(?:^|[^a-z0-9])(?:lida|elyse|gown|head_wings|std_full|std_body|std_face|std_full_small|std_full_tall)(?:$|[^a-z0-9]))",
    re.IGNORECASE,
)
_FORBIDDEN_MODEL_RE = re.compile(
    r"(?:projects[/\\]lida|dress\.py|deco\.json|luster\.json|gown_|"
    r"(?:^|[^a-z0-9])(?:lida|elyse|gown|head_wings|tiara|wing|wings|feather|feathers)(?:$|[^a-z0-9]))",
    re.IGNORECASE,
)
_SAFE_PROJECT_NAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


# ---------------------------------------------------------------------------
# Color helpers
# ---------------------------------------------------------------------------


def _hex(r: float, g: float, b: float) -> str:
    return "#{:02x}{:02x}{:02x}".format(
        int(round(max(0.0, min(1.0, r)) * 255)),
        int(round(max(0.0, min(1.0, g)) * 255)),
        int(round(max(0.0, min(1.0, b)) * 255)),
    )


def _hsl(h: float, s: float, l: float) -> str:
    r, g, b = colorsys.hls_to_rgb(h % 1.0, max(0.0, min(1.0, l)), max(0.0, min(1.0, s)))
    return _hex(r, g, b)


def _rgb01(hx: str) -> tuple[float, float, float]:
    s = hx.lstrip("#")
    return tuple(int(s[i : i + 2], 16) / 255.0 for i in (0, 2, 4))


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def _r(v: float, digits: int = 3) -> float:
    return round(float(v), digits)


def _sanitize_project_name(name: str) -> str:
    clean = _SAFE_PROJECT_NAME_RE.sub("_", str(name or "").strip()).rstrip(" .")
    if not clean or clean in (".", ".."):
        clean = "charagen_character"
    normalized = unicodedata.normalize("NFKC", clean).casefold()
    if _FORBIDDEN_REF_RE.search(normalized) or any(x in normalized for x in ("リダ", "りだ", "エリース")):
        raise ValueError(
            _bilingual(
                f"作品名「{name}」に禁止語（lida/elyse/std_*/gown/wings 等）を含めることはできません",
                f"Project name '{name}' cannot contain blocked identifiers (lida/elyse/std_*/gown/wings, etc.)",
            )
        )
    return clean


# ---------------------------------------------------------------------------
# Hard Security / Rights Validation
# ---------------------------------------------------------------------------


def _select_poly_for_budget(max_tris: int) -> str:
    budget = int(max_tris)
    if budget < 10_000:
        raise ValueError(
            _bilingual(
                f"--max-tris は 10000 以上を指定してください（指定: {budget}）",
                f"--max-tris must be >= 10000 (got {budget})",
            )
        )
    chosen = "crowd"
    for tier in POLY_TIERS:
        if POLY_CONFIG[tier]["est_tris"] <= budget:
            chosen = tier
    return chosen


def resolve_base(base: str | None, *, poly: str = "high") -> tuple[str, str | None]:
    """Resolve base and optional stature profile.

    Returns ("lida_base", stature_key_or_None). Strictly accepts ONLY `lida_base`
    and rejects `lida_face`, `lida`, `lida_head`, `lida_look`, `std_*`, and `elyse*`.
    """
    if base is None:
        return ("lida_base", None)
    raw = str(base).strip()
    low = raw.lower()
    if low.startswith("std_") or low in ("std", "stdbody", "stdface", "stdfull"):
        raise ValueError(
            _bilingual(
                f"素体「{raw}」は廃止されたため手続き型キャラクター生成では使用できません。"
                f"使用可能: lida_base (default/detail/standard), 身長プロファイル small/tall",
                f"Scrapped base '{raw}' is strictly forbidden in procedural character generation. "
                f"Allowed: lida_base (default/detail/standard), stature profiles small/tall",
            )
        )
    if low == "lida_face":
        raise ValueError(
            _bilingual(
                "素体「lida_face」は完成版リダ組立て用の中間入力のため charagen では禁止されています。"
                "彫刻済みボディ付きの「lida_base」を使用するか --base を省略してください",
                "Base 'lida_face' is an internal assembly input for canonical projects/lida and is blocked in charagen. "
                "Use 'lida_base' (sculpted body & face base) or omit --base",
            )
        )
    if low in ("lida", "light", "game", "lowpoly", "elyse", "lida_head", "lida_look") or low.startswith("elyse") or "elyse" in low:
        raise ValueError(
            _bilingual(
                f"素体「{raw}」は廃止・禁止されたため手続き型キャラクター生成では使用できません。"
                f"使用可能: lida_base のみ（軽量化は --poly crowd/low/medium で自動実施）",
                f"Base model '{raw}' is strictly forbidden in procedural character generation. "
                f"Allowed base only: lida_base (use --poly crowd/low/medium for low-poly LOD)",
            )
        )
    if low in STATURE_ALIASES:
        stature = "small" if low in ("small", "petite") else "tall"
        return ("lida_base", stature)
    if low in BASE_ALIASES:
        return ("lida_base", None)
    raise ValueError(
        _bilingual(
            f"未対応または禁止されている素体「{raw}」です。"
            f"使用可能: lida_base (default/detail/standard), small, tall",
            f"Base model '{raw}' is disallowed or unknown. "
            f"Allowed: lida_base (default/detail/standard), small, tall",
        )
    )


def resolve_hair(hair: str | None, chart: str | None = None) -> tuple[str, str]:
    """Return (kind, value) where kind is 'auto', 'parametric', or 'template'."""
    if chart is not None:
        c_raw = str(chart).strip()
        c_low = c_raw.lower()
        if "lida" in c_low or "elyse" in c_low or c_low.endswith("lida.json"):
            raise ValueError(
                _bilingual(
                    f"髪の設計図「{c_raw}」は手続き型キャラクター生成では禁止されています",
                    f"Hair chart '{c_raw}' is strictly forbidden in procedural character generation",
                )
            )
        raise ValueError(
            _bilingual(
                f"任意の髪設計図（chart={c_raw!r}）は使用できません。標準スタイルまたは16種の汎用テンプレートのみ使用できます",
                f"Custom hair chart '{c_raw}' is not allowed. Use parametric styles or the 16 generic templates only",
            )
        )
    if hair is None:
        return ("auto", "")
    raw = str(hair).strip()
    low = raw.lower()
    if not raw or low == "auto":
        return ("auto", "")
    if "lida" in low or "elyse" in low or low == "lida.json":
        raise ValueError(
            _bilingual(
                f"髪型「{raw}」は手続き型キャラクター生成では禁止されています（リダの髪型は使用不可）",
                f"Hair '{raw}' is strictly forbidden in procedural character generation (Lida's hair is disabled)",
            )
        )
    if low in PARAMETRIC_HAIRS:
        return ("parametric", low)
    if low in HAIR_TEMPLATE_ALIASES:
        return ("template", HAIR_TEMPLATE_ALIASES[low])
    if raw in HAIR_TEMPLATE_JA_TO_EN:
        return ("template", raw)
    try:
        from .hair import styles as _hs
        tpl = _hs.find(raw)
        name = tpl.get("name", "")
        if "lida" in name.lower() or "elyse" in name.lower():
            raise ValueError("blocked")
        if name in HAIR_TEMPLATE_JA_TO_EN:
            return ("template", name)
    except ValueError as exc:
        if str(exc) == "blocked":
            raise ValueError(
                _bilingual(f"髪型「{raw}」は禁止されています", f"Hair '{raw}' is strictly forbidden")
            ) from None
    raise ValueError(
        _bilingual(
            f"不明な髪型「{raw}」です。指定可能: {', '.join(PARAMETRIC_HAIRS)}, {', '.join(HAIR_TEMPLATE_ALIASES)}",
            f"Unknown hair style '{raw}'. Allowed: {', '.join(PARAMETRIC_HAIRS)}, {', '.join(HAIR_TEMPLATE_ALIASES)}",
        )
    )


def resolve_outfit(outfit: str | None) -> tuple[str, str]:
    """Return (kind, value) where kind is 'auto', 'parametric', or 'template'."""
    if outfit is None:
        return ("auto", "")
    raw = str(outfit).strip()
    low = raw.lower()
    if not raw or low == "auto":
        return ("auto", "")
    if (
        low == "gown"
        or low.startswith("gown")
        or "gown_" in low
        or "lida" in low
        or "elyse" in low
        or "dress.py" in low
        or "projects/lida" in low.replace("\\", "/")
    ):
        raise ValueError(
            _bilingual(
                f"衣装「{raw}」は手続き型キャラクター生成では禁止されています（リダの衣装・gown は使用不可）",
                f"Outfit '{raw}' is strictly forbidden in procedural character generation (Lida's outfit / gown is disabled)",
            )
        )
    if low in PARAMETRIC_OUTFITS:
        return ("parametric", low)
    if low in OUTFIT_TEMPLATE_ALIASES:
        return ("template", OUTFIT_TEMPLATE_ALIASES[low])
    if raw in OUTFIT_TEMPLATE_JA_TO_EN:
        return ("template", raw)
    raise ValueError(
        _bilingual(
            f"不明な衣装「{raw}」です。指定可能: {', '.join(PARAMETRIC_OUTFITS)}, {', '.join(OUTFIT_TEMPLATE_ALIASES)}",
            f"Unknown outfit '{raw}'. Allowed: {', '.join(PARAMETRIC_OUTFITS)}, {', '.join(OUTFIT_TEMPLATE_ALIASES)}",
        )
    )


def _reject_forbidden_flags(
    *,
    wings: bool = False,
    head_wings: bool = False,
    tiara: bool = False,
    luster: bool = False,
    overrides: dict[str, Any] | None = None,
) -> None:
    if wings:
        raise ValueError(
            _bilingual(
                "背中の羽（wings.on=true）は手続き型キャラクター生成では禁止されています",
                "Wings (wings.on=true) are strictly forbidden in procedural character generation",
            )
        )
    if head_wings:
        raise ValueError(
            _bilingual(
                "頭の小さい羽（crown.head_wings=true）は手続き型キャラクター生成では禁止されています",
                "Head wings (crown.head_wings=true) are strictly forbidden in procedural character generation",
            )
        )
    if tiara:
        raise ValueError(
            _bilingual(
                "ティアラ（crown.tiara=true）は手続き型キャラクター生成では禁止されています",
                "Tiara (crown.tiara=true) is strictly forbidden in procedural character generation",
            )
        )
    if luster:
        raise ValueError(
            _bilingual(
                "手続き型キャラクター生成では luster.json / gloss シェーダーは使用できません（従来のクラシックトゥーン固定）",
                "Lida's luster.json / gloss shader is disabled in procedural character generation (classic toon shader enforced)",
            )
        )
    if overrides:
        _scan_overrides(overrides)


def _scan_overrides(obj: Any, path: str = "overrides") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            ks = str(k)
            kl = ks.lower()
            cur = f"{path}.{ks}"
            if kl.startswith("gown_") or kl in ("gown", "deco.json", "luster.json", "luster"):
                raise ValueError(
                    _bilingual(
                        f"禁止された項目「{cur}」が含まれています（gown / deco.json / luster は使用不可）",
                        f"Forbidden override key '{cur}' detected (gown / deco.json / luster is disabled)",
                    )
                )
            if kl == "chart" and v is not None and "lida" in str(v).lower():
                raise ValueError(
                    _bilingual(f"禁止された髪の設計図「{cur}={v!r}」です", f"Forbidden hair chart '{cur}={v!r}' detected")
                )
            if kl == "wings" and (v is True or (isinstance(v, dict) and v.get("on") is True)):
                raise ValueError(
                    _bilingual(f"禁止された設定「{cur}」（wings.on=true）が含まれています", f"Forbidden setting '{cur}' (wings.on=true) detected")
                )
            if kl == "head_wings" and v is True:
                raise ValueError(
                    _bilingual(f"禁止された設定「{cur}=true」（crown.head_wings）が含まれています", f"Forbidden setting '{cur}=true' (crown.head_wings) detected")
                )
            if kl == "tiara" and v is True:
                raise ValueError(
                    _bilingual(f"禁止された設定「{cur}=true」（crown.tiara）が含まれています", f"Forbidden setting '{cur}=true' (crown.tiara) detected")
                )
            if kl == "base" and v is not None:
                resolve_base(str(v))
            if kl == "outfit" and isinstance(v, dict) and str(v.get("type", "")).lower() == "gown":
                raise ValueError(
                    _bilingual(f"禁止された衣装タイプ「{cur}.type='gown'」が含まれています", f"Forbidden outfit type '{cur}.type=gown' detected")
                )
            if kl == "type" and path.lower().endswith("outfit") and str(v).lower() == "gown":
                raise ValueError(
                    _bilingual(f"禁止された衣装タイプ「{cur}='gown'」が含まれています", f"Forbidden outfit type '{cur}=gown' detected")
                )
            _scan_overrides(v, cur)
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            _scan_overrides(item, f"{path}[{i}]")
    elif isinstance(obj, str):
        if _FORBIDDEN_REF_RE.search(obj):
            raise ValueError(
                _bilingual(f"禁止された参照「{path}={obj!r}」が含まれています", f"Forbidden reference '{path}={obj!r}' detected")
            )


def _scan_strings(obj: Any, path: str, pattern: re.Pattern[str], *, skip_paths: set[str] | None = None) -> None:
    if skip_paths and path in skip_paths:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            ks = str(k)
            kl = ks.lower()
            cur = f"{path}.{ks}"
            if kl.startswith("gown_") or kl in ("gown", "deco.json", "luster.json"):
                raise ValueError(
                    _bilingual(f"生成データに禁止キー「{cur}」が混入しています", f"Forbidden key '{cur}' leaked into procedural output")
                )
            _scan_strings(v, cur, pattern, skip_paths=skip_paths)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            _scan_strings(v, f"{path}[{i}]", pattern, skip_paths=skip_paths)
    elif isinstance(obj, str):
        if pattern.search(obj):
            raise ValueError(
                _bilingual(
                    f"生成データに禁止語「{obj!r}」（{path}）が混入しています",
                    f"Forbidden value '{obj!r}' leaked into procedural output at {path}",
                )
            )


def assert_clean_procedural_spec(spec: dict[str, Any], folder: str | Path | None = None) -> None:
    """Guarantee Lida base only, classic toon shader, and zero leakage of forbidden assets/refs."""
    if not isinstance(spec, dict):
        raise ValueError(_bilingual("spec は dict である必要があります", "spec must be a dict"))

    if "name" in spec:
        _sanitize_project_name(spec["name"])
    ch = spec.get("character")
    if not isinstance(ch, dict):
        raise ValueError(_bilingual("spec.character がありません", "spec.character is missing"))

    if "from" in ch:
        raise ValueError(
            _bilingual(
                "character.from による既存キャラクター参照は使用できません",
                "character.from borrowing is strictly forbidden in procedural generation",
            )
        )

    base = ch.get("base")
    if base not in ALLOWED_BASE_IDS:
        raise ValueError(
            _bilingual(
                f"禁止された素体「{base!r}」が検出されました（lida_base のみ許可）",
                f"Disallowed base '{base!r}' in procedural spec (only lida_base allowed)",
            )
        )

    outfit = ch.get("outfit") or {}
    if isinstance(outfit, dict):
        if str(outfit.get("type", "")).lower() == "gown":
            raise ValueError(
                _bilingual("outfit.type='gown' は手続き型生成で禁止されています", "outfit.type='gown' leaked into procedural spec")
            )
        for k in outfit:
            if str(k).lower().startswith("gown_"):
                raise ValueError(
                    _bilingual(f"outfit に禁止項目 '{k}' が含まれています", f"Forbidden outfit override '{k}' leaked into procedural spec")
                )

    wings = ch.get("wings") or {}
    if isinstance(wings, dict) and wings.get("on"):
        raise ValueError(_bilingual("wings.on=true は禁止されています", "wings.on=true leaked into procedural spec"))

    crown = ch.get("crown") or {}
    if isinstance(crown, dict):
        if crown.get("head_wings"):
            raise ValueError(_bilingual("crown.head_wings=true は禁止されています", "crown.head_wings=true leaked into procedural spec"))
        if crown.get("tiara"):
            raise ValueError(_bilingual("crown.tiara=true は禁止されています", "crown.tiara=true leaked into procedural spec"))

    hair = ch.get("hair") or {}
    if isinstance(hair, dict):
        if str(hair.get("style", "")).lower() == "lida":
            raise ValueError(_bilingual("hair.style='lida' は禁止されています", "hair.style='lida' leaked into procedural spec"))
        chart = hair.get("chart")
        if chart is not None and ("lida" in str(chart).lower() or "elyse" in str(chart).lower()):
            raise ValueError(_bilingual(f"hair.chart='{chart}' は禁止されています", f"hair.chart='{chart}' leaked into procedural spec"))

    look = spec.get("look") or {}
    if isinstance(look, dict):
        if look.get("preset") != "toon":
            raise ValueError(_bilingual("look.preset は 'toon' 固定です", "look.preset must be 'toon'"))
        if float(look.get("bloom", 0.0)) != 0.0:
            raise ValueError(_bilingual("look.bloom は 0.0 固定です（クラシックトゥーン）", "look.bloom must be 0.0 (classic toon shader)"))

    # Scan all string values except the validated character.base ID
    _scan_strings(spec, "spec", _FORBIDDEN_REF_RE, skip_paths={"spec.character.base"})

    if folder is not None:
        root = Path(folder)
        if (root / "deco.json").exists():
            raise ValueError(
                _bilingual(
                    "手続き型生成フォルダに deco.json（羽・冠飾り）を置くことはできません",
                    "deco.json (wings/crown decorations) must not exist in procedural character output",
                )
            )
        if (root / "luster.json").exists():
            raise ValueError(
                _bilingual(
                    "手続き型生成フォルダに luster.json（glossシェーダー）を置くことはできません",
                    "luster.json (gloss shader) must not exist in procedural character output",
                )
            )
        for fname in ("project.json", "hair.json", "morph.json", "edits.json"):
            fpath = root / fname
            if fpath.is_file():
                text = fpath.read_text(encoding="utf-8-sig")
                if fname == "project.json":
                    parsed = json.loads(text)
                    _scan_strings(parsed, fname, _FORBIDDEN_REF_RE, skip_paths={"project.json.character.base"})
                else:
                    if _FORBIDDEN_REF_RE.search(text):
                        raise ValueError(
                            _bilingual(f"{fname} に禁止語が混入しています", f"Forbidden identifier leaked into {fname}")
                        )
        models_dir = root / "models"
        if models_dir.is_dir():
            for mf in sorted(models_dir.glob("*.json")):
                text = mf.read_text(encoding="utf-8-sig")
                if _FORBIDDEN_MODEL_RE.search(text):
                    raise ValueError(
                        _bilingual(f"models/{mf.name} に禁止語が混入しています", f"Forbidden identifier leaked into models/{mf.name}")
                    )


# ---------------------------------------------------------------------------
# Procedural Presets & Generators
# ---------------------------------------------------------------------------

_PRESET_CONFIG: dict[str, dict[str, Any]] = {
    "balanced": {
        "height": (1.56, 1.64),
        "body": dict(bust=(0.95, 1.05), legs=(0.96, 1.04), arms=(0.95, 1.04), shoulder_width=(0.97, 1.03), waist_width=(0.96, 1.03), hip_width=(0.97, 1.04)),
        "morph": dict(weight=(-0.08, 0.08), muscle=(-0.08, 0.10), shoulders=(-0.06, 0.06), torso=(-0.06, 0.06), waist=(0.05, 0.22), hips=(-0.05, 0.10), seat=(0.0, 0.15), thighs=(-0.06, 0.08), calves=(-0.06, 0.06), arms=(-0.06, 0.06), leg_length=(-0.05, 0.10), bust=(-0.08, 0.12), bust_height=(-0.08, 0.10), bust_gap=(-0.08, 0.08)),
        "face_tilt": (-2.0, 2.5),
        "eye_scale": (0.98, 1.06),
        "hairs": ("long", "bob", "soft_wave", "flicked_medium", "half_up"),
        "outfits": ("dress", "casual", "blouse"),
    },
    "slender": {
        "height": (1.64, 1.74),
        "body": dict(bust=(0.82, 0.96), legs=(0.86, 0.94), arms=(0.85, 0.94), shoulder_width=(0.91, 0.98), waist_width=(0.88, 0.95), hip_width=(0.90, 0.98)),
        "morph": dict(weight=(-0.45, -0.22), muscle=(-0.15, 0.05), shoulders=(-0.22, -0.05), torso=(-0.28, -0.10), waist=(0.15, 0.35), hips=(-0.25, -0.05), seat=(-0.15, 0.05), thighs=(-0.38, -0.15), calves=(-0.32, -0.12), arms=(-0.35, -0.12), leg_length=(0.15, 0.38), bust=(-0.28, -0.05), bust_height=(0.05, 0.20), bust_gap=(-0.10, 0.10)),
        "face_tilt": (-1.5, 4.0),
        "eye_scale": (0.95, 1.03),
        "hairs": ("center_part_long", "hime_cut", "one_eye_long", "long", "low_chignon"),
        "outfits": ("dress", "blouse", "casual"),
    },
    "athletic": {
        "height": (1.62, 1.72),
        "body": dict(bust=(0.92, 1.06), legs=(1.02, 1.12), arms=(1.02, 1.12), shoulder_width=(1.04, 1.12), waist_width=(0.94, 1.02), hip_width=(0.96, 1.04)),
        "morph": dict(weight=(-0.18, 0.05), muscle=(0.35, 0.65), shoulders=(0.20, 0.42), torso=(0.08, 0.25), waist=(0.10, 0.28), hips=(-0.05, 0.15), seat=(0.12, 0.32), thighs=(0.15, 0.36), calves=(0.15, 0.35), arms=(0.15, 0.35), leg_length=(0.08, 0.28), bust=(-0.15, 0.10), bust_height=(0.08, 0.25), bust_gap=(0.0, 0.15)),
        "face_tilt": (0.5, 4.5),
        "eye_scale": (0.94, 1.02),
        "hairs": ("ponytail", "wolf_cut", "short_bob", "mash_short", "side_tail"),
        "outfits": ("bodysuit", "travel", "casual"),
    },
    "petite": {
        "height": (1.38, 1.49),
        "body": dict(bust=(0.76, 0.92), legs=(0.92, 1.02), arms=(0.90, 0.98), shoulder_width=(0.88, 0.96), waist_width=(0.94, 1.04), hip_width=(0.90, 0.98)),
        "morph": dict(weight=(-0.22, 0.02), muscle=(-0.25, -0.05), shoulders=(-0.32, -0.10), torso=(-0.18, 0.02), waist=(-0.05, 0.15), hips=(-0.20, 0.0), seat=(-0.10, 0.10), thighs=(-0.15, 0.05), calves=(-0.18, 0.02), arms=(-0.22, -0.02), leg_length=(-0.35, -0.10), bust=(-0.35, -0.12), bust_height=(-0.10, 0.10), bust_gap=(-0.12, 0.05)),
        "face_tilt": (-5.0, -0.5),
        "eye_scale": (1.05, 1.13),
        "hairs": ("twintail", "twin_buns", "twin_braids", "short_bob", "bob"),
        "outfits": ("dress", "blouse", "casual"),
    },
    "tall_model": {
        "height": (1.76, 1.88),
        "body": dict(bust=(0.96, 1.10), legs=(0.92, 1.02), arms=(0.90, 0.98), shoulder_width=(1.02, 1.09), waist_width=(0.87, 0.94), hip_width=(1.00, 1.08)),
        "morph": dict(weight=(-0.32, -0.10), muscle=(0.05, 0.25), shoulders=(0.10, 0.30), torso=(-0.12, 0.06), waist=(0.25, 0.48), hips=(0.10, 0.28), seat=(0.10, 0.28), thighs=(-0.18, 0.04), calves=(-0.20, 0.0), arms=(-0.22, -0.04), leg_length=(0.35, 0.65), bust=(0.05, 0.25), bust_height=(0.12, 0.28), bust_gap=(-0.05, 0.12)),
        "face_tilt": (0.5, 5.0),
        "eye_scale": (0.93, 1.02),
        "hairs": ("center_part_long", "side_tail", "low_chignon", "long", "one_eye_long"),
        "outfits": ("dress", "bodysuit", "kimono"),
    },
    "curvy": {
        "height": (1.56, 1.66),
        "body": dict(bust=(1.12, 1.26), legs=(1.08, 1.18), arms=(1.02, 1.12), shoulder_width=(0.96, 1.04), waist_width=(0.88, 0.96), hip_width=(1.08, 1.18)),
        "morph": dict(weight=(0.15, 0.38), muscle=(-0.10, 0.10), shoulders=(-0.05, 0.10), torso=(0.05, 0.22), waist=(0.28, 0.52), hips=(0.32, 0.58), seat=(0.30, 0.56), thighs=(0.22, 0.46), calves=(0.08, 0.26), arms=(0.06, 0.24), leg_length=(-0.08, 0.10), bust=(0.35, 0.65), bust_height=(-0.12, 0.08), bust_gap=(-0.10, 0.15)),
        "face_tilt": (-3.0, 2.0),
        "eye_scale": (0.98, 1.07),
        "hairs": ("soft_wave", "drill_twin", "half_up", "side_tail", "long"),
        "outfits": ("dress", "kimono", "blouse"),
    },
    "cool": {
        "height": (1.68, 1.78),
        "body": dict(bust=(0.90, 1.02), legs=(0.94, 1.02), arms=(0.94, 1.02), shoulder_width=(1.02, 1.10), waist_width=(0.92, 0.99), hip_width=(0.94, 1.02)),
        "morph": dict(weight=(-0.22, -0.05), muscle=(0.10, 0.30), shoulders=(0.12, 0.28), torso=(-0.05, 0.12), waist=(0.12, 0.30), hips=(-0.08, 0.08), seat=(-0.05, 0.12), thighs=(-0.12, 0.08), calves=(-0.12, 0.08), arms=(-0.10, 0.08), leg_length=(0.18, 0.40), bust=(-0.12, 0.08), bust_height=(0.05, 0.22), bust_gap=(-0.05, 0.10)),
        "face_tilt": (2.5, 6.5),
        "eye_scale": (0.90, 0.98),
        "hairs": ("one_eye_long", "wolf_cut", "hime_cut", "mash_short", "center_part_long"),
        "outfits": ("travel", "bodysuit", "casual"),
    },
    "energetic": {
        "height": (1.50, 1.62),
        "body": dict(bust=(0.90, 1.05), legs=(0.98, 1.08), arms=(0.96, 1.05), shoulder_width=(0.96, 1.04), waist_width=(0.95, 1.03), hip_width=(0.96, 1.05)),
        "morph": dict(weight=(-0.12, 0.08), muscle=(0.12, 0.34), shoulders=(0.0, 0.16), torso=(-0.04, 0.12), waist=(0.08, 0.25), hips=(-0.02, 0.16), seat=(0.05, 0.22), thighs=(0.04, 0.22), calves=(0.05, 0.24), arms=(0.0, 0.18), leg_length=(-0.05, 0.18), bust=(-0.12, 0.12), bust_height=(0.05, 0.20), bust_gap=(-0.05, 0.12)),
        "face_tilt": (-3.5, 1.5),
        "eye_scale": (1.03, 1.12),
        "hairs": ("ponytail", "flicked_medium", "twintail", "short_bob", "bob"),
        "outfits": ("casual", "travel", "blouse"),
    },
    "classic": {
        "height": (1.56, 1.66),
        "body": dict(bust=(0.96, 1.10), legs=(0.96, 1.05), arms=(0.94, 1.02), shoulder_width=(0.95, 1.02), waist_width=(0.92, 0.99), hip_width=(1.00, 1.08)),
        "morph": dict(weight=(-0.06, 0.12), muscle=(-0.12, 0.06), shoulders=(-0.10, 0.06), torso=(-0.06, 0.10), waist=(0.15, 0.34), hips=(0.06, 0.24), seat=(0.08, 0.26), thighs=(0.0, 0.18), calves=(-0.04, 0.12), arms=(-0.08, 0.06), leg_length=(0.0, 0.16), bust=(0.05, 0.26), bust_height=(-0.04, 0.12), bust_gap=(-0.08, 0.08)),
        "face_tilt": (-2.5, 1.5),
        "eye_scale": (0.98, 1.06),
        "hairs": ("hime_cut", "half_up", "low_chignon", "twin_braids", "long"),
        "outfits": ("kimono", "blouse", "dress"),
    },
}

SKIN_TONES: tuple[str, ...] = (
    "#fff0e8",
    "#ffe9de",
    "#ffe1d2",
    "#f8d7c4",
    "#efd0bc",
    "#e6bfa6",
    "#d7a88c",
)

HAIR_PALETTES: tuple[tuple[str, str], ...] = (
    ("#302f2e", "#61584f"),
    ("#5a3e30", "#8e6650"),
    ("#8a5d42", "#c89a70"),
    ("#d8b98a", "#f0dcba"),
    ("#b85d63", "#e2989e"),
    ("#3e5d7a", "#78a4c9"),
    ("#765133", "#c19a6a"),
    ("#567060", "#8fb39b"),
    ("#c9cdd8", "#9eaad4"),
    ("#7d4036", "#bd6f5e"),
)


def _generate_palette(rng: random.Random) -> dict[str, Any]:
    hair_root, hair_tip = rng.choice(HAIR_PALETTES)
    r, g, b = _rgb01(hair_root)
    hh, hl, hs = colorsys.rgb_to_hls(r, g, b)
    iris_h = (hh + rng.choice((0.08, 0.14, 0.38, 0.50, 0.62, 0.88))) % 1.0
    iris_s = rng.uniform(0.45, 0.72)
    iris_l = rng.uniform(0.36, 0.52)
    iris = _hsl(iris_h, iris_s, iris_l)
    iris_light = _hsl((iris_h + 0.04) % 1.0, min(0.85, iris_s * 1.15), min(0.88, iris_l + 0.30))
    lash = _hsl(hh, min(0.35, hs * 0.6), max(0.08, min(0.18, hl * 0.45)))
    brow = _hsl(hh, min(0.45, hs * 0.85), max(0.18, min(0.46, hl * 0.78)))
    main_h = (iris_h + rng.choice((0.0, 0.06, 0.45, 0.55))) % 1.0
    main_c = _hsl(main_h, rng.uniform(0.28, 0.55), rng.uniform(0.22, 0.42))
    sub_c = _hsl((main_h + 0.02) % 1.0, rng.uniform(0.06, 0.16), rng.uniform(0.88, 0.96))
    accent_c = _hsl((main_h + 0.12) % 1.0, rng.uniform(0.45, 0.72), rng.uniform(0.56, 0.72))
    ribbon_c = _hsl((iris_h + 0.5) % 1.0, rng.uniform(0.45, 0.72), rng.uniform(0.42, 0.58))
    sock_c = _hsl(main_h, rng.uniform(0.12, 0.28), rng.uniform(0.14, 0.28))
    boot_c = _hsl((main_h + 0.05) % 1.0, rng.uniform(0.18, 0.34), rng.uniform(0.16, 0.28))
    return dict(
        skin=rng.choice(SKIN_TONES),
        hair_root=hair_root,
        hair_tip=hair_tip,
        iris=iris,
        iris_light=iris_light,
        lash=lash,
        brow=brow,
        outfit_main=main_c,
        outfit_sub=sub_c,
        outfit_accent=accent_c,
        outfit_ribbon=ribbon_c,
        sock_color=sock_c,
        boot_color=boot_c,
    )


def _generate_face(rng: random.Random, cfg: dict[str, Any]) -> dict[str, float]:
    e_lo, e_hi = cfg["eye_scale"]
    t_lo, t_hi = cfg["face_tilt"]
    return {
        "eye_scale": _r(rng.uniform(e_lo, e_hi)),
        "eye_height": _r(rng.uniform(0.93, 1.06)),
        "eye_raise": _r(rng.uniform(-1.8, 1.8), 2),
        "eye_apart": _r(rng.uniform(-1.2, 1.4), 2),
        "eye_tilt": _r(rng.uniform(t_lo, t_hi), 2),
        "brow_raise": _r(rng.uniform(-1.8, 2.0), 2),
        "nose_out": _r(rng.uniform(-1.2, 1.0), 2),
        "nose_raise": _r(rng.uniform(-1.2, 1.2), 2),
        "mouth_width": _r(rng.uniform(0.86, 1.16)),
        "mouth_raise": _r(rng.uniform(-1.5, 1.5), 2),
        "jaw_width": _r(rng.uniform(-2.6, 2.4), 2),
        "cheek_width": _r(rng.uniform(-1.8, 2.0), 2),
        "chin_length": _r(rng.uniform(-2.2, 2.2), 2),
        "chin_out": _r(rng.uniform(-1.2, 1.4), 2),
        "ear_scale": _r(rng.uniform(0.86, 1.08)),
    }


def _parse_morph_overrides(morph_overrides: dict[str, Any] | list[str] | None) -> dict[str, float]:
    if not morph_overrides:
        return {}
    if isinstance(morph_overrides, dict):
        checked = _morph.read(dict(morph_overrides))
        out: dict[str, float] = {}
        for k, v in morph_overrides.items():
            canon = _morph.BY_NAME[k].key
            out[canon] = float(checked.get(canon, v))
        return out
    parsed: dict[str, float] = {}
    for item in morph_overrides:
        k, eq, v = str(item).partition("=")
        if not eq:
            raise ValueError(
                _bilingual(
                    f"--morph は key=val 形式で指定してください（例 waist=0.3）。指定: {item!r}",
                    f"--morph must be in key=val format (e.g. waist=0.3). Got: {item!r}",
                )
            )
        try:
            parsed[k.strip()] = float(v.strip())
        except ValueError:
            raise ValueError(
                _bilingual(f"--morph の値が数値ではありません: {item!r}", f"--morph value is not a number: {item!r}")
            ) from None
    checked = _morph.read(parsed)
    out = {}
    for k, v in parsed.items():
        canon = _morph.BY_NAME[k.strip()].key
        out[canon] = float(checked.get(canon, v))
    return out


def _generate_morph(
    rng: random.Random,
    cfg: dict[str, Any],
    stature_bias: dict[str, float],
    overrides: dict[str, float],
) -> dict[str, float]:
    m_cfg = cfg["morph"]
    values: dict[str, float] = {}
    for s in _morph.SLIDERS:
        lo, hi = m_cfg.get(s.key, (-0.15, 0.15))
        base_v = rng.uniform(lo, hi) + stature_bias.get(s.key, 0.0)
        values[s.key] = _r(_clamp(base_v, -1.0, 1.0), 3)
    for k, v in overrides.items():
        values[k] = _r(_clamp(v, -1.0, 1.0), 3)
    return {s.key: values[s.key] for s in _morph.SLIDERS}


def _apply_thin_to_models(models_dir: Path, thin_cfg: dict[str, float] | None) -> None:
    """Write `thin` decimation config into `00_型.json` (must exist in one file only)."""
    if not thin_cfg:
        return
    base_json = models_dir / "00_型.json"
    if not base_json.is_file():
        return
    data = json.loads(base_json.read_text(encoding="utf-8"))
    data["thin"] = dict(thin_cfg)
    base_json.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def _build_hair_template_doc(base_id: str, tpl_name: str, color: str, seed: int) -> dict[str, Any]:
    from .core.base import Base
    from .hair import styles as _hs
    from .hair.desk import _bare

    b = Base(base_id)
    return _hs.build(_bare(b), tpl_name, color=color, seed=max(1, int(seed) % 9999))


_SLIM_SKIP_PREFIXES = (
    "L1 |", "L2 |", "L3 |", "L4 |", "Socket", "Lash", "Brow", "Mouth",
    "Teeth", "Tongue", "Ear", "Cheek", "Nose", "Lip", "Jaw", "影の代理",
)


def _bake_slim(dest: Path, spec: dict[str, Any], poly: str, tol_mm: float) -> dict[str, Any]:
    """Pure-Python low-poly thinning using halo.sew.thin._faces, saved as slim.json + slim.npz.

    Protects Head and Hand weights (tol=0) by excluding those triangles from thinning
    so face/eye/finger topology stays exact and zero divide-by-zero warnings occur.
    """
    import numpy as np
    from . import person as _person
    from .core.geom import normals, unit
    from .sew import thin as _thin
    from .slim import use as _slim_use
    from .spec import normalize as _normalize

    norm = _normalize(spec)
    b, _ = _person.build(norm["character"], dest, shade=True)
    got: dict[str, tuple[Any, Any]] = {}
    parts_spec: dict[str, float] = {}
    total_before = 0
    total_after = 0

    for name, p in b.parts.items():
        n_tri = len(p.T)
        total_before += n_tri
        if n_tri < 256 or name.startswith(_SLIM_SKIP_PREFIXES):
            total_after += n_tri
            continue
        prot = np.zeros(len(p.V), bool)
        for bn, wv in (p.W or {}).items():
            if bn == "Head" or bn.startswith(("Hand", "Thumb", "Index", "Middle", "Ring", "Little")):
                prot |= np.asarray(wv, float) > 0.25
        prot_tri = prot[p.T].any(1)
        keep_idx = np.flatnonzero(prot_tri)
        work_idx = np.flatnonzero(~prot_tri)
        if len(work_idx) < 64:
            total_after += n_tri
            continue

        V = np.asarray(p.V, float)
        T_all = np.asarray(p.T)
        mat_all = np.asarray(p.mat)
        w_all = p.weld if p.weld is not None else np.arange(len(V))
        N_all = unit(p.N) if p.N is not None else normals(V, T_all, w_all)

        T_work = T_all[work_idx]
        mat_work = mat_all[work_idx]
        hid = np.zeros(len(V), bool)
        tols = np.full(len(V), float(tol_mm), float)
        orig_N = p.N
        if orig_N is None:
            p.N = N_all
        try:
            vals = _thin._values(p, float(tol_mm))
        finally:
            p.N = orig_N
        # Pass only unprotected triangles; vertex indices remain original
        F_out, m_out = _thin._faces(
            V, N_all, T_work, mat_work, w_all, None, vals,
            tols, hid, tols, None, False,
        )
        four = F_out[:, 3] >= 0
        on = np.c_[np.ones(len(F_out), bool), four]
        T_thin = np.stack([F_out[:, :3], F_out[:, [0, 2, 3]]], 1)[on].astype(np.int32)
        mat_thin = np.repeat(m_out, 2).reshape(-1, 2)[on].astype(np.int16)

        if len(keep_idx):
            T_final = np.concatenate([T_all[keep_idx].astype(np.int32), T_thin], axis=0)
            mat_final = np.concatenate([mat_all[keep_idx].astype(np.int16), mat_thin], axis=0)
        else:
            T_final, mat_final = T_thin, mat_thin

        if len(T_final) < n_tri:
            got[name] = (T_final, mat_final)
            parts_spec[name] = float(tol_mm)
            total_after += len(T_final)
        else:
            total_after += n_tri

    slim_spec = {
        "使う": "基本",
        "素体": "lida_base",
        "用途": f"charagen:{poly}",
        "部品": parts_spec,
    }
    slim_json = dest / _slim_use.FILE
    slim_json.write_text(json.dumps(slim_spec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    _slim_use.keep(dest, b, slim_spec, got)
    return {
        "tol_mm": float(tol_mm),
        "parts_thinned": len(got),
        "tris_before": int(total_before),
        "tris_after": int(total_after),
        "ratio": round(total_after / max(total_before, 1), 3),
        "files": [str(slim_json), str(dest / _slim_use.FACES)],
    }


def _estimate_tris(base_id: str, hair_spec: dict[str, Any], outfit_spec: dict[str, Any], poly: str) -> int:
    """Fast analytical triangle estimate for catalog/JSON output without forcing full build."""
    base_tris = 115_392
    hair_style = hair_spec.get("style", "none")
    hair_tris = 0 if hair_style == "none" else int(hair_spec.get("strands", 24)) * 1_450 + 11_000
    o_type = outfit_spec.get("type", "none")
    if o_type == "none":
        outfit_tris = 0
    elif o_type == "bodysuit":
        outfit_tris = 58_000 if outfit_spec.get("sleeve") != "none" else 40_000
        if outfit_spec.get("socks") == "none":
            outfit_tris -= 2_000
    else:
        outfit_tris = 60_000 + max(1, int(outfit_spec.get("pleats", 12))) * 1_232
        if outfit_spec.get("pleats", 12) == 0:
            outfit_tris = 60_000 + 21_120
        if outfit_spec.get("sleeve") == "none":
            outfit_tris -= 17_600
        if outfit_spec.get("socks") == "none":
            outfit_tris -= 2_000
    scale = {"crowd": 0.78, "low": 0.86, "medium": 0.93}.get(poly, 1.0)
    return int((base_tris + hair_tris + outfit_tris) * scale)


def _render_preview(out_dir: Path, preview_path: Path) -> str:
    """Render a 4-view preview PNG (0° / 35° / 90° / 180°) with classic toon shader."""
    import numpy as np
    from PIL import Image
    from . import stage
    from .spec import normalize as _normalize

    raw = json.loads((out_dir / "project.json").read_text(encoding="utf-8-sig"))
    spec = _normalize(raw)
    st = stage.Stage(spec, out_dir, world=False)
    pw, ph = 360, 520
    P = st.plan([dict(name="preview", seconds=0.5, motion=stage.REST)], 24, (pw, ph))
    f = 0
    h = float(spec["character"]["body"]["height"])
    hc = st.point(P, f, "head_center")
    tg = P.A["hips"][f] * np.array([1.0, 1.0, 0.0]) + np.array([0.0, 0.0, h * 0.52])
    dist = 4.2 * st.scale * h / 1.58
    look = stage.with_look("toon", st.look)
    sky = dict(st.sky, clouds=0.0, stars=0.0, top="#1d2330", horizon="#323b4e", haze=0.0)
    tiles = []
    for idx, y in enumerate((0.0, 35.0, 90.0, 180.0)):
        st.R.pose(st.base, P.D, P.P, f, P.root[f], st.angle(P, f, y, 0.0, "body"))
        _, v = stage.orbit(tg, y, 0.0, dist)
        img = st.R.frame(
            v,
            stage.perspective(28.0, pw / ph),
            sky,
            look,
            (pw, ph),
            head=hc,
            focus=P.A["body"][f],
            shadows_once=idx > 0,
        )
        tiles.append(np.asarray(img)[..., :3].astype(np.uint8))
    strip = np.concatenate(tiles, axis=1)
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(strip).save(preview_path)
    return str(preview_path)


def _export_glb(out_dir: Path, glb_path: Path, *, sliders: bool = False) -> dict[str, Any]:
    from .body import morph_tool

    _, spec, b = morph_tool.person(out_dir)
    scale = spec["character"]["body"]["height"] / b.height
    glb_path.parent.mkdir(parents=True, exist_ok=True)
    return morph_tool.glb(b, str(glb_path), scale, _morph.load(out_dir), sliders=sliders, mode="standard")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def catalog() -> dict[str, Any]:
    """Return JSON-serializable catalog of allowed `lida_base`, LOD tiers, options, and blocked items."""
    return {
        "allowed_bases": [
            {"base": "lida_base", "aliases": ["default", "detail", "standard"], "default_height_m": 1.60},
        ],
        "stature_profiles": {k: {"height_range_m": list(v["height"]), "default_height_m": v["default_height"]} for k, v in STATURE_ALIASES.items()},
        "poly_tiers": [
            {
                "tier": tier,
                "base": POLY_CONFIG[tier]["base"],
                "slim_tol_mm": POLY_CONFIG[tier]["slim_tol_mm"],
                "target_tris": list(POLY_CONFIG[tier]["target_tris"]),
                "thin": POLY_CONFIG[tier]["thin"],
                "label_en": POLY_CONFIG[tier]["label_en"],
                "label_ja": POLY_CONFIG[tier]["label_ja"],
            }
            for tier in POLY_TIERS
        ],
        "shader": dict(CLASSIC_TOON_LOOK, note="Classic toon shader enforced; luster.json / gloss disabled"),
        "presets": list(PRESETS),
        "height_range_m": [HEIGHT_MIN, HEIGHT_MAX],
        "hair": {
            "parametric": list(PARAMETRIC_HAIRS),
            "templates": [{"alias": en, "name": ja} for en, ja in HAIR_TEMPLATE_ALIASES.items()],
        },
        "outfit": {
            "parametric": list(PARAMETRIC_OUTFITS),
            "templates": [{"alias": en, "name": ja} for en, ja in OUTFIT_TEMPLATE_ALIASES.items()],
        },
        "morph_axes": [
            {"key": s.key, "name": s.name, "label_en": MORPH_LABELS_EN.get(s.key, s.key), "minus": s.minus, "plus": s.plus}
            for s in _morph.SLIDERS
        ],
        "blocked": BLOCKED_ITEMS,
    }


def _generate_one(
    dest: Path,
    *,
    name: str | None = None,
    preset: str = "random",
    seed: int = 1,
    base: str | None = None,
    poly: str = "high",
    height: float | None = None,
    hair: str | None = None,
    chart: str | None = None,
    outfit: str | None = None,
    morph: dict[str, Any] | list[str] | None = None,
    preview: bool | str | Path = False,
    glb: str | Path | None = None,
    sliders: bool = False,
    skip_hair_build: bool = False,
    skip_slim: bool = False,
) -> dict[str, Any]:
    poly_cfg = POLY_CONFIG[poly]
    hair_kind, hair_val = resolve_hair(hair, chart=chart)
    outfit_kind, outfit_val = resolve_outfit(outfit)

    preset_raw = str(preset or "random").strip().lower()
    if preset_raw not in PRESETS:
        raise ValueError(
            _bilingual(f"不明なプリセット「{preset}」です。指定可能: {', '.join(PRESETS)}", f"Unknown preset '{preset}'. Allowed: {', '.join(PRESETS)}")
        )

    rng = random.Random(int(seed))
    chosen_preset = rng.choice(tuple(p for p in PRESETS if p != "random")) if preset_raw == "random" else preset_raw
    cfg = _PRESET_CONFIG[chosen_preset]

    base_id, stature_key = resolve_base(base, poly=poly)
    stature_cfg = STATURE_ALIASES.get(stature_key) if stature_key else None

    # Height
    h_lo, h_hi = stature_cfg["height"] if stature_cfg else cfg["height"]
    if height is None:
        final_height = _r(_clamp(rng.uniform(h_lo, h_hi), HEIGHT_MIN, HEIGHT_MAX), 3)
    else:
        final_height = float(height)
        if not (HEIGHT_MIN <= final_height <= HEIGHT_MAX):
            raise ValueError(
                _bilingual(f"身長は {HEIGHT_MIN}〜{HEIGHT_MAX} m の範囲で指定してください（指定: {final_height}）", f"Height must be between {HEIGHT_MIN} and {HEIGHT_MAX} m (got {final_height})")
            )
        final_height = _r(final_height, 3)

    # Auto hair/outfit respecting poly tier
    if hair_kind == "auto":
        pool_h = poly_cfg["auto_hairs"] or cfg["hairs"]
        pick_h = rng.choice(pool_h)
        hair_kind, hair_val = resolve_hair(pick_h)
    elif hair_kind == "template" and not poly_cfg["allow_template_hair"]:
        # Downgrade template hair to lightweight parametric style for crowd/low budgets
        hair_kind, hair_val = "parametric", ("ponytail" if "テール" in hair_val else "twintail" if "ツイン" in hair_val else "bob")

    if outfit_kind == "auto":
        pool_o = poly_cfg["auto_outfits"] or cfg["outfits"]
        pick_o = rng.choice(pool_o)
        outfit_kind, outfit_val = resolve_outfit(pick_o)

    proj_name = _sanitize_project_name(name or dest.name)
    palette = _generate_palette(rng)
    face = _generate_face(rng, cfg)

    b_cfg = cfg["body"]
    body: dict[str, Any] = {
        "height": final_height,
        "bust": _r(rng.uniform(*b_cfg["bust"])),
        "legs": _r(rng.uniform(*b_cfg["legs"])),
        "arms": _r(rng.uniform(*b_cfg["arms"])),
        "skin": palette["skin"],
        "shoulder_width": _r(rng.uniform(*b_cfg["shoulder_width"])),
        "waist_width": _r(rng.uniform(*b_cfg["waist_width"])),
        "hip_width": _r(rng.uniform(*b_cfg["hip_width"])),
        "arm_length": _r(rng.uniform(0.96, 1.04)),
        "hand_scale": _r(rng.uniform(0.95, 1.05)),
    }

    morph_overrides = _parse_morph_overrides(morph)
    morph_values = _generate_morph(rng, cfg, stature_cfg["morph_bias"] if stature_cfg else {}, morph_overrides)

    eyes: dict[str, Any] = {
        "iris": palette["iris"],
        "iris_light": palette["iris_light"],
        "lash": palette["lash"],
        "brow": palette["brow"],
        "nose_mark": rng.choice(("plane", "line", "sides")),
    }

    s_lo, s_hi = poly_cfg["hair_strands"]
    p_lo, p_hi = poly_cfg["pleats"]

    if hair_kind == "parametric":
        hair_spec: dict[str, Any] = {
            "style": hair_val,
            "color": palette["hair_root"],
            "tip": palette["hair_tip"],
            "length": _r(rng.uniform(0.45, 0.72) if hair_val in ("long", "twintail") else rng.uniform(0.24, 0.42), 2),
            "bangs": _r(rng.uniform(0.88, 1.12), 2),
            "side": _r(rng.uniform(0.18, 0.36), 2),
            "volume": _r(rng.uniform(0.92, 1.18), 2),
            "wave": _r(rng.uniform(0.10, 0.50), 2),
            "strands": int(rng.randint(s_lo, s_hi)),
            "ahoge": bool(poly not in ("crowd", "low") and rng.random() < 0.45),
            "braid": bool(poly in ("high", "ultra") and hair_val == "long" and rng.random() < 0.25),
            "seed": int(seed) % 9999,
        }
    else:
        hair_spec = {"style": "none", "color": palette["hair_root"], "tip": palette["hair_tip"]}

    if outfit_kind == "parametric":
        sleeve_val = poly_cfg["sleeve"] or rng.choice(("short", "long"))
        socks_val = poly_cfg["socks"] or rng.choice(("none", "knee", "thigh"))
        boots_val = poly_cfg["boots"] or rng.choice(("short", "knee"))
        outfit_spec: dict[str, Any] = {
            "type": outfit_val,
            "fabric": rng.choice(("cotton", "linen", "wool", "satin")),
            "fabric_sub": rng.choice(("cotton", "linen", "satin")),
            "main": palette["outfit_main"],
            "sub": palette["outfit_sub"],
            "accent": palette["outfit_accent"],
            "ribbon": palette["outfit_ribbon"],
            "skirt_length": _r(rng.uniform(0.28, 0.48), 2),
            "skirt_flare": _r(rng.uniform(0.12, 0.26), 2),
            "pleats": int(rng.randint(p_lo, p_hi)),
            "sleeve": sleeve_val,
            "sleeve_puff": _r(rng.uniform(0.01, 0.032), 3),
            "socks": socks_val,
            "sock_color": palette["sock_color"],
            "boots": boots_val,
            "boot_color": palette["boot_color"],
        }
    else:
        outfit_spec = {
            "type": "none",
            "fabric": "auto",
            "main": palette["outfit_main"],
            "sub": palette["outfit_sub"],
            "accent": palette["outfit_accent"],
            "ribbon": palette["outfit_ribbon"],
        }

    spec: dict[str, Any] = {
        "name": proj_name,
        "character": {
            "base": base_id,
            "face": face,
            "body": body,
            "eyes": eyes,
            "hair": hair_spec,
            "outfit": outfit_spec,
            "wings": {"on": False},
            "crown": {"tiara": False, "flowers": False, "head_wings": False},
        },
        "world": {
            "sky": {"top": "#4f8fd8", "horizon": "#d8ecf7", "clouds": 0.45, "sun_yaw": -35, "sun_pitch": 40},
            "ground": {"type": "grass", "color": "#7fae5a"},
            "items": [],
        },
        "look": dict(CLASSIC_TOON_LOOK),
        "stills": [
            {
                "name": "front",
                "t": 0.0,
                "size": [1024, 1024],
                "motion": {"type": "idle"},
                "camera": {"target": "body", "yaw": 12, "pitch": 2, "size": 0.72, "lens": 50},
            }
        ],
    }

    assert_clean_procedural_spec(spec)
    from .spec import normalize as _normalize_spec
    _normalize_spec(spec)

    # 既存の別作品の髪や衣装を新しい人物へ合成しない。元の素材には触れない。
    existing_models = {p.name for p in (dest/"models").glob("*.json")}
    if existing_models and outfit_kind == "template":
        from .sew import styles as _ss
        template = _ss.find(outfit_val)
        existing_models -= {"00_型.json", *(f"{name}.json" for name in template["files"])}
        if template.get("sway"):
            existing_models.discard("90_揺れ.json")
    stale_hair = (dest/"hair.json").exists() and (hair_kind != "template" or skip_hair_build)
    if (dest/"deco.json").exists() or stale_hair or existing_models:
        raise ValueError(_bilingual("以前の髪や衣装が残っています。新しい出力先を選んでください",
                                   "Existing character parts found. Choose a new output folder."))
    dest.mkdir(parents=True, exist_ok=True)
    # Remove any legacy luster.json so classic toon shader is strictly enforced
    (dest / "luster.json").unlink(missing_ok=True)
    # Remove any stale slim files when switching to high/ultra
    if not poly_cfg["slim_tol_mm"]:
        (dest / "slim.json").unlink(missing_ok=True)
        (dest / "slim.npz").unlink(missing_ok=True)

    (dest / "project.json").write_text(json.dumps(spec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    morph_jp = {_morph.BY_NAME[k].name: v for k, v in morph_values.items()}
    (dest / _morph.FILE).write_text(json.dumps(morph_jp, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    written_files = [str(dest / "project.json"), str(dest / _morph.FILE)]

    outfit_parts: list[str] = []
    if outfit_kind == "template":
        from .sew import styles as _ss
        tpl = _ss.find(outfit_val)
        models_dir = dest / "models"
        _ss.write(tpl, models_dir)
        _apply_thin_to_models(models_dir, poly_cfg["thin"])
        edits_file = dest / "edits.json"
        edits_file.write_text("[]\n", encoding="utf-8")
        outfit_parts = [p["name"] for q in tpl["files"].values() for p in q["parts"]]
        written_files.extend([str(models_dir), str(edits_file)])

    hair_built = False
    hair_locks = 0
    if hair_kind == "template" and not skip_hair_build:
        hair_doc = _build_hair_template_doc(base_id, hair_val, palette["hair_root"], int(seed))
        hair_file = dest / "hair.json"
        hair_file.write_text(json.dumps(hair_doc, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        hair_built = True
        hair_locks = len(hair_doc.get("locks") or [])
        written_files.append(str(hair_file))

    slim_info = None
    if poly_cfg["slim_tol_mm"] is not None and not skip_slim:
        slim_info = _bake_slim(dest, spec, poly, float(poly_cfg["slim_tol_mm"]))
        written_files.extend(slim_info["files"])

    assert_clean_procedural_spec(spec, folder=dest)

    result: dict[str, Any] = {
        "project": str(dest),
        "name": proj_name,
        "preset": chosen_preset,
        "requested_preset": preset_raw,
        "seed": int(seed),
        "base": base_id,
        "stature": stature_key,
        "poly": poly,
        "thin": poly_cfg["thin"],
        "slim": slim_info,
        "estimated_tris": slim_info["tris_after"] if slim_info else _estimate_tris(base_id, hair_spec, outfit_spec, poly),
        "height_m": final_height,
        "shader": "classic_toon",
        "luster": False,
        "hair": {
            "kind": hair_kind,
            "value": hair_val,
            "alias": HAIR_TEMPLATE_JA_TO_EN.get(hair_val, hair_val),
            "built": hair_built if hair_kind == "template" else True,
            "locks": hair_locks,
        },
        "outfit": {
            "kind": outfit_kind,
            "value": outfit_val,
            "alias": OUTFIT_TEMPLATE_JA_TO_EN.get(outfit_val, outfit_val),
            "parts": outfit_parts,
        },
        "morph": morph_values,
        "palette": palette,
        "files": written_files,
        "clean_audit": True,
    }

    if preview:
        preview_out = dest / "preview.png" if preview is True else Path(preview)
        try:
            result["preview"] = _render_preview(dest, preview_out)
        except Exception as exc:
            result["preview"] = None
            result["preview_error"] = str(exc)

    if glb:
        try:
            result["glb"] = _export_glb(dest, Path(glb), sliders=sliders)
        except Exception as exc:
            result["glb"] = None
            result["glb_error"] = str(exc)

    return result


def generate(
    out_dir: str | Path,
    *,
    name: str | None = None,
    preset: str = "random",
    seed: int = 1,
    base: str | None = None,
    poly: str | None = None,
    max_tris: int | None = None,
    count: int = 1,
    height: float | None = None,
    hair: str | None = None,
    chart: str | None = None,
    outfit: str | None = None,
    morph: dict[str, Any] | list[str] | None = None,
    luster: bool = False,
    preview: bool | str | Path = False,
    glb: str | Path | None = None,
    sliders: bool = False,
    wings: bool = False,
    head_wings: bool = False,
    tiara: bool = False,
    overrides: dict[str, Any] | None = None,
    skip_hair_build: bool = False,
    skip_slim: bool = False,
) -> dict[str, Any]:
    """Generate one or multiple clean procedural characters using Lida base & classic toon shader."""
    _reject_forbidden_flags(wings=wings, head_wings=head_wings, tiara=tiara, luster=luster, overrides=overrides)
    if int(count) < 1:
        raise ValueError(_bilingual("--count は 1 以上を指定してください", "--count must be >= 1"))

    if max_tris is not None:
        eff_poly = _select_poly_for_budget(max_tris)
        if poly is not None:
            if poly not in POLY_TIERS:
                raise ValueError(_bilingual(f"不明な --poly '{poly}'", f"Unknown --poly '{poly}'"))
            # Honor whichever tier is lighter so budget is respected
            eff_poly = poly if POLY_TIERS.index(poly) < POLY_TIERS.index(eff_poly) else eff_poly
    elif poly is not None:
        if poly not in POLY_TIERS:
            raise ValueError(_bilingual(f"不明な --poly '{poly}'（crowd/low/medium/high/ultra）", f"Unknown --poly '{poly}' (crowd/low/medium/high/ultra)"))
        eff_poly = poly
    else:
        eff_poly = "low" if int(count) > 1 else "high"

    # Early base/hair/outfit validation so batch calls fail immediately on bad inputs
    resolve_base(base, poly=eff_poly)
    resolve_hair(hair, chart=chart)
    resolve_outfit(outfit)

    dest = _projects.resolve_new_project_dir(out_dir).resolve()
    n = int(count)
    if n == 1:
        return _generate_one(
            dest,
            name=name,
            preset=preset,
            seed=seed,
            base=base,
            poly=eff_poly,
            height=height,
            hair=hair,
            chart=chart,
            outfit=outfit,
            morph=morph,
            preview=preview,
            glb=glb,
            sliders=sliders,
            skip_hair_build=skip_hair_build,
            skip_slim=skip_slim,
        )

    dest.mkdir(parents=True, exist_ok=True)
    characters = []
    width = max(3, len(str(n)))
    for i in range(n):
        sub_name = f"char_{i + 1:0{width}d}"
        sub_dir = _projects.guard_new_project_path(dest / sub_name)
        res = _generate_one(
            sub_dir,
            name=sub_name,
            preset=preset,
            seed=int(seed) + i,
            base=base,
            poly=eff_poly,
            height=height,
            hair=hair,
            chart=chart,
            outfit=outfit,
            morph=morph,
            preview=False,
            glb=None,
            sliders=False,
            skip_hair_build=skip_hair_build,
            skip_slim=skip_slim,
        )
        characters.append(
            {
                "name": res["name"],
                "project": res["project"],
                "seed": res["seed"],
                "base": res["base"],
                "poly": res["poly"],
                "preset": res["preset"],
                "height_m": res["height_m"],
                "estimated_tris": res["estimated_tris"],
                "hair": res["hair"]["value"],
                "outfit": res["outfit"]["value"],
            }
        )
    return {
        "out_dir": str(dest),
        "count": n,
        "poly": eff_poly,
        "max_tris": max_tris,
        "shader": "classic_toon",
        "characters": characters,
        "clean_audit": True,
    }


# ---------------------------------------------------------------------------
# Tkinter Modal Dialog (HALO OBSIDIAN theme)
# ---------------------------------------------------------------------------


def open_dialog(parent=None, on_created=None):
    """Open the HALO OBSIDIAN procedural character generator modal dialog."""
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from .ui import theme as T

    owns_root = parent is None
    win = tk.Tk() if owns_root else tk.Toplevel(parent)
    win.title(_t("キャラ自動生成 — lida_base 専用", "Character Generator — lida_base Only"))
    if owns_root:
        T.apply(win)
    else:
        T.style_toplevel(win)
        win.transient(parent)
        win.grab_set()
    win.minsize(560, 720)
    win.resizable(True, True)

    T.header(
        win,
        _t("キャラ自動生成", "CHARA GENERATOR"),
        subtitle_text=_t("リダ素体・クラシックトゥーン", "LIDA BASE · CLASSIC TOON"),
        compact=True,
    ).pack(fill="x")

    notice = tk.Frame(win, bg=T.HALO_TINT, padx=14, pady=6, highlightthickness=1, highlightbackground=T.HALO_DEEP)
    notice.pack(fill="x", padx=14, pady=(10, 4))
    tk.Label(
        notice,
        text=_t(
            "リダ素体のみ使用（リダの衣装・羽・ティアラ・髪・luster は無効化）",
            "Lida base only (Lida outfit, wings, tiara & hair disabled)",
        ),
        bg=T.HALO_TINT,
        fg=T.HALO,
        font=T.ui_font(9, "bold"),
        anchor="w",
    ).pack(fill="x")

    body_frame = tk.Frame(win, bg=T.BG, padx=16, pady=8)
    body_frame.pack(fill="both", expand=True)

    v_name = tk.StringVar(value="original_chara")
    default_dir = str(_projects.dialog_initial_dir(ROOT, for_new=True))
    v_dir = tk.StringVar(value=default_dir)
    v_preset = tk.StringVar(value="balanced")
    v_seed = tk.StringVar(value=str(random.randint(1, 99999)))
    v_base = tk.StringVar(value="lida_base")
    v_poly = tk.StringVar(value="high")
    v_count = tk.IntVar(value=1)
    v_height = tk.DoubleVar(value=1.60)

    lang_cur = _get_lang()
    hair_choices = ["auto", *PARAMETRIC_HAIRS] + [
        f"{en} ({ja})" if lang_cur in ("en", "zh") else f"{ja} ({en})" for en, ja in HAIR_TEMPLATE_ALIASES.items()
    ]
    outfit_choices = ["auto", *PARAMETRIC_OUTFITS] + [
        f"{en} ({ja})" if lang_cur in ("en", "zh") else f"{ja} ({en})" for en, ja in OUTFIT_TEMPLATE_ALIASES.items()
    ]
    v_hair = tk.StringVar(value=hair_choices[0])
    v_outfit = tk.StringVar(value=outfit_choices[0])

    def _extract_choice(label: str) -> str:
        text = str(label).strip()
        return text.split(" (", 1)[0].strip() if " (" in text else text

    def _row(lbl_text: str, r: int):
        tk.Label(body_frame, text=lbl_text, bg=T.BG, fg=T.INK_DIM, font=T.ui_font(9), anchor="w").grid(
            row=r, column=0, sticky="w", pady=4, padx=(0, 12)
        )

    body_frame.columnconfigure(1, weight=1)

    _row(_t("プロジェクト名", "Project Name"), 0)
    ttk.Entry(body_frame, textvariable=v_name).grid(row=0, column=1, columnspan=2, sticky="ew", pady=4)

    _row(_t("保存先フォルダ", "Parent Folder"), 1)
    ttk.Entry(body_frame, textvariable=v_dir).grid(row=1, column=1, sticky="ew", pady=4)
    ttk.Button(
        body_frame,
        text=_t("参照…", "Browse…"),
        command=lambda: (d := filedialog.askdirectory(parent=win, initialdir=v_dir.get() or default_dir)) and v_dir.set(d),
    ).grid(row=1, column=2, padx=(6, 0), pady=4)

    _row(_t("プリセット", "Preset"), 2)
    ttk.Combobox(body_frame, textvariable=v_preset, values=list(PRESETS), state="readonly").grid(
        row=2, column=1, columnspan=2, sticky="ew", pady=4
    )

    _row(_t("シード", "Seed"), 3)
    ttk.Entry(body_frame, textvariable=v_seed).grid(row=3, column=1, sticky="ew", pady=4)
    ttk.Button(
        body_frame, text=_t("ランダム", "Random"), command=lambda: v_seed.set(str(random.randint(1, 999999)))
    ).grid(row=3, column=2, padx=(6, 0), pady=4)

    _row(_t("素体（lida_base のみ）", "Base (lida_base Only)"), 4)
    ttk.Combobox(
        body_frame,
        textvariable=v_base,
        values=["lida_base", "small", "tall"],
        state="readonly",
    ).grid(row=4, column=1, columnspan=2, sticky="ew", pady=4)

    _row(_t("ポリゴン密度 (LOD)", "Poly Density (LOD)"), 5)
    ttk.Combobox(body_frame, textvariable=v_poly, values=list(POLY_TIERS), state="readonly").grid(
        row=5, column=1, columnspan=2, sticky="ew", pady=4
    )

    _row(_t("一括生成数", "Batch Count"), 6)
    ttk.Spinbox(body_frame, from_=1, to=100, textvariable=v_count, width=8).grid(
        row=6, column=1, columnspan=2, sticky="w", pady=4
    )

    _row(_t("身長 (m)", "Height (m)"), 7)
    h_val_lbl = tk.Label(body_frame, text="1.60", bg=T.BG, fg=T.RIM, font=T.mono_font(9), width=6, anchor="e")
    h_val_lbl.grid(row=7, column=2, sticky="e", padx=(6, 0))
    ttk.Scale(
        body_frame,
        from_=HEIGHT_MIN,
        to=HEIGHT_MAX,
        variable=v_height,
        orient="horizontal",
        command=lambda val: h_val_lbl.configure(text=f"{float(val):.2f}"),
    ).grid(row=7, column=1, sticky="ew", pady=4)

    _row(_t("髪型（汎用のみ）", "Hair Style (Generic)"), 8)
    ttk.Combobox(body_frame, textvariable=v_hair, values=hair_choices, state="readonly").grid(
        row=8, column=1, columnspan=2, sticky="ew", pady=4
    )

    _row(_t("衣装（汎用のみ）", "Outfit Style (Generic)"), 9)
    ttk.Combobox(body_frame, textvariable=v_outfit, values=outfit_choices, state="readonly").grid(
        row=9, column=1, columnspan=2, sticky="ew", pady=4
    )

    tk.Label(
        body_frame,
        text=_t("シェーダー: クラシックトゥーン固定（bloom=0.0, luster/gloss 無効）", "Shader: Classic Toon enforced (bloom=0.0, no luster/gloss)"),
        bg=T.BG,
        fg=T.INK_DIM,
        font=T.ui_font(8),
        anchor="w",
    ).grid(row=10, column=0, columnspan=3, sticky="w", pady=(4, 2))

    tk.Frame(body_frame, bg=T.BORDER, height=1).grid(row=11, column=0, columnspan=3, sticky="ew", pady=(6, 6))
    tk.Label(
        body_frame,
        text=_t("体型モーフ上書き（0 = プリセット任せ）", "Body Morph Overrides (0 = preset default)"),
        bg=T.BG,
        fg=T.HALO,
        font=T.ui_font(9, "bold"),
        anchor="w",
    ).grid(row=12, column=0, columnspan=3, sticky="w", pady=(0, 4))

    _morph_labels_zh = {
        "weight": "体重", "muscle": "肌肉", "shoulders": "肩宽", "torso": "躯干",
        "waist": "腰围", "hips": "臀宽", "seat": "臀部", "thighs": "大腿",
        "calves": "小腿", "arms": "手臂", "leg_length": "腿长",
        "bust": "胸围", "bust_height": "胸高", "bust_gap": "胸距",
    }
    morph_vars: dict[str, tk.DoubleVar] = {}
    for idx, key in enumerate(DIALOG_MORPH_KEYS):
        r = 13 + idx
        sl = _morph.BY_NAME[key]
        if lang_cur == "en":
            label = MORPH_LABELS_EN.get(key, key)
        elif lang_cur == "zh":
            label = f"{_morph_labels_zh.get(key, key)} ({key})"
        else:
            label = f"{sl.name} ({key})"
        var = tk.DoubleVar(value=0.0)
        morph_vars[key] = var
        _row(label, r)
        val_lbl = tk.Label(body_frame, text="0.00", bg=T.BG, fg=T.RIM, font=T.mono_font(9), width=6, anchor="e")
        val_lbl.grid(row=r, column=2, sticky="e", padx=(6, 0))
        ttk.Scale(
            body_frame,
            from_=-1.0,
            to=1.0,
            variable=var,
            orient="horizontal",
            command=lambda val, l=val_lbl: l.configure(text=f"{float(val):+.2f}"),
        ).grid(row=r, column=1, sticky="ew", pady=2)

    status_var = tk.StringVar(value=_t("準備完了", "Ready"))
    T.status_bar(win, textvariable=status_var)[0].pack(side="bottom", fill="x")

    btn_row = tk.Frame(win, bg=T.BG, padx=16, pady=10)
    btn_row.pack(side="bottom", fill="x")

    def _on_generate():
        try:
            proj = _sanitize_project_name(v_name.get())
            seed_val = int(v_seed.get().strip())
            cnt = int(v_count.get())
            parent_dir = Path(v_dir.get().strip() or default_dir)
            out_path = parent_dir / proj
            morph_ov = {k: round(float(var.get()), 3) for k, var in morph_vars.items() if abs(float(var.get())) > 1e-4}
            status_var.set(_t("生成中…", "Generating…"))
            win.update_idletasks()
            res = generate(
                out_path,
                name=proj,
                preset=v_preset.get(),
                seed=seed_val,
                base=v_base.get(),
                poly=v_poly.get(),
                count=cnt,
                height=float(v_height.get()),
                hair=_extract_choice(v_hair.get()),
                outfit=_extract_choice(v_outfit.get()),
                morph=morph_ov or None,
            )
        except Exception as exc:
            status_var.set(_t("エラー", "Error"))
            messagebox.showerror(_t("生成エラー", "Generation Error"), str(exc), parent=win)
            return

        target = res.get("project") or res.get("out_dir")
        status_var.set(_t(f"生成完了: {target}", f"Generated: {target}"))
        if callable(on_created):
            on_created(Path(target))
        if not owns_root:
            win.destroy()

    T.button(btn_row, _t("キャンセル", "Cancel"), win.destroy, side="right")
    T.button(btn_row, _t("生成する", "Generate"), _on_generate, primary=True, side="right")

    if owns_root:
        win.mainloop()
    return win


# ---------------------------------------------------------------------------
# CLI Registration & Dispatch
# ---------------------------------------------------------------------------


def register(p) -> None:
    p.add_argument(
        "out",
        nargs="?",
        help=_t("出力先フォルダ（例 ../LidaHaloProjects/my_hero）。--list のときは不要", "Output folder (e.g. ../LidaHaloProjects/my_hero). Optional with --list"),
    )
    p.add_argument("--name", help=_t("作品名（省略時はフォルダ名）", "Project name (defaults to folder name)"))
    p.add_argument("--preset", default="random", choices=PRESETS, help=_t("キャラクタープリセット", "Character preset"))
    p.add_argument("--seed", type=int, default=1, help=_t("乱数シード（決定論的）", "Deterministic RNG seed"))
    p.add_argument("--base", help=_t("彫刻済みリダ素体 lida_base のみ: lida_base (default/standard) | small | tall", "Single allowed sculpted base lida_base: lida_base (default/standard) | small | tall"))
    p.add_argument("--poly", choices=POLY_TIERS, help=_t("ポリゴン密度 LOD（crowd/low/medium/high/ultra）", "Poly density LOD tier (crowd/low/medium/high/ultra)"))
    p.add_argument("--max-tris", type=int, help=_t("三角形数の上限予算（自動でLODを選択）", "Max triangle budget (auto-selects LOD tier)"))
    p.add_argument("--count", type=int, default=1, help=_t("一括生成する人数（>1 のとき char_001.. を作成、既定 poly=low）", "Batch count (>1 writes char_001.. with default poly=low)"))
    p.add_argument("--height", type=float, help=_t(f"身長 {HEIGHT_MIN}〜{HEIGHT_MAX} m", f"Height {HEIGHT_MIN}..{HEIGHT_MAX} m"))
    p.add_argument("--hair", help=_t("髪型（long/bob/twintail/ponytail/none または16種の汎用テンプレート。lida は禁止）", "Hair style (parametric or 16 generic templates; lida is blocked)"))
    p.add_argument("--chart", help=_t("髪の設計図（lida は禁止）", "Hair chart (lida is strictly blocked)"))
    p.add_argument("--outfit", help=_t("衣装（dress/bodysuit/none または casual/travel/blouse/kimono。gown は禁止）", "Outfit (dress/bodysuit/none or casual/travel/blouse/kimono; gown is blocked)"))
    p.add_argument("--morph", nargs="+", metavar="KEY=VAL", help=_t("体型モーフ上書き（−1〜1）", "Body morph overrides (-1..1)"))
    p.add_argument("--luster", action="store_true", help=_t("（無効化）クラシックトゥーン固定のため拒否", "(Disabled) rejected; classic toon shader enforced"))
    p.add_argument("--preview", nargs="?", const=True, default=False, metavar="OUT.PNG", help=_t("4方向プレビューPNGを描画", "Render 4-view preview PNG"))
    p.add_argument("--glb", metavar="OUT.GLB", help=_t("GLBに書き出し", "Export character to GLB"))
    p.add_argument("--sliders", action="store_true", help=_t("GLBに28個のモーフスライダーを含める", "Include 28 morph sliders in GLB"))
    p.add_argument("--wings", action="store_true", help=_t("（禁止項目）拒否テスト用", "(Blocked) rejected by policy"))
    p.add_argument("--head-wings", action="store_true", help=_t("（禁止項目）拒否テスト用", "(Blocked) rejected by policy"))
    p.add_argument("--tiara", action="store_true", help=_t("（禁止項目）拒否テスト用", "(Blocked) rejected by policy"))
    p.add_argument("--list", action="store_true", help=_t("使用可能項目と禁止項目をJSONで表示", "List allowed options and blocked items as JSON"))
    p.add_argument("--gui", action="store_true", help=_t("GUIダイアログを開く", "Open Tkinter GUI dialog"))


def command(a) -> dict[str, Any]:
    if getattr(a, "list", False):
        return catalog()
    if getattr(a, "gui", False):
        open_dialog()
        return {"ok": True, "gui": True}
    if not a.out:
        raise ValueError(
            _bilingual(
                "出力フォルダを指定してください（例 python -m halo charagen ../LidaHaloProjects/hero）。一覧は --list",
                "Please specify an output folder (e.g. python -m halo charagen ../LidaHaloProjects/hero). Use --list for options",
                "请指定输出目录（例：python -m halo charagen ../LidaHaloProjects/hero）。使用 --list 查看可用选项",
            )
        )
    return generate(
        a.out,
        name=a.name,
        preset=a.preset,
        seed=a.seed,
        base=a.base,
        poly=a.poly,
        max_tris=a.max_tris,
        count=a.count,
        height=a.height,
        hair=a.hair,
        chart=a.chart,
        outfit=a.outfit,
        morph=a.morph,
        luster=a.luster,
        preview=a.preview,
        glb=a.glb,
        sliders=a.sliders,
        wings=a.wings,
        head_wings=a.head_wings,
        tiara=a.tiara,
    )
