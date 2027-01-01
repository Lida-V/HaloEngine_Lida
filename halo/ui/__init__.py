# Copyright (c) 2026 Lida
"""HALO OBSIDIAN — LidaHaloEngine 共通UIデザインシステム。"""
from .theme import (
    VOID, BG, SURFACE, RAISED, HOVER, BORDER, BORDER_HI,
    HALO, HALO_BRIGHT, HALO_DEEP, HALO_TINT, RIM,
    CRYSTAL, CRYSTAL_BRIGHT, CRYSTAL_DEEP, CRYSTAL_TINT,
    INK, INK_DIM, INK_MUTED, INK_ON_HALO,
    OK, WARN, ERR,
    PALETTE, VFX_COLORS,
    ui_font, mono_font, brand_font,
    dwm_dark, set_icon, apply, style_toplevel,
    header, button, status_bar, section_label,
    styled_listbox, styled_text, emblem_image,
)

# HTMLの比較画面はディスプレイやTkを必要としない。
# デスクトップ部品を要求された時だけ従来と同じ名前で公開する。
_WIDGETS = ("HaloButton", "HaloSegment", "HaloSection", "HaloSlider",
            "ViewportFrame", "telemetry_pill", "crystal_divider")


def __getattr__(name):
    if name not in _WIDGETS:
        raise AttributeError(name)
    from . import widgets
    value = getattr(widgets, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()).union(_WIDGETS))


__all__ = [
    "VOID", "BG", "SURFACE", "RAISED", "HOVER", "BORDER", "BORDER_HI",
    "HALO", "HALO_BRIGHT", "HALO_DEEP", "HALO_TINT", "RIM",
    "CRYSTAL", "CRYSTAL_BRIGHT", "CRYSTAL_DEEP", "CRYSTAL_TINT",
    "INK", "INK_DIM", "INK_MUTED", "INK_ON_HALO",
    "OK", "WARN", "ERR",
    "PALETTE", "VFX_COLORS",
    "ui_font", "mono_font", "brand_font",
    "dwm_dark", "set_icon", "apply", "style_toplevel",
    "header", "button", "status_bar", "section_label",
    "styled_listbox", "styled_text", "emblem_image",
    *_WIDGETS,
]
