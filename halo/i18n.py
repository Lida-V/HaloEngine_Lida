# Copyright (c) 2026-2027 Lida
"""言語設定・翻訳カタログ（英語 / 日本語。将来の中国語 zh 拡張に対応）。

優先順位:
  1. プロセス内指定 set_lang() / 環境変数 HALO_LANG (en | ja)
  2. ユーザー設定ファイル (lang.json)
  3. リポジトリ直下の release_edition.json の default_lang
  4. OS ロケール (ja で始まれば ja、それ以外は en)
"""
import json
import locale
import os
from pathlib import Path
import sys

ACTIVE_LANGS = ("en", "ja")
PLANNED_LANGS = ("zh",)
APP_DIR_NAME = "LidaHaloEngine"
USER_CONFIG_NAME = "lang.json"
EDITION_FILE = "release_edition.json"
_ROOT = Path(__file__).resolve().parents[1]
_CURRENT = None

LANG_LABELS = {
    "en": "English",
    "ja": "日本語",
    "zh": "中文",
}

CATALOG_EN = {
    # 共通 UI / ヘッダー / ボタン
    "言語": "Language",
    "日本語": "Japanese",
    "英語": "English",
    "保存": "Save",
    "開く": "Open",
    "閉じる": "Close",
    "キャンセル": "Cancel",
    "適用": "Apply",
    "実行": "Run",
    "生成": "Generate",
    "更新": "Refresh",
    "確認": "Confirm",
    "書き出し": "Export",
    "読み込み": "Import",
    "戻る": "Back",
    "次へ": "Next",
    "プレビュー": "Preview",
    "設定": "Settings",
    "ヘルプ": "Help",
    "準備完了": "Ready",
    "処理中...": "Working...",
    "完了": "Done",
    "失敗": "Failed",
    "警告": "Warning",
    "エラー": "Error",
    "状態": "Status",
    "作品": "Project",
    "一覧": "List",
    "検索": "Search",
    "詳細": "Details",
    "元に戻す": "Undo",
    "やり直す": "Redo",
    "削除": "Delete",
    "新規": "New",
    "複製": "Duplicate",
    "名前": "Name",
    "種別": "Type",
    "高さ": "Height",
    "長さ": "Length",
    "色": "Color",
    "半径": "Radius",
    "幅": "Width",
    "奥行き": "Depth",
    "位置": "Position",
    "向き": "Orientation",
    "正面": "Front",
    "横": "Side",
    "後ろ": "Back",
    "全身": "Full Body",
    "顔": "Face",
    "体型": "Body",
    "髪": "Hair",
    "髪型": "Hairstyle",
    "服": "Outfit",
    "衣装": "Outfit",
    "動作": "Motion",
    "表情": "Expression",
    "カメラ": "Camera",
    "照明": "Lighting",
    "背景": "Background",
    "地形": "Terrain",
    "天候": "Weather",
    "季節": "Season",
    "再生": "Play",
    "停止": "Stop",
    "書き出し完了": "Export completed",
    "キャラ自動生成": "Character Generator",
    "キャラ生成": "CharaGen",
    # ライセンス / FANBOX
    "非商用版": "Free (Non-Commercial)",
    "個人商用ライセンス": "Personal Commercial License",
    "法人商用ライセンス": "Corporate Commercial License",
    "商用ライセンス": "Commercial License",
    "商用ライセンス状態を表示（FANBOX）": "Show commercial license status (FANBOX)",
    "更新ライセンス案内": "Upgrade License Notice",
    "FANBOX で商用ライセンスを確認": "View Commercial License on FANBOX",
    "この通知を閉じる": "Dismiss",
    # CLI ヘルプ
    "LidaHaloEngine コマンドライン": "LidaHaloEngine command line",
    "表示言語を確認・変更する（en / ja）": "Show or switch display language (en / ja)",
    "言語コード（en または ja）": "Language code (en or ja)",
    "ユーザー設定に永続保存する": "Persist choice to user config file",
    "標準素体からオリジナルキャラクターを自動生成する": "Generate original characters from standard base bodies",
    "体型モーフを確認・編集・書き出しする": "Inspect, edit, and export body morph sliders",
    "環境診断を実行する": "Run environment diagnostics",
    "動画や画像を確認・出力する": "Inspect and render images or video",
    "髪型の作成・見本適用": "Build and apply hairstyle templates",
    "衣装の作成・見本適用": "Build and apply outfit sewing templates",
    "ワールド編集スタジオを開く": "Open World Studio",
    "モーションスタジオを開く": "Open Motion Studio",
    "映像スタジオを開く": "Open Film Studio",
    "音響スタジオを開く": "Open Sound Studio",
    "CAD 作業台を開く": "Open CAD Workbench",
    "VFX 作業台を開く": "Open VFX Workbench",
    "パーツ作業台を開く": "Open Kit Workbench",
    "統合ハブ HaloStudio を開く": "Open HaloStudio hub",
    "自然言語から制作指示を実行する": "Run production workflows from natural language",
    "商用ライセンスの状態を確認する": "Check commercial license status",
    "出力形式を JSON にする": "Output as JSON",
    "指定したプロジェクト": "Target project",
    "出力先パス": "Output path",
    "乱数シード": "Random seed",
    "プリセット名": "Preset name",
}


def normalize_lang(lang):
    """言語コードを 'en' / 'ja' に正規化する。未対応なら None。"""
    if not isinstance(lang, str):
        return None
    s = lang.strip().lower().replace("_", "-")
    if not s:
        return None
    head = s.split("-", 1)[0]
    if head in ACTIVE_LANGS:
        return head
    return None


def config_path():
    """OS ごとのユーザー設定ファイル lang.json のパスを返す。"""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / APP_DIR_NAME / USER_CONFIG_NAME
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_DIR_NAME / USER_CONFIG_NAME
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / APP_DIR_NAME / USER_CONFIG_NAME


def _read_config_lang():
    path = config_path()
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    if isinstance(data, dict):
        return normalize_lang(data.get("lang"))
    return None


def _read_edition_lang(root=None):
    base = Path(root) if root is not None else _ROOT
    path = base / EDITION_FILE
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None
    if isinstance(data, dict):
        return normalize_lang(data.get("default_lang"))
    return None


def _detect_os_lang():
    candidates = []
    for key in ("LC_ALL", "LC_MESSAGES", "LANG"):
        val = os.environ.get(key)
        if val:
            candidates.append(val)
    try:
        loc = locale.getlocale()[0]
        if loc:
            candidates.append(loc)
    except Exception:
        pass
    if sys.platform == "win32":
        try:
            import ctypes
            lang_id = ctypes.windll.kernel32.GetUserDefaultUILanguage()
            # Primary language ID 0x11 = Japanese
            if (lang_id & 0x3FF) == 0x11:
                return "ja"
        except Exception:
            pass
    for c in candidates:
        s = str(c).strip().lower()
        if s.startswith("ja") or "japanese" in s:
            return "ja"
    return "en"


def get_lang(root=None):
    """現在の表示言語（'en' または 'ja'）を返す。

    優先順位:
      1. set_lang() によるプロセス内指定 / 環境変数 HALO_LANG
      2. ユーザー設定ファイル lang.json
      3. release_edition.json の default_lang（root 指定時はその配下）
      4. OS ロケール（ja で始まれば ja、それ以外は en）
    """
    if _CURRENT in ACTIVE_LANGS:
        return _CURRENT
    env_lang = normalize_lang(os.environ.get("HALO_LANG"))
    if env_lang is not None:
        return env_lang
    cfg_lang = _read_config_lang()
    if cfg_lang is not None:
        return cfg_lang
    ed_lang = _read_edition_lang(root=root)
    if ed_lang is not None:
        return ed_lang
    return _detect_os_lang()


def is_en(root=None):
    """現在が英語モードなら True。"""
    return get_lang(root=root) == "en"


def is_ja(root=None):
    """現在が日本語モードなら True。"""
    return get_lang(root=root) == "ja"


def set_lang(lang, persist=False):
    """表示言語を切り替え、子プロセス継承のため HALO_LANG も更新する。"""
    global _CURRENT
    norm = normalize_lang(lang)
    if norm is None:
        allowed = ", ".join(ACTIVE_LANGS)
        raise ValueError(f"Unsupported language: {lang!r} (expected one of: {allowed})")
    _CURRENT = norm
    os.environ["HALO_LANG"] = norm
    if persist:
        path = config_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"lang": norm}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return norm


def reset_lang():
    """プロセス内の上書き状態を解除する（主にテスト用）。"""
    global _CURRENT
    _CURRENT = None


def toggle_lang(persist=True):
    """'en' と 'ja' を切り替え、HALO_LANG と必要なら設定ファイルを更新する。"""
    nxt = "ja" if get_lang() == "en" else "en"
    return set_lang(nxt, persist=persist)


def lang_label(lang=None):
    """言語コードを表示名へ変換する。"""
    cur = normalize_lang(lang) if lang is not None else get_lang()
    if cur is None and isinstance(lang, str):
        return LANG_LABELS.get(lang.strip().lower(), lang)
    return LANG_LABELS.get(cur, "English")


def t(ja, en=None, zh=None, **fmt):
    """現在言語に応じた文字列を返す。en 省略時は CATALOG_EN を参照する。"""
    lang = get_lang()
    if lang == "en":
        text = en if en is not None else CATALOG_EN.get(ja, ja)
    elif lang == "zh" and zh is not None:
        text = zh
    else:
        text = ja
    if fmt:
        return text.format(**fmt)
    return text
