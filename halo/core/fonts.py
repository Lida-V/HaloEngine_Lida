# Copyright (c) 2026 Lida
"""図とゲームの文字に使う日本語フォントを、OSに合わせて探す。フォントは同梱しない。"""
from functools import lru_cache
import os
from pathlib import Path
import shutil
import subprocess
import sys

BOLD = ("NotoSansJP-Bold.otf", "NotoSansJP-Bold.ttf", "YuGothB.ttc", "meiryob.ttc", "BIZ-UDGothicB.ttc", "msgothic.ttc")
PLAIN = ("meiryo.ttc", "YuGothM.ttc", "BIZ-UDGothicR.ttc", "msgothic.ttc")
MAC = ("/System/Library/Fonts/ヒラギノ角ゴシック W{}.ttc", "/System/Library/Fonts/Hiragino Sans GB.ttc")
HOW = {"darwin": "環境変数 HALO_FONT にフォントの場所を書いてください"}.get(sys.platform, "sudo apt install fonts-noto-cjk を実行するか、環境変数 HALO_FONT にフォントの場所を書いてください")


@lru_cache(None)
def find(bold=True, first=None):
    """→ ファイルの場所。first は Windows で先に試す名前。HALO_FONT、Windows、macOS、fontconfig、WSLから見えるWindows の順"""
    given = os.environ.get("HALO_FONT")
    if given:
        if not Path(given).is_file():
            raise RuntimeError(f"HALO_FONT のフォントがありません：{given}")
        return given
    names = ((first,) if first else ()) + (BOLD if bold else PLAIN)
    if sys.platform == "win32":
        places = [Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / n for n in (*names, *BOLD)]
    elif sys.platform == "darwin":
        places = [Path(p.format(6 if bold else 3)) for p in MAC]
    else:
        places, last = [], []
        if shutil.which("fc-match"):
            r = subprocess.run(["fc-match", "-f", "%{file}|%{weight}|%{embolden}|%{lang}", ":lang=ja" + (":bold" if bold else "")], capture_output=True, encoding="utf8", errors="replace")
            file, weight, faked, lang = (r.stdout.split("|", 3) + ["", "", ""])[:4]
            if "ja" in lang.split("|"):         # 日本語を持たないフォントも返るので、確かめる
                heavy = weight.replace(".", "").isdigit() and float(weight) >= 180 and faked != "True"      # 細い文字に「太くして使う」印だけ付いて返ることがある
                (places if heavy or not bold else last).append(Path(file))      # 太字が無い端末では細い物が返る。ほかを先に探す
        places += [Path("/mnt/c/Windows/Fonts") / n for n in (*names, *BOLD)] + last
    for p in places:
        if p.is_file():
            return str(p)
    raise RuntimeError("日本語のフォントが見つかりません。" + (HOW if sys.platform != "win32" else "環境変数 HALO_FONT にフォントの場所を書いてください"))


def font(size, bold=True, first=None):
    from PIL import ImageFont
    return ImageFont.truetype(find(bold, first), size)
