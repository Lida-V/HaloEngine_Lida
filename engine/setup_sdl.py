# Copyright (c) 2026 Lida
"""OS04 SDL3を公式の配布元から取得し、bin/sdl へ置く。利用者が実行したときだけ通信する。

    python engine/setup_sdl.py                  この端末用
    python engine/setup_sdl.py --from ファイル   取得済みのファイルから
Windows は公式のDLL。macOS は brew install sdl3、Linux は端末の libsdl3 を使う。
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from halo import window

RELEASE = "3.4.22"
URL = f"https://github.com/libsdl-org/SDL/releases/download/release-{RELEASE}/"
FILES = {"win32-amd64": (f"SDL3-{RELEASE}-win32-x64.zip", "274a51d063f1e66dc4a529af80e52e5f9de382be3f045b84f0560d76b277f417")}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--from", dest="source", type=Path)
    a = p.parse_args()
    here = window.target()
    if here not in FILES:
        raise SystemExit("公式の配布にこのOS用のファイルはありません。" + ("brew install sdl3" if sys.platform == "darwin" else "libsdl3 を端末に入れるか、HALO_SDL に場所を指定してください"))
    name, digest = FILES[here]
    if a.source:
        data = a.source.read_bytes()
    else:
        with urllib.request.urlopen(urllib.request.Request(URL + name, headers={"User-Agent": "curl"}), timeout=60) as r:
            data = r.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise SystemExit(f"{name} の中身が公式のハッシュと合いません。使わずに終わります")
    dest = ROOT / "bin/sdl" / here / window.FILES[sys.platform]
    dest.parent.mkdir(parents=True, exist_ok=True)
    fresh = dest.with_suffix(".next")
    fresh.write_bytes(zipfile.ZipFile(io.BytesIO(data)).read(dest.name))
    os.replace(fresh, dest)
    print(json.dumps(dict(path=str(dest), release=RELEASE, bytes=dest.stat().st_size, version=window.sdl().found), ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
