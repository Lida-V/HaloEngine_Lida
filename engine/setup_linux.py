# Copyright (c) 2026 Lida
"""Linux の制作機へ、任意の部品を入れる（OS09）。端末には入れず work/OS09 の中だけに置く。配布物には含めない。

    python3 engine/setup_linux.py            無い物を取得して展開（合計約60 MB。Python 3.12・x64）
    python3 engine/setup_linux.py --list     何を取得するかだけを表示

動画の書き出しには ffmpeg が要る。普通は sudo apt install ffmpeg。端末へ入れられないときは、
展開した ffmpeg と ffprobe を work/OS09/ffmpeg へ置くか、環境変数 HALO_FFMPEG に場所を書く。
"""
import hashlib
import json
from pathlib import Path
import sys
import urllib.request
import zipfile

BASE = Path(__file__).resolve().parents[1] / "work/OS09"
FILES = {   # 名前: (使う所, SHA-256)
    "opencv_python_headless-5.1.0.95-cp37-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.whl":
        ("効果の編集、画像の照合（Apache-2.0）", "93cc83677f07791a9d3284bb6b9bbf7c2ffcca05aabcee239e68ca4abaf50aa1"),
    "ipctk-1.6.2-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl":
        ("布のコマ間の検査 physics.ipc（MIT）", "7b443bd93824a13b1164855e7c2e02589da3baffe445d430558b4e4371a69181"),
}


def install():
    if sys.platform != "linux" or sys.version_info[:2] != (3, 12):
        raise SystemExit("Linux x64 / Python 3.12 用です。ほかの版では pip install opencv-python-headless ipctk を使ってください")
    store = BASE / "download"
    store.mkdir(parents=True, exist_ok=True)
    for name, (_, want) in FILES.items():
        path = store / name
        if not path.is_file():
            package, version = name.split("-")[:2]
            meta = json.load(urllib.request.urlopen(f"https://pypi.org/pypi/{package}/{version}/json", timeout=30))
            data = urllib.request.urlopen(next(d["url"] for d in meta["urls"] if d["filename"] == name), timeout=300).read()
        else:
            data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != want:
            raise SystemExit(f"SHA-256 が異なります {name}")
        path.write_bytes(data)
        with zipfile.ZipFile(path) as z:
            z.extractall(BASE / "linux")
        print("準備しました", name.split("-")[0])
    print("使うとき  PYTHONPATH に work/OS09/linux を加えてください（ipctk は自動で見つけます）")


if __name__ == "__main__":
    if "--list" in sys.argv:
        for n, (use, _) in FILES.items():
            print(n, use)
    else:
        install()
