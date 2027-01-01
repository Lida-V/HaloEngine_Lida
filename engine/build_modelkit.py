# Copyright (c) 2026 Lida
"""制作コアと制作机を Python zipapp にする。"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]

# 入力ファイルの相対パスは呼び出し元から解決する。単体版だけをランチャーの隣から開く。
MAC_COMMAND = b'''#!/bin/sh
set -eu
exec python3 -X utf8 "$(dirname "$0")/HaloModel.pyz" desk "$@"
'''


def pack(out):
    files = ["halo/__init__.py", "halo/modelkit.py", "halo/core/__init__.py",
             "halo/core/coords.py", "halo/core/glb.py", "halo/core/mac_tk.py",
             "halo/ui/__init__.py", "halo/ui/theme.py", "halo/ui/icons.py", "halo/ui/widgets.py"]
    for extra in ("assets/ui/halo_emblem_24.png", "assets/ui/halo_emblem_32.png", "assets/ui/halo_header_strip.png"):
        if (ROOT/extra).is_file():
            files.append(extra)
    for folder in ("halo/modeling", "halo/kit"):
        files.extend(p.relative_to(ROOT).as_posix() for p in (ROOT/folder).glob("*.py"))
    sources = {name: (ROOT/name).read_bytes() for name in files}
    sources["__main__.py"] = b"from halo.modelkit import main\nraise SystemExit(main())\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(out, "x") as archive:
        for name, source in sorted(sources.items()):
            # OS、ビルド時刻と圧縮ライブラリに依存させない。
            info = ZipInfo(name)
            info.create_system = 3
            archive.writestr(info, source)


def bundle(out):
    """3 OSの圧縮用ライブラリ、同梱ライセンス、操作例を持ち出す。"""
    work = ROOT/"work/MC36"
    files = ["codecs/src/LICENSE.md", "extended/tracks.glb", "extended/draco.glb", "extended/khr.glb"]
    for name, lib, ext in (("win32-amd64-cp313","meshopt.dll","pyd"),
                           ("linux-x86_64-cp312","meshopt.so","so"),
                           ("darwin-arm64-cp313","meshopt.dylib","so"),
                           ("darwin-x86_64-cp313","meshopt.dylib","so")):
        directory = work/"codecs"/name
        if not (directory/("modelkit_live"+Path(lib).suffix)).is_file():
            raise FileNotFoundError(f"{name} の再生器は engine/build_modelkit_live.py で作成します")
        if not (directory/lib).is_file() or not list(directory.glob(f"DracoPy.*.{ext}")):
            raise FileNotFoundError(f"{name} の復号器を準備してください")
        files.extend(p.relative_to(work).as_posix() for p in directory.rglob("*") if p.is_file()
                     and (p.suffix in (".dll",".pyd",".so",".dylib") or "licenses" in p.parts))
    sources = {name:(work/name).read_bytes() for name in sorted(files)}
    sources["extended/scene37.json"] = (ROOT/"work/MC37/Windows/scene.json").read_bytes()
    with TemporaryDirectory() as tmp:
        archive = Path(tmp)/"HaloModel.pyz"
        pack(archive)
        sources["HaloModel.pyz"] = archive.read_bytes()
    sources["ModelKit.cmd"] = (
        '@echo off\r\npython -X utf8 "%~dp0HaloModel.pyz" desk %*\r\nif errorlevel 1 pause\r\n'
    ).encode("ascii")
    sources["ModelKit.command"] = MAC_COMMAND
    sources["README.txt"] = """Halo Model   /   MC37

ZIPをすべて展開してから、展開先で使います。Python、NumPy、Pillow、Tkが必要です。
Windowsでは ModelKit.cmd を開きます。GLB・glTF・設計JSONのいずれかを1つドロップしても開けます。
Linuxでは python3 HaloModel.pyz desk を実行します。
macOSは仮対応です。ターミナルで sh ModelKit.command を実行します。実機未検証です。

「開く」で extended/tracks.glb を選び、「風の変化」を再生します。
時刻を1秒にして「編集項目」の「拡縮 / 先端 / 風の変化 #1」を選びます。
values の3行目の先頭を0.92に変更し、「変更を適用」で帆の形を確認できます。
編集を続けるには「別名保存」でJSONを残します。GLB圧縮は「なし」が既定です。
meshoptとkhrは頂点と面順を保ちます。dracoは位置を20ビットに量子化します。

「開く」で extended/scene37.json を選び、「シーン」で背景と全体を切り替えます。
「編集項目」でカメラの投影と配置、シーン構成、法線・接線の変形を変更できます。
外部バッファのあるGLBやglTFは、同じフォルダ内の相対参照を使います。URLは開けません。
2,048三角形以上の標準材質や無地表示ではCPU再生器を自動使用します。
時間つまみを動かして「ここから」「ここまで」を押すと、終了時刻の直前までを繰り返します。「全区間」で解除。
「前コマ」「次コマ」で区間内を1コマずつ移動します。区間をすべて先読みできたときは、遅れてもコマを飛ばしません。
「先読み」は現在の向きと表示設定で区間の先頭から最大120コマを用意します。終了後に「再生」。
準備中は「中止」で停止します。視点・表示・設計が変わると先読みした内容を破棄します。
「精密」で反射・発光・透過と影を確認できます。最大1024角までCPUで並列に描画します。
「再生」は先読みなしでも使えます。再生間隔は40ミリ秒が目標です。32コマ以内の動作が遅れたら、描いたコマを次の周に再利用します。
長い動作は遅れるとコマを飛ばします。全コマを見る場合は120コマ以内の区間を「先読み」してください。
確認図の出力例は python HaloModel.pyz build mill.json --out check --views --quality です。
圧縮の例は extended/draco.glb と extended/khr.glb です。codecs は単体版の横に置きます。
同梱のライブラリはWindows x64とmacOS 11以降のarm64・x86_64でCPython 3.13用、
Ubuntu x64でCPython 3.12用です。macOS版は仮ビルドで、署名・公証と実機試験は行っていません。
DracoPy 2.2.0   https://pypi.org/project/DracoPy/2.2.0/
meshoptimizer v1.3   https://github.com/zeux/meshoptimizer/tree/v1.3
ライセンスは codecs 内の各 licenses/LICENSE と src/LICENSE.md にあります。
""".encode("utf-8")
    out.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(out, "x") as z:
        for name, data in sources.items():
            info = ZipInfo(name)
            info.create_system = 3
            info.external_attr = (0o100755 if name.endswith(".command") else 0o100644)<<16
            z.writestr(info, data, compress_type=ZIP_DEFLATED)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--bundle", action="store_true", help="復号器付きZIPを作成")
    args = parser.parse_args()
    try:
        out = args.out or ROOT/"work/MC36"/("HaloModel.zip" if args.bundle else "HaloModel.pyz")
        (bundle if args.bundle else pack)(out)
    except OSError as exc:
        parser.error(str(exc))
    print(out)
