# Copyright (c) 2026 Lida
"""GB02 署名済み単体アプリの最低macOSを、展開後の中身から調べる（Macの開発ツールが必要）。

    python3 engine/check_mac_app.py "広場のたからさがし.app" --target 14.0

アプリを起動・変更しない。対象OSを指定すると、その版で開けない原因も列挙する。
署名の整合性とarm64版のビルド条件を調べる。公証や実際の描画は別に確認する。
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import plistlib
import re
import subprocess
import sys
from xml.parsers.expat import ExpatError


def version(s):
    if not isinstance(s, str) or not re.fullmatch(r"[0-9]+(?:\.[0-9]+){0,2}", s):
        raise ValueError(f"macOSの版を指定してください（例 14.0）：{s!r}")
    return tuple(int(x) for x in (s.split(".") + ["0", "0"])[:3])


def label(v):
    return ".".join(map(str, v if v[2] else v[:2]))


def minimum(commands):
    """otool -l のうちmacOSの最小版だけを使う。SDKの版やiOS用バイナリを拾わない。"""
    match = re.search(r"cmd LC_BUILD_VERSION\s+cmdsize \d+\s+platform (?:1|MACOS)\s+minos ([\d.]+)", commands)
    if not match:
        match = re.search(r"cmd LC_VERSION_MIN_MACOSX\s+cmdsize \d+\s+version ([\d.]+)", commands)
    if not match:
        raise ValueError("arm64用macOSの最低版を取得できません")
    return version(match[1])


def inspect(bundle, target=None):
    bundle = bundle.resolve()
    contents = bundle / "Contents"
    with (contents / "Info.plist").open("rb") as f:
        info = plistlib.load(f)
    if not isinstance(info, dict):
        raise ValueError("Info.plistの形式が不正です")
    declared = version(info.get("LSMinimumSystemVersion"))
    exe = info.get("CFBundleExecutable")
    if not isinstance(exe, str) or not exe or Path(exe).name != exe:
        raise ValueError("起動ファイル名が不正です")
    launcher = contents / "MacOS" / exe
    if not os.access(launcher, os.X_OK):
        raise ValueError("起動ファイルの実行権限がありません")
    signed = subprocess.run(["/usr/bin/codesign", "--verify", "--strict", str(bundle)], capture_output=True, text=True)
    if signed.returncode:
        raise ValueError(f"署名の検証に失敗しました。{signed.stderr.strip()}")

    data = contents / "Resources/data"
    for path in (launcher, data / "app/start.pyc", data / "runtime/lib/libpython.dylib",
                 data / "app/bin/sdl/darwin-arm64/libSDL3.dylib", data / "app/bin/gpu/darwin-arm64/libMoltenVK.dylib"):
        if not path.is_file() or not path.resolve().is_relative_to(bundle):
            raise ValueError(f"アプリ内に必要なファイルがありません。{path.relative_to(bundle)}")

    # GB02は起動器とdylib、Python拡張を同梱する。壊れた拡張も数え落とさない。
    files = [launcher] + sorted(p for p in contents.rglob("*") if p.suffix in (".dylib", ".so"))
    for path in files:
        if not path.is_file() or not path.resolve().is_relative_to(bundle):
            raise ValueError(f"アプリ内に部品がありません。{path.relative_to(bundle)}")
    names = [p.relative_to(bundle).as_posix() for p in files]
    versions = {}
    for i in range(0, len(names), 64):
        group = names[i:i + 64]
        run = subprocess.run(["/usr/bin/otool", "-arch", "arm64", "-l", *group], cwd=bundle, capture_output=True, text=True)
        if run.returncode:
            raise ValueError(f"otoolで読み取れません。{run.stderr.strip()}")
        # otoolは指定したCPUが無くても成功終了することがある。入力ごとに結果を突き合わせる。
        headers = list(re.finditer(r"^(Contents/.+?)(?: \(architecture arm64\))?:$", run.stdout, re.M))
        for j, h in enumerate(headers):
            end = headers[j + 1].start() if j + 1 < len(headers) else len(run.stdout)
            try:
                versions[h[1]] = minimum(run.stdout[h.end():end])
            except ValueError as e:
                raise ValueError(f"{h[1]}　{e}") from e
        for name in group:
            if name not in versions:
                raise ValueError(f"arm64版を確認できません。{name}")

    required = max(versions.values())
    errors = []
    if required > declared:
        errors.append(f"Info.plistの指定より新しいmacOS {label(required)} が必要です")
    if target and max(declared, required) > target:
        errors.append(f"macOS {label(target)} は対象にできません")
    limit = min(declared, target) if target else declared
    return dict(ok=not errors, signature=True, architecture="arm64", declared=label(declared),
                required=label(required), target=label(target) if target else None, files=len(files),
                counts=Counter(label(v) for v in versions.values()),
                limiting=[name for name, v in versions.items() if v == required],
                incompatible={name: label(v) for name, v in versions.items() if v > limit}, errors=errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--target", help="動かしたいmacOSの版")
    args = parser.parse_args()
    try:
        if sys.platform != "darwin":
            raise ValueError("Appleの開発ツールを使えるMacで実行してください")
        result = inspect(args.bundle, version(args.target) if args.target is not None else None)
    except (ValueError, OSError, plistlib.InvalidFileException, ExpatError) as e:
        result = dict(ok=False, errors=[str(e)])
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
