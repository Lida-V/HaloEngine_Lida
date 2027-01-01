#!/bin/sh
# bin/launcher/darwin-arm64/halo_launcher を作る（macOS、Xcode のコマンドラインツール）。書き出すアプリに写す起動用プログラム
set -eu
cd "$(dirname "$0")/.."
out=bin/launcher/darwin-arm64
mkdir -p "$out"
xcrun clang -arch arm64 -mmacosx-version-min=11.0 -std=c11 -O2 -Wall -Wextra -Werror engine/launcher_mac.c -o "$out/halo_launcher.new"
strip -x "$out/halo_launcher.new"
codesign --force --sign - --identifier halo_launcher "$out/halo_launcher.new"
mv "$out/halo_launcher.new" "$out/halo_launcher"
