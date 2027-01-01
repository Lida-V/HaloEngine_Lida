# Copyright (c) 2026 Lida
"""任意のRust計算ライブラリ（RS02）を作る。ツールの取得・PATHの変更はしない。

python engine/build_rs.py          bin/rs/<OS>-<CPU>/ に置く
python engine/build_rs.py --linux  WindowsのEI15のツールでLinux x86_64版を作る
python engine/build_rs.py --macos  WindowsのEI15のツールでmacOS arm64版を作る（標準ライブラリ配置時）
python engine/build_rs.py --cpp    比較用のC++版（RS08）と網目検査のRust版（RS03）も work に作る（Windows）
python engine/build_rs.py --compare-only  配布版を触らずRS03・08の比較用2本だけを作る（Windows）
rustc は 環境変数 HALO_RUSTC、work/NS09/rust、PATH の順に探す。
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "engine/halo_rs.rs"
sys.path.insert(0, str(ROOT))
from halo import native_rs


def rustc():
    exe = "rustc.exe" if sys.platform == "win32" else "rustc"
    for path in (os.environ.get("HALO_RUSTC"), ROOT / "work/NS09/rust/bin" / exe, shutil.which("rustc")):
        if path and Path(path).is_file():
            return str(path)
    raise SystemExit("rustc がありません。HALO_RUSTC に場所を指定してください")


def compile_lib(args, linux=False, *, target_platform=None):
    """WindowsからLinux/macOS用の共有ライブラリを作るときだけEI15の道具を使う。"""
    if linux and target_platform == "macos":
        raise ValueError("--linux と --macos は同時に指定できません")
    if target_platform is None:
        target_platform = "linux" if linux else None
    if target_platform is None:
        subprocess.run(args, check=True)
        return
    if target_platform not in ("linux", "macos"):
        raise ValueError(f"未対応の target_platform です: {target_platform}")
    base = ROOT / "work/EI15"
    if target_platform == "linux":
        if sys.platform != "win32":
            raise SystemExit("--linux はWindowsからのクロスビルド専用です。現地では指定を外してください")
        target = "x86_64-unknown-linux-gnu"
        sysroot = base / f"rust-std-1.101.0-{target}" / f"rust-std-{target}"
        linker = ROOT / "engine/ei_linux_link.cmd"
        for path in (sysroot / "lib/rustlib" / target / "lib", base / "tools/ziglang/zig.exe", linker):
            if not path.exists():
                raise SystemExit(f"Linux用のビルドに必要なファイルがありません　{path}")
        version = subprocess.check_output([args[0], "-V"], text=True)
        if not version.startswith("rustc 1.101.0 "):
            raise SystemExit("EI15のLinux用標準ライブラリには rustc 1.101.0 が必要です")
    else:
        if sys.platform != "win32":
            raise SystemExit("--macos はWindowsからのクロスビルド専用です。macOS 端末上では指定を外してください")
        target = "aarch64-apple-darwin"
        custom_sysroot = os.environ.get("HALO_RUST_DARWIN_SYSROOT")
        sysroot = (
            Path(custom_sysroot)
            if custom_sysroot
            else base / f"rust-std-1.101.0-{target}" / f"rust-std-{target}"
        )
        linker = ROOT / "engine/ei_macos_link.cmd"
        std_lib_dir = sysroot / "lib/rustlib" / target / "lib"
        if not std_lib_dir.exists():
            raise SystemExit(
                f"macOS用標準ライブラリ（rust-std-1.101.0-{target}）がありません。"
                f"HALO_RUST_DARWIN_SYSROOT または work/EI15/rust-std-1.101.0-{target}/rust-std-{target} へ配置するか、"
                f"macOS 端末上で python3 engine/build_rs.py を実行してください（未確認: {std_lib_dir}）"
            )
        for path in (base / "tools/ziglang/zig.exe", linker):
            if not path.exists():
                raise SystemExit(f"macOS用のビルドに必要なファイルがありません　{path}")
        version = subprocess.check_output([args[0], "-V"], text=True)
        if not version.startswith("rustc 1.101.0 "):
            raise SystemExit("EI15のmacOS用標準ライブラリには rustc 1.101.0 が必要です")
    env = dict(os.environ, ZIG_GLOBAL_CACHE_DIR=str(base / "cache"))
    subprocess.run([*args, "--target", target, "--sysroot", str(sysroot), f"-Clinker={linker}"],
                   env=env, check=True)


def build(dest, option=None, *, linux=False, macos=False):
    """別の場所で作って読み込みまで確かめ、最後に差し替える。失敗時は前の版を残す。"""
    if linux and macos:
        raise ValueError("--linux と --macos は同時に指定できません")
    compiler = rustc()
    is_darwin = macos or (not linux and sys.platform == "darwin")
    name = "libhalo_rs.dylib" if is_darwin else ("libhalo_rs.so" if linux else native_rs.library())
    target_platform = "macos" if macos else ("linux" if linux else None)
    target_name = "darwin-arm64" if macos else ("linux-amd64" if linux else native_rs.target())
    with tempfile.TemporaryDirectory(prefix="halo_rs_", ignore_cleanup_errors=True) as tmp:
        out = Path(tmp) / name
        args = [compiler, "--edition=2021", "--crate-type=cdylib", "--crate-name=halo_rs",
                "-Copt-level=3", "-Cstrip=symbols", "-Dwarnings", f"--remap-path-prefix={ROOT}=.",
                str(SOURCE), "-o", str(out)]
        args += ["--check-cfg", "cfg(fault, compare, direct_gamma)"] + (["--cfg", option] if option else [])
        if is_darwin:
            args.append("-Clink-arg=-Wl,-install_name,@rpath/libhalo_rs.dylib")
        # MSVCの時刻とデバッグ識別子を内容に基づいて決め、別の場所でも配布版を再現する。
        if not linux and not macos and sys.platform == "win32":
            host = subprocess.check_output([compiler, "-vV"], text=True)
            if any(line.startswith("host: ") and line.endswith("-windows-msvc") for line in host.splitlines()):
                args.append("-Clink-arg=/Brepro")
        compile_lib(args, linux, target_platform=target_platform)
        version = subprocess.run([compiler, "-V"], check=True, stdout=subprocess.PIPE, encoding="utf8").stdout.strip()
        info = dict(abi=native_rs.ABI, compiler=version, target=target_name,
                    source_sha256=native_rs.source_hash(SOURCE),
                    library_sha256=hashlib.sha256(out.read_bytes()).hexdigest(), bytes=out.stat().st_size)
        dest.mkdir(parents=True, exist_ok=True)
        final = dest / name
        fresh = final.with_suffix(".next")
        shutil.copyfile(out, fresh)
        if final.exists():
            # 使用中のDLLは上書きできないが、名前は変えられる。
            old = final.with_suffix(f".{os.getpid()}.old")
            os.replace(final, old)
            try:
                old.unlink()
            except OSError:
                pass
        os.replace(fresh, final)
    (dest / "build.json").write_text(json.dumps(info, ensure_ascii=False, indent=1) + "\n", "utf8", newline="\n")
    return dict(info, path=str(final))


def cpp(dest):
    if sys.platform != "win32":
        raise SystemExit("--cpp の比較版は Windows 専用です")
    dest.mkdir(parents=True, exist_ok=True)
    where = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    vs = subprocess.run([str(where), "-latest", "-products", "*", "-requires",
                         "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
                        check=True, stdout=subprocess.PIPE, encoding="utf8").stdout.strip()
    with tempfile.TemporaryDirectory(prefix="halo_ref_", ignore_cleanup_errors=True) as tmp:
        script = Path(tmp) / "build.cmd"
        script.write_text(f'@call "{vs}\\VC\\Auxiliary\\Build\\vcvars64.bat" >nul || exit /b 1\n'
                          "@cl /nologo /utf-8 /O2 /fp:precise /MT /EHsc /std:c++17 /W4 /WX /LD ref.cpp /Feref.dll\n",
                          "ascii")
        shutil.copyfile(ROOT / "engine/halo_rs_ref.cpp", Path(tmp) / "ref.cpp")
        subprocess.run(["cmd", "/c", str(script)], check=True, cwd=tmp)
        shutil.copyfile(Path(tmp) / "ref.dll", dest / "halo_rs_ref.dll")
    return str(dest / "halo_rs_ref.dll")


def comparison():
    dest = ROOT / "work/RS03/compare"
    source = ROOT / "engine/halo_rs_ref.cpp"
    rs_hash, cpp_hash = map(native_rs.source_hash, (SOURCE, source))
    path = Path(cpp(ROOT / "work/RS08"))
    lib = build(dest, "compare")
    if rs_hash != lib["source_sha256"] or cpp_hash != native_rs.source_hash(source):
        raise RuntimeError("比較版の作成中にソースが更新されました。再実行してください")
    meta = dict(rust_source=rs_hash, rust_library=lib["library_sha256"],
                cpp_source=cpp_hash, cpp_library=hashlib.sha256(path.read_bytes()).hexdigest())
    (dest/"pair.json").write_text(json.dumps(meta, indent=1)+"\n", "utf8", newline="\n")
    return dict(cpp=str(path), compare=lib["path"])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cpp", action="store_true")
    group.add_argument("--compare-only", action="store_true")
    group.add_argument("--linux", action="store_true")
    group.add_argument("--macos", action="store_true")
    parser.add_argument("--test-faults", action="store_true", help="異常試験用の別ファイルもworkに作る")
    args = parser.parse_args()
    if args.compare_only:
        if args.test_faults:
            parser.error("--compare-only と --test-faults は同時に指定できません")
        print(json.dumps(comparison(), ensure_ascii=False))
        sys.exit(0)
    if args.macos:
        dest = ROOT / "bin/rs/darwin-arm64"
    elif args.linux:
        dest = ROOT / "bin/rs/linux-amd64"
    else:
        dest = native_rs.folder()
    report = build(dest, linux=args.linux, macos=args.macos)
    if args.test_faults:
        os_dir = "Darwin" if args.macos else ("Linux" if args.linux else platform.system())
        place = ROOT / "work/RS02" / os_dir / "fault"
        report["fault"] = build(place, "fault", linux=args.linux, macos=args.macos)["path"]
    if args.cpp:
        report.update(comparison())
    print(json.dumps(report, ensure_ascii=False))
