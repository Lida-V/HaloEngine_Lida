"""検証済みのローカルwheelだけを専用フォルダに展開する。自動取得なし。"""
from pathlib import Path
import argparse
import hashlib
import platform
import sys
import zipfile

BASE = Path(__file__).resolve().parents[1] / "work/NS02"
VERSION = "8.0.1.2.0"
TARGETS = {
    "win32-amd64-cp313": ("win_amd64", "8b22d7848578db90e3196e7e41e7c61470599e2aae295dc8e2859319be33149a"),
    "linux-x86_64-cp312": ("manylinux_2_28_x86_64", "f3165f36899ed54bb1d44860e26f3c533b01521bcc2f5ff0783714a3eaad6130"),
    "darwin-arm64-cp313": ("macosx_11_0_arm64", "8f201cd12f660bd9b8f59faa3cb6d722a867957cc76f2f21d311585a6f028d74"),
}


def host():
    return f"{sys.platform}-{platform.machine().lower()}-cp{sys.version_info.major}{sys.version_info.minor}"


def install(target):
    tag, sha = TARGETS[target]
    abi = target.split("-")[-1]
    wheels = {
        f"cadquery_ocp_novtk-{VERSION}-{abi}-{abi}-{tag}.whl": sha,
        f"cadquery_ocp_proxy-{VERSION}-py3-none-any.whl": "8b72d2a3c70d4da65e076dab6b526cce754a6f8a63c1c6881954ae034299be8c",
    }
    out = BASE / target
    for name, expected in wheels.items():
        path = BASE / "packages" / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise SystemExit(f"未取得またはSHA-256不一致 {path}")
    for name in wheels:
        with zipfile.ZipFile(BASE / "packages" / name) as z:
            z.extractall(out)
    for filename in ("BUILD-MANIFEST.txt", "THIRD-PARTY-NOTICES.txt", "CORRESPONDING-SOURCE.txt"):
        if not (out / "OCP" / filename).is_file() and not list(out.rglob(filename)):
            raise SystemExit(f"{filename} がありません")
    print(out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--target", choices=TARGETS, default=host())
    install(cli.parse_args().target)
