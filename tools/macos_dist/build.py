"""Build a relocatable arm64 HaloStudio.app from the verified engine ZIP."""
from pathlib import Path
import hashlib
import importlib.metadata
import json
import os
import platform
import plistlib
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

from PIL import Image

HERE = Path(__file__).resolve().parent
VERSION = "1.2.0.0"
SOURCE_SHA256 = "88b75cdd04eb695800f4c34715abba19d79fb34737741210f485d6ff4faf2dd9"
ARCHIVE = f"LidaHaloEngine-v{VERSION}-Release.zip"
APP = "HaloStudio.app"
MAC = f"LidaHaloEngine-v{VERSION}-macOS-arm64.zip"

def run(*cmd):
    return subprocess.check_output(list(map(str, cmd)), text=True).strip()

def sign(path):
    run("codesign", "--force", "--sign", "-", "--timestamp=none", path)

def build(payload, output, *, expected_digest):
    assert platform.machine() == "arm64" and sys.platform == "darwin"
    assert sys.version_info[:2] == (3, 13)
    with payload.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != expected_digest:
        raise ValueError("Unexpected source ZIP")
    dest = output / APP
    contents = dest / "Contents"
    res = contents / "Resources"
    native = res / "native"
    exe = contents / "MacOS" / "HaloStudio"
    py = res / "python"
    home = Path(sys.base_prefix)
    exe.parent.mkdir(parents=True)
    native.mkdir(parents=True)
    (py / "bin").mkdir(parents=True)
    (res / "Licenses").mkdir()
    shutil.copyfile(payload, res / "engine.zip")
    with zipfile.ZipFile(payload) as archive:
        entry, = [n for n in archive.namelist() if n == "VERSION" or (n.count("/") == 1 and n.endswith("/VERSION"))]
        prefix = entry[:-len("VERSION")]
        folder = prefix.rstrip("/")
        assert folder not in (".", "..") and not prefix.startswith("/")
        assert json.loads(archive.read(prefix + "release_edition.json").decode("utf-8-sig"))["version"] == VERSION
        assert archive.read(prefix + "VERSION").decode("utf-8-sig").strip() == VERSION
        with archive.open(prefix + "assets/ui/halo_emblem.png") as src:
            with Image.open(src) as icon:
                icon.save(res / "HaloStudio.icns", format="ICNS")
        for n in ["LICENSE", "THIRD_PARTY_LICENSES.txt"]:
            if prefix + n in archive.namelist():
                (res / "Licenses" / n).write_bytes(archive.read(prefix + n))
    (res / "payload.json").write_text(json.dumps(dict(folder=folder, digest=digest)), "utf8")
    shutil.copyfile(HERE/"boot.py", res/"boot.py")
    run("clang", "-arch", "arm64", "-mmacosx-version-min=11.0", "-Os", HERE/"launcher.c", "-o", exe)
    shutil.copy2(home/"bin/python3.13", py/"bin/python3.13")
    ignored = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".DS_Store")
    # Use the relocatable Python tree, never copy the building user's site packages.
    shutil.copytree(home/"lib", py/"lib", ignore=shutil.ignore_patterns(
        "__pycache__", "*.pyc", "*.pyo", ".DS_Store", "site-packages", "pkgconfig",
        "ensurepip", "idlelib", "turtledemo", "test", "tests", "config-3.13*"))
    dylib = py/"lib/libpython3.13.dylib"
    if dylib.is_file():
        run("install_name_tool", "-id", "@rpath/" + dylib.name, dylib)
    site = py/"lib/python3.13/site-packages"
    site.mkdir()
    for pkg, mod in [("numpy","numpy"),("scipy","scipy"),("Pillow","PIL")]:
        dist = importlib.metadata.distribution(pkg)
        src = Path(dist.locate_file(""))
        dirs = {x.parts[0] for x in dist.files if x.parts[0].endswith(".dist-info")}
        assert len(dirs) == 1
        for name in (mod, *dirs, mod+".libs", pkg.lower()+".libs"):
            part = src/name
            if part.is_dir() and not (site/name).exists():
                shutil.copytree(part, site/name, ignore=ignored)
        print("Bundled", pkg, dist.version)
    shutil.copyfile(py/"lib/python3.13/LICENSE.txt", res/"Licenses/Python.txt")
    for pkg, name in (("sdl3", "libSDL3.dylib"), ("molten-vk","libMoltenVK.dylib")):
        prefix = Path(run("brew", "--prefix", pkg))
        target = native/name
        shutil.copyfile(prefix/"lib"/name, target)
        lic = next(f for f in (prefix/"LICENSE", prefix/"LICENSE.txt") if f.is_file())
        shutil.copyfile(lic, res/"Licenses"/(pkg+".txt"))
        run("install_name_tool", "-id", "@rpath/" + name, target)
    # Account for every arm64 Mach-O image including BLAS wheels and both GPU libraries.
    files = [exe, py/"bin/python3.13", *res.rglob("*.dylib"), *res.rglob("*.so")]
    minimum = (11, 0, 0)
    for f in files:
        if f.is_symlink():
            continue
        deps = run("otool", "-arch", "arm64", "-L", f).splitlines()[1:]
        own = run("otool", "-arch", "arm64", "-D", f).splitlines()[1:] if f.suffix == ".dylib" else []
        for dep in deps:
            lib = dep.strip().split(" (")[0]
            if lib not in own and lib.startswith("/") and not lib.startswith(("/System/", "/usr/lib/")):
                raise RuntimeError(f"Unbundled dependency: {f} -> {lib}")
        flags = run("otool", "-arch", "arm64", "-l", f)
        version = re.search(r"\bminos (\d+(?:\.\d+){0,2})", flags) or re.search(r"LC_VERSION_MIN_MACOSX\s+cmdsize \d+\s+version (\S+)", flags)
        if version:
            minimum = max(minimum, tuple(map(int, (version[1].split(".")+["0","0"])[:3])))
        if subprocess.call(["codesign", "--verify", str(f)], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL):
            sign(f)
    least = ".".join(map(str, minimum if minimum[-1] else minimum[:2]))
    print("MINIMUM", least, "MACH-O", len(files), flush=True)
    (output/"minimum.txt").write_text(least+"\n")
    info = dict(CFBundleName="HaloStudio", CFBundleDisplayName="HaloStudio",
                CFBundleIdentifier="com.lida.halo.studio", CFBundleExecutable="HaloStudio",
                CFBundleIconFile="HaloStudio.icns", CFBundleVersion="3", CFBundleShortVersionString=VERSION.rsplit(".", 1)[0],
                HaloEngineVersion=VERSION,
                CFBundlePackageType="APPL", NSHighResolutionCapable=True, LSMinimumSystemVersion=least,
                NSHumanReadableCopyright="© 2026–2027 Lida")
    (contents/"Info.plist").write_bytes(plistlib.dumps(info))
    run("plutil", "-lint", contents/"Info.plist")
    sign(dest)
    run("codesign", "--verify", "--deep", "--strict", dest)
    out = output/MAC
    run("ditto", "-c", "-k", "--norsrc", "--keepParent", dest, out)
    print("ARCHIVE", out, out.stat().st_size, flush=True)
    return out

def check(archive, gui):
    with tempfile.TemporaryDirectory(prefix="Halo 移動テスト ") as folder:
        d = Path(folder)
        run("ditto", "-x", "-k", archive, d)
        app = d/APP
        program = app/"Contents/MacOS/HaloStudio"
        env = {"PATH":"/usr/bin:/bin:/usr/sbin:/sbin", "HOME":str(d/"home"), "LANG":"en_US.UTF-8",
               "TMPDIR":tempfile.gettempdir(), "HALO_PROJECTS_DIR":str(d/"test projects")}
        Path(env["HOME"]).mkdir()
        def invoke(*args):
            subprocess.run([str(program), *args], cwd=d, env=env, check=True, timeout=120)
        info = plistlib.loads((app/"Contents/Info.plist").read_bytes())
        assert info["CFBundleShortVersionString"] == VERSION.rsplit(".", 1)[0]
        assert info["HaloEngineVersion"] == VERSION
        invoke("--smoke")
        report = json.loads(subprocess.check_output([str(program), "--cli", "version"], cwd=d, env=env, timeout=120))
        assert report["ok"] and report["version"] == VERSION
        print("VERSION VERIFIED", VERSION, info["CFBundleShortVersionString"], info["CFBundleVersion"], flush=True)
        invoke("--cli", "doctor", "--only", "compute", "still", "profile", "capabilities", "--run")
        invoke("--cli", "new", "作品 1")
        assert (d/"test projects/作品 1/project.json").is_file()
        if gui:
            for lang in ("en", "ja", "zh"):
                env["HALO_LANG"] = lang
                invoke("--gui-smoke")
        run("codesign", "--verify", "--deep", "--strict", app)
        print("MOVED APP OK", flush=True)

if __name__ == "__main__":
    here = Path.cwd()
    digest = SOURCE_SHA256
    check(build(here/ARCHIVE, here, expected_digest=digest), gui=True)
