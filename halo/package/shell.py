# Copyright (c) 2026 Lida
"""起動用exe・Python・計算の部品をそろえる（GB01）。この制作機に入っている物を写すだけで、取得はしない。"""
import ctypes as ct
from ctypes import wintypes as w
import hashlib
import importlib.metadata as meta
import io
import os
from pathlib import Path
import py_compile
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile

from ..core.geom import ROOT
from .gather import BuildError

LAUNCHER = ROOT / "bin/launcher/halo_launcher.exe"
FORM = 3                                                # 部品の詰め方を変えたら増やす
LIBS = (("numpy", "numpy"), ("scipy", "scipy"), ("PIL", "pillow"))
STD_ASIDE = {"test", "tests", "idlelib", "tkinter", "turtledemo", "ensurepip", "venv", "pydoc_data", "site-packages", "__pycache__", "lib2to3", "msilib", "idle_test"}
PYD_ASIDE = ("_test", "_ctypes_test", "_tkinter", "_ssl", "_hashlib", "_sqlite3", "_msi", "xxlimited")
LIB_ASIDE = {"tests", "test", "__pycache__", "datasets", "include", "doc", "_examples", "pyproject_hooks"}


def _python():
    v = f"python{sys.version_info[0]}{sys.version_info[1]}"
    home = Path(sys.base_prefix)
    if sys.platform != "win32" or not (home / f"{v}.dll").is_file() or not (home / "DLLs").is_dir():
        raise BuildError("ゲームのビルドには、python.org 版の Python（Windows・64ビット）が要ります")
    return home, v


def _compile(folder, shown):
    """.py を .pyc へ替える。shown は、エラーの表示に残る場所（制作機のパスを残さない）"""
    r = subprocess.run([sys.executable, "-I", "-m", "compileall", "-b", "-q", "-f", "-j", "4", "-d", shown, "--invalidation-mode", "unchecked-hash", str(folder)],
                       capture_output=True, text=True, encoding="utf8", errors="replace")
    if r.returncode:
        raise BuildError(f"{shown} を変換できません：{(r.stdout + r.stderr)[-400:]}")
    for p in Path(folder).rglob("*.py"):
        p.unlink()


def libraries(lib, lic):
    """計算の部品（NumPy など）と、その許諾表示を写す"""
    for name, dist in LIBS:
        src = Path(__import__(name).__file__).parent
        skip = lambda d, names: [n for n in names if n in LIB_ASIDE or n.endswith((".pyi", ".pxd", ".h", ".lib", ".a", ".pyx", ".c", ".typed")) or name == "PIL" and n.startswith(("_avif", "_webp", "_imagingtk"))]
        shutil.copytree(src, lib / name, ignore=skip)
        for extra in (src.with_name(f"{name}.libs"), src.with_name(f"{dist}.libs")):
            if extra.is_dir():
                shutil.copytree(extra, lib / extra.name, dirs_exist_ok=True)
        texts = [f for f in meta.files(dist) or () if "dist-info" in str(f) and ("licenses" in f.parts or f.name.upper().startswith(("LICENSE", "COPYING")))]
        if not texts:
            raise BuildError(f"{dist} の許諾表示が見つかりません")
        (lic / f"{dist}.txt").write_text("\n\n".join(f.locate().read_text("utf8", errors="replace") for f in texts), "utf8")


def runtime():
    """どの作品でも同じ部品（runtime・lib・licenses）。1度作れば使い回す → フォルダ"""
    home, v = _python()
    h = hashlib.sha256(repr((FORM, sys.version, [(n, meta.version(d)) for n, d in LIBS])).encode()).hexdigest()[:16]
    place = ROOT / "work/cache/build_runtime" / h
    if (place / "done").is_file():
        return place
    place.parent.mkdir(parents=True, exist_ok=True)
    part = Path(tempfile.mkdtemp(prefix="part_", dir=place.parent))
    try:
        run, lib, lic = part / "runtime", part / "lib", part / "licenses"
        for d in (run, lib, lic):
            d.mkdir()
        for n in (f"{v}.dll", "python3.dll", "vcruntime140.dll", "vcruntime140_1.dll"):
            shutil.copyfile(home / n, run / n)
        for p in (home / "DLLs").iterdir():
            if p.suffix == ".pyd" and not p.name.startswith(PYD_ASIDE) or p.name.startswith("libffi"):
                shutil.copyfile(p, run / p.name)
        shutil.copyfile(home / "LICENSE.txt", lic / "Python.txt")
        std = part / "std"
        shutil.copytree(home / "Lib", std, ignore=lambda d, names: [n for n in names if n in STD_ASIDE or os.path.isfile(os.path.join(d, n)) and not n.endswith(".py")])
        _compile(std, "python")
        with zipfile.ZipFile(run / f"{v}.zip", "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for p in sorted(std.rglob("*.pyc")):
                z.write(p, p.relative_to(std).as_posix())
        shutil.rmtree(std)
        (run / f"{v}._pth").write_text(f"{v}.zip\n.\n..\\lib\n..\\app\n", "ascii")
        libraries(lib, lic)
        _compile(lib, "lib")
        (part / "done").write_text(sys.version, "utf8")
        if place.exists():
            shutil.rmtree(place)
        os.replace(part, place)
    finally:
        shutil.rmtree(part, ignore_errors=True)
    return place


def code(found, app):
    """halo のモジュールを .pyc で app へ置く"""
    for name, src in found.items():
        q = app / src.relative_to(ROOT).with_suffix(".pyc")
        q.parent.mkdir(parents=True, exist_ok=True)
        py_compile.compile(str(src), str(q), dfile=src.relative_to(ROOT).as_posix(), doraise=True, invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH)
    start = app / "start.py"
    start.write_text("import sys\nfrom halo.package.player import main\nsys.exit(main())\n", "ascii")
    py_compile.compile(str(start), str(app / "start.pyc"), dfile="start.py", doraise=True, invalidation_mode=py_compile.PycInvalidationMode.UNCHECKED_HASH)
    start.unlink()


def picture(path, title):
    """アイコンにする正方形の絵。無ければ題名の1文字"""
    from PIL import Image, ImageDraw
    if path:
        try:
            im = Image.open(path).convert("RGBA")
        except OSError as e:
            raise BuildError(f"アイコンの絵を読めません（{path}）") from e
        n = max(im.size)
        box = Image.new("RGBA", (n, n))
        box.paste(im, ((n - im.width) // 2, (n - im.height) // 2))
        im = box
    else:                                               # 絵が無い時は、HALO CELESTIAL OBSIDIAN 既定エンブレム＋頭文字
        from ..core.fonts import font
        im = Image.new("RGBA", (1024, 1024), (0, 0, 0, 0))
        d = ImageDraw.Draw(im)
        # 黒曜石角丸プレート
        d.rounded_rectangle((32, 32, 991, 991), 200, fill=(15, 17, 21, 255), outline=(61, 68, 84, 255), width=10)
        d.rounded_rectangle((56, 56, 967, 967), 180, fill=None, outline=(42, 47, 59, 255), width=4)
        # 外周シャンパンゴールド光輪リング＋内側細リング
        d.ellipse((128, 128, 896, 896), outline=(226, 184, 107, 235), width=14)
        d.ellipse((166, 166, 858, 858), outline=(143, 112, 53, 185), width=6)
        # 上下左右の極小蒼晶ダイヤモンド
        for cx, cy in ((512, 128), (896, 512), (512, 896), (128, 512)):
            r = 26
            d.polygon([(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)],
                      fill=(143, 184, 248, 240), outline=(198, 220, 255, 255))
        # 中央プラチナ白の頭文字
        ch = (title or "H").strip()[:1] or "H"
        d.text((512, 518), ch, font=font(460, True), fill=(237, 240, 245, 255), anchor="mm")
    return im


def _icon(path, title):
    """→ ICO のバイト列（7つの大きさ）"""
    from PIL import Image
    if path and str(path).lower().endswith(".ico"):
        return Path(path).read_bytes()
    b = io.BytesIO()
    picture(path, title).resize((256, 256), Image.LANCZOS).save(b, "ICO", sizes=[(n, n) for n in (16, 24, 32, 48, 64, 128, 256)])
    return b.getvalue()


def _version(title, version, exe):
    """版の表示（exe のプロパティ）"""
    nums = ([int(x) for x in version.split(".")] + [0] * 4)[:4]
    ms, ls = nums[0] << 16 | nums[1], nums[2] << 16 | nums[3]
    def block(key, value=b"", kids=(), text=False, count=None):
        head = key.encode("utf-16le") + b"\0\0"
        b = b"\0" * 6 + head
        b += b"\0" * (-len(b) % 4) + value
        for k in kids:
            b += b"\0" * (-len(b) % 4) + k
        return struct.pack("<HHH", len(b), (len(value) // 2 if text else len(value)) if count is None else count, int(text)) + b[6:]
    line = lambda k, v: block(k, (v + "\0").encode("utf-16le"), text=True)
    fixed = struct.pack("<13I", 0xFEEF04BD, 0x10000, ms, ls, ms, ls, 0x3F, 0, 0x40004, 1, 0, 0, 0)
    strings = block("StringFileInfo", kids=[block("041104b0", kids=[line("FileDescription", title), line("ProductName", title), line("FileVersion", version), line("ProductVersion", version), line("OriginalFilename", exe)], text=True)], text=True)
    return block("VS_VERSION_INFO", fixed, [strings, block("VarFileInfo", kids=[block("Translation", struct.pack("<HH", 0x411, 1200))], text=True)])


def executable(path, title, version, icon):
    """起動用exeを写し、題名・版・アイコンを書き込む"""
    if not LAUNCHER.is_file():
        raise BuildError("起動用のexeがありません。engine\\build_launcher.cmd を実行してください")
    shutil.copyfile(LAUNCHER, path)
    k = ct.WinDLL("kernel32", use_last_error=True)
    k.BeginUpdateResourceW.restype = w.HANDLE
    k.BeginUpdateResourceW.argtypes = [w.LPCWSTR, w.BOOL]
    k.UpdateResourceW.argtypes = [w.HANDLE, ct.c_void_p, ct.c_void_p, w.WORD, ct.c_char_p, w.DWORD]
    k.EndUpdateResourceW.argtypes = [w.HANDLE, w.BOOL]
    ico = _icon(icon, title)
    try:
        n = struct.unpack_from("<HHH", ico)[2]
        rows = [struct.unpack_from("<BBBBHHII", ico, 6 + 16 * i) for i in range(n)]
    except struct.error as e:
        raise BuildError("アイコンの形式が違います") from e
    group = struct.pack("<HHH", 0, 1, n) + b"".join(struct.pack("<BBBBHHIH", *r[:7], i + 1) for i, r in enumerate(rows))
    items = [(3, i + 1, ico[r[7]:r[7] + r[6]]) for i, r in enumerate(rows)] + [(14, 1, group), (16, 1, _version(title, version, path.name))]
    h = k.BeginUpdateResourceW(str(path), False)
    if not h:
        raise BuildError(f"exe に書き込めません（{ct.WinError(ct.get_last_error())}）")
    for kind, name, data in items:
        if not k.UpdateResourceW(h, kind, name, 0x411, data, len(data)):
            k.EndUpdateResourceW(h, True)
            raise BuildError(f"exe に題名とアイコンを書き込めません（{ct.WinError(ct.get_last_error())}）")
    if not k.EndUpdateResourceW(h, False):
        raise BuildError(f"exe を保存できません（{ct.WinError(ct.get_last_error())}）")
