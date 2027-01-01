"""RS04。比較用ライブラリだけを作る。通常配布のbinには置かない。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from build_rs import ROOT, rustc, compile_lib
from halo.rs_glb import directory, filename, SOURCE
from halo.native_rs import target as native_target


def build(*, linux=False, macos=False):
    if linux and macos:
        raise ValueError('--linux と --macos は同時に指定できません')
    is_darwin = macos or (not linux and sys.platform == 'darwin')
    target_name = 'darwin-arm64' if macos else ('linux-amd64' if linux else native_target())
    target_platform = 'macos' if macos else ('linux' if linux else None)
    if macos:
        dest = ROOT / 'work/RS04/darwin-arm64'
    elif linux:
        dest = ROOT / 'work/RS04/linux-amd64'
    else:
        dest = directory()
    lib_name = 'librs_glb.dylib' if is_darwin else ('librs_glb.so' if linux else filename())
    compiler = rustc()
    with TemporaryDirectory(prefix='rs_glb_') as tmp:
        lib = Path(tmp) / lib_name
        args = [compiler, '--edition=2021', '--crate-type=cdylib', '-O', '-Dwarnings',
                '-Cstrip=symbols', f'--remap-path-prefix={ROOT}=.', str(SOURCE),
                '-o', str(lib)]
        if is_darwin:
            args.append('-Clink-arg=-Wl,-install_name,@rpath/librs_glb.dylib')
        compile_lib(args, linux=linux, target_platform=target_platform)
        info = dict(version=subprocess.check_output([compiler, '-V'], text=True).strip(),
                    target=target_name,
                    source=hashlib.sha256(SOURCE.read_bytes().replace(b'\r\n', b'\n')).hexdigest(),
                    binary=hashlib.sha256(lib.read_bytes()).hexdigest(), bytes=lib.stat().st_size)
        dest.mkdir(parents=True, exist_ok=True)
        final = dest / lib.name
        fresh = final.with_suffix('.next')
        shutil.copyfile(lib, fresh)
        os.replace(fresh, final)
        (dest / 'build.json').write_text(json.dumps(info, indent=2), 'utf8')
        print(info)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--linux', action='store_true', help='Windows上でLinux x86_64用を作る')
    group.add_argument('--macos', action='store_true', help='Windows上でmacOS arm64用を作る（標準ライブラリ配置時）')
    args = parser.parse_args()
    build(linux=args.linux, macos=args.macos)
