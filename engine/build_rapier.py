"""EI03 固定した公式ソースから倍精度C版だけを作る。"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'work/EI03'
REV = json.loads((ROOT/'halo/integration/sources.json').read_text('utf8'))['sources'][0]['revision']
SRC = BASE / ('rapier-'+REV)
BUILD = BASE / 'native'
ARCHIVE = 'b5f3b2b97d0beea2189027575dbf9550e1c0b03bc1c8ce088b4dae8b8b75a523'


def prepare():
    archive = BASE / 'rapier.tar.gz'
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE:
        raise ValueError("確認したRapierのアーカイブと異なります")
    if not SRC.exists():
        with tarfile.open(archive) as f:
            f.extractall(BASE, filter='data')
    # テストベッド・他の次元と精度・外部GUI向けのgit依存は使用しない。
    members = ['bindings/c/rapier-c-macros','bindings/c/rapier3d-f64-ffi','crates/rapier3d-f64']
    for path in ['src','bindings/c/src','bindings/c/include',*members]:
        shutil.copytree(SRC/path, BUILD/path, dirs_exist_ok=True)
    for file in ['bindings/c/build.rs','bindings/c/VERSION','LICENSE','README.md']:
        shutil.copyfile(SRC/file, BUILD/file)
    # 展開した原本は変更せず、毎回コピーしたCバインディングだけに追加する。
    extension=BUILD/'bindings/c/src'
    shutil.copyfile(ROOT/'engine/ei_contacts.rs',extension/'ei_contacts.rs')
    with (extension/'lib.rs').open('a',encoding='utf8') as file:
        file.write('\n// LidaHaloEngine EI16: bulk contact extraction.\nmod ei_contacts;\n')
    source = (SRC/'Cargo.toml').read_text('utf8')
    manifest = '[workspace]\nmembers = '+json.dumps(members)+'\nresolver = "2"\n'
    manifest += source[source.index('[workspace.package]'):source.index('[patch.crates-io]')]
    (BUILD/'Cargo.toml').write_text(manifest,'utf8')
    shutil.copyfile(ROOT/'engine/rapier.Cargo.lock',BUILD/'Cargo.lock')


def build():
    prepare()
    env = dict(os.environ, CARGO_HOME=str(BASE/'cargo-home'))
    if sys.platform == 'win32':
        rust = ROOT/'work/NS09/rust/bin'
        cargo = BASE/'cargo-1.101.0-x86_64-pc-windows-msvc/cargo/bin'
        env['PATH'] = os.pathsep.join([str(rust),str(cargo),env['PATH']])
        if not shutil.which('link.exe', path=env['PATH']):
            vs = Path(os.environ['ProgramFiles(x86)'])/'Microsoft Visual Studio/Installer/vswhere.exe'
            path = subprocess.check_output([vs,'-latest','-products','*','-requires',
                'Microsoft.VisualStudio.Component.VC.Tools.x86.x64','-property','installationPath'],text=True).strip()
            vc = Path(path)/'VC/Auxiliary/Build/vcvars64.bat'
            for line in subprocess.check_output(f'call "{vc}" >nul && set',shell=True,text=True,errors='replace').splitlines():
                key,_,value=line.partition('=')
                if key.upper() in ('PATH','LIB','LIBPATH','INCLUDE'):
                    env[key.upper()] = value if key.upper()!='PATH' else env['PATH']+os.pathsep+value
    exe = shutil.which('cargo', path=env['PATH'])
    if not exe:
        raise SystemExit('Cargo が必要です')
    args = [exe, 'build', '--release','-j','3','-p','rapier3d-f64-ffi','--features','enhanced-determinism']
    artifacts=BUILD/'target'
    if '--parallel' in sys.argv:
        artifacts=ROOT/'work/EI16/parallel'
        args[-1]+=','+'parallel'
        args.extend(['--target-dir',str(artifacts)])
    if (BUILD/'Cargo.lock').exists():
        args.append('--locked')
    if '--offline' in sys.argv:
        args.append('--offline')
    if '--linux' in sys.argv and sys.platform=='win32':
        target='x86_64-unknown-linux-gnu'
        base=ROOT/'work/EI15'
        sysroot=base/f'rust-std-1.101.0-{target}'/f'rust-std-{target}'
        env['CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER']=str(ROOT/'engine/ei_linux_link.cmd')
        env['CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS']=f'--sysroot={sysroot}'
        env['ZIG_GLOBAL_CACHE_DIR']=str(base/'cache')
        args.extend(['--target',target])
    subprocess.run(args, cwd=BUILD, env=env, check=True)
    if '--linux' in sys.argv and sys.platform=='win32':
        # ELFのNEEDEDにWindowsの区切りを含めないよう .so は名前だけで渡す。
        zig=base/'tools/ziglang/zig.exe'
        dest=ROOT/'work/EI16/ei16h-native'/('parallel' if '--parallel' in sys.argv else 'serial')/target/'release'
        dest.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(artifacts/target/'release/librapier3d_f64_ffi.so',dest/'librapier3d_f64_ffi.so')
        subprocess.run([zig,'c++','-target','x86_64-linux-gnu.2.28','-fPIC','-O2',
            '-std=c++17','-shared','-I',BUILD/'bindings/c/include',ROOT/'engine/halo_rapier.cpp',
            'librapier3d_f64_ffi.so','-Wl,-rpath,$ORIGIN','-o','libhalo_rapier.so'],
            cwd=dest,env=env,check=True)
    elif sys.platform in ('linux','darwin'):
        # 現地のC++コンパイラでRust側と同じCPU向けに作る。
        dest=artifacts/'release'
        cc=env.get('CXX','c++')
        cmd=[cc,'-std=c++17','-fPIC','-O2','-I',BUILD/'bindings/c/include',ROOT/'engine/halo_rapier.cpp']
        if sys.platform=='darwin':
            cmd+=['-dynamiclib','librapier3d_f64_ffi.dylib','-Wl,-rpath,@loader_path',
                  '-Wl,-install_name,@loader_path/libhalo_rapier.dylib','-o','libhalo_rapier.dylib']
        else:
            cmd+=['-shared','librapier3d_f64_ffi.so','-Wl,-rpath,$ORIGIN','-o','libhalo_rapier.so']
        subprocess.run(cmd,cwd=dest,env=env,check=True)
        if sys.platform=='darwin':
            deps=subprocess.check_output(['otool','-L','libhalo_rapier.dylib'],cwd=dest,text=True)
            if '@rpath/librapier3d_f64_ffi.dylib' not in deps:
                raise RuntimeError('Rapierの参照先が同じフォルダになっていません')


if __name__ == '__main__':
    build()
