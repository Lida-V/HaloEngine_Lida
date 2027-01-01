"""任意の制作ライブラリ。通常起動、最小実行、既存作品では読み込まない。"""
from importlib import import_module
from pathlib import Path
from threading import RLock
import sys

ROOT = Path(__file__).resolve().parents[2]
WIN, MAC = sys.platform=="win32", sys.platform=="darwin"
SITE = ROOT/("work/geo4/local" if WIN else "work/geo4/darwin" if MAC else f"work/OS09/{sys.platform}")
SETUP = {"win32": "制作ライブラリを準備してください（python engine/setup_geo.py）",
         "linux": "制作ライブラリを準備してください（python3 engine/setup_linux.py、Python 3.12・x64）",
         "darwin": "制作ライブラリを準備してください（python3 engine/setup_geo.py、macOS の Apple シリコン・Python 3.13）"}.get(
             sys.platform, "このOS用の制作ライブラリは用意されていません")
# doctor の表示名、実際の読み込み名、本体。共通の一覧から準備状態と実体を照合する。
_LIBS = {"libigl":("igl","igl/pyigl_core.pyd"),
         "ipctk":("ipctk","ipctk/_ipctk.cp313-win_amd64.pyd"),
         "manifold3d":("manifold3d","manifold3d.cp313-win_amd64.pyd"),
         "meshoptimizer":(None,"halo_meshopt.dll")}
if MAC:
    _LIBS = {"libigl":("igl","igl/pyigl_core.abi3.so"),
             "ipctk":("ipctk","ipctk/_ipctk.cpython-313-darwin.so"),
             "manifold3d":("manifold3d","manifold3d.cpython-313-darwin.so"),
             "meshoptimizer":(None,"libhalo_meshopt.dylib")}
elif not WIN:   # Linux は、布のコマ間検査に使う ipctk だけを用意している（OS09）
    _LIBS = {k:(m,f"ipctk/_ipctk.cpython-{sys.version_info[0]}{sys.version_info[1]}-x86_64-linux-gnu.so" if k=="ipctk" and sys.platform=="linux" else None)
             for k,(m,_) in _LIBS.items()}
_lock = RLock()


def installed_files():
    """doctor 用。外部コードをロードせず、必要な本体ファイルの有無だけを見る。"""
    return {key:path is not None and (SITE/path).is_file() for key,(_,path) in _LIBS.items()}


def backend(name):
    if name=="igl":
        name = "libigl"
    if name not in _LIBS:
        raise ValueError(f"未登録の制作ライブラリです {name}")
    module,filename = _LIBS[name]
    if filename is None:
        raise ValueError(f"{name}: " + (SETUP if sys.platform != "linux" else "Linux用は ipctk だけです"))
    path = SITE/filename
    if not path.is_file():
        raise ValueError(f"{name}: {SETUP}")
    with _lock:
        try:
            if module is None:
                from ctypes import CDLL
                return CDLL(str(path))
            # 外部の同名パッケージへ暗黙に切り替わるのを防ぐ。
            if not (SITE/module/"__init__.py").is_file() and path.parent!=SITE:
                raise ValueError(f"{name}: {SETUP}")
            sys.path.insert(0,str(SITE))
            try:
                mod = import_module(module)
            finally:
                sys.path.remove(str(SITE))
            origin = getattr(mod,"__file__",None)
            if not origin or not Path(origin).resolve().is_relative_to(SITE):
                raise ValueError(f"{name} の別版が読み込み済みです。新しいプロセスで実行してください")
            return mod
        except (ImportError,OSError) as e:
            raise ValueError(f"{name}: {SETUP} {e}") from e
