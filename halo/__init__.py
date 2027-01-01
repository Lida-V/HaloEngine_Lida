# Copyright (c) 2026-2027 Lida
from .version import __version__
import time as _time
STARTED = _time.time()      # この処理が halo を読み込んだ時刻。後から書き換わったコードを見分ける（core/stages.py）
import os as _os
if _os.environ.get("HALO_TRACE"):      # 試験をまとめて回すとき、何に触れたかを残す（regress.py）
    from importlib.util import find_spec as _find_spec
    # 一括試験から起動した単体版には依存記録の仕組みを同梱しない。
    if _find_spec(".core.stages", __name__) is not None:
        from .core import stages as _stages
        _stages.trace(_os.environ["HALO_TRACE"])
