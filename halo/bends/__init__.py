# Copyright (c) 2026 Lida
"""曲げたときの崩れ（食い込み・伸び・裏返り・関節の痩せ）を見つけ、原因を出し、直す案を試す。

    python -m halo bends <作品>            崩れの一覧と原因
    python -m halo bends <作品> --mend     直す案を試し、良くなった案だけを <作品>/bends.json に書く（次の組み立てから効く）
find.py 探す ／ cause.py 原因 ／ mend.py 直す操作 ／ skin.py 曲げた形の上で点を動かす操作 ／ joint.py 関節の太さ ／ repair.py 案を試して選ぶ ／ worker.py 計算役"""
import json
from pathlib import Path

FILE = "bends.json"


def load(folder):
    """作品の直しの一覧。無ければ None"""
    f = Path(folder) / FILE
    if not f.exists(): return None
    from . import mend
    return mend.validate(json.loads(f.read_text("utf8"))) or None
