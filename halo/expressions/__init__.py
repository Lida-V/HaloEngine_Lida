# Copyright (c) 2026 Lida
"""表情を動かしたときの崩れ（載せた物の沈み・目玉の突き抜け・食い込み・裏返り など）を見つけ、直す案を試す。

    python -m halo.expressions <作品>            崩れの一覧
    python -m halo.expressions <作品> --mend     直す案を試し、良くなった案だけを <作品>/expressions.json に書く（次の組み立てから効く）
find.py 探す ／ mend.py 直す操作 ／ repair.py 案を試して選ぶ ／ worker.py 計算役 ／ sheet.py 寄りの図 ／ __main__.py 命令"""
import json
from pathlib import Path

FILE = "expressions.json"


def load(folder):
    """作品の直しの一覧。無ければ None"""
    f = Path(folder) / FILE
    if not f.exists(): return None
    from . import mend
    return mend.validate(json.loads(f.read_text("utf8"))) or None
