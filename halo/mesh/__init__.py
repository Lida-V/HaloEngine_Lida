# Copyright (c) 2026 Lida
"""立ち姿の網目の不具合を見つけて直す。

    python -m halo mesh <作品>            部品ごとの一覧
    python -m halo mesh <作品> --mend     直す案を試し、良くなった案だけを <作品>/mesh.json に書く（次の組み立てから効く）
find.py 数える ／ fix.py 直す操作 ／ repair.py 案を試して選ぶ ／ worker.py 計算役 ／ sheet.py 前後の図"""
import json
from pathlib import Path

FILE = "mesh.json"


def load(folder):
    """作品の直しの一覧。無ければ None"""
    f = Path(folder) / FILE
    if not f.exists(): return None
    from . import fix
    return fix.validate(json.loads(f.read_text("utf8"))) or None
