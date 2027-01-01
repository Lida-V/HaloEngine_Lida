# Copyright (c) 2026 Lida
"""網目・変形の検査と前後比較。
from halo.quality import inspect, check, compare
r = inspect(base, before=前, out=場所)            # 外から呼ぶ入り口（検査と前後比較をまとめる）
r = check(base, out="work/quality/名前")          # Part の列・Base・GLB・素体の名前
r = compare(前, 後, region={"p": [x, y, z], "r": 半径})
合格と書くのは最低条件だけ。品質条件は「目で確認」で返す。基準は docs/品質基準書_顔と素体.md"""
from .report import inspect, check, compare, text
from .limits import DEFAULT as LIMITS
from .source import load
from .pose import Pose, rot
