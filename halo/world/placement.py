# Copyright (c) 2026 Lida
"""配置の識別子と個別の上書き。番号は描画時の並べ替えより前に決める。"""
from collections import Counter
import math
import re
from ..spec import SpecError

SOLID = ("tree", "cherry", "pine", "rock", "pillar", "arch", "crystal", "lamp",
         "fence", "house", "tower", "bench", "torii", "asset")


def check_pose(pose, where="配置", key=False):
    if not isinstance(pose, dict) or set(pose) - {"at", "turn", "scale", "lift", "keys", "edits"}:
        raise SpecError(f"{where}: at, turn, scale, lift, keys, edits が使えます")
    if "edits" in pose:
        if key:
            raise SpecError(f"{where}.edits: キーフレーム内に個別形状編集は指定できません")
        from .shape_edit import validate_edits
        validate_edits(pose["edits"], f"{where}.edits")
    if "keys" in pose:
        from .tracks import check
        check(pose["keys"], where)
    def number(x, a, b):
        return type(x) in (int, float) and a <= x <= b and math.isfinite(x)
    if "at" in pose:
        xy = pose["at"]
        if not isinstance(xy, list) or len(xy) != 2 or not all(number(v, -600, 600) for v in xy):
            raise SpecError(f"{where}.at: [x, y] を ±600 m 以内で指定してください")
    limit = 36000 if key else 360
    for field, a, b in (("turn", -limit, limit), ("scale", .01, 40), ("lift", -600, 600)):
        if field in pose and not number(pose[field], a, b):
            raise SpecError(f"{where}.{field}: {a}〜{b} の数値が必要です")


def identities(items):
    """明示した ID を優先。未指定なら項目番号から重複しない仮名を付ける。"""
    used = set()
    for i, item in enumerate(items):
        if "id" not in item: continue
        name = item["id"]
        if not isinstance(name, str) or not re.fullmatch(r"[\w.-]{1,80}", name) or name in used:
            raise SpecError(f"world.items[{i}].id: 重複のない名前を80文字以内で指定してください")
        used.add(name)
    for i, item in enumerate(items):
        name = f"item{i}"
        while name in used: name += "_"
        yield item.get("id", name)


def apply(items, put, space, start, circles, wet, notes):
    """元の散布手順が全て終わってから対象を動かす。隣の複製は再抽選しない。"""
    seq = Counter()
    pending = set()
    for i, item in enumerate(items):
        layout = item.get("layout", {})
        if not isinstance(layout, dict): raise SpecError(f"world.items[{i}].layout: 番号ごとの指定が必要です")
        pending.update((i, key) for key in layout)
    edit = bool(pending) or any(item.get("platform") for item in items)
    if edit:
        space.c = space.c[:start].copy()
        del space.who[start:]
    cursor = start
    info = {}
    for row in put:
        it, x, y, turn, sc, loose = row
        i, name, prefix = it["_source"]
        slot = prefix + str(seq[i, prefix])
        seq[i, prefix] += 1
        pending.discard((i, slot))
        pose = items[i].get("layout", {}).get(slot, {})
        check_pose(pose, f"world.items[{i}].layout.{slot}")
        x, y = pose.get("at", (x, y))
        turn = pose.get("turn", turn)
        if "scale" in pose: sc = pose["scale"] / it["scale"]
        if edit:
            # 足場の縁は上面の三角形で判定する。外接円で人物を押し出さない。
            footprint = [] if it.get("platform") else circles(it, x, y, turn, sc)
            if any(space.hit(*c)[0] > .25 for c in footprint):
                notes.append(f"{name}:{slot} が他の物と重なっています")
            if wet(x, y): notes.append(f"{name}:{slot} は水の中です")
            for c in footprint: space.add(*c, it["type"])
            span = (len(space.c) - len(footprint), len(space.c))
        else:
            n = 0 if it.get("platform") else len(circles(it, x, y, turn, sc))
            span = (cursor, cursor + n)
            cursor += n
        record = dict(key=f"{name}:{slot}", source=i, slot=slot, lift=pose.get("lift", 0.), spans=[])
        if pose.get("edits"): record["edits"] = pose["edits"]
        if it.get("platform"): record["platform"] = True
        if pose.get("keys"):
            record["keys"] = pose["keys"]
            # 円の並びは描画用のグループ分けで変わらない。
            record["circle_span"] = span
        elif span[1] > span[0]:
            record["circle_span"] = span
        info[id(row)] = ((x, y, turn, sc), record)
    if pending:
        i, slot = next(iter(pending))
        raise SpecError(f"world.items[{i}].layout: 配置 {slot} が見つかりません")
    return info
