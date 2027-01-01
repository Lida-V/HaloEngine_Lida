"""揺れと接触補正が共用する骨列の検査。"""


def indices(rig, rows, *, contact_kinds=None):
    """鎖ごとの骨番号を返す。揺れでは先頭の親を支点として使う。"""
    used, result = set(), []
    for i, row in enumerate(rows):
        label = ("接触補正" if contact_kinds is not None else "揺れ") + f"の骨の列 {i+1}"
        if not isinstance(row, dict) or not isinstance(row.get("bones"), (list, tuple)) or not row["bones"]:
            raise ValueError(f"{label} に骨がありません")
        if not isinstance(row.get("kind", "cloth"), str):
            raise ValueError(f"{label} の種類は文字列で指定してください")
        if contact_kinds is not None and row.get("kind") not in contact_kinds:
            raise ValueError(f"{label} の種類を確認してください")
        group = []
        for name in row["bones"]:
            if not isinstance(name, str) or name not in rig.i:
                raise ValueError(f"{label} の骨が見つかりません {name}")
            if name in used:
                raise ValueError(f"{label} で骨が重複しています {name}")
            number = rig.i[name]
            if group and rig.p[number] != group[-1]:
                raise ValueError(f"{label} で親子がつながりません {rig.names[group[-1]]} → {name}")
            if not group and contact_kinds is None and rig.p[number] < 0:
                raise ValueError(f"{label} の先頭に支点となる親がありません {name}")
            group.append(number)
            used.add(name)
        result.append(group)
    return result
