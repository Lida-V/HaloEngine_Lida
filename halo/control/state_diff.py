"""2つの保存の state を比べ、違いの要約をJSONで返す。保存ファイルは読むだけ。

python -m halo.control.state_diff file1 file2 [--abs-tol 1e-6] [--rel-tol 0] [--limit 20]
report = compare(state1, state2, abs_tol=1e-6)

- 終了コード: 0=一致（許容差内を含む）、1=差あり、2=引数・読み込み・比較の失敗。
- 許容差は保存された数値にそのまま使う（座標ならm）。境界値は一致とする。
- 全体は出さない。差分例は件数を制限し、文字列は長さだけを示す。
- 片側だけの項目は、その中身を数えず1件とする。長さ違いの配列は共通部分も比べる。
- 作品の版（design）は比べない。
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
from math import isfinite
import sys

KINDS = ("missing_left", "missing_right", "type", "length", "nonfinite", "number", "value")
MAX_LIMIT = 1000
_PART_LIMIT = 50
_KEY_LIMIT = 64
_PATH_LIMIT = 300
_EXACT_INT = 2 ** 53


def _kind(value):
    """JSONでの型。整数と小数は同じ数値、真偽値は別の型として扱う。"""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, (list, tuple)):
        return "array"
    if isinstance(value, dict):
        return "object"
    raise TypeError(f"JSONにできない型です: {type(value).__name__}")


def _finite(value):
    return not isinstance(value, float) or isfinite(value)


def _short(text, limit):
    if len(text) <= limit:
        return text
    half = (limit - 1) // 2
    return text[:half] + "…" + text[-half:]


def _path(node):
    """(親, キー) の連なり → $.quest.bones[3][0]"""
    keys = []
    while node is not None:
        node, key = node
        keys.append(key)
    out = ["$"]
    for key in reversed(keys):
        if isinstance(key, int):
            out.append(f"[{key}]")
        else:
            key = _short(key, _KEY_LIMIT)
            out.append(f".{key}" if key.isidentifier() else f"[{json.dumps(key, ensure_ascii=False)}]")
    return _short("".join(out), _PATH_LIMIT)


def _describe(value):
    """差分例に載せる短い説明。文字列と入れ子の中身は出さない。"""
    kind = _kind(value)
    row = {"type": kind}
    if kind in ("string", "array", "object"):
        row["length"] = len(value)
    elif kind == "number" and not _finite(value):
        row["value"] = str(value)
    elif isinstance(value, int) and value.bit_length() > 64:
        row["bits"] = value.bit_length()
    elif kind != "null":
        row["value"] = value
    return row


def _delta(a, b):
    """有限な2値の差。丸めで差が0になる組や、桁あふれする組は分数で求める。"""
    if a == b:
        return 0
    if isinstance(a, int) and isinstance(b, int):
        return abs(a - b)
    if all(isinstance(v, float) or abs(v) <= _EXACT_INT for v in (a, b)):
        delta = abs(a - b)
        if isfinite(delta):
            return delta
    return abs(Fraction(a) - Fraction(b))


def _within(delta, a, b, abs_tol, rel_tol):
    if delta <= abs_tol:
        return True
    if not rel_tol:
        return False
    size = max(abs(a), abs(b))
    try:
        return delta <= rel_tol * size
    except OverflowError:
        return delta <= Fraction(rel_tol) * size


def _delta_row(delta):
    try:
        return {"delta": float(delta)}
    except OverflowError:
        return {"delta": None, "delta_overflow": True}


def _tolerance(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < float("inf"):
        raise ValueError(f"{name} は0以上の有限な数値です")
    try:
        return float(value)
    except OverflowError:
        raise ValueError(f"{name} が大きすぎます") from None


def compare(left, right, *, abs_tol=0.0, rel_tol=0.0, limit=20):
    """state辞書を比べる → JSONにできる報告。

    数値は 差 <= max(abs_tol, rel_tol * 大きい方の絶対値) なら一致。
    NaN・無限大は両側が同じでも差とする。JSONにない型は TypeError。
    """
    abs_tol = _tolerance("abs_tol", abs_tol)
    rel_tol = _tolerance("rel_tol", rel_tol)
    if rel_tol > 1:
        raise ValueError("rel_tol は0〜1です")
    if type(limit) is not int or not 0 <= limit <= MAX_LIMIT:
        raise ValueError(f"limit は0〜{MAX_LIMIT}の整数です")
    if not isinstance(left, dict) or not isinstance(right, dict):
        raise TypeError("比較する state は辞書です")

    kinds = dict.fromkeys(KINDS, 0)
    parts = {}
    examples = []
    numbers = within = 0
    largest = None

    def add(kind, node, part, **detail):
        kinds[kind] += 1
        row = parts.setdefault(part, {})
        row[kind] = row.get(kind, 0) + 1
        if len(examples) < limit:
            examples.append({"path": _path(node), "kind": kind, **detail})

    def children(a, b, node, part):
        """共通の子だけを返し、片側だけのキーは差に数える。"""
        if not isinstance(a, dict):
            for n, pair in enumerate(zip(a, b)):
                yield (*pair, (node, n), part)
            return
        keys = a.keys() | b.keys()
        if not all(isinstance(key, str) for key in keys):
            raise TypeError("辞書のキーは文字列です")
        for key in sorted(keys):
            child, name = (node, key), key if node is None else part
            if key not in a:
                add("missing_left", child, name, right=_describe(b[key]))
            elif key not in b:
                add("missing_right", child, name, left=_describe(a[key]))
            else:
                yield a[key], b[key], child, name

    # 深い入れ子でも再帰上限に達しないよう、読みかけの階層を積む。
    stack = [children(left, right, None, None)]
    while stack:
        item = next(stack[-1], None)
        if item is None:
            stack.pop()
            continue
        a, b, node, part = item
        kind = _kind(a)
        if kind != _kind(b):
            add("type", node, part, left=_describe(a), right=_describe(b))
        elif kind == "number":
            numbers += 1
            if not (_finite(a) and _finite(b)):
                add("nonfinite", node, part, left=_describe(a), right=_describe(b))
                continue
            delta = _delta(a, b)
            if not delta:
                continue
            ok = _within(delta, a, b, abs_tol, rel_tol)
            if largest is None or delta > largest[0]:
                largest = delta, node, a, b, ok
            if ok:
                within += 1
            else:
                add("number", node, part, left=_describe(a), right=_describe(b), **_delta_row(delta))
        elif kind in ("array", "object"):
            if kind == "array" and len(a) != len(b):
                add("length", node, part, left=_describe(a), right=_describe(b))
            stack.append(children(a, b, node, part))
        elif a != b:
            add("value", node, part, left=_describe(a), right=_describe(b))

    total = sum(kinds.values())
    ranked = sorted(parts.items(), key=lambda row: (-sum(row[1].values()), row[0]))
    max_delta = None
    if largest is not None:
        delta, node, a, b, ok = largest
        max_delta = {"path": _path(node), **_delta_row(delta), "within_tolerance": ok,
                     "left": _describe(a), "right": _describe(b)}
    return {
        "status": "different" if total else "same",
        "tolerance": {"absolute": abs_tol, "relative": rel_tol},
        "numbers_compared": numbers,
        "numbers_within_tolerance": within,
        "differences": total,
        "by_kind": kinds,
        "by_part": [{"name": _short(name, _KEY_LIMIT), "differences": sum(row.values()), "by_kind": row}
                    for name, row in ranked[:_PART_LIMIT]],
        "parts_omitted": max(0, len(ranked) - _PART_LIMIT),
        "max_delta": max_delta,
        "examples": examples,
        "examples_omitted": total - len(examples),
    }


def _arrays(value):
    """ゲームが格納した配列を数値に戻す。dataの添字はC順の通し番号。"""
    if isinstance(value, list):
        return [_arrays(item) for item in value]
    if not isinstance(value, dict):
        return value
    if value.get("$") == "array":
        from ..play_control import _unpack
        array = _unpack(value, ())
        return {**value, "data": array.ravel().tolist()}
    return {key: _arrays(item) for key, item in value.items()}


def _load(path):
    # 比較関数だけを使うときは、保存機能とその依存先を読み込まない。
    from .saves import load
    state = load(path)
    if "play" in state:
        state["play"] = _arrays(state["play"])
    return state


def _reason(error, path):
    """場所や保存の全文を含めない失敗理由。"""
    seen = error
    while seen is not None:
        if isinstance(seen, OSError):
            return seen.strerror or type(seen).__name__
        seen = seen.__cause__
    name = path.replace("\\", "/").rstrip("/").rpartition("/")[2]
    text = str(error)
    if name:
        text = text.replace(f"{name}: ", "").replace(f": {name}", "")
    return _short(text, 200) or type(error).__name__


class _UsageError(Exception):
    pass


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.print_usage(sys.stderr)
        raise _UsageError


def _write(report):
    # Windows のパイプでも常に UTF-8 として読める JSON にする。
    print(json.dumps(report, ensure_ascii=True, allow_nan=False, indent=2), flush=True)


def _run(argv):
    parser = _Parser(prog="python -m halo.control.state_diff", description="2つの保存の state を比べます")
    parser.add_argument("file1")
    parser.add_argument("file2")
    parser.add_argument("--abs-tol", type=float, default=0.0, help="数値の絶対許容差（既定 0）")
    parser.add_argument("--rel-tol", type=float, default=0.0, help="数値の相対許容差 0〜1（既定 0）")
    parser.add_argument("--limit", type=int, default=20, help=f"差分例の上限 0〜{MAX_LIMIT}（既定 20）")
    try:
        args = parser.parse_args(argv)
    except _UsageError:
        return {"status": "error", "stage": "arguments", "error": "引数が不正です"}
    states = []
    for stage, path in (("file1", args.file1), ("file2", args.file2)):
        try:
            states.append(_load(path))
        except Exception as error:
            return {"status": "error", "stage": stage, "error": _reason(error, path)}
    try:
        return compare(*states, abs_tol=args.abs_tol, rel_tol=args.rel_tol, limit=args.limit)
    except Exception as error:
        return {"status": "error", "stage": "compare", "error": _short(str(error), 200) or type(error).__name__}


def main(argv=None):
    # 未処理の例外はPythonの終了コード1になり「差あり」と混同するため、失敗は2にそろえる。
    report = _run(argv)
    try:
        _write(report)
    except (OSError, ValueError):
        return 2
    return {"same": 0, "different": 1}.get(report["status"], 2)


if __name__ == "__main__":
    sys.exit(main())
