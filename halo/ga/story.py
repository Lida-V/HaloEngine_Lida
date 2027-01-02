"""Finite-state exploration of conditional conversations, independent of rendering."""
import argparse
from collections import deque
import json
from pathlib import Path


def flags(values):
    return isinstance(values, dict) and all(
        isinstance(k, str) and 0 < len(k) <= 48 and type(v) in (bool, int, str)
        for k, v in values.items())


def validate(rows, error):
    if not any(set(q) & {"choices", "when", "visits"} for q in rows):
        return
    ids = {q["id"] for q in rows}
    if len(ids) != len(rows):
        raise error("game.talks: 分岐には固有のidが必要です")
    for q in rows:
        if not flags(q.get("when", {})):
            raise error(f"{q['id']}: when")
        counts = q.get("visits", {})
        if not isinstance(counts, dict) or any(k not in ids or type(n) is not int or n < 1 for k,n in counts.items()):
            raise error(f"{q['id']}: visits")
        if "choices" in q:
            opts = q["choices"]
            if q["kind"] != "talk" or not isinstance(opts, list) or len(opts) != 2:
                raise error(f"{q['id']}: choices は会話の二択です")
            for opt in opts:
                if (not isinstance(opt, dict) or set(opt) != {"text", "set"}
                        or not isinstance(opt["text"], str) or not opt["text"].strip()
                        or len(opt["text"]) > 16 or not flags(opt["set"])):
                    raise error(f"{q['id']}: choice text / set")


def available(q, values, counts):
    return (all(type(values.get(k)) is type(v) and values[k] == v for k,v in q.get("when", {}).items())
            and all(counts.get(k, 0) >= n for k,n in q.get("visits", {}).items()))


def audit(rows, limit=4096):
    """Shortest witness per option. Ignore geography, cooldown and goal timing."""
    caps = {q["id"]: int(q["once"] and "choices" in q) for q in rows}
    if len(caps) != len(rows):
        raise ValueError("分岐の検査には固有の会話idが必要です")
    for q in rows:
        for k, n in q.get("visits", {}).items():
            caps[k] = max(caps[k], n)
    todo = deque([({}, {}, [])])
    seen = {((), ())}
    paths, same = {}, []
    for q in rows:
        if "choices" in q and json.dumps(q["choices"][0]["set"], sort_keys=True) == json.dumps(q["choices"][1]["set"], sort_keys=True):
            same.append(q["id"])
    while todo:
        values, counts, path = todo.popleft()
        for q in rows:
            k = q["id"]
            if (q["once"] and counts.get(k)) or not available(q, values, counts):
                continue
            for i, opt in enumerate(q.get("choices", [{}])):
                route = path + [[k, i]]
                paths.setdefault(k, {}).setdefault(i, route)
                v = {**values, **opt.get("set", {})}
                c = counts.copy()
                if caps[k]:
                    c[k] = min(caps[k], c.get(k, 0) + 1)
                key = (tuple(sorted((a, type(b), b) for a,b in v.items())), tuple(sorted(c.items())))
                if key not in seen:
                    if len(seen) >= limit:
                        return dict(complete=False, states=len(seen), routes=paths, same_set=same)
                    seen.add(key)
                    todo.append((v, c, route))
    return dict(complete=True, states=len(seen), routes=paths, same_set=same,
                unreachable=sorted(set(caps) - paths.keys()))


if __name__ == "__main__":
    from ..game_spec import check
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project", type=Path)
    path = p.parse_args().project
    raw = json.loads(((path/"project.json") if path.is_dir() else path).read_text("utf-8-sig"))
    result = audit(check(raw.get("game", raw)).get("talks", []))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(int(not result["complete"] or bool(result.get("unreachable"))))
