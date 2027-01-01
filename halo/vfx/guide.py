# Copyright (c) 2026 Lida
"""VX38 演出と作り方のガイド。python -m halo vfx guide [探す言葉]

参考であって、決まりではない。外れた作り方を、検査で止めたり直したりする所には使わない。
中身は guide.json。entries（作り方・画面の演出・仕上げ）と flows（組み立ての例）。"""
import json
from functools import lru_cache
from pathlib import Path
from unicodedata import normalize

DO = {"add": "ひな形を足す", "module": "部品を足す", "fx": "カットの fx に書く", "prompt": "言葉で作る", "place": "カットの vfx に書く", "command": "命令", "text": "目安"}


@lru_cache(maxsize=1)
def book():
    return json.loads(Path(__file__).with_name("guide.json").read_text(encoding="utf-8-sig"))


def command(m):
    """作り方1つを、そのまま使える文にする"""
    k, v = m["do"], m["value"]
    if k == "add":
        return f'python -m halo vfx new --add "{v}" --out 出力'
    if k == "module":
        return f'python -m halo vfx 作品.json --module "{m["on"]}:{v}"'+(f' --set "{m["on"]}.{m["set"]}"' if m.get("set") else "")+" --out 出力"
    if k == "prompt":
        return f'python -m halo vfx compose --prompt "{v}" --out 出力'
    return json.dumps(v, ensure_ascii=False) if k in ("fx", "place") else v


def _plain(x):
    return normalize("NFKC", str(x)).lower()


def _score(q, words, fields):
    n = 0
    for w in words:
        hit = max((k for k, f in fields if w in _plain(json.dumps(q.get(f, ""), ensure_ascii=False))), default=0)
        if not hit:
            return 0
        n += hit
    return n


def find(text=""):
    """言葉で絞る。空なら題だけの一覧"""
    b, words = book(), _plain(text).replace("、", " ").replace("・", " ").split()
    if not words:
        groups = {}
        for q in b["entries"]:
            groups.setdefault(q["group"], []).append(dict(title=q["title"], what=q["what"]))
        return dict(note=b["note"], groups=groups, flows=[dict(title=q["title"], what=q["what"]) for q in b["flows"]], use="python -m halo vfx guide 追尾  で、作り方・変え方まで出る")
    E = sorted(((_score(q, words, ((8, "title"), (6, "words"), (3, "what"), (2, "when"), (1, "make"), (1, "vary"))), -i, q) for i, q in enumerate(b["entries"])), key=lambda r: r[:2], reverse=True)
    F = sorted(((_score(q, words, ((8, "title"), (3, "what"), (1, "steps"), (1, "change"))), -i, q) for i, q in enumerate(b["flows"])), key=lambda r: r[:2], reverse=True)
    out = dict(note=b["note"], entries=[q | dict(make=[m | dict(how=DO[m["do"]], write=command(m)) for m in q["make"]]) for n, _, q in E if n][:6],
               flows=[q | dict(write=command(dict(do="prompt", value=q["prompt"]))) for n, _, q in F if n][:4])
    if not out["entries"] and not out["flows"]:
        out["none"] = f"「{text}」に当たる項目はありません。無いのは作れないという意味ではなく、部品（vfx modules）とひな形（vfx recipes）を自由に組み合わせて作れます"
    return out


def page():
    """docs に置く読み物"""
    b = book()
    L = ["# 演出と作り方のガイド", "", f"**{b['note']}**", "", "`python -m halo vfx guide` で一覧、`python -m halo vfx guide 追尾` のように言葉で絞れる。編集画面では「ガイド」のボタンから開く。中身の元は `halo/vfx/guide.json`。", "",
         "## 組み立ての例", ""]
    for q in b["flows"]:
        L += [f"### {q['title']}", "", q["what"], "", "| 段 | 使えるひな形の例 | 画面の演出の例 | ひとこと |", "|---|---|---|---|"]
        L += [f"| {s['step']} | {'、'.join(s['use']) or '—'} | {'、'.join(f'`{x}`' for x in s['fx']) or '—'} | {s['note']} |" for s in q["steps"]]
        L += ["", f"試す：`{command(dict(do='prompt', value=q['prompt']))}`", "", "変え方："+"／".join(q["change"]), ""]
    group = None
    for q in b["entries"]:
        if q["group"] != group:
            group = q["group"]
            L += [f"## {group}", ""]
        L += [f"### {q['title']}", "", f"{q['what']}。向いている場面：{q['when']}。", ""]
        L += [f"- {DO[m['do']]}：`{command(m)}`"+(f"　{m['note']}" if m.get("note") else "") for m in q["make"]]
        L += ["", "変え方：", ""]+[f"- {v}" for v in q["vary"]]+([""]+["あわせて："+"、".join(q["also"])] if q["also"] else [])+[""]
    return "\n".join(L)
