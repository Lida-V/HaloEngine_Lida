# Copyright (c) 2026 Lida
"""元の人物の保護。大事な版を丸ごと別の場所に残し、壊れていないかを確かめ、取り出す。

    python -m halo.slim.master 保護のフォルダ                         全ファイルを、残した時の記録と照らす
    python -m halo.slim.master 保護のフォルダ --seal                  今ある中身を記録し、書き込みを止める（最初の1回だけ）
    python -m halo.slim.master 保護のフォルダ --restore 新しいフォルダ     書き込める写しを取り出す。保護した物は変えない"""
import argparse
import hashlib
import json
import os
import shutil
import stat
import sys
from pathlib import Path
LIST = "確認.json"
LOOSE = {LIST, "README.md", ".gitignore"}


def digest(f):
    with open(f, "rb") as h: return hashlib.file_digest(h, "sha256").hexdigest()


def files(d): return sorted(f for f in Path(d).rglob("*") if f.is_file() and f.relative_to(d).as_posix() not in LOOSE)


def seal(d):
    """中身の一覧を書き、書き込みを止める"""
    d = Path(d)
    if (d / LIST).exists(): raise ValueError(f"{d} はもう記録してあります。中身を替えるときは、新しいフォルダに残してください")
    q = {f.relative_to(d).as_posix(): dict(bytes=f.stat().st_size, sha256=digest(f)) for f in files(d)}
    if not q: raise ValueError(f"{d} に、残すファイルがありません")
    (d / LIST).write_text(json.dumps(q, ensure_ascii=False, indent=1) + "\n", "utf8"); [os.chmod(f, stat.S_IREAD) for f in (*files(d), d / LIST)]; return dict(ファイル=len(q), MB=round(sum(x["bytes"] for x in q.values()) / 1e6))


def check(d):
    """→ 食い違いの一覧（無ければ空）"""
    d = Path(d)
    if not (d / LIST).is_file(): raise ValueError(f"{d} に {LIST} がありません")
    q = json.loads((d / LIST).read_text("utf8")); have = {f.relative_to(d).as_posix(): f for f in files(d)}
    return [f"無い：{n}" for n in q if n not in have] + [f"増えた：{n}" for n in have if n not in q] + [f"変わった：{n}" for n, f in have.items() if n in q and (f.stat().st_size != q[n]["bytes"] or digest(f) != q[n]["sha256"])]


def restore(d, to):
    d, to = Path(d), Path(to)
    if to.exists(): raise ValueError(f"{to} は既にあります。新しいフォルダ名にしてください")
    bad = check(d)
    if bad: raise ValueError("保護した物が壊れています：" + "・".join(bad[:5]))
    for f in files(d): q = to / f.relative_to(d); q.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(f, q)
    return to


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m halo.slim.master", description="元の人物を保護し、確かめ、取り出す"); ap.add_argument("folder"); ap.add_argument("--seal", action="store_true", help="記録して、書き込みを止める"); ap.add_argument("--restore", metavar="新しいフォルダ", help="書き込める写しを取り出す"); a = ap.parse_args(argv)
    try:
        if a.seal: r = seal(a.folder); print(f"残した：{r['ファイル']} ファイル・{r['MB']:,} MB"); return 0
        if a.restore: print(f"取り出した：{restore(a.folder, a.restore)}"); return 0
        bad = check(a.folder); print("残した時のまま" if not bad else "食い違い：\n" + "\n".join(bad)); return 1 if bad else 0
    except (ValueError, OSError) as e: print(e); return 2


if __name__ == "__main__":
    for h in (sys.stdout, sys.stderr): h.reconfigure(encoding="utf8", errors="replace")
    sys.exit(main())
