# Copyright (c) 2026 Lida
"""値を変えた案を、作品の写しで組んで、今の版と並べる。本番の作品・素体・人物には触らない。

    python -m halo trial projects/<作品> --case "広め: form.json:figure.shoulder=-5" "丸め: form.json:figure.round=9; form.json:figure.shoulder=-8" --out 図.png
    python -m halo trial projects/<作品> --head --case "薄い唇: face/look.json:lips.side.amount=.6" --mix なし a tehe --out 図.png

  --case "案の名前: ファイル:場所=値; ファイル:場所=値"　場所は点でつなぐ（figure.shoulder・3.at.0）。並び（配列）のファイルで名前から書くと、その名前を持つ段を探す。値は JSON。@ファイル で中身を読み込む
  --head    顔（face/*.json）だけの案。頭の素体を作って描く（1案 約1分）。付けないと、人物を最後まで組む（変えた段から後だけを作り直す）
  写す所と向き・表情は halo faces と同じ（--show 上半身・全身 も使える）。--keep で写しと素体を残す
案は1つずつ順に組む。同時に組むと、混み合ってかえって遅い。"""
import json
import os
import re
import shutil
import uuid
import time
from pathlib import Path
from .core.geom import ROOT
HEAVY = ("parts", "export", "check", "notes")      # 形に関わらない物は写さない
WORK = ROOT / "work/trial"


def parse(a):
    """"名前: ファイル:場所=値; …" → (名前, [(ファイル, 場所, 値)])"""
    n, _, m = a.partition(": "); out = []
    for x in filter(None, (v.strip() for v in m.split(";"))):
        g = re.match(r"([^:=]+\.json):([^=]+)=(.+)$", x, re.S)
        if not g: raise ValueError(f'--case の "{x}" が読めません。"form.json:figure.shoulder=-5" のように書いてください')
        relative = Path(g[1].strip())
        if relative.anchor or ".." in relative.parts:
            raise ValueError("変更できるのは作品内の相対パスだけです")
        v = g[3].strip()
        try: v = json.loads(Path(v[1:]).read_text("utf8")) if v.startswith("@") else json.loads(v if not re.match(r"-?\.\d", v) else v.replace(".", "0.", 1))
        except json.JSONDecodeError: pass      # 文字のまま使う
        out.append((g[1].strip(), g[2].strip().split("."), v))
    if not out: raise ValueError(f'--case の "{a}" に、変える値がありません')
    return n.strip(), out


def put(d, path, v):
    """d の中の path を v にして、前の値を返す。途中が無ければ止める（書き間違いを、新しい項目として足さない）。最後の1つだけは、無ければ足す"""
    for i, k in enumerate(path):
        if isinstance(d, list) and not k.isdigit():
            L = [q for q in d if isinstance(q, dict) and k in q]
            if len(L) != 1: raise ValueError(f"{'.'.join(path)}：「{k}」を持つ段が {len(L)} 個あります。番号で書いてください")
            d = L[0]
        k = int(k) if isinstance(d, list) else k
        if i == len(path) - 1:
            old = d[k] if isinstance(d, list) or k in d else None; d[k] = v; return old
        if not isinstance(d, (dict, list)) or (isinstance(d, dict) and k not in d): raise ValueError(f"{'.'.join(path)}：「{k}」がありません")
        d = d[k]


def copy(project, to):
    """作品の写し。設定は写し、絵はつなぐだけ（容量を取らない）"""
    P = Path(project)
    for f in P.rglob("*"):
        r = f.relative_to(P)
        if r.parts[0] in HEAVY or not f.is_file(): continue
        q = to / r; q.parent.mkdir(parents=True, exist_ok=True)
        if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".npz", ".mp4"):
            try: os.link(f, q); continue
            except OSError: pass
        shutil.copy2(f, q)
    return to


def drop(p, inside):
    """自分が作った写しだけを消す"""
    p, inside = Path(p).resolve(), Path(inside).resolve()
    if inside not in p.parents: raise RuntimeError(f"{p} は消しません")
    if p.is_dir(): shutil.rmtree(p)
    elif p.exists(): p.unlink()


def run(project, cases, out, head=False, keep=False, **view):
    from . import notes
    from .face import sheet
    P = Path(project); L = [parse(a) for a in cases]; stamp = uuid.uuid4().hex; made, src, rep = [], [], {}
    if len({n for n, _ in L}) != len(L): raise ValueError("--case の案の名前は、別々にしてください")
    base = json.loads((P / "project.json").read_text("utf8"))["character"]["base"]; hide = ("髪", "羽と飾り") if view.get("bare") else (); bad = [f for _, ed in L for f, _, _ in ed if head and not f.startswith("face/")]
    if bad: raise ValueError(f"--head で変えられるのは face/ の設定だけです：{'・'.join(sorted(set(bad)))}")
    try:
        for i, (n, ed) in enumerate(L):
            t = time.time(); d = WORK / f"trial{stamp}_{i}"; made.append((d, WORK)); copy(P, d); log = {}; docs = {}
            for f, path, v in ed:
                if not (d / f).resolve().is_relative_to(d.resolve()): raise ValueError("作品外の設定は変更できません")
                if not (d / f).is_file(): raise ValueError(f"{f} が作品にありません")
                docs.setdefault(f, json.loads((d / f).read_text("utf8"))); log[f"{f}:{'.'.join(path)}"] = [put(docs[f], path, v), v]
            for f, q in docs.items(): (d / f).write_text(json.dumps(q, ensure_ascii=False, indent=1), "utf8")
            if head or any(f.startswith("face/") for f in docs):
                from .face import craft
                name = f"trial{stamp}_{i}_face"; made += [(ROOT / "assets/base" / name, ROOT / "assets/base"), (ROOT / "assets/base" / f"{name[:-5]}_head", ROOT / "assets/base")]; craft.craft(d, name)
                if head: src.append((n, sheet.Head(name, d)))
                else: q = json.loads((d / "project.json").read_text("utf8")); q["character"]["base"] = name; (d / "project.json").write_text(json.dumps(q, ensure_ascii=False, indent=1), "utf8")
            if not head: made.append((notes.snapshot_path(d), notes.snapshot_path(d).parent)); notes.build(d); src.append((n, sheet.Person(d, None, hide)))
            rep[n] = {"変えた値 [前, 後]": log, "秒": round(time.time() - t)}
        now = ("今", sheet.Head(base, P) if head else sheet.Person(P, None, hide)); return {"案": rep, **sheet.run(P, out, sources=[now, *src], **view)}
    finally:
        if not keep:
            src.clear()
            for p, inside in made: drop(p, inside)
