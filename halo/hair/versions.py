# Copyright (c) 2026 Lida
"""1つの作品に、髪の版をいくつも残して切り替える。

  python -m halo hair projects/lida --versions                     版の一覧と、今どの版か
  python -m halo hair projects/lida --versions --out 図.png         全部の版を、作品の人物に着せて並べた図（作品は変えない）
  python -m halo hair projects/lida --use 元の方式 --build           切り替えて（hair.json が、その版に替わる）、人物を組み直す
  python -m halo hair projects/lida --keep-as お団子 --note "ねじって巻く"    今の髪を、版として残す（同じ名前なら置き換える）
  python -m halo hair projects/lida --compare 元の方式 結べる方式      束のまとまりごとに、形が何 mm 違うか（"今" と書くと hair.json）

版は 作品/hair_versions/名前.json に、hair.json と同じ書式で入る。人物が読むのは、これまでどおり hair.json だけ。
切り替えたら、人物を組み直す（--build を付けるか、python -m halo notes 作品 --build）。
今の hair.json に、どの版にも残していない直しがあるときは、消さないように切り替えを止める。切り替える前の髪は hair_undo.json にも残る（--undo 1 で戻る）"""
import json, os
from pathlib import Path
from .data import follow, load, normalize, write
FOLDER, INDEX = "hair_versions", "一覧.json"


def _same(a, b):
    """髪として同じか。頭の面（head）は、組む時の写しなので比べない。作った時の頭が違うときは、同じ頭へ合わせてから比べる。点の位置だけは、合わせ直すときの丸めの分（0.1 mm）まで同じとみなす"""
    def eq(x, y, near=False):
        if isinstance(x, dict) and isinstance(y, dict): return x.keys() == y.keys() and all(eq(x[k], y[k], k in ("points", "lines")) for k in x)
        if isinstance(x, list) and isinstance(y, list): return len(x) == len(y) and all(eq(p, q, near) for p, q in zip(x, y))
        return abs(x - y) <= .1 if near and x is not None and y is not None else x == y
    if a.get("head") and b.get("head"): a = follow(a, b["head"])[0]
    x, y = ({k: v for k, v in normalize(d).items() if k not in ("head", "note")} for d in (a, b)); return eq(x, y)


def _home(folder):
    f = Path(folder)
    if not (f / "hair.json").is_file(): raise ValueError(f"{f} に hair.json がありません")
    return f


def _files(f): return {p.stem: p for p in sorted((f / FOLDER).glob("*.json")) if p.name != INDEX}


def _notes(f):
    p = f / FOLDER / INDEX
    return json.loads(p.read_text("utf8")) if p.is_file() else {}


def now(folder):
    """今の hair.json と同じ中身の版の名前。無ければ None"""
    f = _home(folder); d = load(f / "hair.json")
    return next((n for n, p in _files(f).items() if _same(load(p), d)), None)


def table(folder):
    f = _home(folder); L = _files(f); N = _notes(f); at = now(f)
    return dict(今の版=at or ("どの版にも残していない髪" if L else "版はまだありません"), 版=[dict(名前=n, 今=n == at, 説明=N.get(n, "")) for n in L])


def keep(folder, name, note=None):
    """今の hair.json を、版として残す"""
    f = _home(folder); name = str(name).strip()
    if not name or name.startswith(".") or any(c in name for c in '\\/:*?"<>|') or name + ".json" == INDEX: raise ValueError(f"版の名前に使えない字があります：{name!r}")
    d = load(f / "hair.json"); normalize(d); (f / FOLDER).mkdir(exist_ok=True); p = f / FOLDER / f"{name}.json"; had = p.is_file(); write(p, (f / "hair.json").read_text("utf8")); N = _notes(f)
    if note is not None: N[name] = str(note)
    p = f / FOLDER / INDEX; t = p.with_name(f"{INDEX}.{os.getpid()}.tmp"); t.write_text(json.dumps({k: v for k, v in N.items() if k in _files(f)}, ensure_ascii=False, indent=1) + "\n", "utf8", newline="\n"); os.replace(t, p)      # 説明の一覧は髪ではないので、髪の保存（write）は通さない
    return dict(残した版=name, 置き換え=had, 束=len(d["locks"]))


def use(folder, name):
    """hair.json を、その版に替える"""
    f = _home(folder); L = _files(f)
    if name not in L: raise ValueError(f"「{name}」という版がありません（あるのは {'、'.join(L) or 'まだ無し'}）")
    old, new = load(f / "hair.json"), load(L[name]); normalize(new)
    if _same(old, new): return dict(今の版=name, 変化="もうこの版です")
    at = now(f)
    if at is None: raise ValueError("今の髪に、どの版にも残していない直しがあります。先に --keep-as 名前 で残してから、切り替えてください")
    u = f / "hair_undo.json"; U = json.loads(u.read_text("utf8")) if u.exists() else []; write(u, json.dumps((U + [old])[-30:], ensure_ascii=False)); write(f / "hair.json", L[name].read_text("utf8"))
    return dict(前の版=at, 今の版=name, 次にすること=f"python -m halo notes {f.as_posix()} --build で、人物を組み直す")


def _pick(f, name):
    L = _files(f)
    if name == "今": return load(f / "hair.json")
    if name not in L: raise ValueError(f"「{name}」という版がありません（あるのは 今、{'、'.join(L) or 'まだ無し'}）")
    return load(L[name])


def _base(f):
    """作品の頭（服と体は組まない）"""
    from ..core.base import Base
    d = json.loads((f / "project.json").read_text("utf8")); return Base((d.get("character") or {}).get("base", "elyse"))


def compare(folder, a, b):
    """2つの版の、束のまとまりごとの形の差 mm。頭に付けて組んだ面どうしで測る"""
    import numpy as np
    from ..core.geom import Tree
    from .build import Hair
    f = _home(folder); base = _base(f); out = {}; G = []
    for n in (a, b):
        h = Hair(base, _pick(f, n)); g = {}
        for p in h.pieces: g.setdefault(p.id.split("/")[0].split(" ")[0], []).append(((p.V - h.C) * 1000, p.T))
        G.append({k: (np.concatenate([v for v, _ in L]), np.concatenate([t + sum(len(v) for v, _ in L[:i]) for i, (_, t) in enumerate(L)])) for k, L in g.items()})
    for k in G[0]:
        if k not in G[1]: continue
        V, T = G[1][k]; d = np.linalg.norm(Tree(*G[0][k]).near(V)[0] - V, axis=1); i = int(d.argmax()); out[k] = {"95% mm": round(float(np.percentile(d, 95)), 2), "最大 mm": round(float(d.max()), 2), **({"最大の所 [前, 左, 高さ] mm": V[i].round().astype(int).tolist()} if d.max() > .5 else {})}
    return dict(比べた版=[a, b], 形の差=out, 片方だけの束={n: sorted(set(x) - set(y)) for n, x, y in ((a, *G), (b, *G[::-1])) if set(x) - set(y)})


def sheet(folder, docs, out, yaws=(0, 45, 90, 180), px=(330, 470)):
    """髪の設計をいくつか、作品の人物（服つき。halo notes 作品 --build が残した物）に着せ、4方向で並べた図。髪飾りと羽は外す。docs は [(題, 設計), …]"""
    from PIL import Image, ImageDraw
    from ..core.fonts import font
    from .styles import View
    v = View(folder); w, h = px; o = Image.new("RGB", (w * len(yaws), (h + 30) * len(docs)), "white"); d = ImageDraw.Draw(o)
    for i, (t, doc) in enumerate(docs):
        v.wear(normalize(doc)); y = i * (h + 30); d.text((8, y + 4), t, font=font(18), fill=(40, 40, 48))
        for j, a in enumerate(yaws): o.paste(Image.fromarray(v.draw(a, tall=8.6, drop=2.95, size=(w, h))), (j * w, y + 30))
    p = Path(out); p.parent.mkdir(parents=True, exist_ok=True); o.save(p); return dict(図=str(p), 並び=[t for t, _ in docs], 向き=list(yaws), 注意="髪飾りと羽を外して、着せ替えだけをした図です。作品のファイルは変えていません")


def arranged(folder, out=None, names=None, cut=None):
    """今の髪を、結んだ髪型に替えた図（作品は変えない）"""
    from . import arrange, ops
    from .build import Hair
    f = _home(folder); base = _base(f); d = load(f / "hair.json"); L = []
    for n in names or [n for n in arrange.NAMES if n != "下ろす"]:
        h = Hair(base, json.loads(json.dumps(d))); e = json.loads(json.dumps(h.doc)); ops.run(e, dict(op="arrange", style=n, **({"cut": cut} if cut is not None and n != "下ろす" else {})), h); L.append((n, e))
    return sheet(f, L, out) if out else dict(作れる髪型=[n for n, _ in L])


def build(folder):
    """人物を組み直す（数分）"""
    from .. import notes
    return notes.build(folder)


def run(folder, name=None, save=None, note=None, pair=None, out=None, renew=False):
    if sum(x is not None for x in (name, save, pair)) > 1: raise ValueError("切り替え・残す・比べるは、1つずつ使います")
    if note is not None and save is None: raise ValueError("--note は、版を残すときに使います")
    if renew and name is None: raise ValueError("--build は、版を切り替えるときに使います")
    if out and (name is not None or save is not None or pair): raise ValueError("--out は、版の一覧（--versions）と一緒に使います")
    if save is not None: return keep(folder, save, note)
    if pair: return compare(folder, *pair)
    if name is not None:
        r = use(folder, name)
        if renew and "次にすること" in r: r.pop("次にすること"); r["組み直した人物"] = build(folder)
        return r
    if out: f = _home(folder); return sheet(f, [(n, load(p)) for n, p in _files(f).items()] or [("今の髪", load(f / "hair.json"))], out)
    return table(folder)


def main(argv=None):
    import argparse, sys
    if hasattr(sys.stdout, "reconfigure"): sys.stdout.reconfigure(encoding="utf-8")
    x = argparse.ArgumentParser(prog="python -m halo.hair.versions", description="髪の版を残して切り替える"); x.add_argument("project", help="作品のフォルダ（例 projects/lida）"); x.add_argument("name", nargs="?", help="切り替える版の名前（書かなければ一覧）"); x.add_argument("--save", "--keep-as", dest="save", metavar="名前", help="今の髪を、版として残す"); x.add_argument("--note", metavar="ひとこと", help="--save に付ける説明"); x.add_argument("--compare", nargs=2, metavar=("版", "版"), help="束ごとの形の差 mm"); x.add_argument("--out", help="全部の版を並べた図"); x.add_argument("--build", action="store_true", help="切り替えた後に、人物を組み直す"); a = x.parse_args(argv)
    try: r = run(a.project, a.name, a.save, a.note, a.compare, a.out, a.build)
    except (ValueError, OSError) as e: print("止めました：", e, file=sys.stderr); return 1
    print(json.dumps(r, ensure_ascii=False, indent=1)); return 0


if __name__ == "__main__": raise SystemExit(main())
