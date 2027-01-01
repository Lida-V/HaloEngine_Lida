# Copyright (c) 2026 Lida
"""1人のキャラクターを、絵から順に組み立てる手順。projects/<名前>/recipe.json に並べた工程のうち、入力（絵・値・前の工程・使うコード）が変わった所だけをやり直す。
工程は1つずつ単体でも動く（halo face / fit / part）。ここは順番を持つだけ。

{"steps": [
  {"make": "face", "out": "lida_d", "image": "design/face0.png", "side": "design/face90.png", "marks": "design/face0_marks.json", "color": {…}},
  {"make": "body", "out": "lida_e", "head": "lida_d", "shape": {…}},
  {"make": "fit",  "out": "lida_f", "base": "lida_e", "sheets": [["design/turn16_head.png", "design/turn16_head.json"]]},
  {"make": "look", "out": "lida",   "base": "lida_f", "image": "design/head.png", "box": […], "profile_box": […]},
  {"make": "hair", "script": "hair_chart.py", "chart": "lida", "measure": true}],
 "score": ["hair"]}"""
import contextlib, hashlib, json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = dict(face=("face/__init__.py", "face/build.py", "face/fit.py", "face/look.py", "face/parts.py"), body=("body",), fit=("face/turn.py",), look=("face/style.py", "face/look.py", "face/paint.py"), hair=("make/hair_chart.py", "make/hair_lines.py"))
BASES = HERE.parent / "assets/base"


def _files(f, q):
    """この工程が読むファイル"""
    out = [f / q[k] for k in ("image", "side", "marks", "script") if q.get(k)] + [f / x for s in q.get("sheets", ()) for x in s]
    for k in ("base", "head"):
        if q.get(k): out += sorted(p for p in (BASES / q[k]).iterdir() if p.is_file())
    return out


def _mark(f, q):
    h = hashlib.sha256(json.dumps(q, sort_keys=True, ensure_ascii=False).encode())
    code = [p for c in CODE[q["make"]] for p in (sorted((HERE / c).glob("*.py")) if (HERE / c).is_dir() else [HERE / c])]
    for p in _files(f, q) + [p for p in code if p.exists()]: h.update(p.name.encode()); h.update(p.read_bytes())
    return h.hexdigest()[:20]


def _run(f, q):
    m = q["make"]
    if m == "face":
        from . import face
        r = face.from_image(f / q["image"], q["out"], side=f / q["side"] if q.get("side") else None, marks=json.loads((f / q["marks"]).read_text("utf8")) if q.get("marks") else None, color=q.get("color")); return {k: v["mm"] for k, v in r["errors"].items()}
    if m == "body":
        from . import body
        return str(body.graft(q["head"], body.build("standard", **q["shape"]), q["out"]))[:200]
    if m == "fit":
        from .face import turn
        r = turn.refine(q["base"], q["out"], [(f / a, f / b) for a, b in q["sheets"]], pitch_keys=False, **{k: q[k] for k in ("hold", "smooth", "front_w", "face_only") if k in q}); return dict(前_mm=r["before"], 素体_mm=r["base"], 補正あり_mm=r["fixed"])
    if m == "look":
        from .face import style
        st = style.read(f / q["image"], q.get("box"), marks=json.loads((f / q["marks"]).read_text("utf8")) if q.get("marks") else None, profile=f / q["profile"] if q.get("profile") else None, profile_box=q.get("profile_box")); return style.wear(q["base"], st, q["out"])[1]
    if m == "hair":
        import runpy
        if q.get("script"): runpy.run_path(str(f / q["script"]))
        from . import part
        return dict(角度=part.angles(f, chart=q["chart"]), 毛の線=part.strands(f, chart=q["chart"])) if q.get("measure") else "ok"
    raise ValueError(f"知らない工程です: {m}（使えるのは {'・'.join(CODE)}）")


def _there(q): return (BASES / q["out"] / "base.json").exists() if q.get("out") else (HERE.parent / "assets/hair" / f"{q['chart']}.json").exists()


def run(folder, only=None, force=False, score=True, log=print):
    """順に実行する。only: この工程だけ（make の名前）。戻り値 {工程: [したこと, 秒]}, 採点"""
    f = Path(folder); R = json.loads((f / "recipe.json").read_text("utf8")); memo = f / "parts/recipe_done.json"; done = json.loads(memo.read_text("utf8")) if memo.exists() else {}; out = {}
    for i, q in enumerate(R["steps"]):
        n = f"{i + 1} {q['make']}" + (f" → {q['out']}" if q.get("out") else "")
        if only and q["make"] not in only: continue
        k = _mark(f, q)
        if not force and done.get(n) == k and _there(q): out[n] = ["変わりなし", 0]; log(n, "変わりなし"); continue
        t = time.time()
        with contextlib.redirect_stdout(sys.stderr): r = _run(f, q)
        done[n] = k; memo.parent.mkdir(exist_ok=True); memo.write_text(json.dumps(done, ensure_ascii=False, indent=1), "utf8"); out[n] = ["作った", round(time.time() - t, 1)]; log(n, out[n][1], "秒", str(r)[:300])
    if not score: return out, {}
    from . import part
    import subprocess
    def one(n): r = subprocess.run([sys.executable, "-m", "halo", "part", str(f), n], cwd=HERE.parent, capture_output=True); return r.returncode, r.stderr.decode("utf8", "replace")[-600:]
    names = list(R.get("score", ())); S = {}
    with ThreadPoolExecutor(2) as ex: done_ = list(ex.map(one, names))      # 採点は互いに独立なので2つずつ同時に
    for n, (code, err) in zip(names, done_):
        if code: raise RuntimeError(f"{n} の採点が止まりました: {err}")
        S[n] = json.loads((f / "parts" / n / "採点.json").read_text("utf8")); log(part.text(S[n]))
    return out, S
