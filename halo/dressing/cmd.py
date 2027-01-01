# Copyright (c) 2026 Lida
"""python -m halo dressing の段取り。途中の結果は work/dressing/<作品>/ に残し、元が変わった段から先だけをやり直す"""
import hashlib, inspect, json, os, pickle
from pathlib import Path
import numpy as np
from ..notes import folder_of
from . import act, check, garment, mesh, off, on, person, solver, spec
from .solver import Body, Scene, say, solve
ROOT = Path(__file__).resolve().parents[2]; KIND = {"外す": ("off", off), "留める": ("on", on)}; WHOLE = ("手袋", "胴着"); FLOOR = -.075      # 床の高さ m（靴の底より少し下）


def mark(*a): return hashlib.sha256(json.dumps(a, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:20]


class Work:
    def __init__(s, project, out=None, file=None, backend="auto", cores=4):
        s.folder = Path(folder_of(project)); s.c = spec.read(s.folder); s.out = Path(out) if out else ROOT / "work/dressing" / s.folder.name; s.out.mkdir(parents=True, exist_ok=True); s.file = person.source(s.folder, file); q = s.file.stat(); code = [inspect.getsource(m) for m in (person, mesh, garment)] + [inspect.getsource(act.rest_shell), inspect.getsource(act.stand)]; s.key = mark(str(s.file), q.st_size, q.st_mtime_ns, {k: v for k, v in s.c.source.items() if k not in ("hands", "under")}, code); s.how = dict(backend=backend, cores=cores)

    def keep(s, name, make, key=None):
        """元が同じなら残した物を読む"""
        f = s.out / f"{name}.pkl"; key = key or s.key
        if f.is_file():
            with open(f, "rb") as h:
                if pickle.load(h) == key: return pickle.load(h)
        say("用意", name); r = make(); t = f.with_name(f"{f.name}.{os.getpid()}.tmp")
        with open(t, "wb") as h: pickle.dump(key, h); pickle.dump(r, h)
        t.replace(f); return r

    def ready(s):
        """人物・計算する服・体の殻"""
        s.d = {**s.keep("person", lambda: person.take(s.file, s.c)), "c": s.c}

        def make():
            B = act.rest_shell(s.d); S = garment.sheets(s.d); V, T, off_, _ = garment.sew(S, s.c); V = garment.clear(V, T, (act.stand(s.d, B), B[1])); o = garment.build(s.d, S, V, off_); o.pop("c"); return B, o
        s.B, s.o = s.keep("garment", make); s.o["c"] = s.c; s.clothes, tacks = garment.garment(s.d, s.o); rig = act.Rig(s.d["bones"]); BV, BT, BW = s.B; _, _, D, P, _ = act.solve(rig, np.zeros(1), s.d["parts"]["Face.Skin"], s.c.hands["waist"]); b = act.lbs(rig, BV, BW, D, P, 0); F = act.Hands(s.d, rig).cut(BT, BW)
        s.base = Scene(s.clothes, [Body("体", F, np.array([0, 1.5]), np.stack([b, b]), friction=.1)], 1.5, floor=FLOOR, tacks=tacks); garment.attach(s.base, s.o, s.c.opening["hooks"]); return s

    def solve(s, scene, folder, timeout=3600): return solve(scene, folder, timeout=timeout, **s.how)

    def worn(s):
        """何にも固定せずに、腰の帯だけで留まった立ち姿"""
        r = s.solve(s.base, s.out / "hold"); x = [v[-1].astype(float) for v in r["clothes"].values()]; w = check.waist(s.o, x[0])
        if abs(w["下がり_mm"]) > 40: raise RuntimeError(f"服が腰に留まりません（下がり {w['下がり_mm']} mm）。dressing.json の band・top・opening を見直します")
        return x

    def do(s, name):
        """→ 服ごとの (コマ, 点, 3)"""
        k, m = KIND[name]; now = s.worn() if name == "外す" else [x[-1].astype(float) for x in s.do("外す")]; X, R = m.run(s.d, s.o, s.base, s.B, now, s.out, s.solve); s.report = dict(計算_秒=round(sum(r["solve_seconds"] for r in R)), CPU_コア=round(max(r["cpu_cores_used"] for r in R), 2), 解いた段=len(R), 前の結果を使った段=sum(bool(r.get("reused")) for r in R)); t = s.out / f".{k}.{os.getpid()}.npz"; np.savez_compressed(t, **{f"c{i}": x for i, x in enumerate(X)}); t.replace(s.out / f"{k}.npz"); return X


def frames(a, n):
    L = [int(x) for x in a.split(",") if x.strip()]
    keep = [x for x in L if 0 <= x < n]      # 2つの動きに同じ一覧を使えるように、範囲の外は飛ばす
    if not keep: raise ValueError(f"コマは 0〜{n - 1} です")
    return keep


def run(a):
    if a.cores < 1: raise ValueError("--cores は 1 以上です")
    s = Work(a.project, a.out, a.person, a.backend, a.cores)
    if not a.act: return dict(checked=False, 服=s.c.name, 計算器=solver.available(), 中に着る服=list(s.c.inner), 残した結果=[k for k, (f, _) in KIND.items() if (s.out / f"{f}.npz").is_file()], フォルダ=str(s.out))
    inner = None if a.inner == "なし" else a.inner or next(iter(s.c.inner), None)
    if inner and inner not in s.c.inner: raise ValueError(f"中に着る服 {inner} はありません（{'・'.join(s.c.inner)}・なし）")
    acts = [n for x in a.act for n in ((*KIND, *WHOLE) if x == "全身" else (x,))]; acts = list(dict.fromkeys(acts)); skirt = [n for n in acts if n in KIND]; out = {}; films = []
    if not skirt and (a.sheet or a.near or a.film): raise ValueError("手袋と胴着の図と動画は、--take で記録してから、作品のカットで作ります（手本は projects/dressing_full）")
    if "胴着" in acts or "手袋" in acts:
        from . import wardrobe      # 長い計算の前に、設定の誤りを返す
        if s.c.wardrobe is None: raise ValueError(f"{s.folder.name} の dressing.json に wardrobe がありません。書き方は docs/着脱.md です")
    if skirt: s.ready()
    for name in acts:
        if name in WHOLE: out[name] = wardrobe.do(s, name, a.take, not a.no_check, a.cores); continue
        k, m = KIND[name]; X = s.do(name); t = np.arange(len(X[0])) / act.FPS; move = m.show(t, X, s.o); r = out[name] = dict(s.report)
        if not a.no_check: r["検査"] = check.run(s.d, s.o, s.clothes, X, s.B, move, name)
        if a.take:
            from . import take
            r["撮り置き"] = take.bake(s, name, X, move, a.cores)
        if a.sheet or a.near or a.film:
            from PIL import Image
            from . import show
            F = show.Film(s.d, s.o, s.clothes, X, s.B, move, inner); r["図"] = []
            for q, v, near in ((a.sheet, (20, 160), False), (a.near, (15, 60), True)):
                if q: f = s.out / f"{k}_{'near' if near else 'sheet'}.png"; Image.fromarray(F.rows(frames(q, F.n), v, near)).save(f); r["図"].append(str(f))
            if a.film: f = s.out / f"{k}.mp4"; F.movie(f); films.append(f); r["動画"] = str(f)
    if len(films) > 1: from .show import join; join(films, s.out / "着脱.mp4"); out["続けた動画"] = str(s.out / "着脱.mp4")
    done = [r["検査"]["ok"] for r in out.values() if isinstance(r, dict) and "検査" in r]; return dict(checked=bool(done), ok=all(done) if done else None, **out)
