# Copyright (c) 2026 Lida
"""胸・おへそ・肩・わきの網目の輪を、測る・作る・整える（python -m halo loops <作品>）。中身は halo/body/loops.py、設定は作品の loops.json。
服を着せる前の体で、輪が閉じているか・動かしたときに四角がつぶれないかを測り、輪で囲む案・並べ直す案を、今と数・網目の図で比べる。作品は --write を付けたときだけ変える"""
import json
import pickle
from pathlib import Path

import numpy as np

from .body import loops as L

BAD = 3.        # どれかの姿で、つぶれた四角がこれ（%）以上なら、並べ直しを試す
VIEW = {"胸": (35, 0, .24), "おへそ": (0, 0, .11), "肩": (60, 35, .30), "わき": (55, -35, .30)}      # 図の向き（左右・上下 度）と幅 m
LAST = "網目の輪"


def body(project):
    """服を着せる前の体（loops.json を当てる前）"""
    from . import person, spec
    folder = Path(project); folder = folder if folder.is_dir() else folder.parent; c = spec.normalize(json.loads((folder / "project.json").read_text("utf8")))["character"]
    if not (folder / "models").exists(): c = {**c, "outfit": {**c["outfit"], "type": "none", "socks": "none"}, "hair": {**c["hair"], "style": "none"}}      # 組み込みの服は体と一緒に作られ、隠れた肌の面が外れているので、外して見る
    names = [x[0] for x in person.chain(c, folder, shade=True).steps]; at = next(n for n in ("皿の輪", "直し", "付け根の線", "お尻の輪", "体の線", "かかと", "面") if n in names); return person.build(c, folder, shade=True, upto=at)[0]


def copy(b): return pickle.loads(pickle.dumps(b, 5))


def plan(b, only=L.NAMES, had=None):
    """b に当てる案 → (設定, 当てた体, したこと, 見送った訳)"""
    q = {k: dict(v) for k, v in (had or {}).items() if k in L.NAMES}; no = {}; a = copy(b); did = {}
    for n in only:
        if n in L.NAMES[:2] and "make" not in q.get(n, {}) and not L.circled(b, n): q.setdefault(n, {})["make"] = True
    if "胸" in only and L.valley(M := L.Mesh(b), L.places(M))["つながり"]: q.setdefault("胸", {})["valley"] = True
    make = {n: {k: v[k] for k in ("valley", "make", "under") if k in v} for n, v in q.items() if {"make", "valley", "under"} & set(v)}
    if make: did = L.apply(a, make)
    if did.get("胸") == L.FAIL: no["胸"] = L.FAIL; q["胸"].pop("make"); q = {k: v for k, v in q.items() if v}
    if "胸" in only and "under" not in q.get("胸", {}) and (u := L.under(M := L.Mesh(a), L.places(M))) and u["曲がり数"]:      # 輪の角が折れ目へ来ると、線が V 字に寄る
        c = copy(a); was, now = L.smooth_under(c)
        if now < was: a = c; q.setdefault("胸", {})["under"] = True; did["胸の下"] = f"線の V 字を {was} → {now}か所にならした"
        if now: no["胸の下"] = f"線の V 字が {now}か所残る"
    m = L.measure(a); want = {n: q.get(n, {}).get("even", 1.) for n in only if "even" in q.get(n, {}) or m[n].get("最悪", ("", 0))[1] >= BAD}
    for _ in range(3):
        if not want: break
        c = copy(a); L.even(c, want); r = L.measure(c); worse = [n for n in want if r[n]["最悪"][1] > m[n]["最悪"][1] - .5]
        if c.loops_off > 1.001: want = {n: v / 2 for n, v in want.items()}; continue      # 立ち姿の面がずれるなら、弱めて試し直す
        if worse: [no.__setitem__(n, "並べ直しても、つぶれが減らなかった") or want.pop(n) for n in worse]; continue
        a = c; did["並べ直した"] = "・".join(want); break
    else: no.update({n: "並べ直すと、立ち姿の面がずれる" for n in want}); want = {}
    q = {n: {k: v for k, v in {**q.get(n, {}), "even": want.get(n)}.items() if v is not None and (k != "even" or n in want)} for n in L.NAMES}; return {n: v for n, v in q.items() if v}, a, did, no


def moved(a, b):
    """立ち姿の面が、どれだけ動いたか mm（99%・最大）"""
    from .core.geom import Tree
    T = np.asarray(b.face.T); C = b.face.V[T].mean(1); d = np.linalg.norm(Tree(a.face.V, a.face.T).near(C)[0] - C, axis=1) * 1000; return round(float(np.percentile(d, 99)), 2), round(float(d.max()), 2)


def picture(rows, name, path):
    """rows [(見出し, 体, 数)] を、立ち姿と、いちばんつぶれる姿で並べた網目の図。青い線は閉じた輪、赤い面はつぶれた四角"""
    import cv2
    from . import flow
    C = []; yaw, pitch, span = VIEW[name]; bad = max((r for _, _, r in rows if "姿" in r), key=lambda r: r["最悪"][1], default=None)
    if bad is None: return None
    pose = bad["最悪"][0] if bad["最悪"][0] != "立ち姿" else {"おへそ": "反らす"}.get(name, "腕を上げる 100度")
    for lab, b, r in rows:
        M = L.Mesh(b); at = L.places(M); w = L.region(M, name, at); k = np.flatnonzero((w[M.Q] > .02).all(1) & (M.V[M.Q][:, :, 1].mean(1) > (-1 if name == "おへそ" else 0)))
        for x in ("立ち姿", pose):
            if x not in r.get("姿", {}): continue
            X = M.V if x == "立ち姿" else L.bent(M, L.poses(b, name)[x]); t = np.clip((L.shape(X, M.Q)[0] - 30) / 40, 0, 1)[:, None]; u = np.unique(M.Q[k]); s, hi, lo = r["姿"][x]; C.append((flow.wire(X, M.Q, yaw, pitch, (520, 520), at=(X[u].max(0) + X[u].min(0)) / 2, span=span, tint=(1 - t) * [236, 238, 243] + t * [250, 90, 70], loops=[(o["L"], (30, 110, 220), True) for o in L.circles(M, name, at)], line=.6, only=k), f"{lab}　{x}", f"つぶれた四角 {s}%　閉じた輪 {r['囲む輪']}本"))
    im = flow.board(f"{name}の網目", C, len(C)); path.parent.mkdir(parents=True, exist_ok=True); cv2.imencode(path.suffix, im[:, :, ::-1], [1, 92])[1].tofile(path); return path


def report(lab, name, r):
    if "姿" not in r: return print(f"{name}　{lab}：{r['訳']}")
    print(f"{name}　{lab}：閉じた輪 {r['囲む輪']}本　辺 {r['辺mm']}mm　極（辺が3本・5本の点）{r['極']}\n　　つぶれた四角 " + "　".join(f"{k} {v[0]}%" for k, v in r["姿"].items() if k == "立ち姿" or v[0] >= .5) + f"　いちばん伸びる {max(v[1] for v in r['姿'].values())}倍・縮む {min(v[2] for v in r['姿'].values())}倍")
    if "谷" in r: tell(lab, r["谷"]); fold(lab, r["胸の下"])


def tell(lab, v):
    """胸の谷が途中でつながっているときだけ、場所と、よくある原因を書く"""
    if v["つながり"]: z, d, s = v["つながり"]; print(f"胸　{lab}：高さ {z}cm で左右がつながっています（谷の深さ {d}mm、上下は {s}mm）。体の形を絵に合わせる表（form.json の profile）が、服に隠れる高さまで入っていると起きます")


def fold(lab, u):
    """胸の下の折れ目（服を着せる前の体）"""
    if not u: return print(f"胸の下　{lab}：折れ目は、はっきりしていません")
    a, y, z = u["曲がり"]; print(f"胸の下　{lab}：折れ目の高さ {u['折れ目cm']}cm　いちばん出る所 {u['頂cm']}cm　奥行き {u['奥行きmm']}mm　下側の傾き {u['傾き']}度　折れ目に沿う線の曲がり 最大{a}度" + (f"\n　　横 {y}cm・高さ {z}cm の近くで、線が V 字に寄っています（{L.BENT:.0f}度を超える所 {u['曲がり数']}か所）。--now を外すと、ならす案を出します" if u["曲がり数"] else ""))


def run(project, out=None, write=False, only=None, at=None, now=False, under=None):
    folder = Path(project); folder = folder if folder.is_dir() else folder.parent; f = folder / L.FILE; only = tuple(only or L.NAMES); out = Path(out or Path("work/loops") / folder.resolve().name); had = L.load(folder) or {}; raw = body(folder)
    if at is not None:
        if "おへそ" not in only: raise ValueError("--at はおへその高さ（cm）です。--only おへそ と一緒に書いてください")
        had = {**had, "おへそ": {**had.get("おへそ", {}), "make": {**(had.get("おへそ", {}).get("make") if isinstance(had.get("おへそ", {}).get("make"), dict) else {}), "at": at}}}; L.validate(had)
    if under is not None:
        if "胸" not in only: raise ValueError("--under は胸の下の折れ目の高さ（cm）です。--only から胸を外さないでください")
        had = {**had, "胸": {**had.get("胸", {}), "under": {"height": under}}}; L.validate(had)
    was = L.load(folder) or {}; a = copy(raw); was and L.apply(a, was); m = L.measure(a); rows = {n: [("今", a, m[n])] for n in only}; new = {}; no = {}; did = {}; d = None
    if not now:
        q, b, did, no = plan(raw, only, had)
        if q != was: new = q; r = L.measure(b); d = moved(raw, b); [rows[n].append(("案", b, r[n])) for n in only]
    for n in only:
        [report(lab, n, r) for lab, _, r in rows[n]]; print("　　図", picture(rows[n], n, out / f"{n}.jpg"))
        if n in no: print(f"　　見送り：{no[n]}")
    if new: print(f"案：{json.dumps(new, ensure_ascii=False)}　{'、'.join(f'{k} {v}' for k, v in did.items())}\n立ち姿の面の動き：99%が {d[0]}mm 以内、最大 {d[1]}mm" + ("（おへその切れ込みを含む）" if "make" in new.get("おへそ", {}) else ""))
    out.mkdir(parents=True, exist_ok=True); (out / "数.json").write_text(json.dumps({n: {lab: r for lab, _, r in rows[n]} for n in only}, ensure_ascii=False, indent=1), "utf8")
    if new and write:
        if f.is_file(): (out / "前の_loops.json").write_text(f.read_text("utf8"), "utf8")
        f.write_text(json.dumps(new, ensure_ascii=False).replace("}, ", "},\n ") + "\n", "utf8"); print(f"{f} に書きました。消せば元の網目に戻ります")
        if not (folder / "models").exists(): print("この作品は組み込みの服なので、組み立てでは飛ばします。服を外すか、縫った服（python -m halo sew <作品> --style 名前）に替えると効きます")
    elif new: print(f"作品は変えていません。--write で {L.FILE} に書きます")
    elif not now: print("直す所はありません" if not no else "ほかに直す所はありません")
    return dict(ok=True, 案=new, 数={n: {lab: r for lab, _, r in rows[n]} for n in only}, 見送り=no, 面の動きmm=d)


def register(p):
    p.add_argument("project"); p.add_argument("--only", nargs="+", choices=L.NAMES, help="見る所（省くと4つとも）"); p.add_argument("--at", type=float, help="おへその高さ cm（省くと体の比から決める）"); p.add_argument("--under", type=float, metavar="CM", help="胸の下の折れ目の高さ cm（省くと今の高さのまま、線だけをならす）"); p.add_argument("--write", action="store_true", help="案を作品の loops.json に書く"); p.add_argument("--now", action="store_true", help="今の網目を測るだけ"); p.add_argument("--out", help="図の保存先（既定 work/loops/作品名）")


def command(a):
    r = run(a.project, a.out, a.write, a.only, a.at, a.now, a.under); return {k: r[k] for k in ("ok", "案", "見送り", "面の動きmm")}      # 数は、上の表と 数.json
