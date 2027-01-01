# Copyright (c) 2026 Lida
"""検査の入り口。check() と compare()。結果は JSON と図で出す。"""
import copy, json, os, pickle, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
from ..core.geom import ROOT, Tree
from . import mesh, pose
from .mesh import OK, NG, EYE, NA, M, Q
from .source import load, driver, probe, rule, quads, resolve
from .topo import Topo
from .limits import merge


# 図を見て人が決める項目と、この検査では調べない項目（基準書の番号）
SEE = (("Q02", "少ない列で形を表しているか"), ("Q05", "列の増減の場所"), ("Q06", "無地での面のうねり・つまみ・段"), ("Q10", "頭の形と顔の向き"), ("Q11", "どの角度でも同じ人物に見えるか"), ("Q12", "目が顔の丸みに沿うか"), ("Q13", "顎の線と首の境"), ("Q14", "線と面の強弱"), ("Q15", "顔立ちの要素が全角度で残るか"), ("Q20", "頭・胸郭・骨盤の向き"), ("Q21", "横から見た体の線と重心"), ("Q22", "関節の目印の位置"), ("Q23", "手足のふくらみの頂点のずれ"), ("Q24", "手足の付け根のつながり"), ("Q25", "簡略化の意図"))
OUTSIDE = (("M40", "三角の分け方の固定", "書き出しの設定なので、ここでは分からない"), ("M41", "法線マップの焼き方", "書き出しの設定なので、ここでは分からない"), ("M42", "書き出しの読み直し", "書き出した GLB を compare に渡すと調べられる"), ("M43", "出力先での表示", "出力先で人が見る"))


def plain(x):
    if isinstance(x, dict): return {str(k): plain(v) for k, v in x.items() if str(k) not in ("lines", "edges")}
    if isinstance(x, (list, tuple)): return [plain(v) for v in x]
    if isinstance(x, np.ndarray): return dict(count=len(x), first=plain(x[:40].tolist())) if x.ndim > 1 or len(x) > 60 else plain(x.tolist())
    if isinstance(x, (np.floating, float)): return None if not np.isfinite(x) else round(float(x), 7)
    if isinstance(x, np.integer): return int(x)
    if isinstance(x, np.bool_): return bool(x)
    return x


def summary(items):
    m = [i for i in items if i["stage"] == M]; q = [i for i in items if i["stage"] == Q]; c = lambda L, r: [i["id"] for i in L if i["result"] == r]; ng, eye = c(m, NG), c(m, EYE)
    return dict(minimum=NG if ng else "目で確認が残る" if eye else OK, minimum_failed=ng, minimum_to_see=eye, not_tested=c(items, NA), quality="未確認（人が図を見て決める）", quality_to_see=c(q, EYE))


def text(r):
    s = r["summary"]; L = [f"最低条件: {s['minimum']}" + (f"（外れた項目 {', '.join(s['minimum_failed'])}）" if s["minimum_failed"] else ""), f"品質条件: {s['quality']}", ""]
    for i in r["items"]: L.append(f"[{i['result']}] {i['id']} {i['name']}" + (f" … {i['value']}{i['unit']}" if i["value"] is not None else "") + (f"（基準 {i['limit']}）" if i["limit"] else "") + (f"\n      {i['cause']}" if i["cause"] else ""))
    return "\n".join(L)


def _out(out): d = Path(out) if out else ROOT / "work/quality/last"; d = d if d.is_absolute() else ROOT / d; d.mkdir(parents=True, exist_ok=True); return d


def _split(tp, rig, base, poses, jobs, workers, lim):
    """ポーズと表情を、別のプロセスに分けて同時に計算する（呼ぶ側のスクリプトに決まりを求めない）"""
    n = max(1, min(workers, (os.cpu_count() or 2) - 2)); d = Path(tempfile.mkdtemp(prefix="halo_quality_")); f = d / "in.pkl"
    with open(f, "wb") as h: pickle.dump((tp, rig, base, poses, jobs, lim), h, protocol=5)
    env = dict(os.environ, PYTHONPATH=str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"); P = [subprocess.Popen([sys.executable, "-m", "halo.quality.worker", str(f), str(k), str(n), str(d / f"o{k}.pkl")], env=env, cwd=str(ROOT), stderr=subprocess.PIPE) for k in range(n)]; R = {}
    try:
        for k, p in enumerate(P):
            e = p.communicate()[1]
            if p.returncode: raise RuntimeError("検査の計算が止まりました\n" + e.decode("utf8", "replace")[-1500:])
            with open(d / f"o{k}.pkl", "rb") as h: R |= pickle.load(h)
    finally:
        for p in P:
            if p.poll() is None: p.kill()
        for q in d.glob("*.pkl"): q.unlink()
        d.rmdir()
    return R


def intended(path):
    """作品の openings.json（意図した縁の一覧。書き方は mesh.check_edges）→ 列。無ければ None"""
    if not Path(path).is_file(): return None
    L = json.loads(Path(path).read_text("utf8"))
    for i, q in enumerate(L):
        if not (isinstance(q, dict) and isinstance(q.get("part"), str) and str(q.get("why", "")).strip() and len(q.get("p") or ()) == 3 and float(q.get("r", 0)) > 0): raise ValueError(f"{path} の {i + 1} 件目：part・p（3つの数）・r（正の数）・why（理由）が要ります")
    return L


def check(target, rig=None, out=None, poses="standard", mixes=None, singles=True, expressions=True, images=True, workers=6, limits=None, correct="auto", not_expressions=(), helpers="auto", simulation=None, **kw):
    """標準の検査。target: Part・部品の列・Base・GLB・素体の名前。
    kw: openings（意図した縁の一覧。書き方は mesh.check_edges）, symmetric（左右対称に作る部品名の列。True は目で確認）, faces（{部品: 四角面の一覧}）, most（骨の上限）。correct: 姿勢の補正。"auto" は素体の base.drive(D) を使う（無い素体・GLB・部品の列では補正なし）。None で切る。自分で渡すときは correct(rig, D) → {キー: 量}。補正があれば、効かせた状態で合否を決め、補正なしの値も並べる。
    not_expressions: 表情ではないキー（名前の列。終わりが * なら頭で一致。関数でもよい）。correct が使ったキーは自動で除く。limits: 替えたい数値（limits.py の DEFAULT）。
    helpers: ほかのキーの量から決まる補助の表情キー。{補助キー: (元のキー, …)}（量の積）か、{キー: 量} → {キー: 量} の関数。"auto" は表情の仕組みに聞く。実際に効く組と量で合否を決め、単独の形は E00 の alone に記録だけする。not_expressions に入っていても調べる
    poses: "standard"・None・Pose の列。戻り値は辞書（JSON と同じ中身）。図と JSON は out に書く"""
    t0 = time.time(); lim = merge(limits); target = resolve(target); no_rig = rig is None; parts, rig = load(target, rig); correct = driver(target) if isinstance(correct, str) and no_rig else None if isinstance(correct, str) else correct; own = quads(target, parts)
    if not lim["sway_bones"]:
        rows = getattr(target, "chains", None) or []
        lim["sway_bones"] = tuple(
            name for row in rows if isinstance(row, dict) and isinstance(row.get("bones"), (list, tuple))
            for name in row["bones"] if isinstance(name, str))
    kw["faces"] = {**own, **(kw.get("faces") or {})}; d = _out(out); items, tp, base, tree = mesh.check_mesh(parts, rig, limits=lim, **kw); undress(target, tp); T = [("網目", time.time() - t0)]; t = time.time(); ps = [] if rig is None or poses is None else pose.standard(rig, lim["angles"]) if isinstance(poses, str) else list(poses); used = pose.corrected(ps, rig, correct) if correct and rig is not None else set(); used |= probe(rig, correct) if correct and rig is not None else set(); no = pose.matcher(not_expressions); todo = pose.face_jobs(tp, mixes, singles, lim, lambda k: k in used or no(k), rule(target, helpers)) if expressions else ([], []); PR = FR = jobs = []
    if simulation is not None:
        errors = simulation["errors"]
        items.append(mesh.item("SIM01", M, "揺れと接触補正の骨の接続", NG if errors else OK,
                               len(errors), "件", "0件", cause="、".join(errors), simulation=simulation))
    if ps or expressions:
        pre = _split(tp, rig, base, ps, todo[0], workers, lim) if workers > 1 and len(tp) and len(ps) + len(todo[0]) > 6 else {}
        if ps: a, PR, ps = pose.check_poses(tp, rig, base, ps, pre=pre, lim=lim); items += a
        else: items.append(mesh.item("M20", M, "ポーズの検査", NA, cause="骨組みが無いか、ポーズの検査を切っている"))
        if expressions: a, FR, jobs = pose.check_faces(tp, base, mixes, singles, pre=pre, lim=lim, jobs=todo); items += a
        else: items.append(mesh.item("E00", M, "表情の検査", NA, cause="表情の検査を切っている"))
    items += [mesh.item(k, Q, n, EYE, cause="固定した向きの図で見る") for k, n in SEE] + [mesh.item(k, M, n, NA, cause=c) for k, n, c in OUTSIDE]; T.append(("動き", time.time() - t)); t = time.time(); pics = {}
    if images: from . import pictures; pics = pictures.check_pictures(d, tp, rig, items, tree, ps, PR, jobs, lim["fov"])
    T.append(("図", time.time() - t)); r = dict(kind="check", points=sum(len(p.V) for p in parts.values()), faces=sum(len(p.T) for p in parts.values()), parts=len(parts), summary=summary(items), corrected=bool(correct), correction_keys=len(used), limits=lim, items=items, poses=[{k: v for k, v in x.items() if k in ("name", "corrected", "flips", "flips_hidden", "flips_raw", "crossing", "crossing_hidden", "sway", "touching", "touching_seen", "touch_depth_mm", "stretch", "gap_mm")} for x in PR], expressions=[{k: v for k, v in x.items() if k in ("id", "name", "s", "flips", "crossing", "visible", "crossing_mm", "stretch", "gap_mm", "pairs")} for x in FR], images=pics, seconds={a: round(b, 1) for a, b in T} | {"合計": round(time.time() - t0, 1)}); r = plain(r); (d / "report.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf8"); (d / "report.txt").write_text(text(r), "utf8"); return r


def undress(target, tp):
    """服を着た Base の肌は、隠れた面が外してある。M24 の辺は、外す前の四角面から取る（着る服で母数が変わらないように）"""
    f = getattr(target, "face", None); bare = getattr(target, "bare", None)
    if f is None or bare is None or f.name not in tp or len(bare[0]) == len(f.T): return
    q = copy.copy(f); q.T = bare[0]; F = quads(target, {f.name: q}).get(f.name)
    if F is not None: tp[f.name].whole(F)


def compare(before, after, region=None, rig=None, out=None, images=True, tol=None):
    """前後の比較。region は compare.inside の書き方（球・箱・部品・点の番号・関数・その列）。None なら全部を範囲の外とみなす"""
    from .compare import compare_parts
    t0 = time.time(); A, ra = load(before, rig); B, rb = load(after, rig); d = _out(out); items, info, paint = compare_parts(A, B, region, tol); pics = {}
    if images: from . import pictures; pics = pictures.compare_pictures(d, {n: Topo(p) for n, p in A.items()}, {n: Topo(p) for n, p in B.items()}, ra or rb, paint, items)
    r = plain(dict(kind="compare", summary=summary(items), **info, items=items, images=pics, seconds=round(time.time() - t0, 1))); (d / "compare.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf8"); (d / "compare.txt").write_text(text(r), "utf8"); return r


SCHEMA = "halo.quality/2"


def inspect(target, before=None, region=None, rig=None, out=None, level="full", images=True, explained=None, **kw):
    """外から呼ぶ入り口。形・重み・貫通の検査と、before があれば前後比較をまとめて行う。
    level: "full"（全部）・"mesh"（動かす前だけ、数秒）・"compare"（前後比較だけ。before が要る）。kw は check と同じ。
    openings を渡さなければ、out の1つ上（halo check では作品のフォルダ）の openings.json を読む。
    戻り値と out/result.json は同じ中身：
      schema, ok（外れた最低条件が無い）, explained [{from, id, name, value, why, image}], failed [{from, id, name, value, unit, limit, cause, where}], to_see [{from, id, name}], not_tested [{from, id, name}],
      quality（常に「未確認」）, images {名前: 絶対パス}, seconds, check（check() の結果か None）, compare（compare() の結果か None）
    ok は壊れていないことだけを表す。to_see が残る間は、合格と表示しないexplained: {"X05": {"why": 理由, "image": 図のパス}}。基準書に無い補助の番号 X の外れを、意図した物として外す。
    理由と、実在する図の両方が要る。M・E・C には使えない"""
    explained = dict(explained or {})
    for k, v in explained.items():
        if not k.startswith("X"): raise ValueError(f"explained: {k} は外せません。使えるのは X の番号だけ")
        if not (isinstance(v, dict) and str(v.get("why", "")).strip() and v.get("image") and Path(v["image"]).is_file()): raise ValueError(f"explained: {k} には理由 why と、実在する図 image が要ります")
    if level not in ("full", "mesh", "compare"): raise ValueError(f"level: {level!r} は使えません。full・mesh・compare")
    if level == "compare" and before is None: raise ValueError("前後比較には before が要ります")
    if "openings" not in kw and out is not None: kw["openings"] = intended(Path(out).parent / "openings.json")
    t0 = time.time(); d = _out(out); c = b = None
    if level != "compare": c = check(target, rig, d / "check", images=images, **((dict(poses=None, expressions=False) | kw) if level == "mesh" else kw))
    if before is not None: b = compare(before, target, region, rig, d / "compare", images=images)
    L = [(n, i) for n, r in (("check", c), ("compare", b)) if r for i in r["items"]]; f = lambda res, *k: [dict({"from": n}, **{x: i.get(x) for x in ("id", "name", *k)}) for n, i in L if i["result"] == res]
    failed = [x for x in f(NG, "stage", "value", "unit", "limit", "cause", "where")]; told = [dict({q: x[q] for q in ("from", "id", "name", "value", "unit")}, why=explained[x["id"]]["why"], image=str(explained[x["id"]]["image"])) for x in failed if x["id"] in explained]; failed = [x for x in failed if x["id"] not in explained]; pics = {f"{n}.{k}": str(d / n / v) for n, r in (("check", c), ("compare", b)) if r for k, v in r["images"].items()}
    r = dict(schema=SCHEMA, ok=not failed, failed=failed, explained=told, to_see=f(EYE, "stage"), not_tested=f(NA, "cause"), quality="未確認", images=pics, seconds=round(time.time() - t0, 1), check=c, compare=b); (d / "result.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf8"); return r
