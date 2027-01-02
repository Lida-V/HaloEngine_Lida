# Copyright (c) 2026 Lida
"""形を直したら、動かして確かめて、次に直す所を返す。python -m halo.rehearse <作品 | 物.json>"""
import json
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import link

ROOT = Path(__file__).resolve().parents[2]
HOME = ROOT / "work/rehearse"
OK, WARN, BAD, KEPT = "合格", "注意", "要修正", "認めた"
RANK = {BAD: 0, WARN: 1, KEPT: 2, OK: 3}
# 曲げ崩れ: 種類 → (大きさの単位, 要修正にする大きさ)。どれも【仮】
BEND = {"食い込み": ("mm（交線）", 40.), "伸び": ("倍", 3.5), "裏返り": ("面", 40.), "痩せ": ("mm", 1e9)}
_w = {}


def _open(folder):
    from ..notes import Scene
    s = _w["s"] = Scene(folder); _w["p"] = {}


def _take(job):
    """1つの動きを解いて、頼まれた検査を全部流す（並列で動く側）"""
    from . import probes, takes
    motion, checks = job; s = _w["s"]; t0 = time.time(); T = takes.solve(s.base, s.scale, motion, bool({"布", "髪", "付け根"} & set(checks))); out = []
    for c in checks:
        p = _w["p"].get(c) or _w["p"].setdefault(c, probes.PROBES[c](s.base, s.folder)); out += p.run(T)
    f = sorted({x.frame for x in out if x.state != OK}); return motion, [x.dict() for x in out], {(motion, k): (T.D[:, k].astype(np.float32), T.P[:, k].astype(np.float32)) for k in f}, round(time.time() - t0, 1)


def _show(job):
    """1つの動きの確認図（と動画）。全身を、シェーダー付き・グレースケール・ワイヤーフレームで。手・足・肩を見る姿勢は、寄りも足す"""
    from . import limits, look, takes
    stage, motion, out, movie, audit = job; s = _w["s"]; T = takes.solve(s.base, s.scale, motion, stage != "体"); f = takes.deepest(T); p = Path(out) / f"{stage}_{motion}.png"; look.sheet(s, stage, motion, [(f, T.D[:, f], T.P[:, f])], p, **({"views": ((0, 3), (35, 3), (90, 3), (180, 3))} if audit else {}))
    e = limits.entry(motion); w = e and e.get("寄り"); w and look.near(s, w, T.D[:, f], T.P[:, f], p.with_name(f"{p.stem}_寄り.png"), motion)
    return motion, str(p), look.film(s, stage, motion, T.D, T.P, p.with_suffix(".mp4")) if movie else None


def bends(folder, workers, stage):
    """曲げた49の姿勢の、食い込み・伸び・裏返り・痩せ（halo bends と同じ計算）。体の段では、肌と下ばきだけを見る"""
    import copy
    from .probes import BODY, limb, under
    from ..bends import cause, find
    from ..notes import Scene
    from .probes import Find
    s = Scene(folder); b = copy.copy(s.base); b.parts = {n: p for n, p in s.base.parts.items() if stage == "服" or BODY.match(n)}; look = find.Look(b); out = []; name = "曲げ" if stage == "体" else "服の曲げ"
    for e in look.scan(None, workers):
        if stage == "服" and BODY.match(e["part"]) and (not e["other"] or BODY.match(e["other"])): continue      # 体だけの件は、体の段で見た
        e = cause.why(look, e); q = cause_plain(e); unit, bad = BEND.get(q["kind"], ("", 1e9)); v = q["depth"] if q["kind"] == "伸び" else q["faces"] if q["kind"] == "裏返り" else q["size"]; at = np.asarray(q["at"], float).ravel()[:3]; say = cause.words(e); spot = limb(b, at); low = stage == "体" and BODY.match(q["part"]) and under(b, q["part"], at)
        if spot: say = say.replace(f"　{e['place']}（{e['side']}）　", f"　{spot}　")
        if low: say += "　（着ている物に隠れる所）"
        out.append(Find(name, q["kind"], q["pose"], 0, q["part"], round(float(v), 1), unit, BAD if v >= bad and not low else WARN, say, other=q["other"] or "", at=[q["at"]], cause=str(q["cause"])).dict())
    if not out: out.append(Find(name, "食い込み", "49の姿勢", 0, "体", 0., "", OK, "曲げた姿の崩れは見つからない").dict())
    return out


def cause_plain(e):
    from ..bends.cmd import plain
    return plain(e)


def flesh(folder, out):
    """胸・お尻・太ももの揺れと、上の服の伸び（halo physics sway と同じ計算）。走りの2歩ぶん"""
    from argparse import Namespace
    from ..physics import show
    from .probes import Find
    r = show.sway(Namespace(project=str(folder), motion="run", seconds=1.2, yaw=35., size=720, strong=False, chest_ml=None, top=None, out=str(out))); L = []
    for n, v in r["揺れの最大mm"].items(): L.append(Find("肌の揺れ", "揺れの大きさ", "走る", 0, n, v, "mm", OK if v <= 15 else WARN if v <= 30 else BAD, f"走ると、{n}が最大 {v:.0f}mm 揺れる", cause="gain か max_mm が大きい").dict())
    for n, v in (r.get("服の伸び") or {}).items():
        v = float(v)
        if v > 1.6: L.append(Find("服の裂け", "服の裂け", "走る", 0, n, round(v, 2), "倍", WARN if v <= 2.2 else BAD, f"走る揺れで、{n}が {v:.1f}倍に伸びる", cause="肌の揺れを、服が細かく写しすぎている").dict())
    return L


def fresh(folder):
    """保存した人物が、今の設定で組んだ物か"""
    from .. import notes as N
    p = N.snapshot_path(folder)
    if not p.is_file(): return False
    q = pickle.loads(p.read_bytes()); own = lambda L: {k: v for k, v in L.items() if k != "rehearse.json"}      # 検査の記録は、人物の形に関わらない
    return own(q["stamps"]) == own(N.stamps(folder))


def accepted(folder):
    """Lida が見て認めた物。作品の rehearse.json に {"認めた": [{"key", "value", "why"}]}"""
    p = Path(folder) / "rehearse.json"; return {q["key"]: q for q in json.loads(p.read_text("utf8")).get("認めた", [])} if p.is_file() else {}


def key(q): return "|".join((q["check"], q["what"], q["motion"], q["part"], q["other"]))


def compare(now, before):
    """前の回との違い。悪くなった・良くなった・新しい・消えた"""
    a = {key(q): q for q in now}; b = {key(q): q for q in before}; out = {"新しい": [], "悪くなった": [], "良くなった": [], "消えた": []}
    for k, q in a.items():
        p = b.get(k)
        if p is None: q["前"] = None; RANK[q["state"]] < 2 and out["新しい"].append(k); continue
        q["前"] = p["value"]; d = q["value"] - p["value"]
        if abs(d) > max(.1 * abs(p["value"]), .05) and min(RANK[q["state"]], RANK[p["state"]]) < 2: out["悪くなった" if d > 0 else "良くなった"].append(k)
    out["消えた"] = [k for k, p in b.items() if k not in a and RANK[p["state"]] < 2]; return out


def tell(x): print(x, flush=True)


def gate(folder, stage):
    """どの段を見るか。体の動きに「OK」が出るまで、服へ進まない"""
    ok, diff = link.body_ok(folder); stage = stage or ("服" if ok == "OK" else "体")
    if stage == "服" and ok != "OK": raise SystemExit("服の動きは、体の動きの「OK」の後で確かめます。先に体の動きを見てください（--stage 体）" + (f"\nOKの後で、体の設定が変わっています：{'・'.join(diff)}" if diff else ""))
    return stage


def plan(todo, motions, probes, audit=False):
    """流す動きと、動きごとの検査。動きを名指ししたときは、ふだんの組に無い動きでも、頼まれた検査を全部流す（黙って飛ばして「合格」に見せない）"""
    names = list(dict.fromkeys(motions)) if motions else link.motions(todo)
    def applies(check, name):
        if motions and not audit:
            return True
        if audit and name in link.LIMITS and check in ("布", "付け根", "髪"):
            return True
        return name in link.MOTIONS.get(check, ())
    return names, [(m, [c for c in todo if c in probes and applies(c, m)]) for m in names]


def person(project, checks=None, motions=None, every=False, workers=0, build=False, sheet=None, say=tell, home=None, save=True, stage=None, movie=False, audit=False):
    """作品を確かめる。段（体 → 服）は、体の「OK」があるかで自動で決まる。checks も every も無ければ、前の回から変わったファイルに関わる検査だけを流す"""
    from .. import notes as N
    from . import frame, probes
    folder = N.folder_of(project); t0 = time.time(); stage = gate(folder, stage) if save else stage or "体"; ALL = link.STAGES[stage]; home = Path(home or HOME / folder.name) / stage; say(f"{stage}の動きを確かめます"); home.mkdir(parents=True, exist_ok=True); last = home / "last.json"; before = json.loads(last.read_text("utf8")) if last.is_file() else None; now = link.stamps(folder); code = link.code(ROOT)
    if not fresh(folder):
        if not build: raise SystemExit("設定が変わったのに、人物を組み直していません。--build を付けると、組み直してから確かめます（約3分）")
        say("人物を組み直しています"); N.build(folder)
    pending, diff = set(ALL), []
    if before:
        changed, diff = link.needed(now, before["stamps"])
        updated, calc = link.needed_code(code, before.get("計算"))
        diff += [f"計算の側（{k}）" for k in calc]
        pending = set(changed + updated + before.get("残り", [])) & set(ALL)
    if checks: todo, diff = [c for c in ALL if c in checks], []
    elif every or before is None: todo, diff = list(ALL), []
    else: todo = [c for c in ALL if c in pending]
    if audit and not motions:
        motions_for_plan = list(dict.fromkeys([*link.motions(ALL), *link.LIMITS]))
    else:
        motions_for_plan = motions
    if not todo: say("前の回から変わった設定も計算もありません。全部を確かめ直すときは --all"); return before
    if diff: say(f"変わった設定：{'・'.join(diff)} → 確かめる物：{'・'.join(todo)}")
    M, jobs = plan(todo, motions_for_plan, probes.PROBES, audit); jobs = [j for j in jobs if j[1]]; n = workers or min(5, max(1, (os.cpu_count() or 4) // 5), max(len(jobs), 1)); found, frames, times = [], {}, {}
    old = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
    try:
        for k in old: os.environ.setdefault(k, "3")
        if jobs:
            with ProcessPoolExecutor(n, initializer=_open, initargs=(str(folder),)) as ex:
                R = [ex.submit(_take, j) for j in jobs]
                for r in R: m, L, F, t = r.result(); found += L; frames.update(F); times[m] = t; say(f"　{m}　{t:.0f}秒　" + ("・".join(q["what"] for q in L if q["state"] != OK) or "合格"))
    finally:
        for k, v in old.items(): os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    s = N.Scene(folder)
    if "構造" in todo: found += [q.dict() for q in frame.person(s.base, s.scale)]
    if {"曲げ", "服の曲げ"} & set(todo) and not motions: say("　曲げた49の姿勢"); found += bends(folder, n, stage)
    if {"肌の揺れ", "服の裂け"} & set(todo) and not motions and (folder / "softbody.json").is_file(): say("　肌の揺れ"); found += [q for q in flesh(folder, home / "肌の揺れ.png") if q["check"] in todo]
    where = link.homes(folder); keep = accepted(folder)
    for q in found:
        x = link.advise(probes.Find(**{k: v for k, v in q.items() if k in probes.Find.__dataclass_fields__}), where); q["fix"] = x.fix; a = keep.get(key(q))
        if a and q["state"] in (WARN, BAD) and q["value"] <= a["value"] * 1.15 + .01: q["state"] = KEPT; q["why"] = a.get("why", "")
    ran = {(q["check"]) for q in found} | set(todo); whole = not motions; old_ = [q for q in (before or {}).get("found", []) if q["check"] not in ran and not (q["check"] == "足もと" and "力" in todo)] if before else []
    if not whole and before: old_ += [q for q in before["found"] if q["check"] in ran and q["motion"] not in M]
    diffs = compare(found, [q for q in (before or {}).get("found", []) if q not in old_]) if before else None; found = sorted(found + old_, key=lambda q: (RANK[q["state"]], -q["value"])); r = dict(作品=folder.name, 段=stage, 時刻=time.strftime("%Y-%m-%d %H:%M"), 確かめた=todo, 動き=M, 残り=[c for c in ALL if c in (pending - set(todo) if whole else pending | set(todo))], stamps=now, 計算=code, found=found, 前との違い=diffs, 秒=round(time.time() - t0, 1), 動きの秒=times)
    if save: write(last, r); old = _frames(home); old.update(frames); write(home / "frames.pkl", old, True)
    if sheet:      # 全身の図が先。寄りの図は、全身で見つけた所の補足
        from . import sheet as S
        out = Path(sheet); out.mkdir(parents=True, exist_ok=True); MM = M if audit else motions or link.motions(ALL); say("　全身の図" + ("と動画" if movie else ""))
        with ProcessPoolExecutor(min(3, len(MM)), initializer=_open, initargs=(str(folder),)) as ex: r["図"] = {m: [p, v] for m, p, v in ex.map(_show, [(stage, m, str(out), movie, audit) for m in MM])}
        r["寄り"] = S.picture(s, found, _frames(home) | frames, out / f"{stage}_寄り.png"); say(f"　図：{out}")
    return r


def _frames(home): p = Path(home) / "frames.pkl"; return pickle.loads(p.read_bytes()) if p.is_file() else {}


def write(p, q, raw=False):
    t = Path(str(p) + f".{os.getpid()}.new"); t.write_bytes(pickle.dumps(q) if raw else json.dumps(q, ensure_ascii=False, indent=1, default=float).encode("utf8")); os.replace(t, p)


def thing(path, kinds=None, push=30.):
    from . import frame
    L, r = frame.prop(path, kinds, push); F = [q.dict() for q in L]
    for q in F: q["fix"] = [dict(file=Path(path).name, how=link.HOW.get(q["what"], "足もとを広げるか、上を軽くする" if q["what"] == "倒れやすさ" else "その高さを太くするか、材質を変える"))] if q["state"] != OK else []
    return dict(物=Path(path).name, found=sorted(F, key=lambda q: RANK[q["state"]]), **r)


def cases(project, texts, checks=None, motions=None, say=tell):
    """本番を変えずに、設定だけを変えた写しを組んで、同じ動きで比べる → {案: 結果}。書き方は halo trial の --case と同じ（名前=ファイル:項目=値,…）"""
    import uuid
    from .. import notes as N, trial as X
    folder = N.folder_of(project); L = [X.parse(a) for a in texts]; stamp = uuid.uuid4().hex[:12]; out = {}; made = []
    try:
        for i, (n, ed) in enumerate(L):
            d = X.WORK / f"rehearse{stamp}_{i}"; made.append(d); X.copy(folder, d); docs = {}
            for f, path, v in ed:
                if not (d / f).resolve().is_relative_to(d.resolve()) or not (d / f).is_file(): raise ValueError(f"{f} が作品にありません")
                X.put(docs.setdefault(f, json.loads((d / f).read_text("utf8"))), path, v)
            for f, q in docs.items(): (d / f).unlink(); (d / f).write_text(json.dumps(q, ensure_ascii=False, indent=1), "utf8")
            say(f"案「{n}」を組んでいます（約3分）"); N.build(d); C = checks or link.needed({f: "x" for f in docs}, {})[0]; stage = "体" if set(C) & set(link.STAGES["体"]) else "服"; out[n] = person(d, C, motions, say=say, home=d / "rehearse", save=False, stage=stage)
    finally:
        for d in made:
            p = N.snapshot_path(d)
            if p.exists(): X.drop(p, p.parent)
            if d.exists(): X.drop(d, X.WORK)
    return out


def table(r, most=40):
    L = [q for q in r["found"] if q["state"] != OK]; n = {k: sum(q["state"] == k for q in r["found"]) for k in (BAD, WARN, KEPT, OK)}; out = [f"要修正 {n[BAD]}・注意 {n[WARN]}・認めた {n[KEPT]}・合格 {n[OK]}"]
    for q in L[:most]:
        w = "" if q.get("前") is None else f"（前の回 {q['前']:g}）"; out.append(f"[{q['state']}] {q['text'][:150]}{w}" + ("".join(f"\n      直す所：{f['file']}　{f['how']}" for f in q["fix"]) if q["state"] in (BAD, WARN) and q["fix"] else "") + (f"\n      認めた理由：{q['why']}" if q.get("why") else ""))
    if len(L) > most: out.append(f"ほか {len(L) - most}件（last.json に全部あります）")
    if r.get("前との違い"): out.append("前の回と比べて：" + "・".join(f"{k} {len(v)}" for k, v in r["前との違い"].items()))
    return "\n".join(out)
