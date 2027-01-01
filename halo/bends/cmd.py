# Copyright (c) 2026 Lida
"""halo bends：曲げ崩れの一覧・直し・取り消し"""
import time
from ..core.told import lines, told



def register(p):
    p.add_argument("--undo", action="store_true", help="この種類の直前の修正または全消去を取り消す")
    p.add_argument("project"); p.add_argument("--mend", action="store_true", help="直す案を試し、良くなった案だけを bends.json に書く"); p.add_argument("--dry", action="store_true", help="--mend の結果を書かずに、一覧だけ見る")
    p.add_argument("--part", nargs="+", metavar="部品", help="この部品が関わる崩れだけ"); p.add_argument("--motion", nargs="+", metavar="動き", help="この動きの崩れだけ（肘を曲げる・しゃがむ など）。直しを採るかどうかは、全部の姿勢で確かめる")
    p.add_argument("--no-skin", action="store_true", help="体の肌は直さない（服と飾りだけ）"); p.add_argument("--sheet", metavar="図.png", help="崩れた所の寄り（--mend では、直した所の前と後）を描く"); p.add_argument("--reset", action="store_true", help="bends.json の直しを消す"); p.add_argument("--workers", type=int, default=10); p.add_argument("--minutes", type=float, default=None, help="この分数で止める（省くと最後まで試す。止めると、PCの速さで直る数が変わる）")


def plain(e):
    k = e["worst"]; return dict(kind=e["kind"], part=e["part"], other=e["other"], place=e["place"], motion=e["motion"], side=e["side"], pose=k["pose"], size=round(e["size"], 1), depth=round(k["depth"], 2), faces=e["total"], cause=e["cause"], why=e["why"], at=[round(float(v), 4) for v in k["x"].mean(0)])


def command(a):
    from ..repair.run import single
    job = single(a, "bends")
    if job is None:
        return None
    from .. import person as figure
    from . import cause, find, repair
    b = figure.unlit(figure.build(job.character, job.folder)[0]); t = time.time()
    known = {p.group for p in find.Q.standard(b.rig)}
    if a.motion and (bad := set(a.motion) - known): raise SystemExit(f"知らない動き：{'・'.join(sorted(bad))}。使えるのは {'・'.join(sorted(known))}")
    if a.part and (bad := set(a.part) - set(b.parts)): raise SystemExit(f"無い部品：{'・'.join(sorted(bad))}")
    if not a.mend:
        look = find.Look(b); E = [cause.why(look, e) for e in look.scan(a.motion, a.workers)]; E = [e for e in E if not a.part or {e["part"], e["other"]} & set(a.part)]
        for e in E: print(cause.words(e))
        if a.sheet and E: from . import sheet; print(sheet.events(a.sheet, look, E))
        r = dict(poses=len(look.last), events=[plain(e) for e in E], seconds=round(time.time() - t, 1)); print(f"{len(look.last)}姿勢・{len(E)}件（{r['seconds']}秒）")
    else:
        q = repair.repair(b, a.motion, a.workers, a.minutes, not a.no_skin, a.part, say=lambda x: print(x, flush=True)); r = dict(poses=q["poses"], before=q["sum_before"], after=q["sum_after"], taken=[dict(target=x["key"], cause=x["cause"], how=x["name"], cut=x["cut"]) for x in q["taken"]], left=[dict(target=x["key"], cause=x["cause"], size=x["size"], why=x["why"]) for x in q["left"]], events=[plain(e) for e in q["after"]], ops=q["ops"], seconds=q["seconds"])
        name = lambda k: f"{' × '.join(n for n in k[1:3] if n)}（{k[3]}の{k[0]}）"
        r.update(told([f"{name(x['key'])}{x['why']}" for x in q["left"]], rest=[name(k) for k in q["rest"]]))
        print("　".join(f"{k} {q['sum_before'][k]} → {q['sum_after'][k]}{'面' if k == '裏返り' else ' mm'}" for k in q["sum_before"]), f"（{q['seconds']}秒）")
        if a.sheet and q["taken"]: from . import sheet; look = find.Look(b); look.last = look.poses(also=a.motion); print(sheet.fixes(a.sheet, look, look.with_parts(q["parts"]), q["taken"], q["before"]))
    r = told() | r; r["not_tested"] += [*(["指定した部品が関わらない崩れ"] if a.part else ()), *(["指定した動き以外の崩れ"] if a.motion else ()), *(["体の肌の直し"] if a.mend and a.no_skin else ()), "止まった姿勢の間の動き", "揺れる髪と布"]
    for x in lines(r): print(x)
    job.finish(r, q["ops"] if a.mend and not a.dry else ())
    return dict(checked=True, scope="bends", poses=r["poses"], events=len(r["events"]), **{k: r[k] for k in told()}, file=str(job.report))
