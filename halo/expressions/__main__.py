# Copyright (c) 2026 Lida
"""python -m halo.expressions：表情の崩れの一覧・直し・取り消し"""
import argparse
import json
import sys
import time

from ..core.told import lines, told



def register(p):
    p.add_argument("--undo", action="store_true", help="この種類の直前の修正または全消去を取り消す")
    p.add_argument("project"); p.add_argument("--mend", action="store_true", help="直す案を試し、良くなった案だけを expressions.json に書く"); p.add_argument("--dry", action="store_true", help="--mend の結果を書かずに、一覧と図だけ見る")
    p.add_argument("--part", nargs="+", metavar="部品", help="この部品が関わる崩れだけ"); p.add_argument("--mood", nargs="+", metavar="表情", help="この表情の崩れだけ（笑顔・まばたき・右を見る・eyeBlinkLeft など）。直しを採るかどうかは、全部の表情で確かめる")
    p.add_argument("--sheet", metavar="図.png", help="崩れた所の寄り（--mend では、直した所の前と後）を描く"); p.add_argument("--reset", action="store_true", help="expressions.json の直しを消す"); p.add_argument("--workers", type=int, default=10); p.add_argument("--minutes", type=float, default=None, help="この分数で止める（省くと最後まで試す。止めると、PCの速さで直る数が変わる）")


def plain(e):
    k = e["worst"]; return dict(kind=e["kind"], part=e["part"], other=e["other"], place=e["place"], side=e["side"], mood=k["pose"], most=round(e["most"], 2), moods=len(e["by"]), depth_mm=round(k["depth"], 2), at=[round(float(v), 4) for v in k["x"].mean(0)])


def words(e):
    """人が読む1行"""
    from .find import UNIT
    what = f"{e['part']} × {e['other']}" if e["other"] and e["other"] != e["part"] else e["part"]; deep = "" if e["kind"] in ("突き抜け", "閉じ残り", "裏返り", "はみ出し") else f"・{e['worst']['depth']:.1f}倍" if e["kind"] == "伸び" else f"・深さ {e['worst']['depth']:.2f} mm"
    return f"{e['kind']}　{what}　{e['place']}（{e['side']}）　{e['worst']['pose']}（{e['most']:.1f} {UNIT[e['kind']]}{deep}）　ほか{len(e['by']) - 1}の表情"


def command(a):
    from ..repair.run import single
    job = single(a, "expressions")
    if job is None:
        return None
    from .. import person as figure
    from . import find, repair
    b = figure.unlit(figure.build(job.character, job.folder)[0]); t = time.time(); known = dict.fromkeys(p.group for p in find.moods(b))
    if a.mood and (bad := set(a.mood) - set(known)): raise SystemExit(f"知らない表情：{'・'.join(sorted(bad))}。使えるのは {'・'.join(known)}")
    if a.part and (bad := set(a.part) - set(b.parts)): raise SystemExit(f"無い部品：{'・'.join(sorted(bad))}")
    if not a.mend:
        look = find.Look(b); E = [e for e in look.scan(a.mood, a.workers) if not a.part or {e["part"], e["other"]} & set(a.part)]; [print(words(e)) for e in E]
        if a.sheet and E: from . import sheet; print(sheet.pictures(a.sheet, look, E))
        r = dict(moods=len(look.last), events=[plain(e) for e in E], seconds=round(time.time() - t, 1)); print(f"{len(look.last)}表情・{len(E)}件（{r['seconds']}秒）")
    else:
        q = repair.repair(b, a.workers, a.minutes, a.part, a.mood, say=lambda x: print(x, flush=True)); r = dict(moods=q["poses"], before=q["sum_before"], after=q["sum_after"], taken=[dict(target=x["key"], how=x["name"], cut=x["cut"]) for x in q["taken"]], left=[dict(target=x["key"], most=x["most"], mood=x["pose"], why=x["why"]) for x in q["left"]], events=[plain(e) for e in q["after"]], ops=q["ops"], seconds=q["seconds"])
        r.update(told([f"{repair.words(x['key'])}　{x['why']}" for x in q["left"]], rest=q["rest"]))
        print("　".join(f"{k} {q['sum_before'][k]} → {q['sum_after'][k]} {find.UNIT[k]}" for k in q["sum_before"]), f"（{q['seconds']}秒）")
        if a.sheet and q["taken"]:
            import copy
            from . import mend, sheet
            c = copy.copy(b); c.parts = {n: copy.copy(p) for n, p in b.parts.items()}; mend.apply(c, q["ops"]); look = find.Look(b); look.last = look.poses(); names = {repair.name((k, p, o, z)) for x in q["taken"] for k, p, o, z in [x["key"]]}; print(sheet.pictures(a.sheet, look, [e for e in q["before"] if repair.name((e["kind"], e["part"], e["other"], e["place"])) in names and e["side"] != "右"], after=c))
    r = told() | r; r["not_tested"] += [*(["指定した部品が関わらない崩れ"] if a.part else ()), *(["指定した表情以外の崩れ"] if a.mood else ())]
    for x in lines(r): print(x)
    job.finish(r, q["ops"] if a.mend and not a.dry else ())
    return dict(checked=True, scope="expressions", moods=r["moods"], events=len(r["events"]), **{k: r[k] for k in told()}, file=str(job.report))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    p = argparse.ArgumentParser(prog="python -m halo.expressions", description="表情を動かしたときの崩れを見つけ、直す案を試す")
    register(p)
    try:
        r = command(p.parse_args())
    except (ValueError, OSError) as error:
        p.error(str(error))
    if r: print(json.dumps(r, ensure_ascii=False))
