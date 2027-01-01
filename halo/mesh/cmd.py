# Copyright (c) 2026 Lida
"""命令 python -m halo mesh"""
import time
from ..core.told import lines, told


WHY = {"枝分かれ": "布の閉じ目などで面が接している。形を作る側で離す", "穴": "ふさぐと別の不具合が出る", "貼り違い": "正しい面と同じ点を使っているので動かせない。形を作る側で点を分ける", "向き": "陰影のためにわざと借りた向きの物を含むので、直さない。図で確かめる",
       "交差": "1 mm（見えない所は 1.6 mm）の動きではほどけない。帯の2枚の面が全長で交わる、指どうしが重なる、など。形を作る側で直す"}


def register(p):
    p.add_argument("--undo", action="store_true", help="この種類の直前の修正または全消去を取り消す")
    p.add_argument("project"); p.add_argument("--mend", action="store_true", help="直す案を試し、良くなった案だけを mesh.json に書く"); p.add_argument("--dry", action="store_true", help="--mend の結果を書かずに、一覧だけ見る"); p.add_argument("--part", nargs="+", metavar="部品", help="この部品だけ")
    p.add_argument("--quick", action="store_true", help="曲げた姿勢での確認を省く（形を決めている途中用）"); p.add_argument("--sheet", metavar="図.png", help="不具合の寄り（--mend では、直した所の前と後）を描く"); p.add_argument("--reset", action="store_true", help="mesh.json の直しを消す")
    p.add_argument("--workers", type=int, default=10); p.add_argument("--minutes", type=float, default=None, help="1部品をこの分数で止める（省くと最後まで試す。止めると、PCの速さで直る数が変わる）")


def words(t): return "　".join(f"{k} {a}（見える {s}）" for k, (a, s) in t.items() if a) or "不具合なし"


def command(a):
    from ..repair.run import single
    job = single(a, "mesh")
    if job is None:
        return None
    from .. import person as figure
    from . import find, repair, sheet
    T = time.time(); b = figure.unlit(figure.build(job.character, job.folder)[0]); say = lambda x: print(x, flush=True)
    if a.part and (bad := set(a.part) - set(b.parts)): raise SystemExit(f"無い部品：{'・'.join(sorted(bad))}")
    plain = lambda E: [dict(kind=e["kind"], part=e["part"], count=e["count"], seen=e["seen"], at=e["x"][:8].round(4).tolist()) for e in E]
    if not a.mend:
        look = find.Look(b.parts); E = look.events(a.part); [say(f"{e['part']}　{e['kind']} {e['count']}（見える {e['seen']}）") for e in E]; r = dict(total=find.total(E), events=plain(E)); say(words(r["total"])); a.sheet and say(sheet.pictures(a.sheet, E, look))
    else:
        q = repair.repair(b, a.part, a.workers, a.minutes, not a.quick, say); r = dict(before=q["before"], after=q["after"], dropped=q["lost"], late=q["late"], left=plain(q["left"]))
        r.update(told([f"{e['part']}　{e['kind']} {e['count']}（見える {e['seen']}）　{WHY.get(e['kind'], '')}" for e in q["left"]], rest=q["late"]))
        [say(f"外した直し：{x}") for x in q["lost"]]; say(f"前　{words(q['before'])}"); say(f"後　{words(q['after'])}（{q['seconds']}秒）")
        if a.sheet: say(sheet.pictures(a.sheet, [e for e in q["events"] if e["part"] in q["parts"] and e["kind"] not in ("骨", "向き")], *q["looks"]))
    r = told() | r; r["seconds"] = round(time.time() - T, 1); r["not_tested"] += [*(["指定していない部品"] if a.part else ()), *(["直した部品を曲げた姿勢"] if a.mend and a.quick else ())]
    for x in lines(r): say(x)
    job.finish(r, q["ops"] if a.mend and not a.dry else ())
    return dict(checked=True, scope="mesh", **{k: r[k] for k in told()}, file=str(job.report))
