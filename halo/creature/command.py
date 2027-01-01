# Copyright (c) 2026 Lida
"""python -m halo creature 定義.json ─ 身体の定義を検査し、姿勢と歩きの力・確認図を出す。"""
import argparse
import json
from pathlib import Path

from . import spec


def options(p):
    p.add_argument("source", nargs="?", help="定義の JSON か見本の名前（省くと見本の一覧）")
    p.add_argument("--pose", action="append", metavar="名前", help="この姿勢だけ調べる")
    p.add_argument("--no-walk", action="store_true", help="歩く周期を計算しない")
    p.add_argument("--motion", action="store_true", help="source に作品を書き、その人物の動きへ骨格と代表的な筋を当てはめて無理を調べる")
    p.add_argument("--mend", action="store_true", help="--motion で見つけた無理を、その前後だけ小さく動かして減らす（元の作品と動きは変えない）")
    p.add_argument("--protect", type=int, action="append", default=[], metavar="コマ", help="--mend で変えないコマ（映像の通し番号）")
    p.add_argument("--save", metavar="名前", help="--mend の結果を素材として保存し、差し替えた project.<名前>.json を作品のフォルダに作る")
    p.add_argument("--muscle-speed", action="store_true", help="--motion で、筋の長さと縮む速さによって出せる力が変わる分も数える（線維の長さが分かる筋だけ）")
    p.add_argument("--glb", action="store_true", help="--out に、歩きと羽ばたきの動きを簡単な体の GLB で書き出す")
    p.add_argument("--mass-kg", type=float, help="--motion の体重（省くと体格から見積もる）")
    p.add_argument("--out", help="結果の JSON と確認図の出力フォルダ（省くと書き出さない）")


def register(add):
    options(add("creature", run, "四足・翼・尾などの身体の定義を検査し、支え・荷重・関節の力・筋腱を推定", False))


def run(a):
    if (a.save or a.protect) and not a.mend:
        raise ValueError("--protect と --save は --mend と一緒に使ってください")
    if a.motion or a.mend:
        return motion(a)
    if not a.source:
        return dict(ok=True, samples={n: spec.read(n)["name"] for n in spec.names()}, folder=str(spec.HERE))
    d = spec.read(a.source)          # 間違いがあればここで止まり、何も書き出さない
    from .model import Model
    from .solve import Walk, forces, pose, report
    m = Model(d)
    want = a.pose or list(d["poses"])
    lost = [n for n in want if n not in d["poses"]]
    if lost:
        raise spec.CreatureError([f"poses: 「{n}」という姿勢はありません。使えるのは {' '.join(d['poses'])}" for n in lost])
    out = Path(a.out) if a.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
        from . import view
    poses, images, files, walk = {}, [], [], None
    for n, name in enumerate(want):
        q, x, Q, miss = pose(m, d["poses"][name])
        poses[name] = r = report(m, q, x, Q, miss)
        if out:
            st = m.fk(q, x, Q)
            path = out/f"pose_{n+1}.png"
            view.stand(m, st, forces(m, st), f"{m.name}　{name}", f"重心から支えの縁まで {edge if isinstance(edge := r['support']['polygon_margin_mm'], str) else round(edge, 1)}mm　"
                       f"{'　'.join(k+' '+format(v['share']*100, '.0f')+'%' for k, v in r['supports'].items() if v['touching'] and not isinstance(v['share'], str))}　制作上の推定値", path)
            images.append(str(path))
    if "gait" in d and not a.no_walk and not a.pose:
        w = Walk(m)
        walk = w.report()
        if out:
            path = out/"walk.png"
            view.walk(w, path)
            images.append(str(path))
            if a.glb:
                from .draw import glb
                files.append(str(glb(m, w.st, out/"walk.glb", 1/w.dt)))
    flight = None
    if "flap" in d and not a.pose:
        from .air import Flight
        v = Flight(m)
        flight = v.report()
        if out:
            path = out/"flap.png"
            view.flap(v, path)
            images.append(str(path))
            if a.glb:
                from .draw import glb
                files.append(str(glb(m, v.st, out/"flap.glb", 1/v.dt, name="flap")))
    parts = [*poses.values()]+([walk] if walk else [])+([flight] if flight else [])
    r = dict(ok=all(v["ok"] for v in parts), executed=True, checked=bool(parts), scope="creature", quality="未確認", name=m.name, basis=d["basis"],
             segments=len(m.names), freedoms=m.nq, poses=poses, walk=walk, flight=flight, images=images, files=files)
    if out:
        path = out/"result.json"
        path.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf8")
        r["file"] = str(path)
    return r


def motion(a):
    from ..cli import load, person
    from ..stage import Stage
    from . import human, view
    if not a.source:
        raise ValueError("--motion には作品のフォルダか project.json を書いてください")
    if a.mass_kg is not None and not 0 < a.mass_kg < 1000:
        raise ValueError("--mass-kg は 0 より大きく 1000 より小さい数にしてください")
    folder, config = load(a.source)
    movie = config["movie"]
    if a.save:
        from .clip import check_name
        check_name(a.save)
    stage = Stage(person(config), folder, plan_only=True)
    plan = stage.plan(movie["shots"], movie["fps"], movie["size"])
    if a.mend:
        return mend(a, folder, stage, plan)
    r, fit, raw = human.analyze(stage, plan, a.mass_kg, a.muscle_speed)
    r = dict(r, executed=True, checked=True, scope="creature-motion", quality="未確認", images=[])
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        view.motion(fit, raw, r, out/"motion.png")
        r["images"] = [str(out/"motion.png")]
        names = [m["id"] for m in fit.m.muscles]
        use = [[[round(float(x), 3) for x in v] for v in c["use"].T] for _, _, _, c in raw]
        (out/"use.json").write_text(json.dumps(dict(fps=r["fps"], muscles=names, first=[v[0] for v in raw], use=use), ensure_ascii=False), "utf8")
        (out/"result.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf8")
        # 全部の数はファイルに置き、画面には無理のある所だけ返す
        r = {k: v for k, v in r.items() if k not in ("shots", "source")}
        r["shots"] = [dict(first=v["first"], count=v["count"], air_frames=v["air_frames"], notices=v["notices"]) for v in json.loads((out/"result.json").read_text("utf8"))["shots"]]
        r["file"] = str(out/"result.json")
    return r


def mend(a, folder, stage, plan):
    from . import mend as tool, view
    bad = [p for p in a.protect if not 0 <= p < plan.F]
    if bad:
        raise ValueError(f"--protect {bad} は映像のコマ 0〜{plan.F-1} の外です")
    res, fit, stuff = tool.run(stage, plan, a.mass_kg, a.protect)
    first = res["first"]
    left = sum(len(v["after"]) for v in res["shots"])
    r = dict(ok=left == 0, executed=True, checked=True, scope="creature-mend", quality="未確認", basis=first["basis"], mass_kg=first["mass_kg"], mass_note=first["mass_note"],
             notices_before=first["notices"], notices_after=left, shots=res["shots"], images=[], saved=None)
    if a.save and any(v.r.changed for v in stuff):
        done, _, _ = tool.save(stage, plan, fit, res, stuff, a.save, a.protect)
        source = Path(a.source)
        source = source/"project.json" if source.is_dir() else source
        spec_ = json.loads(source.read_text("utf8"))
        for old, new in zip(spec_["movie"]["shots"], done["shots"]):
            if old.get("motion") != new.get("motion"):
                old["motion"] = new["motion"]
                for k in ("speed", "motion_start"):
                    old.pop(k, None)
        path = folder/f"project.{a.save}.json"
        path.write_text(json.dumps(spec_, ensure_ascii=False, indent=1), "utf8")
        r["saved"] = dict(motions=done["motions"], project=str(path), reload=done["reload"])
        r["ok"] = not done["reload"]["notices"] and left == 0
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        for v in stuff:
            path = out/f"mend_{v.index+1}.png"
            view.mend(fit, v, plan.fps, path)
            r["images"].append(str(path))
        (out/"mend.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf8")
        r["file"] = str(out/"mend.json")
    return r


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m halo.creature")
    options(p)
    try:
        r = run(p.parse_args(argv))
    except (ValueError, OSError) as e:
        r = dict(ok=False, executed=False, error=str(e))
    print(json.dumps(r, ensure_ascii=False, indent=1))
    return 0 if r["ok"] else 1
