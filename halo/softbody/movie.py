"""作品のカットを局所軟体の設定つきで無音試写し、各コマの計測値を保存する。"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path

from .. import spec
from ..film import video
from ..stage import Stage
from .actor import mounted


def shaken(project, home=None):
    """作品の softbody.json → (設定, 断り書き)。無い・切ってある作品は (None, None)。
    home は人物の作品のフォルダ。ほかの作品の人物を借りる作品では、自分の設定が無ければ人物の物を使う"""
    source = next((p for p in (Path(q)/"softbody.json" for q in (project, home) if q) if p.is_file()), None)
    if source is None:
        return None, None
    cfg = json.loads(source.read_text("utf-8-sig"))
    if not isinstance(cfg,dict) or not cfg.get("enabled",False):
        return None, None
    note = None
    chest = (cfg.get("fit") or {}).get("chest")
    if isinstance(chest,dict) and isinstance(chest.get("chest"),dict):
        from .chest import library
        try:
            library()
        except ValueError:
            # 胸専用の計算が無い端末でも動画は作る。黙って替えず、記録に残す。
            cfg["fit"]["chest"] = {k:v for k,v in chest.items() if k == "max_mm"}
            note = "胸専用の計算（NatuPy 0.1.0）が無いので、胸は標準のばねで計算。揺れ方が変わる"
    return cfg, note


@contextmanager
def moving(stage, plan):
    """作品に揺れの設定があれば、揺れを載せた plan を渡す。無ければそのまま"""
    if getattr(plan, "sim_plan", {}).get("effective_mode") == "off":
        yield plan
        return
    cfg, note = shaken(stage.folder, getattr(stage,"actor",None))
    if cfg is None:
        yield plan
        return
    with mounted(stage,plan,cfg,film=True) as (shown,report):
        plan.report["softbody"] = {k:report[k] for k in ("cuts","cloth_stretch") if k in report}
        if note:
            plan.report["softbody"]["note"] = note
        yield shown


def preview(project, out, settings=None, movie=None):
    report = out.with_suffix(".json")
    if out.suffix.lower() != ".mp4" or out.exists() or report.exists():
        raise ValueError("動画と同名のJSONを新規作成できる .mp4 を指定してください")
    data = json.loads((project/"project.json").read_text("utf-8-sig"))
    if movie is not None:
        data["movie"] = json.loads(movie.read_text("utf-8-sig"))
    source = settings or project/"softbody.json"
    cfg = None
    if settings is not None or source.exists():
        cfg = json.loads(source.read_text("utf-8-sig"))
    elif (project/"actor.physics.json").is_file():
        from .settings import load, movie as from_profile
        cfg = from_profile(load(project))
    scene = spec.normalize(data)
    m = scene["movie"]
    if not m["shots"]:
        raise ValueError("試写するカットを指定してください")
    stage = Stage(scene, project)
    plan = stage.plan(m["shots"],m["fps"],m["size"])
    with mounted(stage,plan,cfg,film=True) as (p,measure):
        measure["film_cache"] = dict(plan.sim_plan["film_cache"])
        measure["motion_ok"] = bool(plan.report["ok"])
        measure["fps"] = plan.fps
        text = json.dumps(measure,ensure_ascii=False,allow_nan=False,indent=2)
        info = video.write(out,(stage.draw(p,f) for f in range(plan.F)),plan.fps)
    with report.open("x",encoding="utf8") as file:
        file.write(text)
    return dict(info,enabled=measure["enabled"],report=str(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project",type=Path)
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--settings",type=Path,help="省略時は作品内のsoftbody.json、次にactor.physics.json。両方なければ無効")
    parser.add_argument("--movie",type=Path,help="movieの内容だけを別ファイルから読む")
    try:
        print(json.dumps(preview(**vars(parser.parse_args())),ensure_ascii=False))
    except (OSError,ValueError,KeyError,TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
