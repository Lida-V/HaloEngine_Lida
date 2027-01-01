"""同じ動作のリダを2列で試写し、段4と前・段3の交差候補を記録する。"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw
import numpy as np

from . import dress_motion as dm
from ..shade import dress_fit, hem_fit

ACTIONS = {"walk": "歩行", "run": "走行", "dance": "ダンス"}


def design(action, *, compact=False):
    from .. import spec

    if action not in ACTIONS:
        raise ValueError("歩行、走行、ダンスから選んでください")
    data = dm.design()
    shot = data["movie"]["shots"][0]
    if action == "run":
        shot.update(seconds=2, motion=dict(type="run", speed=2.8))
    elif action == "dance":
        shot.update(
            seconds=4,
            motion=dict(
                type="dance",
                beats=dict(bpm=120, count=8),
                steps=["R side", "L close", "R side", "L tap", "L side", "R close", "L side", "R tap"],
                poses={"4": "open", "8": "cheer"},
            ),
        )
    if compact and action in ("walk", "run"):
        # リダの靴で調整した一周期の移動距離。速度は維持して歩数を増やす。
        stride, lean = (0.9991, 4.0) if action == "walk" else (1.2856, 6.0)
        shot["motion"].update(stride=stride, pelvis=dict(lean_deg=lean, chest_follow=1.0, head_follow=0.1))
    if action != "walk":
        shot["camera"].update(size=0.61, to=dict(yaw=55, pitch=4, size=0.61))
    return spec.normalize(data)


def compare(stage, plan, original, *, relax=False, balance=False):
    if balance:
        from ..shade.cloth_balance import fit
        from ..shade.strain_report import summarize

        # 前の採用結果を同じ姿勢とカメラで求める。旧版の採否を決め打ちしない。
        _, initial, previous = compare(stage, plan, original, relax=True)
        before = previous["after"]
        proposed = fit(initial, dm.Frames(stage, plan))
        chosen, record = select(stage, plan, original, initial, proposed, previous["fit"], True, before)
        record["balance"] = True
        record["previous_selected"] = previous["selected"]
        record["strain"] = {
            side: summarize(
                {
                    key: [row["stretch"] for row in samples]
                    for key, samples in record[side]["samples"].items()
                }
            )
            for side in ("before", "after")
        }
        return initial, chosen, record

    frames = dm.Frames(stage, plan)
    initial, report = dress_fit.prepare(frames)
    proposed = hem_fit.trial(original, initial)
    if relax:
        from ..shade.cloth_relax import refine

        # 前回の試着案を基準に、静止形を固定して重みだけを調整する。
        initial = proposed
        proposed = refine(initial, frames)

    chosen, record = select(stage, plan, original, initial, proposed, report, relax)
    return initial, chosen, record


def select(stage, plan, original, initial, proposed, report, relax, before=None):
    def measure(changes):
        stage.base.parts.update(changes)
        return hem_fit.assess(dm.Frames(stage, plan), original)

    if before is None:
        before = measure(initial)
    trial = measure(proposed)
    selected = hem_fit.decisions(before, trial, relax=relax)
    # 片方だけ採用すると遮蔽が変わる可能性があるので、最終状態も照合。
    chosen = dict(initial)
    for k, pair in hem_fit.PAIRS.items():
        if selected[k]:
            chosen.update({name: proposed[name] for name in pair})
    if all(selected.values()):
        after = trial
    elif not any(selected.values()):
        after = before
    else:
        after = measure(chosen)
        if any(
            after[k]["visible"] > before[k]["visible"]
            or (selected[k] and not hem_fit.decisions(before, after, relax=relax)[k])
            for k in selected
        ):
            chosen, after, selected = initial, before, dict.fromkeys(selected, 0)
    stage.base.parts.update(chosen)
    report["parts"] = {n: dress_fit.change_report(original[n], q, stage.scale) for n, q in chosen.items()}
    record = dict(frames=plan.F, fit=report, before=before, after=after, selected=selected)
    if relax:
        record["relax"] = True
    return chosen, record


def render(stage, plan, folder, action, initial, chosen):
    from .video import font, write

    label = font(22)
    w, h = dm.SIZE
    with TemporaryDirectory(dir=folder) as temp:

        def draw(parts):
            stage.base.parts.update(parts)
            dm.refresh(stage)
            yield from stage.frames(plan, range(plan.F))

        for i, a in enumerate(draw(initial)):
            Image.fromarray(a).save(Path(temp) / f"{i}.png", compress_level=1)

        def panels():
            for i, b in enumerate(draw(chosen)):
                panel = Image.new("RGB", (w * 2, h + 64), "#111a28")
                with Image.open(Path(temp) / f"{i}.png") as im:
                    panel.paste(im, (0, 0))
                panel.paste(Image.fromarray(b), (w, 0))
                d = ImageDraw.Draw(panel)
                for j, text in enumerate(["追加補正前", "追加補正後"]):
                    d.text(
                        ((j + 0.5) * w, h + 30),
                        f"{ACTIONS[action]}    {text}   /   {i:02}",
                        anchor="mm",
                        font=label,
                        fill=("#ffd59c", "#89f3dd")[j],
                    )
                if i in (0, plan.F // 3, plan.F // 2, plan.F - 1):
                    panel.save(folder / f"frame-{i:02}.png")
                yield np.asarray(panel)

        write(folder / "comparison.mp4", panels(), 24, crf=16)


def run(dest, actions, *, relax=False, compact=False, balance=False):
    from ..stage import Stage

    dest.mkdir()
    stage = Stage(dm.design(), dm.LIDA, detail="元")
    records = {}
    original = dict(stage.base.parts)
    for action in actions:
        print(action, "姿勢", flush=True)
        folder = dest / action
        folder.mkdir()
        stage.base.parts.update(original)
        data = design(action, compact=compact)
        plan = stage.plan(data["movie"]["shots"], dm.FPS, dm.SIZE)
        initial, chosen, record = compare(stage, plan, original, relax=relax, balance=balance)
        if compact and action in ("walk", "run"):
            record["motion"] = data["movie"]["shots"][0]["motion"]
        records[action] = record
        frames = dm.Frames(stage, plan)
        record["margins"] = dm.margins(frames)
        dm.save(folder / "report.json", record)
        print(action, record["selected"], "GLB", flush=True)
        dm.write_glb(frames, folder / "fitted.glb")
        if "motion" in record:
            from .stride_check import measure

            record["stride"] = measure(folder / "fitted.glb")
            dm.save(folder / "report.json", record)
        print(action, "撮影", flush=True)
        render(stage, plan, folder, action, initial, chosen)
    dm.save(dest / "results.json", records)
    if set(records) == set(ACTIONS):
        from .step_review import make_sheet

        make_sheet(records).save(dest / "summary.png")
    print("完了", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--motion", choices=list(ACTIONS))
    parser.add_argument(
        "--relax", action="store_true", help="前回の試着案から全コマの伸びと裾の交差を抑える"
    )
    parser.add_argument(
        "--compact", action="store_true", help="リダの歩行と走行の歩幅を短くし上体を前へ送る"
    )
    parser.add_argument("--balance", action="store_true", help="--relax の採用後に第4段の表裏と身頃を調整")
    args = parser.parse_args()
    run(
        args.dest,
        [args.motion] if args.motion else list(ACTIONS),
        relax=args.relax,
        compact=args.compact,
        balance=args.balance,
    )
