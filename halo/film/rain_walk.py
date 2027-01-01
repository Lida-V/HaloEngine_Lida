"""雨の帰り道。リダの歩行、振り返り、微笑みの10秒を制作する。"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
LIDA = ROOT / "projects/lida"
FPS = 24
COUNT = 240
PICKS = [0, 41, 89, 95, 114, 132, 148, 164, 176, 190, 210, 239]


def scene(size):
    from ..world.places import SKIES
    src = json.loads((LIDA / "project.json").read_text("utf8"))
    items = [dict(type="arch", at=[0,-12], width=4, height=5),
             dict(type="tower", at=[-3,-18], height=15),
             dict(type="tower", at=[2,20], height=12)]
    for side in (-1, 1):
        for i in range(5):
            items.append(dict(type="house", at=[side*5.6, (i-2)*6], turn=-90*side,
                              floors=2+i%2, color=("#c9b8a9","#a6acbf")[i%2],
                              roof="#514761", seed=21+i+side))
            items.append(dict(type="lamp", at=[side*2.32,(i-2)*5+side*1.45],
                              height=2.5, light=.68))
    src["world"] = dict(sky=dict(SKIES["night"], stars=0), items=items,
                        ground=dict(type="stone", color="#687298", size=68, flat=16),
                        wind=dict(speed=3.2, yaw=61, gust=.45),
                        surfaces=dict(ground_material="terrain", rain=.94, puddles=.93, wet=.95, fluid_size=11))
    src["look"].update(preset="real", bloom=.56, aperture=3.2, reflect=1., angle_fix=1.)
    shots = [
        dict(name="歩み", seconds=4, place=[0,3.2],
             motion=dict(type="walk", speed=1.05, stop=True),
             camera=dict(target="body", yaw=177, pitch=8, lens=39, size=.51,
                         x=.44, to=dict(yaw=153, pitch=4, size=.78, x=.53))),
        dict(name="振り返り", seconds=3.5, motion=dict(type="turn", angle=155, seconds=2.35, wait=.2),
             camera=dict(target="bust", yaw=135, pitch=2, lens=57, size=.53,
                         to=dict(yaw=161, pitch=1, size=.86))),
        dict(name="微笑み", seconds=2.5, turn=155, motion=dict(type="idle", sway=.56),
             look_at_camera=True,
             expression=[dict(t=0, smile=0.), dict(t=.48, over=1.18, smile=.94)],
             camera=dict(target="face", yaw=8, pitch=2, lens=72, size=.40, x=.54,
                         to=dict(yaw=2, size=.51, x=.5)))]
    src["movie"] = dict(size=list(size), fps=FPS, shots=shots)
    return src


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def signature(src):
    """古い人物、服、描画コードの絵を混ぜない。"""
    h = hashlib.sha256(json.dumps(src, sort_keys=True).encode())
    h.update(repr((sys.platform, os.getenv("HALO_RENDER"), os.getenv("HALO_DEBUG_SHADER"))).encode())
    for folder in (LIDA, ROOT/"assets/base/lida_face", ROOT/"halo", ROOT/"engine", ROOT/"bin"):
        for path in sorted(folder.rglob("*")):
            if not path.is_file() or "__pycache__" in path.parts or ".git" in path.parts or path == ROOT/"halo/doctor.py":
                continue
            if folder.name in ("halo", "engine") and path.suffix not in (".py",".hlsl",".inl",".cpp",".h"):
                continue
            h.update(path.relative_to(ROOT).as_posix().encode())
            h.update(digest(path).encode())
    return h.hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), "utf8")


def checkpoint(out, report):
    """Windowsで進捗を読み取る間だけ置換できない場合、同じ一時ファイルで再試行する。"""
    tmp = out/"progress.tmp"
    save(tmp, report)
    for attempt in range(7):
        try:
            tmp.replace(out/"render.json")
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32) or attempt == 6:
                raise
            time.sleep(.025 * (2 ** attempt))


def check_motion(stage, p):
    from ..production.scene_sound import contacts
    steps = sorted({e["frame"] for e in contacts(stage, p) if e["kind"] != "support"})
    hips = p.A["hips"]
    walk = float(hips[0,1]-hips[95,1])
    gap = float(np.linalg.norm(hips[95,:2]-hips[96,:2]))
    turn = float(p.A["facing"][179]-p.A["facing"][96])
    smile = np.asarray(p.w["mouthSmileLeft"])
    if (p.F != COUNT or not np.isfinite(hips).all() or not np.isfinite(smile).all()
            or not (walk > 2 and gap < .025 and 125 < turn < 185)
            or not (smile[180] < .1 and smile[-1] > .4)
            or not any(f < 96 for f in steps) or not any(96 < f < 180 for f in steps)):
        raise ValueError(f"動作を要確認 {walk=} {gap=} {turn=} {smile[-1]=} {steps=}")
    return dict(walk_m=walk, gap_m=gap, turn_deg=turn, smile=float(smile[-1]), steps=steps)


def restore(old, media, key, *, skip=()):
    """入力とPNGが一致したコマだけ、新しい連番に複製する。"""
    if old is None:
        return {}
    prev = json.loads((old/"render.json").read_text("utf8"))
    if prev["signature"] != key:
        raise ValueError("素材・演出・実装の版が異なります")
    kept = {}
    for i in range(COUNT):
        if i in skip:
            continue
        src = old/"media"/f"halo_{i:04d}.png"
        if src.is_file() and not src.is_symlink() and digest(src) == prev["png"].get(str(i)):
            dest = media/src.name
            shutil.copyfile(src, dest)
            kept[str(i)] = digest(dest)
            if kept[str(i)] != prev["png"][str(i)]:
                raise RuntimeError("複製中に連番が変更されました")
    return kept


def finish(out, size, report, rain):
    from . import rain_sound
    from .preview_cut import _rust
    from .cut_audio import _write_preview
    media = out/"media"
    audio = rain_sound.write(media/"halo.wav", frames=COUNT, fps=FPS, steps=report["steps"], rain=rain)

    def images():
        for i in range(COUNT):
            path = media/f"halo_{i:04d}.png"
            if digest(path) != report["png"][str(i)]:
                raise ValueError(f"{i}コマ目が変わりました")
            with Image.open(path) as pic:
                if pic.size != size or pic.mode != "RGB":
                    raise ValueError(f"{i}コマ目の大きさか色が違います")
                yield np.array(pic)

    info = _write_preview(out/"preview.mp4", images(), FPS, audio=audio)
    if info["frames"] != COUNT:
        raise ValueError("実際のコマ数が違います")
    (out/"halo_cut.rs").write_text(_rust(*size, FPS, COUNT, True), "utf8")
    save(out/"cut.json", dict(info, path="preview.mp4", fps=FPS, audio=True, fframes=True))


def render(out, draft=False, reuse=None, *, check_cloth=False, retake=None, pad=2,
           fix_turn=False, fit_ankle=False, fit_back=False):
    from .. import spec
    from ..stage import Stage
    from . import shot_frames
    from .review_ranges import ranges
    if draft and reuse is not None:
        raise ValueError("下見は再利用できません")
    if retake is not None and (reuse is None or not retake):
        raise ValueError("再撮影には元の本番フォルダとコマ番号が必要です")
    size = (640,360) if draft else (1280,720)
    src = scene(size)
    data = spec.normalize(src)
    cuts = [int(a) for a, _ in shot_frames(data["movie"]["shots"], FPS)]
    spans = ranges(COUNT, cuts, [] if retake is None else retake, pad=pad)
    redo = {i for span in spans for i in range(span["start"], span["stop"])}
    out = Path(out)
    out.mkdir()
    save(out/"scene.json", src)
    key = signature(src)
    media = out/"media"
    media.mkdir()
    if reuse is not None:
        previous = json.loads((reuse/"render.json").read_text("utf8"))
        if (previous.get("fit_ankle", False) != fit_ankle
                or previous.get("fit_back", False) != fit_back):
            redo.update(range(COUNT))
        if previous.get("fix_turn", False) != fix_turn:
            # 雨の軌跡と地面の履歴にも影響する。踏み替えのカット以降を再計算する。
            redo.update(range(cuts[1], COUNT))
    png = restore(reuse, media, key, skip=redo)
    print("Stage", flush=True)
    stage = Stage(data, LIDA, detail="元")
    from .. import lighting
    lights = dict(version=1, lights=[
        dict(id="sun", type="directional", color="#adcfff", yaw=119, pitch=31, intensity=2.35),
        dict(id="window", type="point", color="#aaceff", position=[-.9,1.6,2.3],
             shadow=False, range=3.2, intensity=1.2)],
        rim=dict(left=dict(color="#96cfff", width=2.8, intensity=.58, depth=.07),
                 top=dict(color="#e2eaff", width=2.4, intensity=.32, depth=.08),
                 skin=dict(gain=.25), metal=dict(gain=.45), cloth=dict(gain=.55)))
    stage.lighting = lighting.validate(lights)
    save(out/"lighting.json", lights)
    print("Plan", flush=True)
    p = stage.plan(data["movie"]["shots"], FPS, size)
    report = check_motion(stage, p)
    if fix_turn:
        from .rain_turn import correct
        result = correct(stage, p, proof=out)
        if check_motion(stage, p) != report:
            raise ValueError("歩行、向き、表情、接地時刻のいずれかが変わりました")
        save(out/"turn.json", result)
        print("両靴の交差", sum(result["before"]), "→", sum(result["after"]), flush=True)
    if fit_ankle:
        from .rain_wings import correct
        ankle = correct(stage,p,proof=out)
        if check_motion(stage,p) != report:
            raise ValueError("足首の羽の補正で動きが変わりました")
        save(out/"ankle.json",dict(ankle,signature=key,fix_turn=fix_turn))
        print("足首の羽と肌",ankle["summary"]["total"]["before"]["total"],"→ 0",flush=True)
    if fit_back:
        from .rain_back import correct
        back = correct(stage,p,proof=out)
        if check_motion(stage,p) != report:
            raise ValueError("背中の羽の補正で動きが変わりました")
        save(out/"back.json",dict(back,signature=key,fix_turn=fix_turn,fit_ankle=fit_ankle))
    report.update(fit_ankle=fit_ankle,fit_back=fit_back)
    print(report, flush=True)
    report.update(signature=key, reused=len(png), png=png, retakes=spans, fix_turn=fix_turn)
    if check_cloth:
        from .rain_check import inspect
        audit = inspect(stage, p, pad=pad)
        save(out/"cloth.json", dict(audit, signature=key, fix_turn=fix_turn,
                                    fit_ankle=fit_ankle, fit_back=fit_back))
        report["cloth"] = dict(file="cloth.json", candidates=audit["candidates"],
                               flagged=audit["flagged"], ranges=audit["ranges"])
        print("衣装の要確認コマ", len(audit["flagged"]), flush=True)
    indices = PICKS if draft else [i for i in range(COUNT) if str(i) not in png]
    save(out/"render.json", report)
    if indices:
        for i, frame in zip(indices, stage.frames(p,indices), strict=True):
            path = media/f"halo_{i:04d}.png"
            Image.fromarray(frame).save(path, compress_level=2)
            png[str(i)] = digest(path)
            if i % FPS == 0:
                print(i, flush=True)
            checkpoint(out, report)
    if signature(src) != key:
        raise RuntimeError("撮影中に入力が変更されました")
    if not draft:
        (out/"title.srt").write_text("1\n00:00:00,375 --> 00:00:02,875\n雨の帰り道\n", "utf8")
        finish(out, size, report, src["world"]["surfaces"]["rain"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path, help="新しい保存先")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--draft", action="store_true", help="12コマの下見")
    group.add_argument("--reuse", type=Path, help="同じ版の撮影から正常なコマを再利用")
    ap.add_argument("--check-cloth", action="store_true", help="全コマの布同士と布・肌の交差を調べる")
    ap.add_argument("--fix-turn", action="store_true", help="振り返りの靴同士の交差を検査して右足の一歩を補正")
    ap.add_argument("--fit-ankle", action="store_true", help="足首の羽と肌の交差を解き、左右のひもとの接触を全コマ再検査")
    ap.add_argument("--fit-back", action="store_true", help="背中の羽の取り付けを肌に追従させ、スカートとの交差を避ける")
    ap.add_argument("--retake", type=int, nargs="+", help="--reuse でも撮り直すコマ番号（0始まり）")
    ap.add_argument("--pad", type=int, default=2, help="同じカット内で前後に足すコマ数")
    render(**vars(ap.parse_args()))


if __name__ == "__main__":
    main()
