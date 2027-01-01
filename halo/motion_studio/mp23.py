# Copyright (c) 2026 Lida
"""MP23: 複数体型の比較試験（3公式条件 × 4体型）。

CLI:
  python -m halo.motion_studio.mp23 [--out work/MP23] [--views]

設計方針:
  - 既存の `session.py`・`__init__.py`・参照元 `work/MP21/standard`・
    `work/MotionStudio/20261227_121628_*`・`projects/*` は読取専用とし一切変更しない。
  - D40 規約準拠: 破棄済み旧試験キャラの確認図は一切生成しない。
    確認図（`--views`）は `elyse_body63` のみで出力し、
    「エリースで動作を確認。品質は未確認」を明記する。
  - `std_body` / `std_body_small` / `std_body_tall` は数値・互換検査・
    非対応箇所の `not_measured` 分類に使用する。
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np

from .. import film
from ..core.geom import ROOT
from ..drawn import Stage
from . import design, results, session

DEFAULT_BODIES = ("elyse_body63", "std_body", "std_body_small", "std_body_tall")
ELYSE_NOTE = "エリースで動作を確認。品質は未確認"

OFFICIAL_CASES = (
    {
        "id": "standard_5s",
        "label": "日常動作5秒案（pace=standard, 120コマ）",
        "project": ROOT / "work/MP13",
        "plan": ROOT / "work/MP21/standard/plan.json",
        "pace_override": "standard",
        "expected_frames": 120,
        "view_frame": 48,
        "closeup_part": None,
    },
    {
        "id": "source_restore",
        "label": "同設計の原速復元（pace=source, 96コマ）",
        "project": ROOT / "work/MP13",
        "plan": ROOT / "work/MP21/standard/plan.json",
        "pace_override": "source",
        "expected_frames": 96,
        "view_frame": 40,
        "closeup_part": None,
    },
    {
        "id": "repair_top",
        "label": "上衣補正（surface=Body_Top_Kimono）",
        "project": ROOT / "projects/motion_studio",
        "plan": ROOT / "work/MotionStudio/20261227_121628_885090/plan.json",
        "pace_override": None,
        "expected_frames": 58,
        "view_frame": 15,
        "closeup_part": "Body_Top_Kimono",
    },
    {
        "id": "reject_blink",
        "label": "まばたき悪化案棄却（surface=Face.Head52）",
        "project": ROOT / "projects/motion_studio",
        "plan": ROOT / "work/MotionStudio/20261227_121628_885367/plan.json",
        "pace_override": None,
        "expected_frames": 58,
        "view_frame": 15,
        "closeup_part": "Face.Head52",
    },
)

REQUIRED_BONES = (
    "Pelvis", "Spine", "Head",
    "UpperArm.L", "UpperArm.R", "Forearm.L", "Forearm.R", "Hand.L", "Hand.R",
    "UpperLeg.L", "UpperLeg.R", "LowerLeg.L", "LowerLeg.R", "Foot.L", "Foot.R",
)
TASK_REQUIRED_BONES = ("Pelvis", "UpperArm.R", "Forearm.R", "Hand.R", "Foot.L", "Foot.R", "Head")
DIALOGUE_REQUIRED_BONES = ("Pelvis", "Spine", "Head")


def _load_plan(case: dict) -> dict:
    plan = design.read(case["plan"])
    if case.get("pace_override") is not None:
        plan["pace"] = case["pace_override"]
    # 比較本体の再現では動画・図は別段で制御するためオフにする
    plan["video"] = False
    plan["views"] = False
    return plan


def _make_body_project(src_dir: Path, body_name: str, dst_dir: Path) -> Path:
    """元作品を一切変更せず、character.base だけを差し替えた一時作品を作る。"""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        if item.is_file():
            shutil.copy2(item, dst_dir / item.name)
    pj_path = dst_dir / "project.json"
    raw = json.loads(pj_path.read_text(encoding="utf-8-sig"))
    char = dict(raw.get("character") or {})
    char["base"] = body_name
    char.setdefault("hair", {"style": "none"})
    char.setdefault("outfit", {"type": "none"})
    raw["character"] = char
    pj_path.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")
    return dst_dir


def inspect_compatibility(project_path: str | Path, plan: dict) -> dict:
    """対象作品と設計の素体・体格・骨・表情・部品対応を検査する（GPU不要）。"""
    proj_path, raw = design.source(project_path)
    proj_dir = proj_path.parent
    body_name = (raw.get("character") or {}).get("base")
    reasons: list[str] = []

    try:
        _p, config, eff_plan, _authored, pace_info = design.compile_plan(proj_dir, plan)
    except Exception as exc:
        return {
            "compatible": False,
            "status": "not_measured",
            "base": body_name,
            "reasons": [f"設計検証不可: {exc}"],
            "body_info": None,
            "pace": None,
        }

    s = Stage(config, proj_dir, world=False, plan_only=True)
    bones = list(s.rig.names)
    bone_set = set(bones)
    parts = list(s.base.parts.keys())
    part_set = set(parts)
    expr_keys = sorted({k for p in s.base.parts.values() for k in p.keys})
    face_name = s.base.face.name if s.base.face is not None else None

    sway_chains = list(getattr(s.base, "chains", ()) or ())
    task = eff_plan.get("task")
    if task:
        from ..move import retake
        sway_chains = retake.chains(s.base)
    body_info = {
        "base": config["character"]["base"],
        "target_height_m": float(config["character"]["body"]["height"]),
        "base_height_m": float(s.base.height),
        "scale": float(s.scale),
        "bone_count": len(bones),
        "part_count": len(parts),
        "chain_count": len(sway_chains),
        "face_part": face_name,
        "expression_count": len(expr_keys),
        "has_body_top_kimono": "Body_Top_Kimono" in part_set,
        "has_face_head52": "Face.Head52" in part_set,
    }

    missing_bones = [b for b in REQUIRED_BONES if b not in bone_set]
    if missing_bones:
        reasons.append(f"必須骨が不足: {', '.join(missing_bones)}")

    surf = eff_plan.get("surface")
    for key in ("surface","weights"):
        value = eff_plan.get(key)
        for name in (value if isinstance(value,list) else [value]):
            if name and name not in part_set:
                reasons.append(f"{key} 部品 '{name}' が素体 '{body_info['base']}' に存在しません")

    if task:
        mb = [b for b in TASK_REQUIRED_BONES if b not in bone_set]
        if mb:
            reasons.append(f"task 必須骨が不足: {', '.join(mb)}")
        prop_id = str(task.get("道具", ""))
        item_ids = {str(it.get("id", "")) for it in (config.get("world") or {}).get("items", [])}
        prefix = prop_id.split(":", 1)[0]
        if prefix and prefix not in item_ids:
            reasons.append(f"task 道具 '{prop_id}' の定義が world.items にありません")
        if not body_info["chain_count"]:
            reasons.append("task（MP06 運搬再計算）に必要な髪・布の揺れ骨列（retake.chains）がありません")

    dialogue = eff_plan.get("dialogue")
    if dialogue:
        mb = [b for b in DIALOGUE_REQUIRED_BONES if b not in bone_set]
        if mb:
            reasons.append(f"dialogue 必須骨が不足: {', '.join(mb)}")

    shot0 = eff_plan["shots"][0] if eff_plan.get("shots") else {}
    cam = shot0.get("camera") or {}
    return {
        "compatible": len(reasons) == 0,
        "status": "compatible" if not reasons else "not_measured",
        "base": body_info["base"],
        "reasons": reasons,
        "body_info": body_info,
        "camera": cam,
        "fps": int(config["movie"]["fps"]),
        "pace": pace_info,
        "surface": surf,
        "has_task": bool(task),
        "has_dialogue": bool(dialogue),
    }


def _event_keys(events: list[dict]) -> set[tuple]:
    return {
        (str(e.get("part", e.get("bone", ""))), e.get("frame"), str(e.get("kind", "")), e.get("face"))
        for e in events
    }


def _summarize_case(case_id: str, res: dict) -> tuple[str, dict, list[int]]:
    """result.json から (category, summary, problem_frames) を分離抽出する。"""
    metrics = res.get("metrics") or {}
    warnings = list(res.get("warnings") or [])
    audit = res.get("audit") or {}
    surface = res.get("surface")
    dialogue = res.get("dialogue")

    prob_frames: set[int] = set()
    for row in res.get("timeline") or []:
        if row.get("alerts"):
            prob_frames.add(int(row["frame"]))
    for ev in audit.get("after") or []:
        if ev.get("frame") is not None:
            prob_frames.add(int(ev["frame"]))

    summary: dict = {
        "frames": int(res["frames"]),
        "fps": int(res["fps"]),
        "pace": res.get("pace"),
        "metrics": metrics,
        "warning_count": len(warnings),
        "warnings_head": warnings[:6],
    }

    if case_id in ("standard_5s", "source_restore"):
        vis = res.get("visibility") or {}
        targets = vis.get("targets") or []
        vis_unmet = [t["target"] for t in targets if t.get("result") != "合格" or t.get("not_measured")]
        summary["dialogue_ok"] = bool(dialogue.get("ok")) if isinstance(dialogue, dict) else None
        summary["visibility_targets_total"] = len(targets)
        summary["visibility_unmet_count"] = len(vis_unmet)
        summary["visibility_unmet_head"] = vis_unmet[:8]
        # 5秒案・原速復元は設計尺と会話拘束の再現確認が基準
        dlg_bad = isinstance(dialogue, dict) and not dialogue.get("ok", True)
        category = "fault" if dlg_bad else "normal"
    elif case_id == "repair_top":
        before_ev = audit.get("before") or []
        after_ev = audit.get("after") or []
        new_ev = _event_keys(after_ev) - _event_keys(before_ev)
        target_part = (surface or {}).get("part")
        new_other = [e for e in sorted(new_ev, key=str) if e[0] != target_part]
        chosen = None
        for a in (surface or {}).get("attempts") or []:
            if a.get("reason") is None:
                chosen = a
        summary["surface"] = {
            "part": target_part,
            "applied": bool((surface or {}).get("applied")),
            "key": (surface or {}).get("key"),
            "reason": (surface or {}).get("reason"),
            "n_attempts": len((surface or {}).get("attempts") or []),
            "whole_body_before": metrics.get("before"),
            "whole_body_after": metrics.get("after"),
            "target_face_before": chosen.get("before") if chosen else None,
            "target_face_after": chosen.get("after") if chosen else None,
            "cross_before": chosen.get("cross_before") if chosen else None,
            "cross_after": chosen.get("cross_after") if chosen else None,
            "patch_frames": len(chosen.get("frames") or []) if chosen else 0,
            "new_other_part_issues": len(new_other),
        }
        category = "fault" if (metrics.get("after", 0) > 0 or not summary["surface"]["applied"]) else "normal"
    elif case_id == "reject_blink":
        summary["surface"] = {
            "part": (surface or {}).get("part"),
            "applied": bool((surface or {}).get("applied")),
            "reason": (surface or {}).get("reason"),
            "n_attempts": len((surface or {}).get("attempts") or []),
            "whole_body_before": metrics.get("before"),
            "whole_body_after": metrics.get("after"),
            "repaired": metrics.get("repaired"),
        }
        # 悪化案が棄却されて元姿勢が維持された（applied=False）ことも明示的に記録
        summary["rejected_safely"] = (surface is not None and not surface.get("applied"))
        category = "fault" if (metrics.get("after", 0) > 0 or not summary["rejected_safely"]) else "normal"
    else:
        category = "fault" if (metrics.get("after", 0) > 0) else "normal"

    return category, summary, sorted(prob_frames)


def _render_closeup(s, p, f: int, part_name: str, out_path: Path) -> None:
    """問題部位（Body_Top_Kimono / Face.Head52）の寄り図を toon / clay で並べて保存する。"""
    from ..core.render import orbit, perspective, save as save_img
    from ..stage import grid, label, with_look

    s.R.clear()
    for part in s.base.parts.values():
        s.R.add(part, s.rig.i)
    s.R.pose(s.base, p.D, p.P, f, p.root[f], film.frame_of(p.w, f))

    if part_name == "Face.Head52" and "head_center" in s.base.landmarks:
        head_m = s.rig.matrices(p.D, p.P, f, p.root[f])[s.rig.i["Head"]]
        center = head_m[:, :3] @ s.base.landmarks["head_center"] + head_m[:, 3]
        dist = 0.72 * s.scale
        fov = 22.0
    else:
        chest_i = s.rig.i.get("UpperChest", s.rig.i.get("Chest", s.rig.i["Spine"]))
        center = (p.root[f, :3, :3] @ p.P[chest_i, f]) + p.root[f, :3, 3]
        dist = 1.45 * s.scale
        fov = 28.0

    size = (380, 380)
    row_t, row_c = [], []
    for yaw in (0, 35, -35, 180):
        _, view = orbit(center, yaw, 6, dist)
        proj = perspective(fov, size[0] / size[1])
        it = s.R.frame(view, proj, s.sky, with_look("toon", s.look), size, focus=center).copy()
        ic = s.R.frame(view, proj, s.sky, with_look("clay", s.look), size, focus=center, shadows_once=True).copy()
        row_t.append(label(it, f"{part_name} toon {yaw:+d}° f{f}"))
        row_c.append(label(ic, f"{part_name} clay {yaw:+d}° f{f}"))
    save_img(out_path, grid([row_t, row_c]))


def _render_elyse_closeup_only(case: dict, views_dir: Path, *, frame: int) -> str:
    """elyse_body63 の問題部位寄り図のみを生成する（D40 準拠）。"""
    plan = _load_plan(case)
    plan["video"] = False
    plan["views"] = False
    proj_path, config, eff_plan, _authored, _pace = design.compile_plan(case["project"], plan)
    s, plans, main, _dlg = session.solve(proj_path, config, eff_plan, True)
    try:
        p = plans[main]
        f = max(0, min(int(frame), p.F - 1))
        views_dir.mkdir(parents=True, exist_ok=True)
        out_close = views_dir / f"elyse_{case['id']}_closeup.png"
        _render_closeup(s, p, f, case["closeup_part"], out_close)
        return str(out_close.relative_to(ROOT)).replace("\\", "/")
    finally:
        if s.R is not None:
            s.R.clear()


def run_mp23(
    out_dir: str | Path = ROOT / "work/MP23",
    *,
    bodies=DEFAULT_BODIES,
    render_views: bool = False,
    progress=None,
) -> dict:
    """MP23 比較試験を実行して report.json（および任意で elyse_body63 確認図）を保存する。"""
    t0 = time.perf_counter()
    out_dir = Path(out_dir).resolve()
    runs_dir = out_dir / "runs"
    views_dir = out_dir / "views"
    if runs_dir.exists():
        shutil.rmtree(runs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir.mkdir(parents=True, exist_ok=True)
    if render_views:
        views_dir.mkdir(parents=True, exist_ok=True)

    entries: list[dict] = []
    body_profiles: dict[str, dict] = {}
    generated_views: dict[str, dict] = {}
    log = progress or (lambda _msg: None)

    with TemporaryDirectory(prefix="mp23_proj_") as tmp:
        tmp_root = Path(tmp)
        for case in OFFICIAL_CASES:
            case_id = case["id"]
            plan = _load_plan(case)
            for body in bodies:
                if body == "elyse_body63":
                    proj_dir = case["project"]
                else:
                    proj_dir = _make_body_project(case["project"], body, tmp_root / f"{case_id}__{body}")

                compat = inspect_compatibility(proj_dir, plan)
                if compat["body_info"] is not None and body not in body_profiles:
                    body_profiles[body] = compat["body_info"]

                entry_base = {
                    "case": case_id,
                    "label": case["label"],
                    "body": body,
                    "note": ELYSE_NOTE if body == "elyse_body63" else "数値・互換判定専用（確認図対象外）",
                    "compatibility": compat,
                    "camera": compat.get("camera"),
                    "fps": compat.get("fps"),
                }

                if not compat["compatible"]:
                    log(f"SKIP {case_id} / {body}: not_measured ({'; '.join(compat['reasons'])})")
                    entries.append({
                        **entry_base,
                        "category": "not_measured",
                        "summary": {"reasons": compat["reasons"]},
                        "problem_frames": [],
                        "open_frame": None,
                    })
                    continue

                run_plan = deepcopy(plan)
                want_case_views = render_views and body == "elyse_body63" and case_id in ("standard_5s", "repair_top", "reject_blink")
                if want_case_views:
                    # 同一の solve() 内で 4方向+無地を描画し、二重計算を回避
                    run_plan["views"] = True
                    run_plan["view_frame"] = int(case["view_frame"])

                run_out = runs_dir / f"{case_id}__{body}"
                log(f"RUN  {case_id} / {body} (views={want_case_views}) ...")
                try:
                    session.run(proj_dir, run_plan, run_out)
                except Exception as exc:
                    if body == "elyse_body63":
                        raise
                    log(f"CATCH {case_id} / {body}: not_measured ({type(exc).__name__}: {exc})")
                    entries.append({
                        **entry_base,
                        "category": "not_measured",
                        "summary": {"reasons": [f"実行時非対応: {type(exc).__name__}: {exc}"]},
                        "problem_frames": [],
                        "open_frame": None,
                    })
                    continue

                res = results.load(run_out)
                category, summary, prob_frames = _summarize_case(case_id, res)
                open_f = prob_frames[0] if prob_frames else int(min(case["view_frame"], res["frames"] - 1))
                res_json = run_out / "result.json"
                plan_json = run_out / "plan.json"
                log(f"DONE {case_id} / {body}: category={category}, frames={res['frames']}")

                if want_case_views:
                    src_view = run_out / "views.png"
                    v_entry: dict = {"frame": int(res.get("view_frame", case["view_frame"])), "note": ELYSE_NOTE}
                    if src_view.is_file():
                        dst_view = views_dir / f"elyse_{case_id}_views.png"
                        shutil.copy2(src_view, dst_view)
                        v_entry["views"] = str(dst_view.relative_to(ROOT)).replace("\\", "/")
                    if case.get("closeup_part"):
                        v_entry["closeup"] = _render_elyse_closeup_only(case, views_dir, frame=v_entry["frame"])
                    generated_views[case_id] = v_entry

                entries.append({
                    **entry_base,
                    "category": category,
                    "summary": summary,
                    "problem_frames": prob_frames[:24],
                    "problem_frame_count": len(prob_frames),
                    "open_frame": {
                        "result_json": str(res_json.relative_to(ROOT)).replace("\\", "/") if res_json.is_relative_to(ROOT) else str(res_json),
                        "plan_json": str(plan_json.relative_to(ROOT)).replace("\\", "/") if plan_json.is_relative_to(ROOT) else str(plan_json),
                        "frame": open_f,
                        "cli_hint": f"python -m halo motion-studio {case['project'].relative_to(ROOT).as_posix() if case['project'].is_relative_to(ROOT) else case['project']} --plan {plan_json.relative_to(ROOT).as_posix() if plan_json.is_relative_to(ROOT) else plan_json} --gui",
                    },
                })

    counts = {
        "normal": sum(1 for e in entries if e["category"] == "normal"),
        "fault": sum(1 for e in entries if e["category"] == "fault"),
        "not_measured": sum(1 for e in entries if e["category"] == "not_measured"),
    }
    report = {
        "id": "MP23",
        "title": "複数体型の比較試験（3公式条件＋原速復元 × 4体型）",
        "note": f"D40 規約準拠: 確認図は elyse_body63 のみ（{ELYSE_NOTE}）。旧試験キャラの図は未生成。",
        "classification_rule": {
            "normal": "互換あり・実行完了し、重大故障条件（会話拘束違反 / 破綻警告残存 / 補正棄却）なし",
            "fault": "互換あり・実行完了したが、破綻警告残存・補正棄却・会話拘束違反を検知",
            "not_measured": "対象素体の骨・部品・道具・実行条件が非対応のため未測定（理由を記録）",
        },
        "bodies": list(bodies),
        "body_profiles": body_profiles,
        "counts": counts,
        "entries": entries,
        "views": generated_views,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    report_path = out_dir / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description="MP23 複数体型の比較試験を実行する")
    ap.add_argument("--out", default=str(ROOT / "work/MP23"), help="出力先フォルダ")
    ap.add_argument("--views", action="store_true", help="elyse_body63 の4方向+無地・寄り図を出力する")
    args = ap.parse_args(argv)
    rep = run_mp23(args.out, render_views=args.views, progress=lambda m: print(f"[MP23] {m}", flush=True))
    print(json.dumps({
        "counts": rep["counts"],
        "elapsed_s": rep["elapsed_s"],
        "views": rep["views"],
        "report": str(Path(args.out) / "report.json"),
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
