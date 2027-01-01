# Copyright (c) 2026 Lida
"""AP10 計測: 実時間ゲーム検証（halo.play.run）と軽量オフライン映像基準（halo.stage.Stage）。"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import numpy as np
from PIL import Image

from ..file_move import move_new
from .plan import (
    GameReviewError,
    collect_shared_assets,
    resolve_project_file,
    validate_out_dir,
    validate_params,
)
from . import replay_state


def _save_rgb(arr: np.ndarray, path: Path, *, new=False) -> Path:
    img = np.asarray(arr)
    if img.ndim != 3 or img.shape[2] < 3:
        raise GameReviewError(f"画像配列の形状が不正です: {img.shape}")
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(img[..., :3])
    if new:
        with path.open("xb") as output:
            image.save(output, format="PNG")
    else:
        image.save(path)
    return path


def _pose_foot_and_pelvis_z(g: Any) -> tuple[float, float] | None:
    """現在姿勢の足先最下点 Z と骨盤 Z（世界座標 m）を返す。"""
    if getattr(g, "P", None) is None or not hasattr(g, "st"):
        return None
    rig = g.st.rig
    sc = float(g.st.scale)
    p_arr = np.asarray(g.P)
    p_frame = p_arr[:, 0, :] if p_arr.ndim == 3 else p_arr
    gz = float(g.rider.z) if getattr(g, "rider", None) else float(g.st.height(*g.pos))
    foot_idxs = [rig.i[f"{b}.{sd}"] for b in ("Toes", "Foot") for sd in ("L", "R") if f"{b}.{sd}" in rig.i]
    if not foot_idxs:
        return None
    min_foot_rel = min(float(p_frame[idx, 2] - rig.H[idx][2]) for idx in foot_idxs)
    pel_idx = rig.i["Pelvis"]
    pel_rel = float(p_frame[pel_idx, 2] - rig.H[pel_idx][2])
    return gz + min_foot_rel * sc, gz + pel_rel * sc


def _sole_gap(g: Any) -> float:
    """踵と爪先の回転を靴底に反映し、各点の真下の床からの最短距離を測る。"""
    root = g.actor_transform() @ g.st.root
    lowest = math.inf
    for side,((_,_,foot,toes),_,(heel,toe)) in enumerate(g.sole_fit.legs):
        local = g.P[foot,0] + heel@g.D[foot,0].T + toe@g.D[toes,0].T
        points = local@root[:3,:3].T + root[:3,3]
        deck = g.sole_fit.supports[side]
        if deck is not None:
            from ..world.tracks import sample
            pose = sample(deck.obj,g.time)
            under = [min(deck.levels(xy,pose),key=lambda h:abs(h-root[2,3]),
                         default=g.st.height(*xy)) for xy in points[:,:2]]
        else:
            under = g.st.world.height(points[:,0],points[:,1])
        lowest = min(lowest,float(np.min(points[:,2]-under)))
    return lowest


def run_game_check(
    project_path: str | Path,
    out_dir: str | Path,
    *,
    frames: int = 90,
    quality: str | None = None,
    save_resume: bool = True,
    size: tuple[int, int] = (640, 360),
    controls: list[dict] | None = None,
    replay_trace: bool = False,
    replay_reference: str | Path | None = None,
) -> dict[str, Any]:
    """原本SHA-256不変を保証しつつ halo.play.run(show=False) で操作・接触・負荷を計測する。

    再開時の位置判定は play.resume_position_ok。保存の成功には状態の一致も必要。
    replay_trace: 刻みごとの状態の照合値を out_dir/replay_trace.json に残す。
    replay_reference: 初回の記録。今回との最初のずれを replay.regeneration に返す（今回分は
    replay_trace_new.json に残す）。
    """
    validate_params(frames=frames)
    monitor = None
    if controls is not None:
        from .sequence import Monitor
        monitor = Monitor(controls,frames)
    reference = None
    if replay_reference is not None:
        try:
            reference = replay_state.read_trace(replay_reference)
        except ValueError as error:
            raise GameReviewError(f"replay_reference: {error}") from error
    proj_file, raw = resolve_project_file(project_path)
    out = validate_out_dir(proj_file, out_dir)
    out.mkdir(parents=True, exist_ok=True)

    before = collect_shared_assets(proj_file)
    if sys.platform != "win32":
        os.environ.setdefault("HALO_RENDER", "sdl")
    win_kind = "sdl" if sys.platform != "win32" else "native"

    from .. import graphics, play
    if monitor:
        from .sequence import FPS
        if play.FPS != FPS:
            raise GameReviewError("検査の操作時刻とゲームの固定刻みが一致しません")

    cfg = graphics.Display(size=tuple(size), vsync=False)
    if quality is not None:
        if quality not in graphics.LEVELS:
            raise GameReviewError(f"未対応の quality です: {quality!r} (候補: {graphics.LEVELS})")
        from dataclasses import replace
        cfg = replace(cfg, quality=quality)

    # 操作区間（frames が短い場合も比例縮尺）
    f_idle_end = max(2, min(8, frames // 12))
    f_walk_end = max(f_idle_end + 6, min(72, int(frames * 0.58)))
    f_turn_end = max(f_walk_end + 4, min(92, int(frames * 0.74)))
    f_run_end = max(f_turn_end + 4, min(110, int(frames * 0.88)))
    f_jump = min(frames - 10, f_run_end) if frames >= 24 else None
    if monitor:
        f_idle_end = next((r["start"] for r in monitor.rows if r["action"] in ("walk","run")),frames)

    do_sr = bool(save_resume and frames >= 35 and raw.get("game") is not None)
    f_save_fallback = max(f_idle_end + 10, frames - 18) if do_sr else None
    f_save_actual: int | None = None
    f_load_actual: int | None = None
    f_shot = max(f_idle_end + 2, min(int(frames * 0.55), frames - 15))
    if monitor:
        f_shot = next((r["start"]+26 for r in monitor.rows if r["action"]=="jump"),frames//2)
        f_save_fallback = frames-2 if do_sr else None

    # 前回の進行や控えを読み込んだり世代送りしたりせず、今回の保存だけを再開する。
    slot_dir = Path(tempfile.mkdtemp(prefix="ap10-", dir=out))
    save_file = slot_dir / "ap10.save"
    game_img_path = slot_dir / "game_walk.png"
    replay = replay_state.Recorder(
        save_file, trace=replay_trace, reference=reference,
        conditions={"assets": str(before["asset_digest"]), "frames": frames, "size": list(size),
                    "quality": quality, "save_resume": do_sr,
                    "controls": None if controls is None else json.dumps(controls, sort_keys=True, default=str)})

    # 計測バッファ
    positions: list[np.ndarray] = []
    frame_times_ms: list[float] = []
    ground_gaps_m: list[float] = []
    pelvis_zs: list[float] = []
    idle_pelvis_z: list[float] = []
    speeds: list[float] = []
    all_finite = True
    ready_s = 0.0
    ready_cpu_s = 0.0
    input_lag_frames: int | None = None
    move_start_frames: int | None = None
    turn_step_frames = 0
    first_input_pos: np.ndarray | None = None
    first_input_yaw: float | None = None
    saved_pos: np.ndarray | None = None
    save_resume_ok = not do_sr
    save_pos_err_m: float | None = None
    shot_saved = False
    skip_next_dt = False
    last_wall: float | None = None

    t_wall_0 = time.perf_counter()
    t_cpu_0 = time.process_time()

    def script(k: int, i: Any, g: Any) -> bool:
        nonlocal ready_s, ready_cpu_s, last_wall, skip_next_dt
        nonlocal all_finite, input_lag_frames, move_start_frames, turn_step_frames
        nonlocal first_input_pos, first_input_yaw
        nonlocal saved_pos, save_resume_ok, save_pos_err_m, shot_saved
        nonlocal f_save_actual, f_load_actual

        now = time.perf_counter()
        if k == 0:
            ready_s = now - t_wall_0
            ready_cpu_s = time.process_time() - t_cpu_0
        elif last_wall is not None:
            if not skip_next_dt:
                frame_times_ms.append((now - last_wall) * 1000.0)
            skip_next_dt = False
        last_wall = now
        replay.tick(k, g)

        # 前コマの姿勢・位置を観測
        pos = np.asarray(g.pos, dtype=np.float64).copy()
        yaw = float(g.yaw)
        if not np.all(np.isfinite(pos)) or not math.isfinite(float(g.speed)) or not math.isfinite(yaw):
            all_finite = False
        positions.append(pos)
        speeds.append(float(g.speed))

        work_plan = getattr(getattr(getattr(g, "sole_fit", None), "work", None), "plan", ())
        in_turn_step = bool(work_plan)
        if k >= f_idle_end and in_turn_step:
            turn_step_frames += 1

        if k >= f_idle_end and first_input_pos is None:
            first_input_pos = pos.copy()
            first_input_yaw = yaw
        if first_input_pos is not None and k > f_idle_end:
            disp = float(np.linalg.norm(pos - first_input_pos))
            yaw_delta = abs(yaw - (first_input_yaw or 0.0))
            if input_lag_frames is None and (disp > 0.005 or yaw_delta > 0.5 or in_turn_step):
                input_lag_frames = k - f_idle_end
            if move_start_frames is None and disp > 0.005:
                move_start_frames = k - f_idle_end

        pose_z = None
        if k > 0:
            pose_z = _pose_foot_and_pelvis_z(g)
            if pose_z is not None:
                fz, pz = pose_z
                gz = float(g.st.height(*pos))
                if monitor:
                    fz = gz + _sole_gap(g)
                    pose_z = fz,pz
                if not (math.isfinite(fz) and math.isfinite(pz) and math.isfinite(gz)):
                    all_finite = False
                pelvis_zs.append(pz)
                if k <= f_idle_end:
                    idle_pelvis_z.append(pz)
                if getattr(g.clips, "air", None) is None:
                    ground_gaps_m.append(fz - gz)

        if monitor:
            monitor.tick(k,i,g,pose_z)

        # 指定した操作では検査中に時刻を巻き戻さない。全入力の結果を観測してから復元。
        if do_sr and f_save_actual is None and f_save_fallback is not None:
            moved_enough = (first_input_pos is not None and float(np.linalg.norm(pos - first_input_pos)) >= 0.12)
            if (moved_enough and k <= frames - 10) or k >= f_save_fallback:
                saved_pos = pos.copy()
                f_save_actual = k
                f_load_actual = frames if monitor else min(frames - 2, k + 8)
                replay.before_save(k, g)
                g.slot.save(g)
                g.slot.wait()
                replay.after_save(g)
        elif do_sr and f_load_actual is not None and k == f_load_actual and saved_pos is not None:
            replay.before_load(g)
            failed = g.slot.load(g)
            replay.after_load(k, g, failed)
            restored = np.asarray(g.pos, dtype=np.float64)
            save_pos_err_m = float(np.linalg.norm(restored - saved_pos))
            save_resume_ok = (len(failed) == 0 and save_pos_err_m <= 0.05)

        last_wall += replay.take_spent()                 # 状態の検査に使った時間をコマ時間に含めない

        # 代表画キャプチャ
        if k == f_shot and not shot_saved:
            try:
                img = g.draw(read=True)
                if img is not None:
                    _save_rgb(img, game_img_path, new=True)
                    shot_saved = True
            except Exception:
                shot_saved = False
            skip_next_dt = True

        if monitor:
            return k < frames
        # 共通操作列（待機→W→右旋回+前進→Shift+W→Space→着地）
        if k < f_idle_end:
            pass
        elif k < f_walk_end:
            i.down[ord("W")] = 1
        elif k < f_turn_end:
            i.down[ord("W")] = 1
            i.left = 1
            i.dx = 1.8
        elif k < f_run_end:
            i.down[ord("W")] = 1
            i.down[16] = 1
        elif f_jump is not None and k == f_jump:
            i.down[ord("W")] = 1
            i.hit[32] = 1
        elif f_jump is not None and k > f_jump:
            i.down[ord("W")] = 1 if k < f_jump + 6 else 0

        return k < frames

    ctrl_mode = "quest" if do_sr else "legacy"
    saved = None
    try:
        run_res = play.run(
            proj_file,
            size=tuple(size),
            show=False,
            script=script,
            stats=True,
            display=cfg,
            control=ctrl_mode,
            window=win_kind,
            player={"title": "AP10", "save": str(save_file)},
        )
        if shot_saved:
            try:
                game_img_path = move_new(game_img_path, out / "game_walk.png")
            except FileExistsError:
                pass  # 同名の図を残し、今回の図は専用フォルダから参照する。
        if f_save_actual is not None and save_file.is_file() and not save_file.is_symlink():
            saved = save_file
            # 同名の進行や、その控えだけが残っているときも、別の版を混ぜない。
            if not any(os.path.lexists(out / ("ap10.save" + suffix)) for suffix in (".1", ".2", ".backup")):
                try:
                    saved = move_new(save_file, out / "ap10.save")
                except FileExistsError:
                    pass  # 同じ出力先での再検査。新しい進行の場所を結果に残す。
    finally:
        try:
            slot_dir.rmdir()
        except OSError:
            pass  # 途中まで保存できた物も残す。

    after = collect_shared_assets(proj_file)
    source_unchanged = (before["asset_digest"] == after["asset_digest"])
    if not source_unchanged:
        raise GameReviewError("ゲーム計測中に原本ファイルが変更されました")

    # 移動量計算
    travel_m = 0.0
    for a, b in zip(positions, positions[1:]):
        travel_m += float(np.linalg.norm(b - a))

    base_pel_z = float(np.median(idle_pelvis_z)) if idle_pelvis_z else (min(pelvis_zs) if pelvis_zs else 0.0)
    jump_lift_m = max((pz - base_pel_z for pz in pelvis_zs), default=0.0)
    if monitor:
        jump_lift_m = max(row.get("lift_m",0.) for row in monitor.rows)

    if ground_gaps_m:
        gap_min = float(min(ground_gaps_m))
        gap_max = float(max(ground_gaps_m))
        below_frames = sum(1 for gval in ground_gaps_m if gval < -0.03)
    else:
        gap_min = gap_max = 0.0
        below_frames = 0

    if frame_times_ms:
        arr_ms = np.asarray(frame_times_ms, dtype=np.float64)
        ms_med = float(np.median(arr_ms))
        ms_p95 = float(np.percentile(arr_ms, 95))
        ms_max = float(np.max(arr_ms))
        over_ratio = float(np.mean(arr_ms > 16.67))
        eff_fps = float(1000.0 / max(ms_med, 1e-6))
    else:
        ms_med = ms_p95 = ms_max = over_ratio = eff_fps = 0.0

    sr_checked = bool(do_sr and f_save_actual is not None and f_load_actual is not None)
    resume = replay.result(out)
    saved_dist_m = float(np.linalg.norm(saved_pos)) if saved_pos is not None else None

    return {
        "project_file": str(proj_file),
        "frames": int(run_res.get("frames", len(positions))),
        "size": list(size),
        "window": win_kind,
        "source_unchanged": source_unchanged,
        "representative_image": str(game_img_path) if shot_saved else None,
        "save_file": str(saved) if saved else None,
        "play": {
            **({"controls":monitor.rows,"save_frame":f_save_actual,"resume_frame":f_load_actual} if monitor else {}),
            "travel_m": round(travel_m, 4),
            "input_lag_frames": int(input_lag_frames) if input_lag_frames is not None else -1,
            "move_start_frames": int(move_start_frames) if move_start_frames is not None else -1,
            "turn_step_frames": int(turn_step_frames),
            "jump_lift_m": round(jump_lift_m, 4),
            "max_speed_mps": round(max(speeds, default=0.0), 4),
            "all_finite": bool(all_finite),
            "save_resume_checked": sr_checked,
            "resume_position_ok": bool(save_resume_ok),
            "save_resume_ok": bool(save_resume_ok and (not do_sr or resume["state_match"] is True)),
            "saved_origin_dist_m": None if saved_dist_m is None else round(saved_dist_m, 4),
            "save_pos_err_m": None if save_pos_err_m is None else round(save_pos_err_m, 5),
        },
        "geo": {
            "ground_gap_min_m": round(gap_min, 4),
            "ground_gap_max_m": round(gap_max, 4),
            "below_ground_frames": int(below_frames),
            "samples": len(ground_gaps_m),
        },
        "perf": {
            "ready_s": round(ready_s, 4),
            "ready_cpu_s": round(ready_cpu_s, 4),
            "frame_ms_median": round(ms_med, 3),
            "frame_ms_p95": round(ms_p95, 3),
            "frame_ms_max": round(ms_max, 3),
            "over_16_67ms_ratio": round(over_ratio, 4),
            "draw_ms": run_res.get("draw_ms"),
            "effective_fps": round(eff_fps, 2),
        },
        "replay": resume,
    }


def run_film_baseline(
    project_path: str | Path,
    out_dir: str | Path,
    *,
    frames: int = 30,
    fps: int = 15,
    size: tuple[int, int] = (640, 360),
) -> dict[str, Any]:
    """同一作品から軽量オフライン映像基準（計画・尺・画角・代表画）を計測する。"""
    validate_params(frames=frames, fps=fps)
    proj_file, raw = resolve_project_file(project_path)
    out = validate_out_dir(proj_file, out_dir)
    out.mkdir(parents=True, exist_ok=True)

    before = collect_shared_assets(proj_file)
    if sys.platform != "win32":
        os.environ.setdefault("HALO_RENDER", "sdl")

    from .. import spec as S
    from ..stage import Stage

    q = S.normalize(raw)
    seconds = float(frames) / float(fps)
    lens_mm = 45.0
    cam_dist = 3.4
    shot = {
        "name": "ap10_walk",
        "seconds": seconds,
        "motion": {"type": "walk", "speed": 1.3},
        "camera": {
            "target": "body",
            "yaw": 25.0,
            "pitch": 8.0,
            "lens": lens_mm,
            "distance": cam_dist,
        },
    }

    t0 = time.perf_counter()
    st = Stage(q, proj_file.parent, model_target="film")
    P = st.plan([shot], fps, tuple(size))
    plan_s = time.perf_counter() - t0

    all_finite = bool(np.all(np.isfinite(P.D)) and np.all(np.isfinite(P.P)) and np.all(np.isfinite(P.root)))
    sample_indices = sorted({0, P.F // 2, max(0, P.F - 1)})
    mid_idx = P.F // 2
    film_img_path = out / "film_walk.png"

    t1 = time.perf_counter()
    missing = 0
    saved = False
    for idx in sample_indices:
        img = st.draw(P, idx)
        if img is None or img.size == 0:
            missing += 1
        elif idx == mid_idx:
            _save_rgb(img, film_img_path)
            saved = True
    render_s = time.perf_counter() - t1

    after = collect_shared_assets(proj_file)
    source_unchanged = (before["asset_digest"] == after["asset_digest"])
    if not source_unchanged:
        raise GameReviewError("映像基準計測中に原本ファイルが変更されました")

    return {
        "project_file": str(proj_file),
        "seconds": round(seconds, 4),
        "frames": int(P.F),
        "fps": int(fps),
        "size": list(size),
        "lens_mm": lens_mm,
        "cam_dist": cam_dist,
        "sampled_frames": len(sample_indices),
        "missing_frames": int(missing),
        "all_finite": all_finite,
        "plan_seconds": round(plan_s, 4),
        "render_seconds": round(render_s, 4),
        "source_unchanged": source_unchanged,
        "representative_image": str(film_img_path) if saved else None,
    }
