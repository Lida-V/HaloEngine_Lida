# Copyright (c) 2026 Lida
"""MP03 映像制作の支持・関節連動の推定。python -m halo.support_load PROJECT OUT.json"""
import argparse
import json
from pathlib import Path

import numpy as np
from . import film
from .core.coords import skel_to_world
from .move import body
from .move.tools import G9, spin_rate


def _arms(rig, D, dt):
    """親に対する角度と角速度。全身の旋回を肩の動きに含めない。"""
    values = {}
    for side in "LR":
        for joint in ("Shoulder", "UpperArm", "Forearm"):
            name = f"{joint}.{side}"
            i = rig.i[name]
            rel = D[rig.p[i]].transpose(0, 2, 1) @ D[i]
            cosine = (np.trace(rel, axis1=1, axis2=2) - 1) / 2
            angle = np.rad2deg(np.arccos(np.clip(cosine, -1, 1)))
            rate = np.rad2deg(np.linalg.norm(spin_rate(rel, dt), axis=1))
            values[name] = angle, rate
    return values


def _shot(model, plan, a, n, clock):
    rig = model.rig
    dt = 1 / plan.fps
    D = plan.D[:, a:a+n]
    i = rig.i["Pelvis"]
    pelvis = plan.P[i, a:a+n] - rig.H[i]
    # 時間演出後の骨姿勢に対応する接触フラグだけを元の時間軸から取得する。
    source = clock[a:a+n]
    at = np.clip(np.rint(source).astype(int), a, a+n-1)
    touch = {s: np.asarray(plan.touch[s], bool)[at] for s in "LR"}
    state = model.state(dict(zip(rig.names, D)), pelvis, dt)
    pts, on = body.support(model, state, touch)
    zmp, accel = body.zmp(state, model, dt)
    tau, _, shares, kneel = body.loads(model, state, pts, on, zmp, accel, dt)
    arms = _arms(rig, D, dt)
    com = skel_to_world(state["com"]) + plan.root[a:a+n, :3, 3]
    force = skel_to_world(accel + [0., 0., G9]) * model.mass
    force[:, 2] = force[:, 2].clip(min=0.)
    force[~on.any(axis=1)] = 0
    frames = []
    for j in range(n):
        feet = "".join(s for s in "LR" if touch[s][j])
        phase = "knee" if kneel[j] else (feet or "air")
        # 膝接触時は足以外にも反力が分配される。3コマ未満では加速度を推定しない。
        split = not kneel[j] and n >= 3
        frames.append(dict(
            frame=a+j, time_s=(a+j)*dt, source_frame=float(source[j]), phase=phase,
            com_m=com[j].tolist(), ground_N=force[j].tolist() if n>=3 else None,
            foot_N={s:(force[j]*shares[s][j]).tolist() for s in "LR"} if split else None,
            share={s:float(shares[s][j]) for s in "LR"} if split and force[j,2]>0 else None,
            torque_Nm_kg={k:float(v[j]) for k,v in tau.items()} if split else None,
            angle_deg={k:float(v[0][j]) for k,v in arms.items()},
            speed_deg_s={k:float(v[1][j]) for k,v in arms.items()} if n>1 else None))
    phases = []
    for f in frames:
        if not phases or phases[-1]["phase"] != f["phase"]:
            phases.append(dict(phase=f["phase"], first=f["frame"], count=0))
        phases[-1]["count"] += 1
    # 同じコマの左右を別々に扱う。角速度のピーク差は同時発生が分かるよう符号を保つ。
    coordination = {}
    for side in "LR":
        shoulder, arm = (arms[f"{bone}.{side}"][1] for bone in ("Shoulder","UpperArm"))
        moving = (shoulder > 1e-6) & (arm > 1e-6)
        # 等速区間での丸め誤差を「先行」として報告しない。
        measurable = all(v.max() > 1e-6 and np.isclose(v, v.max(), atol=1e-6).sum() == 1
                         for v in (shoulder, arm))
        coordination[side] = dict(
            simultaneous_frames=int(moving.sum()),
            arm_after_shoulder_s=float((arm.argmax()-shoulder.argmax())*dt) if measurable else None)
    peaks = {}
    valid = [f for f in frames if f["torque_Nm_kg"] is not None]
    for k in tau:
        if valid:
            peak = max(valid, key=lambda f:f["torque_Nm_kg"][k])
            peaks[k] = dict(frame=peak["frame"], Nm_kg=peak["torque_Nm_kg"][k])
    return dict(first=a, count=n, phases=phases, peak_torque=peaks, coordination=coordination, frames=frames)


def analyze(stage, plan, mass_kg=None):
    """Stage.plan の最終姿勢を読み取る。結果は世界座標。カット間の差分は取らない。"""
    if stage.base is None:
        raise ValueError("人物のある場面が必要です")
    if mass_kg is not None and (isinstance(mass_kg, bool) or not np.isfinite(mass_kg) or mass_kg<=0):
        raise ValueError("mass_kg は正の有限値で指定してください")
    model = body.Body(stage.rig, stage.scale, mass_kg)
    clock = film.clock(plan.shots, plan.fps)
    cuts = film.shot_frames(plan.shots, plan.fps)
    return dict(fps=plan.fps, mass_kg=model.mass, frame_count=plan.F,
                coordinates="world", estimated=True,
                shots=[_shot(model,plan,a,n,clock) for a,n in cuts])


def main():
    from .cli import load, person
    from .stage import Stage
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("project")
    p.add_argument("output", type=Path)
    p.add_argument("--mass-kg", type=float)
    args = p.parse_args()
    folder, config = load(args.project)
    movie = config["movie"]
    stage = Stage(person(config), folder, plan_only=True)
    plan = stage.plan(movie["shots"], movie["fps"], movie["size"])
    result = analyze(stage, plan, args.mass_kg)
    text = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, "utf8")
    print(json.dumps(dict(frames=plan.F, shots=len(result["shots"]), file=str(args.output)), ensure_ascii=False))


if __name__ == "__main__":
    main()
