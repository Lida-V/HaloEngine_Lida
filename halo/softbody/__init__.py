"""カット単位の局所軟体演算。世界座標のスキニング済み頂点に変位を加える。"""
import numpy as np
from ..core.coords import skel_to_world, rot_skel_to_world, mm_to_m, m_to_mm
from ..motion_studio.muscle_shape import _array, _positive, _poses
from .elastic import HZ, PRESETS, lag, path, press


def motion_poses(motion, rig, joints, *, scale=1., shot=0):
    """halo.move.Motionの指定した1カットを取り出す。骨の原点は付け根。"""
    if type(shot) is not int or not 0 <= shot < len(motion.cuts):
        raise ValueError("shotの範囲が不正です")
    start, end = motion.cuts[shot]
    rows = [{} for _ in range(end-start)]
    for joint in joints:
        if joint not in rig.i:
            raise ValueError(f"骨がありません: {joint}")
        j = rig.i[joint]
        mat = np.tile(np.eye(4), (len(rows), 1, 1))
        mat[:, :3, :3] = rot_skel_to_world(motion.D[j, start:end])
        mat[:, :3, 3] = skel_to_world(motion.P[j, start:end], scale)
        for row, m in zip(rows, mat):
            row[joint] = m
    return rows


def _limit(delta, cap):
    norm = np.linalg.norm(delta, axis=-1, keepdims=True)
    return delta * (cap / np.maximum(cap, norm)), int((norm > cap).sum())


def _soften(delta, cap, knee=.6):
    """上限に近づくほど硬くなる分。点ごとに切ると、切れ目で肌が裏返り、布が引きつれるので、領域ごとにその時刻の全体を同じ割合で縮める。
    上限の knee 倍までは元のまま。→ (変位, 上限を越えていたコマの数)"""
    r = np.linalg.norm(delta, axis=-1).max(1)/cap
    s = np.where(r > knee, knee+(1-knee)*np.tanh((r-knee)/(1-knee)), r)
    return delta*(s/np.maximum(r, 1e-12))[:, None, None], int((r > 1).sum())


def deform(vertices, poses, regions, *, fps, max_mm=40., weights=None, arm=None):
    """1カットの世界座標 (コマ, 頂点, 3) m、関節行列、領域設定から同じ頂点順と検査結果を返す。"""
    src = _array(vertices, "vertices", (None, None, 3))
    frames, count, _ = src.shape
    if frames < 3 or not count or frames*count > 4_000_000 or np.abs(src).max() > 1e5:
        raise ValueError("3コマ以上、合計400万点以内の世界座標(m)が必要です")
    if type(fps) not in (int, float) or fps not in (20, 24, 30, 40, 60, 120):
        raise ValueError("fpsは20、24、30、40、60、120に対応します")
    if not isinstance(regions, list) or not 1 <= len(regions) <= 32:
        raise ValueError("regionsは1〜32領域です")
    cap = mm_to_m(_positive(max_mm, "max_mm", 100))
    rows = _poses(poses, frames)
    masks = None if weights is None else _array(weights, "weights", (len(regions), count))
    if masks is not None and ((masks < 0) | (masks > 1)).any():
        raise ValueError("weightsは0〜1です")
    step = HZ // int(fps)
    ticks = range(0, (frames-1)*step+1, step)
    arms = np.zeros(frames) if arm is None else _array(arm, "arm", (frames,))
    if np.abs(arms).max() > 1:
        raise ValueError("armは−1〜1です")
    total = np.zeros_like(src)
    stats, contacts = [], []
    allowed = {"joint", "center", "radii", "preset", "hz", "damping", "inertia",
               "bulge", "plane", "chest", "gain", "max_mm", "hold"}
    for number, r in enumerate(regions):
        if not isinstance(r, dict) or r.keys()-allowed or not {"joint", "center", "radii"} <= r.keys():
            raise ValueError(f"regions[{number}] の設定名を確認してください。joint, center, radiiは必須です")
        pos, rot = path(rows, r["joint"], ticks)
        if np.abs(pos).max() > 1e5:
            raise ValueError("関節位置はmで指定してください")
        offset = _array(r["center"], "center", (3,))
        radius = _array(r["radii"], "radii", (3,))
        if (radius < .0001).any() or (radius > 5).any() or np.abs(offset).max() > 10:
            raise ValueError("領域半径は0.0001〜5 m、中心は関節から各軸10 m以内です")
        center = pos + rot @ offset
        # 先頭の姿勢で対象頂点を固定し、体の移動による点の出入りを防ぐ。
        local = (src[0] - center[0]) @ rot[0] / radius
        u = np.clip((1 - np.linalg.norm(local, axis=1)) / .4, 0, 1)
        w = u*u*(3-2*u)
        if masks is not None:
            w *= masks[number]
        ids = np.flatnonzero(w > 0)
        if not len(ids):
            raise ValueError(f"regions[{number}] の対象頂点がありません")
        info = dict(index=number, joint=r["joint"], vertices=len(ids), preset=r.get("preset", "soft"))
        hold = r.get("hold")                           # 着ている服が支える分（support.measure が書く）
        if hold and "chest" not in r:
            from .support import held
            delta = held(center, rot, ticks, r)[:, None, :]
        else:
            delta = lag(center, rot, ticks, r)[:, None, :]
        if "chest" in r:
            from .chest import sample
            motion, blend = sample(r["chest"], pos, rot, local[ids], ticks,
                                   np.interp(np.arange(ticks.stop), ticks, arms))
            if hold:
                from .support import eased
                motion = eased(motion, rot[ticks], r, local[ids])
            delta = delta + motion
            info.update(natupy="0.1.0", volume_weights=blend, side=r["chest"]["side"])
        gain = _positive(r.get("gain", 1.), "gain", 3.)
        weight = w[ids, None]
        delta = delta * gain * weight
        region_cap = mm_to_m(_positive(r.get("max_mm", max_mm), "max_mm", 100))
        over = 0
        if "plane" not in r:
            delta, over = _soften(delta, min(region_cap, cap))
        if "plane" in r:
            push, normal, height = press(src[:, ids]+delta, center[ticks], ticks, r)
            delta += push*weight
            # 減衰帯でも接触を満たす。固定点の隣を無制限に動かさないよう
            # 接触による変位の予算も重みで絞る。
            shortfall = height[:, None] - (src[:, ids]+delta) @ normal
            delta += np.maximum(shortfall, 0)[..., None]*normal
            contacts.append((info, ids, normal, height))
        limited, times = _limit(delta, region_cap*weight)
        info.update(limited=times+over, peak_mm=m_to_mm(np.linalg.norm(limited, axis=2).max()))
        stats.append(info)
        total[:, ids] += limited
    total, clipped = _limit(total, cap)
    moved = src + total
    if not np.isfinite(moved).all():
        raise ValueError("軟体計算が発散しました")
    for info, ids, normal, height in contacts:
        gap = height[:, None] - moved[:, ids] @ normal
        info["remaining_mm"] = m_to_mm(max(0., gap.max()))
    report = dict(frames=frames, fps=fps, physics_hz=HZ, regions=stats, limited=clipped+sum(row["limited"] for row in stats),
                  peak_mm=m_to_mm(np.linalg.norm(total, axis=2).max()),
                  contact_ok=all(row.get("remaining_mm", 0) <= 1e-5 for row in stats),
                  attribution=["LidaHaloEngine softbody"] +
                  (["NatuPy 0.1.0 (MIT)"] if any("chest" in r for r in regions) else []))
    return moved, report
