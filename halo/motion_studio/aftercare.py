# Copyright (c) 2026 Lida
"""骨を直した後に、骨の動きから決めてあった物を解き直す。順番は stage.Stage.plan の終わりと同じ。

    足跡         足を置く場所が変わったら、付け直す（surfaces.footprints）
    布の重み     映像用の4本の重み（modifiers.json の fit_skin）。映像全体で1組なので、直していないコマの布もわずかに動く
    布の補正     カットごと・姿勢ごとの移動と、分割した点の追従（shot_repair・follow_split）
    雨           人物に当たる位置
"""
import numpy as np

from .. import film, modifiers
from ..core.coords import m_to_mm


def needed(stage, p):
    """この作品で、骨を直した後に解き直す物の名前"""
    if stage.base is None:
        return []
    out = []
    if p.footsteps is not None:
        out.append("足跡")
    if getattr(p, "trail", None) is not None:
        out.append("雪の足跡")
    if getattr(p, "skins", None):
        out.append("布の重み")
    if any(k in p.w for ks in modifiers.cloth_keys(stage.base) for k in ks):
        out.append("布の補正")
    if p.rain_actor is not None:
        out.append("雨")
    return out


def use(stage, p):
    """描く・測る・書き出す前に、この動きの布の重みへ替える"""
    if getattr(p, "skins", None):
        from ..modifiers import apply_skins
        apply_skins(stage, p)


def _shift(stage, p, q, frames):
    """重みを解き直した部品の、直していないコマでの動き mm の最大"""
    from ..move.audit import Surface
    most = {}
    for name in q.skins:
        got = []
        for x in (p, q):
            use(stage, x)
            part = Surface(stage.base.parts[name], stage.rig, stage.scale)
            got.append([part.vertices(stage.rig.matrices(p.D, p.P, f, p.root[f]), {}) for f in frames])
        most[name] = round(max((float(m_to_mm(np.linalg.norm(a-b, axis=1).max())) for a, b in zip(*got)), default=0.), 3)
    use(stage, q)
    return most


def after(stage, p, q):
    """運搬・演技・会話の仕上げの後。p: 場面の計算の結果、q: 仕上げた動き → q（解き直した記録は report["redo"]）"""
    if q is p or not needed(stage, p):
        return q
    if q.w is p.w:
        q.w = dict(q.w)
    q.report["redo"] = redo(stage, p, q)
    return q


def redo(stage, p, q, mask=None):
    """p: 直す前、q: 直した後（骨・表情が入った Plan。w は q だけの辞書）。q をその場で直す → 記録"""
    names = needed(stage, p)
    if not names:
        return {}
    info = dict(redone=names)
    cuts = film.shot_frames(p.shots, p.fps)
    if "足跡" in names:
        from ..world import footsteps
        footsteps.reset(stage.world)
        at = np.clip(np.round(film.clock(p.shots, p.fps)).astype(int), 0, p.F-1)
        q.footsteps = footsteps.timeline(stage, q, p.touch, at, cuts)
        a, b = p.footsteps, q.footsteps
        same = {t: m for t, m in zip(a.times, a.marks)}
        moved = [float(m_to_mm(np.hypot(m[0]-same[t][0], m[1]-same[t][1]))) for t, m in zip(b.times, b.marks) if t in same]
        info["footprints"] = dict(before=len(a.times), after=len(b.times), moved_mm=round(max(moved, default=0.), 1))
    if "雪の足跡" in names:
        from ..world import footsteps
        at = np.clip(np.round(film.clock(p.shots, p.fps)).astype(int), 0, p.F-1)
        q.trail = footsteps.trail(stage, q, p.touch, at, cuts)
    keys = modifiers.cloth_keys(stage.base)
    if "布の重み" in names or "布の補正" in names:
        old = {k: np.asarray(q.w.pop(k)) for group in keys for k in group if k in q.w}
        if "布の重み" in names:
            from ..modifiers import fit_plan
            fit_plan(stage, q)
            still = np.flatnonzero(~mask) if mask is not None else []
            info["weights"] = dict(q.report["skin_fit"])
            info["weights_outside_mm"] = _shift(stage, p, q, still[::max(1, len(still)//24)])
        modifiers.correct_cloth(stage, q, keys)
        if old:
            info["cloth_frames_changed"] = {k: int(np.count_nonzero(np.abs(np.broadcast_to(np.ravel(q.w[k]), (p.F,))-np.broadcast_to(np.ravel(v), (p.F,))) > 1e-9))
                                            for k, v in old.items()}
    if "雨" in names:
        from ..world.rain_contact import Timeline
        q.rain_actor = Timeline(stage, q, cuts)
    return info
