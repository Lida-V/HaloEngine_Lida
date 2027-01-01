"""リダの衣装を初期化時に調整する。座標は正面+X、左+Y、上+Zの実寸m。"""

import numpy as np


def falloff(d, start, end):
    a = np.clip((end - d) / (end - start), 0.0, 1.0)
    return a * a * (3 - 2 * a)


def inset(v, distance=0.015):
    """第3段の前端を後ろに引く。遷移を広くして細長い面の伸長を抑える。"""
    x, y, z = v.T
    radius = np.sqrt((np.abs(y) - 0.144) ** 2 + ((z - 0.750) * 0.35) ** 2 + (x - 0.048) ** 2)
    result = v.copy()
    result[:, 0] -= distance * falloff(radius, 0.060, 0.160) * np.clip((z - 0.58) / 0.12, 0, 1)
    return result


def bind_fold(v, weights):
    """右の折り目の表裏を同じ骨で支える。端から34 mmかけて元の重みに戻す。"""
    d = np.linalg.norm(v - [-0.0381, -0.1886, 0.4436], axis=1)
    core = d < 0.015
    if not core.any():
        raise ValueError("第4段の右端の折り返しが見つかりません")
    w = weights.copy()
    use = d < 0.040
    w[use] += falloff(d[use], 0.006, 0.040)[:, None] * (weights[core].mean(0) - weights[use])
    ids = np.argsort(-w[use], axis=1, kind="stable")[:, 4:]
    rows = w[use]
    np.put_along_axis(rows, ids, 0.0, axis=1)
    sums = rows.sum(1, keepdims=True)
    if not np.isfinite(rows).all() or (sums <= 0).any() or (rows < 0).any():
        raise ValueError("第4段の骨の重みが不正です")
    w[use] = rows / sums
    return w


_DIMS = {"段3": (6460, 10857), "段4": (7810, 13628), "前": (4148, 7164)}


# 標準衣装の再生成で段3だけ網目が変わった。未確認の寸法は従来どおり対象外。
_STAGE3 = {_DIMS["段3"], (6466, 10869)}


def originals(parts):
    """ポリゴンを下げた衣装（halo/slim）は、下げる前の部品で見る。判定と補正は、下げる前の点の番号で決めてある。"""
    return {n: getattr(p, "source", p) for n, p in parts.items() if n in _DIMS}


def standard(parts):
    parts = originals(parts)
    return all(
        n in parts and (len(parts[n].V), len(parts[n].T)) in (_STAGE3 if n == "段3" else (dims,))
        for n, dims in _DIMS.items()
    )


def prepare(parts, scale):
    """原本を共有する別の場面には変更を波及させない。"""
    from copy import copy

    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("人物の倍率が不正です")
    if not standard(parts):
        raise ValueError("リダの標準衣装が必要です")
    shown, parts = parts, originals(parts)
    p = copy(parts["段3"])
    p.N = None
    p.V = inset(p.V * scale) / scale
    from .cloth_relax import affine

    # 第4段の両脇。影響骨の配分と確認済みの静止形を起動時に一度調整する。
    hem = affine(parts["段4"], inner=0.059, outer=0.118, slope=0.0)
    from . import hem_offsets
    hem_offsets.apply(hem)
    if all(parts[n] is shown[n] for n in _DIMS):
        return {"段3": p, "段4": hem}
    from ..slim.cut import from_source
    return {n: from_source(shown[n], q) for n, q in (("段3", p), ("段4", hem))}


def _transfer(stage, changes):
    """登録済みの衣装だけを更新。形のない重み変更もGPUへ送る。"""
    from ..modeling.weights import output_skin

    renderer = stage.R
    parts = stage.base.parts
    todo = []
    for name, part in changes.items():
        old = parts[name]
        if (
            name not in renderer.mesh
            or part.name != name
            or part.T is not old.T
            or len(part.V) != len(old.V)
        ):
            raise ValueError("登録済みの同じ衣装だけを更新できます")
        if renderer.shape.get(name):
            raise ValueError("姿勢の適用前に衣装を更新してください")
        geometry = old.V is not part.V or old.N is not part.N
        skin = old.W is not part.W
        todo.append((old, part, geometry, skin))

    def upload(p, geometry, skin):
        if geometry:
            renderer.add(p, stage.rig.i)
        if skin:
            renderer.set_skin(p.name, output_skin(p, stage.rig.i))

    sent = []
    try:
        for old, new, geometry, skin in todo:
            sent.append((old, geometry, skin))
            upload(new, geometry, skin)
    except Exception:
        for entry in reversed(sent):
            upload(*entry)
        raise
    parts.update(changes)


def install(game):
    """ローカルGame.load直後、初回stepの前に1度だけ使用。"""
    stage = game.st
    if getattr(stage, "_lida_fold", False):
        return
    if game.time != 0 or getattr(game, "network", None) is not None:
        raise ValueError("ローカルゲームの開始前に適用してください")
    _apply(stage, game)


def on_load(game):
    """通常・通信の共通初期化。相手の骨と重みを取り出す前に一度だけ反映。"""
    stage = game.st
    if (game.hang is None or game.ipc_guard is not None or getattr(stage, "_lida_fold", False)
            or not standard(stage.base.parts)):
        return
    if any(getattr(stage.base.parts[n], "fitted_skin", None) is not None for n in _DIMS):
        return
    try:
        _apply(stage, game)
    except ValueError as exc:
        # 同じ頂点数でも別の鎖や登録形式を持つ編集済み衣装では自動適用しない。
        import warnings

        warnings.warn(f"標準衣装の自動補正を省略しました。{exc}", RuntimeWarning)


def warm_start(game, dt):
    """静止からの初回を予測する。歩容の時刻や足の固定は実ゲームへ持ち込まない。"""
    from copy import copy
    from ..world.footwork import Footwork

    trial = copy(game)
    trial.clips = c = copy(game.clips)
    c.mix, c.t = c.mix.copy(), c.t.copy()
    trial.time = dt
    d, p = c.step(dt, 0.)
    trial.sole_fit = copy(game.sole_fit)
    trial.sole_fit.work = Footwork(trial.sole_fit)
    trial.sole_fit.reset()
    trial.sole_fit.apply(trial, d, p, dt)
    trial._swing_chains(d, p, dt, warm=True)


def _apply(stage, game):
    from .cloth_turn import Skirt

    hang = getattr(game, "hang", None)
    adjust = Skirt(stage.rig, hang.q) if hang is not None else None
    _transfer(stage, prepare(stage.base.parts, stage.scale))
    if adjust is not None:
        hang.skirt_output = adjust
    stage._lida_fold = True


def run(project, *, script=None, show=True):
    """ローカルでのみ起動する。既存の制作画面や通信対戦の既定値は変えない。"""
    from .. import play

    return play.run(
        project, player=dict(title="LidaHaloEngine / リダの衣装", opened=install), script=script, show=show
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project")
    run(parser.parse_args().project)
