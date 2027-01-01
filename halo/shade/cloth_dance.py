"""標準衣装のダンス用。拍をずらさず、同じ時刻の隣の列と段を参照する。"""
from contextlib import contextmanager

import numpy as np

from .cloth_live import standard
from .cloth_turn import directions, spatial_blend

_MIX = spatial_blend((.99,) * 4, local=.94, level=.35, steps=3)


_FOLD_MIX = spatial_blend((.99,) * 4, local=.94, level=.545, steps=3)


def smooth(base, rig, D, P, ranges):
    if not standard(base.parts) or any(
        getattr(base.parts[n], "fitted_skin", None) is not None for n in ("段3", "段4", "前")
    ):
        return D, P
    hip = rig.i.get("Pelvis")
    names = [f"Skirt_スカート{i}_{j}" for i in range(16) for j in range(4)]
    if hip is None or any(n not in rig.i for n in names):
        return D, P
    ids = np.array([rig.i[n] for n in names]).reshape(16, 4)
    parents = np.asarray(rig.p)
    if np.any(parents[ids[:, 0]] != hip) or np.any(parents[ids[:, 1:]] != ids[:, :-1]):
        return D, P
    # 別の飾り等がこの骨を使う場合は子だけが取り残されるため変更しない。
    if (np.isin(parents, ids) & ~np.isin(np.arange(len(parents)), ids)).any():
        return D, P
    # 復旧用の姿勢を直接書き換えない。親の回転から各関節の位置も戻す。
    from . import hem_offsets
    part = base.parts["段4"]
    mix = _FOLD_MIX if hem_offsets.signature(part) in hem_offsets.SHAPES else _MIX
    d, p = D.copy(), P.copy()
    for start, length in ranges:
        frames = slice(start, start + length)
        for f in range(start, start + length):
            d[ids, f] = directions(D[ids, f], D[hip, f], mix)
        for j in range(1, 4):
            child, parent = ids[:, j], ids[:, j - 1]
            offset = (rig.H[child] - rig.H[parent])[:, None, :, None]
            p[child, frames] = p[parent, frames] + (d[parent, frames] @ offset)[..., 0]
    return d, p


def prepare_hem(base, ranges):
    """対象の形が一致する第4段だけ。原本や通常カットには書き込まない。"""
    from . import hem_offsets
    from .cloth_relax import affine
    original = base.parts["段4"]
    if hem_offsets.signature(original) not in hem_offsets.SHAPES:
        return None
    hem = affine(original, inner=.059, outer=.118, slope=0.)
    if not hem_offsets.apply(hem):
        return None
    return original, hem, tuple(ranges)


@contextmanager
def use_hem(stage, change):
    """同じメッシュを登録し直す。単発描画・連続出力・中断時の復帰を共通化。"""
    from ..modeling.weights import output_skin
    old, new, _ = change
    parts = stage.base.parts
    if parts.get("段4") is not old:
        yield
        return

    def install(part):
        stage.R.add(part, stage.rig.i)
        stage.R.set_skin(part.name, output_skin(part, stage.rig.i))
        stage.R.shape.pop(part.name, None)

    try:
        install(new)
        parts["段4"] = new
        yield
    finally:
        parts["段4"] = old
        install(old)
