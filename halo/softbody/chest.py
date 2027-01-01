"""成人の胸郭に対するNatuPyの変位を、指定した広がりの左右の領域に写す。"""
import importlib.util
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.distance import cdist
from ..core.coords import glb_to_world, world_to_glb, rot_world_to_glb
from ..motion_studio.muscle_shape import _array
from .elastic import HZ


def library():
    """NatuPy。通常の場所に無ければ、制作機の work/Soft25/packages を見る"""
    own = Path(__file__).resolve().parents[2]/"work"/"Soft25"/"packages"
    try:
        if importlib.util.find_spec("natupy") is None and own.is_dir():
            sys.path.append(str(own))
            importlib.invalidate_caches()
        import natupy
    except ImportError as exc:
        raise ValueError("胸の指定にはNatuPy 0.1.0が必要です。制作Wikiの軟体物理開発計画を参照") from exc
    if getattr(natupy, "__version__", None) != "0.1.0":
        raise ValueError("検証したNatuPyは0.1.0です")
    return natupy


def volume_weights(vol, sizes):
    """係数が異なるため、両側の学習済みモデルの出力を体積比で補間する。"""
    if not sizes[0] <= vol <= sizes[-1]:
        raise ValueError(f"片側のvolume_mlは{sizes[0]:g}〜{sizes[-1]:g}です")
    k = int(np.searchsorted(sizes, vol))
    if sizes[k] == vol:
        return [(sizes[k], 1.)]
    a = (vol - sizes[k-1]) / (sizes[k] - sizes[k-1])
    return [(sizes[k-1], 1-a), (sizes[k], a)]


def sample(spec, position, rotation, local, ticks, arm):
    """local は中心からの距離を領域半径で割った座標。出力は世界方向、m。"""
    if not isinstance(spec, dict) or spec.keys() - {
            "adult", "side", "volume_ml", "condition", "softness", "damping", "origin"}:
        raise ValueError("chestの指定が不正です")
    if spec.get("adult") is not True or spec.get("side") not in ("L", "R"):
        raise ValueError("成人の胸に限りadult=trueとside=LまたはRを指定してください")
    lib = library()
    vol = float(_array(spec.get("volume_ml"), "volume_ml", ()))
    blend = volume_weights(vol, lib.VOLUMES_ML)
    origin = _array(spec.get("origin", [0, 0, 0]), "origin", (3,))
    if np.abs(origin).max() > 2 or not isinstance(spec.get("condition", "none"), str):
        raise ValueError("originは各軸2 m以内、conditionは文字列です")
    drives = lib.drive_from_poses(world_to_glb(position + rotation @ origin),
                                  rot_world_to_glb(rotation), fps=HZ)
    disp = np.zeros((len(ticks), len(lib.POINTS), 3))
    rest = np.zeros_like(disp[0])
    for size, weight in blend:
        model = lib.SwayModel(size, spec.get("condition", "none"), adult=True, side=spec["side"],
                              softness=float(_array(spec.get("softness", 1.), "softness", ())),
                              damping=float(_array(spec.get("damping", 1.), "damping", ())))
        rest += weight * glb_to_world([model.rest[p] for p in lib.POINTS])
        for i, drive in enumerate(drives):
            points = model.step(1/HZ, drive, arm[i])
            if i % ticks.step == 0:
                disp[i // ticks.step] += weight * glb_to_world([points[p] for p in lib.POINTS])
    # 立ち姿の19点を領域の内側80%に合わせる。中心・半径はモデルごとに変更可能。
    spread = np.ptp(rest, axis=0)
    ref = (rest - rest.min(axis=0)) / spread * 1.6 - .8
    w = 1 / (cdist(local, ref, "sqeuclidean") + .015)**2
    w /= w.sum(axis=1, keepdims=True)
    return (w @ disp) @ rotation[ticks].transpose(0, 2, 1), blend
