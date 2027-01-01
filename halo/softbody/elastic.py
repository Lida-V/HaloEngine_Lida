"""120 Hzで部位の慣性と頂点別の平面接触を解く。距離はm、時間は秒。"""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline
from ..motion_studio.muscle_shape import _array, _positive

from functools import lru_cache
from scipy.linalg import expm

HZ = 120


@lru_cache(maxsize=128)
def transition(omega,ratio,dt):
    """区間内で外力を一定とした減衰ばね。過減衰・臨界減衰も同じ行列で扱う。"""
    a = np.array([[0.,1.,0.],[-omega*omega,-2*ratio*omega,1.],[0.,0.,0.]])
    return tuple(expm(dt*a)[:2].ravel())
# 固有振動数Hz、減衰比、加速度への反応、押された際の横への逃げ。演出用の初期値。
PRESETS = {"soft": (4., .42, .55, .18), "seat": (3.6, .5, .6, .28),
           "skin": (9., .76, .18, .08), "cushion": (2.6, .58, .25, .4)}


def path(poses, joint, ticks):
    if not isinstance(joint, str) or not joint or any(joint not in p for p in poses):
        raise ValueError(f"全コマに関節 {joint!r} が必要です")
    m = np.array([p[joint] for p in poses])
    t = np.arange(ticks.stop)
    pos = CubicSpline(ticks, m[:, :3, 3])(t)
    rot = RotationSpline(ticks, Rotation.from_matrix(m[:, :3, :3]))(t).as_matrix()
    return pos, rot


def settings(region):
    preset = region.get("preset", "soft")
    if not isinstance(preset, str) or preset not in PRESETS:
        raise ValueError("presetはsoft、seat、skin、cushionから選びます")
    hz, damping, inertia, bulge = PRESETS[preset]
    freq = _positive(region.get("hz", hz), "hz", 30)
    ratio = _positive(region.get("damping", damping), "damping", 3)
    gain = float(_array(region.get("inertia", 0 if "chest" in region else inertia), "inertia", ()))
    spread = float(_array(region.get("bulge", bulge), "bulge", ()))
    if not 0 <= gain <= 2 or not 0 <= spread <= 1:
        raise ValueError("inertiaは0〜2、bulgeは0〜1です")
    return 2*np.pi*freq, ratio, gain, spread


def lag(center, rotation, ticks, region):
    """基準点の加速度と重力方向の変化を骨の局所座標に変換して積分。"""
    omega, ratio, gain, _ = settings(region)
    gravity = np.array([0., 0., -9.80665])
    acceleration = np.diff(center, n=2, axis=0) * HZ**2
    acceleration = np.pad(acceleration, ((1, 1), (0, 0)), mode="edge")
    force = np.einsum("fji,fj->fi", rotation, gravity - acceleration) - gravity
    # 各カットの先頭で静止。刻みごとの余分な数値減衰を避ける。
    x = np.zeros(3)
    v = np.zeros(3)
    result = np.zeros((len(ticks), 3))
    a,b,c,d,e,f = transition(omega,ratio,1/HZ)
    for i in range(1, len(center)):
        u = gain*force[i]
        x,v = a*x+b*v+c*u,d*x+e*v+f*u
        if i % ticks.step == 0:
            result[i//ticks.step] = rotation[i] @ x
    return result


def press(points, center, ticks, region):
    """平面の正側へ押し返し、離れたら減衰しながら戻す。変形制限後の残りは呼び出し側で測る。"""
    plane = region["plane"]
    if not isinstance(plane, dict) or set(plane) != {"normal", "height"}:
        raise ValueError("planeにはnormalとheightが必要です")
    n = _array(plane["normal"], "normal", (3,))
    if abs(np.linalg.norm(n) - 1) > 1e-6:
        raise ValueError("normalは世界座標の単位ベクトルです")
    h = plane["height"]
    height = (_array(h, "height", (len(ticks),)) if isinstance(h, (list, np.ndarray))
              else np.full(len(ticks), float(_array(h, "height", ()))))
    omega, ratio, _, bulge = settings(region)
    a,b,_,d,e,_ = transition(omega,ratio,1/HZ)
    # 表示コマ間は符号付き距離を線形補間する。内部刻み全部の頂点列は保存しない。
    depth = height[:, None] - points @ n
    x = np.maximum(depth[0], 0)
    v = np.zeros_like(x)
    out = np.empty_like(points)
    for f in range(len(ticks)):
        if f:
            for j in range(1, ticks.step+1):
                obstacle = depth[f-1] + (depth[f]-depth[f-1])*(j/ticks.step)
                trial,v = a*x+b*v,d*x+e*v
                floor = np.maximum(obstacle, 0)
                v[trial < floor] = 0
                x = np.maximum(trial, floor)
        radial = points[f] - center[f]
        tangent = radial - (radial @ n)[:, None]*n
        # 中心で方向が反転しないよう分母を滑らかにする。体積保存の近似ではない。
        scale = np.sqrt((tangent*tangent).sum(axis=1, keepdims=True) + .01**2)
        out[f] = x[:, None]*(n + bulge*tangent/scale)
    return out, n, height
