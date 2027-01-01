# Copyright (c) 2026 Lida
"""4座標系変換・単位規約の単一正本（ENG-24）。

座標系（すべて単位 m）:
  - 骨格（skel）:  正面 +X, 本人の左 +Y, 上 +Z（右手系）
  - 世界（world）: 正面 -Y, 本人の左 +X, 上 +Z（右手系）
  - GLB（glb）:    正面 +Z, 本人の左 +X, 上 +Y（右手系, glTF 2.0）
  - キューブ（cube）: 世界 (x, y, z) -> (x, z, y)（左手系, D3D11 CubeMap）

単位変換:
  - エンジン内部はすべて m（メートル）。mm 表示・設計値との行き来は mm_to_m / m_to_mm を使う。
"""
import numpy as np

# 3x3 基底変換行列（float64）
R_SKEL_WORLD = np.array([[0.0, 1.0, 0.0],
                         [-1.0, 0.0, 0.0],
                         [0.0, 0.0, 1.0]], dtype=np.float64)
R_WORLD_SKEL = R_SKEL_WORLD.T.copy()

R_SKEL_GLB = np.array([[0.0, 1.0, 0.0],
                       [0.0, 0.0, 1.0],
                       [1.0, 0.0, 0.0]], dtype=np.float64)
R_GLB_SKEL = R_SKEL_GLB.T.copy()

R_WORLD_GLB = (R_SKEL_GLB @ R_WORLD_SKEL).copy()   # [[1, 0, 0], [0, 0, 1], [0, -1, 0]]
R_GLB_WORLD = R_WORLD_GLB.T.copy()

# D3D11 キューブマップは左手系 Y-up（対合行列: det = -1, R^T = R, R @ R = I）
R_WORLD_CUBE = np.array([[1.0, 0.0, 0.0],
                         [0.0, 0.0, 1.0],
                         [0.0, 1.0, 0.0]], dtype=np.float64)
R_CUBE_WORLD = R_WORLD_CUBE.copy()

for _m in (R_SKEL_WORLD, R_WORLD_SKEL, R_SKEL_GLB, R_GLB_SKEL,
           R_WORLD_GLB, R_GLB_WORLD, R_WORLD_CUBE, R_CUBE_WORLD):
    _m.setflags(write=False)


def _as_vec(v):
    """(..., 3) の float64 配列へ変換（形状検証付き）"""
    a = np.asarray(v, dtype=np.float64)
    if a.ndim == 0 or a.shape[-1] != 3:
        raise ValueError(f"座標配列の最終次元は 3 が必要です（受け取った形状: {a.shape}）")
    return a


def _check_scale(scale):
    s = float(scale)
    if s == 0.0 or not np.isfinite(s):
        raise ValueError(f"scale は有限の非0値が必要です（受け取った値: {scale}）")
    return s


# ------------------------------------------------------------ 単位変換（m / mm）
def mm_to_m(v):
    """mm -> m（スカラーまたは numpy 配列）"""
    out = np.asarray(v, dtype=np.float64) * 1e-3
    return float(out) if np.isscalar(v) else out


def m_to_mm(v):
    """m -> mm（スカラーまたは numpy 配列）"""
    out = np.asarray(v, dtype=np.float64) * 1e3
    return float(out) if np.isscalar(v) else out


# ------------------------------------------------------------ 座標変換（ベクトル）
def skel_to_world(v, scale=1.0, offset=None):
    """骨格 (+X前, +Y左, +Z上) -> 世界 (-Y前, +X左, +Z上)。
    offset は世界座標での平行移動 (3,)"""
    a = _as_vec(v)
    s = _check_scale(scale)
    out = np.empty_like(a)
    out[..., 0] = a[..., 1] * s
    out[..., 1] = -a[..., 0] * s
    out[..., 2] = a[..., 2] * s
    if offset is not None:
        out = out + _as_vec(offset)
    return out


def world_to_skel(v, scale=1.0, offset=None):
    """世界 (-Y前, +X左, +Z上) -> 骨格 (+X前, +Y左, +Z上)。
    skel_to_world の厳密な逆変換"""
    a = _as_vec(v)
    if offset is not None:
        a = a - _as_vec(offset)
    inv_s = 1.0 / _check_scale(scale)
    out = np.empty_like(a)
    out[..., 0] = -a[..., 1] * inv_s
    out[..., 1] = a[..., 0] * inv_s
    out[..., 2] = a[..., 2] * inv_s
    return out


def skel_to_glb(v, scale=1.0):
    """骨格 (+X前, +Y左, +Z上) -> GLB (+Z前, +X左, +Y上)"""
    a = _as_vec(v)
    s = _check_scale(scale)
    out = np.empty_like(a)
    out[..., 0] = a[..., 1] * s
    out[..., 1] = a[..., 2] * s
    out[..., 2] = a[..., 0] * s
    return out


def glb_to_skel(v, scale=1.0):
    """GLB (+Z前, +X左, +Y上) -> 骨格 (+X前, +Y左, +Z上)"""
    a = _as_vec(v)
    inv_s = 1.0 / _check_scale(scale)
    out = np.empty_like(a)
    out[..., 0] = a[..., 2] * inv_s
    out[..., 1] = a[..., 0] * inv_s
    out[..., 2] = a[..., 1] * inv_s
    return out


def world_to_glb(v, scale=1.0):
    """世界 (-Y前, +X左, +Z上) -> GLB (+Z前, +X左, +Y上)"""
    a = _as_vec(v)
    s = _check_scale(scale)
    out = np.empty_like(a)
    out[..., 0] = a[..., 0] * s
    out[..., 1] = a[..., 2] * s
    out[..., 2] = -a[..., 1] * s
    return out


def glb_to_world(v, scale=1.0):
    """GLB (+Z前, +X左, +Y上) -> 世界 (-Y前, +X左, +Z上)"""
    a = _as_vec(v)
    inv_s = 1.0 / _check_scale(scale)
    out = np.empty_like(a)
    out[..., 0] = a[..., 0] * inv_s
    out[..., 1] = -a[..., 2] * inv_s
    out[..., 2] = a[..., 1] * inv_s
    return out


def world_to_cube(v):
    """世界 (x, y, z) -> キューブマップ左手系 (x, z, y)（shaders.hlsl env() と一致）"""
    a = _as_vec(v)
    out = np.empty_like(a)
    out[..., 0] = a[..., 0]
    out[..., 1] = a[..., 2]
    out[..., 2] = a[..., 1]
    return out


def cube_to_world(v):
    """キューブマップ左手系 (x, y, z) -> 世界 (x, z, y)（world_to_cube は対合）"""
    return world_to_cube(v)


# ------------------------------------------------------------ 回転・ルート行列
def _conj_rot(R, Q):
    r = np.asarray(R, dtype=np.float64)
    if r.ndim < 2 or r.shape[-2:] != (3, 3):
        raise ValueError(f"回転行列の末尾2次元は (3, 3) が必要です（受け取った形状: {r.shape}）")
    return Q @ r @ Q.T


def rot_skel_to_world(R): return _conj_rot(R, R_SKEL_WORLD)
def rot_world_to_skel(R): return _conj_rot(R, R_WORLD_SKEL)
def rot_skel_to_glb(R): return _conj_rot(R, R_SKEL_GLB)
def rot_glb_to_skel(R): return _conj_rot(R, R_GLB_SKEL)
def rot_world_to_glb(R): return _conj_rot(R, R_WORLD_GLB)
def rot_glb_to_world(R): return _conj_rot(R, R_GLB_WORLD)


def root_matrix(scale=1.0, pos=(0.0, 0.0, 0.0), yaw=0.0):
    """骨格 -> 世界の 4x4 ルート変換行列。
    scale: 身長倍率, pos: 世界の足元位置 (3,), yaw: 世界の Z 軸まわり回転角（ラジアン）"""
    s = _check_scale(scale)
    p = _as_vec(pos)
    if p.shape != (3,):
        raise ValueError(f"pos は (3,) が必要です（受け取った形状: {p.shape}）")
    M = np.eye(4, dtype=np.float64)
    R = R_SKEL_WORLD
    if yaw:
        c, sn = float(np.cos(yaw)), float(np.sin(yaw))
        Rz = np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        R = Rz @ R
    M[:3, :3] = s * R
    M[:3, 3] = p
    return M


def check_orthonormal():
    """すべての基底変換行列の直交性・行列式・合成一貫性を検証する"""
    I = np.eye(3, dtype=np.float64)
    assert np.allclose(R_SKEL_WORLD @ R_SKEL_WORLD.T, I)
    assert np.allclose(R_SKEL_GLB @ R_SKEL_GLB.T, I)
    assert np.allclose(R_WORLD_GLB @ R_WORLD_GLB.T, I)
    assert np.allclose(R_WORLD_CUBE @ R_WORLD_CUBE.T, I)
    assert np.isclose(np.linalg.det(R_SKEL_WORLD), 1.0)
    assert np.isclose(np.linalg.det(R_SKEL_GLB), 1.0)
    assert np.isclose(np.linalg.det(R_WORLD_GLB), 1.0)
    assert np.isclose(np.linalg.det(R_WORLD_CUBE), -1.0)
    assert np.allclose(R_SKEL_GLB @ R_WORLD_SKEL, R_WORLD_GLB)
    assert np.allclose(R_WORLD_CUBE @ R_WORLD_CUBE, I)
    return True
