# Copyright (c) 2026 Lida
"""汎用剛体物理ワールド（120Hz 固定刻み・シード決定的・JSON spec 入力・Part 変換）。"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import numpy as np

from .shapes import (
    Box,
    Capsule,
    Contact,
    HeightField,
    MeshCollider,
    Plane,
    Shape,
    Sphere,
    _as_vec3,
    collide,
    mat_to_quat,
    quat_from_axis_angle,
    quat_identity,
    quat_integrate,
    quat_normalize,
    quat_rotate,
    quat_to_mat,
)
from .solver import DistanceJoint, Joint, Solver, SpringJoint


# ------------------------------------------------------------ 剛体
class Body:
    """剛体1体。is_static=True または mass<=0 で静的ボディ。"""

    def __init__(
        self,
        shape: Shape,
        pos=(0.0, 0.0, 0.0),
        rot=None,
        mass: float = 1.0,
        *,
        name: str = "",
        vel=(0.0, 0.0, 0.0),
        ang_vel=(0.0, 0.0, 0.0),
        restitution: float = 0.2,
        friction: float = 0.5,
        static_friction: float | None = None,
        linear_damping: float = 0.0,
        angular_damping: float = 0.0,
        is_static: bool = False,
        gravity_scale: float = 1.0,
        inertia_local: np.ndarray | None = None,
    ):
        if not isinstance(shape, Shape):
            raise ValueError(f"shape は Shape のインスタンスが必要です: {shape!r}")
        self.name = str(name)
        self.shape = shape
        self.pos = _as_vec3(pos, "pos")
        self.rot = quat_identity() if rot is None else quat_normalize(rot)
        self.vel = _as_vec3(vel, "vel")
        self.ang_vel = _as_vec3(ang_vel, "ang_vel")

        e = float(restitution)
        if not math.isfinite(e) or not (0.0 <= e <= 1.0):
            raise ValueError(f"restitution は [0, 1] の有限値が必要です: {restitution!r}")
        mu = float(friction)
        if not math.isfinite(mu) or mu < 0.0:
            raise ValueError(f"friction は 0 以上の有限値が必要です: {friction!r}")
        mu_s = mu * 1.1 if static_friction is None else float(static_friction)
        if not math.isfinite(mu_s) or mu_s < 0.0:
            raise ValueError(f"static_friction は 0 以上の有限値が必要です: {static_friction!r}")
        ld = float(linear_damping)
        ad = float(angular_damping)
        gs = float(gravity_scale)
        if not math.isfinite(ld) or ld < 0.0 or not math.isfinite(ad) or ad < 0.0:
            raise ValueError("damping は 0 以上の有限値が必要です")
        if not math.isfinite(gs):
            raise ValueError(f"gravity_scale は有限値が必要です: {gravity_scale!r}")

        self.restitution = e
        self.friction = mu
        self.static_friction = max(mu_s, mu)
        self.linear_damping = ld
        self.angular_damping = ad
        self.gravity_scale = gs

        m = float(mass)
        if not math.isfinite(m):
            raise ValueError(f"mass は有限値が必要です: {mass!r}")
        if shape.kind in ("plane", "heightfield", "mesh"):
            is_static = True
        if is_static or m == 0.0:
            self.is_static = True
            self.mass = 0.0
            self.inv_mass = 0.0
            self.inertia_local = np.zeros((3, 3), dtype=np.float64)
            self.inv_inertia_local = np.zeros((3, 3), dtype=np.float64)
        else:
            if m < 0.0:
                raise ValueError(f"動的剛体の mass は正の値が必要です: {mass!r}")
            self.is_static = False
            self.mass = m
            self.inv_mass = 1.0 / m
            if inertia_local is None:
                i_mat = shape.inertia(m)
            else:
                i_mat = np.asarray(inertia_local, dtype=np.float64)
                if i_mat.shape != (3, 3) or not np.all(np.isfinite(i_mat)):
                    raise ValueError("inertia_local は有限な (3, 3) 行列が必要です")
            self.inertia_local = i_mat
            self.inv_inertia_local = np.linalg.inv(i_mat)

        self.force = np.zeros(3, dtype=np.float64)
        self.torque = np.zeros(3, dtype=np.float64)
        self.sleeping = False
        self.sleep_timer = 0.0

    def wake(self):
        if not self.is_static:
            self.sleeping = False
            self.sleep_timer = 0.0

    def inv_inertia_world(self) -> np.ndarray:
        if self.is_static:
            return np.zeros((3, 3), dtype=np.float64)
        R = quat_to_mat(self.rot)
        return R @ self.inv_inertia_local @ R.T

    def inertia_world(self) -> np.ndarray:
        if self.is_static:
            return np.zeros((3, 3), dtype=np.float64)
        R = quat_to_mat(self.rot)
        return R @ self.inertia_local @ R.T

    def aabb(self) -> tuple[np.ndarray, np.ndarray]:
        return self.shape.aabb(self.pos, self.rot)

    def apply_force(self, f, world_point=None):
        if self.is_static:
            return
        fv = _as_vec3(f, "force")
        self.wake()
        self.force += fv
        if world_point is not None:
            r = _as_vec3(world_point, "world_point") - self.pos
            self.torque += np.cross(r, fv)

    def apply_impulse(self, j, world_point=None):
        if self.is_static:
            return
        jv = _as_vec3(j, "impulse")
        self.wake()
        self.vel += jv * self.inv_mass
        if world_point is not None:
            r = _as_vec3(world_point, "world_point") - self.pos
            self.ang_vel += self.inv_inertia_world() @ np.cross(r, jv)

    def linear_momentum(self) -> np.ndarray:
        return np.zeros(3, dtype=np.float64) if self.is_static else self.mass * self.vel

    def kinetic_energy(self) -> float:
        if self.is_static:
            return 0.0
        lin = 0.5 * self.mass * float(np.dot(self.vel, self.vel))
        rot = 0.5 * float(np.dot(self.ang_vel, self.inertia_world() @ self.ang_vel))
        return lin + rot

    def potential_energy(self, gravity: np.ndarray) -> float:
        if self.is_static:
            return 0.0
        return -self.mass * self.gravity_scale * float(np.dot(gravity, self.pos))


# ------------------------------------------------------------ Part 変換ユーティリティ
def apply_to_part(part, pos, rot, *, origin=(0.0, 0.0, 0.0)) -> tuple[np.ndarray, np.ndarray]:
    """剛体の姿勢 (pos, rot) を Part の頂点 V と法線 N へ適用して (V_world, N_world) を返す。
    rot は四元数 [w, x, y, z] または 3x3 回転行列。元の Part は変更しない。
    """
    p = _as_vec3(pos, "pos")
    o = _as_vec3(origin, "origin")
    ra = np.asarray(rot, dtype=np.float64)
    if ra.shape == (4,):
        R = quat_to_mat(ra)
    elif ra.shape == (3, 3):
        R = ra
    else:
        raise ValueError(f"rot は (4,) 四元数または (3, 3) 回転行列が必要です: {ra.shape}")
    V = np.asarray(part.V, dtype=np.float64)
    Vw = (V - o) @ R.T + p
    N_src = getattr(part, "N", None)
    if N_src is None:
        from ..core.geom import normals
        N_src = normals(V, np.asarray(part.T, dtype=np.int64))
    else:
        N_src = np.asarray(N_src, dtype=np.float64)
    Nw = N_src @ R.T
    ln = np.maximum(np.linalg.norm(Nw, axis=1, keepdims=True), 1e-12)
    Nw = Nw / ln
    return Vw, Nw


# ------------------------------------------------------------ ワールド
def _aabb_overlap(a0, a1, b0, b1) -> bool:
    return bool(
        a0[0] <= b1[0] and a1[0] >= b0[0]
        and a0[1] <= b1[1] and a1[1] >= b0[1]
        and a0[2] <= b1[2] and a1[2] >= b0[2]
    )


def _ray_aabb_slab(origin: np.ndarray, delta: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> tuple[float, np.ndarray] | None:
    """線分 origin + t*delta (t in [0,1]) と AABB [lo, hi] の交差。(t_hit, 外向き法線) または None。
    D_k == ±0.0 の軸を安全処理する。既に内部にいる場合は None。
    """
    tmin = 0.0
    tmax = 1.0
    hit_axis = -1
    hit_sign = 0.0
    eps = 1e-12
    inside_all = True
    for k in range(3):
        o = float(origin[k])
        d = float(delta[k])
        lk = float(lo[k])
        hk = float(hi[k])
        if o < lk - eps or o > hk + eps:
            inside_all = False
        if abs(d) <= 1e-15:
            if o < lk - eps or o > hk + eps:
                return None
            continue
        inv_d = 1.0 / d
        t1 = (lk - o) * inv_d
        t2 = (hk - o) * inv_d
        s1 = -1.0
        if t1 > t2:
            t1, t2 = t2, t1
            s1 = 1.0
        if t1 > tmin:
            tmin = t1
            hit_axis = k
            hit_sign = s1
        if t2 < tmax:
            tmax = t2
        if tmin > tmax:
            return None
    if inside_all or hit_axis < 0:
        return None
    if 0.0 <= tmin <= 1.0:
        n = np.zeros(3, dtype=np.float64)
        n[hit_axis] = hit_sign
        return tmin, n
    return None


def _sweep_sphere_box(p0: np.ndarray, dp: np.ndarray, radius: float, box: Box, bpos: np.ndarray, brot: np.ndarray):
    R = quat_to_mat(brot)
    o_local = R.T @ (p0 - bpos)
    d_local = R.T @ dp
    half_ext = box.half_extents + radius
    res = _ray_aabb_slab(o_local, d_local, -half_ext, half_ext)
    if res is None:
        return None
    t_hit, n_local = res
    return t_hit, R @ n_local


def _sweep_sphere_mesh(p0: np.ndarray, dp: np.ndarray, radius: float, mesh: MeshCollider, mpos: np.ndarray, mrot: np.ndarray):
    dist = float(np.linalg.norm(dp))
    if dist < 1e-12:
        return None
    R = quat_to_mat(mrot)
    o_local = R.T @ (p0 - mpos)
    d_local = R.T @ dp
    dir_local = d_local / dist
    eff_r = radius + mesh.thickness

    # 線分 AABB とメッシュ AABB の早期棄却
    seg_lo = np.minimum(o_local, o_local + d_local) - eff_r
    seg_hi = np.maximum(o_local, o_local + d_local) + eff_r
    if not _aabb_overlap(seg_lo, seg_hi, mesh.local_min, mesh.local_max):
        return None

    # 進行方向レイ（中心＋必要に応じて直交4点）を Tree.ray で高速キャスト
    origins = [o_local]
    if radius > 1e-4:
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float64) if abs(dir_local[2]) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
        u = np.cross(dir_local, ref)
        u /= max(float(np.linalg.norm(u)), 1e-12)
        v = np.cross(dir_local, u)
        off = radius * 0.6
        origins.extend([o_local + off * u, o_local - off * u, o_local + off * v, o_local - off * v])

    best_t = None
    best_n = None
    maxd = dist + eff_r
    O_arr = np.asarray(origins, dtype=np.float64)
    D_arr = np.broadcast_to(dir_local[None, :], O_arr.shape).copy()
    ds, tids = mesh.tree.ray(O_arr, D_arr, maxd=maxd)
    for k in range(len(origins)):
        tid = int(tids[k])
        dh = float(ds[k])
        if tid < 0 or not math.isfinite(dh) or dh > maxd:
            continue
        n_face = mesh.tri_normals[tid]
        if float(np.linalg.norm(n_face)) < 1e-6:
            continue
        # 進入側（dir_local と逆向き）へ揃える
        cos_ang = float(np.dot(dir_local, n_face))
        if cos_ang > 0.0:
            n_in = -n_face
        else:
            n_in = n_face
            cos_ang = -cos_ang
        # 中心レイは球半径分の手前で衝突。オフセットレイは実際の表面距離に対して
        # 球が本当にその面に触れるか（d_surf >= 0 かつ <= dist）で判定する
        if k == 0:
            d_surf = dh - eff_r / max(cos_ang, 0.25)
        else:
            hit_pt = origins[k] + dir_local * dh
            # 中心軌跡上の最も近い位置での距離が eff_r 以下かを厳密確認
            t_proj = min(max(float(np.dot(hit_pt - o_local, dir_local)) / dist, 0.0), 1.0)
            # もし中心がすでに hit_pt より手前ならその点を投影確認
            d_surf = dh - mesh.thickness / max(cos_ang, 0.25)
            p_at = o_local + dir_local * min(max(d_surf, 0.0), dist)
            if float(np.linalg.norm(p_at - hit_pt)) > eff_r * 1.02:
                continue
            _ = t_proj
        t_hit = max(0.0, d_surf / dist)
        if t_hit <= 1.0:
            if best_t is None or t_hit < best_t:
                best_t = t_hit
                best_n = R @ n_in
    if best_t is None:
        return None
    return best_t, best_n


def _shape_min_radius(shape: Shape) -> float:
    if shape.kind == "sphere":
        return float(shape.radius)
    if shape.kind == "capsule":
        return float(shape.radius)
    if shape.kind == "box":
        return float(shape.half_extents.min())
    return 0.0


class RigidWorld:
    """120Hz 固定刻み・シード決定的な汎用剛体物理ワールド。"""

    def __init__(
        self,
        gravity=(0.0, 0.0, -9.81),
        dt: float = 1.0 / 120.0,
        height=None,
        *,
        seed: int = 0,
        height_friction: float = 0.6,
        height_restitution: float = 0.1,
        height_eps: float = 0.02,
        solver: Solver | None = None,
        velocity_iterations: int = 20,
        position_iterations: int = 6,
        baumgarte: float = 0.0,
        slop: float = 0.0005,
        sleep_enabled: bool = True,
        ccd: bool = True,
        ccd_ratio: float = 0.5,
        ccd_max_substeps: int = 16,
    ):
        self.gravity = _as_vec3(gravity, "gravity")
        fdt = float(dt)
        if not math.isfinite(fdt) or fdt <= 0.0:
            raise ValueError(f"dt は正の有限値が必要です: {dt!r}")
        self.dt = fdt
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.ccd = bool(ccd)
        cr = float(ccd_ratio)
        if not math.isfinite(cr) or cr <= 0.0:
            raise ValueError(f"ccd_ratio は正の有限値が必要です: {ccd_ratio!r}")
        self.ccd_ratio = cr
        cm = int(ccd_max_substeps)
        if cm < 1:
            raise ValueError(f"ccd_max_substeps は 1 以上が必要です: {ccd_max_substeps!r}")
        self.ccd_max_substeps = cm
        self.ccd_hits = 0
        self.bodies: list[Body] = []
        self._body_by_name: dict[str, Body] = {}
        self._body_idx: dict[int, int] = {}
        self._static_aabb_cache: dict[int, tuple[tuple[float, float, float], tuple[float, float, float, float], Shape, tuple[np.ndarray, np.ndarray]]] = {}
        self.joints: list[Joint] = []
        self.solver = solver if solver is not None else Solver(
            velocity_iterations=velocity_iterations,
            position_iterations=position_iterations,
            baumgarte=baumgarte,
            slop=slop,
            sleep_enabled=sleep_enabled,
        )
        self.time = 0.0
        self.step_count = 0
        self._acc = 0.0
        self.last_contacts: list[Contact] = []
        self.contact_listener = None
        self.max_penetration = 0.0

        if height is not None:
            hf = height if isinstance(height, HeightField) else HeightField(fn=height, eps=height_eps)
            self.add_body(Body(
                hf,
                is_static=True,
                name="__heightfield__",
                friction=height_friction,
                restitution=height_restitution,
            ))

    def _next_name(self, prefix: str) -> str:
        k = len(self.bodies)
        while f"{prefix}_{k}" in self._body_by_name:
            k += 1
        return f"{prefix}_{k}"

    def add_body(self, body: Body) -> Body:
        if not isinstance(body, Body):
            raise ValueError(f"Body のインスタンスが必要です: {body!r}")
        if not body.name:
            body.name = self._next_name(body.shape.kind)
        if body.name in self._body_by_name:
            raise ValueError(f"ボディ名が重複しています: {body.name!r}")
        self._body_idx[id(body)] = len(self.bodies)
        self.bodies.append(body)
        self._body_by_name[body.name] = body
        return body

    def get_body(self, name: str) -> Body:
        if name not in self._body_by_name:
            raise KeyError(f"ボディが見つかりません: {name!r}")
        return self._body_by_name[name]

    def add_plane(self, normal=(0.0, 0.0, 1.0), offset: float = 0.0, **kw) -> Body:
        return self.add_body(Body(Plane(normal=normal, offset=offset), is_static=True, **kw))

    def add_sphere(self, radius: float, pos=(0.0, 0.0, 0.0), mass: float = 1.0, **kw) -> Body:
        return self.add_body(Body(Sphere(radius=radius), pos=pos, mass=mass, **kw))

    def add_box(self, half_extents, pos=(0.0, 0.0, 0.0), mass: float = 1.0, **kw) -> Body:
        return self.add_body(Body(Box(half_extents=half_extents), pos=pos, mass=mass, **kw))

    def add_capsule(self, radius: float, half_height: float, pos=(0.0, 0.0, 0.0), mass: float = 1.0, axis=(0.0, 0.0, 1.0), **kw) -> Body:
        return self.add_body(Body(Capsule(radius=radius, half_height=half_height, axis=axis), pos=pos, mass=mass, **kw))

    def add_mesh(self, source, thickness: float = 0.005, pos=(0.0, 0.0, 0.0), rot=None, **kw) -> Body:
        return self.add_body(Body(MeshCollider(source, thickness=thickness), pos=pos, rot=rot, is_static=True, **kw))

    def add_joint(self, joint: Joint) -> Joint:
        if not isinstance(joint, Joint):
            raise ValueError(f"Joint のインスタンスが必要です: {joint!r}")
        joint.wake_bodies()
        self.joints.append(joint)
        return joint

    def detect_contacts(self) -> list[Contact]:
        bodies = self.bodies
        n = len(bodies)
        aabbs: list[tuple[np.ndarray, np.ndarray] | None] = [None] * n
        dyn_active: list[int] = []
        dyn_sleep: list[int] = []
        static_idx: list[int] = []
        cache = self._static_aabb_cache

        for i in range(n):
            b = bodies[i]
            if b.is_static:
                static_idx.append(i)
                p = b.pos
                r = b.rot
                pk = (float(p[0]), float(p[1]), float(p[2]))
                rk = (float(r[0]), float(r[1]), float(r[2]), float(r[3]))
                bid = id(b)
                ent = cache.get(bid)
                if ent is not None and ent[0] == pk and ent[1] == rk and ent[2] is b.shape:
                    aabbs[i] = ent[3]
                else:
                    ab = b.aabb()
                    cache[bid] = (pk, rk, b.shape, ab)
                    aabbs[i] = ab
            else:
                aabbs[i] = b.aabb()
                if b.sleeping:
                    dyn_sleep.append(i)
                else:
                    dyn_active.append(i)

        contacts: list[Contact] = []
        n_act = len(dyn_active)
        if n_act == 0:
            return contacts

        # 動的（非スリープ）を起点にのみペア走査し、静的-静的・静的-スリープ・スリープ-スリープを完全排除
        for ai in range(n_act):
            i = dyn_active[ai]
            bi = bodies[i]
            ai0, ai1 = aabbs[i]
            # 1. 非スリープ動的 vs 非スリープ動的（i < j 保証）
            for aj in range(ai + 1, n_act):
                j = dyn_active[aj]
                bj = bodies[j]
                aj0, aj1 = aabbs[j]
                if not _aabb_overlap(ai0, ai1, aj0, aj1):
                    continue
                cs = collide(i, bi.shape, bi.pos, bi.rot, j, bj.shape, bj.pos, bj.rot)
                if cs:
                    contacts.extend(cs)
            # 2. 非スリープ動的 vs スリープ動的
            for j in dyn_sleep:
                aj0, aj1 = aabbs[j]
                if not _aabb_overlap(ai0, ai1, aj0, aj1):
                    continue
                bj = bodies[j]
                if i < j:
                    cs = collide(i, bi.shape, bi.pos, bi.rot, j, bj.shape, bj.pos, bj.rot)
                else:
                    cs = collide(j, bj.shape, bj.pos, bj.rot, i, bi.shape, bi.pos, bi.rot)
                if cs:
                    contacts.extend(cs)
            # 3. 非スリープ動的 vs 静的
            for j in static_idx:
                aj0, aj1 = aabbs[j]
                if not _aabb_overlap(ai0, ai1, aj0, aj1):
                    continue
                bj = bodies[j]
                if i < j:
                    cs = collide(i, bi.shape, bi.pos, bi.rot, j, bj.shape, bj.pos, bj.rot)
                else:
                    cs = collide(j, bj.shape, bj.pos, bj.rot, i, bi.shape, bi.pos, bi.rot)
                if cs:
                    contacts.extend(cs)
        return contacts

    def _wake_islands_with_contacts(self, contacts: list[Contact]):
        """動いている剛体が寝ている剛体に接触したら起こす。"""
        for c in contacts:
            a = self.bodies[c.a_idx]
            b = self.bodies[c.b_idx]
            if a.is_static or b.is_static:
                continue
            if a.sleeping and not b.sleeping:
                if float(np.linalg.norm(b.vel)) > 0.05 or float(np.linalg.norm(b.ang_vel)) > 0.05:
                    a.wake()
            elif b.sleeping and not a.sleeping:
                if float(np.linalg.norm(a.vel)) > 0.05 or float(np.linalg.norm(a.ang_vel)) > 0.05:
                    b.wake()

    def _resolve_ccd(self, prev_pos: list[np.ndarray], dt: float):
        """連続衝突検出（CCD）。高速移動する剛体の静的 MeshCollider / Box すり抜けを防ぐ。"""
        if not self.ccd:
            return
        static_targets = [
            b for b in self.bodies
            if b.is_static and b.shape.kind in ("box", "mesh")
        ]
        if not static_targets:
            return

        for i, b in enumerate(self.bodies):
            if b.is_static or b.sleeping:
                continue
            r_min = _shape_min_radius(b.shape)
            if r_min <= 0.0:
                continue
            p0 = prev_pos[i]
            dp = b.pos - p0
            dist = float(np.linalg.norm(dp))
            if dist <= 1e-6:
                continue
            # 1ステップ移動量が 0.5 * 最小半径を超えたとき、または薄壁（Box最小半厚/Mesh厚み）
            # を飛び越えうる移動量のときだけスイープ判定を起動
            trigger = dist > self.ccd_ratio * r_min
            if not trigger:
                for sb in static_targets:
                    if sb.shape.kind == "box":
                        thin = float(sb.shape.half_extents.min()) * 2.0
                    else:
                        thin = max(float(sb.shape.thickness) * 2.0, 0.005)
                    if dist > self.ccd_ratio * thin:
                        trigger = True
                        break
            if not trigger:
                continue

            # 最も早い衝突時刻（TOI）で位置を止め、進入側法線で反発＋残り時間移動（最大4回）
            cur_pos = p0.copy()
            rem_dt = dt
            sweep_r = float(b.shape.radius) if b.shape.kind in ("sphere", "capsule") else r_min
            hit_any = False
            for _bounce in range(4):
                step_dp = b.vel * rem_dt if _bounce > 0 else dp
                step_dist = float(np.linalg.norm(step_dp))
                if step_dist < 1e-6:
                    break
                best_t = None
                best_n = None
                best_sb = None
                for sb in static_targets:
                    if sb.shape.kind == "box":
                        res = _sweep_sphere_box(cur_pos, step_dp, sweep_r, sb.shape, sb.pos, sb.rot)
                    else:
                        res = _sweep_sphere_mesh(cur_pos, step_dp, sweep_r, sb.shape, sb.pos, sb.rot)
                    if res is None:
                        continue
                    t_hit, n_out = res
                    if best_t is None or t_hit < best_t:
                        best_t = t_hit
                        best_n = n_out
                        best_sb = sb
                if best_t is None or best_n is None or best_sb is None:
                    cur_pos = cur_pos + step_dp
                    break
                hit_any = True
                self.ccd_hits += 1
                n = best_n / max(float(np.linalg.norm(best_n)), 1e-12)
                # 表面の手前側へ配置（わずかなマージンで裏側貫通を確実に防ぐ）
                t_safe = max(best_t - 1e-3, 0.0)
                if self.contact_listener is not None:
                    sound_point = cur_pos + step_dp * best_t - sweep_r*n
                cur_pos = cur_pos + step_dp * t_safe + n * 1e-4
                vn = float(np.dot(b.vel, n))
                if vn < 0.0:
                    e = max(b.restitution, best_sb.restitution)
                    if abs(vn) <= self.solver.restitution_threshold:
                        e = 0.0
                    vt = b.vel - vn * n
                    mu = math.sqrt(max(b.friction, 0.0) * max(best_sb.friction, 0.0))
                    # 法線反発 + 簡易クーロン摩擦
                    vn_new = -e * vn
                    vt_len = float(np.linalg.norm(vt))
                    if mu > 0.0 and vt_len > 1e-9:
                        j_n = (1.0 + e) * (-vn)
                        dv_t = min(mu * j_n, vt_len)
                        vt = vt * ((vt_len - dv_t) / vt_len)
                    b.vel = vt + vn_new * n
                    if self.contact_listener is not None:
                        self.contact_listener.bounce(self.time + dt - rem_dt*(1-best_t), b, best_sb,
                                                     sound_point, -vn, b.mass*(vn_new-vn), n)
                rem_dt = max(rem_dt * (1.0 - best_t), 0.0)
                if rem_dt <= 1e-6:
                    break
            if hit_any:
                b.pos = cur_pos

    def _correct_static_plane_bounce(self, prev_pos: list[np.ndarray], prev_vel: list[np.ndarray], contacts: list[Contact], dt: float):
        """静的平面への高速衝突時に離散貫通分のポテンシャルエネルギー誤差を補正する。"""
        # 1ステップ前の位置から平面を跨いだ球について、衝突直前速度を厳密位置に合わせて計算し直す
        for i, b in enumerate(self.bodies):
            if b.is_static or b.sleeping or b.shape.kind != "sphere":
                continue
            r = b.shape.radius
            for p_idx, pl_body in enumerate(self.bodies):
                if pl_body.shape.kind != "plane":
                    continue
                pl = pl_body.shape
                n = pl.normal
                d0 = float(np.dot(n, prev_pos[i])) - pl.offset - r
                d1 = float(np.dot(n, b.pos)) - pl.offset - r
                if d0 >= -1e-9 and d1 < 0.0:
                    # 貫通距離 -d1 に対する重力加速度成分を厳密補正
                    e = max(b.restitution, pl_body.restitution)
                    vn0 = float(np.dot(prev_vel[i], n))
                    if vn0 >= 0.0:
                        continue
                    a_n = float(np.dot(self.gravity * b.gravity_scale, n))
                    # 平面表面 d=0 に到達するまでの時間 t_hit を 2次方程式で解く: d0 + vn0*t + 0.5*a_n*t^2 = 0
                    disc = vn0 * vn0 - 2.0 * a_n * d0
                    if disc >= 0.0 and abs(a_n) > 1e-12:
                        t_hit = (-vn0 - math.sqrt(disc)) / a_n
                        if not (0.0 <= t_hit <= dt):
                            t_hit = (-vn0 + math.sqrt(disc)) / a_n
                    elif abs(vn0) > 1e-12:
                        t_hit = -d0 / vn0
                    else:
                        continue
                    if not (0.0 <= t_hit <= dt):
                        continue
                    t_rem = dt - t_hit
                    # 衝突時の法線速度（摩擦など接線成分はソルバ結果を保持）
                    vn_hit = vn0 + a_n * t_hit
                    if abs(vn_hit) <= self.solver.restitution_threshold:
                        continue
                    vn_after_hit = -e * vn_hit
                    if self.contact_listener is not None:
                        center = prev_pos[i] + prev_vel[i]*t_hit + .5*self.gravity*b.gravity_scale*t_hit**2
                        point = center - (float(center@n)-pl.offset)*n
                        self.contact_listener.bounce(self.time+t_hit, b, pl_body, point, -vn_hit,
                                                     b.mass*(vn_after_hit-vn_hit), n,
                                                     b.vel + n*(vn_after_hit-float(b.vel@n)))
                    vn_end = vn_after_hit + a_n * t_rem
                    d_end = vn_after_hit * t_rem + 0.5 * a_n * t_rem * t_rem
                    # 位置・法線速度を解析的 TOI 解に置換
                    b.pos = b.pos + n * (d_end - d1)
                    b.vel = b.vel + n * (vn_end - float(np.dot(b.vel, n)))

    def _step_fixed(self, dt: float):
        # 1. バネ等の外力を計算
        for j in self.joints:
            j.apply_forces(dt)

        # 2. フルステップ速度更新（前速度を保持して自由落下を台形則＝機械精度一致にする）
        prev_pos = [b.pos.copy() for b in self.bodies]
        prev_vel = [b.vel.copy() for b in self.bodies]
        for b in self.bodies:
            if b.is_static or b.sleeping:
                continue
            acc = self.gravity * b.gravity_scale + b.force * b.inv_mass
            b.vel += acc * dt
            if np.any(b.torque != 0.0):
                b.ang_vel += (b.inv_inertia_world() @ b.torque) * dt
            if b.linear_damping > 0.0:
                b.vel *= max(0.0, 1.0 - b.linear_damping * dt)
            if b.angular_damping > 0.0:
                b.ang_vel *= max(0.0, 1.0 - b.angular_damping * dt)
            b.force[:] = 0.0
            b.torque[:] = 0.0

        # 3. 接触検出（現在の姿勢＋衝突フラグ記録）
        contacts = self.detect_contacts()
        self._wake_islands_with_contacts(contacts)
        self.last_contacts = contacts
        if contacts:
            mp = max(c.depth for c in contacts)
            if mp > self.max_penetration:
                self.max_penetration = mp

        collided = [False] * len(self.bodies)
        for c in contacts:
            collided[c.a_idx] = True
            collided[c.b_idx] = True
        body_idx = self._body_idx
        for j in self.joints:
            if not isinstance(j, DistanceJoint):
                continue
            ba = getattr(j, "body_a", None)
            bb = getattr(j, "body_b", None)
            if ba is not None:
                ia = body_idx.get(id(ba))
                collided[self.bodies.index(ba) if ia is None else ia] = True
            if bb is not None:
                ib = body_idx.get(id(bb))
                collided[self.bodies.index(bb) if ib is None else ib] = True

        # 4. 逐次インパルスで速度制約を解決（接触 + ジョイント）
        if self.contact_listener is not None:
            self.contact_listener.begin(self, contacts)
        self.solver.solve(self.bodies, contacts, self.joints, dt)

        # 5. 位置・回転更新
        #    非衝突時は台形則 0.5*(v_prev + v_new)*dt で自由落下を解析解に一致させ、
        #    接触時はソルバ後の速度 b.vel をそのまま使うことで静止スタックの微振動を無くす
        for i, b in enumerate(self.bodies):
            if b.is_static or b.sleeping:
                continue
            if not collided[i]:
                b.pos += 0.5 * (prev_vel[i] + b.vel) * dt
            else:
                b.pos += b.vel * dt
            b.rot = quat_integrate(b.rot, b.ang_vel, dt)

        # 6. 連続衝突検出（CCD: 高速移動剛体の静的 Box / MeshCollider すり抜け防止）
        self._resolve_ccd(prev_pos, dt)

        # 6b. 静的平面を高速に跨いだ球の厳密 TOI 反発補正（e=0.8 跳ね返り高さ高精度化）
        self._correct_static_plane_bounce(prev_pos, prev_vel, contacts, dt)
        if self.contact_listener is not None:
            self.contact_listener.end(self, contacts)

        # 7. ペア重み付き位置投影（反発にエネルギーを混ぜない貫通解消）
        pos_contacts = self.detect_contacts()
        if pos_contacts or self.joints:
            self.solver.solve_positions(self.bodies, pos_contacts, self.joints)

        # 8. スリープ判定（接触アイランド単位）
        self.solver.update_sleep(self.bodies, dt, pos_contacts)

        self.time += dt
        self.step_count += 1

    def step(self, dt: float | None = None) -> int:
        """固定刻みアキュムレータでシミュレーションを進める。実行したサブステップ数を返す。"""
        if dt is None:
            self._step_fixed(self.dt)
            return 1
        fdt = float(dt)
        if not math.isfinite(fdt) or fdt < 0.0:
            raise ValueError(f"dt は 0 以上の有限値が必要です: {dt!r}")
        if fdt == 0.0:
            return 0
        self._acc += fdt
        count = 0
        tol = self.dt * 1e-9
        while self._acc + tol >= self.dt:
            self._step_fixed(self.dt)
            self._acc = max(0.0, self._acc - self.dt)
            count += 1
        return count

    def energy(self) -> tuple[float, float, float]:
        ke = sum(b.kinetic_energy() for b in self.bodies)
        pe = sum(b.potential_energy(self.gravity) for b in self.bodies)
        return float(ke), float(pe), float(ke + pe)

    def total_momentum(self) -> np.ndarray:
        p = np.zeros(3, dtype=np.float64)
        for b in self.bodies:
            p += b.linear_momentum()
        return p

    def simulate(self, seconds: float, fps: int = 24) -> dict:
        """seconds 秒間を fps コマ/秒でシミュレーションし、軌跡・エネルギー・接触レポートを返す。"""
        sec = float(seconds)
        if not math.isfinite(sec) or sec < 0.0:
            raise ValueError(f"seconds は 0 以上の有限値が必要です: {seconds!r}")
        if not isinstance(fps, (int, np.integer)) or int(fps) <= 0:
            raise ValueError(f"fps は正の整数が必要です: {fps!r}")
        fps = int(fps)
        n_frames = int(round(sec * fps)) + 1
        frame_dt = 1.0 / fps

        names = [b.name for b in self.bodies if b.shape.kind not in ("plane", "heightfield", "mesh")]
        pos_hist = {nm: np.zeros((n_frames, 3), dtype=np.float64) for nm in names}
        rot_hist = {nm: np.zeros((n_frames, 4), dtype=np.float64) for nm in names}
        vel_hist = {nm: np.zeros((n_frames, 3), dtype=np.float64) for nm in names}
        ang_hist = {nm: np.zeros((n_frames, 3), dtype=np.float64) for nm in names}
        slp_hist = {nm: np.zeros(n_frames, dtype=bool) for nm in names}
        times = np.zeros(n_frames, dtype=np.float64)
        ke_hist = np.zeros(n_frames, dtype=np.float64)
        pe_hist = np.zeros(n_frames, dtype=np.float64)
        tot_hist = np.zeros(n_frames, dtype=np.float64)
        mom_hist = np.zeros((n_frames, 3), dtype=np.float64)
        contact_counts = np.zeros(n_frames, dtype=np.int64)
        contact_depths = np.zeros(n_frames, dtype=np.float64)

        def record(i: int):
            times[i] = self.time
            for nm in names:
                b = self._body_by_name[nm]
                pos_hist[nm][i] = b.pos
                rot_hist[nm][i] = b.rot
                vel_hist[nm][i] = b.vel
                ang_hist[nm][i] = b.ang_vel
                slp_hist[nm][i] = b.sleeping
            ke, pe, tot = self.energy()
            ke_hist[i], pe_hist[i], tot_hist[i] = ke, pe, tot
            mom_hist[i] = self.total_momentum()
            contact_counts[i] = len(self.last_contacts)
            contact_depths[i] = max((c.depth for c in self.last_contacts), default=0.0)

        start_steps = self.step_count
        record(0)
        for i in range(1, n_frames):
            self.step(frame_dt)
            record(i)

        return {
            "times": times,
            "fps": fps,
            "dt_fixed": self.dt,
            "substeps": self.step_count - start_steps,
            "bodies": {
                nm: {
                    "pos": pos_hist[nm],
                    "rot": rot_hist[nm],
                    "vel": vel_hist[nm],
                    "ang_vel": ang_hist[nm],
                    "sleeping": slp_hist[nm],
                }
                for nm in names
            },
            "energy": {
                "kinetic": ke_hist,
                "potential": pe_hist,
                "total": tot_hist,
            },
            "momentum": mom_hist,
            "contacts": {
                "counts": contact_counts,
                "max_depths": contact_depths,
            },
            "max_penetration": float(self.max_penetration),
            "ccd_enabled": bool(self.ccd),
            "ccd_hits": int(self.ccd_hits),
        }

    # ------------------------------------------------------------ JSON spec からの生成
    @classmethod
    def from_spec(cls, spec) -> "RigidWorld":
        """JSON 辞書または JSON ファイルパスから RigidWorld を生成する。不正入力は ValueError。"""
        if isinstance(spec, (str, Path)):
            p = Path(spec)
            if not p.is_file():
                raise ValueError(f"物理 spec ファイルが見つかりません: {p}")
            try:
                spec = json.loads(p.read_text(encoding="utf-8"))
            except json.JSONDecodeError as ex:
                raise ValueError(f"物理 spec JSON の構文が不正です: {ex}") from ex
        if not isinstance(spec, dict):
            raise ValueError(f"物理 spec は辞書 (JSON object) である必要があります: {type(spec).__name__}")

        if "backend" in spec:
            backend = spec["backend"]
            spec = {k:v for k,v in spec.items() if k != "backend"}
            if backend == "auto":
                # 保存済みの実行結果が無い剛体は停止せず、互換性のある演算器で解く。
                from ..core import sim_policy
                choice = sim_policy.runtime("game")["rigid"]["backend"]
                custom = {"velocity_iterations", "position_iterations", "baumgarte", "slop", "ccd_ratio"}
                if (choice == "rapier" and not custom.intersection(spec)
                        and spec.get("dt", 1/120) == 1/120 and spec.get("ccd_max_substeps", 16) <= 64):
                    try:
                        from .rapier import RapierWorld
                        return RapierWorld.from_spec(spec)
                    except (ImportError, OSError, RuntimeError):
                        pass
                backend = "halo"
            if backend == "rapier":
                from .rapier import RapierWorld
                return RapierWorld.from_spec(spec)
            if backend != "halo":
                raise ValueError("physics.backend は auto / halo / rapier")
        allowed_top = {
            "gravity", "dt", "seed", "bodies", "joints",
            "velocity_iterations", "position_iterations", "baumgarte", "slop", "sleep_enabled",
            "ccd", "ccd_ratio", "ccd_max_substeps",
        }
        unknown_top = set(spec.keys()) - allowed_top
        if unknown_top:
            raise ValueError(f"物理 spec に未知のキーがあります: {sorted(unknown_top)}")

        gravity = spec.get("gravity", (0.0, 0.0, -9.81))
        dt = spec.get("dt", 1.0 / 120.0)
        seed = spec.get("seed", 0)
        if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool):
            raise ValueError(f"seed は整数が必要です: {seed!r}")
        world = cls(
            gravity=gravity,
            dt=dt,
            seed=int(seed),
            velocity_iterations=spec.get("velocity_iterations", 20),
            position_iterations=spec.get("position_iterations", 6),
            baumgarte=spec.get("baumgarte", 0.0),
            slop=spec.get("slop", 0.0005),
            sleep_enabled=bool(spec.get("sleep_enabled", True)),
            ccd=bool(spec.get("ccd", True)),
            ccd_ratio=spec.get("ccd_ratio", 0.5),
            ccd_max_substeps=spec.get("ccd_max_substeps", 16),
        )

        bodies_spec = spec.get("bodies", [])
        if not isinstance(bodies_spec, list):
            raise ValueError("bodies はリストである必要があります")

        allowed_body = {
            "name", "shape", "radius", "half_extents", "size", "half_height", "axis",
            "normal", "offset", "grid", "origin", "cell_size", "eps",
            "vertices", "faces", "thickness",
            "pos", "rot", "mass", "vel", "ang_vel",
            "restitution", "friction", "static_friction",
            "linear_damping", "angular_damping", "is_static", "gravity_scale",
        }
        for idx, bs in enumerate(bodies_spec):
            if not isinstance(bs, dict):
                raise ValueError(f"bodies[{idx}] は辞書である必要があります")
            unk = set(bs.keys()) - allowed_body
            if unk:
                raise ValueError(f"bodies[{idx}] に未知のキーがあります: {sorted(unk)}")
            if "shape" not in bs:
                raise ValueError(f"bodies[{idx}] に必須キー 'shape' がありません")
            sk = bs["shape"]
            if sk == "sphere":
                if "radius" not in bs:
                    raise ValueError(f"bodies[{idx}] (sphere) に 'radius' が必要です")
                shape = Sphere(bs["radius"])
            elif sk == "box":
                if "half_extents" in bs:
                    he = bs["half_extents"]
                elif "size" in bs:
                    sv = _as_vec3(bs["size"], f"bodies[{idx}].size")
                    he = sv * 0.5
                else:
                    raise ValueError(f"bodies[{idx}] (box) に 'half_extents' または 'size' が必要です")
                shape = Box(he)
            elif sk == "capsule":
                if "radius" not in bs or "half_height" not in bs:
                    raise ValueError(f"bodies[{idx}] (capsule) に 'radius' と 'half_height' が必要です")
                shape = Capsule(bs["radius"], bs["half_height"], axis=bs.get("axis", (0.0, 0.0, 1.0)))
            elif sk == "plane":
                shape = Plane(normal=bs.get("normal", (0.0, 0.0, 1.0)), offset=bs.get("offset", 0.0))
            elif sk == "heightfield":
                if "grid" not in bs:
                    raise ValueError(f"bodies[{idx}] (heightfield) の JSON 指定には 'grid' が必要です")
                shape = HeightField(
                    grid=bs["grid"],
                    origin=bs.get("origin", (0.0, 0.0)),
                    cell_size=bs.get("cell_size", 1.0),
                    eps=bs.get("eps", 0.02),
                )
            elif sk == "mesh":
                if "vertices" not in bs or "faces" not in bs:
                    raise ValueError(f"bodies[{idx}] (mesh) の JSON 指定には 'vertices' と 'faces' が必要です")
                shape = MeshCollider(
                    (bs["vertices"], bs["faces"]),
                    thickness=bs.get("thickness", 0.005),
                    name=bs.get("name", ""),
                )
            else:
                raise ValueError(f"bodies[{idx}] に未対応の形状種別があります: {sk!r}")

            rot = bs.get("rot", None)
            if rot is not None:
                ra = np.asarray(rot, dtype=np.float64)
                if ra.shape == (3, 3):
                    rot = mat_to_quat(ra)
                elif ra.shape != (4,):
                    raise ValueError(f"bodies[{idx}].rot は (4,) 四元数または (3,3) 行列が必要です")

            body = Body(
                shape,
                pos=bs.get("pos", (0.0, 0.0, 0.0)),
                rot=rot,
                mass=bs.get("mass", 1.0),
                name=bs.get("name", ""),
                vel=bs.get("vel", (0.0, 0.0, 0.0)),
                ang_vel=bs.get("ang_vel", (0.0, 0.0, 0.0)),
                restitution=bs.get("restitution", 0.2),
                friction=bs.get("friction", 0.5),
                static_friction=bs.get("static_friction", None),
                linear_damping=bs.get("linear_damping", 0.0),
                angular_damping=bs.get("angular_damping", 0.0),
                is_static=bool(bs.get("is_static", False)),
                gravity_scale=bs.get("gravity_scale", 1.0),
            )
            world.add_body(body)

        joints_spec = spec.get("joints", [])
        if not isinstance(joints_spec, list):
            raise ValueError("joints はリストである必要があります")
        allowed_joint = {"type", "body_a", "body_b", "anchor_a", "anchor_b", "length", "rest_length", "stiffness", "damping"}
        for idx, js in enumerate(joints_spec):
            if not isinstance(js, dict):
                raise ValueError(f"joints[{idx}] は辞書である必要があります")
            unk = set(js.keys()) - allowed_joint
            if unk:
                raise ValueError(f"joints[{idx}] に未知のキーがあります: {sorted(unk)}")
            jt = js.get("type")
            ba_name = js.get("body_a")
            bb_name = js.get("body_b")
            try:
                ba = None if ba_name is None else world.get_body(ba_name)
                bb = None if bb_name is None else world.get_body(bb_name)
            except KeyError as ex:
                raise ValueError(f"joints[{idx}] が存在しないボディを参照しています: {ex}") from ex
            if jt == "spring":
                world.add_joint(SpringJoint(
                    ba, bb,
                    anchor_a=js.get("anchor_a"),
                    anchor_b=js.get("anchor_b"),
                    rest_length=js.get("rest_length", js.get("length")),
                    stiffness=js.get("stiffness", 100.0),
                    damping=js.get("damping", 2.0),
                ))
            elif jt == "distance":
                world.add_joint(DistanceJoint(
                    ba, bb,
                    anchor_a=js.get("anchor_a"),
                    anchor_b=js.get("anchor_b"),
                    length=js.get("length", js.get("rest_length")),
                    stiffness=js.get("stiffness", 1.0),
                    damping=js.get("damping", 0.0),
                ))
            else:
                raise ValueError(f"joints[{idx}] に未対応のジョイント種別があります: {jt!r}")

        return world
