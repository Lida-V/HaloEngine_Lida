# Copyright (c) 2026 Lida
"""逐次インパルス（Sequential Impulse）接触ソルバ＆ジョイント（Spring / Distance）。"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

from .shapes import Contact, _as_vec3, _ortho_basis, quat_rotate


def _body_anchor_world(body, local_anchor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(ワールドアンカー位置, 重心からの相対ベクトル r) を返す。body が None なら固定点。"""
    if body is None:
        return local_anchor.copy(), np.zeros(3, dtype=np.float64)
    r = quat_rotate(body.rot, local_anchor)
    return body.pos + r, r


def _body_vel_at(body, r: np.ndarray) -> np.ndarray:
    if body is None or body.is_static:
        return np.zeros(3, dtype=np.float64)
    return body.vel + np.cross(body.ang_vel, r)


def _apply_impulse_at(body, j: np.ndarray, r: np.ndarray, inv_i: np.ndarray):
    if body is None or body.is_static:
        return
    body.vel += j * body.inv_mass
    body.ang_vel += inv_i @ np.cross(r, j)


# ------------------------------------------------------------ ジョイント
class Joint:
    """ジョイント基底クラス。"""
    def apply_forces(self, dt: float):
        pass

    def prepare(self, dt: float):
        pass

    def solve_velocity(self):
        pass

    def solve_position(self):
        pass

    def wake_bodies(self):
        pass


@dataclass
class SpringJoint(Joint):
    """減衰付きバネジョイント（body_a または body_b に None を渡すと固定点アンカー）。"""
    body_a: object
    body_b: object
    anchor_a: np.ndarray = None
    anchor_b: np.ndarray = None
    rest_length: float | None = None
    stiffness: float = 100.0
    damping: float = 2.0

    def __post_init__(self):
        if self.body_a is None and self.body_b is None:
            raise ValueError("SpringJoint は body_a と body_b の少なくとも一方が剛体である必要があります")
        self.anchor_a = np.zeros(3, dtype=np.float64) if self.anchor_a is None else _as_vec3(self.anchor_a, "anchor_a")
        self.anchor_b = np.zeros(3, dtype=np.float64) if self.anchor_b is None else _as_vec3(self.anchor_b, "anchor_b")
        k = float(self.stiffness)
        c = float(self.damping)
        if not math.isfinite(k) or k < 0.0:
            raise ValueError(f"SpringJoint.stiffness は 0 以上の有限値が必要です: {self.stiffness!r}")
        if not math.isfinite(c) or c < 0.0:
            raise ValueError(f"SpringJoint.damping は 0 以上の有限値が必要です: {self.damping!r}")
        self.stiffness = k
        self.damping = c
        if self.rest_length is None:
            pa, _ = _body_anchor_world(self.body_a, self.anchor_a)
            pb, _ = _body_anchor_world(self.body_b, self.anchor_b)
            self.rest_length = float(np.linalg.norm(pb - pa))
        else:
            rl = float(self.rest_length)
            if not math.isfinite(rl) or rl < 0.0:
                raise ValueError(f"SpringJoint.rest_length は 0 以上の有限値が必要です: {self.rest_length!r}")
            self.rest_length = rl

    def wake_bodies(self):
        if self.body_a is not None and not self.body_a.is_static:
            self.body_a.wake()
        if self.body_b is not None and not self.body_b.is_static:
            self.body_b.wake()

    def apply_forces(self, dt: float):
        pa, ra = _body_anchor_world(self.body_a, self.anchor_a)
        pb, rb = _body_anchor_world(self.body_b, self.anchor_b)
        d = pb - pa
        dist = float(np.linalg.norm(d))
        if dist < 1e-12:
            return
        n = d / dist
        stretch = dist - self.rest_length
        va = _body_vel_at(self.body_a, ra)
        vb = _body_vel_at(self.body_b, rb)
        rel_v = float(np.dot(vb - va, n))
        # B 側への力（引っ張りで負、圧縮で正）
        f_mag = -self.stiffness * stretch - self.damping * rel_v
        force = f_mag * n
        if self.body_a is not None and not self.body_a.is_static:
            self.body_a.apply_force(-force, pa)
        if self.body_b is not None and not self.body_b.is_static:
            self.body_b.apply_force(force, pb)


@dataclass
class DistanceJoint(Joint):
    """距離制約ジョイント（振り子・鎖・吊り下げ物）。
    body_a または body_b に None を渡すと world 固定点として扱う。
    """
    body_a: object
    body_b: object
    anchor_a: np.ndarray = None
    anchor_b: np.ndarray = None
    length: float | None = None
    stiffness: float = 1.0
    damping: float = 0.0

    def __post_init__(self):
        if self.body_a is None and self.body_b is None:
            raise ValueError("DistanceJoint は body_a と body_b の少なくとも一方が剛体である必要があります")
        self.anchor_a = np.zeros(3, dtype=np.float64) if self.anchor_a is None else _as_vec3(self.anchor_a, "anchor_a")
        self.anchor_b = np.zeros(3, dtype=np.float64) if self.anchor_b is None else _as_vec3(self.anchor_b, "anchor_b")
        st = float(self.stiffness)
        dp = float(self.damping)
        if not math.isfinite(st) or not (0.0 < st <= 1.0):
            raise ValueError(f"DistanceJoint.stiffness は (0, 1] の範囲が必要です: {self.stiffness!r}")
        if not math.isfinite(dp) or dp < 0.0:
            raise ValueError(f"DistanceJoint.damping は 0 以上の有限値が必要です: {self.damping!r}")
        self.stiffness = st
        self.damping = dp
        if self.length is None:
            pa, _ = _body_anchor_world(self.body_a, self.anchor_a)
            pb, _ = _body_anchor_world(self.body_b, self.anchor_b)
            self.length = float(np.linalg.norm(pb - pa))
        else:
            ln = float(self.length)
            if not math.isfinite(ln) or ln < 0.0:
                raise ValueError(f"DistanceJoint.length は 0 以上の有限値が必要です: {self.length!r}")
            self.length = ln
        self._cache = None

    def wake_bodies(self):
        if self.body_a is not None and not self.body_a.is_static:
            self.body_a.wake()
        if self.body_b is not None and not self.body_b.is_static:
            self.body_b.wake()

    def current_error(self) -> float:
        pa, _ = _body_anchor_world(self.body_a, self.anchor_a)
        pb, _ = _body_anchor_world(self.body_b, self.anchor_b)
        return float(np.linalg.norm(pb - pa)) - self.length

    def prepare(self, dt: float):
        pa, ra = _body_anchor_world(self.body_a, self.anchor_a)
        pb, rb = _body_anchor_world(self.body_b, self.anchor_b)
        d = pb - pa
        dist = float(np.linalg.norm(d))
        if dist < 1e-12:
            self._cache = None
            return
        n = d / dist
        inv_ma = 0.0 if (self.body_a is None or self.body_a.is_static) else self.body_a.inv_mass
        inv_mb = 0.0 if (self.body_b is None or self.body_b.is_static) else self.body_b.inv_mass
        inv_ia = np.zeros((3, 3), dtype=np.float64) if inv_ma == 0.0 else self.body_a.inv_inertia_world()
        inv_ib = np.zeros((3, 3), dtype=np.float64) if inv_mb == 0.0 else self.body_b.inv_inertia_world()
        rn_a = np.cross(ra, n)
        rn_b = np.cross(rb, n)
        k_eff = (
            inv_ma + inv_mb
            + float(np.dot(rn_a, inv_ia @ rn_a))
            + float(np.dot(rn_b, inv_ib @ rn_b))
        )
        if k_eff < 1e-15:
            self._cache = None
            return
        self._cache = (n, ra, rb, inv_ia, inv_ib, 1.0 / k_eff, dist - self.length, dt)

    def solve_velocity(self):
        if self._cache is None:
            return
        n, ra, rb, inv_ia, inv_ib, eff_mass, _err, _dt = self._cache
        va = _body_vel_at(self.body_a, ra)
        vb = _body_vel_at(self.body_b, rb)
        vn = float(np.dot(vb - va, n))
        j_mag = -vn * eff_mass * self.stiffness
        if self.damping > 0.0:
            j_mag *= max(0.0, 1.0 - min(self.damping * 0.02, 0.5))
        j = j_mag * n
        _apply_impulse_at(self.body_a, -j, ra, inv_ia)
        _apply_impulse_at(self.body_b, j, rb, inv_ib)

    def solve_position(self):
        pa, ra = _body_anchor_world(self.body_a, self.anchor_a)
        pb, rb = _body_anchor_world(self.body_b, self.anchor_b)
        d = pb - pa
        dist = float(np.linalg.norm(d))
        if dist < 1e-12:
            return
        err = dist - self.length
        if abs(err) < 1e-7:
            return
        n = d / dist
        inv_ma = 0.0 if (self.body_a is None or self.body_a.is_static) else self.body_a.inv_mass
        inv_mb = 0.0 if (self.body_b is None or self.body_b.is_static) else self.body_b.inv_mass
        inv_m = inv_ma + inv_mb
        if inv_m < 1e-15:
            return
        corr = (err * self.stiffness) / inv_m
        if self.body_a is not None and not self.body_a.is_static:
            self.body_a.pos += n * (corr * inv_ma)
        if self.body_b is not None and not self.body_b.is_static:
            self.body_b.pos -= n * (corr * inv_mb)


# ------------------------------------------------------------ 接触制約キャッシュ
@dataclass
class _ContactData:
    contact: Contact
    a: object
    b: object
    ra: np.ndarray
    rb: np.ndarray
    inv_ia: np.ndarray
    inv_ib: np.ndarray
    t1: np.ndarray
    t2: np.ndarray
    eff_n: float
    eff_t1: float
    eff_t2: float
    e: float
    mu_s: float
    mu_d: float
    bias: float
    target_vn: float


# ------------------------------------------------------------ 逐次インパルスソルバ
class Solver:
    """逐次インパルス接触ソルバ（法線反発＋クーロン静/動摩擦＋位置補正＋スリープ）。"""

    def __init__(
        self,
        velocity_iterations: int = 20,
        position_iterations: int = 6,
        baumgarte: float = 0.0,
        slop: float = 0.0005,
        restitution_threshold: float = 0.4,
        pos_correction: float = 0.65,
        sleep_enabled: bool = True,
        sleep_lin_thresh: float = 0.03,
        sleep_ang_thresh: float = 0.06,
        sleep_time: float = 0.4,
    ):
        self.velocity_iterations = int(velocity_iterations)
        self.position_iterations = int(position_iterations)
        self.baumgarte = float(baumgarte)
        self.slop = float(slop)
        self.restitution_threshold = float(restitution_threshold)
        self.pos_correction = float(pos_correction)
        self.sleep_enabled = bool(sleep_enabled)
        self.sleep_lin_thresh = float(sleep_lin_thresh)
        self.sleep_ang_thresh = float(sleep_ang_thresh)
        self.sleep_time = float(sleep_time)

    def _effective_mass(self, a, b, ra, rb, inv_ia, inv_ib, axis) -> float:
        rna = np.cross(ra, axis)
        rnb = np.cross(rb, axis)
        denom = (
            a.inv_mass + b.inv_mass
            + float(np.dot(rna, inv_ia @ rna))
            + float(np.dot(rnb, inv_ib @ rnb))
        )
        return 1.0 / denom if denom > 1e-15 else 0.0

    def solve(self, bodies: list, contacts: list[Contact], joints: list[Joint], dt: float):
        # 1. 接触データの事前計算（有効質量・摩擦・反発目標速度）
        #    同一ボディの inv_inertia_world() は1回だけ計算してキャッシュする
        inv_i_cache: dict[int, tuple[float, ...]] = {}
        zero_i = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        def get_inv_i(idx: int, body) -> tuple[float, ...]:
            cached = inv_i_cache.get(idx)
            if cached is not None:
                return cached
            if body.is_static:
                val = zero_i
            else:
                m = body.inv_inertia_world()
                val = (
                    float(m[0, 0]), float(m[0, 1]), float(m[0, 2]),
                    float(m[1, 0]), float(m[1, 1]), float(m[1, 2]),
                    float(m[2, 0]), float(m[2, 1]), float(m[2, 2]),
                )
            inv_i_cache[idx] = val
            return val

        # 純 Python float 演算による接触制約タプル群（PGS 内側ループの NumPy オーバーヘッド排除）
        pgs_rows = []
        active_dyn_indices: set[int] = set()
        _sqrt = math.sqrt
        _hypot = math.hypot

        # 下から上へ解くことでスタックの収束を大幅に改善（決定的ソート）
        ordered_contacts = sorted(contacts, key=lambda c: (round(float(c.point[2]), 6), c.a_idx, c.b_idx, c.feature_id))
        for c in ordered_contacts:
            ai = c.a_idx
            bi = c.b_idx
            a = bodies[ai]
            b = bodies[bi]
            a_stat = a.is_static
            b_stat = b.is_static
            if (a_stat or a.sleeping) and (b_stat or b.sleeping):
                continue
            a_dyn = not a_stat
            b_dyn = not b_stat
            if a_dyn:
                active_dyn_indices.add(ai)
            if b_dyn:
                active_dyn_indices.add(bi)

            px, py, pz = float(c.point[0]), float(c.point[1]), float(c.point[2])
            rax = px - float(a.pos[0])
            ray = py - float(a.pos[1])
            raz = pz - float(a.pos[2])
            rbx = px - float(b.pos[0])
            rby = py - float(b.pos[1])
            rbz = pz - float(b.pos[2])

            inv_ia = get_inv_i(ai, a)
            inv_ib = get_inv_i(bi, b)
            ia00, ia01, ia02, ia10, ia11, ia12, ia20, ia21, ia22 = inv_ia
            ib00, ib01, ib02, ib10, ib11, ib12, ib20, ib21, ib22 = inv_ib

            n = c.normal
            nx, ny, nz = float(n[0]), float(n[1]), float(n[2])
            t1, t2 = _ortho_basis(n)
            t1x, t1y, t1z = float(t1[0]), float(t1[1]), float(t1[2])
            t2x, t2y, t2z = float(t2[0]), float(t2[1]), float(t2[2])

            inv_ma = a.inv_mass
            inv_mb = b.inv_mass
            inv_m_sum = inv_ma + inv_mb

            def _eff(ax: float, ay: float, az: float) -> float:
                rnax = ray * az - raz * ay
                rnay = raz * ax - rax * az
                rnaz = rax * ay - ray * ax
                rnbx = rby * az - rbz * ay
                rnby = rbz * ax - rbx * az
                rnbz = rbx * ay - rby * ax
                denom = (
                    inv_m_sum
                    + rnax * (ia00 * rnax + ia01 * rnay + ia02 * rnaz)
                    + rnay * (ia10 * rnax + ia11 * rnay + ia12 * rnaz)
                    + rnaz * (ia20 * rnax + ia21 * rnay + ia22 * rnaz)
                    + rnbx * (ib00 * rnbx + ib01 * rnby + ib02 * rnbz)
                    + rnby * (ib10 * rnbx + ib11 * rnby + ib12 * rnbz)
                    + rnbz * (ib20 * rnbx + ib21 * rnby + ib22 * rnbz)
                )
                return 1.0 / denom if denom > 1e-15 else 0.0

            eff_n = _eff(nx, ny, nz)
            eff_t1 = _eff(t1x, t1y, t1z)
            eff_t2 = _eff(t2x, t2y, t2z)

            # 幾何平均より min/max 制御がしやすい算術平均系（反発: max、摩擦: sqrt）
            e = max(a.restitution, b.restitution)
            mu_d = _sqrt(max(a.friction, 0.0) * max(b.friction, 0.0))
            mu_s = _sqrt(max(a.static_friction, 0.0) * max(b.static_friction, 0.0))
            if mu_d > mu_s:
                mu_s = mu_d

            if a_dyn:
                vax = float(a.vel[0]) + (float(a.ang_vel[1]) * raz - float(a.ang_vel[2]) * ray)
                vay = float(a.vel[1]) + (float(a.ang_vel[2]) * rax - float(a.ang_vel[0]) * raz)
                vaz = float(a.vel[2]) + (float(a.ang_vel[0]) * ray - float(a.ang_vel[1]) * rax)
            else:
                vax = vay = vaz = 0.0
            if b_dyn:
                vbx = float(b.vel[0]) + (float(b.ang_vel[1]) * rbz - float(b.ang_vel[2]) * rby)
                vby = float(b.vel[1]) + (float(b.ang_vel[2]) * rbx - float(b.ang_vel[0]) * rbz)
                vbz = float(b.vel[2]) + (float(b.ang_vel[0]) * rby - float(b.ang_vel[1]) * rbx)
            else:
                vbx = vby = vbz = 0.0
            vn0 = (vbx - vax) * nx + (vby - vay) * ny + (vbz - vaz) * nz
            target_vn = -e * vn0 if vn0 < -self.restitution_threshold else 0.0
            bias = (self.baumgarte / dt) * max(c.depth - self.slop, 0.0) if (self.baumgarte > 0.0 and dt > 0.0) else 0.0
            c.jn = 0.0
            c.jt1 = 0.0
            c.jt2 = 0.0
            pgs_rows.append((
                c, ai, bi, a_dyn, b_dyn, inv_ma, inv_mb,
                rax, ray, raz, rbx, rby, rbz,
                ia00, ia01, ia02, ia10, ia11, ia12, ia20, ia21, ia22,
                ib00, ib01, ib02, ib10, ib11, ib12, ib20, ib21, ib22,
                nx, ny, nz, t1x, t1y, t1z, t2x, t2y, t2z,
                eff_n, eff_t1, eff_t2, mu_s, mu_d, target_vn + bias,
            ))

        for j in joints:
            j.prepare(dt)

        if not pgs_rows and not joints:
            return

        # 速度・角速度を軽量 Python list に退避（joints が無ければ全反復終了時に1回だけ書き戻す）
        n_bodies = len(bodies)
        vel_buf: list[list[float] | None] = [None] * n_bodies
        ang_buf: list[list[float] | None] = [None] * n_bodies
        dyn_list = sorted(active_dyn_indices)
        for idx in dyn_list:
            bd = bodies[idx]
            vel_buf[idx] = [float(bd.vel[0]), float(bd.vel[1]), float(bd.vel[2])]
            ang_buf[idx] = [float(bd.ang_vel[0]), float(bd.ang_vel[1]), float(bd.ang_vel[2])]

        zero_v = [0.0, 0.0, 0.0]
        imp_state = [[0.0, 0.0, 0.0] for _ in range(len(pgs_rows))]
        has_joints = len(joints) > 0

        # 2. 速度制約の逐次インパルス解決（PGS）
        for _ in range(self.velocity_iterations):
            for ri, row in enumerate(pgs_rows):
                (
                    _c, ai, bi, a_dyn, b_dyn, inv_ma, inv_mb,
                    rax, ray, raz, rbx, rby, rbz,
                    ia00, ia01, ia02, ia10, ia11, ia12, ia20, ia21, ia22,
                    ib00, ib01, ib02, ib10, ib11, ib12, ib20, ib21, ib22,
                    nx, ny, nz, t1x, t1y, t1z, t2x, t2y, t2z,
                    eff_n, eff_t1, eff_t2, mu_s, mu_d, target_bias,
                ) = row
                st = imp_state[ri]
                jn = st[0]
                jt1 = st[1]
                jt2 = st[2]

                va = vel_buf[ai] if a_dyn else zero_v
                wa = ang_buf[ai] if a_dyn else zero_v
                vb = vel_buf[bi] if b_dyn else zero_v
                wb = ang_buf[bi] if b_dyn else zero_v

                vax, vay, vaz = va[0], va[1], va[2]
                wax, way, waz = wa[0], wa[1], wa[2]
                vbx, vby, vbz = vb[0], vb[1], vb[2]
                wbx, wby, wbz = wb[0], wb[1], wb[2]

                # 法線方向インパルス（jn >= 0）
                dvx = (vbx + wby * rbz - wbz * rby) - (vax + way * raz - waz * ray)
                dvy = (vby + wbz * rbx - wbx * rbz) - (vay + waz * rax - wax * raz)
                dvz = (vbz + wbx * rby - wby * rbx) - (vaz + wax * ray - way * rax)
                vn = dvx * nx + dvy * ny + dvz * nz
                djn = (target_bias - vn) * eff_n
                new_jn = jn + djn
                if new_jn < 0.0:
                    new_jn = 0.0
                djn = new_jn - jn
                jn = new_jn

                if djn != 0.0:
                    jnx = djn * nx
                    jny = djn * ny
                    jnz = djn * nz
                    if a_dyn:
                        vax -= jnx * inv_ma
                        vay -= jny * inv_ma
                        vaz -= jnz * inv_ma
                        cx = raz * jny - ray * jnz
                        cy = rax * jnz - raz * jnx
                        cz = ray * jnx - rax * jny
                        wax += ia00 * cx + ia01 * cy + ia02 * cz
                        way += ia10 * cx + ia11 * cy + ia12 * cz
                        waz += ia20 * cx + ia21 * cy + ia22 * cz
                    if b_dyn:
                        vbx += jnx * inv_mb
                        vby += jny * inv_mb
                        vbz += jnz * inv_mb
                        cx = rby * jnz - rbz * jny
                        cy = rbz * jnx - rbx * jnz
                        cz = rbx * jny - rby * jnx
                        wbx += ib00 * cx + ib01 * cy + ib02 * cz
                        wby += ib10 * cx + ib11 * cy + ib12 * cz
                        wbz += ib20 * cx + ib21 * cy + ib22 * cz

                # 接線方向インパルス（クーロン静摩擦 / 動摩擦）
                if mu_s > 0.0 and jn > 0.0:
                    dvx = (vbx + wby * rbz - wbz * rby) - (vax + way * raz - waz * ray)
                    dvy = (vby + wbz * rbx - wbx * rbz) - (vay + waz * rax - wax * raz)
                    dvz = (vbz + wbx * rby - wby * rbx) - (vaz + wax * ray - way * rax)
                    vt1 = dvx * t1x + dvy * t1y + dvz * t1z
                    vt2 = dvx * t2x + dvy * t2y + dvz * t2z
                    new_jt1 = jt1 - vt1 * eff_t1
                    new_jt2 = jt2 - vt2 * eff_t2
                    jt_mag = _hypot(new_jt1, new_jt2)
                    max_static = mu_s * jn
                    if jt_mag > max_static and jt_mag > 1e-15:
                        # 滑り状態：動摩擦へ切り替え
                        scale = (mu_d * jn) / jt_mag
                        new_jt1 *= scale
                        new_jt2 *= scale
                    djt1 = new_jt1 - jt1
                    djt2 = new_jt2 - jt2
                    jt1 = new_jt1
                    jt2 = new_jt2
                    if djt1 != 0.0 or djt2 != 0.0:
                        jtx = djt1 * t1x + djt2 * t2x
                        jty = djt1 * t1y + djt2 * t2y
                        jtz = djt1 * t1z + djt2 * t2z
                        if a_dyn:
                            vax -= jtx * inv_ma
                            vay -= jty * inv_ma
                            vaz -= jtz * inv_ma
                            cx = raz * jty - ray * jtz
                            cy = rax * jtz - raz * jtx
                            cz = ray * jtx - rax * jty
                            wax += ia00 * cx + ia01 * cy + ia02 * cz
                            way += ia10 * cx + ia11 * cy + ia12 * cz
                            waz += ia20 * cx + ia21 * cy + ia22 * cz
                        if b_dyn:
                            vbx += jtx * inv_mb
                            vby += jty * inv_mb
                            vbz += jtz * inv_mb
                            cx = rby * jtz - rbz * jty
                            cy = rbz * jtx - rbx * jtz
                            cz = rbx * jty - rby * jtx
                            wbx += ib00 * cx + ib01 * cy + ib02 * cz
                            wby += ib10 * cx + ib11 * cy + ib12 * cz
                            wbz += ib20 * cx + ib21 * cy + ib22 * cz

                if a_dyn:
                    va[0] = vax
                    va[1] = vay
                    va[2] = vaz
                    wa[0] = wax
                    wa[1] = way
                    wa[2] = waz
                if b_dyn:
                    vb[0] = vbx
                    vb[1] = vby
                    vb[2] = vbz
                    wb[0] = wbx
                    wb[1] = wby
                    wb[2] = wbz
                st[0] = jn
                st[1] = jt1
                st[2] = jt2

            if has_joints:
                for idx in dyn_list:
                    bd = bodies[idx]
                    va = vel_buf[idx]
                    wa = ang_buf[idx]
                    bd.vel[0], bd.vel[1], bd.vel[2] = va[0], va[1], va[2]
                    bd.ang_vel[0], bd.ang_vel[1], bd.ang_vel[2] = wa[0], wa[1], wa[2]
                for j in joints:
                    j.solve_velocity()
                for idx in dyn_list:
                    bd = bodies[idx]
                    va = vel_buf[idx]
                    wa = ang_buf[idx]
                    va[0], va[1], va[2] = float(bd.vel[0]), float(bd.vel[1]), float(bd.vel[2])
                    wa[0], wa[1], wa[2] = float(bd.ang_vel[0]), float(bd.ang_vel[1]), float(bd.ang_vel[2])

        if not has_joints:
            for idx in dyn_list:
                bd = bodies[idx]
                va = vel_buf[idx]
                wa = ang_buf[idx]
                bd.vel[0], bd.vel[1], bd.vel[2] = va[0], va[1], va[2]
                bd.ang_vel[0], bd.ang_vel[1], bd.ang_vel[2] = wa[0], wa[1], wa[2]

        for ri, row in enumerate(pgs_rows):
            c = row[0]
            st = imp_state[ri]
            c.jn = st[0]
            c.jt1 = st[1]
            c.jt2 = st[2]

    def solve_positions(self, bodies: list, contacts: list[Contact], joints: list[Joint]):
        """ペア重み付き位置投影（複数接触点での過剰押し戻しを防ぎ、反発エネルギーを汚さず貫通を解消する）。"""
        # 同一ペア内の接触点数を数え、4点接触が4倍押し戻すのを防止
        pair_counts: dict[tuple[int, int], int] = {}
        for c in contacts:
            k = (c.a_idx, c.b_idx)
            pair_counts[k] = pair_counts.get(k, 0) + 1

        for _ in range(self.position_iterations):
            for c in contacts:
                a = bodies[c.a_idx]
                b = bodies[c.b_idx]
                if (a.is_static or a.sleeping) and (b.is_static or b.sleeping):
                    continue
                inv_m = a.inv_mass + b.inv_mass
                if inv_m < 1e-15:
                    continue
                pen = c.depth - self.slop
                if pen <= 0.0:
                    continue
                n_pts = pair_counts.get((c.a_idx, c.b_idx), 1)
                w_corr = self.pos_correction / max(self.position_iterations * n_pts, 1)
                corr = (pen * w_corr) / inv_m
                vec = corr * c.normal
                if not a.is_static:
                    a.pos -= vec * a.inv_mass
                if not b.is_static:
                    b.pos += vec * b.inv_mass
            for j in joints:
                j.solve_position()

    def update_sleep(self, bodies: list, dt: float, contacts: list[Contact] | None = None):
        if not self.sleep_enabled:
            return
        n = len(bodies)
        for b in bodies:
            if b.is_static or b.sleeping:
                continue
            v_len = float(np.linalg.norm(b.vel))
            w_len = float(np.linalg.norm(b.ang_vel))
            if v_len < self.sleep_lin_thresh and w_len < self.sleep_ang_thresh:
                b.sleep_timer += dt
            else:
                b.sleep_timer = 0.0

        # 接触アイランド単位でスリープ判定（スタック下部だけが先に寝て反動を起こすのを防ぐ）
        if contacts is None:
            for b in bodies:
                if not b.is_static and not b.sleeping and b.sleep_timer >= self.sleep_time:
                    b.sleeping = True
                    b.vel[:] = 0.0
                    b.ang_vel[:] = 0.0
            return

        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for c in contacts:
            a, b = bodies[c.a_idx], bodies[c.b_idx]
            if a.is_static or b.is_static:
                continue
            ra, rb = find(c.a_idx), find(c.b_idx)
            if ra != rb:
                parent[rb] = ra

        islands: dict[int, list[int]] = {}
        for i, b in enumerate(bodies):
            if b.is_static or b.sleeping:
                continue
            islands.setdefault(find(i), []).append(i)

        for members in islands.values():
            if all(bodies[i].sleep_timer >= self.sleep_time for i in members):
                for i in members:
                    bodies[i].sleeping = True
                    bodies[i].vel[:] = 0.0
                    bodies[i].ang_vel[:] = 0.0
