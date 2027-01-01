# Copyright (c) 2026 Lida
"""汎用建築ビルダー（D15 / ENG-27）。

任意の厚壁に対して矩形窓・床抜け扉・半円アーチ・尖頭アーチの開口部を
閉じた四角面ソリッド（内壁側面・まぐさ・窓台・外向き法線・UV・Part.quads 付き・自己交差0）として切り抜く。
また JSON 設計値から複数階・4面壁・切妻/寄棟/平屋根（軒付き）・床スラブ・柱・階段・手すりを一括組み立てする。

座標規約（世界座標準拠）:
- 単位は m、角度は度
- 壁ローカル座標: 横 X [-width/2, +width/2]、厚み Y [-thick/2, +thick/2]（正面外向き -Y）、高さ Z [0, height]
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .core.geom import Material, Part, lin, make, tris

_EPS = 1e-6
_MIN_WALL_MARGIN = 1e-3  # 壁端・開口間の最小余白 m
_OPEN_KINDS = ("window", "door", "arch", "pointed_arch")
_ROOF_TYPES = ("gable", "hip", "flat")
_SIDE_NAMES = ("front", "back", "left", "right")


def _as_color(c, fallback="#d8d2c7"):
    if c is None:
        return lin(fallback)
    if isinstance(c, str):
        return lin(c)
    arr = np.asarray(c, float)
    if arr.shape != (3,):
        raise ValueError(f"色指定は #RRGGBB または長さ3の配列にしてください: {c!r}")
    return arr


def _default_mat(name, color, *, world=True, alpha=1.0, rough=None, metal=0.0, ink=1.0):
    return Material(
        name=name,
        color=tuple(float(v) for v in _as_color(color)),
        role="world" if world else "cloth",
        world=world,
        alpha=alpha,
        rough=rough,
        metal=metal,
        ink=ink,
        shadow=(alpha >= 0.99),
    )


def _rotz(deg):
    a = math.radians(float(deg))
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], float)


def _transform(V, at=(0.0, 0.0, 0.0), yaw=0.0):
    V = np.asarray(V, float)
    if abs(yaw) > 1e-12:
        V = V @ _rotz(yaw).T
    return V + np.asarray(at, float)


def _dedup_sorted(vals, tol=1e-6):
    out = []
    for v in sorted(float(x) for x in vals):
        if not out or abs(v - out[-1]) > tol:
            out.append(v)
    return out


def _quad_uvs(pts):
    """4点の主軸に基づくメートル単位の平面投影 UV を返す。"""
    p = np.asarray(pts, float)
    n = np.cross(p[1] - p[0], p[2] - p[0])
    an = np.abs(n)
    if an[1] >= an[0] and an[1] >= an[2]:
        return p[:, [0, 2]]
    if an[0] >= an[2]:
        return p[:, [1, 2]]
    return p[:, [0, 1]]


class _QuadBuilder:
    """共有頂点（閉多様体・Part.quads）を保ちつつ、UV と外向き法線を整える四角面ビルダー。

    weld_by_shell=True のときは、box() / sweep_profile() ごとに独立した頂点シェルとして追加する。
    これにより面接触する複数の枠材・階段段・パラペット・屋根スラブ間で非多様体辺が一切発生しない。
    """

    def __init__(self, uv_scale=1.0, separate_shells=False):
        self._vmap = {}
        self.V = []
        self.Q = []
        self.uv_scale = float(uv_scale)
        self.separate_shells = bool(separate_shells)
        self._shell_id = 0

    def new_shell(self):
        self._shell_id += 1

    def v(self, x, y, z, shell=None):
        sh = self._shell_id if shell is None else shell
        k = (sh, round(float(x) * 1e6), round(float(y) * 1e6), round(float(z) * 1e6))
        idx = self._vmap.get(k)
        if idx is None:
            idx = len(self.V)
            self._vmap[k] = idx
            self.V.append((float(x), float(y), float(z)))
        return idx

    def quad(self, p0, p1, p2, p3):
        pts = [p0, p1, p2, p3]
        idx = [self.v(*p) for p in pts]
        # 連続する同一点を除去して 3 点（三角）または 4 点（四角）で追加
        uniq = []
        for i in idx:
            if not uniq or uniq[-1] != i:
                uniq.append(i)
        if len(uniq) > 1 and uniq[0] == uniq[-1]:
            uniq.pop()
        if len(uniq) < 3 or len(set(uniq)) != len(uniq):
            return
        self.Q.append(uniq)

    def face(self, pts):
        idx = [self.v(*p) for p in pts]
        uniq = []
        for i in idx:
            if not uniq or uniq[-1] != i:
                uniq.append(i)
        if len(uniq) > 1 and uniq[0] == uniq[-1]:
            uniq.pop()
        if len(uniq) < 3 or len(set(uniq)) != len(uniq):
            return
        self.Q.append(uniq)

    def box(self, lo, hi, at=(0.0, 0.0, 0.0), yaw=0.0):
        x0, y0, z0 = (float(v) for v in lo)
        x1, y1, z1 = (float(v) for v in hi)
        if x1 <= x0 + _EPS or y1 <= y0 + _EPS or z1 <= z0 + _EPS:
            return
        if self.separate_shells:
            self.new_shell()
        pts = _transform([
            (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
            (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
        ], at, yaw)
        for a, b, c, d in (
            (0, 1, 5, 4),  # -Y 外向き
            (2, 3, 7, 6),  # +Y
            (3, 0, 4, 7),  # -X
            (1, 2, 6, 5),  # +X
            (0, 3, 2, 1),  # -Z
            (4, 5, 6, 7),  # +Z
        ):
            self.quad(pts[a], pts[b], pts[c], pts[d])

    def sweep_profile(self, rings):
        """閉じた四角断面の列 rings (m, 4, 3) を閉ソリッドの四角面として追加する。"""
        m = len(rings)
        if m < 2:
            return
        if self.separate_shells:
            self.new_shell()
        for i in range(m - 1):
            r0, r1 = rings[i], rings[i + 1]
            for k in range(4):
                nk = (k + 1) % 4
                self.quad(r0[k], r0[nk], r1[nk], r1[k])
        # 両端キャップ
        self.quad(rings[0][3], rings[0][2], rings[0][1], rings[0][0])
        self.quad(rings[-1][0], rings[-1][1], rings[-1][2], rings[-1][3])

    def to_part(self, name, mat, at=(0.0, 0.0, 0.0), yaw=0.0):
        if not self.Q:
            return None
        V = _transform(np.asarray(self.V, float), at, yaw)
        if all(len(f) == 4 for f in self.Q):
            Q = np.asarray(self.Q, np.int64)
        else:
            Q = [list(f) for f in self.Q]
        p = make(name, V, Q, [mat], orient=True)
        # 共有頂点上の UV（ボックス投影：法線の主軸でメートル単位）
        T = p.T
        fn = np.cross(p.V[T[:, 1]] - p.V[T[:, 0]], p.V[T[:, 2]] - p.V[T[:, 0]])
        vn = np.zeros_like(p.V)
        for k in range(3):
            np.add.at(vn, T[:, k], fn)
        av = np.abs(vn)
        uv = np.zeros((len(p.V), 2), float)
        m_y = (av[:, 1] >= av[:, 0]) & (av[:, 1] >= av[:, 2])
        m_x = (~m_y) & (av[:, 0] >= av[:, 2])
        m_z = (~m_y) & (~m_x)
        uv[m_y] = p.V[m_y][:, [0, 2]] * self.uv_scale
        uv[m_x] = p.V[m_x][:, [1, 2]] * self.uv_scale
        uv[m_z] = p.V[m_z][:, [0, 1]] * self.uv_scale
        p.uv = uv
        return p


def shade_sharp(part, angle=38.0):
    """元の閉多様体 Part を変更せず、指定折れ角以上で法線分離した描画用 Part を返す。"""
    from .world.mesh import smooth_split
    V2, T2, src = smooth_split(part.V, part.T, angle)
    mat_out = part.mat if len(part.mat) == len(T2) else np.zeros(len(T2), int)
    uv = None if part.uv is None else part.uv[src]
    # 頂点ごとの法線分離を維持するため weld を各頂点固有にする
    return Part(
        part.name, V2, T2, list(part.mats), mat=mat_out,
        uv=uv, weld=np.arange(len(V2), dtype=np.int64),
        quads=None,
    )


def _normalize_opening(op, width, height, arch_segs):
    if not isinstance(op, dict):
        raise ValueError(f"開口部は辞書で指定してください: {op!r}")
    kind = op.get("kind")
    if kind not in _OPEN_KINDS:
        raise ValueError(f"未知の開口部種別です: {kind!r}（使用可能: {', '.join(_OPEN_KINDS)}）")
    for key in ("x", "w", "h"):
        if key not in op:
            raise ValueError(f"開口部に必須キー {key!r} がありません: {op!r}")

    x = float(op["x"])
    w = float(op["w"])
    h = float(op["h"])
    if w <= 0 or h <= 0:
        raise ValueError(f"開口部の幅・高さは正にしてください: w={w}, h={h}")

    if "z0" in op and "z" in op and abs(float(op["z0"]) - float(op["z"])) > _EPS:
        raise ValueError(f"開口部の z と z0 が一致しません: z={op['z']}, z0={op['z0']}")
    if kind == "door":
        z0 = float(op.get("z0", op.get("z", 0.0)))
        if abs(z0) > _EPS:
            raise ValueError(f"扉は床（z0=0）まで抜く必要があります: z0={z0}")
        z0 = 0.0
    else:
        if "z0" in op:
            z0 = float(op["z0"])
        elif "z" in op:
            z0 = float(op["z"])
        elif kind in ("arch", "pointed_arch"):
            z0 = 0.0
        else:
            raise ValueError(f"窓開口部には下端高さ z（または z0）が必要です: {op!r}")

    x0, x1 = x - w * 0.5, x + w * 0.5
    z1 = z0 + h

    if x0 <= -width * 0.5 + _MIN_WALL_MARGIN or x1 >= width * 0.5 - _MIN_WALL_MARGIN:
        raise ValueError(f"開口部が壁の横幅をはみ出しています: [{x0:.3f}, {x1:.3f}] vs 壁 [{-width*0.5:.3f}, {width*0.5:.3f}]")
    if z0 < -_EPS:
        raise ValueError(f"開口部の下端が床より下です: z0={z0:.3f}")
    if z1 >= height - _MIN_WALL_MARGIN:
        raise ValueError(f"開口部の上端が壁高さをはみ出しています: z1={z1:.3f} vs height={height:.3f}")

    segs = int(op.get("arch_segs", arch_segs))
    if segs < 4:
        raise ValueError(f"arch_segs は 4 以上にしてください: {segs}")
    # 対称かつ頂点 x=center を必ず含めるため偶数にする
    if segs % 2 == 1:
        segs += 1

    z_spring = z1
    rise = 0.0
    R = 0.0
    if kind == "arch":
        r = w * 0.5
        if "arch_spring" in op:
            z_spring = float(op["arch_spring"])
            rise = z1 - z_spring
        else:
            rise = r
            z_spring = z1 - rise
        if abs(rise - r) > 1e-4:
            # 楕円ではなく半円を基本とする（明示 rise != r は半円不整合として弾くか r に揃える）
            if rise < r - 1e-4:
                raise ValueError(f"半円アーチの高さが不足しています: rise={rise:.3f} < w/2={r:.3f}")
            raise ValueError(f"半円アーチは arch_spring = z0 + h - w/2 ({z1 - r:.3f}) を満たす必要があります")
        if z_spring < z0 - _EPS:
            raise ValueError(f"半円アーチには h > w/2 が必要です: h={h:.3f}, w={w:.3f}")
        z_spring = max(z_spring, z0)
        R = r
    elif kind == "pointed_arch":
        r = w * 0.5
        if "arch_spring" in op:
            z_spring = float(op["arch_spring"])
            rise = z1 - z_spring
        else:
            rise = min(h * 0.55, w * 0.75)
            if rise <= r + 0.02:
                rise = min(h, r + 0.15 * w)
            z_spring = z1 - rise
        if rise <= r + 1e-3:
            raise ValueError(f"尖頭アーチにはアーチ部高さ rise > w/2 ({r:.3f}) が必要です: rise={rise:.3f}")
        if z_spring < z0 - _EPS:
            raise ValueError(f"尖頭アーチの高さが不足しています: h={h:.3f}, w={w:.3f}")
        z_spring = max(z_spring, z0)
        R = (rise * rise + r * r) / w

    def arch_z(xv):
        if kind not in ("arch", "pointed_arch"):
            return z1
        u = float(xv) - x
        if abs(u) >= w * 0.5 - 1e-12:
            return z_spring
        if kind == "arch":
            r = w * 0.5
            return z_spring + math.sqrt(max(r * r - u * u, 0.0))
        # pointed_arch: 左右対称の2円弧（左半分の中心は +cx, 右半分の中心は -cx）
        cx = R - w * 0.5
        dx = (abs(u) + cx)
        return z_spring + math.sqrt(max(R * R - dx * dx, 0.0))

    def arch_xs():
        if kind not in ("arch", "pointed_arch"):
            return [x0, x1]
        if kind == "arch":
            # 角度等分で曲線が滑らかな X 分割を作る（必ず中央 x を含む）
            th = np.linspace(math.pi, 0.0, segs + 1)
            return [x + (w * 0.5) * math.cos(t) for t in th]
        # pointed_arch: 左半分と右半分で円弧の角度等分
        half = segs // 2
        cx = R - w * 0.5
        th_top = math.acos(np.clip(cx / R, -1.0, 1.0))
        left_th = np.linspace(0.0, th_top, half + 1)
        left_x = [x + (cx - R * math.cos(t)) for t in left_th]
        right_x = [2.0 * x - vx for vx in reversed(left_x[:-1])]
        return left_x + right_x

    def arch_xs_at_z(zv):
        """水平線 z=zv とアーチ曲線の交点 X 座標（0〜2点）を返す。"""
        if kind not in ("arch", "pointed_arch"):
            return []
        dz = float(zv) - z_spring
        if dz <= 1e-6 or dz >= rise - 1e-6:
            return []
        val = R * R - dz * dz
        if val <= 0.0:
            return []
        if kind == "arch":
            dx = math.sqrt(val)
            return [x - dx, x + dx]
        cx = R - w * 0.5
        dx = math.sqrt(val) - cx
        if dx <= 1e-6:
            return []
        return [x - dx, x + dx]

    mull = op.get("mullions")
    if mull is None:
        mull = (1, 1) if kind == "window" else (0, 0)
    elif len(mull) != 2 or int(mull[0]) < 0 or int(mull[1]) < 0:
        raise ValueError(f"mullions は [縦本数, 横本数] の非負整数で指定してください: {mull!r}")
    else:
        mull = (int(mull[0]), int(mull[1]))

    is_window_like = (kind == "window") or (kind in ("arch", "pointed_arch") and z0 > _EPS)
    return {
        "kind": kind,
        "x": x, "x0": x0, "x1": x1,
        "z0": z0, "z1": z1, "w": w, "h": h,
        "z_spring": z_spring, "rise": rise, "R": R,
        "segs": segs,
        "arch_z": arch_z,
        "arch_xs": arch_xs(),
        "arch_xs_at_z": arch_xs_at_z,
        "frame": op.get("frame", None),
        "glass": op.get("glass", None),
        "sill": bool(op.get("sill", is_window_like)),
        "is_window_like": is_window_like,
        "mullions": mull,
        "frame_w": float(op.get("frame_w", 0.06)),
        "frame_d": float(op.get("frame_d", 0.0)),
        "sill_proj": float(op.get("sill_proj", 0.06)),
    }


def _check_opening_overlaps(ops):
    for i in range(len(ops)):
        a = ops[i]
        for j in range(i + 1, len(ops)):
            b = ops[j]
            x_ov = (a["x0"] < b["x1"] + _MIN_WALL_MARGIN) and (b["x0"] < a["x1"] + _MIN_WALL_MARGIN)
            z_ov = (a["z0"] < b["z1"] + _MIN_WALL_MARGIN) and (b["z0"] < a["z1"] + _MIN_WALL_MARGIN)
            if x_ov and z_ov:
                raise ValueError(
                    f"開口部 {i} ({a['kind']} x={a['x']:.2f}, z={a['z0']:.2f}) と "
                    f"開口部 {j} ({b['kind']} x={b['x']:.2f}, z={b['z0']:.2f}) が重なっているか近すぎます"
                )


def _add_opening_frame_and_glass(op, thick, use_frame, use_glass, qb_frame, qb_glass):
    x0, x1 = op["x0"], op["x1"]
    z0, z1 = op["z0"], op["z1"]
    zs = op["z_spring"]
    fw = min(op["frame_w"], op["w"] * 0.25, op["h"] * 0.25)
    fd = op["frame_d"] if op["frame_d"] > 0 else min(thick + 0.04, thick * 1.25)
    y0, y1 = -fd * 0.5, fd * 0.5

    if use_frame:
        # 縦枠（左右）。窓なら下枠と上枠の内側、扉なら床 z0 から spring（矩形なら z1 - fw）まで
        top_jamb = zs if op["kind"] in ("arch", "pointed_arch") else (z1 - fw)
        bot_jamb = (z0 + fw) if op["is_window_like"] else z0
        if top_jamb > bot_jamb + _EPS:
            qb_frame.box((x0, y0, bot_jamb), (x0 + fw, y1, top_jamb))
            qb_frame.box((x1 - fw, y0, bot_jamb), (x1, y1, top_jamb))
        # 下枠・窓台（窓・アーチ窓のみ）
        if op["is_window_like"]:
            qb_frame.box((x0, y0, z0), (x1, y1, z0 + fw))
            if op["sill"]:
                sill_h = min(0.055, max(0.03, fw * 0.85))
                qb_frame.box(
                    (x0 - 0.05, -thick * 0.5 - op["sill_proj"], z0 - sill_h),
                    (x1 + 0.05, thick * 0.5 + 0.02, z0),
                )
        # 上枠（矩形開口）またはアーチ枠（曲線開口）
        if op["kind"] in ("window", "door"):
            qb_frame.box((x0, y0, z1 - fw), (x1, y1, z1))
        else:
            axs = op["arch_xs"]
            pts_c = np.array([(vx, op["arch_z"](vx)) for vx in axs], float)
            # 内側向き法線で枠幅 fw 分のオフセットリングを作る
            tang = np.zeros_like(pts_c)
            tang[1:-1] = pts_c[2:] - pts_c[:-2]
            tang[0] = pts_c[1] - pts_c[0]
            tang[-1] = pts_c[-1] - pts_c[-2]
            tlen = np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-12)
            tang /= tlen
            # 進行方向 x0 -> x1 に対して右回り（内側向き・下向き）
            inward = np.c_[tang[:, 1], -tang[:, 0]]
            # 尖頭アーチ頂点の自己交差を避けるため、内側頂点は中央 x に留める
            rings = []
            for k, (vx, vz) in enumerate(pts_c):
                ix, iz = vx + inward[k, 0] * fw, vz + inward[k, 1] * fw
                if op["kind"] == "pointed_arch":
                    if k == len(pts_c) // 2:
                        ix = op["x"]
                        iz = vz - fw
                    elif k < len(pts_c) // 2:
                        ix = min(ix, op["x"] - 1e-4)
                    else:
                        ix = max(ix, op["x"] + 1e-4)
                rings.append(np.array([
                    (vx, y0, vz),
                    (vx, y1, vz),
                    (ix, y1, iz),
                    (ix, y0, iz),
                ], float))
            qb_frame.sweep_profile(rings)

        # 桟（mullions）: 矩形範囲内に縦横の細い角材（互いに交差を避け分割配置）
        nx, nz = op["mullions"]
        if nx > 0 or nz > 0:
            mw = min(0.032, fw * 0.65)
            md = min(0.04, thick * 0.35)
            ix0, ix1 = x0 + fw, x1 - fw
            iz0 = (z0 + fw) if op["is_window_like"] else z0
            iz1 = (zs if op["kind"] in ("arch", "pointed_arch") else (z1 - fw))
            if ix1 > ix0 + mw and iz1 > iz0 + mw:
                xs_m = [ix0 + (ix1 - ix0) * (i + 1) / (nx + 1) for i in range(nx)]
                zs_m = [iz0 + (iz1 - iz0) * (j + 1) / (nz + 1) for j in range(nz)]
                for mx in xs_m:
                    qb_frame.box((mx - mw * 0.5, -md * 0.5, iz0), (mx + mw * 0.5, md * 0.5, iz1))
                x_cuts = [ix0] + [mx - mw * 0.5 for mx in xs_m]
                x_ends = [mx + mw * 0.5 for mx in xs_m] + [ix1]
                for mz in zs_m:
                    for seg_a, seg_b in zip([ix0] + [mx + mw * 0.5 for mx in xs_m], [mx - mw * 0.5 for mx in xs_m] + [ix1]):
                        if seg_b > seg_a + _EPS:
                            qb_frame.box((seg_a, -md * 0.5, mz - mw * 0.5), (seg_b, md * 0.5, mz + mw * 0.5))

    if use_glass:
        gt = 0.012
        gy0, gy1 = -gt * 0.5, gt * 0.5
        gx0, gx1 = x0 + (fw if use_frame else 0.0), x1 - (fw if use_frame else 0.0)
        gz0 = z0 + (fw if (use_frame and op["is_window_like"]) else 0.0)
        if gx1 <= gx0 + _EPS:
            return
        if op["kind"] in ("window", "door"):
            gz1 = z1 - (fw if use_frame else 0.0)
            if gz1 > gz0 + _EPS:
                qb_glass.box((gx0, gy0, gz0), (gx1, gy1, gz1))
        else:
            # アーチ型ガラス（垂直スライスでアーチ下まで詰める閉ソリッド）
            # ガラス自体は枠の開口領域に収める
            axs = op["arch_xs"]
            xs_in = [v for v in axs if gx0 + 1e-4 < v < gx1 - 1e-4]
            gxs = [gx0] + xs_in + [gx1]
            g_off = (fw if use_frame else 0.0)
            for i in range(len(gxs) - 1):
                xa, xb = gxs[i], gxs[i + 1]
                za = max(gz0, op["arch_z"](xa) - g_off * 0.9)
                zb = max(gz0, op["arch_z"](xb) - g_off * 0.9)
                if max(za, zb) <= gz0 + 1e-4:
                    continue
                qb_glass.quad((xa, gy0, gz0), (xb, gy0, gz0), (xb, gy0, zb), (xa, gy0, za))
                qb_glass.quad((xb, gy1, gz0), (xa, gy1, gz0), (xa, gy1, za), (xb, gy1, zb))
                qb_glass.quad((xa, gy0, za), (xb, gy0, zb), (xb, gy1, zb), (xa, gy1, za))
                qb_glass.quad((xb, gy0, gz0), (xa, gy0, gz0), (xa, gy1, gz0), (xb, gy1, gz0))
                if i == 0 and za > gz0 + 1e-4:
                    qb_glass.quad((xa, gy1, gz0), (xa, gy0, gz0), (xa, gy0, za), (xa, gy1, za))
                if i == len(gxs) - 2 and zb > gz0 + 1e-4:
                    qb_glass.quad((xb, gy0, gz0), (xb, gy1, gz0), (xb, gy1, zb), (xb, gy0, zb))


def wall(
    width,
    height,
    thick,
    openings=(),
    *,
    frame=True,
    glass=True,
    mat=None,
    frame_mat=None,
    glass_mat=None,
    name="壁",
    at=(0.0, 0.0, 0.0),
    yaw=0.0,
    arch_segs=16,
    world=True,
):
    """厚壁に複数の開口部（矩形窓・床抜け扉・半円/尖頭アーチ）を切り抜き、部品一覧 [Part] を返す。

    先頭要素が壁本体（閉多様体・Part.quads 正本・外向き法線・UV付き・自己交差0）。
    frame=True なら枠・窓台・桟、glass=True ならガラス板を別 Part として後ろに追加する。
    """
    W, H, T = float(width), float(height), float(thick)
    if W <= 0 or H <= 0 or T <= 0:
        raise ValueError(f"壁の幅・高さ・厚みは正にしてください: W={W}, H={H}, T={T}")

    ops = [_normalize_opening(op, W, H, arch_segs) for op in (openings or ())]
    _check_opening_overlaps(ops)

    # Z 分割点：壁上下＋矩形開口の上下＋アーチ開口の z0, z_spring
    # アーチの頂上 z1 は台形の退化を避けるため、少し上の既存または追加ライン z_ceil に接続する
    z_base = [0.0, H]
    for op in ops:
        z_base.append(op["z0"])
        if op["kind"] in ("window", "door"):
            z_base.append(op["z1"])
        else:
            z_base.append(op["z_spring"])
    zs = _dedup_sorted(z_base, tol=1e-6)

    # アーチ開口ごとに z_ceil を確定する（z1 より明確に上のラインを用意して退化をゼロにする）
    arch_ceil_adds = []
    for op in ops:
        if op["kind"] in ("arch", "pointed_arch"):
            above = [z for z in zs if z > op["z1"] + _MIN_WALL_MARGIN]
            if not above:
                raise ValueError(f"アーチ開口の上部に余白がありません: z1={op['z1']:.3f}, H={H:.3f}")
            z_ab = min(above)
            if z_ab - op["z1"] > 0.16:
                arch_ceil_adds.append(op["z1"] + 0.08)
    zs = _dedup_sorted(zs + arch_ceil_adds, tol=1e-6)

    # X 分割点：壁両端＋各開口部の左右端＋アーチ曲線の分割点＋水平線 zs とアーチ曲線の交点
    # 交点を加えることで曲線がバンドの水平線を斜めにまたがず、T字接続が数学的にゼロになる
    x_raw = [-W * 0.5, W * 0.5]
    for op in ops:
        x_raw.extend(op["arch_xs"])
        if op["kind"] in ("arch", "pointed_arch"):
            for zv in zs:
                x_raw.extend(op["arch_xs_at_z"](zv))
    xs = _dedup_sorted(x_raw, tol=1e-6)

    # アーチ帯の割り当て：各セルの下端高さを bot_z_override に記録する
    nx, nz = len(xs) - 1, len(zs) - 1
    solid = np.ones((nx, nz), dtype=bool)
    bot_z_override = {}
    for op in ops:
        ixs = [i for i in range(nx) if 0.5 * (xs[i] + xs[i + 1]) > op["x0"] and 0.5 * (xs[i] + xs[i + 1]) < op["x1"]]
        if op["kind"] in ("window", "door"):
            for i in ixs:
                for j in range(nz):
                    zc = 0.5 * (zs[j] + zs[j + 1])
                    if op["z0"] < zc < op["z1"]:
                        solid[i, j] = False
        else:
            for i in ixs:
                for j in range(nz):
                    zc = 0.5 * (zs[j] + zs[j + 1])
                    if op["z0"] < zc < op["z_spring"]:
                        solid[i, j] = False
            j_arch = next((j for j in range(nz) if abs(zs[j] - op["z_spring"]) < 1e-5), None)
            if j_arch is None:
                raise ValueError(f"内部エラー: z_spring={op['z_spring']} の Z 帯が見つかりません")
            j_ceil = next((j for j in range(j_arch, nz) if zs[j + 1] > op["z1"] + _MIN_WALL_MARGIN), None)
            if j_ceil is None:
                raise ValueError(f"アーチ上部のまぐさ帯が確保できません: z1={op['z1']:.3f}, H={H:.3f}")
            for i in ixs:
                xa, xb = xs[i], xs[i + 1]
                za, zb = op["arch_z"](xa), op["arch_z"](xb)
                for j in range(j_arch, j_ceil + 1):
                    zl, zh = zs[j], zs[j + 1]
                    # 交点 xs のおかげで、曲線はバンド [zl, zh] を斜めに横切らない
                    if max(za, zb) <= zl + 1e-6:
                        continue  # 完全に壁
                    if min(za, zb) >= zh - 1e-6:
                        solid[i, j] = False  # 完全に開口
                    else:
                        # 曲線がこのバンド内を通る（端が zl または zh にちょうど触れても良い）
                        za_c = zl if abs(za - zl) <= 1e-6 else (zh if abs(za - zh) <= 1e-6 else za)
                        zb_c = zl if abs(zb - zl) <= 1e-6 else (zh if abs(zb - zh) <= 1e-6 else zb)
                        bot_z_override[(i, j)] = (za_c, zb_c)

    def cell_corners(i, j):
        x0, x1 = xs[i], xs[i + 1]
        zl, zh = zs[j], zs[j + 1]
        z00, z10 = bot_z_override.get((i, j), (zl, zl))
        return x0, x1, z00, z10, zh, zh

    qb = _QuadBuilder(uv_scale=0.5, separate_shells=False)
    hf = T * 0.5
    for i in range(nx):
        for j in range(nz):
            if not solid[i, j]:
                continue
            x0, x1, z00, z10, z11, z01 = cell_corners(i, j)
            # 前面 (-Y) と後面 (+Y)（端が三角に接する所も自動的に 3 点面として閉じる）
            qb.quad((x0, -hf, z00), (x1, -hf, z10), (x1, -hf, z11), (x0, -hf, z01))
            qb.quad((x1, hf, z10), (x0, hf, z00), (x0, hf, z01), (x1, hf, z11))

            # 左側面 (-X)
            if z01 > z00 + 1e-6:
                if i == 0 or not solid[i - 1, j]:
                    qb.quad((x0, hf, z00), (x0, -hf, z00), (x0, -hf, z01), (x0, hf, z01))
                else:
                    _, _, _, nzL, _, _ = cell_corners(i - 1, j)
                    if nzL > z00 + 1e-6:
                        qb.quad((x0, hf, z00), (x0, -hf, z00), (x0, -hf, nzL), (x0, hf, nzL))
            # 右側面 (+X)
            if z11 > z10 + 1e-6:
                if i == nx - 1 or not solid[i + 1, j]:
                    qb.quad((x1, -hf, z10), (x1, hf, z10), (x1, hf, z11), (x1, -hf, z11))
                else:
                    _, _, nzR, _, _, _ = cell_corners(i + 1, j)
                    if nzR > z10 + 1e-6:
                        qb.quad((x1, -hf, z10), (x1, hf, z10), (x1, hf, nzR), (x1, -hf, nzR))
            # 下面 (-Z) / アーチソフィット
            # 曲線がバンド内を通るとき、底の隣セルは必ず空（または端で曲線と一致しない）
            bot_covered = (j > 0 and solid[i, j - 1] and abs(z00 - zs[j]) <= 1e-6 and abs(z10 - zs[j]) <= 1e-6)
            if not bot_covered:
                qb.quad((x0, hf, z00), (x1, hf, z10), (x1, -hf, z10), (x0, -hf, z00))
            # 上面 (+Z)：上セルが壁であってもアーチ曲線で底が上がっていれば露出する
            if j < nz - 1 and solid[i, j + 1]:
                _, _, nz00, nz10, _, _ = cell_corners(i, j + 1)
                top_covered = (abs(nz00 - z01) <= 1e-6 and abs(nz10 - z11) <= 1e-6)
            else:
                top_covered = False
            if not top_covered:
                qb.quad((x0, -hf, z01), (x1, -hf, z11), (x1, hf, z11), (x0, hf, z01))

    w_mat = mat if mat is not None else _default_mat(f"{name}.wall", "#e6dfd2", world=world, rough=0.9)
    f_mat = frame_mat if frame_mat is not None else _default_mat(f"{name}.frame", "#6c4e37", world=world, rough=0.75)
    g_mat = glass_mat if glass_mat is not None else _default_mat(f"{name}.glass", "#93bfd9", world=world, alpha=0.32, rough=0.06, ink=0.0)

    parts = []
    wall_part = qb.to_part(name, w_mat, at=at, yaw=yaw)
    if wall_part is not None:
        parts.append(wall_part)

    qb_frame = _QuadBuilder(uv_scale=1.0, separate_shells=True)
    qb_glass = _QuadBuilder(uv_scale=1.0, separate_shells=True)
    for op in ops:
        use_f = frame if op["frame"] is None else bool(op["frame"])
        default_g = glass and op["is_window_like"]
        use_g = default_g if op["glass"] is None else bool(op["glass"])
        _add_opening_frame_and_glass(op, T, use_f, use_g, qb_frame, qb_glass)

    fp = qb_frame.to_part(f"{name}.枠", f_mat, at=at, yaw=yaw)
    if fp is not None:
        parts.append(fp)
    gp = qb_glass.to_part(f"{name}.ガラス", g_mat, at=at, yaw=yaw)
    if gp is not None:
        parts.append(gp)
    return parts


def _gable_roof(qb_roof, qb_trim, W, D, z_base, rise, eave, thick, ridge_axis="x"):
    """切妻屋根（軒付き・厚みあり・閉多様体四角面）。"""
    if rise <= 0 or eave < 0 or thick <= 0:
        raise ValueError(f"切妻屋根の寸法が不正です: rise={rise}, eave={eave}, thick={thick}")
    if ridge_axis == "y":
        # 90度回転して X 棟と同じ式を使い、後で戻す
        hw, hd = D * 0.5, W * 0.5
        rot = 90.0
    else:
        hw, hd = W * 0.5, D * 0.5
        rot = 0.0
    hx = hw + eave
    hy = hd + eave
    # 勾配に沿う法線方向厚み
    slope_len = math.hypot(hd, rise)
    z_eave = z_base - rise * (eave / max(hd, _EPS))
    nz = hd / slope_len
    ny = rise / slope_len
    for sgn in (-1.0, 1.0):
        # sgn=-1: -Y 側斜面, sgn=+1: +Y 側斜面
        p_ridge_b = (0.0, 0.0, z_base + rise)
        p_eave_b = (0.0, sgn * hy, z_eave)
        # 上面は法線 (+sgn*ny, +nz) へ thick オフセット
        off = np.array([0.0, sgn * ny * thick, nz * thick])
        x0, x1 = -hx, hx
        # 8頂点の閉じた勾配スラブ
        b0 = np.array([x0, p_eave_b[1], p_eave_b[2]])
        b1 = np.array([x1, p_eave_b[1], p_eave_b[2]])
        b2 = np.array([x1, p_ridge_b[1], p_ridge_b[2]])
        b3 = np.array([x0, p_ridge_b[1], p_ridge_b[2]])
        t0, t1, t2, t3 = b0 + off, b1 + off, b2 + off, b3 + off
        # 棟で左右スラブの上端が食い込まないよう y=0 にクランプ
        t2[1] = 0.0
        t3[1] = 0.0
        b2[1] = 0.0
        b3[1] = 0.0
        t2[2] = z_base + rise + thick / max(nz, 0.25)
        t3[2] = t2[2]
        verts = _transform(np.array([b0, b1, b2, b3, t0, t1, t2, t3], float), (0, 0, 0), rot)
        if qb_roof.separate_shells:
            qb_roof.new_shell()
        for a, b, c, d in (
            (4, 5, 6, 7),
            (3, 2, 1, 0),
            (0, 1, 5, 4),
            (2, 3, 7, 6),
            (0, 4, 7, 3),
            (1, 2, 6, 5),
        ):
            qb_roof.quad(verts[a], verts[b], verts[c], verts[d])
    # 棟瓦（中央キャップ）
    qb_trim.box(
        (-hx - 0.02, -0.09, z_base + rise + thick / max(nz, 0.25) - 0.04),
        (hx + 0.02, 0.09, z_base + rise + thick / max(nz, 0.25) + 0.08),
        yaw=rot,
    )


def _gable_walls(qb_wall, W, D, T, z_base, rise, ridge_axis="x"):
    """切妻の妻壁（両端の三角形を四角面相当の薄壁ではなく、閉ソリッド三角柱として構築）。"""
    if ridge_axis == "y":
        hw, hd, rot = D * 0.5, W * 0.5, 90.0
    else:
        hw, hd, rot = W * 0.5, D * 0.5, 0.0
    # 妻壁は外壁面に沿って内側に厚み T
    # 退化四角面を避けるため、頂点 y=0 を含む 5 角形の代わりに 3 頂点三角面を閉ソリッドで返す
    V_all, F_all = [], []
    off = 0
    for sgn in (-1.0, 1.0):
        xo = sgn * hw
        xi = sgn * (hw - T)
        xa, xb = (xi, xo) if sgn > 0 else (xo, xi)
        pts = _transform([
            (xa, -hd, z_base), (xa, hd, z_base), (xa, 0.0, z_base + rise),
            (xb, -hd, z_base), (xb, hd, z_base), (xb, 0.0, z_base + rise),
        ], (0, 0, 0), rot)
        V_all.append(pts)
        F_all.extend([
            [off + 0, off + 2, off + 1],
            [off + 3, off + 4, off + 5],
            [off + 0, off + 1, off + 4, off + 3],
            [off + 1, off + 2, off + 5, off + 4],
            [off + 2, off + 0, off + 3, off + 5],
        ])
        off += 6
    return np.concatenate(V_all, 0), F_all


def _hip_roof(qb_roof, qb_trim, W, D, z_base, rise, eave, thick):
    """寄棟屋根（軒付き・厚みあり・閉多様体）。"""
    if rise <= 0 or eave < 0 or thick <= 0:
        raise ValueError(f"寄棟屋根の寸法が不正です: rise={rise}, eave={eave}, thick={thick}")
    hx, hy = W * 0.5 + eave, D * 0.5 + eave
    if W >= D:
        rl = max((W - D) * 0.5, 0.15)
        r0 = np.array([-rl, 0.0, z_base + rise])
        r1 = np.array([rl, 0.0, z_base + rise])
        tr0 = r0 + [0, 0, thick]
        tr1 = r1 + [0, 0, thick]
        rot = 0.0
    else:
        rl = max((D - W) * 0.5, 0.15)
        r0 = np.array([0.0, -rl, z_base + rise])
        r1 = np.array([0.0, rl, z_base + rise])
        tr0 = r0 + [0, 0, thick]
        tr1 = r1 + [0, 0, thick]
        rot = 90.0
        hx, hy = hy, hx
        r0 = _rotz(-90) @ r0
        r1 = _rotz(-90) @ r1
        tr0 = _rotz(-90) @ tr0
        tr1 = _rotz(-90) @ tr1

    c0 = np.array([-hx, -hy, z_base])
    c1 = np.array([hx, -hy, z_base])
    c2 = np.array([hx, hy, z_base])
    c3 = np.array([-hx, hy, z_base])
    tc0, tc1, tc2, tc3 = c0 + [0, 0, thick], c1 + [0, 0, thick], c2 + [0, 0, thick], c3 + [0, 0, thick]
    pts = _transform(np.array([c0, c1, c2, c3, r0, r1, tc0, tc1, tc2, tc3, tr0, tr1], float), (0, 0, 0), rot)
    # 寄棟4面＋底面＋軒側4面（台形＋三角形の閉ソリッド）
    F = [
        [0, 3, 2, 1],            # 底面（軒裏＋天井）
        [0, 1, 7, 6],            # 軒側面
        [1, 2, 8, 7],
        [2, 3, 9, 8],
        [3, 0, 6, 9],
        [6, 7, 11, 10],          # 前勾配（台形）
        [8, 9, 10, 11],          # 後勾配（台形）
        [7, 8, 11],              # 右寄棟（三角）
        [9, 6, 10],              # 左寄棟（三角）
    ]
    return pts, F


def _flat_roof(qb_roof, qb_wall, W, D, z_base, eave, thick, parapet=0.25):
    """平屋根（軒付きスラブ＋任意パラペット）。"""
    if eave < 0 or thick <= 0 or parapet < 0:
        raise ValueError(f"平屋根の寸法が不正です: eave={eave}, thick={thick}, parapet={parapet}")
    hx, hy = W * 0.5 + eave, D * 0.5 + eave
    qb_roof.box((-hx, -hy, z_base), (hx, hy, z_base + thick))
    if parapet > _EPS:
        pt = 0.16
        z0, z1 = z_base + thick, z_base + thick + parapet
        # 4辺パラペット（隅重なりゼロ）
        qb_wall.box((-hx, -hy, z0), (hx, -hy + pt, z1))
        qb_wall.box((-hx, hy - pt, z0), (hx, hy, z1))
        qb_wall.box((-hx, -hy + pt, z0), (-hx + pt, hy - pt, z1))
        qb_wall.box((hx - pt, -hy + pt, z0), (hx, hy - pt, z1))


def _add_pillar(qb, spec):
    at = spec.get("at", (0.0, 0.0, 0.0))
    h = float(spec.get("height", 3.0))
    size = float(spec.get("size", 0.24))
    shape = spec.get("shape", "square")
    if h <= 0 or size <= 0:
        raise ValueError(f"柱の寸法は正にしてください: height={h}, size={size}")
    x, y, z0 = (float(v) for v in at)
    if shape == "square":
        hs = size * 0.5
        qb.box((x - hs, y - hs, z0), (x + hs, y + hs, z0 + h))
    elif shape == "round":
        segs = max(8, int(spec.get("segs", 12)))
        r = size * 0.5
        a = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)
        bot = [(x + r * math.cos(t), y + r * math.sin(t), z0) for t in a]
        top = [(x + r * math.cos(t), y + r * math.sin(t), z0 + h) for t in a]
        return bot, top  # キャップ付き別部品として構築
    else:
        raise ValueError(f"未知の柱形状です: {shape!r}（square / round）")
    return None


def _add_stairs(qb_stair, qb_rail, spec):
    at = tuple(float(v) for v in spec.get("at", (0.0, 0.0, 0.0)))
    yaw = float(spec.get("yaw", 0.0))
    w = float(spec.get("width", 1.2))
    steps = int(spec.get("steps", 4))
    rise = float(spec.get("rise", 0.18))
    tread = float(spec.get("tread", 0.28))
    if w <= 0 or steps < 1 or rise <= 0 or tread <= 0:
        raise ValueError(f"階段の寸法が不正です: width={w}, steps={steps}, rise={rise}, tread={tread}")
    # ローカル: +Y が登る方向、幅は [-w/2, +w/2]、z=0 から steps*rise まで
    for i in range(steps):
        qb_stair.box((-w * 0.5, i * tread, i * rise), (w * 0.5, (i + 1) * tread, (i + 1) * rise), at=at, yaw=yaw)
        # 踏板の下の蹴込み部（独立した段の下を床まで埋める閉ソリッド）
        if i > 0:
            qb_stair.box((-w * 0.5, i * tread, 0.0), (w * 0.5, (i + 1) * tread, i * rise), at=at, yaw=yaw)
    if spec.get("rail", True):
        rh = float(spec.get("rail_height", 0.9))
        if rh <= 0:
            raise ValueError(f"手すり高さは正にしてください: {rh}")
        for sgn in (-1.0, 1.0):
            rx = sgn * (w * 0.5 - 0.03)
            p0 = _transform([(rx, 0.04, rise + rh)], at, yaw)[0]
            p1 = _transform([(rx, steps * tread - 0.04, steps * rise + rh)], at, yaw)[0]
            # 始端・終端の支柱
            qb_rail.box((rx - 0.025, 0.015, rise), (rx + 0.025, 0.065, rise + rh), at=at, yaw=yaw)
            qb_rail.box((rx - 0.025, steps * tread - 0.065, steps * rise), (rx + 0.025, steps * tread - 0.015, steps * rise + rh), at=at, yaw=yaw)
            # 斜め手すりバー
            d = p1 - p0
            if np.linalg.norm(d) > 1e-4:
                side = _rotz(yaw) @ np.array([0.03, 0.0, 0.0])
                up = np.array([0.0, 0.0, 0.025])
                r0 = np.array([p0 - side - up, p0 + side - up, p0 + side + up, p0 - side + up])
                r1 = np.array([p1 - side - up, p1 + side - up, p1 + side + up, p1 - side + up])
                qb_rail.sweep_profile([r0, r1])


def _add_railing(qb_rail, spec):
    p0 = np.asarray(spec["from"], float)
    p1 = np.asarray(spec["to"], float)
    h = float(spec.get("height", 1.0))
    posts = max(2, int(spec.get("posts", 3)))
    if h <= 0:
        raise ValueError(f"手すり高さは正にしてください: {h}")
    d = p1 - p0
    L = float(np.linalg.norm(d[:2]))
    if L < 0.05:
        raise ValueError(f"手すりの長さが短すぎます: {L:.3f}")
    yaw = math.degrees(math.atan2(d[1], d[0])) - 90.0  # +Y を d 方向へ
    # 支柱
    pw = 0.05
    for i in range(posts):
        t = i / (posts - 1)
        py = t * L
        pz = d[2] * t
        qb_rail.box((-pw * 0.5, py - pw * 0.5, pz), (pw * 0.5, py + pw * 0.5, pz + h), at=p0, yaw=yaw)
    # 上・下レール（支柱の内側を貫通させず間に収める）
    for z_rel, rh in ((h - 0.04, 0.045), (0.14, 0.03)):
        rw = 0.055 if z_rel > 0.5 else 0.035
        qb_rail.box((-rw * 0.5, pw * 0.5, z_rel - rh * 0.5), (rw * 0.5, L - pw * 0.5, z_rel + rh * 0.5), at=p0, yaw=yaw)


def _mesh_to_part(name, V, F, mat, at=(0.0, 0.0, 0.0), yaw=0.0):
    Vt = _transform(np.asarray(V, float), at, yaw)
    p = make(name, Vt, F, [mat], orient=True)
    T = p.T
    fn = np.cross(p.V[T[:, 1]] - p.V[T[:, 0]], p.V[T[:, 2]] - p.V[T[:, 0]])
    vn = np.zeros_like(p.V)
    for k in range(3):
        np.add.at(vn, T[:, k], fn)
    av = np.abs(vn)
    uv = np.zeros((len(p.V), 2), float)
    m_y = (av[:, 1] >= av[:, 0]) & (av[:, 1] >= av[:, 2])
    m_x = (~m_y) & (av[:, 0] >= av[:, 2])
    m_z = (~m_y) & (~m_x)
    uv[m_y] = p.V[m_y][:, [0, 2]] * 0.5
    uv[m_x] = p.V[m_x][:, [1, 2]] * 0.5
    uv[m_z] = p.V[m_z][:, [0, 1]] * 0.5
    p.uv = uv
    return p


def building(spec):
    """JSON 設計値（dict または JSON ファイルパス）から建物全体の [Part] を組み立てる。"""
    if isinstance(spec, (str, Path)):
        spec = json.loads(Path(spec).read_text(encoding="utf-8"))
    if not isinstance(spec, dict):
        raise ValueError("building(spec) には辞書または JSON ファイルパスを渡してください")

    name = str(spec.get("name", "建物"))
    W = float(spec.get("width", 0.0))
    D = float(spec.get("depth", 0.0))
    T = float(spec.get("wall_thick", 0.22))
    if W <= 0 or D <= 0 or T <= 0:
        raise ValueError(f"建物の幅・奥行・壁厚は正にしてください: width={W}, depth={D}, wall_thick={T}")
    if T * 2.0 >= min(W, D) - 0.1:
        raise ValueError(f"壁厚が建物寸法に対して大きすぎます: T={T}, W={W}, D={D}")

    at = tuple(float(v) for v in spec.get("at", (0.0, 0.0, 0.0)))
    yaw = float(spec.get("yaw", 0.0))
    slab_t = float(spec.get("slab_thick", 0.18))
    if slab_t <= 0:
        raise ValueError(f"床スラブ厚は正にしてください: {slab_t}")
    plinth = float(spec.get("plinth", 0.0))
    if plinth < 0:
        raise ValueError(f"基礎高さ plinth は 0 以上にしてください: {plinth}")

    raw_floors = spec.get("floors")
    if isinstance(raw_floors, int):
        if raw_floors < 1:
            raise ValueError(f"階数は 1 以上にしてください: {raw_floors}")
        fh = float(spec.get("floor_height", 2.9))
        floors = [{"height": fh, "openings": {}} for _ in range(raw_floors)]
    elif isinstance(raw_floors, list) and len(raw_floors) >= 1:
        floors = raw_floors
    else:
        raise ValueError(f"floors は1以上の整数または階リストで指定してください: {raw_floors!r}")

    for fi, fl in enumerate(floors):
        if not isinstance(fl, dict):
            raise ValueError(f"floors[{fi}] は辞書で指定してください")
        fh = float(fl.get("height", 2.9))
        if fh <= 0.2:
            raise ValueError(f"floors[{fi}] の階高が不正です: {fh}")
        ops_map = fl.get("openings", {})
        if not isinstance(ops_map, dict):
            raise ValueError(f"floors[{fi}].openings は辞書で指定してください")
        for side in ops_map:
            if side not in _SIDE_NAMES:
                raise ValueError(f"未知の壁面名です: {side!r}（使用可能: {', '.join(_SIDE_NAMES)}）")

    roof_spec = spec.get("roof", {"type": "gable"})
    if not isinstance(roof_spec, dict):
        raise ValueError("roof は辞書で指定してください")
    rtype = roof_spec.get("type", "gable")
    if rtype not in _ROOF_TYPES:
        raise ValueError(f"未知の屋根種別です: {rtype!r}（使用可能: {', '.join(_ROOF_TYPES)}）")

    mc = spec.get("materials", {})
    m_wall = _default_mat(f"{name}.wall", mc.get("wall", "#e6dfd2"), rough=0.9)
    m_frame = _default_mat(f"{name}.frame", mc.get("frame", "#6c4e37"), rough=0.72)
    m_glass = _default_mat(f"{name}.glass", mc.get("glass", "#8fbcd6"), alpha=0.32, rough=0.06, ink=0.0)
    m_roof = _default_mat(f"{name}.roof", mc.get("roof", "#823f32"), rough=0.82)
    m_trim = _default_mat(f"{name}.trim", mc.get("trim", "#533828"), rough=0.75)
    m_slab = _default_mat(f"{name}.slab", mc.get("slab", "#9f998d"), rough=0.92)
    m_pillar = _default_mat(f"{name}.pillar", mc.get("pillar", "#dbd4c6"), rough=0.88)
    m_stair = _default_mat(f"{name}.stair", mc.get("stair", "#b5afa3"), rough=0.9)
    m_rail = _default_mat(f"{name}.rail", mc.get("rail", "#4b382b"), rough=0.7)

    parts = []
    qb_slab = _QuadBuilder(uv_scale=0.5, separate_shells=True)
    qb_roof = _QuadBuilder(uv_scale=0.5, separate_shells=True)
    qb_trim = _QuadBuilder(uv_scale=1.0, separate_shells=True)
    qb_pillar = _QuadBuilder(uv_scale=0.5, separate_shells=True)
    qb_stair = _QuadBuilder(uv_scale=0.5, separate_shells=True)
    qb_rail = _QuadBuilder(uv_scale=1.0, separate_shells=True)

    # 基礎・1階床スラブ（z = -slab_t .. plinth）
    qb_slab.box((-W * 0.5, -D * 0.5, -slab_t), (W * 0.5, D * 0.5, plinth))

    z_cur = plinth
    # 各階の4面壁＋中間床スラブ（外壁の内側 W-2T × D-2T に収めて非重複）
    wall_defs = (
        ("front", W, (0.0, -D * 0.5 + T * 0.5), 0.0),
        ("back", W, (0.0, D * 0.5 - T * 0.5), 180.0),
        ("right", D - 2.0 * T, (W * 0.5 - T * 0.5, 0.0), 90.0),
        ("left", D - 2.0 * T, (-W * 0.5 + T * 0.5, 0.0), -90.0),
    )
    for fi, fl in enumerate(floors):
        fh = float(fl.get("height", 2.9))
        ops_map = fl.get("openings", {})
        if fi > 0:
            qb_slab.box(
                (-W * 0.5 + T, -D * 0.5 + T, z_cur - slab_t),
                (W * 0.5 - T, D * 0.5 - T, z_cur),
            )
        for side, sw, (sx, sy), syaw in wall_defs:
            ops = ops_map.get(side, ())
            local_at = _transform([(sx, sy, z_cur)], at, yaw)[0]
            w_parts = wall(
                sw, fh, T, openings=ops,
                frame=bool(fl.get("frame", True)),
                glass=bool(fl.get("glass", True)),
                mat=m_wall, frame_mat=m_frame, glass_mat=m_glass,
                name=f"{name}.{fi + 1}F.{side}",
                at=tuple(local_at),
                yaw=yaw + syaw,
                arch_segs=int(fl.get("arch_segs", spec.get("arch_segs", 16))),
            )
            parts.extend(w_parts)
        z_cur += fh

    # 屋根
    eave = float(roof_spec.get("eave", 0.45))
    r_thick = float(roof_spec.get("thick", 0.16))
    r_rise = float(roof_spec.get("height", 2.0 if rtype != "flat" else 0.0))
    if rtype == "gable":
        ridge_axis = roof_spec.get("ridge_axis", "x")
        if ridge_axis not in ("x", "y"):
            raise ValueError(f"ridge_axis は 'x' または 'y' を指定してください: {ridge_axis!r}")
        _gable_roof(qb_roof, qb_trim, W, D, z_cur, r_rise, eave, r_thick, ridge_axis)
        gv, gf = _gable_walls(None, W, D, T, z_cur, r_rise, ridge_axis)
        parts.append(_mesh_to_part(f"{name}.妻壁", gv, gf, m_wall, at=at, yaw=yaw))
    elif rtype == "hip":
        hv, hf = _hip_roof(qb_roof, qb_trim, W, D, z_cur, r_rise, eave, r_thick)
        parts.append(_mesh_to_part(f"{name}.屋根", hv, hf, m_roof, at=at, yaw=yaw))
    elif rtype == "flat":
        parapet = float(roof_spec.get("parapet", 0.25))
        _flat_roof(qb_roof, qb_trim, W, D, z_cur, eave, r_thick, parapet)

    # 任意庇・スラブ（玄関ポーチ庇など）
    for cn in spec.get("canopies", ()):
        cx, cy, cz = (float(v) for v in cn.get("at", (0.0, 0.0, 3.0)))
        cw, cd, ct = (float(v) for v in cn.get("size", (2.6, 1.0, 0.14)))
        if cw <= 0 or cd <= 0 or ct <= 0:
            raise ValueError(f"庇の寸法は正にしてください: {cw}, {cd}, {ct}")
        qb_trim.box((cx - cw * 0.5, cy - cd * 0.5, cz), (cx + cw * 0.5, cy + cd * 0.5, cz + ct))

    # 柱
    for pi, pspec in enumerate(spec.get("pillars", ())):
        cap = _add_pillar(qb_pillar, pspec)
        if cap is not None:
            bot, top = cap
            segs = len(bot)
            # 円柱はキャップ付き別部品にして多様体を厳密に保つ
            V_c = np.array(bot + top, float)
            F_c = [[i, (i + 1) % segs, segs + (i + 1) % segs, segs + i] for i in range(segs)]
            F_c.append(list(reversed(range(segs))))
            F_c.append(list(range(segs, 2 * segs)))
            parts.append(_mesh_to_part(f"{name}.円柱{pi + 1}", V_c, F_c, m_pillar, at=at, yaw=yaw))

    # 階段
    for st in spec.get("stairs", ()):
        _add_stairs(qb_stair, qb_rail, st)

    # 手すり
    for rl in spec.get("railings", ()):
        _add_railing(qb_rail, rl)

    for suffix, qb, mat in (
        ("床スラブ", qb_slab, m_slab),
        ("屋根", qb_roof, m_roof),
        ("屋根装飾", qb_trim, m_trim),
        ("柱", qb_pillar, m_pillar),
        ("階段", qb_stair, m_stair),
        ("手すり", qb_rail, m_rail),
    ):
        p = qb.to_part(f"{name}.{suffix}", mat, at=at, yaw=yaw)
        if p is not None:
            parts.append(p)

    return parts
