# Copyright (c) 2026 Lida
"""歩き・走りの1周を解く。股 θ・ひざ κ・足の傾き φ を周期4次Bスプラインで持ち、
「着いた足は靴底の転がりどおりに動く／離れた足は床に触れない／人の歩きに近い／角加速度が小さい」を非線形最小二乗で同時に満たす。
未知数は 3×26 ＋ 腰の高さ5 ＋ 腰の前後4 ＋ 着く位置1 ＝ 88。1周は240に分ける。"""
import functools, os, threading
from contextlib import nullcontext
from pathlib import Path
import numpy as np
from ..core.geom import ROOT
from .tools import *
N, M = 240, 26
MEMO = {}
_solve_lock = threading.RLock()


def _small_blas():
    """88変数の反復中だけBLASの分割を抑える。明示した設定と最小構成はそのまま。"""
    if any(os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "OMP_NUM_THREADS")):
        return nullcontext()
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return nullcontext()
    return threadpool_limits(limits=1, user_api="blas")
R = np.linspace(0, 1, 41)
# 歩き（毎秒1.1〜1.2m）。ひざの山と底は、実測15件の総説（Zhang ほか 2020、PMC7160724 の表1）の中央値：体重が乗って16°、立脚の底5°、遊脚62°。
# 離れるときのひざ 34〜41° は Jin・Hahn 2019（PMC6447628）。股は着く時に約25°前、いちばん後ろへ10〜15°。
# 足の傾きは人の歩行 536 周の中央値（docs/参考/歩行_関節角と結果.png の青い線）。足が平らな間を 0 にそろえた。
# 同じ図の青い線はひざが38°まで沈み、15件のどれ（6〜28°）よりも深いので、ひざと股には使わない
WALK = dict(theta=np.interp(R, [0, .05, .10, .15, .20, .30, .40, .48, .53, .58, .62, .67, .72, .78, .85, .91, .96, 1], [24.5, 23.5, 21, 17.5, 13.5, 4.5, -5, -11.5, -13, -11, -6.5, 1.5, 10, 19, 25.5, 27, 25.5, 24.5]),
            kappa=np.interp(R, [0, .05, .10, .14, .18, .25, .32, .40, .46, .52, .56, .60, .64, .68, .73, .78, .84, .90, .95, 1], [5, 11, 15.5, 16.5, 15.5, 11, 7, 5, 7, 13.5, 22, 35, 48, 57.5, 62, 57, 40, 19, 7, 5]),
            phi=[-25, -20.5, -12.5, -6, -2, -.5, 0, 0, 0, 0, 0, 0, 0, .3, .8, 1.6, 2.8, 4.2, 6.2, 8.6, 12.0, 16.2, 22.0, 30.4, 41.2, 54.5, 68.4, 75.4, 74.8, 68.1, 60.3, 50.8, 39.5, 28.3, 17.3, 5.7, -5.2, -14.3, -20.5, -24.3, -25])
KNEE = dict(load=(6, 28), low=(-2, 15), swing=(53, 78))   # 歩きのひざの山・底・遊脚の山が、実測15件で収まる範囲（度）。検査に使う
# 走り（毎秒3m前後）の代表的な形。前足部の近くで着き、浮いている間にひざを深くたたむ
RUN = dict(theta=np.interp(R, [0, .08, .18, .30, .38, .46, .56, .68, .80, .90, 1], [33, 31, 21, 3, -8, -9, 6, 32, 44, 41, 33]),
           kappa=np.interp(R, [0, .07, .16, .25, .33, .44, .57, .68, .78, .88, .95, 1], [17, 32, 42, 35, 27, 46, 78, 95, 80, 44, 20, 17]),
           phi=np.interp(R, [0, .05, .16, .24, .31, .38, .48, .58, .70, .82, .92, 1], [-6, 0, 0, 14, 44, 66, 84, 88, 62, 22, -6, -6]))


def knots(n=M):
    """周期の節。着く直前・直後と離れるあたりを細かくする"""
    g = np.linspace(0, 1, 2001); d = 1 + 2.6 * np.exp(-(np.minimum(g, 1 - g) / .05) ** 2) + .8 * np.exp(-((g - .60) / .10) ** 2); c = np.r_[0, np.cumsum((d[1:] + d[:-1]) / 2)]; return np.interp(np.linspace(0, 1, n + 1), c / c[-1], g)[:-1]


@functools.lru_cache(None)
def spline():
    from scipy.interpolate import BSpline
    k = 4; u = knots(); t = np.concatenate([u - 1, u, u + 1, u + 2]); return [BSpline.basis_element(t[M + j - k:M + j + 2], extrapolate=False) for j in range(M)]


def basis(p, nu=0):
    """周期4次Bスプラインの基底 (len(p), 26)"""
    p = np.mod(np.atleast_1d(np.asarray(p, float)), 1.); B = np.zeros((len(p), M))
    for j, b in enumerate(spline()):
        f = b.derivative(nu) if nu else b
        for s in (-1, 0, 1): B[:, j] += np.nan_to_num(f(p + s))
    return B


@functools.lru_cache(None)
def grid(): p = np.arange(N) / N; return p, basis(p), basis(p, 1), basis(p, 2)


def ref(tab, amp):
    from scipy.interpolate import CubicSpline
    p = grid()[0]; r = {}
    for k, v in tab.items(): v = np.array(v, float); v[-1] = v[0]; r[k] = CubicSpline(R, v, bc_type="periodic")(p)
    r["theta"] = r["theta"].mean() + (r["theta"] - r["theta"].mean()) * amp; r["kappa"] = r["kappa"] * (.45 + .55 * amp); r["phi"] = r["phi"] * np.clip(.35 + .65 * amp, .3, 1.15); r["psi"] = r["kappa"] - r["theta"] - r["phi"]; return r


def roll_off(p, duty, n, heel, ball, cap):
    """走りで、足の裏のどこを押すか（足首が真上にある平らな足から見た前後）。かかと寄り → 指の付け根。
    足首の力 ＝ 床の力 × 押す点までの長さ なので、上限 cap（体重 1kg あたり、床の力 n と同じ単位）を超える所では前へ進ませない"""
    a = heel + .38 * (ball - heel); x = a + (ball - a) * ss(0, .62 * duty, p); m = np.minimum(x, np.maximum(cap / np.maximum(n, 1e-6), a)); q = p <= duty; m = np.where(q, m, ball)
    return np.where(q, np.maximum.accumulate(m), ball)


def zmp_cycle(S, duty, w, heel, ball, run=None):
    """1周の、押す力の中心（進む向き：一緒に動く座標、左右）。左足が p=0 で着く"""
    p = grid()[0]; q = np.mod(p, .5); ds = max(duty - .5, .0); x = np.empty(N); a, b = heel + .38 * (ball - heel), ball
    one = a + (b - a) * (np.clip((q - ds) / (.43 - ds), 0, 1) if run is None else 0)                    # 片足の間：かかと寄り → 指の付け根
    g = np.clip(q / ds, 0, 1) if ds else np.ones(N); prev = b - S * .5; x = np.where(q < ds, prev * (1 - g) + (heel + (a - heel) * ss(.03, .13, q)) * g, one - (a - heel) * (1 - ss(.03, .13, q)) if run is None else run[np.arange(N) % (N // 2)]) - S * q   # 着いた足から見た位置 → 一緒に動く座標
    sg = np.where(p < .5, 1, -1); return x, sg * w * np.where(q < ds, 2 * g - 1, 1)


def follow(p, n, h, g, dt=None, extra=0.):
    """押す力の中心 p どおりに力が掛かるときの重心の道筋を解く：x'' = n/h (x − p) + extra。
    p が1周ぶんなら周期の解、dt を渡すと端で p に一致する解。n は床が押す加速度"""
    m = len(p); k = np.asarray(n / h, float); e = np.broadcast_to(extra, (m,)); d = 1 / dt ** 2
    from scipy.linalg import solve_banded
    ab = np.zeros((3, m)); ab[0, 2:] = d; ab[2, :-2] = d; ab[1] = -2 * d - k; b = -k * p + e; ab[1, 0] = ab[1, -1] = 1; b = b.copy(); b[0], b[-1] = p[0], p[-1]; return solve_banded((1, 1), ab, b)


def follow_cycle(p, n, h, T):
    F = np.eye(N); d = (N / T) ** 2; A = d * (np.roll(F, 1, 0) + np.roll(F, -1, 0) - 2 * F) - np.diag(n / h) - 1e-6 * F; return np.linalg.solve(A, -(n / h) * p)


class Cycle:
    """解いた1周。p（周の位置）から角度・足首・腰を返す"""
    def ang(s, k, p, nu=0): return np.radians(basis(p, nu) @ s.c[k])
    def phi(s, p): return s.ang("phi", p)
    def hip(s, p): a = 4 * np.pi * np.asarray(p); return (s.h @ np.stack([np.ones_like(a), np.cos(a), np.sin(a), np.cos(2 * a), np.sin(2 * a)])), (s.f @ np.stack([np.cos(a), np.sin(a), np.cos(2 * a), np.sin(2 * a)]))
    def ankle(s, p):
        """腰と一緒に進む座標での足首 (x, z)"""
        return _ankle(s, s.ang("theta", p), s.ang("kappa", p), *s.hip(p), np.mod(p, 1))


def _ankle(c, th, ka, h, f, p):
    x = c.l1 * np.sin(th) + c.l2 * np.sin(th - ka); z = -c.l1 * np.cos(th) - c.l2 * np.cos(th - ka); r2 = x * x + z * z; g = np.sqrt(1 - np.interp(p, c.p1, c.side1) ** 2 / r2); return f + np.interp(p, c.p1, c.hx1) + x * g, h + np.interp(p, c.p1, c.hz1) + z * g


def _cycle_sincos(angle):
    """複素ステップの各行は同じ姿勢。実部は1回だけ求め、微分を各列へ配る。"""
    if not np.iscomplexobj(angle):
        return np.sin(angle), np.cos(angle)
    a = angle[0].real
    s, c = np.sin(a), np.cos(a)
    return s + 1j * (c * angle.imag), c - 1j * (s * angle.imag)


def _leg(c, th, ka, side):
    st, ct = _cycle_sincos(th)
    sk, ck = _cycle_sincos(th-ka)
    tx, tz, sx, sz = c.l1*st, -c.l1*ct, c.l2*sk, -c.l2*ck
    x, z = tx+sx, tz+sz
    g = np.sqrt(1 - side**2 / (x*x + z*z))
    return x*g, z*g, tx*g, tz*g, sx*g, sz*g


def _smooth_cycle(period):
    """どの時刻も同じ平滑化係数を周期的にずらすだけ。"""
    from scipy.ndimage import gaussian_filter1d
    impulse = np.zeros(N)
    impulse[0] = 1.
    kernel = gaussian_filter1d(impulse, .012 * N / period, mode="wrap")
    index = np.arange(N)
    return kernel[index[None, :] - index[:, None]]


_ACCEL_STEP = 4


def _cycle_jacobian(residual, B, B2, on, flat, smoothing):
    """影響する時刻の重ならない係数を一度に微分する。平滑化の前で列を戻す。"""
    eps = 1e-20
    support = (B != 0) | (B2 != 0)
    # 力を求めるときだけ、加速度が参照する前後の時刻も含める。
    local = support
    if smoothing is not None:
        local = support | np.roll(support, _ACCEL_STEP, 0) | np.roll(support, -_ACCEL_STEP, 0)
    occupied = []
    groups = []
    for column in local.T:
        for i, used in enumerate(occupied):
            if not np.any(used & column):
                used |= column
                groups.append(i)
                break
        else:
            groups.append(len(occupied))
            occupied.append(column.copy())
    # 腿、膝、足の係数はそれぞれ別の組。腰と置き場の10係数には時間の局所性がない。
    n = len(occupied)
    index = np.concatenate([np.asarray(groups) + i*n for i in range(3)])
    directions = np.zeros((3*n+10, 3*M+10), complex)
    directions[np.r_[index, 3*n:3*n+10], np.arange(3*M+10)] = 1j*eps
    # 残差の先頭2Nは足の位置。その後は膝・腿・足首・足の傾き、各加速度、
    # 膝の下限、腰の上下と前後、置き場と腰の係数5個、任意の接地条件。
    # 全方向を複製してからゼロを掛けず、影響する成分の添字を反復前に決める。
    foot = np.concatenate([support[on]]*2 + [support[~on]]*2)
    size = 12*N + 5 + (N if flat else 0)
    mask = np.zeros((3, M, size), dtype=bool)
    mask[:, :, :2*N] = foot.T
    for part, blocks in enumerate(((3,4,7), (2,4,6,9), (4,5,8))):
        for block in blocks:
            mask[part, :, block*N:(block+1)*N] = support.T
    if flat:
        mask[2, :, -N:] = support.T
    rows, cols = np.nonzero(mask.reshape(3*M, size))
    sources = index[rows]

    def unpack_force(imag):
        # 力は加速度の前後まで影響し、平滑化の前で各方向へ戻す。
        out = np.empty((3*M+10, N))
        np.take(imag, index, axis=0, out=out[:3*M], mode="clip")
        out[:3*M].reshape(3,M,N)[:] *= local.T
        out[3*M:] = imag[3*n:]
        return out

    def jac(x, tol):
        base, forces = residual(x[None] + directions, tol, unpack_force)
        out = np.zeros((len(x), size + len(forces)*N))
        out[rows, cols] = base[sources, cols] / eps
        np.divide(base[3*n:], eps, out=out[3*M:, :size])
        for i, (active, force) in enumerate(forces):
            if active.size:
                out[:, size+i*N+active] = force.imag / eps
        return out.T
    return jac


def _dynamics(c, p, duty, scale, limbs, zx, zy, hc, sm):
    """1周の脚の逆動力学（左脚。横の成分は決まった値）。戻り値 f(θ, κ, φ, 腰の高さ, 腰の前後) 、足の置き場 → 足首・ひざ・股の力の大きさ Nm/kg"""
    n, w = c.n * scale, _ACCEL_STEP; dd = (N / c.T / w) ** 2; ac = lambda x: (np.roll(x, -w, -1) - 2 * x + np.roll(x, w, -1)) * dd; ds = max(duty - .5, 0.); sh = np.where(p < ds, p / max(ds, 1e-9), np.where(p < min(duty, .5), 1., np.where(p < duty, 1 - (p - .5) / max(ds, 1e-9), 0.)))
    Fz, Fx, Fy = n * sh, c.n / hc * (c.com_x - zx) * scale * sh, c.n / hc * (c.com_y - zy) * scale * sh; left = p < .5; cx = np.where(left & (p >= ds), zx, 0.); (mf, fx, fz, rf), (ms, cs, _, rs), (mt, ct, _, rt) = limbs; hx, hz, side = (np.interp(p, c.p1, v) for v in (c.hx1, c.hz1, c.side1))
    def smooth(q):
        if not np.iscomplexobj(q):
            return q @ sm.T
        # 各微分方向の実部は同じ。平滑化は実係数の線形演算なので、
        # 姿勢1行と方向ごとの虚部を実数の積で別々に求められる。
        result = np.empty(q.shape, complex)
        result.real = q[0].real @ sm.T
        result.imag = np.ascontiguousarray(q.imag) @ sm.T
        return result

    def active_load(q, unpack, real, active):
        imag = unpack(q.imag)
        result = np.empty((len(imag), len(active)), complex)
        result.real = real[active]
        # 積の形を変えると丸めが変わる。平滑化を最後まで行ってから時刻を抜き出す。
        result.imag = (imag @ sm.T)[:, active]
        return result

    def f(th, ka, ph, h, fo, z0, leg=None, foot_angle=None, unpack=None, limits=None):
        _, _, tx, tz, sx, sz = leg if leg is not None else _leg(c, th, ka, side)
        H = fo + hx, h + hz
        K = H[0] + tx, H[1] + tz
        A = K[0] + sx, K[1] + sz
        sp, cp = foot_angle if foot_angle is not None else _cycle_sincos(ph)
        cop = np.where(p < ds, A[0] + c.sole.p[0, 0] * .6, np.where(left, cx + z0, A[0] + c.ball * cp - c.sole.h * sp)); seg = ((mf, (A[0] + fx * cp + fz * sp, A[1] - fx * sp + fz * cp), -ph, rf), (ms, tuple(a + (b - a) * cs for a, b in zip(K, A)), th - ka, rs), (mt, tuple(a + (b - a) * ct for a, b in zip(H, K)), th, rt)); o, acs = [], [(m, q, ac(q[0]), ac(q[1]) + c.g, r2 * ac(a)) for m, q, a, r2 in seg]
        for j, (J, y) in enumerate(((A, 0.), (K, .5), (H, 1.))):
            t = -((cop - J[0]) * Fz + J[1] * Fx) * scale
            for m, q, ax, az, ia in acs[:j + 1]: t = t + m * ((q[0] - J[0]) * az - (q[1] - J[1]) * ax + ia) * scale ** 2
            lat = (-side * y * Fz + J[1] * Fy) * scale
            if unpack is None:
                o.append(np.sqrt(smooth(t) ** 2 + smooth(lat) ** 2 + 1e-6))
                continue
            # 全方向が同じ姿勢。平滑化後に上限へ届かない時刻の罰則の微分はゼロ。
            # 境界付近は丸めを考えて候補に残し、最後に元の複素数で判定する。
            tx0, ty0 = t[0].real @ sm.T, lat[0].real @ sm.T
            active = np.flatnonzero(np.sqrt(tx0*tx0 + ty0*ty0 + 1e-6) >= (.93-1e-12)*limits[j])
            if active.size:
                a = active_load(t, unpack, tx0, active)
                b = active_load(lat, unpack, ty0, active)
                value = np.sqrt(a**2 + b**2 + 1e-6)
            else:
                value = np.empty(0, complex)
            o.append((active, value))
        return o
    return f


def solve(*a, **k):
    """1周を解く。同じ条件の結果は work/cache に残し、次からは読むだけにする（このファイルを直すと作り直す）"""
    import hashlib, json
    key = (a, tuple(sorted(k.items())))
    if key not in MEMO:
        from . import gait_bank
        f = ROOT / "work/cache" / f"gait_{hashlib.sha1((Path(__file__).read_text('utf8') + repr(key)).encode()).hexdigest()[:20]}.json"
        hit = json.loads(f.read_text("utf8")) if f.is_file() else None
        saved = None if hit else gait_bank.find(key, 3*M+10)
        if saved is not None:
            x, steps = saved
            c = _solve(*a, **k, x=x)
            c.report["steps"] = steps
        elif hit:
            c = _solve(*a, **k, x=np.array(hit["x"]))
            c.report = hit["report"]
        else:
            c = _solve(*a, **k, x=None)
            f.parent.mkdir(parents=True, exist_ok=True); t = f.with_suffix(f".{os.getpid()}"); t.write_text(json.dumps(dict(x=c.x.tolist(), report=c.report)), "utf8")
            try: os.replace(t, f)
            except PermissionError: t.unlink(missing_ok=True)   # 別の処理が同じ結果を書いている・読んでいる最中（Windows）
        MEMO[key] = c
    return MEMO[key]


def stride(leg, v, g, run):
    """ふつうの1周の歩幅。脚の長さに対する速さ v²/(g·脚) から"""
    fr = v * v / (g * leg); return 1.73 * leg * fr ** .25 if run else 1.98 * leg * fr ** .20


def _solve(l1, l2, foot, hip, scale, speed, kind="walk", step=None, duty=None, width=None, tilt=(4., 3.5), lead=(.010, 0., 0., 0., 0.), limbs=None, limit=None, pitch=0., x=None):
    """l1,l2: 腿・すねの長さ、foot: 足首の高さと靴底（足首, かかと, 指の付け根, つま先, 指の付け根の高さ）、hip: 腰の骨から見た股関節（横, 上下）、speed: m/秒。長さは骨格の単位。
    lead: 腰の骨から見た重心の前後（平均と、1周に2回・4回のゆれ）
    limbs: 足・すね・腿の ((重さ/体重, 重心 x, 重心 z, 回転半径²), …)（足は足首から、すね・腿は上の関節から見た割合）。limit: 足首・ひざ・股の力の上限 Nm/kg。渡すと、超えた分を残差に入れる。pitch: かかとの高さで足が前へ下がっている角度（度）。その分、押し出しでかかとを上げる量を減らす"""
    from scipy.optimize import least_squares
    ankle, heel, ball, tip_x, toe_z = foot; width = width or .713 * hip[0]; c = Cycle(); c.l1, c.l2, c.kind, c.speed = l1, l2, kind, speed; leg = l1 + l2 + ankle; c.g = g = G9 / scale; v = speed / scale; fr = v * v / (g * leg); run = kind == "run"
    c.S = S = step / scale if step else stride(leg, v, g, run); c.T = T = S / v; c.duty = duty = duty or (float(np.clip(.60 - .05 * (fr - .15), .565, .64)) if not run else .35); c.w = width
    p, B, B1, B2 = grid(); on = p <= duty; r = ref(RUN if run else WALK, np.clip(S / leg / (1.30 if not run else 2.35), .35, 1.25)); r["kappa"] = r["kappa"] + (0 if run else np.clip(13 * (v * scale * np.sqrt(.85 / (leg * scale)) - 1.15), -8, 8) * np.exp(-((p - .14) / .075) ** 2)); r["phi"] = r["phi"] - pitch * ss(0, 45, r["phi"]) + .4 * pitch * ss(0, 25, -r["phi"]) * (not run); r["psi"] = r["kappa"] - r["theta"] - r["phi"]; c.sole = sole = Sole(ankle, heel, ball, toe_z); c.ball = ball
    if duty != .59 and not run: q = np.where(on, p / duty * .59, .59 + (p - duty) / (1 - duty) * .41); r = {k: np.interp(q, np.r_[p, 1], np.r_[x, x[0]]) for k, x in r.items()}   # 接地の長さに合わせて参照の時期をずらす
    # 腰の姿勢（度）。左が着く p=0 で左の腰が前。支えていない側が少し下がる
    yaw, lst = tilt; c.pose = lambda q: (-yaw * np.cos(2 * np.pi * q), lst * np.cos(2 * np.pi * (q - .16))); y, li = c.pose(p); o = mv(deg(Z, y) @ deg(X, li), np.array([0, hip[0], hip[1]])); hc = leg * 1.0
    if run:   # 床を押す力を半波の山にして、上下の動きを先に決める（浮いている間は g で落ちる）
        half = np.mod(p, .5); F = np.where(half < duty, np.sin(np.pi * np.clip(half / duty, 0, 1)) * np.pi / 2 * .5 / duty, 0) * g; F *= g / F.mean(); az = np.fft.fft(F - g); w = np.fft.fftfreq(N, T / N) * 2 * np.pi; w[0] = 1; az[0] = 0; vz = np.fft.ifft(-az / w ** 2).real; n = F
    else: n = np.full(N, g); vz = np.zeros(N)
    cap = .91 * limit[0] / scale ** 2 if limit and run else np.inf; c.cop = roll_off(p, duty, n, heel, ball, cap) if run else None; zx, zy = zmp_cycle(S, duty, width, heel, ball, c.cop)
    c.vz, c.n = vz, n; c.com_x, c.com_y = follow_cycle(zx, n, hc, T), follow_cycle(zy, n, hc, T); c.p1 = np.r_[p, 1]; per = lambda a: np.r_[a, a[0]]; c.side1, c.hx1, c.hz1 = per(c.com_y + o[:, 1] - width), per(o[:, 0]), per(o[:, 2] + vz)
    a4 = 4 * np.pi * p; Hm = np.stack([np.ones(N), np.cos(a4), np.sin(a4), np.cos(2 * a4), np.sin(2 * a4)]); Fm = Hm[1:]; fx = c.com_x - c.com_x.mean() - np.array(lead[1:]) @ Fm; zt = lead[0] - c.com_x.mean(); mm = 1e-3 / scale; bend = 1 - ss(duty, duty + .2, p); clear = .014 * np.sin(np.pi * np.clip((p - duty) / (1 - duty), 0, 1)) ** 1.6; tip = np.array([tip_x - ball, .002 - toe_z]); wt = .55 if run else 1.
    flat = np.where(on & (p > .02), np.clip((ball - c.cop) / (.10 * (ball - heel)), 0, 1), 0) if run and limit else None   # 押す点が指の付け根へ着くまでは、かかとを上げられない
    if flat is not None: t0 = p[np.flatnonzero(flat > 0)[-1]] if flat.any() else 0.; w_ = np.interp(p, [0, .05, max(t0, .16), duty, 1], [0, .05, .16, duty, 1]); r["phi"] = np.interp(w_, np.r_[p, 1], np.r_[r["phi"], r["phi"][0]]); r["psi"] = r["kappa"] - r["theta"] - r["phi"]
    smoothing = _smooth_cycle(T) if limit else None
    if limit: dyn = _dynamics(c, p, duty, scale, limbs, zx, zy, hc, smoothing)
    side, hx, hz = (np.interp(p,c.p1,u) for u in (c.side1,c.hx1,c.hz1))
    rad = np.pi / 180
    # 角度・角加速度・腰の線形項は、同じ微分方向なら姿勢や接地許容値で変化しない。
    linear_derivatives = None
    knee_floor = 7. + (12. if run else 9.) * np.exp(-((p - duty) / .07) ** 2)
    phi_weight = 1 + 2. * run * np.exp(-((p - duty) / .05) ** 2)

    def residual(x, tol=.5, unpack=None):   # tol: 接地のずれの許し mm。 x: (…, 88)
        nonlocal linear_derivatives
        th, ka, ph = (x[..., i * M:(i + 1) * M] @ B.T for i in range(3))
        h, f, z0 = x[..., 78:83] @ Hm * mm, x[..., 83:87] @ Fm * mm, x[..., 87:88] * mm
        leg = _leg(c, th*rad, ka*rad, side)
        ax, az = f + hx + leg[0], h + hz + leg[1]
        fr_ = ph * rad
        if np.iscomplexobj(fr_):
            # 靴底が滑らずに転がる条件 dx/dφ = z。Sole.x と同じ微分を使う。
            a = fr_[0].real
            z = sole.fz(a)
            sole_x = sole.fx(a) + 1j * (z * fr_.imag)
            sole_z = z + 1j * (sole.dz(a) * fr_.imag)
        else:
            sole_x, sole_z = sole.x(fr_), sole.z(fr_)
        e1, low = ax - (z0 + sole_x - S*p), az - sole_z
        out = [e1[..., on] / (tol * mm), low[..., on] / (tol * mm)]
        sp, cp = _cycle_sincos(fr_)
        jz = az - ball * sp - (ankle - toe_z) * cp
        st, ct = _cycle_sincos(fr_ * (1 - bend))
        toe = jz - tip[0] * st + tip[1] * ct
        for q in (low, toe): d = (clear - q)[..., ~on]; out.append(np.where(d.real > 0, d, 0) / (1.5 * mm))
        if unpack is None or linear_derivatives is None:
            T2 = T * T
            t2, k2, f2 = (x[..., i*M:(i+1)*M] @ B2.T / T2 for i in range(3))
            s2 = 2.5 if run else 1.
            angles = [(ka - r["kappa"]) / 3 * wt, (th - r["theta"]) / 3.5 * wt,
                      (ka - th - ph - r["psi"]) / 3.5 * wt,
                      (ph - r["phi"]) / (3.5 + 3 * ~on) * wt * phi_weight,
                      k2 / ((4500 if not run else 7000) * s2), t2 / (3000 * s2),
                      f2 / ((6000 if not run else 4500) * s2)]
            w4 = (4 * np.pi / T) ** 2 / g
            waist = [(x[..., 79:83] * np.array([1, 1, 4, 4]) @ Hm[1:]) * mm * w4 / (.10 if not run else .06),
                     (f - fx) / (1. * mm), (z0 - zt) / (.25 * mm), x[..., 79:83] / (5. if not run else .3)]
            if unpack is not None:
                # 実部は現在の姿勢に依存するため保存しない。独立した全方向の検査は毎回計算する。
                linear_derivatives = tuple(np.concatenate([q.imag for q in block], -1)
                                           for block in (angles, waist))
        k = knee_floor - ka
        knee = np.where(k.real > 0, k, 0) / .5
        if unpack is None:
            out.extend([*angles, knee, *waist])
        else:
            out = [q.imag for q in out]
            out.extend([linear_derivatives[0], knee.imag, linear_derivatives[1]])
        if flat is not None:
            contact = np.where(ph.real > 0, ph, 0) * flat / .6
            out.append(contact.imag if unpack is not None else contact)
        forces = []
        if limit:
            loads = dyn(th*rad, ka*rad, fr_, h, f, z0, leg, (sp, cp), unpack, limit)
            for t_, m_ in zip(loads, limit):
                if unpack is not None:
                    active, t_ = t_
                e_ = t_ / m_ - .93
                excess = np.where(e_.real > 0, e_, 0) / .02
                forces.append((active, excess) if unpack is not None else excess)
        if unpack is not None:
            return np.concatenate(out, -1), forces
        return np.concatenate(out + forces, -1)
    lam = 1e-3; q = [np.linalg.solve(B.T @ B + lam * np.eye(M), B.T @ r[k]) for k in ("theta", "kappa", "phi")]; x0 = np.concatenate([*q, [(leg * .97 - hip[1]) / mm, 0, 0, 0, 0], np.zeros(4), [S * duty * .5 / mm]])
    steps = 0; start = x0
    if x is None:
        # BLASの設定はプロセス単位。複数の初回計算で元に戻す順序が逆転しないようにする。
        jac = _cycle_jacobian(residual, B, B2, on, flat is not None, smoothing)
        with _solve_lock, _small_blas():
            for tol in (.5, .1, .03):
                s = least_squares(lambda v: residual(v, tol), start,
                                  lambda v: jac(v, tol),
                                  method="trf", x_scale="jac", ftol=1e-8 if tol == .5 else 1e-5,
                                  xtol=1e-10, gtol=1e-10, max_nfev=40)
                start = s.x
                steps += s.nfev
    x = c.x = start if x is None else x; c.c = dict(theta=x[:M], kappa=x[M:2 * M], phi=x[2 * M:3 * M]); c.h, c.f, c.z0 = x[78:83] * mm, x[83:87] * mm, x[87] * mm; ax, az = c.ankle(p); fr_ = c.phi(p); e = np.hypot(ax - (c.z0 + sole.x(fr_) - S * p), az - sole.z(fr_))[on] / (1e-3 / scale); k = c.c["kappa"] @ B.T
    dev = {n_: round(float(np.sqrt(np.mean((c.c[n_] @ B.T - r[n_]) ** 2))), 1) for n_ in ("theta", "kappa", "phi")}; c.ref = r
    c.report = dict(kind=kind, speed=speed, stride_m=round(S * scale, 3), period_s=round(T, 3), duty=round(duty, 3), contact_error_mm=round(float(np.sqrt(np.mean(e ** 2))), 3), contact_error_max_mm=round(float(e.max()), 3), cost=round(float((residual(x) ** 2).sum() / 2), 1), cost_start=round(float((residual(x0) ** 2).sum() / 2), 1), steps=int(steps), knee_deg=[round(float(k.min()), 1), round(float(k.max()), 1)], off_from_human_deg=dev, residuals=len(residual(x)), unknowns=88)
    if limit: c.load = np.stack(dyn(*(c.ang(k_, p) for k_ in ("theta", "kappa", "phi")), *c.hip(p), c.z0)); c.report["planned_force_Nm_per_kg"] = {k_: round(float(v.max()), 2) for k_, v in zip(("ankle", "knee", "hip"), c.load)}
    return c
