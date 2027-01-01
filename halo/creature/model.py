# Copyright (c) 2026 Lida
"""木構造の剛体の力学。節の数・脚の数・部位の名前に頼らない。

姿勢は (F, …) の列でまとめて計算する。q は自由度の角度 rad、x と Q は起点の位置と向き。
回転は休止姿勢からの世界の回転で持つ（halo.core.rig と同じ決まり）。
  関節の力 : 各節の「質量×(加速度+重力)」を先から根へ足す（逆動力学）
  床の力   : 起点に残った力を、着いている点で受ける。床は押すだけ、横は摩擦まで
  筋腱     : 長さは点を結んだ折れ線。腕の長さは −d長さ/d角度
"""
import numpy as np
from scipy.optimize import nnls
from scipy.spatial import ConvexHull, QhullError

G = 9.80665
NOT = "未測定"
TOUCH = .002         # 床からこの高さ m までを接地とみなす
ARM = 1e-6           # これより短い腕は、その自由度を動かさないとみなす m
CONE = np.linspace(0, 2*np.pi, 16, endpoint=False)


def cross(a, b):
    """np.cross は小さい配列で遅いので直接書く。"""
    a, b = np.broadcast_arrays(a, b)
    return np.stack([a[..., 1]*b[..., 2]-a[..., 2]*b[..., 1], a[..., 2]*b[..., 0]-a[..., 0]*b[..., 2],
                     a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]], -1)


def turn(axis, angle):
    """軸 (3,) と角度 (F,) → 回転 (F,3,3)"""
    x, y, z = axis
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    s, c = np.sin(angle)[:, None, None], np.cos(angle)[:, None, None]
    return np.eye(3)+s*K+(1-c)*(K@K)


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


class Arm:
    """角度で変わる腕の長さ。[[度, m], …] の間は直線、端の外は端の値。長さの変わる量は、同じ直線の積分"""
    def __init__(s, rows):
        s.q, s.a = np.radians([r[0] for r in rows]), np.array([r[1] for r in rows], float)
        s.c = np.r_[0, np.cumsum(np.diff(s.q)*(s.a[1:]+s.a[:-1])/2)]
        s.zero = 0.
        s.zero = float(s.sum(np.zeros(1))[0])

    def __call__(s, q):
        return np.interp(q, s.q, s.a)

    def sum(s, q):
        """0度から q までの、腕の長さの積分 m"""
        x = np.clip(q, s.q[0], s.q[-1])
        k = np.clip(np.searchsorted(s.q, x, "right")-1, 0, len(s.q)-2)
        return s.c[k]+(x-s.q[k])*(s.a[k]+s(x))/2+(q-x)*s(x)-s.zero


class Model:
    """spec.validate を通った定義から作る。"""
    def __init__(s, d):
        s.d, s.name = d, d["name"]
        seg = {x["id"]: x for x in d["segments"]}
        joint = {j["child"]: j for j in d["joints"]}
        s.root = d["root"]["segment"]
        s.names = [s.root]
        for n in s.names:   # 親が必ず先に来る並び
            s.names += [j["child"] for j in d["joints"] if j["parent"] == n]
        s.i = {n: k for k, n in enumerate(s.names)}
        s.p = [-1]+[s.i[joint[n]["parent"]] for n in s.names[1:]]
        unit = np.array([seg[n]["dir"] for n in s.names], float)
        unit /= np.linalg.norm(unit, axis=1)[:, None]
        s.length = np.array([seg[n]["length"] for n in s.names], float)
        s.tip = unit*s.length[:, None]
        s.mass = np.array([seg[n]["mass"] for n in s.names], float)
        s.total = s.mass.sum()
        s.com = np.stack([s.place(n, seg[n]["com"]) for n in s.names])
        s.J = np.zeros((len(s.names), 3, 3))
        for k, n in enumerate(s.names):
            if "inertia" in seg[n]:
                axial, across = seg[n]["inertia"]
            else:   # 太さの一様な円柱
                r = seg[n]["radius"]
                axial, across = s.mass[k]*r*r/2, s.mass[k]*(3*r*r+s.length[k]**2)/12
            along = np.outer(unit[k], unit[k])
            s.J[k] = axial*along+across*(np.eye(3)-along)
        s.radius = np.array([seg[n].get("radius", s.length[k]*.04) for k, n in enumerate(s.names)])
        s.at = np.array([d["root"]["at"]]+[s.place(joint[n]["parent"], joint[n]["at"]) for n in s.names[1:]], float)
        # 自由度は節の並びに沿って通し番号にする。
        s.dof, s.of, axes, low, high = [], [[] for _ in s.names], [], [], []
        for k, n in enumerate(s.names[1:], 1):
            for v in joint[n]["dof"]:
                s.of[k].append(len(s.dof))
                s.dof.append((joint[n]["id"], v["id"]))
                axes.append(np.array(v["axis"], float)/np.linalg.norm(v["axis"]))
                low.append(v["range"][0])
                high.append(v["range"][1])
        s.nq = len(s.dof)
        s.axes = np.array(axes).reshape(-1, 3)
        s.low, s.high = np.deg2rad(low), np.deg2rad(high)
        s.k = {v: k for k, v in enumerate(s.dof)}
        s.joint = [None]+[joint[n]["id"] for n in s.names[1:]]
        # under[自由度, 節]：その自由度を回すと動く節
        s.under = np.zeros((s.nq, len(s.names)), bool)
        for k in range(len(s.names)):
            a = k
            while a >= 0:
                s.under[s.of[a], k] = True
                a = s.p[a]
        # 床に合わせた座標での、上の向き。床が傾くと、重さが斜めに掛かる
        tilt = d.get("floor", {})
        up = np.array([np.tan(np.radians(tilt.get(k, 0.))) for k in ("forward", "left")]+[1.])
        s.up = up/np.linalg.norm(up)
        s.supports = d.get("supports", [])
        s.touch_seg = np.array([s.i[v["segment"]] for v in s.supports for _ in v["points"]], int)
        s.touch_at = np.array([s.place(v["segment"], p) for v in s.supports for p in v["points"]], float).reshape(-1, 3)
        s.touch_of = np.array([k for k, v in enumerate(s.supports) for _ in v["points"]], int)
        s.muscles = d.get("muscles", [])
        s.lines, s.wraps = [], []       # 点の列と、点どうしの間で巻き付く所 {何番目の間: (休止の長さ, [(自由度, 腕)])}
        for m in s.muscles:
            p = [v for v in m["path"] if "segment" in v]
            seg, at = np.array([s.i[v["segment"]] for v in p]), np.array([s.place(v["segment"], v["at"]) for v in p])
            wrap, n = {}, -1
            for v in m["path"]:
                if "segment" in v:
                    n += 1
                    continue
                if n not in wrap:       # 前後の点は同じ関節の親と子。子の座標を親へ直して休止の間隔を測る
                    child = max(seg[n], seg[n+1])
                    a, b = (at[k]+(s.at[child] if seg[k] == child else 0) for k in (n, n+1))
                    wrap[n] = float(np.linalg.norm(b-a)), []
                a = v["arm"]
                wrap[n][1].append((s.k[v["joint"], v["dof"]], Arm(a) if isinstance(a, list) else float(a)))
            s.lines.append((seg, at))
            s.wraps.append(wrap)

    def place(s, segment, at):
        return np.array(at, float) if isinstance(at, (list, tuple)) else s.tip[s.i[segment]]*at

    # ---- 姿勢 ----
    def angles(s, joints, base=None):
        """{関節:{自由度:度}} → (1, nq) rad"""
        q = np.zeros((1, s.nq)) if base is None else np.array(base, float).reshape(1, -1).copy()
        for j, v in joints.items():
            for k, a in v.items():
                q[0, s.k[j, k]] = np.deg2rad(a)
        return q

    def rest(s):
        """可動域の中で0度に最も近い角度"""
        return np.clip(np.zeros(s.nq), s.low, s.high)

    def fk(s, q, x, Q=None, qd=None, qdd=None, v=None, a=None, w=None, dw=None):
        """位置と回転。速度と加速度を渡すと、同じ通り道で厳密に伝える。w・dw は起点の角速度・角加速度（世界）。"""
        F, n = len(q), len(s.names)
        zero = np.zeros((F, 3))
        R, O = np.empty((n, F, 3, 3)), np.empty((n, F, 3))
        A, C = np.empty((s.nq, F, 3)), np.empty((s.nq, F, 3))
        R[0] = np.eye(3) if Q is None else Q
        O[0] = x
        move = qd is not None
        if move:
            W, dW, V, dV = (np.empty((n, F, 3)) for _ in range(4))
            for store, value in ((W, w), (dW, dw), (V, v), (dV, a)):
                store[0] = zero if value is None else value
            qdd = np.zeros_like(q) if qdd is None else qdd
        for k in range(1, n):
            p = s.p[k]
            r = R[p]@s.at[k]
            O[k], M = O[p]+r, R[p]
            if move:
                V[k] = V[p]+cross(W[p], r)
                dV[k] = dV[p]+cross(dW[p], r)+cross(W[p], cross(W[p], r))
                w_, dw_ = W[p], dW[p]
            for j in s.of[k]:
                A[j], C[j] = M@s.axes[j], O[k]
                if move:
                    spin = A[j]*qd[:, j, None]
                    dw_ = dw_+A[j]*qdd[:, j, None]+cross(w_, spin)
                    w_ = w_+spin
                M = M@turn(s.axes[j], q[:, j])
            R[k] = M
            if move:
                W[k], dW[k] = w_, dw_
        r = dict(q=q.T, R=R, O=O, A=A, C=C, com=O+np.einsum("sfij,sj->sfi", R, s.com))
        if move:
            r.update(w=W, dw=dW, v=V, a=dV)
        return r

    def points(s, st, seg, at):
        """節に付いた点 (P,) (P,3) → (P,F,3)"""
        return st["O"][seg]+np.einsum("pfij,pj->pfi", st["R"][seg], at)

    def centre(s, st):
        return np.einsum("s,sfi->fi", s.mass, st["com"])/s.total

    def drop(s, p):
        """点を、重さの向きに沿って床へ下ろした所 (…,2)"""
        return p[..., :2]-p[..., 2:]*s.up[:2]/s.up[2]

    # ---- 力学 ----
    def wrench(s, st):
        """床の力を入れる前の力。戻り値 (関節の力 (自由度,F)、節の付け根に要る力 (節,F,3)、同モーメント)。
        [0] は起点に残る力＝床が受け持つ力。"""
        F, n = st["O"].shape[1], len(s.names)
        up = s.up*G
        r = st["com"]-st["O"]
        if "acc" in st:         # 動きから直接測った、重心の加速度と回転の勢いの変化
            acc, spin = st["acc"], st["dH"]
        elif "w" in st:
            w, dw = st["w"], st["dw"]
            acc = st["a"]+cross(dw, r)+cross(w, cross(w, r))
            I = st["R"]@s.J[:, None]@np.swapaxes(st["R"], -1, -2)
            spin = np.einsum("sfij,sfj->sfi", I, dw)+cross(w, np.einsum("sfij,sfj->sfi", I, w))
        else:
            acc, spin = np.zeros((n, F, 3)), 0.
        f = s.mass[:, None, None]*(acc+up)
        m = cross(r, f)+spin
        # 節が外部の物体に与える力。床の分配前に、作用点まわりの腕を含める。
        if "payload" in st:
            k, point, force = st["payload"]
            f[k] += force
            m[k] += cross(point-st["O"][k], force)
        for k, point, force in st.get("push", ()):
            f[k] += force
            m[k] += cross(point-st["O"][k], force)
        for k in range(n-1, 0, -1):
            p = s.p[k]
            f[p] += f[k]
            m[p] += m[k]+cross(st["O"][k]-st["O"][p], f[k])
        owner = np.array([k for k in range(n) for _ in s.of[k]], int)
        return dot(st["A"], m[owner]) if s.nq else np.zeros((0, F)), f, m

    def press(s, st, f=None, m=None):
        """床を押す力の中心 (F,2) m。床が引かないと釣り合わないコマは nan"""
        if f is None:
            _, f, m = s.wrench(st)
        O, f, m = st["O"][0], f[0], m[0]
        z = np.full((len(O), 2), np.nan)
        on = f[:, 2] > 1e-6*s.total*G
        # 起点の高さから床まで下ろした、力の向きに沿うずれ
        z[on] = O[on, :2]+(np.c_[-m[:, 1], m[:, 0]]-f[:, :2]*O[:, 2:])[on]/f[on, 2, None]
        return z

    def carry(s, st, tau, f, m, p, load):
        """床の力 load (点,F,3) を差し引いた関節の力。"""
        tau, f, m = tau.copy(), f.copy(), m.copy()
        for j in range(s.nq):
            on = s.under[j, s.touch_seg]
            tau[j] -= dot(st["A"][j], cross(p[on]-st["C"][j], load[on]).sum(0))
        for n, seg in enumerate(s.touch_seg):
            k = seg
            while k >= 0:
                f[k] -= load[n]
                m[k] -= cross(p[n]-st["O"][k], load[n])
                k = s.p[k]
        return tau, f, m

    # ---- 筋腱 ----
    def cords(s, st):
        """長さ (筋,F) と腕の長さ (筋,自由度,F)。腕が正なら、引くと自由度が正へ回る。"""
        F = st["O"].shape[1]
        L, arm = np.empty((len(s.lines), F)), np.zeros((len(s.lines), s.nq, F))
        pull = []
        for n, (seg, at) in enumerate(s.lines):
            p = s.points(st, seg, at)
            step = np.diff(p, axis=0)
            size = np.linalg.norm(step, axis=-1)
            L[n] = size.sum(0)
            u = step/np.maximum(size, 1e-12)[..., None]
            for k, (long, turns) in s.wraps[n].items():
                L[n] += long-size[k]-sum(a.sum(st["q"][j]) if isinstance(a, Arm) else a*st["q"][j] for j, a in turns)
                u[k] = 0
            net = np.zeros_like(p)      # 張力1Nのとき各点が受ける力
            net[:-1] += u
            net[1:] -= u
            for j in range(s.nq):
                on = s.under[j, seg]
                if on.any() and not on.all():
                    arm[n, j] = dot(st["A"][j], cross(p[on]-st["C"][j], net[on]).sum(0))
            for k, (_, turns) in s.wraps[n].items():
                for j, a in turns:
                    arm[n, j] += a(st["q"][j]) if isinstance(a, Arm) else a
                for i in (k, k+1):      # 巻き付く所では、両側の点とも関節へ向かって引く
                    d = st["C"][turns[0][0]]-p[i]
                    net[i] += d/np.maximum(np.linalg.norm(d, axis=-1), 1e-12)[:, None]
            pull.append((seg, net))
        return L, arm, pull


def hull(p):
    """床の点 (n,2) の凸の外形。点・線分のときはその端だけ。"""
    p = np.unique(np.round(np.asarray(p, float), 9), axis=0)
    if len(p) < 3:
        return p
    try:
        return p[ConvexHull(p).vertices]
    except QhullError:      # 一直線
        d = p-p.mean(0)
        t = d@np.linalg.svd(d)[2][0]
        return p[[t.argmin(), t.argmax()]]


def margin(c, p, ready=False):
    """支えの範囲の縁まで m。中なら正、外なら負。点・線分では0以下。支えが無ければ None。ready: p が外形のとき"""
    h = p if ready or not len(p) else hull(p)
    if not len(h):
        return None
    a, e = h, np.roll(h, -1, 0)-h
    t = np.clip(((c-a)*e).sum(1)/np.maximum((e*e).sum(1), 1e-18), 0, 1)
    far = np.linalg.norm(a+t[:, None]*e-c, axis=1).min()
    if len(h) < 3:
        return -float(far)
    inside = (e[:, 0]*(c-a)[:, 1]-e[:, 1]*(c-a)[:, 0] >= 0).all()
    return float(far if inside else -far)


def _least(A, b, w, free):
    """Ax=b を満たす中で Σw x² が最小の x。free の列だけ使う。"""
    r = np.zeros(A.shape[1])
    s = 1/np.sqrt(w[free])
    r[free] = s*(np.linalg.pinv(A[:, free]*s, rcond=1e-10)@b)
    return r


def share(p, W, friction, soft):
    """起点の代わりに床が受け持つ力 W=(力, 原点まわりのモーメント) を接点 p (n,3) へ分ける。
    3点を超えると答えは1つに決まらない。どの支持も同じ硬さのばね、とみなした分け方を返す。
    戻り値 (力 (n,3), 残った力 N, 残ったモーメント Nm)"""
    n = len(p)
    if not n:
        return np.zeros((0, 3)), float(np.linalg.norm(W[:3])), float(np.linalg.norm(W[3:]))
    K = np.zeros((n, 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -p[:, 2], p[:, 1], -p[:, 0]
    K -= np.swapaxes(K, 1, 2)
    A = np.concatenate([np.tile(np.eye(3), (1, n)), np.concatenate(list(K), 1)])
    big = max(np.linalg.norm(W[:3]), 1e-9)
    w = np.repeat(soft, 3)
    x = _least(A, W, w, np.ones(3*n, bool)).reshape(n, 3)
    side = np.linalg.norm(x[:, :2], axis=1)
    if (x[:, 2] < -1e-9*big).any() or (side > friction*x[:, 2]+1e-9*big).any() or np.abs(A@x.ravel()-W).max() > 1e-8*big:
        # 引っ張る・滑る点が出たときは、摩擦の円すいの中だけで探す。
        D = np.stack([np.cos(CONE), np.sin(CONE), np.ones(len(CONE))])
        B = np.zeros((3*n, len(CONE)*n))
        for k in range(n):
            B[3*k:3*k+3, k*len(CONE):(k+1)*len(CONE)] = D*np.array([friction[k], friction[k], 1])[:, None]
        tiny = 1e-5
        first = np.r_[np.full(3, 100.), np.ones(3)][:, None]     # 支えきれないときは、傾きの方を残す
        y, _ = nnls(np.concatenate([first*(A@B), tiny*np.sqrt(w)[:, None]*B]), np.r_[first[:, 0]*W/big, np.zeros(3*n)], maxiter=4000)
        x = (B@y*big).reshape(n, 3)
    rest = W-A@x.ravel()
    return x, float(np.linalg.norm(rest[:3])), float(np.linalg.norm(rest[3:]))


def tension(arm, tau, limit, spare=None):
    """筋腱の張力。Σ(張力/上限)² が最小になる分け方。arm (筋,自由度)。戻り値 (張力 N, 残った力 Nm)
    spare Nm を渡すと、Σ(残り/spare)² も一緒に小さくする。筋の少ない向きのために、ほかの筋へ無理な力を割り当てない。"""
    if not len(arm):
        return np.zeros(0), tau.copy()
    A = arm.T
    if spare is not None:
        y, _ = nnls(np.concatenate([A*limit/spare, np.eye(len(arm))]), np.r_[tau/spare, np.zeros(len(arm))])
        return y*limit, tau-A@(y*limit)
    w = 1/np.square(limit)
    big = max(np.abs(tau).max(), 1e-12)
    x = _least(A, tau, w, np.ones(len(arm), bool))
    if (x < -1e-9*np.abs(x).max()).any() or np.abs(A@x-tau).max() > 1e-9*big:
        # 引くことしかできない。残りを最小にしてから、使う筋だけで解き直す。
        s = limit/big
        y, _ = nnls(np.concatenate([A*s, 1e-6*np.abs(A*s).max()*np.eye(len(arm))]), np.r_[tau/big, np.zeros(len(arm))])
        x = y*limit
        again = _least(A, tau, w, x > 0)
        if (again >= 0).all() and np.linalg.norm(A@again-tau) <= np.linalg.norm(A@x-tau):
            x = again
    return x, tau-A@x
