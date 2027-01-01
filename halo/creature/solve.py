# Copyright (c) 2026 Lida
"""姿勢を作る（足を置く・つり合わせる・歩く周期）と、姿勢ごとの力を調べる。"""
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, QhullError

from .model import ARM, G, NOT, TOUCH, cross, hull, margin, share, tension
from .spec import CreatureError, Check, read_pose

UNMEASURED = dict(
    aero_N="姿勢と歩きに掛かる空気の力（羽ばたきは flap で別に調べる）", surface="皮膚・脂肪・羽・膜の変形と重なり",
    muscle_speed="fiber を書いていない筋の力−長さ・力−速度の関係、腱の伸び、活動の遅れ", wrap="1つの数で書いた、巻き付く腱の腕の長さが角度で変わる分",
    bone_strength="骨と靭帯の強さ", ground="柔らかい床・でこぼこの床・手や尾でつかむ力")
LAND = .06          # 着いた所へ荷重が移り切るまでの秒【仮】。硬い靴やひづめでは短い


# ---- 姿勢 ----
def reach(s, q, x, Q, target, tie=1e-2, rounds=60):
    """接点 {支持番号: (F,点,3)} を目標へ置く角度。余った自由度は、渡した角度 q の近くに保つ。
    可動域の端に当たった自由度は、内へ戻る向きにだけ動かす。戻り値 (q, 残ったずれ (F,) m)"""
    q0, q = q, np.clip(q, s.low, s.high)
    pick = np.concatenate([np.flatnonzero(s.touch_of == k) for k in target])
    goal = np.concatenate([np.moveaxis(t, 0, 1) for t in target.values()])
    seg, at = s.touch_seg[pick], s.touch_at[pick]
    moves = s.under[:, seg]
    use = np.flatnonzero(moves.any(1))
    I = np.eye(len(use))
    for n in range(rounds):
        st = s.fk(q, x, Q)
        p = s.points(st, seg, at)
        gap = goal-p
        J = cross(st["A"][use, None], p[None]-st["C"][use, None])*moves[use][:, :, None, None]   # (自由度,点,F,3)
        J = J.transpose(2, 1, 3, 0).reshape(len(q), -1, len(use))
        e = gap.transpose(1, 0, 2).reshape(len(q), -1)
        lam = tie*.35**n+1e-9
        b = np.einsum("fij,fi->fj", J, e)+lam*(q0-q)[:, use]
        H = np.swapaxes(J, 1, 2)@J+lam*I
        d = np.linalg.solve(H, b[..., None])[..., 0]
        stuck = (q[:, use] <= s.low[use]) & (d < 0) | (q[:, use] >= s.high[use]) & (d > 0)
        if stuck.any():
            keep = ~stuck
            H = H*keep[:, None]*keep[:, :, None]+I*~keep[:, None]
            d = np.linalg.solve(H, (b*keep)[..., None])[..., 0]*keep
        d *= np.minimum(1, .5/np.maximum(np.abs(d).max(1), 1e-12))[:, None]
        q = q.copy()
        q[:, use] = np.clip(q[:, use]+d, s.low[use], s.high[use])
        if n > 15 and np.abs(d).max() < 1e-12:
            break
    p = s.points(s.fk(q, x, Q), seg, at)
    return q, np.linalg.norm(goal-p, axis=-1).max(0)


def _tilt(deg):
    c, w = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
    return np.array([[[c, 0, w], [0, 1, 0], [-w, 0, c]]])


def _sole(s, k):
    """支持の点を、休止姿勢の並びのまま床へ平らに置いたときの、中心からの差 (点,3)"""
    at = s.touch_at[s.touch_of == k]
    d = at-at.mean(0)
    d[:, 2] = 0
    return d


def pose(s, p):
    """姿勢の定義 → (q (1,nq), x (1,3), Q (1,3,3), 足のずれ mm)。feet の支持は床 z=0 に平らに置く。"""
    c = Check()
    if c.keys(p, "poses", "姿勢"):
        read_pose(c, p, {j["id"]: j for j in s.d["joints"]}, {v["id"]: v for v in s.supports}, "姿勢")
    if c.errors:
        raise CreatureError(c.errors)
    q = s.angles(p.get("joints", {}), s.rest())
    x = np.array([p.get("root", s.at[0])], float)
    Q = _tilt(p.get("pitch", 0.))
    feet = p.get("feet", {})
    if not feet:
        return q, x, Q, None
    ids = [v["id"] for v in s.supports]
    target = {ids.index(k): (np.r_[xy, 0.]+_sole(s, ids.index(k)))[None] for k, xy in feet.items()}
    goal = np.concatenate([v[0, :, :2] for v in target.values()])
    base = q
    for _ in range(30 if p.get("balance") else 1):
        q, miss = reach(s, base, x, Q, target)
        if not p.get("balance"):
            break
        # 重心を、足を置いた場所の中央の真上へ寄せる。数値のときは、縁までその余裕ができる所で止める。
        c = s.drop(s.centre(s.fk(q, x, Q)))[0]
        d, want = goal.mean(0)-c, p["balance"]
        if want is not True:
            a, b = 0., 1.
            if margin(c, goal) >= want:
                break
            for _ in range(50):
                h = (a+b)/2
                a, b = (a, h) if margin(c+h*d, goal) >= want else (h, b)
            d = d*b
        if np.linalg.norm(d) < 1e-10:
            break
        x = x+np.r_[d, 0]
    return q, x, Q, float(miss[0]*1000)


# ---- 調べる ----
def settle(on, dt, cyclic=False):
    """着いている点 (F,点) → 荷重を受け持てる割合 0〜1。着いた直後と離れる直前は小さく、LAND 秒で移り切る"""
    F = len(on)
    out = np.zeros(on.shape)
    for j in range(on.shape[1]):
        v = np.tile(on[:, j], 3) if cyclic else on[:, j]
        edge = np.flatnonzero(np.diff(np.r_[False, v, False].astype(int))).reshape(-1, 2)
        r = np.zeros(len(v))
        for a, b in edge:
            n = np.arange(b-a)+.5
            head = np.ones(b-a) if a == 0 else np.clip(n*dt/LAND, 0, 1)         # 初めから着いている所は、着いた瞬間が分からない
            tail = np.ones(b-a) if b == len(v) else np.clip(((b-a)-n)*dt/LAND, 0, 1)
            r[a:b] = np.minimum(head, tail)
        r = r*r*(3-2*r)
        out[:, j] = r[F:2*F] if cyclic else r
    return out


def forces(s, st, touch=None, dt=None, cyclic=False):
    """各コマの力。touch (F,点) を省くと、床に触れている点を使う。dt を渡すと、着く・離れる瞬間に荷重が段にならないように移す。"""
    F = st["O"].shape[1]
    p = s.points(st, s.touch_seg, s.touch_at)
    on = (p[..., 2].T <= TOUCH) if touch is None else touch
    tau, f, m = s.wrench(st)
    ready = None if dt is None else np.maximum(settle(np.asarray(on, bool), dt, cyclic), 1e-4)
    com = s.centre(st)
    base = st["O"][0]*[1, 1, 0]
    load = np.zeros((len(s.touch_seg), F, 3))
    short, twist = np.zeros(F), np.zeros(F)
    static, press = np.full(F, np.nan), np.full(F, np.nan)
    about = m[0]+cross(st["O"][0]-base, f[0])
    zmp = s.press(st, f, m)
    push = np.isfinite(zmp).all(1)
    rough = np.array([v["friction"] for v in s.supports])
    for k in range(F):
        j = np.flatnonzero(on[k])
        count = np.bincount(s.touch_of[j], minlength=len(s.supports))
        x, short[k], twist[k] = share(p[j, k]-base[k], np.r_[f[0, k], about[k]], rough[s.touch_of[j]],
                                       count[s.touch_of[j]].astype(float) if ready is None else count[s.touch_of[j]]/ready[k, j])
        load[j, k] = x
        if len(j):
            edge = hull(p[j, k, :2])
            static[k] = margin(s.drop(com[k]), edge, True)
            if push[k]:
                press[k] = margin(zmp[k], edge, True)
    tau, f, m = s.carry(st, tau, f, m, p, load)
    return dict(tau=tau, joint_f=f, joint_m=m, p=p, on=on, load=load, com=com, zmp=zmp,
                static=static, press=press, short_N=short, short_Nm=twist)


def hill(length, speed):
    """線維の長さ（ちょうどよい長さとの比）と、縮む速さ（最大の速さとの比、縮むとき正）→ 出せる力の割合（自分で出す分, 引き伸ばされて出る分）
    力−長さは Thelen 2003 の釣り鐘形（幅 0.45）、力−速さは Hill の直角双曲線（形 0.25）、伸ばされる側は 1.4 倍まで"""
    pull = np.exp(-np.square(length-1)/.45)
    v = np.clip(speed, -1, 1)
    fast = np.where(v >= 0, (1-v)/(1+np.maximum(v, 0)/.25), 1+.4*np.maximum(-v, 0)/(np.maximum(-v, 0)+.08))     # .08 は、止まっている所で傾きがつながる値
    passive = np.where(length > 1, np.expm1(4*np.maximum(length-1, 0)/.6)/np.expm1(4.), 0)
    return pull*np.maximum(fast, 0), passive


def able(s, L, dt=None):
    """長さ (筋,F) → その長さと速さで出せる力 N (筋,F) と、線維の長さの比・速さの比。fiber の無い筋は max_force のまま"""
    top = np.array([m["max_force"] for m in s.muscles], float)[:, None]
    limit, size, speed = np.repeat(top, L.shape[1], 1), np.full(L.shape, np.nan), np.full(L.shape, np.nan)
    v = np.zeros_like(L) if dt is None or L.shape[1] < 3 else np.gradient(L, dt, axis=1)
    for n, m in enumerate(s.muscles):
        if "fiber" not in m:
            continue
        size[n] = 1+(L[n]-m["rest_length"])/m["fiber"]      # 腱は伸びず、rest_length のとき線維がちょうどよい長さ、とみなす
        speed[n] = -v[n]/(m["fiber"]*m.get("speed", 10.))
        a, p = hill(size[n], speed[n])
        limit[n] = top[n]*np.maximum(a+p, .02)
    return limit, size, speed


def tendons(s, st, r, spare=None, dt=None):
    """筋腱の長さ・腕・張力。上限の無い筋があると分け方を決められないので、張力は None。dt: 筋の縮む速さを数えるときの1コマの秒数"""
    L, arm, pull = s.cords(st)
    F = L.shape[1]
    out = dict(length=L, arm=arm, force=None, rest=None, covered=np.zeros(s.nq, bool), bone=None)
    if not len(s.lines) or any("max_force" not in m for m in s.muscles):
        return out
    hard, size, speed = able(s, L, dt)
    limit = np.array([m["max_force"] for m in s.muscles], float)
    cover = (np.abs(arm) > ARM).any((0, 2))
    T, rest = np.zeros((len(limit), F)), np.zeros((s.nq, F))
    if cover.any():
        for k in range(F):
            T[:, k], rest[cover, k] = tension(arm[:, cover, k], r["tau"][cover, k], hard[:, k], spare)
    # 関節の面が受ける力＝外からの力＋またぐ筋腱が引き寄せる力
    bone = r["joint_f"].copy()
    for n, (seg, net) in enumerate(pull):
        for k in range(1, len(s.names)):
            a = np.array([_below(s, x, k) for x in seg])
            if a.any() and not a.all():
                bone[k] -= net[a].sum(0)*T[n, :, None]
    out.update(force=T, rest=rest, covered=cover, bone=bone, limit=limit, able=hard, fiber=size, speed=speed)
    return out


def _below(s, k, top):
    while k >= 0:
        if k == top:
            return True
        k = s.p[k]
    return False


def _sunk(s, st):
    """中心線が床より下を通る節 {名前: 最も深い mm}。太さは数えない。"""
    z = np.minimum(st["O"][..., 2], st["O"][..., 2]+np.einsum("sfj,sj->sf", st["R"][..., 2, :], s.tip)).min(1)
    return {s.names[k]: _r(-z[k]*1000, 1) for k in np.flatnonzero(z < -TOUCH)}


def _problems(rows):
    return [why for bad, why in rows if bad]


def _r(v, n=4):
    return np.round(np.asarray(v, float), n).tolist()


def report(s, q, x, Q, miss=None):
    """止まった姿勢の検査結果（JSON にそのまま書ける）。"""
    st = s.fk(q, x, Q)
    r = forces(s, st)
    c = tendons(s, st, r)
    out = q[0] < s.low-1e-9
    out |= q[0] > s.high+1e-9
    weight = s.total*G
    held = r["short_N"][0] < 1e-6*weight and r["short_Nm"][0] < 1e-6*weight
    supports = {}
    for k, v in enumerate(s.supports):
        a = s.touch_of == k
        f = r["load"][a, 0].sum(0)
        supports[v["id"]] = dict(kind=v["kind"], touching=bool(r["on"][0, a].any()), height_mm=_r(r["p"][a, 0, 2].min()*1000, 2),
            force_N=_r(f, 3), share=_r(f[2]/weight) if held else NOT,
            over_max=bool(np.linalg.norm(f) > v["max_load"]) if "max_load" in v else NOT)
    joints = {}
    for k, n in enumerate(s.joint):
        if n:
            joints[n] = dict(force_N=_r(np.linalg.norm(r["joint_f"][k, 0]), 3),
                bone_N=_r(np.linalg.norm(c["bone"][k, 0]), 3) if c["bone"] is not None else NOT,
                dof={s.dof[j][1]: dict(angle_deg=_r(np.rad2deg(q[0, j]), 3), torque_Nm=_r(r["tau"][j, 0]), in_range=not bool(out[j])) for j in s.of[k]})
    muscles = {}
    for n, m in enumerate(s.muscles):
        T = None if c["force"] is None else c["force"][n, 0]
        muscles[m["id"]] = dict(length_m=_r(c["length"][n, 0], 5),
            stretch=_r(c["length"][n, 0]/m["rest_length"]) if "rest_length" in m else NOT,
            arm_mm={" ".join(s.dof[j]): _r(a*1000, 3) for j, a in enumerate(c["arm"][n, :, 0]) if abs(a) > ARM},
            force_N=NOT if T is None else _r(T, 3), use=NOT if T is None else _r(T/m["max_force"]))
    height = min([float(v) for v in r["p"][:, 0, 2]], default=None)
    over = [k for k, v in supports.items() if v["over_max"] is True]+[k for k, v in muscles.items() if v["use"] != NOT and v["use"] > 1]
    sunk = _sunk(s, st)
    bad = _problems([(not held, "この姿勢では支えきれません"), (out.any(), "可動域の外です"), (bool(over), "上限を超えています："+" ".join(over)),
        (miss is not None and miss > .1, f"足が {miss or 0:.1f}mm 届きません"), (height is not None and height < -TOUCH, "支持の点が床より下です"),
        (bool(sunk), "床より下を通る節："+" ".join(sunk))])
    return dict(ok=not bad, problems=bad, name=s.name, basis=s.d["basis"], total_kg=_r(s.total), com_m=_r(r["com"][0], 5),
        support=dict(polygon_margin_mm=_r(r["static"][0]*1000, 3) if r["on"].any() else NOT, held=bool(held),
                     unheld_N=_r(r["short_N"][0], 6), unheld_Nm=_r(r["short_Nm"][0], 6),
                     note="接点が3つより多い、または横へ押し合える所は、同じ硬さのばねとみなした分け方"),
        supports=supports, joints=joints, muscles=muscles,
        torque_left_Nm={" ".join(s.dof[j]): _r(c["rest"][j, 0]) if c["covered"][j] else NOT for j in range(s.nq)},
        foot_miss_mm=NOT if miss is None else _r(miss, 6), lowest_support_mm=NOT if height is None else _r(height*1000, 3),
        out_of_range=[" ".join(s.dof[j]) for j in np.flatnonzero(out)], not_measured={k: f"{NOT}（{v}）" for k, v in UNMEASURED.items()})


# ---- 歩く ----
def smooth5(t):
    return t*t*t*(10+t*(6*t-15))


class Walk:
    """一定の速さで +X へ進む1周期。床に置いた足は世界に留め、重心は、支えの内側を押し続ける道筋を解く。

    押す点は、前後の短い時間に着いている足のどの組み合わせにも入る点の平均。平均する点が全部その瞬間の
    支えに入っているので、足を上げる・着く瞬間にも外へ出ない。
    重心の道筋は、重さを1点・高さを一定とみなした式 c − (h/g)c″ = p を、周期の波ごとに解く。
    脚や尾を振る勢いで実際の押す点がずれる分は、全身の力学で測って p へ戻す。
    near は、押す点を足の中央へ寄せる強さ。小さいほど縁から離れるが、体の揺れが大きくなる。
    """
    def __init__(s, model, gait=None, frames=None, fix=6, near=.3):
        s.near = near
        s.m, s.g = model, dict(model.d["gait"] if gait is None else gait)
        F = s.F = frames or s.g.get("frames", 120)
        T = s.g["period"]
        s.dt, s.t = T/F, np.arange(F)*T/F
        s.speed = s.g["stride"]/T
        p = model.d["poses"][s.g["pose"]]
        q0, x0, Q0, miss = pose(model, p)
        ids = [v["id"] for v in model.supports]
        s.on = np.zeros((F, len(model.touch_seg)), bool)
        s.step = np.zeros((F, len(ids)), int)      # 何歩目か。同じ番号の間は同じ場所に着いている
        s.sole, s.land = {}, {}
        target, W, P = {}, 0., 0.
        duty = s.g["duty"]
        for name, phase in s.g["phase"].items():
            k = ids.index(name)
            u = s.t/T-phase
            n = np.floor(u+1e-12)
            u = np.clip(u-n, 0, 1)
            air = np.clip((u-duty)/(1-duty), 0, 1)
            foot = np.empty((F, 3))
            foot[:, 0] = p["feet"][name][0]+s.g["stride"]*(n+phase+duty/2+smooth5(air))
            foot[:, 1] = p["feet"][name][1]
            foot[:, 2] = s.g["lift"]*64*(air*(1-air))**3
            s.sole[k] = _sole(model, k)
            s.land[k] = np.array([p["feet"][name][0]+s.g["stride"]*(phase+duty/2), p["feet"][name][1]])
            target[k] = foot[:, None]+s.sole[k]
            down = u < duty
            s.on[:, model.touch_of == k] = down[:, None]
            s.step[:, k] = n
            w = np.where(down, np.sin(np.pi*u/duty)**2, 0)[:, None]
            W, P = W+w, P+w*foot[:, :2]
        s.held = bool((W > 1e-6).all())            # 支えの無い瞬間があると、押す点を決められない
        go = np.c_[s.speed*s.t, 0*s.t]
        aim = s._aim() if s.held else None
        s.plan = "支えの重なり" if aim is not None else "足の重みつき平均"
        if aim is None:
            aim = np.where(W > 1e-6, P/np.maximum(W, 1e-6), go+x0[0, :2])
        aim = aim-go
        h = model.centre(model.fk(q0, x0, Q0))[0, 2]
        wave = 1/(1+h/(G*model.up[2])*(2*np.pi*np.fft.rfftfreq(F, s.dt))**2)[:, None]
        Q = np.repeat(Q0, F, 0)
        q = np.repeat(q0, F, 0)
        off = model.centre(model.fk(q0, x0, Q0))[:, :2]-x0[:, :2]
        lean = h*model.up[:2]/model.up[2]           # 傾いた床では、重心を坂の上の側へずらす
        push, best = aim.copy(), None
        for n in range(fix):
            c = np.fft.irfft(np.fft.rfft(push, axis=0)*wave, F, axis=0)+go+lean
            x = np.c_[c-off, np.full(F, x0[0, 2])]
            s.q, miss = reach(model, np.repeat(q0, F, 0), x, Q, target)
            s.x, s.Q = x, Q
            s.st = s.state()
            off = model.centre(s.st)[:, :2]-x[:, :2]
            zmp = model.press(s.st)
            gap = aim+go-zmp
            worst = np.linalg.norm(gap, axis=1).max() if s.held and np.isfinite(gap).all() else np.inf
            score = max(worst, 0.)+10*miss.max()
            if best is None or score < best[0]:
                best = score, s.q, x, s.st, miss
            # 足が届かない・浮き上がるほど乱れたら、直しを重ねても良くならない。
            if not np.isfinite(worst) or miss.max() > .002 or worst < 1e-3:
                break
            push = push+gap*.8
        _, s.q, s.x, s.st, s.miss = best
        s.r = forces(model, s.st, s.on, s.dt, True)
        s.c = tendons(model, s.st, s.r, dt=s.dt)

    def _aim(s):
        """押す点の道筋 (F,2)。支えが点や線になる瞬間がある歩き方では None。"""
        F, stride = s.F, np.array([s.g["stride"], 0])
        count = s.m.touch_of
        down = [tuple(k for k in s.land if s.on[f, count == k].any()) for f in range(F)]
        planes, spots = {}, {}

        def shape(f):
            """f コマ目の支えの、縁の式（向き・位置）と着いている点。周期の外は1歩ずらす。"""
            turn_, f = divmod(f, F)
            key = tuple((k, int(s.step[f, k])+turn_) for k in down[f])
            if key not in planes:
                p = np.concatenate([s.land[k]+n*stride+s.sole[k][:, :2] for k, n in key])
                planes[key], spots[key] = ConvexHull(p).equations, p
            return key

        best = None
        for m in sorted({max(3, round(F*v)) for v in (.02, .03, .04, .05, .065, .08, .1, .125)}):
            got, worst, path = {}, np.inf, np.empty((F+2*m, 2))
            for f in range(-m, F+m):
                try:
                    keys = tuple(sorted({shape(j) for j in range(f-m, f+m+1)}))
                except QhullError:
                    return None
                if keys not in got:
                    E = np.concatenate([planes[k] for k in keys])
                    mid = np.concatenate([spots[k] for k in keys]).mean(0)
                    # 縁までの余裕 r を大きく、中央からの離れを小さく
                    A = np.r_[np.c_[E[:, :2], np.ones(len(E)), np.zeros((len(E), 2))],
                              [[1, 0, 0, -1, 0], [-1, 0, 0, -1, 0], [0, 1, 0, 0, -1], [0, -1, 0, 0, -1]]]
                    r = linprog([0, 0, -1, s.near, s.near], A, np.r_[-E[:, 2], mid[0], -mid[0], mid[1], -mid[1]], bounds=[(None, None)]*3+[(0, None)]*2)
                    got[keys] = r.x[:3] if r.status == 0 else np.array([0, 0, -1.])
                path[f+m] = got[keys][:2]
                worst = min(worst, got[keys][2])
            if worst > 0 and (best is None or worst > best[0]*.95):
                w = np.cos(np.linspace(-np.pi/2, np.pi/2, 2*m+3)[1:-1])**2
                best = max(worst, best[0] if best else 0), np.stack([np.convolve(path[:, i], w/w.sum(), "valid") for i in (0, 1)], 1)
        return None if best is None else best[1]

    def _diff(s, v, drift=0.):
        """周期の中心差分（1階・2階）。drift は1周期で進む量。"""
        a, b = np.roll(v, 1, 0), np.roll(v, -1, 0)
        a[0] -= drift
        b[-1] += drift
        return (b-a)/(2*s.dt), (a-2*v+b)/s.dt**2

    def state(s):
        qd, qdd = s._diff(s.q)
        v, a = s._diff(s.x, np.array([s.g["stride"], 0, 0]))
        return s.m.fk(s.q, s.x, s.Q, qd, qdd, v, a)

    def slip(s, st=None):
        """着いている点が床をずれた量 m。組んだ骨の位置から測る。戻り値 (となりのコマとの最大, 着いた所からの最大)"""
        p = s.m.points(s.st if st is None else st, s.m.touch_seg, s.m.touch_at)
        near, far = 0., 0.
        for k in range(len(p)):
            v, step = p[k, :, :2], s.step[:, s.m.touch_of[k]]
            for n in np.unique(step):
                j = np.flatnonzero((step == n) & s.on[:, k])
                if len(j) > 1:
                    near = max(near, np.linalg.norm(np.diff(v[j], axis=0), axis=1).max())
                    far = max(far, np.linalg.norm(v[j]-v[j[0]], axis=1).max())
        return float(near), float(far)

    def report(s):
        m, r, c = s.m, s.r, s.c
        weight = m.total*G
        near, far = s.slip()
        all_ = r["load"].sum(0)
        need = np.linalg.norm(all_[:, :2], axis=1)/np.maximum(all_[:, 2], 1e-9)
        wide = (s.q <= m.low+1e-9) | (s.q >= m.high-1e-9)
        part = {v["id"]: r["load"][m.touch_of == k].sum(0)[:, 2]/weight for k, v in enumerate(m.supports)}
        low = np.where(s.on.T, np.inf, r["p"][..., 2]).min()
        peak = np.abs(r["tau"]).max(1)
        force = c["force"]
        over = [] if force is None else [v["id"] for n, v in enumerate(m.muscles) if (force[n] > c["able"][n]*(1+1e-9)).any()]
        over += [v["id"] for k, v in enumerate(m.supports) if "max_load" in v and np.linalg.norm(r["load"][m.touch_of == k].sum(0), axis=1).max() > v["max_load"]]
        sunk = _sunk(m, s.st)
        bad = _problems([(not s.held, "どの足も着いていない瞬間があります（跳ぶ動きは未対応）"),
            (s.held and r["short_N"].max()+r["short_Nm"].max() > 1e-4*weight, "床が押す力だけでは支えきれないコマがあります"),
            (s.held and not np.nanmin(r["press"]) > 0, "押す点が支えの外へ出ます"), (s.miss.max() > 1e-4, f"足が最大 {s.miss.max()*1000:.1f}mm 届きません"),
            (far > 1e-4, f"着いた足が最大 {far*1000:.1f}mm 滑ります"), (low < -1e-6, "上げた足が床より下を通ります"), (bool(sunk), "床より下を通る節："+" ".join(sunk)), (bool(over), "上限を超えています："+" ".join(over))])
        return dict(ok=not bad, problems=bad, name=m.name, basis=m.d["basis"], plan=s.plan, frames=s.F, period_s=s.g["period"], speed_m_s=_r(s.speed),
            supports_down=dict(least=int(min(len(set(m.touch_of[v])) for v in s.on)), most=int(max(len(set(m.touch_of[v])) for v in s.on))),
            press_margin_mm=dict(least=_r(np.nanmin(r["press"])*1000, 2), median=_r(np.nanmedian(r["press"])*1000, 2)) if s.held else NOT,
            com_margin_mm=dict(least=_r(np.nanmin(r["static"])*1000, 2)) if s.held else NOT,
            sway_mm=_r(np.ptp(s.x-np.c_[s.speed*s.t, 0*s.t, 0*s.t], axis=0)*1000, 1),
            unheld_N=_r(r["short_N"].max(), 6), unheld_Nm=_r(r["short_Nm"].max(), 6),
            slip_mm=dict(per_frame=_r(near*1000, 5), from_landing=_r(far*1000, 5)), foot_miss_mm=_r(s.miss.max()*1000, 5),
            lowest_air_mm=_r(low*1000, 3) if np.isfinite(low) else NOT, friction_need=_r(need.max()),
            load_share={k: dict(peak=_r(v.max()), mean=_r(v.mean())) for k, v in part.items()},
            torque_peak_Nm={" ".join(m.dof[j]): _r(v, 3) for j, v in enumerate(peak)},
            at_limit=[" ".join(m.dof[j]) for j in np.flatnonzero(wide.any(0))],
            muscles={v["id"]: dict(length_m=_r([c["length"][n].min(), c["length"][n].max()], 5),
                stretch=_r(np.array([c["length"][n].min(), c["length"][n].max()])/v["rest_length"]) if "rest_length" in v else NOT,
                force_peak_N=_r(c["force"][n].max(), 2) if c["force"] is not None else NOT,
                over_max=bool((c["force"][n] > c["able"][n]*(1+1e-9)).any()) if c["force"] is not None else NOT) for n, v in enumerate(m.muscles)},
            not_measured={k: f"{NOT}（{v}）" for k, v in UNMEASURED.items()})
