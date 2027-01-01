# Copyright (c) 2026 Lida
"""全身の筋骨格シミュレーション。筋が出せる力と床の力だけで、動きを前へ進めて解く。

creature/human.py は、出来た動きから要る力を求める（逆向き）。ここは反対に、力から動きを作る。
  体   : 骨盤・胸・上胸・頭・両腕・両脚の14個の節。重さ・重心・回りにくさは move/body.py
  筋   : human.json の22種×左右。上限、姿勢で変わる腕の長さ、縮む速さ、力の立ち上がりの遅れを守る
  床   : 着いている点だけが押せる。引っ張らず、横は摩擦まで。骨盤を外から動かす力は無い
  制御 : お手本の姿勢へ近づく力を、毎刻み、筋の働き 0〜1 と床の力の中から選ぶ。届かない分は、遅れや崩れとして動きに出る
どの節も同じ質量の式でつながるので、脚で押した力・胴の回る勢いは、肩を通って腕へ伝わる。
指・足の指・手首・鎖骨は、付いている節と一緒に動く（お手本の形のまま）。"""
import numpy as np

from ..creature import solve as inverse
from ..move.tools import log, slerp
from .muscle import FAST, HOLD, RISE

NODE = ["Pelvis", "Chest", "UpperChest", "Head"]+[f"{b}.{s}" for s in "LR" for b in ("UpperArm", "Forearm", "UpperLeg", "LowerLeg", "Foot")]
UP = dict(Chest="Pelvis", UpperChest="Chest", Head="UpperChest", UpperArm="UpperChest", Forearm="UpperArm", UpperLeg="Pelvis", LowerLeg="UpperLeg", Foot="LowerLeg")
QUICK = dict(Chest=FAST["胴"], UpperChest=FAST["胴"], Head=14., UpperArm=FAST["肩"], Forearm=FAST["肘"], UpperLeg=FAST["股"], LowerLeg=FAST["膝"], Foot=FAST["足首"])
BARE = dict(Chest=.3, UpperChest=.5, Head=.6, UpperArm=.5, UpperLeg=.9, Foot=.9)       # 筋を付けていない向き（股のひねり、足首の左右、首など）が受けられる力 Nm/kg。制作用の値
RATE = 240                      # 1秒を何刻みで解くか
FALL = .060                     # 力が抜ける時定数（秒）
SPRING = 5.                     # お手本へ戻る速さ（1秒に何回揺れるばねか）
GRAVITY = np.array([0, 0, 9.80665])


def skew(v):
    o = np.zeros(v.shape[:-1]+(3, 3))
    o[..., 0, 1], o[..., 0, 2], o[..., 1, 2] = -v[..., 2], v[..., 1], -v[..., 0]
    return o-np.swapaxes(o, -1, -2)


def turn(w):
    """回転ベクトル (…,3) → 回転"""
    a = np.linalg.norm(w, axis=-1)[..., None, None]
    K = skew(w)
    s = np.where(a > 1e-8, np.sin(a)/np.maximum(a, 1e-8), 1.)
    c = np.where(a > 1e-8, (1-np.cos(a))/np.maximum(a*a, 1e-16), .5)
    return np.eye(3)+s*K+c*(K@K)


def box(H, g, lo, hi, x, rounds=120):
    """½xᵀHx−gᵀx を lo〜hi の中で最小にする。中にある値だけで解き、先に当たった端から留める。留めた値は、離した方が良くなる時だけ離す"""
    move = hi-lo > 1e-9
    if not move.all():                                          # 動かせない値（浮いている足の点など）は、先に外す
        y = lo.copy()
        y[move] = box(H[np.ix_(move, move)], g[move]-H[np.ix_(move, ~move)]@lo[~move], lo[move], hi[move], x[move], rounds)
        return y
    z = 1/np.sqrt(np.diag(H))                                   # 大きさをそろえて、誤差が広がらないようにする
    H, g, lo, hi = H*z[:, None]*z, g*z, lo/z, hi/z
    x = np.clip(x/z, lo, hi)
    d = H@x-g
    held = (x <= lo) & (d > 0) | (x >= hi) & (d < 0)
    small = 1e-6*(1e-3+np.abs(g).max())
    for n in range(rounds):
        k = np.flatnonzero(~held)
        s = np.zeros_like(x)
        if len(k):
            s[k] = -np.linalg.solve(H[np.ix_(k, k)], d[k])
        with np.errstate(divide="ignore", invalid="ignore"):
            room = np.where(s > 0, (hi-x)/s, np.where(s < 0, (lo-x)/s, np.inf))
        room[held] = np.inf
        step = max(float(room.min()), 0.)
        if step >= 1:
            x = np.clip(x+s, lo, hi)
            d = H@x-g
            gain = np.where(held, np.where(x <= lo, -d, d), 0)
            if gain.max() <= small:
                break
            held = held & ~(gain > (small if n < 40 else .999*gain.max()))
            continue
        far = step                                              # 良くなる間は、いくつかまとめて留める
        for m in (12, 4):
            b = float(np.partition(room, min(m, len(room)-1))[min(m, len(room)-1)])
            if n < 40 and b <= 1:
                y = np.clip(x+b*s, lo, hi)-x
                if d@y+.5*y@(H@y) < step*(d@s)+.5*step*step*(s@(H@s)):
                    far = b
                    break
        hit = room <= far*(1+1e-9)
        x = np.clip(x+far*s, lo, hi)
        x = np.where(hit, np.where(s > 0, hi, lo), x)
        held = held | hit
        d = H@x-g
    box.rounds = n
    return x*z


class Whole:
    """1人分。fit: creature.human.Fit(…, hill=True)、strong: 出せる力の倍率"""
    def __init__(s, fit, strong=1.):
        s.fit, s.m, s.strong = fit, fit.m, strong
        m = s.m
        s.at = [m.i[n] for n in NODE]                               # 節 → 身体の模型の番号
        s.up = [-1]+[NODE.index(UP[n.split(".")[0]]+("."+n[-1] if UP[n.split(".")[0]]+"."+n[-1] in NODE else "")) for n in NODE[1:]]
        n = len(NODE)
        s.path = np.zeros((n, n), bool)                             # [節, 関節] その関節を回すと動くか。[:,0] は骨盤
        for k in range(n):
            j = k
            while j >= 0:
                s.path[k, j] = True
                j = s.up[j]
        s.mass, s.com, s.J = m.mass[s.at], m.com[s.at], m.J[s.at]
        s.own = {m.i[n]: k for k, n in enumerate(NODE)}             # 身体の模型の節 → 動く節（重さの無い節は、付いている節）
        for k in range(len(m.names)):
            j = k
            while j not in s.own:
                j = m.p[j]
            s.own[k] = s.own[j]
        s.floor = [k for k, v in enumerate(m.touch_of)]
        s.soft = np.repeat([dict(Chest=1.5, UpperChest=1.5, Head=.4, UpperArm=.35, Forearm=.2, Foot=.3).get(n.split('.')[0], .8) for n in NODE[1:]], 3)      # 関節まわりの組織の粘り Nm s/rad。制作用の値
        s.help = .15, .5                                            # 骨盤を補助してよい力（体重比）と回す力（Nm/kg）。0, 0 で補助なし。使った量は結果の aid に残る
        s.calm, s.early, s.rate = .020, .05, .35                    # 練習：足す加速のなめらかさ（秒）、早める時間（秒）、1回に足す割合
        s.pull = .3                                                 # この角度（ラジアン）より大きな遅れは、同じ強さで引き戻す
        s.tight = np.ones(n-1)                                        # 戻す速さの倍率（関節ごと）
        s.sway = 2., 2., 3., 2.5, 2.5, 2.5                             # 骨盤を戻す速さ（1秒に何回揺れるばねか）。立つ体は逆さの振り子なので、前後左右はゆっくり
        s.yield_ = .6
        s.hold = 1.5, 1.5                                             # 骨盤の場所と向きを優先する度合い
        s.care = np.array([3. if 'arm' in n.lower() else 1.5 for n in NODE[1:]])                                    # 姿勢を優先する度合い（関節ごと）
        quick = np.array([QUICK[n.split(".")[0]] for n in NODE[1:]])
        s.quick = np.repeat(quick, 3)
        # 関節の軸（親の節から見た向き）と、筋のデータだけでは足りない分の上限 Nm/kg
        s.frame, s.extra = np.tile(np.eye(3), (n-1, 1, 1)), np.full((n-1, 3), .06)
        for k in range(1, n):
            of = m.of[s.at[k]]
            if len(of) == 3:
                s.frame[k-1] = m.axes[of]
                bare = np.array([not any(("joint" in v and (v["joint"], v["dof"]) == m.dof[j]) for q in m.muscles for v in q["path"]) for j in of])
                name = NODE[k].split(".")[0]
                s.extra[k-1, bare] = BARE[name]
        s.hinge = np.array([n.split(".")[0] in ("LowerLeg", "Forearm") for n in NODE[1:]])

    def guide(s, D, P, touch, dt):
        """お手本を、刻みごとの目標と、筋の腕の長さへ直す"""
        m, fit = s.m, s.fit
        st = fit.state(D, P, dt)
        L, arm, _ = m.cords(st)
        _, size, _ = inverse.able(m, L)
        long = np.where(np.isfinite(size), np.exp(-np.square(np.nan_to_num(size, nan=1.)-1)/.45), 1.)
        R, O = st["R"], st["O"]
        F = R.shape[1]
        r = R[s.at]                                                 # (節,F,3,3)
        up = [0]+s.up[1:]
        rel = np.swapaxes(r[up], -1, -2)@r
        rel[0] = r[0]
        off = np.einsum("nfji,nfj->nfi", r[up], O[s.at]-O[np.array(s.at)[up]])
        off[0] = O[s.at[0]]
        # 筋1本が 1N で引くときの、関節ごとの力の向き（親の節から見た向き）
        B = np.zeros((F, len(m.muscles), len(NODE)-1, 3))
        ax = np.zeros((F, len(NODE)-1, 3))
        for k in range(1, len(NODE)):
            for j in m.of[s.at[k]]:
                a = np.einsum("fji,fj->fi", r[s.up[k]], st["A"][j])
                B[:, :, k-1] += arm[:, j].T[:, :, None]*a[:, None]
                ax[:, k-1] = a
        _, on = inverse_support(fit, D, P, dt, touch)
        p = m.points(st, m.touch_seg, m.touch_at)
        seg = np.array([s.own[x] for x in m.touch_seg])
        p = np.einsum("pfji,pfj->pfi", r[seg], p-O[np.array(s.at)[seg]])        # 床に着く点（動く節から見た場所）
        d = lambda v: np.gradient(v, dt, axis=1)
        w = np.zeros((len(NODE), F, 3))
        for k in range(len(NODE)):                                   # 親から見た、関節の回る速さ
            q = log(rel[k][1:]@np.swapaxes(rel[k][:-1], -1, -2))/dt
            w[k] = np.concatenate([q[:1], (q[1:]+q[:-1])/2, q[-1:]])
        return dict(rel=rel, off=off, doff=d(off), ddoff=d(d(off)), w=w, dw=d(w), B=B, ax=ax, on=on, p=p, seg=seg, long=long,
                    top=np.array([v["max_force"] for v in m.muscles])*s.strong)

    def run(s, D, P, touch, dt, spring=SPRING, ahead=.02, learn=6):
        """お手本（骨の回転 D・位置 P、骨格の単位）→ 力で解いた動き。learn: 遅れた分を見越して、早めに力を入れる練習の回数"""
        g = s.guide(D, P, touch, dt)
        F = g["rel"].shape[1]
        from scipy.ndimage import gaussian_filter1d
        calm = lambda v: gaussian_filter1d(v, s.calm/dt, axis=0, mode="nearest")
        more, best, rate = np.zeros((F, len(NODE)-1, 3)), None, s.rate       # 練習で足す、早めの加速
        kp, kd = (2*np.pi*spring)**2, 2*(2*np.pi*spring)
        shift = max(int(round(s.early/dt)), 1)
        s.story = []
        for n in range(learn+1):
            try:
                o = s._pass(g, dt, spring, ahead, more)
                miss = float(np.sqrt((o["gap"]**2).sum(-1).mean()))
            except FloatingPointError:
                if best is None:
                    raise
                miss = np.inf
            s.story.append(round(float(np.degrees(miss)), 2))
            if best is None or miss < best[0]:
                best = miss, o, more
            else:                                                          # 足しすぎて悪くなったら、いちばん良かった所へ戻り、足す量を減らす
                rate *= .5
            m, o, more = best
            e = o["gap"]*np.minimum(1, .35/np.maximum(np.linalg.norm(o["gap"], axis=-1, keepdims=True), 1e-6))
            want = calm(kp*e+kd*np.gradient(e, dt, axis=0))
            more = np.clip(more*.98+rate*np.concatenate([want[shift:], np.repeat(want[-1:], shift, 0)]), -900, 900)
        o = best[1]
        o["miss_deg"] = float(np.degrees(best[0]))
        return s._finish(g, o, D, P, dt)

    def _pass(s, g, dt, spring, ahead, more):
        n, nj = len(NODE), len(NODE)-1
        N = 6+3*nj
        F, nm = g["rel"].shape[1], len(g["top"])
        np_ = g["p"].shape[0]
        mass = s.fit.m.total
        weight = mass*9.80665
        R = np.empty((n, 3, 3))
        R[0], x = g["rel"][0, 0], g["off"][0, 0].copy()
        rel = g["rel"][:, 0].copy()
        v0 = g["doff"][0, 0].copy()
        u = np.empty((n, 3))
        for k in range(1, n):
            R[k] = R[s.up[k]]@rel[k]
        u[0] = g["w"][0, 0]
        for k in range(1, n):
            u[k] = R[s.up[k]]@g["w"][k, 0]
        a = np.full(nm, .05)
        cone = np.array([[.8, 0, 1], [-.8, 0, 1], [0, .8, 1], [0, -.8, 1]], float)
        nf = 4*np_+6                                                 # 最後の6つは、骨盤を補助する力
        aid = np.r_[np.full(3, s.help[0]*weight), np.full(3, s.help[1]*mass)]
        X = np.zeros(nm+3*nj+nf)
        root = 2*np.pi*np.array(s.sway)                              # 骨盤の場所（前後・左右・上下）と向き
        leg = np.array([n.split('.')[0] in ('UpperLeg', 'LowerLeg', 'Foot') for n in NODE[1:]])
        side = np.array([n[-1] for n in NODE[1:]])
        foot = {sd: [i for i, k in enumerate(g['seg']) if NODE[k].startswith('Foot') and NODE[k][-1] == sd] for sd in 'LR'}
        near = lambda f: int(np.clip(round(f), 0, F-1))
        out = dict(R=np.empty((F, n, 3, 3)), O=np.empty((F, n, 3)), act=np.empty((F, nm)), tau=np.zeros((F, nj, 3)), floor=np.zeros((F, np_, 3)),
                   gap=np.zeros((F, nj, 3)), w=np.empty((F, n, 3)), v=np.empty((F, n, 3)), power=np.zeros((F, nm)), aid=np.zeros((F, 6)))
        s.last = out
        M3 = s.mass[:, None]
        for f in range(F):
            # 姿勢
            O, V, W, bias = np.empty((n, 3)), np.empty((n, 3)), np.empty((n, 3)), np.empty((n, 3))
            O[0], V[0], W[0], bias[0] = x, v0, u[0], 0
            for k in range(1, n):
                p = s.up[k]
                r, dr = R[p]@g["off"][k, f], R[p]@g["doff"][k, f]
                wp = W[p]
                O[k], W[k] = O[p]+r, wp+u[k]
                wr = _x(wp, r)
                V[k] = V[p]+wr+dr
                bias[k] = bias[p]+_x(wp, wr)+2*_x(wp, dr)+R[p]@g["ddoff"][k, f]
            c = np.einsum("nij,nj->ni", R, s.com)
            C = O+c
            acc0 = bias+_xx(W, _xx(W, c))
            I = R@s.J@np.swapaxes(R, -1, -2)
            if not np.isfinite(u).all() or np.abs(u).max() > 120:
                raise FloatingPointError(f"{f*dt:.3f} 秒で動きが壊れました")
            out["R"][f], out["O"][f], out["w"][f], out["v"][f] = R, O, W, V
            # 質量の式
            S = -skew(C[:, None]-O[None])*s.path[:, :, None, None]
            Jv = np.concatenate([np.tile(np.eye(3), (n, 1, 1)), S.transpose(0, 2, 1, 3).reshape(n, 3, 3*n)], 2)
            Jw = np.concatenate([np.zeros((n, 3, 3)), (np.eye(3)*s.path[:, :, None, None]).transpose(0, 2, 1, 3).reshape(n, 3, 3*n)], 2)
            M = np.einsum("nia,n,nib->ab", Jv, s.mass, Jv, optimize=True)+np.einsum("nia,nij,njb->ab", Jw, I, Jw, optimize=True)
            M[np.diag_indices(N)] += np.r_[np.zeros(3), np.full(N-3, .002)]      # 手や関節まわりの組織の回りにくさ
            h = np.einsum("nia,ni->a", Jv, M3*(acc0+GRAVITY))+np.einsum("nia,ni->a", Jw, _xx(W, np.einsum("nij,nj->ni", I, W)))
            M[np.arange(6, N), np.arange(6, N)] += s.soft*dt            # 粘りは、進めた後の速さで数える（刻みが粗くても暴れない）
            h[6:] += s.soft*u[1:].ravel()
            # 筋・残り・床
            up = np.array(s.up[1:])
            Bm = np.einsum("jab,mjb->mja", R[up], g["B"][f]).reshape(nm, -1)
            speed = Bm@u[1:].ravel()
            fast = np.maximum(np.abs(Bm)@s.quick, 1e-6)
            q = speed/fast
            able = np.where(q >= 0, (1-np.clip(q, 0, 1))/(1+np.clip(q, 0, 1)/.28), 1+(HOLD-1)*np.minimum(-q/.15, 1))*g["long"][:, f]*g["top"]
            ax = np.einsum("jab,jb->ja", R[up], g["ax"][f])
            E = np.einsum("jab,jcb->jca", R[up], s.frame)
            cap = s.extra*mass*s.strong
            for j in np.flatnonzero(s.hinge):                       # ひじ・ひざの横の向きは、骨と靭帯が受ける
                z = ax[j]/max(np.linalg.norm(ax[j]), 1e-9)
                y = np.cross(z, [1., 0, 0] if abs(z[0]) < .8 else [0, 1., 0])
                y /= np.linalg.norm(y)
                E[j] = np.stack([z, y, np.cross(z, y)])
                cap[j] = .06*mass, .5*mass, .5*mass
            T = np.zeros((N, nm+3*nj+nf))
            T[6:, :nm] = (Bm*able[:, None]).T
            for j in range(nj):
                T[6+3*j:9+3*j, nm+3*j:nm+3*j+3] = (E[j]*cap[j][:, None]).T
            seg = g["seg"]
            Q = O[seg]+np.einsum("pij,pj->pi", R[seg], g["p"][:, f])
            Sp = -skew(Q[:, None]-O[None])*s.path[seg][:, :, None, None]
            Jp = np.concatenate([np.tile(np.eye(3), (np_, 1, 1)), Sp.transpose(0, 2, 1, 3).reshape(np_, 3, 3*n)], 2)
            T[np.arange(6), np.arange(len(T[0])-6, len(T[0]))] = aid
            T[:, nm+3*nj:-6] = np.einsum("pia,ci->apc", Jp, cone*weight).reshape(N, -1)
            # 目標の加速
            stand = leg & np.array([g["on"][f][foot[sd]].any() if sd in foot else False for sd in side])      # 支えている脚は、釣り合いに従う
            each = 2*np.pi*np.where(stand, s.sway[3], spring*s.tight)[:, None]
            kpj, kdj = each**2, 2*each
            fa = near(f+ahead/dt)                                    # 力は遅れて立ち上がるので、加速だけを少し先読みする
            want = np.empty(N)
            gap = log(g["rel"][1:, f]@np.swapaxes(rel[1:], -1, -2))
            out["gap"][f] = gap
            gap = gap*np.minimum(1, s.pull/np.maximum(np.linalg.norm(gap, axis=1), 1e-6))[:, None]      # 大きく遅れても、急に引き戻さない
            Wp = W[up]
            ref = lambda k: np.einsum("jab,jb->ja", R[up], k)
            want[6:] = (ref(g["dw"][1:, fa]+kpj*gap+more[f])+kdj*(ref(g["w"][1:, f])-u[1:])+_xx(Wp, u[1:])).ravel()
            e0 = log((g["rel"][0, f]@R[0].T)[None])[0]
            want[3:6] = g["dw"][0, fa]+root[3:]**2*e0+2*root[3:]*(g["w"][0, f]-u[0])
            want[:3] = g["ddoff"][0, fa]+root[:3]**2*(g["off"][0, f]-x)+2*root[:3]*(g["doff"][0, f]-v0)
            big = np.sqrt(np.diag(M))*np.r_[np.full(3, s.hold[0]), np.full(3, s.hold[1]), np.repeat(s.care*np.where(stand, s.yield_, 1.), 3)]      # 回しにくい所ほど、ずれを重く見る（要る力のずれで比べる）
            row, aim = [np.diag(big)], [want*big]
            on = g["on"][f]
            if on.any():                                            # 着いている足は、床の上で動かない
                k = np.flatnonzero(on)
                Vp = V[seg]+_xx(W[seg], Q-O[seg])
                goal = s.still(g, f)
                b0 = bias[seg]+_xx(W[seg], _xx(W[seg], Q-O[seg]))
                row.append((15*Jp[k]).reshape(-1, N))
                aim.append((15*(900*(goal-Q)-60*Vp-b0)[k]).ravel())
            K, y = np.concatenate(row), np.concatenate(aim)
            Mi = np.linalg.solve(M, np.c_[T, -h])
            A, y = K@Mi[:, :-1], y-K@Mi[:, -1]
            H = A.T@A
            H[np.diag_indices(len(H))] += np.r_[np.full(nm, 1.), np.where(np.repeat(s.hinge, 3) & np.tile([False, True, True], nj), 1e-3, 3.), np.full(nf-6, .1), np.full(6, 60.)]
            bone = np.repeat(s.hinge, 3) & np.tile([False, True, True], nj)      # 骨と靭帯が受ける向きには、上限を置かない
            lo = np.r_[np.maximum(a*(1-dt/FALL), 0), np.where(bone, -1e3, -1.), np.zeros(nf-6), np.full(6, -1.)]
            hi = np.r_[np.minimum(a+(1-a)*dt/RISE*1.6+1e-3, 1.), np.where(bone, 1e3, 1.), np.repeat(np.where(on, 3., 0.), 4), np.ones(6)]
            if f == 0:                                              # 始まりは、その姿勢を支えている力から
                lo[:nm], hi[:nm] = 0, 1
            X = box(H, A.T@y, lo, hi, np.clip(X, lo, hi))
            a = X[:nm]
            dd = Mi[:, :-1]@X+Mi[:, -1]
            out["act"][f] = a
            out["tau"][f] = (T[6:, :nm+3*nj]@X[:nm+3*nj]).reshape(nj, 3)
            out["floor"][f] = (X[nm+3*nj:-6].reshape(np_, 4)@cone)*weight
            out["aid"][f] = X[-6:]*aid
            out["power"][f] = a*able*speed
            # 進める
            v0 = v0+dd[:3]*dt
            u = u+dd[3:].reshape(n, 3)*dt
            x = x+v0*dt
            W2 = np.empty((n, 3))
            W2[0] = u[0]
            R2 = np.empty_like(R)
            R2[0] = turn(u[0]*dt)@R[0]
            for k in range(1, n):
                p = s.up[k]
                rel[k] = turn(R[p].T@u[k]*dt)@rel[k]
                R2[k] = R2[p]@rel[k]
            R = R2
            if f % 20 == 0:
                uu, _, vt = np.linalg.svd(rel)
                rel = uu@vt
                R[0] = (lambda q: q[0]@q[2])(np.linalg.svd(R[0]))
        return out

    def still(s, g, f):
        """着いている点の、お手本での場所（世界）"""
        if "world" not in g:
            n, F = len(NODE), g["rel"].shape[1]
            R, O = np.empty((n, F, 3, 3)), np.empty((n, F, 3))
            R[0], O[0] = g["rel"][0], g["off"][0]
            for k in range(1, n):
                p = s.up[k]
                R[k] = R[p]@g["rel"][k]
                O[k] = O[p]+np.einsum("fij,fj->fi", R[p], g["off"][k])
            g["world"] = R, O
            g["spot"] = (O[g["seg"]]+np.einsum("pfij,pfj->pfi", R[g["seg"]], g["p"])).transpose(1, 0, 2)
        return g["spot"][f]

    def _finish(s, g, o, D, P, dt):
        """節の動きを、骨ぜんぶの回転へ広げる"""
        s.still(g, 0)
        ref = g["world"][0]
        R = o["R"].transpose(1, 0, 2, 3)
        turned = R@np.swapaxes(ref, -1, -2)                          # お手本からの、節ごとの回り
        rig, m = s.fit.rig, s.m
        half = slerp(turned[0], turned[1], np.full(R.shape[1], .5))
        E = D.copy()
        seat = {rig.i[n]: k for k, n in enumerate(m.names)}
        for b in range(len(rig.names)):
            j = b
            while j >= 0 and j not in seat:
                j = rig.p[j]
            k = seat.get(j, 0)
            E[b] = (half if m.names[k] == "Spine" else turned[s.own[k]])@D[b]
        o.update(G={n: E[i] for i, n in enumerate(rig.names)}, root=o["O"][:, 0]/s.fit.k, dt=dt)
        return o


def _x(a, b):
    return np.array([a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]])


def _xx(a, b):
    return np.stack([a[:, 1]*b[:, 2]-a[:, 2]*b[:, 1], a[:, 2]*b[:, 0]-a[:, 0]*b[:, 2], a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0]], 1)


def inverse_support(fit, D, P, dt, touch):
    from ..move import body
    p, on = body.support(fit.body, dict(D=D, P=P, dt=dt), {k: np.asarray(v, bool) for k, v in touch.items()})
    return p, on[:, [0, 1, 2, 3, 4, 5, 12, 6, 7, 8, 9, 10, 11, 13]]
