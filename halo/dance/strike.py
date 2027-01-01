# Copyright (c) 2026 Lida
"""決めた場所へ、筋力の上限でいちばん速く届く進み方。

道のりの割合 x（0〜1）に沿って、体の重さ・回りにくさと、関節の力から解く：
    M(x) x'' + M'(x) x'^2/2 = 押す力 − 止める力
前から押し続けた速さと、終わりで止まるための速さの、遅い方が進み方になる。
ひじは伸び切る手前で、わずかな手の動きにも大きく回るので、手の速さは伸び切る前に自然に落ちる。"""
import numpy as np

from .muscle import FAST, HOLD, RISE, shorten

N = 240


class Path:
    """進み方。seconds: かかる秒、at(残り秒の列): 着く時刻から数えた時刻 → 道のりの割合"""
    def __init__(s, x, v, **more):
        dt = np.diff(x)/np.maximum((v[1:]+v[:-1])/2, 1e-6)
        s.t = np.r_[0, np.cumsum(dt)]
        s.x, s.v, s.seconds = x, v, float(s.t[-1])
        s.__dict__.update(more)

    def at(s, late):
        return np.interp(np.asarray(late, float)+s.seconds, s.t, s.x, left=0., right=1.)


def fastest(M, joints, brakes, lead=.0):
    """M: 道のりに沿った重さ (N,)。joints・brakes: [(角度の進み dθ/dx (N,), 力 Nm, 力が0になる角速度)] → Path"""
    x = np.linspace(0, 1, len(M))
    h, dM = x[1], np.gradient(M, x)
    J = [(np.abs(j), t, f) for j, t, f in joints]
    K = [(np.abs(j), t) for j, t, _ in brakes]
    e = np.zeros(len(x))                                # e = x'^2
    t = lead
    for i in range(len(x)-1):
        v = np.sqrt(e[i])
        up = 1-np.exp(-(t+.004)/RISE)
        F = up*sum(j[i]*tq*shorten(j[i]*v, f) for j, tq, f in J)
        e[i+1] = max(e[i]+2*h*(F-.5*dM[i]*e[i])/M[i], 1e-7)
        t += h/max((v+np.sqrt(e[i+1]))/2, 1e-4)
    b = np.zeros(len(x))
    for i in range(len(x)-1, 0, -1):                    # 終わりから、止める力でさかのぼる
        F = HOLD*.7*sum(j[i]*tq for j, tq in K)
        b[i-1] = max(b[i]+2*h*(F+.5*dM[i]*b[i])/M[i], 1e-7)
    for j, _, f in J:                                   # どの関節も、縮める速さの上限は越えない
        b = np.minimum(b, (f*.96/np.maximum(j, 1e-6))**2)
    return Path(x, np.sqrt(np.maximum(np.minimum(e, b), 1e-7)))


def _arm(arm, a, b, upper, fore, side, load):
    """腕を a から b へ伸ばす間の形。x ごとの手首・ひじ・向き・重さ"""
    x = np.linspace(0, 1, N)
    full = upper+fore
    a, b = np.asarray(a, float), np.asarray(b, float)
    W = a+(b-a)*x[:, None]
    L = np.linalg.norm(W, axis=1)
    L_ = np.clip(L, abs(upper-fore)*1.05+1e-6, .9965*full)
    e = W/L[:, None]
    W = e*L_[:, None]
    p = np.array([-.12, .28*side, -1.])
    p = p-(e@p)[:, None]*e
    p /= np.linalg.norm(p, axis=1)[:, None]
    c = (upper**2+L_**2-fore**2)/(2*upper*L_)
    E = e*(upper*c)[:, None]+p*(upper*np.sqrt(np.maximum(1-c*c, 0)))[:, None]
    ua, fa = E/upper, (W-E)/fore
    mu, mf, mh = arm
    grad = lambda v: np.gradient(v, x, axis=0)
    sq = lambda v: (grad(v)**2).sum(1)
    spot = [(mu, E*.46), (mf, E+(W-E)*.45), (mh+load, W+fa*.05)]
    M = sum(m*sq(v) for m, v in spot)+mu*(.27*upper)**2*sq(ua)+mf*(.26*fore)**2*sq(fa)
    bend = np.arccos(np.clip((ua*fa).sum(1), -1, 1))
    return dict(x=x, W=W, M=np.maximum(M, 1e-5), sh=np.sqrt(sq(ua)), el=grad(bend), bend=bend, spot=spot, grad=grad, sq=sq)


def punch(st, arm, a, b, upper, fore, side=1., load=0.):
    """arm: (上腕, 前腕, 手) の重さ kg。手首を、肩から見た a から b へ伸ばす（m）。upper・fore: 上腕・前腕の長さ m、load: 手に持つ重さ kg"""
    g = _arm(arm, a, b, upper, fore, side, load)
    q = st.torque
    r = fastest(g["M"], [(g["sh"], q["肩"], FAST["肩"]), (g["el"], q["肘"], FAST["肘"])], [(g["sh"], q["肩戻し"], 0), (g["el"], q["肘戻し"], 0)])
    r.speed = float((r.v*np.sqrt(g["sq"](g["W"]))).max())
    r.left = float(np.degrees(g["bend"][-1]))
    r.length = float(np.linalg.norm(np.diff(g["W"], axis=0), axis=1).sum())
    return r


class Chain:
    """腰・胸・腕をつないで解いた突き。at・chest・hips(残り秒の列): 当たりの時刻から数えた時刻 → 進んだ割合 0〜1"""
    def __init__(s, t, x, c, h, **more):
        s.t, s.x, s.c, s.h = t-t[-1], x, c, h
        s.__dict__.update(more)

    def at(s, late):
        return np.interp(late, s.t, s.x, left=0., right=1.)

    def chest(s, late):
        return np.interp(late, s.t, s.c, left=0., right=1.)

    def hips(s, late):
        return np.interp(late, s.t, s.h, left=0., right=1.)


def linked(st, arm, a, b, upper, fore, side, wide, chest, hips, heavy, stance, load=0., step=.001):
    """脚→腰→胸→腕をつないで解く突き。3つの動き（腰の向き・胸の向き・腕の道のり）を、1つの質量の式で同時に進める。
    胸が回ると肩が前へ出て、腕は押されて進む。腕を突き出すと、その反動が胸へ返る。
    chest・hips: 回す角度 rad（肩が前へ出る向きが正）、heavy: (胸, 腰) の縦の軸まわりの回りにくさ、wide: 背骨から肩まで m、stance: 両足の間 m
    腰・胸・腕を動かし始めるずれを組ごと試し、拳がいちばん速く届く組を選ぶ → Chain"""
    g = _arm(arm, a, b, upper, fore, side, load)
    x, grad, q = g["x"], g["grad"], st.torque
    o = np.array([0., wide*side, 0.])
    spin = lambda v: np.stack([side*v[:, 1], -side*v[:, 0]], 1)                # 肩が前へ出る向きに回したときの、点の動く向き
    Mc = sum(m*(spin(v+o)**2).sum(1) for m, v in g["spot"])                     # 腕の分の、胸の回りにくさ
    Mx = sum(m*(spin(v+o)*grad(v)[:, :2]).sum(1) for m, v in g["spot"])         # 胸の回りと腕の伸びのつながり
    dMc, dMx, dM = grad(Mc), grad(Mx), grad(g["M"])
    top = fastest(g["M"], [(g["sh"], 1e3, 1e3)], [(g["sh"], q["肩戻し"], 0), (g["el"], q["肘戻し"], 0)]).v      # 伸び切る所で止まれる速さ
    for z, f in ((g["sh"], FAST["肩"]), (np.abs(g["el"]), FAST["肘"])):
        top = np.minimum(top, f*.96/np.maximum(z, 1e-6))
    legs = min(.5*.8*st.mass*9.81*.5*stance*2, 1.2*q["股"])                     # 両足で床をねじって腰を回す力。滑らない範囲
    dh, dc = (v.ravel() for v in np.meshgrid(np.linspace(.03, .12, 7), np.linspace(0, .12, 7), indexing="ij"))      # 腰→胸（必ず腰が先）、胸→腕 の遅れ
    n = len(dh)
    X, V, C, U, H, O = (np.zeros(n) for _ in range(6))
    V += 1e-3
    done = np.zeros(n, bool)
    fist, when = np.zeros(n), np.full(n, np.inf)
    log = []
    Wx, size = grad(g["W"])[:, :2], g["sq"](g["W"])
    chest, hips = max(chest, 1e-3), max(hips, 1e-3)
    rise = lambda t: np.where(t > 0, 1-np.exp(-np.maximum(t, 0)/RISE), 0)
    for k in range(int(.7/step)):
        t = k*step
        i = X*(N-1)
        at = lambda v: np.interp(i, np.arange(N), v)
        mc, mx, m = heavy[0]+at(Mc), at(Mx), at(g["M"])
        sh, el = at(g["sh"]), np.abs(at(g["el"]))
        ta, tc, th = rise(t-dh-dc), rise(t-dh), rise(t)
        F = ta*(sh*q["肩"]*shorten(sh*V, FAST["肩"])+el*q["肘"]*shorten(el*V, FAST["肘"]))-.5*at(dM)*V*V+.5*at(dMc)*U*U
        body = (HOLD*.7*q["胴"])
        left = np.maximum(chest-C, 0)
        brake = (U*U*mc/(2*body) >= left) & (U > 0)
        twist = np.where(brake, -body*np.clip(U/.3, 0, 1), tc*q["胴"]*shorten(U-O, FAST["胴"]))
        R = twist-at(dMc)*V*U-at(dMx)*V*V
        det = mc*m-mx*mx
        Ud, Vd = (R*m-F*mx)/det, (F*mc-R*mx)/det
        go = ta > 0
        Ud, Vd = np.where(go, Ud, twist/mc), np.where(go, Vd, 0.)
        hl = np.maximum(hips-H, 0)
        hb = (O*O*heavy[1]/(2*legs*.7) >= hl) & (O > 0)
        Od = (np.where(hb, -legs*.7*np.clip(O/.3, 0, 1), th*legs*shorten(O, FAST["股"]))-np.maximum(twist, 0))/heavy[1]
        run = ~done
        V = np.where(run, np.minimum(np.maximum(V+Vd*step, 1e-3), np.maximum(at(top), .05)), 0)
        U = np.where(run, np.maximum(U+Ud*step, -2.), 0)
        O = np.where(run, O+Od*step, 0)
        X, C, H = np.minimum(X+V*step, 1), C+U*step, H+O*step
        p = np.stack([at(g["W"][:, 0]), at(g["W"][:, 1])+o[1]], 1)
        w = spin(p)*U[:, None]+np.stack([at(Wx[:, 0]), at(Wx[:, 1])], 1)*V[:, None]
        fist = np.where(run, np.maximum(fist, np.linalg.norm(w, axis=1)), fist)
        log.append((X, C, H))
        new = run & (X >= .999)
        when[new] = t
        done |= new
        if done.all():
            break
    X, C, H = (np.stack(v) for v in zip(*log))
    end = np.where(np.isfinite(when), (when/step).round().astype(int) if np.isfinite(when).all() else 0, len(X)-1).astype(int)
    lack = np.abs(chest-C[end, np.arange(n)])
    best = int(np.argmax(fist-3.*lack/max(chest, .2)-1.5*np.maximum(hips-H[end, np.arange(n)], 0)/max(hips, .2)))
    e = end[best]+1
    T = np.arange(e)*step
    c, h = np.clip(C[:e, best]/chest, 0, 1.15), np.clip(H[:e, best]/hips, 0, 1.15)
    r = Chain(T, X[:e, best]/X[e-1, best], c+(1-c[-1])*ss5(T/T[-1])*(c[-1] < 1), h+(1-h[-1])*ss5(T/T[-1])*(h[-1] < 1))
    r.seconds = float(T[-1]-dh[best]-dc[best])
    r.whole, r.speed, r.delay = float(T[-1]), float(fist[best]), (float(dh[best]), float(dc[best]))
    r.left = float(np.degrees(g["bend"][-1]))
    return r


def ss5(x):
    x = np.clip(x, 0, 1)
    return x*x*x*(10-15*x+6*x*x)


def swing(a, b, x, thigh, shin):
    """高い蹴りの足の道。ももを先に振り上げ、ひざを後から伸ばす。a・b: 股から見た足首（m、[前, 外, 上]）、x: 進み 0〜1"""
    def split(v):
        h = np.hypot(v[0], v[1])*np.sign(v[0] or 1.)
        L = float(np.clip(np.hypot(h, v[2]), abs(thigh-shin)*1.05+1e-6, .994*(thigh+shin)))
        up = np.arctan2(v[2], h)+np.arccos(np.clip((thigh**2+L**2-shin**2)/(2*thigh*L), -1, 1))       # ももの角度（水平 0、上が正）
        return up, np.pi-np.arccos(np.clip((thigh**2+shin**2-L**2)/(2*thigh*shin), -1, 1)), np.arctan2(v[1]*np.sign(v[0] or 1.), abs(v[0]))
    (u0, k0, s0), (u1, k1, s1) = split(a), split(b)
    x = np.asarray(x, float)
    up, bend, side = u0+(u1-u0)*(1-(1-x)**1.7), k0+(k1-k0)*x**1.7, s0+(s1-s0)*x
    h, z = thigh*np.cos(up)+shin*np.cos(up-bend), thigh*np.sin(up)+shin*np.sin(up-bend)
    return np.stack([h*np.cos(side), h*np.sin(side), z], -1)


def kick(st, mass, a, b, thigh, shin, high=False):
    """足首を、股から見た a から b へ振り出す（m、[前, 外, 上]）。mass: (もも, すね, 足) の重さ kg。ひざは前か上へ曲がる。high: 足の道を swing にする"""
    x = np.linspace(0, 1, N)
    full = thigh+shin
    a, b = np.asarray(a, float), np.asarray(b, float)
    b = b*min(1., .994*full/np.linalg.norm(b))                  # 脚が伸び切る所をちょうど終わりにする（途中で伸び切ると、そこで動きが詰まる）
    W = swing(a, b, x, thigh, shin) if high else a+(b-a)*x[:, None]
    L = np.clip(np.linalg.norm(W, axis=1), abs(thigh-shin)*1.05+1e-6, .994*full)
    e = W/np.linalg.norm(W, axis=1)[:, None]
    W = e*L[:, None]
    p = np.cross(e, [0., 1., 0.])                               # ひざの出る向き：下げた脚では前、前へ上げた脚では上、高く上げた脚では顔の側
    p /= np.maximum(np.linalg.norm(p, axis=1), 1e-6)[:, None]
    c = (thigh**2+L**2-shin**2)/(2*thigh*L)
    K = e*(thigh*c)[:, None]+p*(thigh*np.sqrt(np.maximum(1-c*c, 0)))[:, None]
    ua, fa = K/thigh, (W-K)/shin
    m1, m2, m3 = mass
    grad = lambda v: np.gradient(v, x, axis=0)
    sq = lambda v: (grad(v)**2).sum(1)
    M = m1*sq(K*.40)+m2*sq(K+(W-K)*.44)+m3*sq(W+fa*.05)+m1*(.33*thigh)**2*sq(ua)+m2*(.26*shin)**2*sq(fa)
    bend = np.arccos(np.clip((ua*fa).sum(1), -1, 1))
    hip, knee = np.sqrt(sq(ua)), grad(bend)
    q = st.torque
    r = fastest(np.maximum(M, 1e-4), [(hip, q["股上げ"], FAST["股"]), (knee, q["膝"], FAST["膝"])], [(hip, q["股"], 0), (knee, q["膝戻し"], 0)])
    r.speed = float((r.v*np.sqrt(sq(W))).max())
    return r


def twist(st, angle, inertia):
    """上体を angle ラジアン回す。inertia: 縦の軸まわりの回りにくさ kg m2"""
    a = max(abs(float(angle)), 1e-3)
    one = np.full(N, a)
    r = fastest(np.full(N, inertia*a*a), [(one, st.torque["胴"], FAST["胴"])], [(one, st.torque["胴"], 0)])
    r.speed = float(np.degrees((r.v*a).max()))
    return r
