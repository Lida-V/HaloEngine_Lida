# Copyright (c) 2026 Lida
"""MP29。近づく・座る・立つをつないだ全身の動きと、足・座面・手の荷重。

motion {"type": "daily", …} の中身は halo.daily.route が作る。位置は場面の骨格軸（前 +X・左 +Y・上 +Z、単位 m）。
順番  足の置き方 → 歩く区間（act.stepping）→ 座る・立つ・傾ける区間 → 手の置き場 → 荷重
重心は、足だけで支える間は足の上、座面に触れてからは足と座面の間に置く。腰の道筋は、その重心から逆に解く。
"""
import numpy as np
from . import act, check, gait
from .body import LIMIT, Body, inspect, support, zmp
from .shape import of, stand as stand_drop
from .sword import reach
from .tools import *

STAND = dict(lean=1., arms=(3., 9., 15.))
SEATED_TILT = 7.             # 座ると骨盤が後ろへ起きる角度 度【仮】
SEATED_LEAN = 3.             # 座って物に触れていないときの上体の傾き 度【仮】
HEEL = -.22                  # 腰が座面へ触れる・離れる瞬間の、重心の前後。かかと 0 〜 指の付け根 1。勢いがあるので少し後ろでよい【仮】
HEEL_HANDS = -.85            # 手で支えるとき【仮】
EDGE = .10                   # 押す点は、かかとからこの割合より後ろへ出さない【仮】
SEAT_SHARE = 2.              # 座面の点の受け持ちやすさ。座って休むとき座面 約80%・足 約20%（Wilson & Nicol）に合う値
MID = .47                    # 立っているときに重さを置く所。act.idle と同じ
LEANS = np.linspace(0., 72., 73)
PALM_M = .016                # 手首の骨から手のひらの面まで m【仮】
COUNTER = 3.2                # 1 kg を片手で持ったときの、上体の横の傾き 度【仮】
THIGH_S = .12                # 腰が動き出してから、ももが座面を離れるまで 秒【仮】
SCOOT_LEAN = 13.             # 座り直すときに前へかがむ角度 度【仮】
SCOOT_UP = .004              # 座り直すときに腰を浮かせる高さ m【仮】
LIE = .35                    # もたれるとき、骨盤が後ろへ倒れる割合。残りは背骨が曲がる【仮】
SLIDE_S = .10                # 腰が座面に触れてから止まるまでの時定数【仮】
SINK_M = .008                # 触れた後に、体の重さで沈む量【仮】


def ankle(sh, B, yaw, sd, spread=1.):
    """体の基準の点 B（足首より少し前）と向きから、足首の置き場 (x, y)"""
    r, g = np.radians(yaw), 1 if sd == "L" else -1
    f = np.array([np.cos(r), np.sin(r)])
    return np.asarray(B)-.33*sh.ball*f+g*.84*sh.hip*spread*np.array([-f[1], f[0]])


def seated_tilt(lean, seat=1.):
    """座っているときの骨盤の傾き"""
    return np.where(lean > 0, lean*.8, lean*(.8+(LIE-.8)*seat))-SEATED_TILT*seat


def posture(rig, F, dt, yaw, lean, twist, arms, foot, tilt=None, roll=None):
    """上体の角度から全身の回転。tilt は骨盤だけの傾き（省くと上体の8割）、roll は上体の横の傾き"""
    z = np.zeros(F)
    side = z if roll is None else roll
    lean = np.broadcast_to(np.asarray(lean, float), (F,))
    hip = lean*.8 if tilt is None else tilt
    return act.pose(rig, F, dt, yaw, (twist*.25, z, hip), (twist, side, lean), (twist*.6, lean*.45), arms, foot, 0)


def sole_point(sh, xy, yaw, where):
    """足ごとの、かかと 0〜指の付け根 1 の点 (F,2)。xy は足首"""
    r = np.radians(yaw)
    d = sh.heel+(sh.ball-sh.heel)*np.asarray(where, float)
    return xy+np.stack([np.cos(r)*d, np.sin(r)*d], -1)


def hip_back(rig, scale, feet, yaw, height, where=HEEL, arms=(28., 9., 24.), leans=LEANS):
    """足の置き場と腰の高さを決めたとき、上体の傾きごとに、重さを足のかかと寄りへ保てる腰の前後（向き yaw に沿った値）"""
    n = len(leans)
    b, sh = Body(rig, scale), of(rig)
    foot = {s: (feet[s][1], 0., 0.) for s in "LR"}
    base = posture(rig, n, .02, yaw, leans, np.zeros(n), {s: np.tile(arms, (n, 1)) for s in "LR"}, foot)
    A = {s: np.tile(np.r_[feet[s][0], sh.ankle], (n, 1)) for s in "LR"}
    goal = np.mean([sole_point(sh, np.asarray(feet[s][0]), feet[s][1], where) for s in "LR"], 0)
    H = rig.H[rig.i["Pelvis"]]
    pel = np.tile(np.r_[goal, height]-H, (n, 1))
    for _ in range(6):
        G = dict(base)
        short = legs(rig, G, pel, A)
        c = b.com(*rig.fk(G, pel))
        pel[:, :2] += goal-c[:, :2]
    r = np.radians(yaw)
    return (pel+H)[:, :2]@np.array([np.cos(r), np.sin(r)]), short


def lean_for(x, short, want, scale):
    """hip_back の表から、腰を前後 want へ下ろす・上げるのに要る上体の傾き。届かなければ (None, 足りない前後 m)"""
    ok = short < 2e-3
    if not ok.any():
        return None, None
    if want >= x[ok].max():
        return float(LEANS[ok][x[ok].argmax()]), 0.
    if want < x[ok].min():
        return None, float((x[ok].min()-want)*scale)
    k = np.flatnonzero(ok & (x <= want))[0]
    if k == 0:
        return float(LEANS[0]), 0.
    u = (x[k-1]-want)/max(x[k-1]-x[k], 1e-9)
    return float(LEANS[k-1]+(LEANS[k]-LEANS[k-1])*u), 0.


def pelvis_xy(H, spot):
    return np.where(np.abs(spot).sum(1, keepdims=True) > 0, spot, H[:2])


def _between(t, rows, first):
    """区間ごとになめらかに移る値。rows: [(始まり, 終わり, 値)]"""
    v = np.full(len(t), float(first))
    for a, b, x in rows:
        v = v+(x-v)*ss5(a, b, t)
    return v


def _hand_pose(rig, sd, fingers_dir, up):
    """指を fingers_dir、手の甲を up へ向ける手の回転 (F,3,3)"""
    rest = rig.H[rig.i["Middle1."+sd]]-rig.H[rig.i["Hand."+sd]]
    d = unit(fingers_dir)
    n = unit(up-(up*d).sum(-1, keepdims=True)*d)
    return frame(d, n)@frame(rest, Z).T


def place_hands(rig, G, pel, t, m, scale):
    """空いた手を、ももの上・座面の縁・机へ置く。戻り値は、体を支えている手の接点 {側: (点 (F,3), 効き (F,))}"""
    held, sh = {}, of(rig)
    for sd, g in (("L", 1), ("R", -1)):
        for row in m.get("手", {}).get(sd, []):
            D, P = rig.fk(G, pel)
            U, Fo, Ha = (rig.i[n+"."+sd] for n in ("UpperArm", "Forearm", "Hand"))
            a, b, c, d = row["時"]
            w = ss5(a, b, t)*(1-ss5(c, d, t))
            if not w.any():
                continue
            if row["所"] == "もも":
                h, k = P[rig.i["UpperLeg."+sd]], P[rig.i["LowerLeg."+sd]]
                along = unit(k-h)
                side = np.cross(Z, along)
                up = unit(np.cross(along, side))
                goal = h+(k-h)*row.get("割合", .60)+up*(row["厚みm"]/scale if "厚みm" in row else sh.limb["UpperLeg"]*.8)+up*(PALM_M/scale)-g*unit(side)*.004
                fingers_dir = unit(along-g*.38*unit(side))
                goal = goal-fingers_dir*np.linalg.norm(rig.H[rig.i["Middle1."+sd]]-rig.H[Ha])*.8
                turn = _hand_pose(rig, sd, fingers_dir, up)
            elif row["所"] == "点":            # 縁を越えるときの、手首の通り道
                goal = np.broadcast_to(np.asarray(row["点m"], float)/scale, (len(t), 3))
                d_ = np.radians(row["指先"])
                fingers_dir = np.broadcast_to([np.cos(d_), np.sin(d_), 0.], (len(t), 3))
                turn = _hand_pose(rig, sd, fingers_dir, np.broadcast_to(unit(np.array([-g*np.sin(d_), g*np.cos(d_), .35])), (len(t), 3)))
            else:
                point = np.broadcast_to(np.asarray(row["点m"], float)/scale, (len(t), 3))
                d_ = np.radians(row["指先"])
                fingers_dir = np.broadcast_to([np.cos(d_), np.sin(d_), 0.], (len(t), 3))
                turn = _hand_pose(rig, sd, fingers_dir, np.broadcast_to(Z, (len(t), 3)))
                palm = np.linalg.norm(rig.H[rig.i["Middle1."+sd]]-rig.H[Ha])*.55
                goal = point-unit(fingers_dir)*palm+Z*((PALM_M+.010)/scale)
                held[sd] = point, w
            # 移る間は、もも・座面へまっすぐ突っ込まず、少し上を通る
            W = P[Ha]+(goal-P[Ha])*w[:, None]+Z*(row.get("越すm", .035)*np.sin(np.pi*w)**2)[:, None]
            chest = D[rig.i["UpperChest"]]
            pole = mv(chest, unit(np.array([-.55, .75*g, -.55])))
            hang = unit(P[Fo]-(P[U]+P[Ha])/2+1e-6*pole)
            A, B, _, E = reach(rig, sd, P[U], W, unit(hang*(1-w[:, None])+pole*w[:, None]))
            on = w > 0
            for n, R in (("UpperArm.", A), ("Forearm.", B)):
                x = D[rig.i[n+sd]].copy()
                near = np.minimum(w/.12, 1.)
                x[on] = slerp(x[on], R[on], near[on])
                G[n+sd] = x
            G["Hand."+sd] = slerp(D[Ha], turn, w)
    return held


def solve(rig, m, times, fps, scale):
    """motion の指示から (G, pel, 足首の道筋, 接地, 途中の値)"""
    t = np.asarray(times, float)
    F, dt = len(t), 1/fps
    k, sh, H = 1/scale, of(rig), rig.H[rig.i["Pelvis"]]
    body = Body(rig, scale)
    # 足。歩かない間は、最後に置いた所に留める
    foot0 = {s: (np.array(m["足"][s][:2])*k, float(m["足"][s][2])) for s in "LR"}
    stance = {s: foot0[s] for s in "LR"}
    A = {s: np.zeros((F, 3)) for s in "LR"}
    yaw_f, pitch, bend = ({s: np.zeros(F) for s in "LR"} for _ in range(3))
    touch = {s: np.ones(F, bool) for s in "LR"}
    walks, heading = [], [(float(t[0])-9, float(m["向き"]))]
    def hold(a):
        for s in "LR":
            A[s][a:] = np.r_[stance[s][0], sh.ankle]
            yaw_f[s][a:] = stance[s][1]
    hold(0)
    for row in m["段"]:
        if row["種"] == "歩く":
            a, b = row["時"]
            i, j = np.searchsorted(t, [a-1e-9, b-1e-9])
            if j-i < 5:
                raise ValueError("歩く区間がカットの外にあります")
            c = act.cycle(rig, scale, row["速さ"], "walk")
            st = [dict(side=s, t=-99., x=stance[s][0][0], y=stance[s][0][1], yaw=stance[s][1], a=0.) for s in "RL"]
            st += [dict(side=q["側"], t=q["着く"], x=q["足首m"][0]*k, y=q["足首m"][1]*k, yaw=q["向き"], a=q["歩幅"]) for q in row["歩"]]
            G, pel, feet, on, info = act.stepping(rig, scale, c, st, t[i:j], fps, c.T, dict(speed=row["速さ"], start=True, stop=True, arms=row.get("腕", .8), sway=.7))
            walks.append((i, j, G, pel))
            for s in "LR":
                q = [e for e in st if e["side"] == s][-1]
                stance[s] = np.array([q["x"], q["y"]]), q["yaw"]
            hold(j)
            for s in "LR":
                A[s][i:j], touch[s][i:j] = feet[s], on[s]
                yaw_f[s][(i+j)//2:] = stance[s][1]      # つなぎの区間で、足の向きを歩きの解とそろえる
            heading.append((a, b, row["向き"]))
    turn0 = heading[0][1]
    yaw = _between(t, [(b-.5, b-.05, y) for _, b, y in heading[1:]], turn0)
    # 座面。触れているかと、腰の高さ・上体の傾き
    stand = H[2]-stand_drop(rig)
    high, lean = np.full(F, stand), np.full(F, STAND["lean"])
    where, seat, grip = np.full(F, MID), np.zeros(F), np.zeros(F)
    spot = np.zeros((F, 2))
    down, back, shift = None, None, np.zeros((F, 2))
    for row in m["段"]:
        if row["種"] == "座る":
            a, c, b = row["時"]
            down = np.array(row["腰m"])*k
            u = ss5(a, c, t)
            z = down[2]+row.get("沈む", SINK_M)*k
            high = high+(z-high)*u-(row.get("沈む", SINK_M)*k)*ss(c, c+.28, t)
            top = a+.86*(c-a)
            lean = lean+(row["傾き"]-lean)*ss5(a, top, t)
            lean = lean+(SEATED_LEAN-lean)*ss5(c+.06, b, t)
            where = where+(row.get("重さ", HEEL)-where)*ss5(a, c, t)
            seat = np.maximum(seat, ss(c-.02, c+.22, t))
            spot[t >= a] = down[:2]
        elif row["種"] == "立つ":
            a, c, b = row["時"]
            lean = lean+(row["傾き"]-lean)*ss5(a, c, t)
            lean = lean+(STAND["lean"]-lean)*ss5(c+.05, b, t)
            high = high+(row.get("沈む", SINK_M)*k)*ss(c-.22, c, t)
            high = high+(stand-high)*ss5(c, b, t)
            seat = seat*(1-ss(c-.20, c+.02, t))
            where = np.where(t < c, row.get("重さ", HEEL), where)
            where = where+(MID-where)*ss5(c, b, t)
        elif row["種"] == "もたれる":
            # a〜c 深く座り直す → もたれる → e の前に体を起こす → e〜b 手前へ座り直す
            a, c, e, b = row["時"]
            lie = ss5(c-.10, c+1.05, t)*(1-ss5(e-.72, e+.08, t))
            deep = ss5(a, c, t)*(1-ss5(e, b, t))
            shift = -np.array(row["前"])*row["下がるm"]*k*deep[:, None]
            scoot = 4*deep*(1-deep)
            lean = lean+SCOOT_LEAN*scoot
            high = high+SCOOT_UP*k*scoot
            lean = lean+(row["傾き"]-lean)*lie
            back = lie*ss(.75, 1., lie), np.array(row["点m"])
    spot = spot+np.where(np.abs(spot).sum(1, keepdims=True) > 0, shift, 0)
    twist = np.zeros(F)
    for q in m.get("上体", []):
        a, b, c, d = q["時"]
        w = ss5(a, b, t)*(1-ss5(c, d, t))
        lean = lean+w*q["傾き"]
        twist = twist+w*q.get("ひねり", 0.)
        high = high-w*q.get("落とすm", 0.)*k
    on_seat = seat > 0
    # 歩く区間の前後で、2つの解をつなぐ
    mix = np.zeros(F)
    for i, j, *_ in walks:
        n = max(3, int(.30*fps))
        x = np.arange(F)
        mix = np.maximum(mix, ss5(i, i+n, x)*(1-ss5(j-1-n, j-1, x)))
    br = np.sin(2*np.pi*.25*t)
    arm = np.zeros(F)
    for row in m["段"]:
        if row["種"] in ("座る", "立つ"):
            a, c, b = row["時"]
            arm = np.maximum(arm, ss5(a, c, t)*(1-ss5(c, b, t)))
    arms = {s: np.stack([3+25*arm+br, 9+0*t+.8*br, 15+11*arm+br], 1) for s in "LR"}
    tilt = seated_tilt(lean, seat)
    for row in m["段"]:                       # 前へかがむと、座面に当たる面が変わる。その分だけ腰の高さを直す
        if row["種"] == "座る" and row.get("傾きの高さm"):
            q = np.array(row["傾きの高さm"], float)
            off = [r for r in m["段"] if r["種"] == "立つ" and r["時"][0] > row["時"][0]]
            w = ss5(row["時"][0], row["時"][1], t)*(1-ss5(off[0]["時"][1], off[0]["時"][2], t) if off else 1.)
            high = high+w*np.interp(tilt, q[:, 0], q[:, 1])*k
    foot = {s: (yaw_f[s], pitch[s], 0*t) for s in "LR"}
    base = posture(rig, F, dt, yaw, lean+.8*br*(1-arm), twist, arms, foot, tilt)
    Pz = np.mean([sole_point(sh, A[s][:, :2], yaw_f[s], np.maximum(where, EDGE)) for s in "LR"], 0)
    load = m.get("荷")
    if load:
        q = np.array(load["道"], float)
        a, b, c, d = load["時"]
        carry = load["kg"]*(ss5(a, b, t)*(1-ss5(c, d, t)))[:, None]
        at = np.stack([np.interp(t, q[:, 0], q[:, i]) for i in (1, 2)], 1)*k
        Pz = Pz+(Pz-at)*carry/body.mass
        lean = lean-seat*np.degrees(np.linalg.norm(at-pelvis_xy(H, spot), axis=1)*carry[:, 0]/(.55*body.mass*.32*k))
        # 重いほど、上体を物の反対側へ傾けてつり合いを取る
        size = np.minimum(COUNTER*load["kg"], 7.)*ss5(a-.10, b, t)*(1-ss5(c, d, t))
        base = posture(rig, F, dt, yaw, lean+.8*br*(1-arm)-.45*size, twist, arms, foot, seated_tilt(lean, seat), load.get("側", 0)*size)
    for i, j, g, q in walks:
        w = mix[i:j]
        for s in "LR":               # 足の位置と向きを同じ割合で混ぜ、着いた足の裏を滑らせない
            stay = np.where((np.arange(i, j) < (i+j)//2)[:, None], A[s][max(i-1, 0)], A[s][min(j, F-1)])
            A[s][i:j] = stay+(A[s][i:j]-stay)*w[:, None]
        for n in base:
            if n in g:
                base[n][i:j] = slerp(base[n][i:j], g[n], w)
        st = body.state(g, q, dt)
        pts, on = support(body, st, {s: touch[s][i:j] for s in "LR"})
        push_at = zmp(st, body, dt)[0]/scale
        push_at[:3], push_at[-3:] = push_at[3], push_at[-4]
        Pz[i:j] += (push_at-Pz[i:j])*w[:, None]
        high[i:j] += (q[:, 2]+H[2]-high[i:j])*w
    pel = np.c_[Pz, high]-H
    for i, j, g, q in walks:
        pel[i:j, :2] += (q[:, :2]-pel[i:j, :2])*mix[i:j, None]
    hold_x = on_seat[:, None]
    omega = np.zeros(F)
    for turn_ in range(11):
        pel[:, :2] = np.where(hold_x, spot-H[:2], pel[:, :2])
        G = dict(base)
        lack = legs(rig, G, pel, A)
        if turn_ > 1 and lack.max() > 1e-4:      # 前へかがんで脚が足りないコマは、その分だけ腰を下げる
            from scipy.ndimage import maximum_filter1d
            n_ = 2*int(.20/dt)+1
            pel[:, 2] -= smooth(maximum_filter1d(np.where(hold_x[:, 0] | (mix > 0), 0, lack), n_), .08/dt)*2.5
        if turn_ > 2:                # 腕は体重の約1割。ももや縁へ置いた姿勢で重心を合わせる
            place_hands(rig, G, pel, t, m, scale)
        st = body.state(G, pel, dt)
        h = np.maximum(st["com"][:, 2], .3)
        push = np.maximum(G9+acc(smooth(h, .03/dt), dt), 3.)
        spin = smooth(diff(st["L"], dt), .03/dt)/body.mass
        omega = np.sqrt(push/h)
        target = st["com"][:, :2]/scale
        for a, b in runs(~on_seat):
            if b-a < 4:
                continue
            e = np.clip(np.stack([-spin[:, 1]/h, spin[:, 0]/h], 1)[a:b], -1.5, 1.5)
            target[a:b] = np.stack([gait.follow(Pz[a:b, i]*scale, push[a:b], h[a:b], G9, dt, e[:, i]) for i in (0, 1)], 1)/scale
        pel[:, :2] += np.where(hold_x, 0, target-st["com"][:, :2]/scale)
    # 座面に触れる・離れる所へ腰を合わせる。ずれは、押す点を変えない倒れ込みの形（指数）で配る。
    # 触れた後は、ももと布の分だけ滑って止まる（離れる前は、その逆）
    free = pel[:, :2].copy()
    pel[:, :2] = np.where(hold_x, spot-H[:2], free)
    for a, b in runs(~on_seat):
        ends = [(a, a-1, -1)] if a > 0 else []
        ends += [(b-1, b, 1)] if b < F else []
        phase = np.cumsum(omega*dt)
        for f, g, way in ends:
            x = spot[g]-H[:2]
            v = (free[f]-free[f-way])/dt
            gap = (x-free[f]-v*SLIDE_S)/(1+omega[f]*SLIDE_S)
            u = np.arange(a, b)
            pel[a:b, :2] += gap*np.exp(-np.abs(phase[a:b]-phase[f]))[:, None]
            u = np.arange(g, min(F, g+int(.7/dt))) if way > 0 else np.arange(max(0, g-int(.7/dt)), g+1)
            u = u[on_seat[u]]
            pel[u, :2] -= (v+gap*omega[f])*SLIDE_S*np.exp(-np.abs(u-f)*dt/SLIDE_S)[:, None]
    if m.get("滑り"):                          # 試験用：着いた足をわざと滑らせる
        A["L"][:, 0] += m["滑り"]*k*ss(t[-1]*.62, t[-1]*.66, t)
    G = dict(base)
    short = legs(rig, G, pel, A)
    act.fingers(rig, {}, G, np.zeros(F), F)
    held = place_hands(rig, G, pel, t, m, scale)
    act.fingers(rig, {}, G, np.zeros(F), F)
    # 腰が動き出しても、ももが離れきるまでは座面に重さが残る
    from scipy.ndimage import maximum_filter1d
    seat = maximum_filter1d(seat, 2*int(THIGH_S/dt)+1)
    return G, pel, A, touch, dict(seat=seat, back=back, held=held, lean=lean, twist=twist, high=high, short=short, walking=mix)


def seat_points(m, scale, t=None):
    """座面が体を押せる点 (n,2)。左右の坐骨の下を中心に、前へももの分だけ伸びる。t を渡すと、座り直しで動く分も含めて (F,n,2)"""
    row = next((q for q in m["段"] if q["種"] == "座る"), None)
    if row is None:
        return np.zeros((0, 2))
    x, y = row["腰m"][:2]
    r = np.radians(row["向き"])
    f, s = np.array([np.cos(r), np.sin(r)]), np.array([-np.sin(r), np.cos(r)])
    out = np.array([[x, y]+f*a+s*b for a in (-.05, .02, .10) for b in (-.07, .07)])
    lie = next((q for q in m["段"] if q["種"] == "もたれる"), None)
    if t is None or lie is None:
        return out
    a, c, e, b = lie["時"]
    return out-(f*lie["下がるm"])*(ss5(a, c, t)*(1-ss5(e, b, t)))[:, None, None]


def share(body, st, pts, on, seat, seat_xy, held, dt, extra=None, back=None):
    """押す力の合計と中心から、足・座面・手へ荷重を分ける。引っ張る力は出さない。

    足と座面の点が3つ以上あると分け方は1通りに決まらないので、いちばん片寄らない分け方（最小の二乗和）を採る。
    手は、足と座面だけで支え切れない分と、作者が決めた割合までを受け持つ。
    back: (効き (F,), 前の向き (2,), 座面からの高さ m)。背もたれは前へ押す力だけを出し、重さは受けない"""
    from scipy.optimize import nnls
    com, k = st["com"], body.k
    a = acc(com, dt)
    dL = smooth(diff(st["L"], dt), .02/dt)
    N = np.maximum(body.mass*(a[:, 2]+G9), 0.)
    q = np.stack([com[:, 0]*N-com[:, 2]*body.mass*a[:, 0]-dL[:, 1], com[:, 1]*N-com[:, 2]*body.mass*a[:, 1]+dL[:, 0]], 1)
    if extra is not None:
        force, point = extra
        N = N+force[:, 2]
        q = q+point[:, :2]*force[:, 2:]-force[:, :2]*point[:, 2:]
    F, n = len(N), pts.shape[1]
    out = dict(足L=np.zeros(F), 足R=np.zeros(F), 座面=np.zeros(F), 手L=np.zeros(F), 手R=np.zeros(F))
    left = np.zeros(F)
    sides = list(held)
    if back is not None:
        out["背"] = np.zeros(F)
    for f in range(F):
        P, w, who = [], [], []
        for j in np.flatnonzero(on[f]):
            P.append(pts[f, j])
            w.append(1.)
            who.append("足L" if j < 6 or j == 12 else "足R")
        if seat[f] > .02:
            for x in seat_xy if seat_xy.ndim == 2 else seat_xy[f]:
                P.append(x)
                w.append(seat[f]*SEAT_SHARE)
                who.append("座面")
        for sd in sides:
            p, use = held[sd]
            if use[f] > .5:
                P.append(p[f, :2]*k)
                w.append(.30)
                who.append("手"+sd)
        if not P or N[f] <= 0:
            left[f] = np.nan
            continue
        P, w = np.array(P), np.array(w)
        arm, one_ = P-com[f, :2], np.ones(len(P))
        if back is not None and back[0][f] > .02:           # 高さ h で前へ押す力は、支えの中心を h だけ後ろへ動かすのと同じ
            lever = -back[2]*np.asarray(back[1])
            P, arm, one_ = np.vstack([P, lever]), np.vstack([arm, lever]), np.r_[one_, 0.]
            w, who = np.r_[w, .8*back[0][f]], who+["背"]
        big = 60.
        M = np.vstack([np.diag(1/w)*.02, big*one_, big*arm.T/.2])
        y = np.r_[np.zeros(len(P)), big*N[f], big*(q[f]-com[f, :2]*N[f])/.2]
        x = nnls(M, y)[0]
        for name, v in zip(who, x):
            out[name][f] += v
        left[f] = np.linalg.norm(q[f]-P.T@x)/N[f]
    return out, N, q/np.maximum(N, 1e-6)[:, None], left


def behind(back, m):
    """もたれる段の (効き, 点) を、share の back へ直す"""
    if back is None:
        return None
    row = next(q for q in m["段"] if q["種"] == "座る")
    r = np.radians(row["向き"])
    x = next(q for q in m["段"] if q["種"] == "もたれる")
    return np.asarray(back), np.array([np.cos(r), np.sin(r)]), max(.12, x["点m"][2]-row["腰m"][2]+.10)


def joints(body, st, load, dt):
    """足から順にたどった、足首・ひざ・股の力の大きさ Nm/kg。足の力は、足ごとの荷重と支えの中心から"""
    k, rig = body.k, body.rig
    a = acc(st["com"], dt)
    out = {}
    N = np.maximum(sum(load[n] for n in load if n != "背"), 1e-6)
    for sd in "LR":
        w = load["足"+sd]
        foot = st["P"][rig.i["Foot."+sd]]*k
        D = st["D"][rig.i["Foot."+sd]]
        cp = foot+mv(D, np.array([(of(rig).heel*.45+of(rig).ball*.55), 0, 0]))*k
        cp[:, 2] = 0
        force = np.stack([body.mass*a[:, 0]*w/N, body.mass*a[:, 1]*w/N, w], 1)
        for n, bone, parts in (("足首", "Foot", 1), ("ひざ", "LowerLeg", 2), ("股", "UpperLeg", 3)):
            p = st["P"][rig.i[f"{bone}.{sd}"]]*k
            tau = -np.cross(cp-p, force)
            for name in ("Foot", "LowerLeg", "UpperLeg")[:parts]:
                j = body.i.index(rig.i[f"{name}.{sd}"])
                tau = tau+np.cross(st["C"][:, j]-p, body.m[j]*np.array([0, 0, G9]))
            out[n+"."+sd] = np.linalg.norm(tau, axis=1)/body.mass
    return out


def weigh(rig, m, G, pel, touch, info, fps, scale, extra=None):
    """コマごとの荷重の表。値は N と、体重に対する割合"""
    dt = 1/fps
    b = Body(rig, scale)
    st = b.state(G, pel, dt)
    pts, on = support(b, st, touch)
    on[:, 12:] = False       # 座って下がったひざを、床についたひざと数えない
    load, N, center, left = share(b, st, pts, on, info["seat"], seat_points(m, scale, np.arange(len(info["seat"]))*dt+info.get("t0", 0.)), info["held"], dt, extra, behind(None if info["back"] is None else info["back"][0], m))
    return b, st, load, N, center, left


def one(rig, shot, F, fps, scale):
    """move.solve から呼ぶ入口。戻り値は move.one と同じ"""
    m, start = shot["motion"], float(shot.get("motion_start", 0))
    up = max(1, int(np.ceil(48/fps)))
    wf, n = fps*up, F*up
    i0 = int(round(start*wf))
    whole = np.arange(max(i0+n, int(round(float(m["秒"])*wf))))/wf
    t = whole
    G, pel, feet, touch, info = solve(rig, m, t, wf, scale)
    b, st, load, N, center, left = weigh(rig, m, G, pel, touch, info, wf, scale)
    D, P = st["D"], st["P"]
    tau = joints(b, st, load, 1/wf)
    n = len(t)
    s = slice(i0, i0+F*up, up)
    use = np.ones(n, bool)
    use[:3] = use[-3:] = False
    why = []
    out = np.nan_to_num(left)*1000
    walk = info["walking"] > 0
    if (walk & use).any() and np.percentile(out[walk & use], 95) > check.PASS["balance"]*10:      # 歩行の合格線は、既存の歩きの検査と同じ
        why.append(f"歩く間、体を支える点が足の外へ {np.percentile(out[walk & use], 95):.0f} mm")
    use &= ~walk
    from .body import held as lasting
    stay = lasting(out*use, 1/wf)                    # 関節の力と同じく、続いた分だけを見る
    if stay.max() > 15:
        f = int(stay.argmax())
        why.append(f"{t[f]:.2f}秒 体を支える点が、足・座面・手の外へ {stay[f]:.0f} mm")
    use |= walk
    use[:3] = use[-3:] = False
    short = float(info["short"].max())*scale*1000
    if short > 3:
        why.append(f"{t[int(info['short'].argmax())]:.2f}秒 脚が {short:.0f} mm 届かない")
    peak = {k_: round(float(max(lasting(tau[f"{k_}.{sd}"]*use, 1/wf).max() for sd in "LR")), 2) for k_ in ("足首", "ひざ", "股")}
    for k_, lim in zip(peak, LIMIT.values()):
        if peak[k_] > lim:
            why.append(f"{k_}の力 {peak[k_]} Nm/kg が目安 {lim} を超える")
    cut = slice(i0, i0+F*up)
    feet_on = {k_: v[cut] for k_, v in touch.items()}
    part = {k_: v[cut] for k_, v in G.items()}
    free = info["seat"][cut] == 0
    num = inspect(b, part, pel[cut], feet_on, 1/wf, free if free.sum() > 9 else None)
    num |= check.frames(rig, D[:, cut], P[:, cut], feet_on, wf, scale)
    total = np.maximum(N, 1e-6)
    daily = dict(秒=[round(float(x), 4) for x in t[s]], 体重N=round(b.mass*G9, 1),
                 荷重N={k_: v[s].round(1).tolist() for k_, v in load.items()},
                 割合={k_: (v/total)[s].round(4).tolist() for k_, v in load.items()},
                 支え=["・".join(k_ for k_ in load if load[k_][f] > .02*b.mass*G9) for f in range(n)[s]],
                 中心m=(center[s]).round(4).tolist(), 外れmm=np.nan_to_num(out)[s].round(2).tolist(),
                 歩き=(info["walking"][s] > 0).tolist(),
                 座面の効き=info["seat"][s].round(5).tolist(), 背の効き=(np.zeros(F) if info["back"] is None else info["back"][0][s]).round(5).tolist(),
                 手の点={sd: (np.c_[info["held"][sd][0]*scale, info["held"][sd][1]][s].round(5).tolist() if sd in info["held"] else np.zeros((F, 4)).tolist()) for sd in "LR"}, 傾き=info["lean"][s].round(2).tolist(), 関節Nm_kg=peak)
    before = dict(joint_force_Nm_per_kg=peak)
    rep = dict(motion="daily", seconds=round(F/fps, 2), ok=not why, result="不合格" if why else "合格", result_note=None, issues=why,
               corrected=False, note="座面・手の支えを含む動きなので、足だけの補正は掛けない", before=None, after=before, numbers=num, daily=daily,
               series=check.series(rig, part, pel[cut], feet_on, wf, scale, up, num))
    return {k_: v[s] for k_, v in G.items()}, pel[s], {k_: v[s] for k_, v in touch.items()}, rep
