# Copyright (c) 2026 Lida
"""技の時間割から全身を作る。

順番は、足の置き場 → 重心の道筋 → 腰・胸 → 武器かこぶし → 腕 → 釣り合いの補正（move.body.correct）→ 腕の解き直し。
打つ瞬間の武器は、体が決まった後に「通る所」へ合わせ直す。長さは m、骨の計算だけ骨格の単位。
"""
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np

from ..dance.build import NAIL, fold_thumb
from ..move import check, gait
from ..move.act import twist
from ..move.body import Body, correct, inspect, outside, support, zmp
from ..move.shape import of, stand as stand_drop
from ..move.sword import hand, reach
from ..move.tools import *
from . import weapon
from .arms import Lean, hold

FINE = 96               # 計算の細かさの下限（コマ/秒）。振りは0.1秒台なので、画面のコマより細かく解く
BIND = .05              # 刃を合わせる瞬間に、狙いへ足し戻してよい量 m
FIX = .17               # 打つ瞬間に、腕だけで合わせてよい量 m
GRIP_BACK = .085        # 右手から左手までの距離（腕の長さ .419 m の体）
Q = np.array([[0, 0, 1.], [1., 0, 0], [0, 1., 0]])


def rate(fps):
    """計算の細かさ。画面のコマの倍数にして、当たる時刻が画面のコマと計算のコマの両方に乗るようにする"""
    return int(round(fps*np.ceil(FINE/fps-1e-9)))


def spline(t, keys, n):
    """[(時刻, 値)] を止まらずに通る。同じ時刻は後の値を使う"""
    d = {}
    for a, v in keys:
        d[round(float(a), 5)] = np.asarray(v, float)
    a = sorted(d)
    v = np.array([d[x] for x in a]).reshape(len(a), -1)
    if len(a) == 1:
        return np.repeat(v, len(t), 0)[:, :n]
    from scipy.interpolate import PchipInterpolator
    return PchipInterpolator(a, v, axis=0)(np.clip(t, a[0], a[-1]))


def arc(a, b, u):
    """胸のまわりを回る補間。向きは球の上、長さはまっすぐ"""
    la, lb = np.linalg.norm(a), np.linalg.norm(b)
    w = log(between(np.asarray(a, float)[None], np.asarray(b, float)[None]))[0]
    return mv(exp(w*u[:, None]), np.broadcast_to(unit(a), (len(u), 3)))*(la+(lb-la)*u)[:, None]


def pace(kind, u, p=2.):
    """進み方。止→止、止→通過（速くなる）、通過→止（遅くなる）、ゆっくり"""
    return dict(stop=lambda: ss5(0, 1, u), go=lambda: u**p, land=lambda: 1-(1-u)**p, even=lambda: u, soft=lambda: ss(0, 1, u))[kind]()


class Track:
    """武器かこぶしの通り道。鍵は (時刻, 胸から見た位置 m, 向き2つ, 進み方)"""
    def __init__(s, keys):
        s.keys = sorted(keys, key=lambda q: q["t"])

    def run(s, t):
        """→ 胸から見た位置 (F,3)、向き (F,3,3)"""
        K = s.keys
        x = np.repeat(np.asarray(K[0]["at"], float)[None], len(t), 0)
        R = np.repeat(frame(np.asarray(K[0]["dir"], float), np.asarray(K[0]["side"], float))[None], len(t), 0)
        ang = [np.linalg.norm(log((frame(np.asarray(a["dir"], float), np.asarray(a["side"], float)).T@frame(np.asarray(b["dir"], float), np.asarray(b["side"], float)))[None])[0]) for a, b in zip(K, K[1:])]
        for i, (a, b) in enumerate(zip(K, K[1:])):
            m = (t >= a["t"]) & (t <= b["t"]) if i < len(K)-2 else t >= a["t"]
            if not m.any() or b["t"]-a["t"] < 1e-6:
                continue
            u = np.clip((t[m]-a["t"])/(b["t"]-a["t"]), 0, 1)
            kind = b.get("pace", "stop")
            p = r = b.get("power", 2.4)
            if kind == "land" and i and K[i].get("pace") == "go":       # 振り抜きは、当たる瞬間の速さから続ける。向きと位置を別に合わせる
                ago, on = max(a["t"]-K[i-1]["t"], 1e-3), b["t"]-a["t"]
                far = [np.linalg.norm(np.asarray(w["at"], float)-np.asarray(v["at"], float)) for v, w in ((K[i-1], a), (a, b))]
                p = float(np.clip(K[i].get("power", 2.4)*ang[i-1]/ago*on/max(ang[i], .05), 1.3, 5.))
                r = float(np.clip(K[i].get("power", 2.4)*far[0]/ago*on/max(far[1], .02), 1.3, 5.))
            u, w = pace(kind, u, p), pace(kind, u, r)
            x[m] = arc(np.asarray(a["at"], float), np.asarray(b["at"], float), w) if a.get("round", True) and b.get("round", True) else np.asarray(a["at"], float)+(np.asarray(b["at"], float)-np.asarray(a["at"], float))*w[:, None]
            A, B = (frame(np.asarray(q["dir"], float), np.asarray(q["side"], float)) for q in (a, b))
            R[m] = slerp(np.repeat(A[None], m.sum(), 0), np.repeat(B[None], m.sum(), 0), u)
            if a.get("point") and b.get("point"):       # 刃は向きだけが決まり。つばの向きは手から決まるので、刃を最短の弧で回す
                e = arc(np.asarray(a["dir"], float), np.asarray(b["dir"], float), u)
                R[m] = np.stack([frame(v, w_) for v, w_ in zip(e, R[m][:, :, 1])])
        # 鍵の所で通り道が折れないよう、ごく短く丸める
        s_ = .015/(t[1]-t[0])
        x = smooth(x, s_)
        U, _, V = np.linalg.svd(smooth(R.reshape(-1, 9), s_).reshape(-1, 3, 3))
        U[..., 2] *= np.sign(np.linalg.det(U@V))[..., None]
        return x, U@V


def feet(rig, plan, t, k):
    """足ごとの道筋 → {足: dict(A 足首, yaw, pitch, bend, on)}。plan: {足: dict(start=(球の位置 m, 向き), steps, yaw, pitch)}"""
    sh = of(rig)
    sole = gait.Sole(sh.ankle, sh.heel, sh.ball, sh.toe_z)
    out = {}
    for sd in "LR":
        sg = 1 if sd == "L" else -1
        q = plan[sd]
        F = len(t)
        B, on, up = np.zeros((F, 2)), np.ones(F, bool), np.zeros(F)
        yaw = spline(t, q["yaw"], 1)[:, 0]
        fi = spline(t, q["pitch"], 1)[:, 0]
        at = np.asarray(q["start"], float)/k
        B[:] = at
        for s in q["steps"]:
            a, b, to = s["lift"], s["land"], np.asarray(s["ball"], float)/k
            m, after = (t >= a-1e-9) & (t < b-1e-9), t >= b-1e-9
            u = np.clip((t[m]-a)/(b-a), 0, 1)
            g = ss5(0, 1, u**s.get("early", .9))
            path = at+(to-at)*g[:, None]
            if s.get("side"):               # 支える足をよける
                path = path+np.asarray(s["side"], float)/k*(np.sin(np.pi*g)**1.2)[:, None]
            B[m], B[after], on[m] = path, to, False
            up[m] = s["high"]/k*np.sin(np.pi*u**.85)**1.4
            lift, drop = s.get("off", 34.), s.get("touch", -8.)
            rest = fi[after][0] if after.any() else 0.
            fi[m] = lift*(1-ss(0, .7, u))+drop*ss(.4, 1, u)
            lead = (t >= a-min(.14, .9*(a-s["since"]))) & (t < a-1e-9)
            if lead.any():
                w = ss(0, 1, (t[lead]-t[lead][0]+1e-9)/max(a-t[lead][0], 1e-6))
                fi[lead] = fi[lead]*(1-w)+lift*w
            n = (t >= b-1e-9) & (t < b+.09)
            fi[n] = drop*(1-ss(b, b+.09, t[n]))+fi[n]*ss(b, b+.09, t[n])
            at = to
        rad, a_ = np.radians(fi), np.radians(yaw)
        fw = np.stack([np.cos(a_), np.sin(a_)], 1)
        lf = np.stack([-fw[:, 1], fw[:, 0]], 1)
        # 床を離れた後、つま先は少しずつ伸びる。一度に伸ばすと、先が床へ潜る
        loose = np.ones(F)
        for a, b in runs(~on):
            loose[a:b] = .35+.65*np.exp(-(np.arange(b-a)*(t[1]-t[0])/.06)**2)
        # かかとを上げる間、床に平らなつま先は動かさない。回る中心を、床の点でなく、つま先の付け根の骨にする
        hinge = sh.toe_z*np.sin(np.maximum(rad, 0))
        A = np.c_[B+twist(fw, rad, sh.toe_z, on)+fw*(sole.x(rad)-sh.ball-hinge)[:, None]-lf*sg*sh.out, sole.z(rad)+up]
        out[sd] = dict(A=A, yaw=yaw, pitch=fi, bend=smooth(np.maximum(fi, 0)*loose, .012/(t[1]-t[0])), on=on, ball=B)
    return out


def torso(rig, head_yaw, hips, chest, head):
    """腰・胸・頭の回転。角度は [左へひねる, 左を上げる, 前へ倒す]（体の向きから見た度）"""
    W = deg(Z, head_yaw)
    at = lambda v: W@deg(Z, v[:, 0])@deg(X, v[:, 1])@deg(Y, v[:, 2])
    G = dict(Pelvis=at(hips), UpperChest=at(chest), Head=at(head))
    G["Spine"], G["Chest"] = slerp(G["Pelvis"], G["UpperChest"], .30), slerp(G["Pelvis"], G["UpperChest"], .68)
    G["Neck"] = slerp(G["UpperChest"], G["Head"], .5)
    return G


def center(rig, D, P):
    """胸の中心（両肩の中点）。武器の位置はここから測る。骨格の単位"""
    return (P[rig.i["UpperArm.L"]]+P[rig.i["UpperArm.R"]])/2


def grip(rig, G, pel, pos, blade, dt):
    """柄を pos（骨格の単位）へ、刃を blade へ向けて両手で握る → (剣の実際の {pos, blade, side}, 握りのずれ cm)"""
    D, P = rig.fk(G, pel)
    H = lambda n, s: rig.H[rig.i[f"{n}.{s}"]]
    ln = np.mean([np.linalg.norm(H("Forearm", s)-H("UpperArm", s))+np.linalg.norm(H("Hand", s)-H("Forearm", s)) for s in "LR"])
    k = ln/.419
    C = D[rig.i["UpperChest"]]
    mid = P[rig.i["UpperChest"]]+mv(C, (H("UpperArm", "L")+H("UpperArm", "R"))/2-rig.H[rig.i["UpperChest"]])
    back = lambda v: np.einsum("fji,fj->fi", C, v)@Q         # 骨格の向き → 素材の向き
    ref = np.array([0, .03, -.016])
    sw = dict(ref_arm=.419, ref_mid=ref, back=GRIP_BACK, grip=ref+back(pos-mid)/k, blade=back(blade), two=np.ones(len(pel)))
    return hold(rig, G, pel, sw, lambda x: np.asarray(x, float), dt)


def arm_limits(rig, most=.96):
    """({左右: 肩から柄の握る所までの、届く長さ}, 右手から左手までの距離)。骨格の単位"""
    H = lambda n, s: rig.H[rig.i[f"{n}.{s}"]]
    return {s: (np.linalg.norm(H("Forearm", s)-H("UpperArm", s))+np.linalg.norm(H("Hand", s)-H("Forearm", s)))*most+.62*np.linalg.norm(hand(rig, s)["off"]) for s in "LR"}, GRIP_BACK*weapon.size(rig)


def within(rig, G, pel, pos, blade, dt, most=.96, keep=None):
    """柄の中心を、両手が届く範囲へ収める。前後のコマへなめらかにつなぐ。
    keep: 場所を守る度合い 0〜1（全コマ）。刃を合わせる瞬間へ、手前の振りかぶりで縮めた分を残さない"""
    D, P = rig.fk(G, pel)
    far, back = arm_limits(rig, most)
    x = pos.copy()
    for _ in range(8):
        for s, d in (("R", 0.), ("L", back)):
            v = x-blade*d-P[rig.i[f"UpperArm.{s}"]]
            n = np.linalg.norm(v, axis=1)
            x = x-v*(np.maximum(n-far[s], 0)/np.maximum(n, 1e-9))[:, None]
    go = x-pos
    big = np.linalg.norm(go, axis=1)
    if big.max() < 1e-5:
        return pos
    from scipy.ndimage import maximum_filter1d
    w = smooth(maximum_filter1d(big, 2*int(.06/dt)+1), .04/dt)
    if keep is not None:
        w = np.maximum(w, big)*(1-keep)+big*keep          # 割合で混ぜる。大きい方を採ると、切り替わる所で手が跳ぶ
    return pos+unit(smooth(go, .04/dt)+1e-9*go)*np.maximum(w, 0)[:, None]*(big.max() > 0)


def fist_point(rig, sd):
    """手首から見た、こぶしの当たる所（人さし指と中指の付け根の少し先）。T字の向き"""
    H = lambda n: rig.H[rig.i[f"{n}.{sd}"]]
    f = unit(H("Middle1")-H("Hand"))
    return (H("Index1")+H("Middle1"))/2-H("Hand")+f*.10*np.linalg.norm(H("Middle1")-H("Hand"))


# 素手のこぶし。指先が手のひらに、親指が人さし指・中指の背に触れる曲げを、Body63の肌で測って決めた【仮】
KNUCKLES = dict(Index=(80, 115, 85), Middle=(76, 95, 45), Ring=(84, 105, 85), Little=(96, 130, 75))
# 親指の節ごとの (向き, 爪の側)。左手・T字の座標で、前・指先・上
OVER = ((.32, .80, -.51), (.95, 0., .2)), ((-.22, .93, -.31), (.6, -.2, -.7)), ((-.95, .32, .05), (0., 0., -1.))


def clench(rig, G):
    """手を固いこぶしにする。共用の fist は指先が手のひらから離れ、打つ手としては半開きに見える"""
    pair = lambda d, n: np.stack([unit(d), unit(np.cross(n, d)), unit(np.cross(d, np.cross(n, d)))], 1)
    for sd in "LR":
        side = np.array([1., 1. if sd == "L" else -1., 1.])
        for name, bends in KNUCKLES.items():
            m = G[f"Hand.{sd}"]
            for j, a in enumerate(bends, 1):
                i = rig.i[f"{name}{j}.{sd}"]
                m = m@exp(unit(np.cross(rig.T[i]-rig.H[i], -Z))*np.radians(a))
                G[f"{name}{j}.{sd}"] = m
        for j, (d, n) in enumerate(OVER, 1):
            i = rig.i[f"Thumb{j}.{sd}"]
            rest = (rig.H[rig.i[f"Thumb{j+1}.{sd}"]] if j < 3 else rig.T[i])-rig.H[i]
            G[f"Thumb{j}.{sd}"] = G[f"Hand.{sd}"]@(pair(np.array(d)*side, np.array(n)*side)@pair(rest, np.array(NAIL)*side).T)


def fists(rig, G, pel, at, R, dt, k):
    """両こぶしを at[足] (F,3)（こぶしの当たる所、骨格の単位）へ置く。R: {側: (F,3,3)} 列は 突く向き・親指の向き"""
    D, P = rig.fk(G, pel)
    C = D[rig.i["UpperChest"]]
    miss = 0.
    for sd, sg in (("L", 1), ("R", -1)):
        g = hand(rig, sd)
        first = Ha = R[sd]@frame(g["f"], g["th"]).T
        pole = mv(C, np.array([-.25, .95*sg, -.75]))           # ふくらんだ袖が胸へ入らないよう、ひじを外へ張る
        # 手の甲と前腕をまっすぐに近づける。手首が折れたままだと、突いた形に見えない
        for _ in range(4):
            K = reach(rig, sd, P[rig.i[f"UpperArm.{sd}"]], at[sd]-mv(Ha, fist_point(rig, sd)), pole)
            way, now = unit(K[3]-K[2]), mv(first, np.broadcast_to(g["f"], K[3].shape))
            ang = np.arccos(np.clip((way*now).sum(1), -1, 1))
            Ha = exp(unit(np.cross(now, way)+1e-9)*np.maximum(ang-np.radians(WRIST), 0)[:, None])@first
        W = at[sd]-mv(Ha, fist_point(rig, sd))
        # 腕が伸び切る手前で、なめらかに止める
        A = P[rig.i[f"UpperArm.{sd}"]]
        far = (np.linalg.norm(rig.H[rig.i[f"Forearm.{sd}"]]-rig.H[rig.i[f"UpperArm.{sd}"]])+np.linalg.norm(rig.H[rig.i[f"Hand.{sd}"]]-rig.H[rig.i[f"Forearm.{sd}"]]))*.985
        v = W-A
        n = np.linalg.norm(v, axis=1)
        over = np.maximum(n-far, 0)
        if over.max() > 0:
            from scipy.ndimage import maximum_filter1d
            W = W-unit(v)*np.maximum(over, smooth(maximum_filter1d(over, 2*int(.06/dt)+1), .04/dt))[:, None]
        U, Fo, _, E = reach(rig, sd, P[rig.i[f"UpperArm.{sd}"]], W, pole)
        G[f"UpperArm.{sd}"], G[f"Forearm.{sd}"], G[f"Hand.{sd}"] = U, Fo, Ha
        miss = max(miss, float(np.linalg.norm(E-W, axis=1).max()))
    return miss


def place(rig, body, base, foot, goal, high, dt, rounds=5):
    """腰を、重心が goal (F,2) m の真上に来るよう置く → (G, pel, 足首)"""
    k = body.k
    H = rig.H[rig.i["Pelvis"]]
    A = {sd: foot[sd]["A"] for sd in "LR"}
    on = {sd: foot[sd]["on"] for sd in "LR"}
    pel = np.c_[goal/k-H[:2], high-H[2]]
    for i in range(rounds):
        pel[:, 2] = high-H[2]
        G = dict(base)
        need = stand_on(rig, G, pel, A, on, dt)
        if need.max() > 1e-4:
            pel[:, 2] -= sink(need, dt)
            G = dict(base)
            stand_on(rig, G, pel, A, on, dt)
        if i == rounds-1:
            break
        D, P = rig.fk(G, pel)
        pel[:, :2] += goal/k-body.com(D, P)[:, :2]
    return G, pel, A, on


def sink(need, dt):
    """足りない分だけ腰を沈める量。広い踏み込みでは、足が着く前から沈んでおき、沈んだ後はゆっくり戻す（決めの低さが保たれ、片脚で急に立ち上がらない）"""
    from scipy.ndimage import maximum_filter1d
    x = maximum_filter1d(need, 2*int(.13/dt)+1)*1.1
    keep = np.exp(-dt/RISE)
    for i in range(1, len(x)):
        x[i] = max(x[i], x[i-1]*keep)
    return smooth(x, .06/dt)


def stand_on(rig, G, pel, A, on, dt):
    """足首を目標へ置く。浮いた足は、脚が伸び切る手前でゆるめる。離れた瞬間から少しずつ効かせ、足首とひざを跳ばせない。
    戻り値は、着いた脚が STRAIGHT より伸びている量（腰を沈めたい量）"""
    D, P = rig.fk(G, pel)
    out, short = {}, np.zeros(len(pel))
    for sd, T in A.items():
        u, l, f = (rig.i[f"{x}.{sd}"] for x in ("UpperLeg", "LowerLeg", "Foot"))
        most = (np.linalg.norm(rig.H[l]-rig.H[u])+np.linalg.norm(rig.H[f]-rig.H[l]))*.9995
        off = ~np.asarray(on[sd], bool)
        w = np.zeros(len(pel))
        for a, b in runs(off):          # 離れてからと、着くまでの時間
            i = np.arange(b-a)
            w[a:b] = ss(0, .08/dt, i.astype(float) if a else np.full(b-a, 1e3))*ss(0, .08/dt, (b-a-i).astype(float) if b < len(pel) else np.full(b-a, 1e3))
        v = T-P[u]
        L = np.linalg.norm(v, axis=1)
        near_ = smooth(1.*~off, .04/dt) > .02        # 着く前と離れた後の少しの間も、伸ばし切らない
        short = np.maximum(short, np.where(near_, L-most*STRAIGHT, 0)*most/np.maximum(np.abs(v[:, 2]), .5*most))
        a = most*.955
        soft = np.where(L > a, a+(most-a)*(1-np.exp(-np.maximum(L-a, 0)/(most-a))), L)
        out[sd] = P[u]+v*((L+(soft-L)*w)/np.maximum(L, 1e-6))[:, None]
    legs(rig, G, pel, out)
    return short


class Front:
    """胴の前の面。休止の形を前から見て、左右・高さごとに面の前後の位置を測る。腕の太さは、広い袖を除いた服までを数える"""
    STEP = .01

    def __init__(s, base, rig, scale, loose):
        from ..core.geom import Tree
        from ..motion_studio.pierce import zone_table
        zone, V, T, at = np.array(zone_table(rig)), [], [], 0
        arm = []
        unit_m = base.height*scale/1.58
        for p in base.parts.values():
            if p.name == weapon.PART or not p.W or not len(p.T):
                continue
            names = list(p.W)
            w = np.stack([np.asarray(p.W[n], float) for n in names], 1)
            z = zone[[rig.i[n] for n in names]][w.argmax(1)]
            z = np.where(w.max(1) > 0, z, "")
            for sd in "LR":
                m = z == "前腕."+sd
                if m.sum() > 20:
                    i = rig.i["Forearm."+sd]
                    e = unit(rig.T[i]-rig.H[i])
                    v = p.V[m]-rig.H[i]
                    r = float(np.percentile(np.linalg.norm(v-(v@e)[:, None]*e, axis=1), 98))
                    if r*scale < loose*unit_m:
                        arm.append(r)
            t = p.T[np.isin(z[p.T], ("胴", "腰")).all(1)]
            if len(t):
                V.append(p.V)
                T.append(t+at)
                at += len(p.V)
        s.arm = max(arm, default=.04)+.014/scale         # 14 mm のすき間。姿勢の補正でこの後わずかに戻る分を見込む
        tree = Tree(np.concatenate(V), np.concatenate(T))
        s.y0, s.z0 = -.22, rig.H[rig.i["Pelvis"]][2]-.05
        y = s.y0+s.STEP*np.arange(45)
        z = s.z0+s.STEP*np.arange(int((rig.H[rig.i["Neck"]][2]-s.z0)/s.STEP)+1)
        Y_, Z_ = np.meshgrid(y, z, indexing="ij")
        o = np.stack([np.full(Y_.size, 1.), Y_.ravel(), Z_.ravel()], 1)
        d, _ = tree.ray(o, np.broadcast_to(np.array([-1., 0, 0]), o.shape).copy(), 2.)
        s.x = np.where(np.isfinite(d), 1-d, -9.).reshape(Y_.shape)
        # 前腕の中心線の真下だけでは、横にある襟や胸の張り出しを見落とす。
        # 断面の円が隣の標本に届く高さを使い、傾いた面で必要な分だけ離す。
        from scipy.ndimage import grey_dilation
        radius = s.arm - .014/scale
        n = min(int(radius / s.STEP), max(s.x.shape))
        u = np.arange(-n, n+1)*s.STEP
        r2 = u[:, None]**2 + u[None, :]**2
        sphere = np.sqrt(np.maximum(0., radius**2-r2))-radius
        s.x = grey_dilation(s.x, footprint=r2 <= radius**2, structure=sphere,
                            mode="constant", cval=-9.)

    def deep(s, rig, D, P, sd, elbow=None):
        """前腕と手が、胴の前の面へ入る深さ (F,)（骨格の単位）。elbow を渡すと、そのひじの位置で、ひじの側だけを見る"""
        c = rig.i["UpperChest"]
        a, b = P[rig.i["Forearm."+sd]] if elbow is None else elbow, P[rig.i["Hand."+sd]]
        out = np.zeros(len(a))
        for u in np.linspace(.45, 1.25, 9) if elbow is None else np.linspace(.1, .95, 9):         # ひじの側は、柄を前へ出しても動かない
            v = np.einsum("fji,fj->fi", D[c], a+(b-a)*u-P[c])+rig.H[c]
            i, j = np.round((v[:, 1]-s.y0)/s.STEP).astype(int), np.round((v[:, 2]-s.z0)/s.STEP).astype(int)
            ok = (i >= 0) & (i < s.x.shape[0]) & (j >= 0) & (j < s.x.shape[1])
            x = s.x[np.clip(i, 0, s.x.shape[0]-1), np.clip(j, 0, s.x.shape[1]-1)]
            out = np.maximum(out, np.where(ok, x+s.arm*(1. if u <= 1 else .7)-v[:, 0], 0))
        return np.clip(out, 0, .12)


def elbows(rig, G, pel, dt):
    """手はそのままで、ひじを肩と手首を結ぶ線のまわりに外へ回し、前腕を胸から離す"""
    if rig.front is None:
        return
    from scipy.ndimage import maximum_filter1d
    D, P = rig.fk(G, pel)
    C = D[rig.i["UpperChest"]]
    for sd in "LR":
        A, E, W = (P[rig.i[f"{n}.{sd}"]] for n in ("UpperArm", "Forearm", "Hand"))
        ax = unit(W-A)
        # ひじが胸の前・外へ動く側へ回す
        way = np.sign((np.cross(ax, E-A)*(C[:, :, 0]+C[:, :, 1]*(.6 if sd == "L" else -.6))).sum(1))
        best = rig.front.deep(rig, D, P, sd, E)
        turn = np.zeros(len(pel))
        if best.max() < .002:
            continue
        for deg_ in (8, 16, 24, 32, 40, 48, 56, 64, 72, 80):
            R = exp(ax*(np.radians(deg_)*way)[:, None])
            d = rig.front.deep(rig, D, P, sd, A+mv(R, E-A))
            pick = d < best-.001
            best, turn = np.where(pick, d, best), np.where(pick, deg_, turn)
        turn = smooth(maximum_filter1d(turn, 2*int(.10/dt)+1), .06/dt)*smooth(way, .06/dt)
        R = exp(ax*np.radians(turn)[:, None])
        G[f"UpperArm.{sd}"], G[f"Forearm.{sd}"] = R@G[f"UpperArm.{sd}"], R@G[f"Forearm.{sd}"]


CORE = "Pelvis Spine Chest UpperChest Neck Head Weapon".split()+[f"{n}.{s}" for s in "LR" for n in
        ["Shoulder", "UpperArm", "Forearm", "Hand", "UpperLeg", "LowerLeg", "Foot", "Toes"]+[f"{f}{i}" for f in ("Thumb", "Index", "Middle", "Ring", "Little") for i in (1, 2, 3)]]


def slim(rig):
    """動きを決める骨だけの骨格。髪・裾・補助の骨を除いて、計算を速くする。姿勢は骨の名前で持つので、結果は元の骨格にそのまま使える"""
    got = rig.__dict__.get("_slim")
    if got is None or got[0] != len(rig.b):
        keep = set()
        for n in CORE:
            while n and n in rig.b and n not in keep:
                keep.add(n)
                n = rig.b[n]["parent"]
        r = Lean({n: b for n, b in rig.b.items() if n in keep})
        r.shape, r.mass, r.front = of(rig), getattr(rig, "mass", None), getattr(rig, "front", None)
        got = rig._slim = len(rig.b), r
    return got[1]


def solve(rig, m, scale, rounds=6):
    """時間割 m（stage が組む辞書）→ 全身。計算の細かさは m["細かさ"]。rounds: 釣り合いを直す回数（間合いを探す間は少なくする）"""
    rig = slim(rig)
    k, RATE = scale, m["細かさ"]
    dt = 1/RATE
    F = int(round(m["秒"]*RATE))+1
    t = np.arange(F)*dt
    sh = of(rig)
    sword = m["武器"] == "剣"
    body = (Armed if sword else Body)(rig, k)
    leg = sh.leg
    foot = feet(rig, m["足"], t, k)
    yaw = spline(t, m["向き"], 1)[:, 0]
    hips, chest, head = (spline(t, m[n], 3) for n in ("腰", "胸", "頭"))
    drop = spline(t, m["沈み"], 1)[:, 0]
    # 息と、止まっている間の小さな揺れ。技の最中は消える
    calm = spline(t, m["静けさ"], 1)[:, 0]
    breath = np.sin(2*np.pi*(t/3.1+m.get("位相", 0.)))
    chest = chest+calm[:, None]*np.stack([.5*np.sin(2*np.pi*t/4.3), 0*t, -1.0*breath], 1)
    drop = drop-calm*.004*breath
    goal = spline(t, m["重心"], 2)
    high = rig.H[rig.i["Pelvis"]][2]-stand_drop(rig)-drop*leg
    base = torso(rig, yaw, hips, chest, head)
    for sd in "LR":
        f = foot[sd]
        Fy = deg(Z, f["yaw"])
        base[f"Foot.{sd}"], base[f"Toes.{sd}"] = Fy@deg(Y, f["pitch"]), Fy@deg(Y, f["pitch"]-f["bend"])
    G, pel, A, on = place(rig, body, base, foot, goal, high, dt)
    W = deg(Z, yaw)
    track = {n: Track(q) for n, q in m["道"].items()}
    path = {n: q.run(t) for n, q in track.items()}
    fix = {n: np.zeros((F, 3)) for n in path}
    away = {n: np.zeros(F) for n in path}       # 小手が胸へ入らないよう、前へ出す量
    moved = [np.zeros(3) for _ in m["当たり"]]
    info = dict(握りのずれmm=0.)
    bind = {}                                   # 刃を合わせる区間ごとの、狙いへ足す量 m
    moment = lambda q: float(q["t"][1 if "in" in q else 0])     # 刃と刃が触れる秒
    keep = np.zeros(F)
    for q in m["合わせる"].get("剣", ()):
        keep = np.maximum(keep, ss(q["from"]-max(q.get("in", 0.), .07), q["from"], t)*(1-ss5(q["to"], q["to"]+q.get("out", .26), t)))

    def goalpoint(n, C):
        """胸から見た道 → 骨格の単位の位置と向き。「合わせる」区間は、場面で決めた位置をそのまま使う"""
        x, R = path[n]
        x = C+mv(W, x)/k+fix[n]/k+W[:, :, 0]*away[n][:, None]
        R = W@R
        if n == "剣" and FLOOR is not None:         # 切先が床へ入る分だけ、柄を持ち上げる
            low = FLOOR/k-(x+R[:, :, 0]*weapon.BLADE[1]*weapon.size(rig))[:, 2]
            if low.max() > 0:
                from scipy.ndimage import maximum_filter1d
                x = x+Z*np.maximum(low, smooth(maximum_filter1d(np.maximum(low, 0), 2*int(.08/dt)+1), .05/dt))[:, None].clip(0)
        for q in m["合わせる"].get(n, ()):
            a, b, out = q["from"], q["to"], q.get("out", .26)
            w = ss(a-q.get("in", 1e-3), a, t)*(1-ss5(b, b+out, t))
            if w.max() <= 0:
                continue
            X_ = np.stack([np.interp(t, q["t"], np.asarray(q["at"], float)[:, j]) for j in range(3)], 1)/k
            if id(q) in bind:
                X_ = X_+bind[id(q)]/k*np.exp(-.5*((t-moment(q))/np.where(t < moment(q), .075, .15))**2)[:, None]
            i = np.clip(np.searchsorted(q["t"], t), 0, len(q["t"])-1)
            S = np.asarray(q["R"], float)[i]
            x = x+(X_-x)*w[:, None]
            R = slerp(R, S, w)
        return x, R

    def arms(G, pel):
        D, P = rig.fk(G, pel)
        C = center(rig, D, P)
        if sword:
            x, R = goalpoint("剣", C)
            real, gap = grip(rig, G, pel, within(rig, G, pel, x, R[:, :, 0], dt, keep=keep), R[:, :, 0], dt)
            G[weapon.BONE] = weapon.turn(rig, real["blade"], real["side"])
            info["握りのずれmm"] = round(gap*10, 1)
            elbows(rig, G, pel, dt)
            return real
        q = {sd: goalpoint(sd, C) for sd in "LR"}
        info["握りのずれmm"] = round(fists(rig, G, pel, {sd: q[sd][0] for sd in "LR"}, {sd: q[sd][1] for sd in "LR"}, dt, k)*k*1000, 1)
        elbows(rig, G, pel, dt)
        return None

    def aim(G, pel):
        """打つ瞬間に通る所からのずれを測り、前後へなめらかに足す → 最大のずれ m"""
        D, P = rig.fk(G, pel)
        worst = 0.
        for v in fix.values():
            v[:] = 0
        for q in m["合わせる"].get("剣", ()):       # 腕が体へ入らないよう柄を外へ逃がす処理の名残を、狙いの側で打ち消す
            c, old = moment(q), bind.get(id(q), np.zeros(3))
            new = old+np.array([np.interp(c, q["t"], np.asarray(q["at"], float)[:, j]) for j in range(3)])-weapon.axis(rig, D, P, k)[0][int(round(c*RATE))]
            bind[id(q)] = new*min(1., BIND/max(np.linalg.norm(new), 1e-9))
            worst = max(worst, float(np.linalg.norm(bind[id(q)]-old)))
        for j, h in enumerate(m["当たり"]):
            i = int(round(h["t"]*RATE))
            now = strike_point(rig, D, P, k, h)[i]
            e = np.asarray(h["所"], float)-now
            worst = max(worst, float(np.linalg.norm(e)))
            meet = next((v for v in m["合わせる"].get("剣", ()) if abs(v["from"]-h["t"]) < 1e-6), None) if h["結果"] == "受けられる" else None
            if meet:                        # 当たる瞬間から先は、場面で決めた位置へ移る。手前の道を、そこへつながるように寄せる
                C = center(rig, D, P)[i]
                old, moved[j] = moved[j], np.asarray(meet["at"][0], float)-(C+W[i]@path["剣"][0][i]/k+W[i][:, 0]*away["剣"][i])*k
                moved[j] = moved[j]*min(1., FIX/max(np.linalg.norm(moved[j]), 1e-9))
                worst = max(worst, float(np.linalg.norm(moved[j]-old)))
            else:
                moved[j] = moved[j]+e
            moved[j] *= min(1., FIX/max(np.linalg.norm(moved[j]), 1e-9))     # これより遠い分は、踏み込みの長さで合わせる（stage）
            fix[h["道"]] += moved[j]*np.exp(-.5*((t-h["t"])/np.where(t < h["t"], .075, .095))**2)[:, None]
        return worst

    def clear(G, pel):
        """小手と胸の重なりを測り、足りない分だけ前へ。前後の時刻へなめらかにつなぐ"""
        if rig.front is None:
            return
        from scipy.ndimage import maximum_filter1d
        free = np.ones(F)
        for h in m["当たり"]:           # 打つ瞬間は、腕が前へ伸びている
            free *= 1-np.exp(-.5*((t-h["t"])/.07)**2)
        for _ in range(3):
            D, P = rig.fk(G, pel)
            d = {sd: rig.front.deep(rig, D, P, sd) for sd in "LR"}
            d = {"剣": np.maximum(d["L"], d["R"])} if sword else d
            if max(v.max() for v in d.values()) < .002:
                break
            for n in away:
                away[n] = np.minimum(away[n]+smooth(maximum_filter1d(d[n], 2*int(.12/dt)+1), .055/dt), .08)*free
            arms(G, pel)

    arms(G, pel)
    clear(G, pel)
    for _ in range(3):
        if aim(G, pel) < .002:
            break
        arms(G, pel)
    # 腕の重さが決まったので、重心を合わせ直してから、釣り合いを直す
    base |= {n: v for n, v in G.items() if n.split(".")[0] in ("Shoulder", "UpperArm", "Forearm", "Hand", weapon.BONE)}
    G, pel, A, on = place(rig, body, base, foot, goal, high, dt)
    before = pel.copy()

    def outside_cm():
        """押す力の中心が、足の外へ出る量 cm（95%の値）。相手とぶつかっている間と、設計で外した区間は除く"""
        st = body.state(G, pel, dt)
        pts, down = support(body, st, on)
        z, _ = zmp(st, body, dt)
        use = np.ones(F, bool)
        for a, b in m["衝突"]:
            use &= (t < a) | (t > b)
        for a, b, _ in m["演出"]:
            use &= (t < a) | (t > b)
        return float(np.percentile(outside(z, pts, down)[use], 95))*100

    # 釣り合いを直すと打つ所がずれ、狙い直すと釣り合いがずれる。両方が収まるまで、交互に直す
    for again in ((rounds,) if rounds < 4 else (rounds, 4, 3, 3, 3)):
        # 突かれる人は、当たるまで知らない。当たる前と後を別々に直して、補正が先回りして体を引かないようにする
        cut = [0]+sorted(int(round(a*RATE)) for a in m["突かれる"])+[F]
        go, r_ = np.zeros((F, 3)), None
        for a, b in zip(cut, cut[1:]):
            s_ = slice(a, b)
            pick = lambda v: {n: x[s_] for n, x in v.items()}
            with holding(sword):
                _, new, _, _, one_ = correct(rig, pick(G), pel[s_].copy(), pick(A), pick(on), RATE, k, again, trust=True)
            d = new-pel[s_]
            if a:
                w = ss(0, PUSH, t[s_]-t[a])[:, None]
                d = go[a-1]*(1-w)+d*w
            go[s_] = d
            r_ = one_ if r_ is None else dict(r_, applied=r_["applied"] or one_["applied"], 後半=one_)
        pel = pel+go
        if again == rounds:
            rep = r_
        # 補正が足の着く瞬間に作る、腰の上下の段をならす
        pel[:, 2] = before[:, 2]+smooth(pel[:, 2]-before[:, 2], .035/dt)
        # ひざの向きは、つま先と腰の向きだけから決め直す。補正の途中の向きを引き継ぐと、足が着く瞬間にひざが横へ跳ぶ
        for sd in "LR":
            G.pop(f"UpperLeg.{sd}"), G.pop(f"LowerLeg.{sd}")
        for _ in range(3):
            need = stand_on(rig, G, pel, A, on, dt)
            if need.max() < 1e-3:
                break
            pel[:, 2] -= sink(need, dt)
        arms(G, pel)
        clear(G, pel)
        for _ in range(4):
            real = arms(G, pel)
            miss = aim(G, pel)
            if miss < .002:
                break
        if rounds >= 4 and again < rounds and miss < .004 and outside_cm() < STEADY:
            break
    real = arms(G, pel)
    if sword:
        shape = dict(left="grip", right="grip")
        fingers(rig, shape, G, np.zeros(F), F)
        w = np.full(F, THUMB)           # 親指を、柄の反対側から人さし指の上へ回す（指の表のままだと、柄に沿って立つ）
        fold_thumb(rig, G, [dict(left="fist", right="fist", weight=dict(left=w, right=w))])
    else:
        clench(rig, G)
    info |= dict(補正=rep, 動かしたcm=round(float(np.linalg.norm(pel-before, axis=1).max())*k*100, 1))
    result = SimpleNamespace(G=G, pel=pel, feet=A, touch=on, t=t, rate=RATE, body=body, info=info, foot=foot, sword=real)
    if sword and rounds >= 4:
        from .guard import receive
        receive(result, m, k)
    return result


def strike_point(rig, D, P, k, h):
    """当てる点の、全コマの位置 m。剣は刃の上の割合、こぶしは指の付け根"""
    if h["道"] == "剣":
        c, b, _ = weapon.axis(rig, D, P, k)
        return c+b*h["刃m"]
    i = rig.i["Hand."+h["道"]]
    return (P[i]+mv(D[i], np.broadcast_to(fist_point(rig, h["道"]), P[i].shape)))*k


SOLVED = {}
FLOOR = .04             # 切先を床から離しておく高さ m【仮】
WRIST = 10.             # こぶしの、前腕に対する折れの上限（度）【仮】
THUMB = 1.              # 剣を握る親指を、こぶしの形へ寄せる割合【仮】
STEADY = 1.5            # 押す力の中心が足の外へ出てよい量 cm（95%の値）。検査の 3 cm より内側でやめる【仮】
RISE = .5               # 沈んだ腰が戻る速さ 秒【仮】
STRAIGHT = .985         # 着いた脚を伸ばしてよい割合。これより伸びると、ひざが一気に伸び切って体が跳ねる【仮】
HIT = .045              # 当たった前後の、相手の力を計算していない秒
PUSH = .12              # 突かれた人が、押されている秒【仮】
POP = .010              # 1コマだけ外れてよい量 m（96コマ/秒のとき）【仮】


def pops(rig, P, k, R, quiet):
    """細かい刻みで、前後2コマずつの3次の曲線から1コマだけ外れる所。振りの速さは数えず、折れと跳びだけを見る。
    quiet: 数えないコマ（刃やこぶしが当たった瞬間は、実際に速さが急に変わる）"""
    out = {}
    lim = POP*(96/R)**2
    for n in ("Forearm", "Hand"):
        for sd in "LR":
            x = P[rig.i[f"{n}.{sd}"]]*k
            e = np.zeros(len(x))
            e[2:-2] = np.linalg.norm(x[2:-2]-(4*(x[3:-1]+x[1:-3])-x[4:]-x[:-4])/6, axis=1)
            e[quiet] = 0
            f = np.flatnonzero(e > lim)
            if len(f):
                out[f"{n}.{sd}"] = dict(frames=f.tolist()[:12], count=len(f), max_cm=round(float(e.max())*100, 1))
    return out


def solved(rig, m, scale):
    """同じ時間割は1回だけ解く"""
    key = m["鍵"] if FLOOR == .04 else f"{m['鍵']}_f{FLOOR!r}"
    if key not in SOLVED:
        while len(SOLVED) > 7:
            SOLVED.pop(next(iter(SOLVED)))
        got = recall("body_"+key)
        if got is None:
            q = solve(rig, m, scale)
            remember("body_"+key, {k: v for k, v in vars(q).items() if k != "body"})
        else:
            q = SimpleNamespace(**got, body=(Armed if m["武器"] == "剣" else Body)(slim(rig), scale))
        SOLVED[key] = q
    return SOLVED[key]


def folder():
    from ..core.geom import ROOT
    p = ROOT/"work"/"cache"/"battle"
    p.mkdir(parents=True, exist_ok=True)
    return p


def recall(name):
    """前に解いた結果。無い・壊れているときは None"""
    import pickle
    p = folder()/(name+".pkl")
    try:
        got = pickle.loads(p.read_bytes())
        p.touch()
        return got
    except (OSError, EOFError, pickle.UnpicklingError, AttributeError, ImportError):
        return None


def remember(name, data, most=40):
    """結果を残す。古い物から消して、most 個までにする"""
    import os
    import pickle
    p = folder()/(name+".pkl")
    t = p.with_suffix(f".{os.getpid()}.tmp")
    t.write_bytes(pickle.dumps(data, 4))
    os.replace(t, p)
    old = sorted(p.parent.glob("*.pkl"), key=lambda x: x.stat().st_mtime)[:-most]
    for x in old:
        x.unlink(missing_ok=True)


def clock(m, x):
    """映像の秒 → 動きの秒。当たった瞬間などで止める分を除く。m["止め"] = [(動きの秒, 止める秒)]"""
    x = np.asarray(x, float)
    y, gone = x.copy(), 0.
    for a, d in sorted(m["止め"]):
        y = np.where(x <= a+gone, y, np.where(x < a+gone+d, a, x-gone-d))
        gone += d
    return y


def shown(m, t):
    """動きの秒 → 映像の秒（止まる所は、止まり始め）"""
    return float(t+sum(d for a, d in m["止め"] if a < t-1e-6))


class Armed(Body):
    """剣を持った体。剣を、手に付いた細い棒として足す"""
    def __init__(s, rig, scale, mass=None):
        super().__init__(rig, scale, mass)
        k = weapon.size(rig)
        g = hand(rig, "R")
        way = g["th"]
        kg = weapon.KG*(k*scale)**3
        long = (weapon.BLADE[1]+.14)*k*scale
        s.i = list(s.i)+[rig.i[weapon.BONE]]
        s.c0 = np.vstack([s.c0, way*weapon.MIDDLE*k])
        s.m = np.r_[s.m, kg]
        s.J = np.concatenate([s.J, (kg*long**2/12*(np.eye(3)-np.outer(way, way))+1e-4*np.eye(3))[None]])
        s.mass += kg


@contextmanager
def holding(sword):
    """この間に move.body.correct が作る体へ、剣の重さを入れる"""
    from ..move import body as b
    plain = b.Body
    if sword:
        b.Body = Armed
    try:
        yield
    finally:
        b.Body = plain


@contextmanager
def dispatch():
    """この間だけ、type が battle の動きを one へ渡す。共有の halo/move は変えない"""
    from .. import move
    plain = move.one

    def pick(rig, shot, F, fps, scale, *a, **k):
        m = shot.get("motion")
        if isinstance(m, dict) and m.get("type") == "battle":
            return one(rig, shot, F, fps, scale)
        return plain(rig, shot, F, fps, scale, *a, **k)
    move.one = pick
    try:
        yield
    finally:
        move.one = plain


def one(rig, shot, F, fps, scale):
    """move.one の代わりに呼ぶ入口。戻り値は move.one と同じ"""
    m, start = shot["motion"], float(shot.get("motion_start", 0))
    if float(shot.get("speed", 1)) != 1:
        raise ValueError("戦闘の速さは、指示の秒で変えてください")
    q = solved(rig, m, scale)
    R, n = q.rate, len(q.t)
    use = np.ones(n, bool)
    use[:3] = use[-3:] = False
    for a, b in m["衝突"]:          # 刃やこぶしが当たっている間は、相手から受ける力を計算していないので、支えの検査から外す
        use &= (q.t < a) | (q.t > b)
    for a, b, what in m["演出"]:
        use &= ~((q.t >= a) & (q.t <= b))
    num = inspect(q.body, q.G, q.pel, q.touch, 1/R, use)
    if not hasattr(q, "num"):
        D, P = rig.fk(q.G, q.pel)
        q.num = check.frames(rig, D, P, q.touch, R, scale)
        quiet = np.zeros(n, bool)
        for a, b in m["衝突"]:
            quiet |= (q.t > a) & (q.t < b)
        q.num["joint_jumps"] = {j: v for j, v in q.num["joint_jumps"].items() if j.split(".")[0] not in ("Forearm", "Hand")} | pops(rig, P, scale, R, quiet)
        q.series = check.series(rig, q.G, q.pel, q.touch, R, scale, 1, num | q.num)
    num |= q.num
    why = check.issues(num)
    x = np.clip(np.round(clock(m, start+np.arange(F)/fps)*R).astype(int), 0, n-1)
    up = R//fps
    pick = lambda v: np.asarray(v)[np.clip(x[:, None]+np.arange(up)-up//2, 0, n-1)].max(1)
    ser = {a: pick(v) if a == "push" else {j: pick(z) for j, z in v.items()} for a, v in q.series.items()}
    rep = dict(motion="battle", seconds=round(F/fps, 2), ok=not why, result="不合格" if why else "合格", result_note=None, issues=why, corrected=q.info["補正"]["applied"],
               note="演出で外した区間は、支えと力の検査に入れていない" if m["演出"] else "", before=q.info["補正"]["before"], after=q.info["補正"]["after"], numbers=num,
               battle=dict(握りのずれmm=q.info["握りのずれmm"], 動かしたcm=q.info["動かしたcm"]), series=ser)
    return {b: v[x] for b, v in q.G.items()}, q.pel[x], {s: v[x] for s, v in q.touch.items()}, rep
