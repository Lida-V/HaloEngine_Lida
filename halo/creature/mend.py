# Copyright (c) 2026 Lida
"""human.py が見つけた無理を、その前後だけ小さく動かして減らす。元の動きは残し、直した案を別に返す。

動かす物は3つ。床に着いた足は動かさない。
  腰の道筋 : 前後・左右・上下のずれ。脚は2本骨の計算で足首へつなぎ直す
  上体の傾き : 腰の骨から上を、前後・左右へ傾ける。頭の向きは保つ
  なめらかさ : 肩・ひじの急な動きを、前後のコマの平均へ寄せる（腕の筋の注意のときだけ）
それぞれを時間の山（なめらかなつぎ足し）で持ち、筋・床・空中の無理と動かす量の両方が小さくなる量を、
計算し直しながら求める。守るコマでは、山の高さを0にする。
"""
from types import SimpleNamespace

import numpy as np

from ..move import body as frame_body
from ..move import check
from ..move.tools import exp, frame, runs, slerp, smooth, ss, unit

HELPER = ("KneeBend", "ElbowBend")
NEAR = .40              # 無理のある所の前後、何秒まで動かすか
STEP = .085             # 山の間隔 秒
# 動かしてよい上限 m・度。狭い方から試し、注意が残るときだけ広げる（最初から広く探すと、要らない大きさの直しに落ち着くことがある）
STAGES = dict(move=.02, tilt=2.), dict(move=.04, tilt=3.5), dict(move=.08, tilt=5.)
LIMIT = STAGES[-1]
AIM = dict(use=.93, gap=.07)        # 上限ちょうどでなく、少し下を目標にする
ROUNDS = 5
ARM = ("三角筋", "大胸筋", "広背筋", "上腕")


def hinge(A, K, E, A1, E1, D_thigh, D_shin):
    """脚の付け根 A と足首 E が動いたときの、ももとすねの回転。ひざの向きは元の面に保つ。戻り値 (もも, すね, 届かない量)"""
    a, b = np.linalg.norm(K-A, axis=1), np.linalg.norm(E-K, axis=1)
    side = D_thigh[:, :, 1]
    e0, e1 = unit(E-A), unit(E1-A1)
    out = K-A-((K-A)*e0).sum(1)[:, None]*e0
    ahead = np.cross(side, e0)      # 伸びきった脚では、ひざの横の軸から前を決める
    ahead = np.where((ahead*out).sum(1)[:, None] < 0, -ahead, ahead)
    pole = out+1e-6*unit(ahead)
    pole1 = unit(pole-(pole*e1).sum(1)[:, None]*e1)
    far = np.linalg.norm(E1-A1, axis=1)
    most = np.maximum((a+b)*.9998, np.linalg.norm(E-A, axis=1))     # 元から伸びきっていたコマは、その長さまで
    L = np.minimum(far, most)
    x = (a*a-b*b+L*L)/(2*L)
    y = np.sqrt(np.maximum(a*a-x*x, 0))
    K1 = A1+e1*x[:, None]+pole1*y[:, None]
    n0, n1 = np.cross(unit(pole), e0), np.cross(pole1, e1)
    turn = lambda p, q: frame(q, n1)@np.swapaxes(frame(p, n0), -1, -2)
    return turn(K-A, K1-A1)@D_thigh, turn(E-K, A1+e1*L[:, None]-K1)@D_shin, far-L


class Shot:
    """1カット。knobs（つまみの値の列）から、動かした姿勢を作る。"""
    def __init__(s, fit, D, P, touch, dt, protect=(), clock=None):
        s.fit, s.rig, s.k, s.dt = fit, fit.rig, fit.k, dt
        s.D, s.P, s.F = D, P, D.shape[1]
        s.touch = {k: np.asarray(v, bool) for k, v in touch.items()}
        s.x = np.arange(s.F, dtype=float) if clock is None else np.asarray(clock, float)     # 画面のコマ → 動きのコマ（時間の演出）
        s.timed = clock is not None
        s.names = [n for n in s.rig.names if not n.startswith(HELPER)]
        t = np.arange(s.F)
        s.mask = np.ones(s.F)
        for p in protect:           # 守るコマとその隣は動かさず、前後 0.2 秒で戻す
            s.mask *= ss(1, 1+max(.2/dt, 2), np.abs(t-p))
        s.air = ~(s.touch["L"] | s.touch["R"])
        # 浮いた足は、着く前後を除いて体に付いて行く
        s.free = {k: smooth((~v)*1., .04/dt)*(~v)*s.air for k, v in s.touch.items()}
        s.easy = {}

    def basis(s, first, last):
        """無理のある first〜last コマの前後に置く時間の山 (山の数, F)"""
        t, h = np.arange(s.F), max(STEP/s.dt, 1.5)
        lo, hi = max(first-NEAR/s.dt, 0), min(last+NEAR/s.dt, s.F-1)
        n = max(int(round((hi-lo)/h)), 2)
        c = np.linspace(lo, hi, n+1)
        h = c[1]-c[0]
        u = np.abs(t-c[:, None])/h
        B = np.where(u < 1, 2/3-u*u+u**3/2, np.where(u < 2, (2-u)**3/6, 0))*1.5      # 3次のなめらかな山
        edge = ss(-1, 4, t)*ss(s.F, s.F-5, t)      # カットの両端は動かさない
        B = B*s.mask*edge
        # 空中では落ち方を変えられない。ずれは、踏み切りから着地まで一定の速さで変える
        for a, b in runs(s.air):
            if a > 0 and b < s.F:
                u = (t[a:b]-(a-1))/(b-a+1)
                line = B[:, a-1:a]*(1-u)+B[:, b:b+1]*u
                hold = s.mask[a:b].min() < 1        # 空中に守るコマがあれば、その間は動かさない
                B[:, a:b] = 0 if hold else line
        return B

    def pose(s, edit, a=0, b=None):
        """a〜b コマの姿勢。edit = dict(move (F,3) m, tilt (F,2) 度, calm {骨: (F,) 0〜1})"""
        w = slice(a, s.F if b is None else b)
        rig, D, P = s.rig, s.D[:, w], s.P[:, w]
        i = rig.i["Pelvis"]
        shift = edit["move"][w]/s.k
        new, s.short = {}, np.zeros(D.shape[1])
        for sd in "LR":
            A, K, E = (P[rig.i[f"{n}.{sd}"]] for n in ("UpperLeg", "LowerLeg", "Foot"))
            go = shift*s.free[sd][w][:, None]
            thigh, shin, short = hinge(A, K, E, A+shift, E+go, D[rig.i[f"UpperLeg.{sd}"]], D[rig.i[f"LowerLeg.{sd}"]])
            new |= {f"UpperLeg.{sd}": thigh, f"LowerLeg.{sd}": shin}
            for n in ("Foot", "Toes"):
                new[f"{n}.{sd}"] = D[rig.i[f"{n}.{sd}"]]
            s.short = np.maximum(s.short, short)
        lean = edit["tilt"][w]
        if np.abs(lean).max() > 0:
            v = np.deg2rad(lean)
            new["Spine"] = exp(np.einsum("fij,fj->fi", D[i], np.c_[v[:, 1], v[:, 0], 0*v[:, 0]]))@D[rig.i["Spine"]]     # 腰から見た前後・左右
        out = D.copy()
        moved = np.zeros(len(rig.names), bool)
        head = rig.i["Head"]
        for k, n in enumerate(rig.names):
            p = rig.p[k]
            if n in new:
                out[k] = new[n]
            elif n in edit["calm"]:     # 親に対する回転を、前後のコマの平均へ寄せる
                if n not in s.easy:
                    local = np.swapaxes(s.D[p], -1, -2)@s.D[k]
                    s.easy[n] = local, mean(local, .06/s.dt)
                local, easy = s.easy[n]
                out[k] = out[p]@slerp(local[w], easy[w], edit["calm"][n][w])
            elif p >= 0 and moved[p] and k != head:
                out[k] = out[p]@np.swapaxes(D[p], -1, -2)@D[k]
            else:
                continue
            moved[k] = True
        return rig.fk({n: out[rig.i[n]] for n in s.names}, P[i]-rig.H[i]+shift)

    def reach(s, a, b):
        """画面の a〜b コマを読むのに要る、動きのコマの範囲"""
        return int(np.floor(s.x[a:b].min())), min(int(np.ceil(s.x[a:b].max()))+1, s.F)

    def solve(s, D, P, a=0, b=None):
        """画面の a〜b コマの力。D・P は reach(a, b) の範囲の姿勢"""
        b = s.F if b is None else b
        lo = s.reach(a, b)[0]
        near = np.clip(np.rint(s.x[a:b]).astype(int), 0, s.F-1)
        if s.timed:
            from ..film import sample
            D, P = sample(D, P, s.x[a:b]-lo)
        return s.fit.solve(D, P, {k: v[near] for k, v in s.touch.items()}, s.dt)

    def report(s, D, P):
        lo, hi = s.reach(0, s.F)
        return s.fit.report(*s.solve(D[:, lo:hi], P[:, lo:hi]), s.dt)


def mean(R, sigma):
    """回転の列を時間方向にならす"""
    M = smooth(R.reshape(len(R), 9), sigma).reshape(-1, 3, 3)
    U, _, V = np.linalg.svd(M)
    U[..., 2] *= np.sign(np.linalg.det(U@V))[..., None]
    return U@V


def badness(rep):
    """注意の重さ。上限を超えた分と、続いた長さ"""
    over = {"筋の上限": .8, "筋で出せない力": .5, "床で支えきれない": .10, "空中の動き": .10, "ひざの逆曲がり": 5.}
    return float(sum((v["value"]/over[v["kind"]]-1+.05)*(v["last"]-v["first"]+1) for v in rep["notices"]))


def groups(rep, dt):
    """近い注意をまとめて、1回で直す区間にする"""
    rows = sorted(rep["notices"], key=lambda v: v["first"])
    out = []
    for v in rows:
        if out and v["first"]-out[-1]["last"] <= .15/dt:
            out[-1]["last"] = max(out[-1]["last"], v["last"])
            out[-1]["rows"].append(v)
        else:
            out.append(dict(first=v["first"], last=v["last"], rows=[v]))
    return out


def knobs(s, g):
    """この区間で使うつまみ [(種類, 向きか骨, 山, 目安の大きさ)]"""
    B = s.basis(s.x[g["first"]], s.x[g["last"]])
    B = B[B.max(1) > .05]
    out = [("move", a, b, w) for a, w in ((0, .03), (1, .02), (2, .03)) for b in B]
    out += [("tilt", a, b, 5.) for a in (0, 1) for b in B]
    arms = {v["where"] for v in g["rows"] if v["kind"] == "筋の上限" and v["where"].startswith(ARM)}
    arms |= {v["where"].split()[0] for v in g["rows"] if v["kind"] == "筋で出せない力" and v["where"].startswith(("肩", "ひじ"))}
    whole = B.sum(0)/max(B.sum(0).max(), 1e-9)
    for sd in {v[-1] for v in arms}:
        out += [("calm", f"{n}.{sd}", whole, .5) for n in ("UpperArm", "Forearm")]
    return out


def edit_of(s, K, x):
    e = dict(move=np.zeros((s.F, 3)), tilt=np.zeros((s.F, 2)), calm={})
    for (kind, at, b, w), v in zip(K, x):
        if kind == "calm":
            e["calm"][at] = np.clip(v*w, 0, 1)*b
        else:
            e[kind][:, at] += b*v*w
    return e


def amount(e):
    return dict(move_cm=float(np.linalg.norm(e["move"], axis=1).max()*100), tilt_deg=float(np.linalg.norm(e["tilt"], axis=1).max()),
                calm=float(max([v.max() for v in e["calm"].values()], default=0.)))


def add(a, b):
    calm = {n: np.maximum(a["calm"].get(n, 0), b["calm"].get(n, 0)) for n in {**a["calm"], **b["calm"]}}
    return dict(move=a["move"]+b["move"], tilt=a["tilt"]+b["tilt"], calm=calm)


def region(s, g, before, most=LIMIT):
    """1つの区間を直す量を求める。before はここまでの直し、most は動かしてよい上限。"""
    K = knobs(s, g)
    if not K:
        return None, "守るコマに囲まれていて、動かせる所がありません"
    # 動く山が効く、画面のコマの範囲
    wide = np.flatnonzero((s.x >= s.x[g["first"]]-(NEAR+.25)/s.dt) & (s.x <= s.x[g["last"]]+(NEAR+.25)/s.dt+1))
    lo, hi = int(wide[0]), int(wide[-1])+1
    limit = np.array([m["max_force"] for m in s.fit.m.muscles])
    weight = s.fit.m.total*9.81
    tall = s.fit.body.sh.top*s.k/2

    def table(e, span):
        """コマごとの無理の表 (種類, コマ)。目標より下は0"""
        a, b = max(span[0]-4, 0), min(span[1]+4, s.F)
        u, v = s.reach(a, b)
        D, P = s.pose(e, u, v)
        short = np.interp(s.x[a:b], np.arange(u, v), s.short)*s.k/.001
        st, r, c = s.solve(D, P, a, b)
        use = np.maximum(c["force"]/limit[:, None]-AIM["use"]*s.fit.hard, 0)/.05
        left = np.maximum(np.abs(c["rest"][s.fit.cover])/s.fit.m.total-.42, 0)/.05
        gap = np.maximum(np.hypot(r["short_N"], r["short_Nm"]/tall)/weight-AIM["gap"], 0)/.03
        T = np.concatenate([use, left, gap[None], short[None]])
        T[:-1, [k-a for k in (0, 1, s.F-2, s.F-1) if a <= k < b]] = 0
        return T[:, span[0]-a:span[1]-a]

    def rest(x, e):
        big = max(np.linalg.norm(e["move"], axis=1).max()/most["move"]-1, 0)*50
        steep = max(np.linalg.norm(e["tilt"], axis=1).max()/most["tilt"]-1, 0)*50
        return np.r_[big, steep, .35*x]

    def rows(x):
        e = add(before, edit_of(s, K, x))
        return np.concatenate([table(e, (lo, hi)).ravel(), rest(x, e)])

    def slope(x, y, h=.08):
        """つまみ1つの効き目は、その山のまわりのコマだけ計算し直して求める"""
        J = np.zeros((len(y), len(x)))
        base = y[:-(len(x)+2)].reshape(-1, hi-lo)
        for n, (_, _, b, _) in enumerate(K):
            z = x+h*np.eye(len(x))[n]
            e = add(before, edit_of(s, K, z))
            on = np.flatnonzero(b > 0)
            on = np.flatnonzero((s.x > on[0]-2) & (s.x < on[-1]+2))
            span = max(on[0]-1, lo), min(on[-1]+2, hi)
            if span[1] <= span[0]:
                continue
            d = np.zeros_like(base)
            d[:, span[0]-lo:span[1]-lo] = table(e, span)-base[:, span[0]-lo:span[1]-lo]
            J[:, n] = np.r_[d.ravel(), rest(z, e)-y[-(len(x)+2):]]/h
        return J

    x = np.zeros(len(K))
    y = rows(x)
    pull = .3
    for _ in range(ROUNDS):
        J = slope(x, y)
        done = False
        for _ in range(5):
            d = np.linalg.solve(J.T@J+pull*np.eye(len(x)), -J.T@y)
            d *= min(1, 1.2/max(np.abs(d).max(), 1e-9))
            y2 = rows(x+d)
            if y2@y2 < y@y*(1-1e-4):
                gain = 1-(y2@y2)/(y@y)
                x, y, pull, done = x+d, y2, pull*.4, True
                break
            pull *= 5
        if not done or gain < .02 or y[:-(len(x)+2)].max() < 1:      # 上限の内側に少し余裕を残した所
            break
    return edit_of(s, K, x), None


def sane(s, D, P):
    """直しが別の崩れを作っていないか。戻り値は理由（なければ None）"""
    rig = s.rig
    if s.short[s.touch["L"] | s.touch["R"]].max(initial=0)*s.k > 5e-4:
        return "足が床の位置へ届かなくなります"
    old = check.jumps(rig, s.P, s.touch, 1/s.dt, s.k)
    new = check.jumps(rig, P, s.touch, 1/s.dt, s.k)
    size = lambda v: sum(q["max_cm"]*min(q["count"], 4) for q in v.values())
    if size(new) > size(old)+.3:
        return "関節の位置が1コマだけ跳びます"
    return None


def shot(fit, D, P, touch, dt, protect=(), clock=None):
    """1カットを直す。戻り値 dict(D, P, edit, before, after, regions)。直せなければ元のまま"""
    s = Shot(fit, D, P, touch, dt, protect, clock)
    none = dict(move=np.zeros((s.F, 3)), tilt=np.zeros((s.F, 2)), calm={})
    first = rep = s.report(D, P)
    edit, log = none, []
    best = (D, P)
    for g in groups(first, dt):
        row = dict(first=g["first"], last=g["last"], notices=[f"{v['kind']} {v['where']} {v['value']}" for v in g["rows"]])
        log.append(row)
        picked, why = None, None
        goal = badness(rep)-badness(dict(notices=[v for v in rep["notices"] if g["first"]-2 <= v["worst"] <= g["last"]+2]))      # この区間の注意がなくなった所
        for most in STAGES:
            e, why = region(s, g, edit, most)
            if why:
                break
            # 求めた量の全部は要らないことが多い。同じだけ良くなる、いちばん小さい割合を使う
            now = None
            for part in (1., .85, .7, .55, .4, .25):
                t = add(edit, dict(move=e["move"]*part, tilt=e["tilt"]*part, calm={n: v*part for n, v in e["calm"].items()}))
                D2, P2 = s.pose(t)
                r2 = s.report(D2, P2)
                bad = sane(s, D2, P2)
                if bad:
                    row["avoided"] = bad
                if bad or badness(r2) >= badness(rep)-1e-6:
                    continue
                if now is None or badness(r2) <= now[0]+1e-9:
                    now = badness(r2), t, (D2, P2), r2
            # 広げた分だけはっきり良くなるときに限り、大きい方を使う
            if now and (picked is None or now[0]-goal < .7*(picked[0]-goal)):
                picked = now
                row["limit"] = dict(move_cm=round(most["move"]*100, 1), tilt_deg=most["tilt"])
            if picked and picked[0] <= goal+1e-6:
                break
        if why:
            row["left"] = why
            continue
        if picked is None:
            row["left"] = row.pop("avoided", None) or "動かしてよい範囲では良くなりません"
            continue
        row.pop("avoided", None)
        _, edit, best, rep = picked
        row["change"] = {k: round(v, 2) for k, v in amount(edit).items()}
    return SimpleNamespace(D=best[0], P=best[1], edit=edit, before=first, after=rep, regions=log, changed=bool(np.abs(edit["move"]).max() > 0 or np.abs(edit["tilt"]).max() > 0 or edit["calm"]))


# ---- 作品 ----
def source(stage, plan):
    """頭の向き・時間の演出・揺れを足す前の動き。保存する素材はここから作る。"""
    from .. import move
    shots = [{k: v for k, v in q.items() if k != "look_at_camera"} for q in plan.shots]
    return move.solve(stage.rig, stage.base.chains, shots, plan.fps, stage.scale, base=stage.base, do_sway=False)


def timing(plan, a, n):
    """カットの時間の演出（画面のコマ → 動きのコマ）と、演出があるか"""
    from .. import film
    x = film.clock(plan.shots, plan.fps)[a:a+n]-a
    return x, np.abs(x-np.arange(n)).max() > 1e-6


def home(rig, scale, shot, D, P):
    """置き場所と向きを外し、素材の原点の動きへ戻す"""
    from ..move.tools import Z, deg
    x, y = shot.get("place", (0, 0))[:2]
    R = deg(Z, float(shot.get("turn", 0)))
    return R.T@D, (P-[-y/scale, x/scale, 0])@R


def run(stage, plan, mass=None, protect=(), only=None, room=0.):
    """注意のあるカットを直す。protect は映像の通しコマ。room は、境目より内側へ残す余裕（0〜1 の割合）。
    戻り値 (結果, Fit, カットごとの材料)"""
    from .. import film
    from . import human
    result, fit, _ = human.analyze(stage, plan, mass)
    fit.hard, fit.long = human.HARD*(1-room), human.LONG*(1-room)
    m, dt = source(stage, plan), 1/plan.fps
    out, stuff = [], []
    for n, ((a, F), rep) in enumerate(zip(film.shot_frames(plan.shots, plan.fps), result["shots"])):
        a, F = int(a), int(F)
        if not rep["notices"] or only and n+1 not in only:
            continue
        x, timed = timing(plan, a, F)
        clock = x if timed else None
        keep = [p for p in protect if a <= p < a+F]
        t = {k: np.asarray(v, bool)[a:a+F] for k, v in m.touch.items()}
        r = shot(fit, m.D[:, a:a+F], m.P[:, a:a+F], t, dt, [x[p-a] for p in keep], clock)
        moved = np.linalg.norm(r.P-m.P[:, a:a+F], axis=2).max(0)*stage.scale*1000
        shift = lambda v: [dict(q, first=q["first"]+a, last=q["last"]+a, worst=q["worst"]+a) for q in v["notices"]]
        out.append(dict(shot=n+1, first=a, count=F, changed=r.changed, before=shift(r.before), after=shift(r.after), regions=[dict(g, first=g["first"]+a, last=g["last"]+a) for g in r.regions],
                        change={k: round(v, 2) for k, v in amount(r.edit).items()}, protected={int(p): round(float(moved[int(round(x[p-a]))]), 3) for p in keep}, moved_mm=round(float(moved.max()), 1)))
        stuff.append(SimpleNamespace(index=n, a=a, F=F, r=r, touch=t, D0=m.D[:, a:a+F], P0=m.P[:, a:a+F], clock=clock))
    return dict(first=result, shots=out), fit, stuff


AGAIN = 3       # 作品へ戻すと補正が掛かり直すので、残った注意をもう一度直す回数
SETTLE = 3      # 普通の補正で動く分を、素材の側で先に引いて読み直す回数
CLOSE_MM = 3.   # 腰が狙った道筋からこれより近ければ、もう引かない


def save(stage, plan, fit, res, stuff, name, protect=()):
    """直したカットを素材にし、作品として解き直して確かめる。良くならなければ素材を消して元のままにする。
    戻り値 dict(motions, shots=差し替えたカットの列, reload=読み直した後の結果)"""
    from .. import film
    from . import clip, human
    todo = [v for v in stuff if v.r.changed]
    names = {v.index: name if len(todo) == 1 else f"{name}_{v.index+1}" for v in todo}
    for v in names.values():
        clip.check_name(v)
    held = {v: p.read_bytes() for v in names.values() if (p := clip.clips.path(v)).is_file()}
    licence, first = plan.report.get("non_commercial", []), {v.index: plan.shots[v.index].get("motion") or {} for v in todo}

    hip = stage.rig.i["Pelvis"]
    aim, lean = {}, {}      # カットごとの、直した後の腰の道筋と、素材の側で先に引いておく分

    def put(shots, v):
        """1カットを素材にして差し替える"""
        q = shots[v.index]
        x = np.arange(v.F, dtype=float) if v.clock is None else np.asarray(v.clock, float)
        aim[v.index] = np.stack([np.interp(x, np.arange(v.r.P.shape[1]), v.r.P[hip][:, c]) for c in range(3)], 1)       # 映像のコマで比べる
        P = v.r.P.copy()
        P[hip] -= lean.get(v.index, 0.)
        D, P = home(stage.rig, stage.scale, q, v.r.D, P)
        was = first[v.index]
        was = was if isinstance(was, str) else was.get("type", "idle")
        clip.write(clip.make(stage.rig, D, P, v.touch, plan.fps, names[v.index], f"{was} の直し", was, clip.hands_of(q, v.F, plan.fps), licence))
        for k in ("speed", "motion_start"):
            q.pop(k, None)
        q["motion"] = names[v.index]

    def restore(files):
        for v in names.values():
            p = clip.clips.JOINED/f"{v}.json"
            if v in files:
                p.write_bytes(files[v])
            elif p.is_file():
                p.unlink()

    try:
        shots, best, kept = [dict(q) for q in plan.shots], None, {}
        for turn in range(AGAIN):
            for v in todo:
                put(shots, v)
                kept[v.index] = v
            again = stage.plan(shots, plan.fps, plan.size)
            look, _, raw = human.analyze(stage, again, fit.body.mass)
            score = sum(badness(look["shots"][i]) for i in names)
            if best is None or score < best[0]-1e-6:
                best = score, again, look, raw, {v: (clip.clips.JOINED/f"{v}.json").read_bytes() for v in names.values()}, turn+1, dict(kept), dict(aim)
            left = [i+1 for i in names if look["shots"][i]["notices"]]
            if not left or turn == AGAIN-1:
                break
            todo = [v for v in run(stage, again, fit.body.mass, protect, left, .1*(turn+1))[2] if v.r.changed]
            if not todo:
                break
        score, again, look, raw, files, turns, kept, aim = best
        restore(files)
        # 作品として読むと、普通の補正がもう一度掛かって腰が動く。動いた分を素材の側で先に引き、狙った道筋へ寄せる
        cuts = film.shot_frames(plan.shots, plan.fps)

        def off(p):
            return {i: p.P[hip][cuts[i][0]:cuts[i][0]+cuts[i][1]]-aim[i] for i in kept}
        worst = lambda g: max(float(np.linalg.norm(x, axis=1).max()) for x in g.values())*stage.scale*1000
        gone = off(again)
        first_mm = worst(gone)
        for _ in range(SETTLE):
            if worst(gone) < CLOSE_MM:
                break
            old = dict(lean)
            for i, v in kept.items():
                lean[i] = lean.get(i, 0.)+gone[i]
                put(shots, v)
            next_ = stage.plan(shots, plan.fps, plan.size)
            look2, _, raw2 = human.analyze(stage, next_, fit.body.mass)
            if sum(badness(look2["shots"][i]) for i in names) > score+1e-6 or worst(off(next_)) > .9*worst(gone):
                lean.clear()
                lean.update(old)
                restore(files)
                break
            again, look, raw, gone = next_, look2, raw2, off(next_)
            score = sum(badness(look["shots"][i]) for i in names)
            files = {v: (clip.clips.JOINED/f"{v}.json").read_bytes() for v in names.values()}
        worse = [i+1 for i in names if badness(look["shots"][i]) >= badness(res["first"]["shots"][i])-1e-6]
        verdict = lambda p, i: p.report["shots"][i].get("result")
        failed = [i+1 for i in names if verdict(again, i) == "不合格" and verdict(plan, i) != "不合格"]
        if worse or failed:
            raise ValueError(f"作品へ戻して解き直すと、カット {worse or failed} は{'注意が減りません' if worse else '動きの検査が不合格になります'}。元のままにしました")
    except Exception:
        restore(held)
        raise
    body = [stage.rig.i[n] for n in fit.m.names]
    gap = np.linalg.norm(again.P[body]-plan.P[body], axis=2)*stage.scale*1000
    spans = {i: film.shot_frames(plan.shots, plan.fps)[i] for i in names}
    report = dict(notices=[dict(q, shot=i+1) for i in names for q in look["shots"][i]["notices"]], turns=turns, aim_mm=dict(before=round(first_mm, 1), after=round(worst(gone), 1)),
                  moved_mm={i+1: round(float(gap[:, a:a+n].max()), 1) for i, (a, n) in spans.items()}, protected_mm={int(p): round(float(gap[:, p].max()), 1) for p in protect})
    return dict(motions=list(names.values()), shots=again.shots, reload=report), again, raw
