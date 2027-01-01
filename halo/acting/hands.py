# Copyright (c) 2026 Lida
"""手首と指の自動の演技と、固まった手を見つける検査。

素材・文章から作った動き・つないだ動きは体の22本の骨しか持たず、指は決まった形のまま動かない。立つ・跳ぶ・回る動きも同じ。
元の動きに指が入っていた素材は、その指を使う（assets/motions/fingers、取り込みは halo/finger_import.py）。
動きを解いた後に、次の4つを手首から先だけへ足す。腕・体・足の骨と、手首の位置は変えない。
  遅れ      前腕の回りに、手首が引かれて遅れる。素材が手首の動きを持つときは控えめにする
  ずれ      手の形が変わるとき、人さし指から小指へ順に遅れて動く
  ゆるみ    力の抜けた手だけ、指ごとに曲がりを変え、手首の反りにつれて曲げ伸ばしする（move/passive_hand と同じ腱の計算）
  ゆらぎ    止まっている間も、指と手首がゆっくり数度だけ動く。左右で時期をずらす
体・顔・反対の手に触れている手は動かさない（体の横へ垂らした手は、触れていても控えめに動かす）。こぶし・握る手はゆるめない。
歩く・走る動きは move/passive_hand が、踊り・日常動作・戦闘・運搬はそれぞれの計算が手を決めるので、ここでは検査だけをする。
型を続けて演じる動き（halo/dance/form.py）は、掌の張りとしなりを型の計算が決め、その上へここの動きも足す。拳と勾手は守る。
役・感情・疲れの「手先」（力み・指開き・いじり・手首）は、mood が上の動きに重ねる。

カットの設定  "hand_life": 0〜1（既定 1、0 で足さない）
"""
from functools import lru_cache
import json

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d
from scipy.spatial import cKDTree

from ..core.geom import ROOT, Tree
from ..move import clips
from ..move.passive_hand import coupled
from ..move.tools import CURL, Z, deg, exp, frame, lag, log, mv, slerp, smooth, ss, ss5, unit

TAKEN = ROOT/"assets/motions/fingers"            # 素材に添えた指の動き
DIGITS = ("Index", "Middle", "Ring", "Little")
KINDS = {*CURL, "peace"}
OWN = ("walk", "run", "dance", "daily")         # 手を自分で決める動き
DELAY = dict(Thumb=.015, Index=0., Middle=.022, Ring=.048, Little=.075)     # 秒【仮】
DRAG, DRAG_MOST = .034, 13.                     # 前腕の速さ（度/秒）に掛ける秒数と、遅れの上限 度【仮】
DRIFT = dict(wrist=1.7, finger=(1.6, 2.4, 1.2), thumb=(1., 1.2, .8))        # ゆらぎの大きさ 度【仮】
TOUCH = (.010, .040)                            # 指の芯から面までの距離 m。近い方で動きを止め、遠い方で全部動かす。指の太さは約7mm
MOOD_TOUCH = (.009, .019)                       # 感情などの「手先」は、裾や脚の近くでも見えるように、ほぼ触れている所だけで止める
BESIDE = .75                                    # 体の横へ垂らした手に掛ける割合【仮】
TIGHT = (30., 52.)                              # 指の曲がりの平均 度。これより曲がった手は、握っているとみなす
STILL_S, STILL_DEG, SAME_DEG = 1.4, .5, 1.      # 検査。続く秒数、動きの幅 度、左右の差 度
TORSO = ("Pelvis", "Spine", "Chest", "UpperChest", "Neck", "Head", "UpperLeg", "LowerLeg", "Shoulder", "UpperArm", "Forearm", "Hand", *DIGITS, "Thumb")
T = lambda R: np.swapaxes(R, -1, -2)


def rows(rig, sd):
    """そろっている指の骨の番号 {指: [3本]}"""
    q = {f: [rig.i.get(f"{f}{j}.{sd}") for j in (1, 2, 3)] for f in ("Thumb", *DIGITS)}
    return {f: v for f, v in q.items() if None not in v}


def axis(rig, f, i, sd):
    """節の、曲げの軸（休止の座標）"""
    d = unit(rig.T[i]-rig.H[i])
    sg = 1 if sd == "L" else -1
    return unit(np.array([-.35*sg, 0, -sg])) if f == "Thumb" else unit(np.cross(d, -Z))


def curls(rig, D, sd):
    """指の節の曲がり {指: (3, コマ) 度}"""
    return {f: np.stack([np.degrees(log(T(D[rig.p[i]])@D[i]))@axis(rig, f, i, sd) for i in v]) for f, v in rows(rig, sd).items()}


def tight(c):
    """握っている度合い 0〜1（コマごと）。人さし指だけ伸ばした手も、残りの指で見る"""
    q = [c[f][:2].mean(0) for f in DIGITS if f in c]
    return ss(*TIGHT, np.sort(q, 0)[-2:].mean(0)) if len(q) > 1 else np.zeros(next(iter(c.values())).shape[1]) if c else 0.


# ── 触れている手 ────────────────────────────────────────────────

def cloud(base, sd, most=7000):
    """手が触れる相手の点。自分の腕と、体の骨に付いていない布（揺れる裾・髪）は入れない。部品の名前は見ない"""
    rig = base.rig
    arm = [k for k, n in enumerate(rig.names) if n.endswith("."+sd) and n.split(".")[0].rstrip("0123456789") in ("Shoulder", "UpperArm", "Forearm", "Hand", "Thumb", *DIGITS, "ElbowBend", "ForearmTwist")]
    body = [k for k, n in enumerate(rig.names) if n.split(".")[0].rstrip("0123456789") in TORSO and k not in arm]
    out = []
    for p in base.parts.values():
        if not p.W or not len(p.V):
            continue
        n = np.arange(0, len(p.V), 3 if len(p.V) > 6000 else 1)
        W = np.zeros((len(n), len(rig.names)))
        for b, w in p.W.items():
            if b in rig.i: W[:, rig.i[b]] = np.asarray(w)[n]
        ok = (W[:, body].sum(1) > .75) & (W[:, arm].sum(1) < .1)
        out.append((np.asarray(p.V)[n][ok], W[ok]))
    V = np.concatenate([v for v, _ in out]); W = np.concatenate([w for _, w in out])
    pick = np.linspace(0, len(V)-1, min(most, len(V))).astype(int)
    k = np.argsort(-W[pick], 1)[:, :4]
    w = np.take_along_axis(W[pick], k, 1)
    return V[pick], k, w/w.sum(1, keepdims=True)


def apart(base, D, P, sd, scale):
    """手と、体・顔・反対の手との距離 m（コマごと）"""
    rig = base.rig
    V, k, w = cloud(base, sd)
    F = D.shape[1]
    ids = [i for v in rows(rig, sd).values() for i in v] or [rig.i["Hand."+sd]]
    at = np.arange(0, F, 2)
    d = np.empty(len(at))
    rel = V[:, None]-rig.H[k]
    for q, f in enumerate(at):
        X = (w[..., None]*(P[k, f]+np.einsum("vkij,vkj->vki", D[k, f], rel))).sum(1)
        a = P[ids, f]
        b = a+mv(D[ids, f], rig.T[ids]-rig.H[ids])
        d[q] = cKDTree(X).query(np.concatenate([a, (a+b)/2, b]))[0].min()
    return np.interp(np.arange(F), at, d)*scale


def hanging(rig, D, sd, down=(.78, .92), elbow=(28., 48.)):
    """力を抜いて体の横へ垂らした腕か 0〜1（コマごと）。腰に当てた手は、ひじが曲がっているので入らない"""
    u, f, h = (rig.i[n+"."+sd] for n in ("UpperArm", "Forearm", "Hand"))
    a, b = mv(D[u], unit(rig.H[f]-rig.H[u])), mv(D[f], unit(rig.H[h]-rig.H[f]))
    bend = np.degrees(np.arccos(np.clip((a*b).sum(1), -1, 1)))
    return ss(*down, -b[:, 2])*(1-ss(*elbow, bend))


# ── 足す動き ───────────────────────────────────────────────────

def shifted(R, late):
    """late コマだけ遅らせた回転"""
    t = np.maximum(np.arange(len(R))-late, 0)
    i = np.minimum(t.astype(int), len(R)-1)
    return slerp(R[i], R[np.minimum(i+1, len(R)-1)], t-i)


def drift(t, seed, amount):
    """ゆっくりしたゆらぎ。時刻だけで決まり、途中から描いても同じ値になる"""
    a, b, c = np.random.default_rng(seed).uniform(0, 2*np.pi, 3)
    return amount*(.62*np.sin(2*np.pi*.19*t+a)+.38*np.sin(2*np.pi*.37*t+b)*np.cos(2*np.pi*.053*t+c))


def begun(shot, at):
    """ゆらぎの時計の始まり。型は、カットを分けても続きの動きになるように、型の時刻を使う"""
    m = shot.get("motion")
    return float(shot.get("motion_start") or 0.) if isinstance(m, dict) and m.get("form") else at


def side(rig, D, sd, dt, t0, gain):
    """1カット・片手。gain: (F,) 足す割合。D を書き換える"""
    F = D.shape[1]
    h, fo, ch = (rig.i[n] for n in ("Hand."+sd, "Forearm."+sd, "UpperChest"))
    Q = rows(rig, sd)
    sg = 1 if sd == "L" else -1
    t = t0+np.arange(F)*dt
    hand = T(D[fo])@D[h]
    local = {i: T(D[rig.p[i]])@D[i] for v in Q.values() for i in v}
    c = curls(rig, D, sd)
    grip = tight(c)
    # 手首
    e = unit(rig.H[h]-rig.H[fo])
    turn = np.zeros((F, 3))
    if F > 2:
        R = T(D[ch])@D[fo]
        w = np.degrees(log(T(R[:-1])@R[1:]))/dt     # 前腕の座標での、胸に対する回り
        w = np.r_[w, w[-1:]]
        w = smooth(w-(w@e)[:, None]*e, .03/dt)
        speed = np.linalg.norm(np.degrees(log(T(hand[:-1])@hand[1:])), axis=1)/dt
        own = 1-.75*ss(10., 45., smooth(np.r_[speed, speed[-1:]], .5/dt))    # 素材が自分で手首を動かしている間は控えめ
        size = np.linalg.norm(w, axis=1)*DRAG
        turn = lag(-w*DRAG*(DRAG_MOST*np.tanh(size/DRAG_MOST)/np.maximum(size, 1e-6))[:, None], dt, 3.4, .75)*own[:, None]
    a, b = unit(np.cross(e, -Z)), unit(np.cross(e, np.cross(e, -Z)))
    turn = turn+a*drift(t, 11+sg, DRIFT["wrist"])[:, None]+b*drift(t, 23+sg, .7*DRIFT["wrist"])[:, None]
    far = np.degrees(np.arccos(np.clip(np.einsum("fij,j,i->f", hand, e, e), -1, 1)))      # もともと大きく折れた手首へは足さない
    k = gain*(1-.6*grip)*(1-ss(48., 68., far))
    new = exp(np.radians(turn)*k[:, None])@hand
    # 指
    loose = gain*(1-grip)
    near = [np.abs(c[f]-np.array(CURL["relax"])[:, None]).mean(0) for f in DIGITS if f in c]
    calm = loose*(1-ss(5., 16., np.mean(near, 0))) if near else loose*0
    D[h] = D[fo]@new
    if len(near) == 4:
        # 腱のつり合いは、手の甲へ反ると指が曲がり、手のひらへ折れると伸びる向き
        L = np.array([[np.linalg.norm(rig.T[i]-rig.H[i]) for i in Q[f]] for f in DIGITS])
        flex = np.degrees(log(new))@unit(np.cross(unit(rig.H[Q["Middle"][0]]-rig.H[h]), -Z))
        q = coupled(np.clip(6.-flex, -18., 20.), L, dt)
        still = coupled(np.zeros(2), L, dt)[:1]
        lean = 2.5 if sd == "L" else -2.             # 左右で力の抜け方を少し変える
    for m, (f, v) in enumerate(Q.items()):
        amp = DRIFT["thumb" if f == "Thumb" else "finger"]
        for j, i in enumerate(v):
            R = slerp(local[i], shifted(local[i], DELAY[f]/dt), gain) if DELAY[f] else local[i]
            ax = axis(rig, f, i, sd)
            add = drift(t, 100*(sg+2)+m, amp[j])*loose
            if f != "Thumb" and len(near) == 4:
                n = DIGITS.index(f)
                add = add+calm*(q[:, n, j]+lean*(1, 1.3, .7)[j]-CURL["relax"][j])+(loose-calm)*.4*(q[:, n, j]-still[0, n, j])
            elif f == "Thumb" and j == 0:
                R = slerp(R, R@deg(Z, sg*9.), calm)     # 力の抜けた親指は、手のひらの側へ寄る
            D[i] = D[rig.p[i]]@R@deg(ax, add)
    return dict(wrist_deg=float(np.abs(np.linalg.norm(turn, axis=1)*k).max()), tight=float(np.mean(grip)), gain=float(np.mean(gain)))


def freedom(base, D, P, sd, scale, fps, touch=TOUCH, **arm):
    """→ (足してよい割合 (F,), 面との距離 m (F,))"""
    d = apart(base, D, P, sd, scale)
    free = ss(*touch, minimum_filter1d(d, max(3, round(.3*fps)), mode="nearest"))
    return np.clip(smooth(np.maximum(free, BESIDE*hanging(base.rig, D, sd, **arm)), .07*fps), 0, 1), d


def off_ball(rig, P, sd, ball, scale, fps):
    """ボールに触れる手は、持つ・投げる・受ける形がもう解かれている。近くにある間は 0、離れたら 1 → (F,)"""
    if ball is None:
        return 1.
    i = [rig.i["Hand."+sd], *(i for v in rows(rig, sd).values() for i in v)]
    d = (np.linalg.norm(P[i]-np.asarray(ball["pos"], float)[None], axis=2).min(0)-ball["radius"])*scale
    d = minimum_filter1d(np.nan_to_num(d, nan=9.), 2*round(.25*fps)+1, mode="nearest")
    return ss(.06, .16, d)


def guarded(base, D, P, sd, scale, fps, gain, near, make):
    """足した手が、足す前より面へ食い込むコマを弱める。make(gain) → (D, P)"""
    for _ in range(4):
        d, p = make(gain)
        over = np.minimum(near, MOOD_TOUCH[0])-apart(base, d, p, sd, scale)
        bad = (over > .0008) & (gain > .02)
        if not bad.any():
            break
        cut = np.where(bad, np.clip(1-over/.006, .25, .7), 1.)
        gain = gain*np.minimum(smooth(minimum_filter1d(cut, max(3, round(.7*fps)), mode="nearest"), .2*fps), 1)
    return d, p, gain


def refloat(rig, was, D, P, sd):
    """手首から先の位置を、骨の長さを保って置き直す。was: 足す前の D"""
    h = rig.i["Hand."+sd]
    under = {h}
    for i in range(len(rig.names)):                 # 親は子より前に並ぶとは限らないので、たどって集める
        j, way = i, []
        while j >= 0 and j not in under:
            way.append(j); j = rig.p[j]
        if j >= 0: under.update(way)
    done, todo = {h}, under-{h}
    digits = {i for v in rows(rig, sd).values() for i in v}
    while todo:
        for i in [i for i in todo if rig.p[i] in done]:
            j = rig.p[i]
            if i not in digits:
                D[i] = D[j]@T(was[j])@was[i]      # 指輪などの骨は、付いている骨と一緒に動く
            P[i] = P[j]+mv(D[j], rig.H[i]-rig.H[j])
            done.add(i); todo.discard(i)



def unknown(shot):
    """素材の、知らない手の形の名前"""
    m = shot.get("motion")
    if not isinstance(m, str) or clips.path(m) is None or not clips.path(m).is_file():
        return []
    h = clips.load(m).get("hands") or {}
    return sorted({q.get(k, "relax") for q in (h.get("mix") or [h]) for k in ("left", "right")}-KINDS)


@lru_cache(8)
def _taken(name, stamp):
    return json.loads((TAKEN/f"{name}.json").read_text("utf8"))


def taken(shot, F, fps):
    """素材に添えた指の動き（halo/finger_import.py）→ {"L": {指: (コマ, 4) 度}, …}。無ければ空"""
    m = shot.get("motion")
    f = TAKEN/f"{m}.json" if isinstance(m, str) else None
    if f is None or not f.is_file():
        return {}
    d, clip = _taken(m, f.stat().st_mtime_ns), clips.load(m)
    if d["frames"] != clip["frames"]:
        raise ValueError(f"{m}: 指の動きと素材の長さが違います。python -m halo.finger_import で取り込み直してください")
    speed = float(shot.get("speed", 1.))
    at = clips.sampler(clip, float(shot.get("motion_start", 0))+np.arange(F)/fps, speed)[1]
    at = np.clip(at, 0, d["frames"]-1)
    return {s: {g: np.stack([np.interp(at, np.arange(d["frames"]), np.asarray(v, float)[:, k]/10) for k in range(4)], 1) for g, v in d[s].items()} for s in "LR" if s in d}


def lay(rig, D, sd, take, gain, t):
    """取り込んだ指の角度を、休止の指からの曲がりとして入れる。元の動きが止まっている所や左右が同じ所のために、差とゆらぎを少し足す"""
    from ..motion_studio.fingers import axes
    k = 1 if sd == "L" else -1
    loose = gain*(1-tight({f: v[:, :3].T for f, v in take.items()}))
    for m, (f, v) in enumerate(rows(rig, sd).items()):
        way = axes(rig, f"{f}.{sd}")
        amp = DRIFT["thumb" if f == "Thumb" else "finger"]
        for j, i in enumerate(v):
            R = deg(way[j][0], take[f][:, j]+loose*(.6*drift(t, 100*(k+2)+m, amp[j])+1.6*k*(f != "Thumb")))
            if j == 0: R = deg(way[0][1], take[f][:, 3])@R
            D[i] = D[rig.p[i]]@R


def chin(base, D, P, sd, scale):
    """曲げた人さし指の第2関節を添える、あごの下の点 (コマ, 3)"""
    rig, h = base.rig, base.rig.i["Head"]
    rest = np.asarray(base.landmarks["chin"], float)-rig.H[h]
    return P[h]+mv(D[h], rest+np.array([.002, .010 if sd == "L" else -.010, -.010])*scale)


SPOT = dict(chin=chin)
CHEEK = dict(side=(48., 56., 64., 70.), tilt=(-24., -12., 0., 10.), back=(8., 22., 36.), up=(.05, .25, .45))    # 探す手の置き方。正面からの角度、
#   頬の面の上下の傾き、指先を後ろへ寝かせる角度、口から目までのどの高さか
# 手のひらを当てる所ごとの、探す範囲。side: 正面から手の側への角度、tilt: 面の上下の傾き、pitch: 指の向き、up: 高さ（腰から首までの割合）
SEEK = dict(waist=dict(side=(60., 75., 90., 105.), tilt=(-15., 0., 15., 30.), pitch=(-50., -30., -10.), up=(-.05, 0., .05), best=80.),
            chest=dict(side=(-24., -12., 0., 12.), tilt=(-10., 8., 24., 40.), pitch=(-20., 0., 20.), up=(-.05, 0., .05), best=-8.),
            arm=dict(side=(-10., 10., 30., 50.), tilt=(0., 20.), pitch=(-20., 5., 30.), up=(-.16, -.1, -.04, .02), best=10.))
# カットに書いた "touch" の、手の向き（前・手の側・上）と高さ
TO = dict(waist=dict(fingers=(.8, -.25, -.55), palm=(-.16, -.97, .21), wrist=(.03, .26, .24)),
          chest=dict(fingers=(0., -.85, .5), palm=(-1., 0., 0.), wrist=(0., 0., .72)),
          arm=dict(fingers=(-.15, -1., .05), palm=(-1., 0., 0.), wrist=(0., 0., 0.)))
WRIST = 75.                                              # 顔の横に置く手で、手首を曲げてよい角度の上限
CLEAR = .010                                             # 顔の横に置く手を、髪と顔から離す量 m
PRESS = .0025                                            # 手のひらが頬へ沈んでよい深さ m。やわらかい所どうしなので少し押す
ONE_CHEEK = 32., 42., 52.                                # カットに書いた頬の手は、前寄りに当てる
SLOW = 1.35                                              # カットに書いた手を、ゆっくり寄せる倍率（頬まで約1秒）
EASY = dict(cheek=.6, chest=.5)                          # カットに書いた手の、指を伸ばす割合
FRONT, HIGH = (36., 42.), .04                      # ひじが肩より HIGH m 以上あがる人物で比べる、前寄りの頬
ASIDE = .05                                              # ひじは、体の真ん中からこれより内へ入れない m


def share(part, rig, bones):
    """点ごとの、bones に付いている割合"""
    o = np.zeros(len(part.V))
    for n, w in part.W.items():
        if rig.i.get(n) in bones:
            o += np.asarray(w, float)
    return o


def feelers(base, sd, most=420):
    """手の面の点（肌でも手袋でも）を間引いて集める → (休止の場所, [(骨, 点ごとの重み)])。無ければ None"""
    from ..motion_studio.limbs import family
    rig, fam = base.rig, set(family(base.rig, "Hand."+sd))
    got = [(q, np.flatnonzero(share(q, rig, fam) > .9)) for q in base.parts.values()]
    total = sum(len(i) for _, i in got)
    if not total:
        return None
    step, V, W, at = max(1., total/most), [], {}, 0
    for q, ids in got:
        ids = ids[np.arange(0, len(ids), step).astype(int)] if len(ids) else ids
        for n, w in q.W.items():
            w = np.asarray(w, float)[ids]
            if n in rig.i and w.any():
                W.setdefault(rig.i[n], []).append((at, w))
        V.append(q.V[ids])
        at += len(ids)
    full = []
    for k, x in W.items():
        w = np.zeros(at)
        for i, y in x:
            w[i:i+len(y)] = y
        full.append((k, w))
    return np.concatenate(V), full


def pose_points(feel, rig, D, P, hand):
    """feelers の点の、1コマの場所（手首から、手の向きで見た値）"""
    V, W = feel
    x = np.zeros_like(V)
    for k, w in W:
        x += w[:, None]*(P[k]+(V-rig.H[k])@D[k].T)
    return (x-P[hand])@D[hand]


def cheek(base, D, P, sd, scale, sides=None, back=None):
    """手のひらで頬を包む置き方を、この人物の手と顔の面から探す → (頭から見た手の向き, 頭から見た手首の場所, 顔の面, 手の点の表)。
    D・P: その手の形になっている1コマ (骨,3,3)・(骨,3)。手のどの点も PRESS より深く入らず、手のひら側がいちばん顔に沿う物を選ぶ"""
    from ..motion_studio.limbs import family
    rig, sg, M = base.rig, 1. if sd == "L" else -1., {k: np.asarray(v, float) for k, v in base.landmarks.items()}
    h, hand = rig.i["Head"], rig.i["Hand."+sd]
    own = share(base.face, rig, {h, *family(rig, "Head")}) > .98
    faces = base.face.T[own[base.face.T].all(1)]
    if not len(faces):
        return None
    skin = Tree(base.face.V, faces)
    feel = feelers(base, sd)
    if feel is None:
        return None
    X = pose_points(feel, rig, D, P, hand)
    f, down = palm(rig, sd)
    size = np.linalg.norm(rig.H[rig.i["Middle1."+sd]]-rig.H[hand])
    inner = X@down > np.median(X@down)                                                  # 手のひらの側の点
    best, backs = None, back or CHEEK["back"]
    for a in sides or CHEEK["side"]:
        for up in CHEEK["up"]:
            u = np.radians(a)
            out = np.array([np.cos(u), sg*np.sin(u), 0.])
            mid = np.array([M["head_center"][0], 0., M["mouth"][2]+up*(M["eye"][2]-M["mouth"][2])])
            d, _ = skin.ray(mid+out*.4/scale, -out, .4/scale)
            if not np.isfinite(d):
                continue
            spot = mid+out*(.4/scale-float(d))
            for e in CHEEK["tilt"]:
                n = np.array([*(out[:2]*np.cos(np.radians(e))), np.sin(np.radians(e))])
                for back in backs:
                    v = np.array([-np.sin(np.radians(back)), 0., np.cos(np.radians(back))])
                    R = frame(-n[None], unit(v-(v@n)*n)[None])[0]@frame(down[None], f[None])[0].T
                    Y = X@R.T+spot-R@(f*size*.72)
                    lo, hi = -.01/scale, .07/scale
                    def look(s):
                        near, k = skin.near(Y+n*s)
                        w = Y+n*s-near
                        return np.linalg.norm(w, axis=1), (w*skin.normal(k)).sum(1) < 0
                    for _ in range(7):                                                  # 面へ近づけ、沈みすぎない所で止める
                        s = (lo+hi)/2
                        r, inside = look(s)
                        lo, hi = (s, hi) if (inside & (r > PRESS/scale)).any() else (lo, s)
                    r, _ = look(hi)
                    cost = np.minimum(r[inner], .04/scale).mean()*scale+.0004*abs(a-60)+.0002*abs(back-22)+.012*abs(up-.15)
                    if best is None or cost < best[0]:
                        best = cost, R, spot-R@(f*size*.72)+n*hi-rig.H[h]
    return None if best is None else (*best[1:], skin, feel)


def palm(rig, sd):
    """休止の向きで、(指の向き, 手のひらの向き)"""
    hand, mid, side, little = (rig.H[rig.i[n+"."+sd]] for n in ("Hand", "Middle1", "Index1", "Little1"))
    f = unit(mid-hand)
    down = np.cross(f, side-little)
    return f, unit(down*(-1. if down[2] > 0 else 1.))                                   # T字の体は、手のひらが下を向く


FORE = .045            # 前腕と袖の太さ m。胸・反対の腕に置く手で、前腕を胴からこれだけ離す


def trunk(base, D, P, scale):
    """胴（体と服）のいちばん外の面からの深さ m を返す関数。点は動作の座標。外なら負"""
    rig = base.rig
    ref = rig.i["UpperChest"]
    got = shell(base, D, P, ref, {rig.i[n] for n in ("Pelvis", "Spine", "Chest", "UpperChest") if n in rig.i}, .6)
    if got is None:
        return None
    tree, axis = Tree(got[0], got[1]), (got[2][:, :2].min(0)+got[2][:, :2].max(0))/2
    axis[0] = rig.H[ref][0]
    return lambda Y: outer(tree, axis, (Y-P[ref])@D[ref]+rig.H[ref], .5/scale)*scale


def elbow(A, W, a, b, chest, mid, fingers, sg, scale, kind="cheek", deep=None):
    """肩 A・手首 W・上腕と前腕の長さ a, b の腕で、ひじを出す向き（胸から見た向き）。手首がいちばん曲がらず、ひじが体の
    真ん中を越えず、肩より上がらない所を、肩と手首を結ぶ線のまわりから選ぶ"""
    e, L = unit(W-A), np.linalg.norm(W-A)
    L = min(L, (a+b)*.9998)
    x = (a*a-b*b+L*L)/(2*L)
    r = np.sqrt(max(a*a-x*x, 0.))
    u = unit(chest[:, 0]-(chest[:, 0]@e)*e)
    v = np.cross(e, u)
    q = np.radians(np.arange(-180., 180., 5.))
    pole = np.cos(q)[:, None]*u+np.sin(q)[:, None]*v
    E = A+e*x+pole*r
    bend = np.degrees(np.arccos(np.clip(unit(W-E)@fingers, -1, 1)))
    at = (E-mid)@chest*scale                                                            # 胸から見た場所（前、左、上）
    cost = bend+(1200 if kind == "beside" else 300)*np.maximum((E-A)@chest[:, 2]*scale, 0)
    if kind == "waist":                                                                   # 腰の手は、ひじを肩より外へ張る。前へは出さない
        side = abs((A-mid)@chest[:, 1])*scale+.10
        cost = cost+3000*np.maximum(side-at[:, 1]*sg, 0)+900*np.maximum(at[:, 0]-.02, 0)
    elif kind in ("chest", "arm"):                                                        # 胸の前を通る腕は、ひじを脇へ下ろす
        cost = cost+3000*np.maximum(abs((A-mid)@chest[:, 1])*scale-.01-at[:, 1]*sg, 0)+900*np.maximum(-.02-at[:, 0], 0)
        cost = cost+500*np.maximum((E-A)@chest[:, 2]*scale+(.16 if kind == "arm" else .22), 0)      # ひじを肩の高さまで上げない
    else:
        far = ASIDE if kind == "cheek" else abs((A-mid)@chest[:, 1])*scale+(.008 if kind == "one" else 0)      # 顔の横・片頬の手は、ひじを肩の下か外へ
        cost = cost+3000*np.maximum(far-at[:, 1]*sg, 0)+900*np.maximum((.12 if kind == "one" else .06)-at[:, 0], 0)
    if kind in ("one", "chest", "arm"):                                                   # 手首を折りすぎるなら、ひじの場所をゆずる
        cost = cost+12*np.maximum(bend-66, 0)
    if deep is not None:                                                                  # 前腕が胴を通らない側
        line = np.concatenate([E+(W-E)*s for s in (.1, .35, .6, .85)])
        cost = cost+4000*np.maximum(deep(line)+FORE, 0).reshape(4, -1).max(0)
    k = int(np.argmin(cost))
    return pole[k]@chest, float(bend[k]), float(cost[k])


def beside(sunk, X, R, wrist, out, scale):      # sunk: 沈みすぎた点を返す関数。X: コマごとの手の点（指の開き方がコマで違う）
    """手を上げ下げする途中で顔へ入るコマの、外 out へ逃がす量 (F,)。R・wrist は頭から見た手の向きと手首の場所"""
    need, deep = np.zeros(len(R)), sunk
    for i in range(len(R)):
        if X[i] is None:
            continue
        Y = X[i]@R[i].T+wrist[i]
        if not deep(Y).any():
            continue
        lo, hi = 0., .12/scale
        for _ in range(6):
            s = (lo+hi)/2
            lo, hi = (s, hi) if deep(Y+out*s).any() else (lo, s)
        need[i] = hi
    return need


def into_skin(skin, scale):
    """面へ PRESS より深く入った点を返す関数。1枚の肌の面に使う"""
    def sunk(Y):
        near, k = skin.near(Y)
        d = np.linalg.norm(Y-near, axis=1)
        return (((Y-near)*skin.normal(k)).sum(1) < 0) & (d > PRESS/scale) & (d < .06/scale)
    return sunk


def outer(tree, axis, Y, reach):
    """縦の軸 axis (前, 左) から見て、点がいちばん外の面より何 m 内にあるか（外なら負）。服の重なりがあっても取り違えない"""
    v = Y[:, :2]-axis
    r = np.maximum(np.linalg.norm(v, axis=1), 1e-6)
    u = np.c_[v/r[:, None], np.zeros(len(Y))]
    o = np.c_[np.broadcast_to(axis, v.shape), Y[:, 2]]+u*reach
    t, _ = tree.ray(o, -u, reach)
    return np.where(np.isfinite(t), reach-np.where(np.isfinite(t), t, 0)-r, -reach)


def shell(base, D, P, ref, bones, least):
    """bones に付いている面（肌・服・髪）を、1コマの形で、骨 ref から見た休止の座標へ置いて集める"""
    rig, V, T, W, at = base.rig, [], [], [], 0
    for q in base.parts.values():
        own = share(q, rig, bones) > least
        t = q.T[own[q.T].all(1)]
        if not len(t):
            continue
        x = np.zeros_like(q.V)
        for n, w in q.W.items():
            if n in rig.i and np.any(w):
                k = rig.i[n]
                x += np.asarray(w, float)[:, None]*(P[k]+(q.V-rig.H[k])@D[k].T)
        V.append((x-P[ref])@D[ref]+rig.H[ref])
        T.append(t+at)
        at += len(q.V)
    if not V:
        return None
    V, T = np.concatenate(V), np.concatenate(T)
    used = np.unique(T)
    return V, T, V[used]


@lru_cache(maxsize=16)
def intent(name):
    """素材の hand_ik（手を置く所）を、当てる手の指定へ直す → [{hand, at, from, to, fingers, palm, wrist}]。
    指と手のひらの向き、手首の場所は、当てている間のまん中の値（頭か腰から見た、前・外・上）。どの体の骨格でもない、素材の骨格の値"""
    clip = clips.load(name)
    ik = clip.get("hand_ik")
    if not ik:
        return []
    from ..move.tools import quat_m
    turn = lambda b, f: quat_m(np.asarray(clip["rot"][b][f], float)[None])[0]
    rest = {k: np.asarray(v, float) for k, v in clip["rest"].items()}
    up = dict(spine="hips", chest="spine", upperChest="chest", neck="upperChest", head="neck")
    out = []
    for s, q in ik.items():
        on = np.flatnonzero(np.asarray(q["w"]) > .98)
        if not len(on) or q["bone"] not in ("head", "hips"):
            continue
        f = int(on[len(on)//2])
        up.update({s+"Shoulder": "upperChest", s+"UpperArm": s+"Shoulder", s+"LowerArm": s+"UpperArm", s+"Hand": s+"LowerArm"})
        G = {"hips": turn("hips", f)}
        for b, p in up.items():
            if b in clip["rot"]:
                G[b] = G[p]@turn(b, f)
        R, sg = G[q["bone"]].T@G[s+"Hand"], 1. if s == "left" else -1.
        see = lambda v: [float(v[2]), float(v[0]*sg), float(v[1])]                       # 素材は (左, 上, 前)
        tall = rest["head"][1]-rest["hips"][1]
        out.append({"hand": s, "at": "beside" if q["bone"] == "head" else "waist", "from": float(on[0]/clip["fps"]), "to": float(on[-1]/clip["fps"]),
                    "fingers": see(R@[sg, 0, 0]), "palm": see(R@[0, -1., 0]), "wrist": [x/tall for x in see(np.asarray(q["off"][f], float))]})
    return out


def near_face(base, D, P, sd, scale, q):
    """顔の横に置く手（ピース、猫の手）→ (骨, 手の向き, 手首, 入りすぎた点を返す関数, 手の点の表)。素材の向きと場所を、この人物の頭の
    大きさに直し、髪と顔から CLEAR だけ離す"""
    from ..motion_studio.limbs import family
    rig, sg, M = base.rig, 1. if sd == "L" else -1., {k: np.asarray(v, float) for k, v in base.landmarks.items()}
    h, hand, feel = rig.i["Head"], rig.i["Hand."+sd], feelers(base, sd)
    got = shell(base, D, P, h, {h, *family(rig, "Head")}, .98)
    if feel is None or got is None:
        return None
    tree, axis = Tree(got[0], got[1]), np.array([M["head_center"][0], 0.])
    side = np.array([1., sg, 1.])
    f, down = palm(rig, sd)
    f1 = unit(np.array(q["fingers"])*side)
    d1 = np.array(q["palm"])*side
    d1 = unit(d1-(d1@f1)*f1)
    R = frame(d1[None], f1[None])[0]@frame(down[None], f[None])[0].T
    tall = rig.H[h][2]-rig.H[rig.i["Pelvis"]][2]
    at = np.array(q["wrist"])*side*tall+[rig.H[h][0], 0., M["chin"][2]]                  # 素材の頭の付け根は、あごの高さとみなす
    X = pose_points(feel, rig, D, P, hand)@R.T
    far = lambda Y: outer(tree, axis, Y, .5/scale) > -CLEAR/scale
    way = np.array([0., sg, 0.])
    lo, hi = 0., .15/scale
    if far(X+at).any():
        for _ in range(8):
            s = (lo+hi)/2
            lo, hi = (s, hi) if far(X+at+way*s).any() else (lo, s)
        at = at+way*hi
    return h, R, at-rig.H[h], lambda Y: outer(tree, axis, Y, .5/scale) > -CLEAR/2/scale, feel


def on_body(base, D, P, sd, scale, q):
    """腰・胸・反対の腕に当てる手。体と服のいちばん外の面へ、手のひらを沿わせる。戻り値は near_face と同じ"""
    from ..motion_studio.limbs import family
    rig, sg, kind = base.rig, 1. if sd == "L" else -1., q["at"]
    q, S = {**TO.get(kind, {}), **q}, SEEK[kind]
    if kind == "arm":
        o = "R" if sd == "L" else "L"
        body = sorted({rig.i[n+"."+o] for n in ("UpperArm", "Forearm")}|(set(family(rig, "UpperArm."+o))-set(family(rig, "Hand."+o))))
        ref = rig.i["UpperChest"]                                                         # 垂らした腕なので、胸から見て縦の軸で測れる
    else:
        body = [rig.i[n] for n in ("Pelvis", "Spine", "Chest", "UpperChest") if n in rig.i]
        ref = body[0] if kind == "waist" else body[-1]
    press = PRESS*(3 if kind == "arm" else 1)                                             # 腕は袖ごと軽くつかむ
    hand, feel = rig.i["Hand."+sd], feelers(base, sd)
    got = shell(base, D, P, ref, set(body), .6)
    if feel is None or got is None:
        return None
    V, F, used = got
    tree, side = Tree(V, F), np.array([1., sg, 1.])
    f, down = palm(rig, sd)
    f1 = unit(np.array(q["fingers"])*side)
    tall = rig.H[rig.i["Head"]][2]-rig.H[rig.i["Pelvis"]][2]
    if kind == "arm":                                                                     # ひじの少し上
        z0 = ((P[rig.i["Forearm."+o]]-P[ref])@D[ref])[2]+rig.H[ref][2]+.12*tall
    else:
        z0 = rig.H[rig.i["Pelvis"]][2]+q["wrist"][2]*tall
    size = np.linalg.norm(rig.H[rig.i["Middle1."+sd]]-rig.H[hand])
    X = pose_points(feel, rig, D, P, hand)
    inner, best = X@down > np.median(X@down), None
    if kind == "arm":                                                                     # 前腕が胴の前を通れる置き方を選ぶ
        top, mid, c = (rig.i[x] for x in ("UpperArm."+sd, "Forearm."+sd, "UpperChest"))
        long = [np.linalg.norm(rig.H[y]-rig.H[x]) for x, y in ((top, mid), (mid, hand))]
        deep = trunk(base, D, P, scale)
    for up in S["up"]:
        z = z0+up*tall
        ring = used[np.abs(used[:, 2]-z) < .03/scale]
        if len(ring) < 8:
            continue
        axis = (ring[:, :2].min(0)+ring[:, :2].max(0))/2
        for a in S["side"]:
            u = np.array([np.cos(np.radians(a)), sg*np.sin(np.radians(a)), 0.])
            o = np.array([*axis, z])
            t, k = tree.ray(o+u*.5/scale, -u, .5/scale)
            if not np.isfinite(t):
                continue
            spot = o+u*(.5/scale-float(t))
            for tilt in S["tilt"]:
                n = np.array([u[0]*np.cos(np.radians(tilt)), u[1]*np.cos(np.radians(tilt)), np.sin(np.radians(tilt))])
                for pitch in S["pitch"]:
                    if kind == "waist":
                        v = np.array([np.cos(np.radians(pitch)), 0., np.sin(np.radians(pitch))])
                    else:                                                                 # 指定の向きから、面の上で少し回す
                        v = exp(n*np.radians(pitch))@f1
                    v = unit(v-(v@n)*n)
                    R = frame(-n[None], v[None])[0]@frame(down[None], f[None])[0].T
                    Y = X@R.T+spot-R@(f*size*.72)
                    lo, hi = -.02/scale, .14/scale
                    for _ in range(8):                                                  # いちばん沈む点が PRESS になる所
                        s = (lo+hi)/2
                        lo, hi = (s, hi) if (outer(tree, axis, Y+n*s, .5/scale) > press/scale).any() else (lo, s)
                    gap = -outer(tree, axis, Y+n*hi, .5/scale)
                    if gap.min() < -1.5*press/scale:                                    # 広がった裾などに掛かったままの置き方は選ばない
                        continue
                    cost = np.clip(gap[inner], 0, .05/scale).mean()*scale+.0002*abs(a-S["best"])+.02*(1-v@f1)+.02*abs(up)
                    if kind == "arm":
                        W = P[ref]+D[ref]@(spot-R@(f*size*.72)+n*hi-rig.H[ref])
                        cost += .0002*elbow(P[top], W, *long, D[c], P[c], D[ref]@R@f, sg, scale, kind, deep)[2]
                    if best is None or cost < best[0]:
                        best = cost, R, spot-R@(f*size*.72)+n*hi, axis
    if best is None:
        return None
    _, R, at, axis = best
    # いちばん近い体の骨に付ける（腰を曲げても、当てた所から離れない）
    weigh = {b: 0. for b in body}
    for p in base.parts.values():
        for n, w in p.W.items():
            if rig.i.get(n) in weigh:
                weigh[rig.i[n]] += float((np.asarray(w, float)*(np.linalg.norm(p.V-(at+[0., 0., 0.]), axis=1) < .1/scale)).sum())
    on = max(weigh, key=weigh.get)
    turn = T(D[on])@D[ref]                                                              # ref から見た値を、on から見た値へ
    move = (P[ref]-P[on])@D[on]
    sunk = lambda Y: outer(tree, axis, (Y-rig.H[on]-move)@turn+rig.H[ref], .5/scale) > press/scale
    return on, turn@R, turn@(at-rig.H[ref])+move, sunk, feel


def cup(base, D, P, sd, w, on, scale, q=None):
    """手を頬・顔の横・腰へ置く。on のコマで、w の割合だけ、手首と手の向きを合わせて、ひじを自然な側へ出す。q: 当てる手の指定
    （None なら頬）。届かない量の最大 m を返す"""
    from types import SimpleNamespace
    from ..motion_studio.limbs import arm, family
    rig = base.rig
    m = on[int(np.argmax(w[on]))]
    kind = q["at"] if q else "cheek"
    own = kind == "cheek" and q and q.get("own")
    if kind == "cheek":
        got = cheek(base, D[:, m], P[:, m], sd, scale, ONE_CHEEK if q and q.get("own") else None)
        got = got and (rig.i["Head"], got[0], got[1], into_skin(got[2], scale), got[3])
    else:
        got = (near_face if kind == "beside" else on_body)(base, D[:, m], P[:, m], sd, scale, q)
    if got is None:
        return None
    head, hold, spot, sunk, feel = got                                                  # head: 手を付ける骨（頭か腰）
    h, u, e, c = (rig.i[n] for n in ("Hand."+sd, "UpperArm."+sd, "Forearm."+sd, "UpperChest"))
    H, wasD, wasP = D[head, on], D.copy(), P.copy()
    start, q = P[h, on].copy(), w[on, None]
    goal = start+q*(P[head, on]+mv(H, spot)-start)
    size = lambda x, y: np.linalg.norm(rig.H[rig.i[y+"."+sd]]-rig.H[rig.i[x+"."+sd]])
    if kind == "cheek" and not own:
        # 手首が肩の近くに来る人物では、耳寄りに当てるとひじが肩より上がる。そのときだけ、前寄りに当てる置き方と比べる
        full = on[w[on] > .999]
        k = int(full[len(full)//2]) if len(full) else m                                   # 当てている真ん中のコマ。頭は、当て始めから動く
        def lift(g):
            A, W, C = P[u, k], P[head, k]+D[head, k]@g[1], D[c, k]
            a, b = size("UpperArm", "Forearm"), size("Forearm", "Hand")
            way, bend, _ = elbow(A, W, a, b, C, P[c, k], D[head, k]@g[0]@palm(rig, sd)[0], 1. if sd == "L" else -1., scale)
            L = np.linalg.norm(W-A)
            x = (a*a-b*b+L*L)/(2*L)
            E = unit(W-A)*x+C@way*np.sqrt(max(a*a-x*x, 0.))
            return float(E@C[:, 2])*scale*100+max(bend-60, 0)*.3                          # ひじの高さ cm と、手首の無理
        high = lift(got[1:3])
        if high > HIGH*100:
            best = high
            for a in FRONT:
                for back in (CHEEK["back"], (50.,)):
                    new = cheek(base, D[:, k], P[:, k], sd, scale, (a,), back)
                    if new is None:
                        continue
                    Y = pose_points(new[3], rig, D[:, k], P[:, k], h)@new[0].T+new[1]+rig.H[head]
                    if np.linalg.norm(Y-new[2].near(Y)[0], axis=1).min()*scale > .0008:     # 頬に触れていない
                        continue
                    if (v := lift(new[:2])) < best-1:
                        best, got = v, (head, *new[:2], into_skin(new[2], scale), new[3])
            if best < high:
                m = k
            head, hold, spot, sunk, feel = got
            goal = start+q*(P[head, on]+mv(H, spot)-start)
    way, *_ = elbow(P[u, m], P[head, m]+D[head, m]@spot, size("UpperArm", "Forearm"), size("Forearm", "Hand"), D[c, m], P[c, m],
                   D[head, m]@hold@palm(rig, sd)[0], 1. if sd == "L" else -1., scale, "one" if own else kind, trunk(base, D[:, m], P[:, m], scale) if own or kind == "arm" else None)
    # ひじの向きは、胸から見て、元の向きから当てるときの向きへゆっくり変える。腕を解く計算の選び方に任せると、ひじが跳ぶ
    l0, e0 = unit(start-P[u, on]), P[e, on]-P[u, on]
    pole0 = mv(T(D[c, on]), unit(e0-(e0*l0).sum(1)[:, None]*l0))
    part = np.arccos(np.clip(pole0@way, -1, 1))[:, None]
    pole = np.where(part < 1e-3, way, (np.sin((1-q)*part)*pole0+np.sin(q*part)*way)/np.maximum(np.sin(part), 1e-6))
    # 手首の向きは、前腕から見て、上げ始め・下げ終わりの形から頬の形へつなぐ。素材の手首は、途中で裏返ることがある
    # （上げる途中から始まる・下げる途中で終わるカットは、つなぐ相手が裏返った手首になるので、まっすぐな手首を使う）
    ends = [T(D[e, on[x]])@D[h, on[x]] if w[on[x]] < .05 else np.eye(3) for x in (0, -1)]
    ends = np.where((on <= m+(w[on] > .999).sum()/2)[:, None, None], *ends)
    out = np.array([.35, 1. if sd == "L" else -1., 0.])
    out, shift = out/np.linalg.norm(out), 0.
    for again in range(2):
        D[:], P[:] = wasD, wasP
        # 手首を届かせてから、肩と手首を結ぶ線のまわりに腕を回して、ひじの向きを決める（先に回すと、届かせるときにずれる）
        gap = arm(rig, SimpleNamespace(D=D, P=P, F=D.shape[1]), sd, on, goal+shift)
        A = P[u, on].copy()
        line = unit(goal+shift-A)
        flat = lambda v: unit(v-(v*line).sum(1)[:, None]*line)
        now, aim = flat(P[e, on]-A), flat(mv(D[c, on], pole))
        R = exp(line*np.arctan2((np.cross(now, aim)*line).sum(1), (now*aim).sum(1))[:, None])
        for i in family(rig, "UpperArm."+sd):
            P[i, on] = A+mv(R, P[i, on]-A)
            D[i, on] = R@D[i, on]
        turn = D[e, on]@slerp(ends, T(D[e, on])@(H@hold), w[on])
        if kind == "beside":                                                            # 面に当てない手は、手首が無理なら手の向きをゆるめる
            arm_way, tips = unit(P[h, on]-P[e, on]), turn@palm(rig, sd)[0]
            over = np.maximum(np.arccos(np.clip((arm_way*tips).sum(1), -1, 1))-np.radians(WRIST), 0)
            turn = exp(unit(np.cross(tips, arm_way)+1e-9)*over[:, None])@turn
        if again:
            break
        X = [pose_points(feel, rig, wasD[:, x], wasP[:, x], h) if kind == "beside" or w[x] <= .999 else None for x in on]
        away = beside(sunk, X, T(H)@turn, mv(T(H), goal-P[head, on])+rig.H[head], out, scale)
        if not away.any():
            break
        shift = mv(H, out)*(smooth(maximum_filter1d(away, 5, mode="nearest"), 1.2))[:, None]      # 前後のコマへなめらかに広げる
    before = D.copy()
    D[h, on] = turn
    for v in rows(rig, sd).values():
        for i in v:
            D[i, on] = turn@T(wasD[h, on])@wasD[i, on]
    refloat(rig, before, D, P, sd)
    return float(gap.max())


OVER = (((.05, .62, -.78), (.7, -.5, -.5)), ((-.62, .62, -.48), (.2, .1, -1.)), ((-.93, .22, .05), (0., .1, -1.)))
#   ピースの親指の、節ごとの (向き, 爪の向き)。左手の休止の形（前が親指側、左が指先、下が手のひら）で、折った薬指の上へ渡す


def vee(rig, D, P, shot, fps):
    """素材のピースを、ピースに見える形へ直す：人さし指と中指を開き、親指を薬指の側へ畳む。元の形は、2本が内へ寄って重なり、親指が立つ"""
    m = shot.get("motion")
    clip = clips.load(m) if isinstance(m, str) else {}
    sides = clip.get("hands") or {}
    n = D.shape[1]
    for s, sd, sg in (("left", "L", 1.), ("right", "R", -1.)):
        if sides.get(s) != "peace" or not all(f in rows(rig, sd) for f in ("Thumb", "Index", "Middle")):
            continue
        at = clips.sampler(clip, float(shot.get("motion_start", 0))+np.arange(n)/fps, float(shot.get("speed", 1.)))[1]
        w = np.asarray((sides.get("weight") or {}).get(s, [1.]), float)
        w = np.interp(at, np.arange(len(w)), w)
        h, was = rig.i["Hand."+sd], D.copy()
        for f, a in (("Index", -16.), ("Middle", 13.)):                                  # 元は内へ7度ずつ。開いた角度は 9 + 6 度
            R = D[h]@deg(Z, sg*a*w)@T(D[h])
            for i in rows(rig, sd)[f]:
                D[i] = R@D[i]
        from ..dance.build import NAIL
        fr = lambda d, q: np.stack([unit(d), unit(np.cross(q, d)), unit(np.cross(d, np.cross(q, d)))], 1)
        flip, chain = np.array([1., sg, 1.]), rows(rig, sd)["Thumb"]
        for j, ((d, q), i) in enumerate(zip(OVER, chain)):
            rest = (rig.H[chain[j+1]] if j < 2 else rig.T[i])-rig.H[i]
            D[i] = slerp(D[i], D[h]@(fr(np.array(d)*flip, np.array(q)*flip)@fr(rest, np.array(NAIL)*flip).T), w)
        refloat(rig, was, D, P, sd)


def wanted(shot):
    """手を当てる所の指定。カットの "touch"、無ければ素材の "touch" か手の置き場"""
    m = shot.get("motion")
    want = [dict(q, own=True) for q in shot.get("touch") or ()] or ((clips.load(m).get("touch") or intent(m)) if isinstance(m, str) else None)      # hand_ik を持つ素材は、そこから読む
    return want or []


def timed(shot, n, fps):
    """カットの手を当てる所を、[(指定, 側, 効き (n,))] で返す"""
    m, want = shot.get("motion"), wanted(shot)
    if not want:
        return []
    if shot.get("touch"):                                     # カットに書いた手は、カットの秒で数える
        t = np.arange(n)/fps
    else:
        clip = clips.load(m)
        t = clips.sampler(clip, float(shot.get("motion_start", 0))+np.arange(n)/fps, float(shot.get("speed", 1.)))[1]/clip["fps"]
    out = []
    for q in want:
        ramp = dict(cheek=.7, beside=.55, waist=.55, chest=.7, arm=.7).get(q["at"], .45)*(SLOW if q.get("own") else 1)      # 寄せる・離す時間 秒
        out.append((q, "L" if q["hand"] == "left" else "R", ss5(q["from"]-ramp, q["from"], t)*(1-ss5(q["to"], q["to"]+ramp, t))))
    return out


def lean(base, D, P, shot, fps, scale, still=None, shaped=False):
    """手を当てる所に合わせて、腕を解き直す。頭や腕の大きさの違う人物でも、その人物の顔の表面に来る。
    手の向きは素材のまま（頬は面に沿わせる）。
    D・P を書き換え、届かない量の最大 m を返す。still を渡すと、あとから指を動かしてよい割合 {側: (F,)} を入れる。
    shaped: 指をもう伸ばしてあるなら True"""
    from types import SimpleNamespace
    from ..motion_studio.limbs import arm
    n, rig = D.shape[1], base.rig
    want = timed(shot, n, fps)
    if not want or "chin" not in getattr(base, "landmarks", {}):
        return None
    p, far = SimpleNamespace(D=D, P=P, F=n), 0.
    for q, sd, w in want:
        on = np.flatnonzero(w > 1e-4)
        if not len(on) or "Index2."+sd not in rig.i:
            continue
        if q.get("own") and q["at"] in EASY and not shaped:
            _fingers(rig, D, P, np.broadcast_to(np.eye(3), D.shape), sd, w*EASY[q["at"]])
        if q["at"] in ("cheek", "beside", "waist", "chest", "arm"):
            far = max(far, cup(base, D, P, sd, w, on, scale, q) or 0.)
            if still is not None and q["at"] != "beside":
                still[sd] = np.minimum(still.get(sd, 1.), 1-ss(.2, .6, w))
            continue
        h, tip = rig.i["Hand."+sd], rig.i["Index2."+sd]
        start, turn = P[h, on].copy(), D[h, on].copy()
        goal = SPOT[q["at"]](base, D, P, sd, scale)[on]
        for _ in range(8):
            aim = goal-(P[tip, on]-P[h, on])
            gap = arm(rig, p, sd, on, start+w[on, None]*(aim-start))
            was = D.copy()
            D[h, on] = turn                                   # 手の向きは素材のまま
            for v in rows(rig, sd).values():
                for i in v:
                    D[i, on] = turn@T(was[h, on])@was[i, on]
            refloat(rig, was, D, P, sd)
        far = max(far, float(gap.max()))
    return far


def unplaced(base, p):
    """手を当てる前の腕に戻した (D, P)。指の形は、手の動きを足した後のまま。戻す手が無ければ None"""
    if not getattr(p, "free", None):
        return None
    from ..motion_studio.limbs import family
    rig, D, P = base.rig, np.array(p.D), np.array(p.P)
    for a, sides, d, q in p.free:
        s = slice(a, a+d.shape[1])
        for sd in sides:
            own = list(family(rig, "UpperArm."+sd))
            D[own, s], P[own, s] = d[own], q[own]
            _fingers(rig, D[:, s], P[:, s], p.D[:, s], sd, 1.)
    return D, P


def _fingers(rig, D, P, like, sd, w):
    """指の曲げを、w の割合だけ like の形にする"""
    was = D.copy()
    for v in rows(rig, sd).values():
        for i in v:
            j = rig.p[i]
            D[i] = D[j]@slerp(T(was[j])@was[i], T(like[j])@like[i], np.broadcast_to(w, D.shape[1:2]))
    refloat(rig, was, D, P, sd)


def again(base, D, P, first, shots, fr, fps, scale):
    """演技の姿勢（胸・頭・腕）を足した後に、手を当てる。D・P: unplaced に姿勢を足した物、first: 姿勢を足す前の D。
    当てている手の指は、姿勢を足す前の形へ戻す。only: 調べる所（None なら全部）。→ 新しい (D, P)"""
    D, P = np.array(D), np.array(P)
    for q, (a, n) in zip(shots, fr):
        s = slice(a, a+n)
        for r, sd, w in timed(q, n, fps):
            if r["at"] != "beside":
                _fingers(base.rig, D[:, s], P[:, s], first[:, s], sd, ss(.2, .6, w))
        lean(base, D[:, s], P[:, s], q, fps, scale, shaped=True)
    return D, P


def takes(shot, prop):
    """このカットへ足すか"""
    m = shot.get("motion") or {"type": "idle"}
    own = isinstance(m, dict) and m.get("type") in OWN and not m.get("form")       # 型（太極拳など）は、掌の時間が長いので足す
    return prop is None and not own and float(shot.get("hand_life", 1.)) > 0


def live(base, D, P, shots, fr, fps, scale, props=(), balls=()):
    """→ (D, P, 報告)。元の D・P は書き換えない。報告の free は、手を当てる前の腕 [(始まりのコマ, 側, D, P)]（呼ぶ側で外す）。足す所が無ければ、そのまま返す"""
    rig = base.rig
    notes = [f"{q.get('name') or k+1}　手の形 {'・'.join(u)} を知らないので、自然な手で出ます。使えるのは {'・'.join(sorted(KINDS))}"
             for k, q in enumerate(shots) if (u := unknown(q))]
    use = [k for k, q in enumerate(shots) if fr[k][1] > 2 and takes(q, props[k] if k < len(props) else None)]
    if not use or not all(n in rig.i for n in ("Hand.L", "Hand.R", "Forearm.L", "Forearm.R", "UpperChest")):
        return D, P, dict(applied=[], notes=notes)
    D, P = np.array(D), np.array(P)
    done, touch, still, free = [], [], {k: {} for k in use}, []
    for k in use:
        a, n = fr[k]
        vee(rig, D[:, a:a+n], P[:, a:a+n], shots[k], fps)
        sides = {sd for _, sd, w in timed(shots[k], n, fps) if w.any()}
        if sides:
            free.append((a, sides, D[:, a:a+n].copy(), P[:, a:a+n].copy()))
        far = lean(base, D[:, a:a+n], P[:, a:a+n], shots[k], fps, scale, still[k])
        if far and far > .01:
            notes.append(f"{shots[k].get('name') or k+1}　顔に当てる手が {far*1000:.0f} mm 届きません")
    for sd in "LR":
        if not rows(rig, sd):
            notes.append(f"{'左' if sd == 'L' else '右'}手の指の骨がそろっていないので、手首だけを動かします")
        for k in use:
            a, n = fr[k]
            s = slice(a, a+n)
            A, B = D[:, s].copy(), P[:, s].copy()
            away = off_ball(rig, B, sd, balls[k] if k < len(balls) else None, scale, fps)*still[k].get(sd, 1.)
            take = taken(shots[k], n, fps).get(sd) if float(shots[k].get("hand_life", 1.)) > 0 else None
            if take:
                gain = freedom(base, A, B, sd, scale, fps)[0]*away*float(shots[k].get("hand_life", 1.))
                lay(rig, D[:, s], sd, take, gain, a/fps+np.arange(n)/fps)
                refloat(rig, A, D[:, s], P[:, s], sd)
                done.append(dict(shot=k, side=sd, taken=True))
                continue
            life = float(shots[k].get("hand_life", 1.))
            gain = freedom(base, A, B, sd, scale, fps)[0]*away
            info = side(rig, D[:, s], sd, 1/fps, begun(shots[k], a/fps), gain*life)
            refloat(rig, A, D[:, s], P[:, s], sd)
            touch += [[sd, a+x, a+y-1] for x, y in _spans(gain < .3, 1)]
            done.append(dict(shot=k, side=sd, **{x: round(y, 2) for x, y in info.items()}))
    return D, P, dict(applied=done, notes=notes, touch=touch, free=free)


# ── 役・感情・疲れ ────────────────────────────────────────────

PARTS = ("力み", "指開き", "いじり", "手首")
PART = dict(Thumb=(.5, 1.), Index=(.8, .9), Middle=(1., .1), Ring=(1.1, .6), Little=(1.25, 1.2))    # 指ごとの (曲げ, 開き) の割合
STIFF, LIMP, OPEN = (9., 29., 17.), (16., 21., 11.), (13., 17., 8.)       # 力み・脱力・開きで動く、節ごとの曲げ 度【仮】


def rub(t, seed, amount):
    """指先をいじる動き。出たり止まったりする → (効き, 親指の往復 -1〜1, 人さし指の往復)"""
    a, b = np.random.default_rng(seed).uniform(0, 2*np.pi, 2)
    on = ss(-.8, -.1, np.sin(2*np.pi*.14*t+a)+.55*np.sin(2*np.pi*.31*t+b))*amount
    return on, np.sin(2*np.pi*1.35*t), np.sin(2*np.pi*1.35*t+1.9)


def mood(stage, p, fx, cuts, seed, busy=None):
    """役・感情・疲れの「手先」を、手首から先へ足す。fx: roles.Effects。busy: 道具を持つ手（変えない）"""
    from copy import copy
    if not any(np.any(fx(k)) for k in PARTS):
        return p
    base, rig, scale = stage.base, stage.rig, stage.scale
    out = copy(p)
    for k, sd in enumerate("LR"):
        if sd == busy or not rows(rig, sd) or "Hand."+sd not in rig.i:
            continue
        D, P = out.D, out.P
        gain, near = (np.concatenate(q, -1) for q in zip(*(freedom(base, D[:, a:a+n], P[:, a:a+n], sd, scale, p.fps, MOOD_TOUCH, down=(.5, .72), elbow=(50., 72.)) for a, n in cuts)))
        for (a, n), ball in zip(cuts, getattr(p, "balls", None) or ()):
            gain[a:a+n] *= off_ball(rig, P[:, a:a+n], sd, ball, scale, p.fps)
        out.D, out.P, _ = guarded(base, D, P, sd, scale, p.fps, gain, near, lambda g: moved(rig, D, P, fx, sd, p.fps, seed+97*k, g))
    # 影響の無いコマ（保護した決めなど）は、計算の丸めも残さない
    still = ~np.any([np.abs(fx(k)) > 0 for k in PARTS], axis=0)
    if out is not p and out.D is not p.D:
        out.D[:, still], out.P[:, still] = p.D[:, still], p.P[:, still]
    return out


def within(now, add, lo, hi):
    """足した角度を、関節の範囲の3度内側までで止める。もともと外にある所は、それ以上外へ出さない"""
    return np.clip(now+add, np.minimum(now, lo+3), np.maximum(now, hi-3))-now


def moved(rig, D0, P0, fx, sd, fps, seed, gain):
    """片手へ「手先」を足した (D, P)"""
    from ..motion_studio.fingers import RANGE, SPREAD, axes
    now = curls(rig, D0, sd)
    D, P, Q = D0.copy(), P0.copy(), rows(rig, sd)
    F = D.shape[1]
    loose = gain*(1-tight(curls(rig, D, sd)))
    local = {i: T(D[rig.p[i]])@D[i] for v in Q.values() for i in v}
    h, fo = rig.i["Hand."+sd], rig.i["Forearm."+sd]
    # 手首は重さで垂れる。垂らした腕では向きが変わらず、水平に近いほど大きい
    e = unit(rig.H[h]-rig.H[fo])
    u, along = (mv(D[i], np.broadcast_to(e, (F, 3))) for i in (h, fo))
    far = np.degrees(np.arccos(np.clip((along*u).sum(1), -1, 1)))
    D[h] = exp(np.cross(u, -Z)*(np.radians(fx("手首"))*gain*(1-ss(40., 62., far)))[:, None])@D[h]
    hard, soft = np.maximum(fx("力み"), 0), np.maximum(-fx("力み"), 0)
    wide = fx("指開き")
    on, x, y = rub(np.arange(F)/fps, seed, fx("いじり")*loose)
    for f, v in Q.items():
        b, q = PART[f]
        way = axes(rig, f"{f}.{sd}")
        for j, i in enumerate(v):
            add = b*(STIFF[j]*hard+LIMP[j]*soft-OPEN[j]*np.maximum(wide, 0)/9)*loose
            R = local[i]
            if f == "Thumb":
                add = add+on*(6+8*x)*(j > 0)
            elif f == "Index":
                add = add+on*((13, 17, 8)[j]+(3, 7, 4)[j]*y)
            elif f == "Middle":
                add = add+on*((8, 11, 5)[j]-(2, 4, 2)[j]*y)
            if j == 0:      # いじる間は、親指を人さし指へ寄せる
                R = R@deg(way[0][1], within(np.degrees(log(R))@way[0][1], q*wide*loose-(11.+3*x)*on*(f == "Thumb"), *(SPREAD["thumb"] if f == "Thumb" else SPREAD["finger"])))
            D[i] = D[rig.p[i]]@R@deg(way[j][0], within(now[f][j], add, *RANGE["thumb" if f == "Thumb" else "finger"][j]))
    refloat(rig, D0, D, P, sd)
    return D, P


# ── 検査 ───────────────────────────────────────────────────

def _spans(on, least):
    e = np.flatnonzero(np.diff(np.r_[0, on.astype(int), 0]))
    return [(int(a), int(b)) for a, b in zip(e[::2], e[1::2]) if b-a >= least]


def inspect(rig, D, fr, fps, held=(), touch=()):
    """固まった手・左右同じ手を探す。→ [{"what","side","from","to"}]。コマは出力の番号、to を含む。
    held: 手が物や相手で決まっているカットの番号（調べない）。touch: 体に触れて止めている [手, 始まり, 終わり]（固まったとは数えない）。動画を短く切っただけの所は、カットの長さで見る"""
    out = []
    for k, (a, n) in enumerate(fr):
        least = min(round(STILL_S*fps), n)
        if k in held or least < .7*fps:
            continue
        q = {sd: curls(rig, D[:, a:a+n], sd) for sd in "LR"}
        if not all(len(v) == 5 for v in q.values()):
            continue
        A = {sd: np.concatenate([v[f] for f in sorted(v)]) for sd, v in q.items()}
        firm = {sd: tight(v) > .5 for sd, v in q.items()}
        for sd, x, y in touch:
            firm[sd][max(x-a, 0):max(y-a+1, 0)] = True
        for sd in "LR":
            X = A[sd]
            # 窓の中の動きの幅が、どの節でも小さい所
            W = maximum_filter1d(X, least, axis=1)-minimum_filter1d(X, least, axis=1)
            mid = (W.max(0) < STILL_DEG) & ~firm[sd]
            mid[:least//2] = mid[n-(least-1)//2:] = False if least < n else mid[least//2]
            on = np.zeros(n, bool)
            for i in np.flatnonzero(mid):
                on[max(0, i-least//2):i+(least+1)//2] = True
            out += [dict(what="指が固まったまま", side=sd, **{"from": a+x, "to": a+y-1}) for x, y in _spans(on, least)]
        same = (np.abs(A["L"]-A["R"]).mean(0) < SAME_DEG) & ~firm["L"] & ~firm["R"]
        out += [dict(what="左右の手が同じ形", side="LR", **{"from": a+x, "to": a+y-1}) for x, y in _spans(same, least)]
    return out


def lines(found):
    """検査の結果を、読む文にする"""
    name = dict(L="左手　", R="右手　", LR="")
    return [f"{name[q['side']]}{q['what']}　{q['from']}〜{q['to']} コマ" for q in found]
