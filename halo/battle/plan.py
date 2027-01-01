# Copyright (c) 2026 Lida
"""指示から、1人ずつの時間割（足・重心・体の向き・武器の道）を組み立てる。相手の受け・よけは、攻めの当たる時刻に合わせる。

位置は m。体の向いている方を前とする座標（前・左・上）で技を書き、向きに合わせて回す。
"""
import numpy as np

from ..move.shape import of
from ..move.tools import *
from . import weapon
from .score import CUTS, FISTS, PUNCH, bad

GUARD = dict(剣=dict(前="R", 幅=.17, 間=.42, 胸=(-10, 0, 5), 腰=(-6, 0, 2), 柄=(.72, -.02, -.46), 刃=(.60, .38, .70), 沈み=.045),
             素手=dict(前="L", 幅=.27, 間=.58, 胸=(-26, 0, 11), 腰=(-24, 0, 5), 沈み=.085))
ARM = .388          # 既定の秒を決めた体の、腕の長さ m（Body63）
PLANT = .055        # 踏み込んだ足が着いてから、打つまでの秒【仮】。先に着いた足で、振る勢いを支える
FAR = .94          # 踏み込んだ足の間の上限（脚の長さに対する割合）
NEAR = .34
CHEST = -.07        # 打つ瞬間の胸の中心は、倒した分を除くと重心より少し後ろにある m（解いた体で測った値）
SWAY = 3.4          # 立った体が倒れる速さ √(g/重心の高さ) 1/秒
HILT = dict(袈裟=(1.0, -.06, .02), 逆袈裟=(1.0, .02, .02), 横薙ぎ=(.92, -.08, -.08), 唐竹=(1.02, -.02, .06), 切り上げ=(.96, .0, -.20), 突き=(1.14, 0., -.02))
AIM_Z = dict(袈裟=.10, 逆袈裟=.10, 横薙ぎ=-.08, 唐竹=.16, 切り上げ=-.12, 突き=-.04)    # 相手の肩の高さから見た、打つ高さ m
CAN_BLOCK = ("袈裟", "逆袈裟", "唐竹", "横薙ぎ")


def near(a, b):
    """角 a（度）を、b に近い側の値へ。180度をまたいでも、体が逆回りに一周しない"""
    return b+(a-b+180) % 360-180


def turned(v, yaw):
    """前・左・上 で書いた向き → 骨格軸"""
    a = np.radians(yaw)
    v = np.asarray(v, float)
    return np.array([v[0]*np.cos(a)-v[1]*np.sin(a), v[0]*np.sin(a)+v[1]*np.cos(a), v[2]])


def level(yaw):
    a = np.radians(yaw)
    return np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])


def beyond(a, b, u):
    """向き a から b へ回り、さらに u 倍まで進んだ向き"""
    w = log(between(np.asarray(a, float)[None], np.asarray(b, float)[None]))[0]
    return exp(w*u)@unit(np.asarray(a, float))


class Fighter:
    def __init__(s, rig, scale, name, q, fps, more=None):
        s.fps = fps
        s.more = more or {}             # {何回目の攻め: 踏み込みを足す m}（解いた体で測った、届かない分）
        s.rig, s.k, s.name, s.q, s.w = rig, scale, name, q, q["武器"]
        sh = of(rig)
        s.leg = sh.leg*scale
        H = lambda n: rig.H[rig.i[n]]
        s.arm = float(np.linalg.norm(H("Forearm.R")-H("UpperArm.R"))+np.linalg.norm(H("Hand.R")-H("Forearm.R")))*scale
        s.slow = float(np.clip((s.arm/ARM)**1.15, .9, 1.35))       # 書いていない秒の倍率。剣も腕に合わせて重くなる分を少し足す
        s.plant = PLANT*s.slow
        s.size = weapon.size(rig)*scale
        s.shoulder = float(H("UpperArm.R")[2])*scale
        s.g = GUARD[s.w]
        s.yaw = q["向き"]
        s.t = 0.
        s.root = np.asarray(q["位置m"], float)
        s.a = .5
        s.at, s.steps, s.since = {}, {"L": [], "R": []}, {"L": -9., "R": -9.}
        s.front = s.g["前"]
        for sd, p in s.stance(s.root, s.g["間"]).items():
            s.at[sd] = p
        s.start = {sd: p.copy() for sd, p in s.at.items()}
        s.keys = {n: [] for n in ("向き", "腰", "胸", "頭", "沈み", "静けさ", "重心")}
        s.pitch, s.out = {"L": [(0, 0.)], "R": [(0, 0.)]}, {"L": [], "R": []}
        s.way = {"剣": []} if s.w == "剣" else {"L": [], "R": []}
        s.lock, s.hits, s.free, s.log = {n: [] for n in s.way}, [], [], []
        s.loose, s.wants, s.began = False, [], {}                   # 間合いを探すとき（spacing.py）だけ使う
        s.rest(0., first=True)
        s.trail(0.)

    # 足
    def stance(s, root, gap):
        d, l = level(s.yaw)
        o = {}
        for sd, sg in (("L", 1), ("R", -1)):
            o[sd] = np.asarray(root)+d*(gap*s.leg/2*(1 if sd == s.front else -1))+l*sg*s.g["幅"]*s.leg/2*1.15
        return o

    @property
    def back(s): return "L" if s.front == "R" else "R"

    @property
    def gap(s):
        return float((s.at[s.front]-s.at[s.back])@level(s.yaw)[0])

    def mix(s, a, at=None):
        """後ろの足から前の足へ a の割合の所"""
        q = at or s.at
        return q[s.back]+(q[s.front]-q[s.back])*a

    def step(s, sd, lift, land, ball, high=.05, **more):
        if lift < s.since[sd]-1e-6:
            bad(s.name, f"{lift:.2f}秒 足の運びが重なります。前の動きの秒数を増やしてください")
        s.steps[sd].append(dict(lift=lift, land=land, ball=np.asarray(ball, float), high=high, since=max(s.since[sd], 0.), **more))
        s.at[sd], s.since[sd] = np.asarray(ball, float), land

    def heel(s, sd, rows):
        s.pitch[sd] += rows

    def trail(s, t, front=5., back=34.):
        """前の足はほぼ正面、後ろの足は外へ開く"""
        sg = {"L": 1, "R": -1}
        s.out[s.front].append((t, s.yaw+sg[s.front]*front))
        s.out[s.back].append((t, s.yaw+sg[s.back]*back))

    def where(s, t):
        """時刻 t の、両足の真ん中"""
        o = []
        for sd in "LR":
            p = s.start[sd]
            for q in s.steps[sd]:
                if t >= q["land"]:
                    p = q["ball"]
                elif t > q["lift"]:
                    p = p+(q["ball"]-p)*float(ss5(q["lift"], q["land"], t))
            o.append(p)
        return (o[0]+o[1])/2

    def yaw_at(s, t):
        return float(np.interp(t, *zip(*sorted(s.keys["向き"], key=lambda q: q[0]))))

    # 鍵
    def key(s, t, **v):
        for n, x in v.items():
            s.keys[n].append((t, x))

    def rest(s, t, first=False, slow=False, hands=True):
        """構えの姿勢に着く"""
        g = s.g
        s.key(t, 向き=s.yaw, 腰=g["腰"], 胸=g["胸"], 頭=(0, 0, 2), 沈み=g["沈み"], 静けさ=1., 重心=s.mix(.5))
        if hands:
            s.guard(t, "soft" if slow else "stop")

    def guard(s, t, pace="stop"):
        if s.w == "剣":
            s.put("剣", t, np.array(s.g["柄"])*s.arm, s.g["刃"], pace)
        else:
            for sd, sg in (("L", 1), ("R", -1)):
                s.put(sd, t, np.array(FISTS["構え"][sd])*s.arm, unit(np.array([.86, -.16*sg, .48])), pace, side=unit(np.array([-.40, -.35*sg, .85])))

    def put(s, n, t, at, dir, pace="stop", side=None, **more):
        dir = unit(np.asarray(dir, float))
        if side is None:
            side = np.array([dir[2], 0, -dir[0]]) if abs(dir[1]) < .95 else np.array([1., 0, 0])
        s.way[n].append(dict(t=t, at=np.asarray(at, float), dir=dir, side=np.asarray(side, float), pace=pace, point=n == "剣", **more))

    def last(s, n):
        return max(s.way[n], key=lambda q: q["t"])

    def still(s, a, b):
        """a〜b は、いまの姿勢のまま待つ"""
        if b-a < 1e-3:
            return
        for n in s.keys:
            s.keys[n].append((b, s.keys[n][-1][1]))
        for n in s.way:
            q = s.last(n)
            s.way[n].append(dict(q, t=b, pace="stop"))

    # 技
    def ready(s, q, t0):
        """構える"""
        t = t0+q["秒"]
        gap = s.g["間"]*s.leg
        if s.since["L"] > 0 or s.since["R"] > 0:        # 前の技から構えへ戻る。先に重心を前の足へ乗せてから、後ろの足を寄せる
            ease = .34*min(q["秒"], .85)
            s.key(t0+ease, 重心=s.mix(.74), 沈み=.7*s.keys["沈み"][-1][1]+.3*s.g["沈み"])
            s.gather(t0+ease+.01, min(.34, .46*q["秒"]))
        s.trail(min(t, t0+.45))
        if "沈み" in q:
            s.key(min(t, t0+.6), 沈み=q["沈み"])
        s.rest(min(t, t0+min(.80, q["秒"])), slow=True)
        if t > s.keys["胸"][-1][0]+.01:
            s.still(s.keys["胸"][-1][0], t)
        return t

    def gather(s, t, sec, keep="front"):
        """広がった足を構えの幅へ戻す。後ろの足を寄せる（keep="back" は前の足を引く）"""
        gap = s.g["間"]*s.leg
        if abs(s.gap-gap) < .07 and abs((s.at[s.front]-s.at[s.back])@level(s.yaw)[1]) < .30*s.leg:
            return t
        d, l = level(s.yaw)
        sg = 1 if s.back == "L" else -1
        wide = s.g["幅"]*s.leg*1.15
        if keep == "front":
            s.step(s.back, max(t, s.since[s.back]+.02), max(t, s.since[s.back]+.02)+sec, s.at[s.front]-d*gap+l*sg*wide, .035, off=26., touch=6.)
        else:
            s.step(s.front, max(t, s.since[s.front]+.02), max(t, s.since[s.front]+.02)+sec, s.at[s.back]+d*gap-l*sg*wide, .04, off=20., touch=8.)
        return t+sec

    def close(s, q, t0):
        """寄る。前の足から出て、後ろの足がすぐ付いてくる"""
        d, _ = level(s.yaw)
        n = q["歩数"]
        one = q["秒"]/n
        t = t0
        go = q["歩幅m"]
        order = (s.front, s.back) if go > 0 else (s.back, s.front)
        for i in range(n):
            a, b = order
            s.step(a, t, t+.52*one, s.at[a]+d*go, .035+.04*abs(go), off=16., touch=-6. if go > 0 else 8.)
            s.key(t+.42*one, 重心=s.mix(.5), 沈み=s.g["沈み"]+.012, 静けさ=0.)
            s.step(b, t+.55*one, t+.98*one, s.at[b]+d*go, .03+.03*abs(go), off=17., touch=6.)
            t += one
            s.key(t, 重心=s.mix(.5), 沈み=s.g["沈み"], 静けさ=.4)
        s.trail(t)
        for n in ("向き", "腰", "胸", "頭"):
            s.keys[n].append((t, s.keys[n][-1][1]))
        s.guard(t)
        return t

    def times(s, q, t0):
        """攻めの時刻。「当たる秒」があれば予備と溜めで合わせる"""
        e = q["誇張"]
        pre, coil, go, off = q["予備秒"]*(1+.55*(e["予備"]-1)), q["溜め秒"]*(1+.8*(e["予備"]-1)), q["振り秒"], q["抜き秒"]
        # 腕の長い体が同じ秒で振ると、体重あたりの力が大きさの2乗で増える。秒を書いていないときは、大きさに比例して延ばす
        big = s.slow
        go, off = (v*big if k in q["体に合わせる"] else v for v, k in ((go, "振り秒"), (off, "抜き秒")))
        if "当たる秒" in q:
            free = q["当たる秒"]-t0-go
            if free < .22:
                bad(s.name, f"{q['当たる秒']:.2f}秒 に当てるには、予備が {free:.2f}秒 しか取れません（0.22秒以上）。前の動きを短くするか、当たる秒を遅くしてください")
            late = max(0., free-pre-coil)
            k = min(1., free/(pre+coil))
            pre, coil = pre*k, coil*k
            if late > .02:
                s.still(t0, t0+late)
                t0 += late
        # 当たる時刻を、画面のコマに合わせる
        th = t0+pre+coil+go
        shift = np.ceil(th*s.fps-1e-6)/s.fps-th
        a = t0+pre+shift
        return t0, a, a+coil, a+coil+go, a+coil+go+off

    def lunge(s, need, t0, tp, th, e, where):
        """重心が need（いまの後ろ足からの前後 m）へ来るように、前の足を踏み込む。遠ければ、予備の間に後ろの足を寄せて間合いを稼ぐ（継ぎ足）"""
        a = .60
        gap = need/a
        s.wants.append(dict(t=th, 広さ=gap/s.leg, 要る=need))
        near = 0.
        want = .78*s.leg
        lift = max(t0+.04, s.since[s.back]+.02)
        until = min(tp, th-s.plant-.36-.02)            # 前の足が離れる前に着く。両足が同時に浮かないようにする
        if gap > want and s.gap > .24*s.leg and until-lift > .16:
            # 後ろの足を x 進めると、足の間は (need-x)/a になる
            x = float(np.clip(need-a*want, 0, s.gap-.20*s.leg))
            if x > .04:
                s.step(s.back, lift, lift+min(.30, until-lift), s.at[s.back]+level(s.yaw)[0]*x, .035, off=24., touch=8.)
                gap, near = (need-x)/a, x
        s.wants[-1]["足"] = gap/s.leg
        if s.loose:                             # 届かなくても止めず、端の広さで続ける
            gap = float(np.clip(gap, NEAR*s.leg, FAR*s.leg))
        if gap > FAR*s.leg and s.more:          # 解いた体での足りない分は、いちばん広い踏み込みまで
            gap = FAR*s.leg
        if gap > FAR*s.leg:
            bad(where, f"相手まで {(gap-FAR*s.leg)*a:.2f} m 遠く、踏み込みで届きません。前に「寄る」を足すか、近くに立たせてください")
        if s.more:                              # 近すぎる分は、腕で合わせる
            gap = max(gap, NEAR*s.leg)
        if gap < NEAR*s.leg:
            bad(where, f"相手に {(NEAR*s.leg-gap)*a:.2f} m 近すぎます。離れて立たせるか、下がってから攻めてください")
        s.wants[-1]["効く"] = gap*a+near         # 足の広さの限りの中で、実際に運べた量
        d, l = level(s.yaw)
        sg = 1 if s.front == "L" else -1
        far = gap-s.gap
        dur = float(np.clip(.22+.22*abs(far), .22, .36))
        dur = min(dur, th-s.plant-max(s.since.values())-.015) if max(s.since.values()) > 0 else dur
        if dur < .12:
            bad(where, "前の動きの足が着くのと同時に踏み込むことになります。予備秒を増やすか、前の動きを短くしてください")
        ball = s.at[s.back]+d*gap+l*sg*s.g["幅"]*s.leg*1.15
        s.step(s.front, max(th-s.plant-dur, s.since[s.front]+.02), th-s.plant, ball, (.045+.07*abs(far))*e["踏み込み"], off=24., touch=-9. if far > .1 else 4., early=1.)
        return a

    def slash(s, q, t0, target, rival, where):
        """剣の一振り。target: 通る所 m"""
        c, e, tr = CUTS[q["型"]], q["誇張"], q["軌跡"]
        thrust = q["型"] == "突き"
        t0, tp, tc, th, te = s.times(q, t0)
        if s.gap > .60*s.leg:
            s.gather(t0+.03, min(.26, .8*(tp-t0)))
        base, get = np.array(s.g["柄"])*s.arm, lambda k, i, d: np.asarray(tr.get(k, {}).get(("柄", "刃")[i], d), float)
        cut = unit(np.asarray(tr.get("当たりの刃", c["当たり"]), float))
        up, ub = get("始まり", 0, c["始まり"][0])*s.arm, unit(get("始まり", 1, c["始まり"][1]))
        en, eb = get("終わり", 0, c["終わり"][0])*s.arm, unit(get("終わり", 1, c["終わり"][1]))
        up = base+(up-base)*(1+.35*(e["予備"]-1))
        ub = ub if thrust else beyond(cut, ub, 1+.20*(e["予備"]-1))
        eb = eb if thrust else beyond(cut, eb, 1+.25*(e["残り"]-1))
        if not thrust and eb[1] > .7:      # 横方向へ振り切り過ぎると右手甲が左手首側へ折れて腕当てに当たるため、先をやや前へ戻す
            eb = unit(np.array([eb[0]+.30, eb[1]*.72, eb[2]+.10]))
            en = en+np.array([.08, .02, .03])*s.arm
        frac = float(tr.get("刃の割合", .97 if thrust else .80 if q["結果"] == "受けられる" else .62))          # 受けられるときは切先の側。相手の顔まで刃が届かない
        far = (weapon.BLADE[0]+frac*(weapon.BLADE[1]-weapon.BLADE[0]))*s.size
        h = np.array(HILT[q["型"]])*s.arm
        # 打つ瞬間の胸の位置から、踏み込みの長さを決める
        reach_ = h+cut*far
        d, l = level(s.yaw)
        v = np.asarray(target[:2])-s.at[s.back]
        # 刃の当たる所が体の正面からずれる分だけ、体の向きを逆へ回しておく
        see = target[:2]-s.mix(.5)
        if np.linalg.norm(see) > .3:
            s.yaw = near(float(np.degrees(np.arctan2(see[1], see[0])-np.arcsin(np.clip(reach_[1]/np.linalg.norm(see), -.5, .5)))), s.yaw)
        d, l = level(s.yaw)
        side = float((np.asarray(target[:2])-s.mix(.5))@l)
        lean = CHEST+.24*np.sin(np.radians(c["倒す"][1]))
        need = float(v@d)-reach_[0]-lean+s.more.get(len(s.hits), 0.)
        a = s.lunge(need, t0, tp, th, e, where)
        tw, lo, ro = c["胸"], c["倒す"], c["横"]
        k0, k1, k2 = e["捻り"]*(1+.4*(e["予備"]-1)), e["捻り"], e["捻り"]*(1+.5*(e["残り"]-1))
        chest = [(tw[0]*k0, ro[0]*k0, lo[0]*(1+.8*(e["予備"]-1))), (tw[1]*k1, ro[1]*k1, lo[1]), (tw[2]*k2, ro[2]*k2, lo[2]*(1+.4*(e["残り"]-1)))]
        hip = [(.46*chest[0][0], 0, .4*lo[0]), (.80*chest[1][0]+5*np.sign(tw[2]-tw[0]), 0, .45*lo[1]), (.62*chest[2][0], 0, .45*lo[2])]
        low = q["決め"].get("沈み", s.g["沈み"]+.095*e["踏み込み"])
        if "胸" in q["決め"]:
            chest[2] = tuple(q["決め"]["胸"])
        look = q["決め"].get("頭", (0, 0, 3))
        blocked = q["結果"] == "受けられる"
        # 予備：重心を後ろへ引き、溜めで少しだけ深くする
        back = .40-.10*(e["踏み込み"]-1)-.06*(e["予備"]-1)
        s.key(t0, 静けさ=s.keys["静けさ"][-1][1])
        s.hold_keys(t0)
        s.key(tp, 向き=s.yaw, 腰=hip[0], 胸=chest[0], 頭=(0, 0, 0), 沈み=s.g["沈み"]+.022*e["踏み込み"], 静けさ=0.)
        s.drive(t0, tp, th, back, a, where)
        s.key(tc, 胸=tuple(np.array(chest[0])*1.06), 沈み=s.g["沈み"]+.034*e["踏み込み"])
        s.key(tc-.03, 腰=hip[0])
        s.put("剣", t0, *s.now("剣"))
        s.put("剣", tp, up, ub, "stop")
        s.put("剣", tc, up+(up-base)*.05, ub if thrust else beyond(cut, ub, 1.03), "soft")
        # 振り：腰、胸、腕の順に着く
        s.key(th-.045, 腰=hip[1])
        s.key(th-.008, 胸=chest[1], 頭=(0, 0, 4), 沈み=low*.86, 重心=s.mix(a))
        s.put("剣", th, h, cut, "go", power=2.6 if not thrust else 2.2)
        s.hits.append(dict(t=th, 指定="通る所m" in q["軌跡"], 道="剣", 刃m=far, 所=np.asarray(target, float), 結果=q["結果"], 相手=q["相手"], 型=q["型"], 刃=turned(cut, s.yaw), 予備=[t0, tc], 終わり=te))
        hold_ = max(q["決め"]["秒"], .02)
        if blocked:
            td = th+max(hold_, .26)
            s.key(th+.10, 腰=hip[1], 胸=tuple(np.array(chest[1])+[2, 0, 4]), 沈み=low, 重心=s.mix(a+.05))
            s.key(td, 向き=s.yaw, 腰=hip[1], 胸=tuple(np.array(chest[1])+[3, 0, 5]), 頭=(0, 0, 5), 沈み=low+.006, 静けさ=.2, 重心=s.mix(a+.05))
            s.put("剣", td, h+np.array([.02, 0, -.05])*s.arm, cut, "soft")
        else:
            td = te+hold_
            s.key(te-.02, 腰=hip[2])
            s.key(te+.02, 胸=tuple(np.array(chest[2])*[1.05, 1.05, 1.06]), 頭=look, 沈み=low+.012, 重心=s.mix(a+.06))
            s.key(te+.16, 胸=chest[2], 沈み=low)
            s.key(td, 向き=s.yaw, 腰=hip[2], 胸=tuple(np.array(chest[2])*[1.03, 1, 1.02]), 頭=look, 沈み=low+.004, 静けさ=.35, 重心=s.mix(a+.05))
            s.put("剣", te, en*[1.02, 1.03, 1.03], beyond(cut, eb, 1.03) if not thrust else eb, "land")
            s.put("剣", te+.15, en, eb, "soft")
            s.put("剣", td, en*[.99, 1, 1.01], eb, "even")
        s.heel(s.back, [(tc-.02, 0.), (th-.02, 24.*e["踏み込み"]), (td, 20.)])
        s.out[s.back] += [(tc-.08, s.out[s.back][-1][1]), (th, s.yaw+(1 if s.back == "L" else -1)*24.)]
        s.out[s.front] += [(tc, s.out[s.front][-1][1]), (max(th-s.plant-.02, tc+.02), s.yaw)]      # 着く前に向きを決める
        if q.get("演出"):
            s.free.append((tc-.10, te+.12, q["演出"]))
        s.log.append(dict(する=q["する"], 型=q["型"], 結果=q["結果"], 予備=t0, 溜め=tp, 振り=tc, 当たる=th, 抜き=te, 決め=[te if not blocked else th, td], 止め=q["静止"]))
        return td

    def drive(s, t0, tp, th, back, a, where, wait=.10):
        """重心の出し方。いったん後ろの足へ引き、後ろの足で蹴って、一定の加速で前へ出る。剣や手より先に動き出す"""
        d, p1 = level(s.yaw)[0], s.mix(a)
        # 遠くへ運ぶときほど、早く動き出す
        p0, far = s.before(th-.50, back), .05
        # 足が入れ替わる途中も、下の到達距離と同じ最小の支えを使う。
        lead = max(float((p0-s.before(th-.50, 0.))@d)+far, .01)
        long = np.arccosh(1+max(float((p1-p0)@d)-.04, 0)/lead)/SWAY
        go = max(t0+wait, min(tp-.12, th-.50, th-long-.03))
        p0 = s.before(go, back)
        # 重心は、後ろの足で支えられる分しか前へ加速できない。その秒数で運べる距離と比べる
        rear = s.before(go, 0.)
        lead = max(float((p0-rear)@d)+far, .01)
        can = lead*(np.cosh(SWAY*(th-go))-1)+.04
        want = float((p1-p0)@d)
        if want > can+.03 and not s.more:
            sec = np.arccosh(1+max(want-.04, 0)/lead)/SWAY
            bad(where, f"体を {want:.2f} m 前へ運ぶには {sec:.2f}秒 要りますが、{th-go:.2f}秒 しかありません。予備秒を {sec-(th-go):.2f}秒 増やすか、先に {want-can:.2f} m「寄る」を足してください")
        s.keys["重心"].append((go, p0))
        for u in (.35, .6, .82, 1.):
            s.keys["重心"].append((go+(th-go)*u, p0+(p1-p0)*(u*u*(1.55-.55*u))))

    def before(s, t, a):
        """時刻 t の足の置き場で、後ろから a の割合の所。踏み込む前の足を使う"""
        at = {}
        for sd in "LR":
            p = s.start[sd]
            for q in s.steps[sd]:
                if t >= q["lift"]+.5*(q["land"]-q["lift"]):
                    p = q["ball"]
            at[sd] = p
        return s.mix(a, at)

    def hold_keys(s, t):
        """t まで、前の姿勢が続いていることを書く"""
        for n in ("向き", "腰", "胸", "頭", "沈み", "重心"):
            if s.keys[n][-1][0] < t-1e-6:
                s.keys[n].append((t, s.keys[n][-1][1]))

    def now(s, n):
        q = s.last(n)
        return q["at"], q["dir"]

    def punch(s, q, t0, target, where):
        c, e, tr = PUNCH[f"{q['型']}.{q['手']}"], q["誇張"], q["軌跡"]
        sd, other = ("L", "R") if q["手"] == "左" else ("R", "L")
        sg = 1 if sd == "L" else -1
        t0, tp, tc, th, te = s.times(q, t0)
        if s.gap > .66*s.leg:
            s.gather(t0+.02, min(.24, .8*(tp-t0)))
        v = np.asarray(target[:2])-s.mix(.5)
        s.yaw = near(float(np.degrees(np.arctan2(v[1], v[0]))), s.yaw)
        d, l = level(s.yaw)
        hook = q["型"] == "鉤"
        up_ = float(np.clip((target[2]-s.shoulder+(s.g["沈み"]+(.055 if sd == s.front else .085)*e["踏み込み"])*s.leg+.03)/s.arm, -.75, .75))      # 当たる所の高さ
        long = .90 if hook else 1.20 if sd == s.front else 1.26       # 当たる瞬間に、ひじがほぼ伸びる長さ
        h = np.array([np.sqrt(long**2-up_**2), .02*sg, up_])*s.arm
        lean = CHEST+.24*np.sin(np.radians(c["倒す"][1]))
        need = float((np.asarray(target[:2])-s.at[s.back])@d)-h[0]-lean+s.more.get(len(s.hits), 0.)
        a = s.lunge(need, t0, tp, th, e, where)
        tw, lo = np.array(c["胸"])*[e["捻り"]*(1+.4*(e["予備"]-1)), e["捻り"], e["捻り"]*(1+.4*(e["残り"]-1))], c["倒す"]
        s.hold_keys(t0)
        s.key(tp, 向き=s.yaw, 胸=(tw[0], 0, lo[0]+s.g["胸"][2]*.6), 腰=(.55*tw[0], 0, 2), 頭=(0, 0, 3), 沈み=s.g["沈み"]+.02*e["踏み込み"], 静けさ=0.)
        s.drive(t0, tp, th, .50 if sd == s.front else .42, a+.04, where, .03)       # 前の手の突きは、引かずに出す
        s.key(tc, 胸=(tw[0]*1.05, 0, lo[0]+s.g["胸"][2]*.6), 沈み=s.g["沈み"]+.028*e["踏み込み"])
        s.key(th-.05, 腰=(.86*tw[1], 0, 4))
        low = q["決め"].get("沈み", s.g["沈み"]+(.055 if sd == s.front else .085)*e["踏み込み"])
        s.key(th-.008, 胸=(tw[1], 0, lo[1]), 頭=(0, 0, 4), 沈み=low, 重心=s.mix(a+.04))
        for x in (sd, other):
            s.way[x].append(dict(s.last(x), t=t0, pace="stop"))
        up = np.array(FISTS["引き"][sd])*s.arm
        base = np.array(FISTS["構え"][sd])*s.arm
        up = base+(up-base)*(1+.4*(e["予備"]-1))
        if hook:
            up = up+np.array([-.05, .24*sg, .10])*s.arm
        thumb0, thumb = unit(np.array([-.2, -.35*sg, .9])), np.array([0, -1.*sg, .15])
        s.put(sd, tp, up, [.8, -.15*sg, .5], "stop", side=thumb0)
        s.put(sd, tc, up*[1.02, 1.02, 1], [.85, -.15*sg, .45], "soft", side=thumb0)
        way = np.array([.45, -.88*sg, .05]) if hook else unit(np.array([.99, -.06*sg, .45*up_]))
        s.put(sd, th, h, way, "go", side=thumb if not hook else np.array([-.6, -.3*sg, .74]), power=2.1, round=hook)
        keep = np.array(FISTS["構え"][other])*s.arm*[.78, 1.32, 1.12]
        so = -sg
        s.put(other, tp, np.array(FISTS["構え"][other])*s.arm, [.72, -.22*so, .62], "stop", side=[-.45, -.35*so, .82])
        s.put(other, th, keep, [.60, -.30*so, .74], "stop", side=[-.5, -.35*so, .8])
        s.hits.append(dict(t=th, 指定="通る所m" in q["軌跡"], 道=sd, 所=np.asarray(target, float), 結果=q["結果"], 相手=q["相手"], 型=q["型"], 刃=turned(way, s.yaw), 予備=[t0, tc], 終わり=te))
        td = te+max(q["決め"]["秒"], .02)
        chest = q["決め"].get("胸", (tw[2], 0, lo[2]))
        touch = .05
        s.key(th+touch, 胸=chest, 腰=(.8*tw[2], 0, 5))
        # 打ったこぶしは、少し伸び切ってから、軽く戻った所で止まる
        out = h+np.array([.05, 0, 0])*s.arm
        s.put(sd, th+touch, out, way, "land", side=thumb if not hook else np.array([-.6, -.3*sg, .74]))
        s.put(sd, te, h*[.90, 1, 1], way, "stop", side=thumb if not hook else np.array([-.6, -.3*sg, .74]))
        s.put(sd, td, h*[.88, 1, .98], way, "even", side=thumb if not hook else np.array([-.6, -.3*sg, .74]))
        s.put(other, td, keep, [.60, -.30*so, .74], "even", side=[-.5, -.35*so, .8])
        s.key(td, 向き=s.yaw, 腰=(.75*tw[2], 0, 5), 胸=tuple(np.array(chest)*[.97, 1, 1]), 頭=q["決め"].get("頭", (0, 0, 3)), 沈み=low, 静けさ=.3, 重心=s.mix(a+.04))
        s.heel(s.back, [(tp-.02, 0.), (th, 20.*e["踏み込み"]), (td, 17.)])
        s.out[s.back] += [(tp-.08, s.out[s.back][-1][1]), (te, s.yaw+(1 if s.back == "L" else -1)*24.)]
        s.out[s.front] += [(tc, s.out[s.front][-1][1]), (th, s.yaw)]
        if q.get("演出"):
            s.free.append((tc-.10, te+.12, q["演出"]))
        s.log.append(dict(する="殴る", 型=q["型"]+"."+q["手"], 結果=q["結果"], 予備=t0, 溜め=tp, 振り=tc, 当たる=th, 抜き=te, 決め=[te, td], 止め=q["静止"]))
        return td

    # 受け手
    def block(s, q, hit, other):
        """剣で受ける。相手の刃と直角に近い向きに、刃を渡す"""
        th = hit["t"]
        rise = min(.34, th-s.t-.01)
        if rise < .18:
            bad(s.name, f"{th:.2f}秒 の攻めを受けるには、構える時間が {rise:.2f}秒 しかありません（0.18秒以上）")
        s.still(s.t, th-rise)
        s.yaw = near(float(np.degrees(np.arctan2(*(other.where(th)-s.where(th))[::-1]))), s.yaw)
        a = np.radians(-s.yaw)
        b = turned(hit["刃"], -s.yaw)
        v = turned(hit["速さ"], -s.yaw)
        r = np.cross(v, b)
        r = unit(r*(1 if r@np.array([0, 1., .35]) > 0 else -1))
        r = unit(r+np.array([.12, 0, .62]))         # 切先を上げて、柄を肩の前に置く
        n = np.cross(b, r)
        n = unit(n*(1 if n@v > 0 else -1))
        apart = (2*weapon.HALF*s.size+.004)
        on = (weapon.BLADE[0]+.12*(weapon.BLADE[1]-weapon.BLADE[0]))*s.size
        # 受けた後、2本の刃は一緒に押し込まれ、少し押し返して止まる
        push = unit(turned(hit["速さ"], 0)*[1, 1, .55]+np.r_[level(other.yaw)[0], 0]*.5)*q["押される"]
        end = hit["合わせ終わり"]
        ts = np.linspace(th, end, max(8, int((end-th)*96)))
        u = np.clip((ts-th)/.09, 0, 1)
        amount = np.sin(np.pi/2*u)*(1-.22*ss(.09, .30, ts-th))
        X0 = np.asarray(hit["所"], float)
        path = X0+push*amount[:, None]
        nw, rw = turned(n, s.yaw), turned(r, s.yaw)
        mine = path+nw*apart-rw*on
        his = path-hit["刃"]*hit["刃m"]
        S = lambda dir: np.stack([frame(dir, np.cross(dir, [0, 0, 1.])+1e-3)]*len(ts))
        # 触れる少し前に受けの形で待ち、触れてから押される
        s.lock["剣"].append(dict([("from", th-.03), ("in", .15), ("to", end), ("t", np.r_[th-.05, ts]), ("at", np.r_[mine[:1], mine]), ("R", np.r_[S(rw)[:1], S(rw)]), ("out", .20)]))
        other.lock["剣"].append(dict([("from", th), ("to", end), ("t", ts), ("at", his), ("R", S(hit["刃"])), ("out", .20)]))
        C = np.r_[s.mix(.5)+level(s.yaw)[0]*.04, s.shoulder-s.g["沈み"]*s.leg]
        rel = turned(mine[0]-C, -s.yaw)
        g = s.g
        s.hold_keys(th-rise)
        s.put("剣", th-rise, *s.now("剣"))
        s.put("剣", th-.05, rel, r, "stop")
        tilt = float(np.clip(rel[1]*95, -34, 20))       # 柄のある側へ胸を回して、左手を届かせる
        s.key(th-.05, 向き=s.yaw, 腰=(g["腰"][0]*.5, 0, 1), 胸=(-6+tilt, 0, -1), 頭=(0, 0, 1), 沈み=g["沈み"]+.05, 静けさ=0., 重心=s.mix(.40))
        s.key(th, 重心=s.mix(.38))
        s.key(th+.14, 胸=(-9+tilt, 0, -8), 頭=(2, 0, 9), 沈み=g["沈み"]+.085, 腰=(g["腰"][0]*.5-3, 0, -4), 重心=s.mix(.28))
        s.key(end, 向き=s.yaw, 胸=(-7+tilt, 0, -5), 頭=(0, 0, 3), 沈み=g["沈み"]+.07, 腰=(g["腰"][0]*.5-2, 0, -2), 静けさ=.1, 重心=s.mix(.10))
        s.put("剣", end, rel+turned(push*.78+n*.06, -s.yaw)+np.array([.10, 0., .04])*s.arm, r, "even")
        hit["受けの刃"], hit["受けの所"] = rw, mine[0]+rw*on
        s.log.append(dict(する="受ける", 当たる=th, 決め=[th, end]))
        # 押された後に下がって、間合いを取り直す
        d, _ = level(s.yaw)
        t = end
        far = .30+1.2*q["押される"]
        s.put("剣", t+.26, rel+turned(push*.78+n*.08, -s.yaw)+np.array([.22, .12, .06])*s.arm, unit(r+np.array([.15, -.15, .25])), "soft")
        s.step(s.back, t, t+.26, s.at[s.back]-d*far, .045, off=18., touch=14.)
        s.key(t+.26, 重心=s.mix(.46), 沈み=g["沈み"]+.06, 胸=(-12, 0, 4))
        s.step(s.front, t+.30, t+.58, s.at[s.front]-d*far, .04, off=14., touch=4.)
        s.key(t+.46, 重心=s.mix(.36), 沈み=g["沈み"]+.03)
        done = max(t+.68, th+q["秒"])
        s.trail(done)
        s.rest(done)
        return done

    def dodge(s, q, hit, other):
        th = hit["t"] if hit else q.get("当たる秒", s.t+.4)
        lead = min(.50+.6*max(0, q.get("幅m", .45)-.24), th-s.t-.01)
        if lead < .14:
            bad(s.name, f"{th:.2f}秒 の攻めをよけるには、動き出しが {lead:.2f}秒 しかありません（0.14秒以上）")
        a = th-lead
        s.still(s.t, a)
        s.hold_keys(a)
        d, l = level(s.yaw)
        w, kind, g = q.get("幅m", .45), q["型"], s.g
        if kind == "沈む":
            s.key(th-.03, 沈み=.30, 胸=(g["胸"][0], 0, 30), 腰=(g["腰"][0], 0, 16), 頭=(0, 0, -6), 重心=s.mix(.46), 静けさ=0.)
            s.key(th+.12, 沈み=.31, 胸=(g["胸"][0], 0, 31), 腰=(g["腰"][0], 0, 17), 頭=(0, 0, -8), 重心=s.mix(.46))
            t = th+.14
        else:
            go = {"下がる": -d, "右へ": -l*.92-d*.25, "左へ": l*.92-d*.25}[kind]*w
            one, two = (s.back, s.front) if kind == "下がる" else (("R", "L") if kind == "右へ" else ("L", "R"))
            s.step(one, a, a+.56*lead, s.at[one]+go, .045, off=16., touch=12.)
            tilt = {"下がる": (0, 0, -11), "右へ": (0, 10, -4), "左へ": (0, -10, -4)}[kind]
            s.key(a, 静けさ=0.)
            s.step(two, a+.62*lead, a+1.22*lead, s.at[two]+go, .045, off=18., touch=8.)
            s.key(th, 重心=s.mix(.47 if kind == "下がる" else .5), 胸=(g["胸"][0]+tilt[0], tilt[1], tilt[2]), 腰=(g["腰"][0], .4*tilt[1], .3*tilt[2]), 頭=(0, -.4*tilt[1], 4), 沈み=g["沈み"]+.03)
            s.key(a+.5*lead, 沈み=g["沈み"]+.02+.07*max(0, w-.2))         # 広く動くほど、先に沈んで脚に余りを作る
            t = th+.10
            s.key(t, 重心=s.mix(.44 if kind == "下がる" else .5), 沈み=g["沈み"]+.04)
        s.guard(th)
        s.log.append(dict(する="よける", 型=kind, 当たる=th))
        done = max(t+.36, a+q["秒"])
        s.trail(done)
        s.rest(done)
        return done

    def stagger(s, q, hit, other):
        """打たれて、胸が先に押され、頭が遅れ、足が後ろへ出て支える"""
        th = hit["t"]
        if th < s.t+.02:
            bad(s.name, f"{th:.2f}秒 に打たれるまでに、前の動きが終わっていません")
        s.still(s.t, th)
        s.hold_keys(th)
        g = s.g
        d, l = level(s.yaw)
        v = turned(hit["速さ"], -s.yaw)
        side = float(np.clip(v[1], -1, 1))              # 左へ押されるなら正
        s.key(th, 静けさ=0.)
        back = q["歩幅m"]
        fold = hit["所"][2] < s.shoulder-g["沈み"]*s.leg-.12      # 腹を打たれたら、体が前へ折れて腰が引ける
        if fold:
            s.key(th+.16, 胸=(g["胸"][0]*.3+16*side, -4*side, 30), 腰=(g["腰"][0]*.6+6*side, 0, 16), 頭=(0, 0, -18), 沈み=g["沈み"]+.05, 重心=s.mix(.34)-d*.03)
            s.key(th+.36, 胸=(g["胸"][0]*.3+12*side, -3*side, 37), 頭=(6*side, 3*side, 14), 沈み=g["沈み"]+.08)
        else:
            s.key(th+.10, 胸=(g["胸"][0]*.3+34*side, -9*side, -25), 腰=(g["腰"][0]*.6+12*side, 0, -11), 頭=(-12*side, 0, 18), 沈み=g["沈み"]+.01, 重心=s.mix(.32)-d*.06)
            s.key(th+.27, 胸=(g["胸"][0]*.3+28*side, -5*side, -17), 頭=(14*side, 4*side, -12), 沈み=g["沈み"]+.04)
        t = th+.10
        order = (s.back, s.front)
        for i in range(q["歩数"]):
            sd = order[i % 2]
            wide = .05*(1 if sd == "L" else -1)
            s.step(sd, t, t+.20, s.at[sd]-d*back*(1.3 if i == 0 else 1.)+l*wide, .055, off=14., touch=13.)
            s.key(t+.22, 重心=s.mix(.42))
            t += .21
        s.key(t+.14, 胸=(g["胸"][0]*.6, 4*side, 30), 腰=(g["腰"][0]*.8, 0, 13), 頭=(0, 0, 4), 沈み=g["沈み"]+.13, 重心=s.mix(.50))
        s.key(t+.36, 胸=(g["胸"][0]*.8, 0, 25), 頭=(0, 0, -8), 沈み=g["沈み"]+.12, 重心=s.mix(.50))
        # 腕は体に引かれて開き、遅れて戻る
        for sd, sg in (("L", 1), ("R", -1)) if s.w != "剣" else ():
            s.way[sd].append(dict(s.last(sd), t=th, pace="stop"))
            if fold:            # 腕は前へ投げ出され、腹をかばう所へ落ちる
                s.put(sd, th+.15, np.array([1.02, .50*sg, -.22])*s.arm, [.93, .20*sg, -.10], "land", side=[-.2, -.3*sg, .9])
            else:
                s.put(sd, th+.17, np.array([.78, .66*sg, -.02])*s.arm, [.80, .34*sg, .48], "land", side=[-.5, -.2*sg, .8])
            s.put(sd, t+.16, np.array([.44, .40*sg, -.62])*s.arm, [.84, -.10*sg, -.10], "stop", side=[-.1, -.5*sg, .8])
            s.put(sd, t+.36, np.array([.46, .36*sg, -.52])*s.arm, [.84, -.10*sg, .05], "soft", side=[-.1, -.5*sg, .8])
        if s.w == "剣":
            s.put("剣", th, *s.now("剣"))
            s.put("剣", th+.18, np.array([.60, -.20, -.30])*s.arm, [.60, -.30, .74], "land")
            s.put("剣", t+.12, np.array([.56, -.10, -.55])*s.arm, [.86, .05, .30], "stop")
        s.log.append(dict(する="よろける", 当たる=th, 決め=[th, t]))
        done = max(t+.95, th+q["秒"])
        s.gather(t+.40, .32, "back")
        s.trail(done)
        s.rest(done, slow=True)
        return done

    def after(s, q, t0):
        """残心。構えを崩さず、相手を見たまま、足から先に寄せ、剣は最後に戻す"""
        t = t0+q["秒"]
        s.hold_keys(t0)
        slow = min(q["秒"], 1.25)
        s.key(t0+.27*slow, 重心=s.mix(.74), 沈み=.75*s.keys["沈み"][-1][1]+.25*s.g["沈み"])
        s.gather(t0+.28*slow, .36)
        s.key(t0+.62*slow, 腰=tuple(np.array(s.keys["腰"][-1][1])*.45), 沈み=s.g["沈み"]+.045, 重心=s.mix(.54), 静けさ=.5)
        n = s.keys["胸"][-1][1]
        s.key(t0+.55*slow, 胸=tuple(np.array(n)*[.5, .5, .55]), 頭=(0, 0, 3))
        for w in s.way:
            last = s.last(w)
            s.way[w].append(dict(last, t=t0+.16*slow, pace="even"))
            if w == "剣":
                g_at, g_dir = np.array(s.g["柄"])*s.arm, unit(np.array(s.g["刃"], float))
                mid = (np.asarray(last["at"], float)+g_at)*.5+np.array([.12, -.08, .08])*s.arm
                s.put("剣", t0+.38*slow, mid, unit(np.asarray(last["dir"], float)*np.array([.9, -.05, 1.])+g_dir), "soft")
        s.trail(t0+.8*slow)
        s.rest(t0+slow, slow=True)
        if t > t0+slow+.01:
            s.still(t0+slow, t)
        s.log.append(dict(する="残心", 決め=[t0, t]))
        return t

    def motion(s, seconds, stop, tag, rate):
        """時間割を、体の計算へ渡す辞書にする"""
        foot = {}
        for sd in "LR":
            foot[sd] = dict(start=s.start[sd], steps=s.steps[sd], yaw=s.out[sd], pitch=s.pitch[sd])
        return dict(type="battle", 秒=seconds, 細かさ=rate, 足=foot, 武器=s.w, 道=s.way, 合わせる=s.lock, 当たり=s.hits, 演出=s.free, 止め=stop, 位相=.0 if tag == 0 else .37,
                    向き=s.keys["向き"], 腰=s.keys["腰"], 胸=s.keys["胸"], 頭=s.keys["頭"], 沈み=s.keys["沈み"], 静けさ=s.keys["静けさ"], 重心=s.keys["重心"])


def arrange(rig, scale, d, fps, aims=None, more=None, loose=False):
    """2人の動きを、当たる時刻でつなぐ → {名前: Fighter}。aims: {(攻め手, 何回目の攻め): 通る所 m}（面で測り直した所）、
    more: {攻め手: {何回目の攻め: 踏み込みを足す m}}、loose: 届かなくても止めない（間合いを探すとき）"""
    P = {n: Fighter(rig, scale, n, q, fps, (more or {}).get(n)) for n, q in d["人物"].items()}
    for f in P.values():
        f.loose = loose
    todo = {n: list(enumerate(q["動き"], 1)) for n, q in d["人物"].items()}
    wait = {n: dict(受ける=[], よける=[], よろける=[]) for n in P}
    count = {n: 0 for n in P}
    need = {"受ける", "よける", "よろける"}
    has = lambda n, do: any(q["する"] == do for _, q in todo[n])
    while any(todo.values()):
        ready = [n for n in P if todo[n] and not (todo[n][0][1]["する"] in need and not wait[n][todo[n][0][1]["する"]]
                                                 and not (todo[n][0][1]["する"] == "よける" and "当たる秒" in todo[n][0][1]))]
        if not ready:
            n = next(n for n in P if todo[n])
            i, q = todo[n][0]
            bad(f"{n} の{i}番目の動き", f"「{q['する']}」に合わせる相手の攻めがありません")
        # 攻めは、相手が受けの番に来るまで待つ
        def order(n):
            q = todo[n][0][1]
            who = q.get("相手")
            late = who and todo[who] and todo[who][0][1]["する"] not in need and has(who, dict(受けられる="受ける", 当たる="よろける").get(q.get("結果"), "よける"))
            return bool(late), P[n].t
        n = min(ready, key=order)
        i, q = todo[n].pop(0)
        f, do = P[n], q["する"]
        where = f"{n} の{i}番目の動き"
        f.began[i-1] = f.t
        if do == "構える":
            f.t = f.ready(q, f.t)
        elif do == "寄る":
            f.t = f.close(q, f.t)
        elif do == "残心":
            f.t = f.after(q, f.t)
        elif do in ("斬る", "突く", "殴る"):
            rival = P.get(q["相手"])
            j = count[n]
            count[n] += 1
            T = q["軌跡"].get("通る所m") or (aims or {}).get((n, j))
            if T is None:
                back = next((a["型"] for _, a in todo[q["相手"]] if a["する"] == "よける"), None) == "下がる" if rival is not None else False
                T = guess(f, q, rival, where, back)
            f.t = f.punch(q, f.t, np.asarray(T, float), where) if do == "殴る" else f.slash(q, f.t, np.asarray(T, float), rival, where)
            hit = f.hits[-1]
            hit["順"] = (n, j)
            hit["合わせ終わり"] = f.t
            hit["速さ"] = speed(f, q)
            kind = dict(受けられる="受ける", 当たる="よろける").get(q["結果"], "よける")
            if rival is not None and has(q["相手"], kind):
                wait[q["相手"]][kind].append((hit, f))
        else:
            hit, other = wait[n][do].pop(0) if wait[n][do] else (None, None)
            f.t = dict(受ける=f.block, よける=f.dodge, よろける=f.stagger)[do](q, hit, other)
    end = max(f.t for f in P.values())
    for f in P.values():
        f.still(f.t, end+.3)
        f.t = end+.3
    return P


def speed(f, q):
    """当たる瞬間に、当てる所が動く向き（骨格軸の単位ベクトル）"""
    way = "剣" if q["する"] != "殴る" else ("L" if q["手"] == "左" else "R")
    K = sorted(f.way[way], key=lambda x: x["t"])
    th = f.hits[-1]["t"]
    i = next(i for i, x in enumerate(K) if abs(x["t"]-th) < 1e-9 and x["pace"] == "go")
    a, b = K[i-1], K[i]
    if way != "剣" or q["型"] == "突き":
        v = b["dir"]
    else:
        far = f.hits[-1]["刃m"]
        v = far*(b["dir"]-(beyond(a["dir"], b["dir"], .9)))+(b["at"]-a["at"])*.10
    return unit(turned(v, f.yaw))


def guess(f, q, rival, where, back=False):
    """back: 相手は下がってよける。通る所の初めの見込み。面との距離は、場面を組んだ後に測り直す"""
    kind = q["型"]
    low = f.shoulder-f.g["沈み"]*f.leg
    if rival is None:
        d, _ = level(f.yaw)
        # 腕と刃の届く長さに、踏み込みで進む分を足す。体の大きさが違っても、同じ広さの踏み込みになる
        if q["する"] == "殴る":
            far = 1.16*f.leg+.10
        else:
            blade = (weapon.BLADE[0]+(.97 if kind == "突き" else .62)*(weapon.BLADE[1]-weapon.BLADE[0]))*f.size
            far = HILT[kind][0]*f.arm+.94*blade+(.15 if kind == "突き" else .26)*f.leg
        return np.r_[f.mix(.5)+d*far, low+AIM_Z.get(kind, -.02)]
    at = rival.where(f.t)
    d = unit(np.r_[f.mix(.5)-at, 0])[:2]
    top = rival.shoulder-rival.g["沈み"]*rival.leg
    if q["結果"] == "受けられる":
        if kind not in CAN_BLOCK:
            bad(where, f"{kind} を剣で受ける組み合わせは、まだ作れません（"+"・".join(CAN_BLOCK)+"）")
        across = np.array([-d[1], d[0]])                # 受け手の左。柄が右肩の前に来るよう、当たる所を右へ寄せる
        return np.r_[at+d*.36-across*.05, top+AIM_Z[kind]+.02]
    if q["する"] == "殴る":
        # 牽制はのど元へ、踏み込んだ突きはみぞおちへ、鉤はあごへ。腰を落とした肩から顔を狙うと、腕が斜め上を向いて突きに見えない
        high = .18 if q["型"] == "鉤" else .03 if q["手"] == ("左" if f.front == "L" else "右") else -.20
        return np.r_[at+d*(.05 if q["結果"] == "当たる" else .03 if back else .11), top+high]        # 下がってよけられる突きは、相手がいた所まで届かせる
    return np.r_[at+d*.10, top+AIM_Z[kind]]
