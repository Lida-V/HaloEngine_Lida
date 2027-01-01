# Copyright (c) 2026 Lida
"""向かい合って2人で踊る。相手の足と姿勢は自動で作る。手をつなぐ区間は、2人が同じ1点で手を合わせる。

    "pair": {"distance": .54,                                2人の立つ位置の間 m（腰の間はこれより 0.1 m ほど広い）
             "hold": [{"from": 3, "to": 9, "hands": "both"}],   主役の手（L・R・both）を、3拍目に取って9拍目に離す
             "way": "circle",                                相手の動き方。mirror 鏡に映した向き（既定）、circle 主役と同じ足で、2人の真ん中を回る、
                                                             side 主役の左に並んで同じ向き・同じ足で踊る（distance の既定は 0.625）
             "height": .94,                                  相手の背丈。主役に対する比（0.85〜1.15、既定 1）
             "steps": {"9": "L back"},                       その拍だけ、相手の足を鏡から替える（離れる・近づく）
             "poses": {…}, "faces": {…}}                     相手だけの姿勢・表情（省けば主役の鏡）

hold には "grip": "clasp" も書ける。相手の指を手のひらで包んで握る。指は、相手に触れた節で止まる（grasp）。書かなければ、指を伸ばして重ねる（touch）。
並んで踊る（side）時は "grip": "arm" で、主役が曲げた左腕に、相手が右手を添える。hands は書かない。
つないだまま回るには、way を circle にして、足を "R around 45"・"L close" のように書く。
つないでいる間は、跳ぶ・1人で回る・床に手をつくは書けない。離して回り、また取るのは書ける。
相手は主役と同じ人物で、背丈だけを変えられる。別の人物とは踊れない。"""
from contextlib import contextmanager
from copy import deepcopy

import numpy as np

from ..core.coords import m_to_mm, skel_to_world
from ..move import gait
from ..move.shape import of
from ..move.tools import *
from . import beats, poses

NAME = "相手"
NEAR, FAR, GAP = .36, 1.3, .54  # 2人の立つ位置の間 m。最後が既定
TAKE, LEAVE = .45, .40          # 手を取りに行く・離して戻す秒
TILT = 28.                      # 手のひらを内へ傾ける角度
TOUCH_MM, SLIP_MM = 5., 1.      # つないだ指の面のずれと、1コマの滑りの上限【仮】
ARM_MM = 15.                    # 添えた手のひらと、前腕の面のずれの上限。ひじの位置は体の揺れで動くので、手のひら同士より広い【仮】
SLEEVE_MM = 25.                 # 腕に手を添える時の、腕と袖どうしの重なりの上限【仮】
HEM_MM = 35.                    # 並んで立つ時の、裾どうしの重なりの上限。25 mm からは注意として知らせる【仮】
DEEP_MM = 9.                    # つないだ手どうしの、肌の重なりの上限【仮】
FACE_DEG = 30.                  # つないでいる間の、胸の向かい合わせからのずれ。拍に乗る胸のひねりだけで20度ほど出る【仮】
WAYS, GRIPS, TALL = ("mirror", "circle", "side"), ("touch", "clasp", "arm"), (.85, 1.15)
BESIDE = .625                   # 並んで立つ時の間 m
# 腕に手を添える形。肩から見た主役の手首（前・外・下。腕の長さに対する比）、手首からひじへ寄った触れる所、前腕の半径（腕の長さに対する比）
ARM = dict(wrist=(.45, .22, -.49), at=.01, thick=.085)
# 握る手。[主役, 相手] ごとの、指先を内へ向ける角度、触れる所（指の付け根から第2関節までの割合）、そこの指の厚み（指の先の節2つ分に対する比）、指の節ごとの曲げ、親指を指の向きへ寄せる角度と、節ごとに相手の手の上へ起こす角度
CLASP = dict(turn=(38., 34.), at=(.18, .50), thick=(.32, .26), bend=((22., 46., 34.), (14., 26., 18.)), most=((40., 72., 48.), (24., 40., 28.)), thumb=((34., 75., 35., 5.), (34., -20., -20., -20.)), wide=-.02)
FLAT = 12., 10., 8.             # 手を合わせる前に、指を反らせておく角度
REST = 4., 4., 2.               # 重ねる手の指を、相手へ曲げてよい上限
AWAY = 30., 20., 10., 0., -10., -20., -35., -50., 45.      # 手が合うまで、親指を相手の手から離しておく角度。親指の長さで合う角度が変わるので、fit がその人物の面で選ぶ。はじめの値が既定
TOUCH_THUMB = (26., -20., -20., -20.)                       # 重ねる手の親指の目安
FINGERS = "Index", "Middle", "Ring", "Little"
CURL = .16                      # 手が合ってから、指を閉じる秒
LAND = .22                      # ぶつからないように離した手を、合わせるまでに戻す秒
HOLD_F, SOFT_F = .04, .06
OVER = 3.                       # 腕に添える手を、広い袖口の上から下ろす高さ（ほかのつなぎ方に対する比）
TALL_M = 1.58                   # 上の mm の上限を決めた人の身長。検査では、使う人物の身長に比例させる
RISE_MM = 30.                   # 面が入らないように、触れている手を離してよい上限。これより離れると、浮いて見える【仮】
REACH = .97                     # 腕の長さに対する、肩から手首までの上限
SWAP = dict(L="R", R="L", left="right", right="left", front="back", back="front")


def flip(name):
    return {"L": "R", "R": "L"}[name[-1]].join((name[:-1], "")) if name.endswith((".L", ".R")) else name


def step(x):
    """足の指示の鏡。向かい合うので、前後も入れ替わる"""
    if isinstance(x, list):
        return [step(v) for v in x]
    w, out = x.split(), []
    for i, k in enumerate(w):
        if i and w[i-1] in ("turn", "spin"):
            k = f"{-float(k):g}"
        out.append(SWAP.get(k, k))
    if "front" in w or "back" in w:                 # 歩幅の既定は前と後ろで違う。2人の間が変わらないよう、主役の歩幅をそのまま書く
        from . import steps
        q = steps.parse(x, "pair")
        if "size" not in q and q["kind"] in ("step", "jump"):
            out.append(str((steps.AIM if q["kind"] == "jump" else steps.SIZE)[q["to"]]))
    return " ".join(out)


def pose(p):
    """姿勢の鏡"""
    if isinstance(p, dict) and "pose" in p:
        return dict(p, pose=pose(p["pose"]))
    if isinstance(p, str):
        return flip(p)
    q = dict(p)
    if "L" in q or "R" in q:
        a, b = q.pop("L", None), q.pop("R", None)
        q.update({k: v for k, v in (("R", a), ("L", b)) if v is not None})
    for k in ("hips", "chest", "head"):
        if k in q:
            q[k] = [-q[k][0], -q[k][1], q[k][2]]
    if isinstance(q.get("hand"), (list, tuple)):
        q["hand"] = list(q["hand"])[::-1]
    if "like" in q:
        q["like"] = pose(q["like"])
    return q


def face(p):
    if isinstance(p, str):
        return {"wink_l": "wink_r", "wink_r": "wink_l"}.get(p, p)
    return dict(p, face=face(p["face"])) if "face" in p else p


def read(d, s):
    """書き間違いを止める → {"distance", "hold": [{"t", "off", "hands"}], "lead"}"""
    if d is None:
        return None
    if not isinstance(d, dict) or set(d)-{"distance", "hold", "steps", "poses", "faces", "lead", "way", "height", "open"}:
        raise ValueError("pair に書けるのは distance・hold・way・height・steps・poses・faces です")
    out = dict(distance=beats.number(gap(d), NEAR, FAR, "pair の distance"), lead=d.get("lead"), hold=[], way=d.get("way", "mirror"),
               height=beats.number(d.get("height", 1.), *TALL, "pair の height"), open=d.get("open", {}))
    if out["way"] not in WAYS:
        raise ValueError("pair の way は mirror・circle・side のどれかです")
    if out["way"] != "circle" and any(v.get("to") == "around" for v in s.ev):
        raise ValueError("2人で真ん中のまわりを回る around は、pair の way を circle にした時に使えます")
    rows = d.get("hold", [])
    if not isinstance(rows, list):
        raise ValueError("pair の hold は [{\"from\": 3, \"to\": 9, \"hands\": \"both\"}] のように書きます")
    n = len(s.t)
    for q in sorted(rows, key=lambda q: q.get("from", 0) if isinstance(q, dict) and isinstance(q.get("from", 0), (int, float)) else 0):
        if not isinstance(q, dict) or set(q)-{"from", "to", "hands", "grip"} or not {"from", "to"} <= set(q):
            raise ValueError("pair の hold に書けるのは from・to・hands・grip です")
        if q.get("grip", "touch") not in GRIPS:
            raise ValueError("pair の hold の grip は touch（重ねる）・clasp（握る）・arm（腕に手を添える）のどれかです")
        if (q.get("grip") == "arm") != (out["way"] == "side"):
            raise ValueError("grip の arm（腕に手を添える）は way が side の時だけ使え、side ではほかのつなぎ方は使えません")
        if out["way"] == "side" and "hands" in q and d.get("lead") is None:
            raise ValueError("side では、主役の左腕に相手が右手を添えます。hands は書かないでください")
        a, b = (beats.number(q[k], 1, n+.99, f"pair の hold の {k}") for k in ("from", "to"))
        hands = q.get("hands", "both" if out["way"] != "side" else "L")
        if hands not in ("L", "R", "both"):
            raise ValueError("pair の hold の hands は L・R・both です")
        t, off = s.at(a), s.at(b)
        if off-t < .3:
            raise ValueError(f"pair の hold　{a:g}〜{b:g} 拍は短すぎます。0.3 秒以上つないでください")
        for v in s.ev:                              # 踏み切り・回り始めから、着いて落ち着くまで
            if v["t"] > t-TAKE*.6 and v["t"]-.35 < off and (v["kind"] in ("jump", "spin") or v["turn"] and v.get("to") != "around"):
                raise ValueError(f"pair の hold　{a:g}〜{b:g} 拍の間に、{v['beat'] if 'beat' in v else '途中'} の跳ぶ・回る動きがあります。手を離してから回るか、way を circle にして around で一緒に回ってください")
        for v in s.floor:
            if v["t"]-v["lead"] < off+LEAVE and v["off"] > t-TAKE:
                raise ValueError(f"pair の hold　{a:g}〜{b:g} 拍の間に、床へ手をつく動きがあります")
        out["hold"].append(dict(beat=a, to=b, t=t, off=off, hands="LR" if hands == "both" else hands, grip=q.get("grip", "touch")))
    for sd in "LR":
        rows = [q for q in out["hold"] if sd in q["hands"]]
        turn = rows+([dict(rows[0], t=rows[0]["t"]+s.L)] if rows and s.loop else [])
        for x, y in zip(turn, turn[1:]):
            if y["t"]-x["off"] < TAKE+.1:
                raise ValueError(f"pair の hold　{x['beat']:g}〜{x['to']:g} 拍と次の区間の間が短すぎます。手を取り直すのに {TAKE+.1:.2f} 秒要ります")
    return out


def partner(m):
    """主役の踊り → 相手の踊り"""
    d = m["pair"]
    lead = {k: v for k, v in m.items() if k not in ("poses", "faces")}
    same = d.get("way") in ("circle", "side")               # 真ん中を中心に180度回した位置か、横に並んだ位置なので、足も姿勢も主役と同じ物になる
    flips = (lambda x: deepcopy(x),)*3 if same else (step, pose, face)
    q = dict(deepcopy({k: v for k, v in m.items() if k not in ("poses", "faces", "offsets", "pair")}), steps=[flips[0](x) for x in m["steps"]])
    for k, v in d.get("steps", {}).items():
        if not str(k).isdigit() or not 1 <= int(k) <= len(q["steps"]):
            raise ValueError(f"pair の steps の {k}：拍の番号は 1〜{len(q['steps'])} です")
        q["steps"][int(k)-1] = v
    if m.get("offsets"):
        q["offsets"] = deepcopy(m["offsets"])
    q["poses"] = deepcopy(d["poses"]) if "poses" in d else {k: flips[1](v) for k, v in (m.get("poses") or {}).items()}
    f = deepcopy(d["faces"]) if "faces" in d else {k: flips[2](v) for k, v in (m.get("faces") or {}).items()}
    if f:
        q["faces"] = f
    hold = [dict(x, hands={"L": "R", "R": "L"}.get(x.get("hands", "both" if d.get("way") != "side" else "L"), "both")) for x in d.get("hold", [])]
    q["pair"] = dict({k: d[k] for k in ("way", "height", "open") if k in d}, distance=gap(d), hold=hold, lead=dict(lead, pair={k: v for k, v in d.items() if k not in ("poses", "faces")}))
    return q


def _path(rig, lead, t, dt, scale):
    """足の運びから決まる、体の重心の道筋 (F,2) と、しゃがむ量"""
    from .build import Score, flight, footwork, heading, leaps, sink, spread
    sh = of(rig)
    s = Score(lead, sh, scale)
    sole = gait.Sole(sh.ankle, sh.heel, sh.ball, sh.toe_z)
    ev, turn, _, _, start, _ = spread(s, t[0], t[-1])
    turn = sorted(((q["t"], q["body"]-(q["turn"] if q["kind"] == "spin" else 0.)) for q in ev if not (q["kind"] == "jump" and q["foot"] == "R")), key=lambda x: x[0])
    J = leaps(sh, sole, ev, scale, lambda x: sink(s, np.array([x-2., x]))[-1])
    yaw = heading(t, dt, turn, ev, None)
    _, _, Pz, _ = footwork(t, dt, sh, sole, ev, start, yaw, None, J)
    n = np.full(len(t), G9)
    high = np.full(len(t), rig.H[rig.i["Pelvis"]][2]*scale)
    p = np.stack([gait.follow(Pz[:, j]*scale, n, high, G9, dt) for j in (0, 1)], 1)/scale
    return smooth(p, .10/dt), sink(s, t)


def bones(rig, sd):
    """手を、太さのある棒の並びとみなす [(骨, 端, 端, 太さ, 太さ)]（休止の座標）。太さは骨の長さに対する比で、5体型の面から測った"""
    H, T = (lambda n: rig.H[rig.i[n+"."+sd]]), (lambda n: rig.T[rig.i[n+"."+sd]])
    wrist = H("Hand")
    palm = np.linalg.norm(H("Middle1")-wrist)
    out = [("Hand", wrist+(H(f+"1")-wrist)*.25, H(f+"1")-(H(f+"1")-wrist)*.04, .225*palm, .195*palm) for f in FINGERS]
    for f in FINGERS+("Thumb",):
        n = sum(np.linalg.norm(T(f"{f}{j}")-H(f"{f}{j}")) for j in (1, 2, 3))
        fat = (.118, .095, .085) if f != "Thumb" else (.115, .082, .076)
        for j in (1, 2, 3):
            a, b = H(f"{f}{j}"), T(f"{f}{j}")
            if j == 3:
                b = b+unit(b-a)*.02*n                       # 爪の先
            out.append((f"{f}{j}", a, b, fat[j-1]*n, (fat[min(j, 2)] if j < 3 else fat[2]*.8)*n))
    return out


def _clear(A, B, n=7):
    """棒の並びどうしのすき間 (コマ, A の棒, B の棒)。A・B: (端 (棒,コマ,3), 端, 太さ (棒,), 太さ)"""
    v = np.linspace(0, 1, n)[None, :, None, None]
    line = lambda X: (X[0][:, None]*(1-v)+X[1][:, None]*v, X[2][:, None]*(1-v[..., 0, 0])+X[3][:, None]*v[..., 0, 0])
    (p, rp), (q, rq) = line(A), line(B)
    d = np.linalg.norm(p[:, :, None, None]-q[None, None], axis=-1)-rp[:, :, None, None, None]-rq[None, None, :, :, None]
    return d.min((1, 3)).transpose(2, 0, 1)


def grasp(rig, grip="touch", h=1.):
    """つなぐ手の形を、触れる所で止めて決める → dict(lift 触れる面を離す量, bend {主役か: {指: 節の曲げ}}, thumb {主役か: 親指の角度})。
    指を伸ばしたまま重なりが無くなるまで手を離し、指を節ごとに閉じて、相手に触れた節はそこで止める。h: 相手の背丈の比"""
    cache = rig.__dict__.setdefault("_grasps", {})
    key = grip, round(float(h), 4)
    if key in cache:
        return cache[key]
    hug = grip == "clasp"
    out = cache[key] = dict(lift=0., bend={x: {f: np.zeros(3) for f in FINGERS} for x in (True, False)}, thumb={True: None, False: None})
    segs = {True: bones(rig, "L"), False: bones(rig, "R")}
    size = sum(np.linalg.norm(rig.T[rig.i[f"Middle{j}.L"]]-rig.H[rig.i[f"Middle{j}.L"]]) for j in (1, 2, 3))
    near = .012*size                                        # 触れたとみなすすき間（約 1 mm）

    def pose(lead, n=1, bend=None, thumb=None, lift=0.):
        """触れる点を原点に置いた、手の棒"""
        sd = "L" if lead else "R"
        R, at = frames(rig, sd, lead, grip, h, False)
        G = {b: np.broadcast_to(np.eye(3), (n, 3, 3)).copy() for b in rig.names}
        G["Hand."+sd] = np.broadcast_to(R, (n, 3, 3)).copy()
        w = np.ones(n)
        fingers(rig, dict(mix=[dict(left="open", right="open", weight=dict(left=w, right=w))]), G, np.arange(n), n)
        q = dict(side=sd, w=w, curl=w, grip=grip, lead=lead, h=h)
        clasp(rig, G, [q], out["bend"] if bend is None else {lead: bend})
        if thumb is not None:
            thumbs(rig, G, [q], thumb)
        D, P = rig.fk(G, np.zeros((n, 3)))
        i = rig.i["Hand."+sd]
        o = P[i]+R@(at-Z*lift)
        k, turn = (1., np.eye(3)) if lead else (h, np.diag([-1., -1., 1.]))
        put = lambda b, x: (P[rig.i[f"{b}.{sd}"]]+mv(D[rig.i[f"{b}.{sd}"]], x-rig.H[rig.i[f"{b}.{sd}"]])-o)@turn.T*k
        s = segs[lead]
        return np.stack([put(b, a) for b, a, _, _, _ in s]), np.stack([put(b, c) for b, _, c, _, _ in s]), np.array([x[3] for x in s])*k, np.array([x[4] for x in s])*k

    body = np.array([not x[0].startswith("Thumb") for x in segs[True]])
    pick = lambda X, m: (X[0][m], X[1][m], X[2][m], X[3][m])
    names = [x[0] for x in segs[True]]
    row = {f: [names.index(f"{f}{j}") for j in (1, 2, 3)] for f in FINGERS}
    # 1  指をいちばん反らせた時に、触れるだけの所まで手を離す
    flat = {f: -np.array(FLAT) for f in FINGERS}
    lo, hi = -.10*size, .60*size
    for _ in range(12):
        x = (lo+hi)/2
        g = _clear(pick(pose(True, bend=flat, lift=x/2), body), pick(pose(False, bend=flat, lift=x/2/h), body)).min()
        lo, hi = (lo, x) if g > near else (x, hi)
    out["lift"] = hi
    half = {True: hi/2, False: hi/2/h}
    out["bend"] = {x: dict(flat) for x in (True, False)}
    # 2  主役の指、相手の指の順に、触れるまで閉じる。先に当たった節は止め、その先の節だけを続ける
    for lead in (True, False):
        other = pick(pose(not lead, lift=half[not lead]), body)
        rate, most = (np.array(CLASP[k][not lead]) for k in ("bend", "most")) if hug else (np.array(FLAT), np.array(REST))
        for f in FINGERS:
            a, go = -np.array(FLAT, float), np.ones(3, bool)
            while go.any():
                for j in range(3):
                    if go[j]:
                        b = a.copy()
                        b[j] = min(b[j]+rate[j]/20, most[j])
                        g = _clear(pick(pose(lead, bend={**out["bend"][lead], f: b}, lift=half[lead]), row[f]), other)[0].min(1)[j:]
                        if g.min() < near:
                            go[j] = False
                        else:
                            a, go[j] = b, b[j] < most[j]-1e-9
            if hug:                                         # 指先だけが鉤のように曲がらないよう、根元の側の曲げに合わせてゆるめる
                a[2] = min(a[2], .7*max(a[1], 0.)+8.)
            out["bend"][lead][f] = a
    # 3  親指。目安の角度に近く、相手にも自分の指にも入らない角度を選ぶ
    for lead in (True, False):
        want = np.array(CLASP["thumb"][not lead] if hug else TOUCH_THUMB)
        c = np.stack(np.meshgrid(np.linspace(-45, 45, 13), np.linspace(-90, 45, 16), [-40., -20., 0., 20.], [-10., 10.], indexing="ij"), -1).reshape(-1, 4)+want
        X = pose(lead, len(c), thumb=c, lift=half[lead])
        other = pose(not lead, lift=half[not lead], **({} if out["thumb"][not lead] is None else dict(thumb=out["thumb"][not lead][None])))
        if out["thumb"][not lead] is None:
            other = pick(other, body)
        own = np.array([n[:5] == "Thumb" and n[-1] in "23" for n in names])
        g = np.minimum(_clear(pick(X, ~body), other).min((1, 2)),           # 指を閉じる前の、反らせた指とも当たらないように
                       _clear(pick(X, ~body), pick(pose(not lead, bend=flat, lift=half[not lead]), body)).min((1, 2)))
        me = _clear(pick(X, own), pick(X, np.array([n[-1] in "123" and n[:5] != "Thumb" for n in names])))
        me = me.min((1, 2))
        cost = np.abs((c-want)*[1, .7, .5, .5]).sum(1)+900*np.maximum(near-g, 0)/size*4+900*np.maximum(-me, 0)/size*3+25*np.maximum(g-near, 0)/size
        out["thumb"][lead] = c[int(cost.argmin())]
        out.setdefault("clear", {})[lead] = float(g[int(cost.argmin())]/size), float(me[int(cost.argmin())]/size)
    return out


def frames(rig, sd, lead, grip="touch", h=1., solved=True):
    """つなぐ手の向き（自分の座標）と、手首から触れる面までの位置"""
    sg = 1 if sd == "L" else -1
    tall, hug = h, grip == "clasp"
    y = np.radians(CLASP["turn"][not lead]) if hug else 0.
    a = np.radians(TILT)
    n = Z*np.cos(a)+np.array([0., -sg*np.sin(a), 0.])       # 主役は手のひらが上、相手は手の甲が上
    back = -n if lead else n
    h, m1, m2, m3 = (rig.H[rig.i[f"{b}.{sd}"]] for b in ("Hand", "Middle1", "Middle2", "Middle3"))
    R = frame(np.array([np.cos(y), -sg*np.sin(y), 0]), back)@frame(m1-h, Z).T
    thick = (CLASP["thick"][not lead] if hug else .175)*np.linalg.norm(rig.T[rig.i[f"Middle3.{sd}"]]-m2)
    if solved:                                              # 触れるだけの所まで離す
        thick = thick+grasp(rig, grip, tall)["lift"]/2/(1. if lead else tall)
    return R, m1+(m2-m1)*(CLASP["at"][not lead] if hug else .62)-h-Z*thick


def holds(rig, s, t, dt, scale):
    """つなぐ手の一覧。build.press へ渡す形（手首の道・手の向き・効き）"""
    from .build import around
    d = s.pair
    if not d or not d["hold"]:
        return []
    lead = d["lead"] is None
    first = d["lead"] or s.raw                              # 2人の計算が同じ2つの道筋を使うので、つないだ点が一致する
    size = scale*np.array([1., d["height"]])/(1. if lead else d["height"])      # 主役と相手の倍率
    (a, drop), (b, _) = (_path(rig, m, t, dt, k) for m, k in zip((first, partner(first)), size))
    free = d["way"] == "circle" or d["height"] != 1.
    go = (a-b)/2*(1 if lead else -1)
    H = lambda b: rig.H[rig.i[b]]
    arm = np.linalg.norm(H("Forearm.L")-H("UpperArm.L"))+np.linalg.norm(H("Hand.L")-H("Forearm.L"))
    leg = H("UpperLeg.L")[2]-H("Foot.L")[2]
    if d["way"] == "side":
        return beside(rig, around(s, d["hold"], t), t, lead, a, b, size, d["distance"], arm, drop*leg, scale)
    turn, spot = None, None
    if free:                                                # 2人の間の真ん中と、2人を結ぶ向きから決める。m で計算し、自分の座標へ戻す
        x, y = a*size[0], np.array([d["distance"], 0.])-b*size[1]
        u = unit(y-x) if d["way"] == "circle" else np.broadcast_to([1., 0.], x.shape)
        turn = np.arctan2(u[:, 1], u[:, 0])
        tall = (H("UpperArm.L")[2]-.52*arm-drop*leg)*size.mean()
        def spot(sg, out):                                       # sg: 自分の左なら +1
            p = (x+y)/2+np.stack([-u[:, 1], u[:, 0]], 1)*(abs(H("UpperArm.L")[1])+out*arm)*size.mean()*sg*(1 if lead else -1)
            p = p if lead else np.array([d["distance"], 0.])-p
            return np.c_[p, tall]/scale
    out = []
    for q in around(s, d["hold"], t):
        w = ss5(q["t"]-TAKE, q["t"], t)*(1-ss5(q["off"], q["off"]+LEAVE, t))
        if w.max() <= 0:
            continue
        q = dict(q, away=d["open"].get(q["grip"], AWAY[:1]*2)[not lead])
        curl = ss5(q["t"], q["t"]+CURL, t)*(1-ss5(q["off"]-CURL, q["off"], t))      # 指は、手が合ってから閉じ、離れる前に開く
        for sd in q["hands"]:
            sg = 1 if sd == "L" else -1
            R, at = frames(rig, sd, lead, q["grip"], d["height"])
            side = CLASP["wide"] if q["grip"] == "clasp" else .10       # 握る手は指先が内を向くので、手首が外へ開かないように内で合わせる。腕の長さに対する比
            if free:
                R = deg(Z, np.degrees(turn))@R
                out.append(dict(q, side=sd, w=w, R=R, wrist=spot(sg, side)-mv(R, np.broadcast_to(at, (len(t), 3))), up=-1. if lead else 1., pole=(-.42, .42, -.80), lead=lead, h=d["height"], curl=curl))
                continue
            M = np.c_[d["distance"]/scale/2+go[:, 0], sg*(abs(H("UpperArm.L")[1])+side*arm)+go[:, 1], H("UpperArm.L")[2]-.52*arm-drop*leg]
            out.append(dict(q, side=sd, w=w, R=R, wrist=M-R@at, up=-1. if lead else 1., pole=(-.42, .42, -.80), lead=lead, h=d["height"], curl=curl))
    return out


def beside(rig, rows, t, lead, a, b, size, D, arm, low, scale):
    """並んで立ち、主役の曲げた左腕に、相手が右手を添える。どちらも、主役の体の道筋から同じ前腕の場所を決める"""
    H = lambda n: rig.H[rig.i[n]]
    S = np.c_[a, np.broadcast_to(-low, len(t))]*size[0]+H("UpperArm.L")*[0., 1., 1.]*size[0]      # 主役の左肩
    x, y, z = ARM["wrist"]
    W = S+np.array([x, y, z])*arm*size[0]                   # 主役の手首（主役の座標、m）
    E = S+np.array([-.03, .16, -.49])*arm*size[0]           # ひじの目安
    out = []
    for q in rows:
        w = ss5(q["t"]-TAKE, q["t"], t)*(1-ss5(q["off"], q["off"]+LEAVE, t))
        if w.max() <= 0:
            continue
        f = unit(W-E)
        if lead:
            R = np.stack([frame(v, unit(np.array([0., .55, .83])))@frame(H("Middle1.L")-H("Hand.L"), Z).T for v in f])
            out.append(dict(q, side="L", w=w, R=R, wrist=W/scale, up=-1., pole=(-.55, .30, -.75), lead=True))
            continue
        P = on_arm(W, E, arm*size[0])
        go = unit(np.array([.42, -.90, -.06]))              # 指先は、主役の前腕をまたいで右前へ
        R = frame(go, unit(np.array([.05, .10, 1.])))@frame(H("Middle1.R")-H("Hand.R"), Z).T
        at = palm(rig, "R")
        out.append(dict(q, side="R", w=w, R=R, wrist=(P-np.array([0., D, 0.]))/scale-R@at, up=OVER, pole=(-.42, .42, -.80), lead=False))
    return out


def on_arm(W, E, arm):
    """前腕の、手を添える面の点。W: 手首、E: ひじ、arm: 腕の長さ"""
    f = unit(W-E)
    return W+(E-W)*ARM["at"]+unit(np.array([0., 0., 1.])-f*f[:, 2:])*ARM["thick"]*arm


def palm(rig, sd):
    """手首から、添える手のひらの面まで"""
    m = lambda n: rig.H[rig.i[n+"."+sd]]
    return (m("Middle1")-m("Hand"))*.72-Z*.2*np.linalg.norm(rig.T[rig.i["Middle3."+sd]]-m("Middle2"))


def gap(d):
    return d.get("distance", BESIDE if d.get("way") == "side" else GAP)


def open_hands(hands, H, n):
    """つなぐ間は、指を伸ばして重ねる"""
    for q in H:
        if q["grip"] == "arm" and q["lead"]:
            continue
        side = "left" if q["side"] == "L" else "right"
        for h in hands:
            h["weight"][side] = h["weight"][side]*(1-q["w"])
        z = np.zeros(n)
        hands.append(dict(left="open", right="open", weight=dict(left=q["w"] if side == "left" else z, right=q["w"] if side == "right" else z)))


def clasp(rig, G, H, bend=None):
    """つないだ手の、4本の指。手が合うまでは反らせておき、合ってから grasp で決めた角度まで閉じる"""
    for q in H:
        if q["grip"] == "arm":
            continue
        sd = q["side"]
        got = (bend or grasp(rig, q["grip"], q["h"])["bend"])[q["lead"]]
        curl = q["curl"] if q["grip"] == "clasp" else q["w"]
        for n in FINGERS:
            m = G["Hand."+sd]
            for j, a in enumerate(got[n]):
                b = f"{n}{j+1}.{sd}"
                if b not in rig.i:
                    continue
                k = rig.i[b]
                m = m@deg(np.cross(rig.T[k]-rig.H[k], -Z), -FLAT[j]+(a+FLAT[j])*curl)
                G[b] = slerp(G[b], m, q["w"])


def thumbs(rig, G, H, angle=None):
    """つないだ手の親指を、相手の手の縁へ添える。握る時は、上へかぶせる"""
    for q in H:
        if q["grip"] == "arm":
            continue
        sd = q["side"]
        sg = 1 if sd == "L" else -1
        up = G["Hand."+sd]
        k = 1-(1-q["w"])**4                                     # 手が離れきるまでは開かない
        along, *over = np.asarray(grasp(rig, q["grip"], q["h"])["thumb"][q["lead"]] if angle is None else angle).T
        turn = exp(mv(up, Z)*(np.radians(along*sg)*k)[:, None])       # 指の向きへ寄せる
        d = unit(rig.H[rig.i["Middle1."+sd]]-rig.H[rig.i["Hand."+sd]])
        fold = [exp(mv(up, d)*(np.radians((a+(q.get("away", AWAY[0]) if i == 0 else 0.)*(1-q["curl"]))*sg)*k)[:, None]) for i, a in enumerate(over)]         # 相手の手の側へ倒す
        for j in (1, 2, 3):
            if f"Thumb{j}.{sd}" in G:
                G[f"Thumb{j}.{sd}"] = fold[j-1]@turn@G[f"Thumb{j}.{sd}"]


# ---- 場面 ----
def paired(movie):
    return any(isinstance(q.get("motion"), dict) and q["motion"].get("type") == "dance" and "pair" in q["motion"] for q in movie.get("shots", ()))


def rows(movie):
    """相手のカット"""
    out = []
    for i, q in enumerate(movie["shots"]):
        m = q.get("motion")
        if not (isinstance(m, dict) and m.get("type") == "dance" and "pair" in m):
            raise ValueError(f"カット {i+1}　2人で踊る作品では、全部のカットに pair が要ります")
        th = np.radians(q.get("turn", 0.))
        D = gap(m["pair"])
        side = m["pair"].get("way") == "side"
        go = (np.cos(th), np.sin(th)) if side else (np.sin(th), -np.cos(th))
        x, y = q.get("place", (0., 0.))[:2]
        r = {k: deepcopy(v) for k, v in q.items() if k not in ("motion", "expression", "look", "look_at_camera", "place", "turn", "caption")}
        r.update(motion=partner(m), place=[float(x+D*go[0]), float(y+D*go[1])], turn=float(q.get("turn", 0.)+(0 if side else 180)))
        if r["motion"].get("faces"):
            from . import faces
            r["expression"] = faces.keys(_score(r["motion"]), float(q.get("motion_start", 0)), q["seconds"])[0]
        out.append(r)
    return out


def _score(m):
    from ..motion_studio.dance import score
    return score(m)


def fit(base, shots):
    """指を閉じる途中と開く途中に、親指が相手の手へ入らない開き方を、この人物の手の面で選んで指示へ書き足す"""
    from . import pierced
    out, got = [], {}
    for q in shots:
        d = q["motion"]["pair"]
        for g in {x.get("grip", "touch") for x in d.get("hold", [])}-{"arm"}:
            k = g, float(d.get("height", 1.))
            if k not in got:
                got[k] = pierced.opening(base, *k)
        far = {g: got[g, float(d.get("height", 1.))] for g in {x.get("grip", "touch") for x in d.get("hold", [])}-{"arm"}}
        far = {g: v for g, v in far.items() if v != [AWAY[0]]*2}
        out.append(dict(q, motion=dict(q["motion"], pair=dict(d, open=far))) if far else q)
    return out


def solve(config, folder, render):
    """2人を解く → (場面, {名前: Plan}, 主役, None)"""
    from ..drawn import Stage
    m = config["movie"]
    s = Stage(config, folder, plan_only=not render, cast=("main", NAME))
    tall = {float(q["motion"]["pair"].get("height", 1.)) for q in m["shots"]}
    if len(tall) > 1:
        raise ValueError("相手の背丈（pair の height）は、全部のカットで同じにしてください")
    try:
        plans = {}
        m = dict(m, shots=fit(s.base, m["shots"]))
        for n, x in ((NAME, rows(m)), ("main", m["shots"])):
            k = tall.copy().pop() if n == NAME else 1.
            with sized(s, k):
                plans[n] = s.plan(x, m["fps"], m["size"])
            plans[n].report["dance_pair"] = dict(held={k_: v.tolist() for k_, v in held(plans[n]).items()}, height=k)
        meet(s, plans)
        apart(s, plans)
        plans = finished(s, plans)
        return s, {"main": plans["main"], NAME: plans[NAME]}, "main", None
    except Exception:
        if s.R is not None:
            s.R.clear()
        raise


@contextmanager
def sized(s, k):
    """場面の倍率を、背丈が k 倍の人物の物にする。根の行列へ倍率が入るので、解いた後は描画も検査もそのまま使える"""
    old = s.scale, s.root
    if k != 1.:
        s.scale, s.root = s.scale*k, s.root.copy()
        s.root[:3, :3] *= k
    try:
        yield s
    finally:
        s.scale, s.root = old


def meet(s, plans):
    """釣り合いの補正で体が動き、つないだ手が離れた分だけ、2人の腕を半分ずつ寄せる → 直す前のずれ mm の最大。手の向きと指は変えない"""
    from .. import film
    from .build import around
    a, b = plans["main"], plans[NAME]
    far = 0.
    if any(q["motion"]["pair"].get("way") == "side" for q in a.shots):
        return far
    for sd, o in (("L", "R"), ("R", "L")):
        on = held(a)["Hand."+sd]
        x, y = points(s, a, sd, True), points(s, b, o, False)
        d = float(m_to_mm(np.linalg.norm(x-y, axis=1)[on].max(initial=0.)))
        far = max(far, d)
        if d < .05:
            continue
        w = _weight(a, sd)
        for p, side, go in ((a, sd, (y-x)/2), (b, o, (x-y)/2)):
            _shift(s.rig, p, side, go*w[:, None])
    return far


def _weight(p, sd, take=None, leave=None):
    """手をつなぐ効き (F,)。着いている間は1。take・leave: 取りに行く・戻す秒（省けば、手を運ぶ時間）"""
    take, leave = take or TAKE, leave or LEAVE
    from .. import film
    from .build import around
    w = np.zeros(p.F)
    for q, (i, n) in zip(p.shots, film.shot_frames(p.shots, p.fps)):
        v = _score(q["motion"])
        t = float(q.get("motion_start", 0))+np.arange(n)/p.fps
        for h in around(v, v.pair["hold"], t):
            if sd in h["hands"]:
                w[i:i+n] = np.maximum(w[i:i+n], ss5(h["t"]-take, h["t"], t)*(1-ss5(h["off"], h["off"]+leave, t)))
    return w


def _rods(rig, p, sd, arms=None):
    """手の棒の、いまの端（世界の座標）。arms: 前腕の太さ (手首側, ひじ側)。書いた時だけ、前腕も棒に入れる"""
    size = np.linalg.norm(p.root[0, :3, 0])
    put = lambda b, x: np.einsum("fij,fj->fi", p.root[:, :3, :3], p.P[rig.i[f"{b}.{sd}"]]+mv(p.D[rig.i[f"{b}.{sd}"]], x-rig.H[rig.i[f"{b}.{sd}"]]))+p.root[:, :3, 3]
    s = bones(rig, sd)
    if arms:
        x, y = rig.H[rig.i["Hand."+sd]], rig.H[rig.i["Forearm."+sd]]
        s = s+[("Forearm", x, y, *arms)]
    return np.stack([put(b, x) for b, x, _, _, _ in s]), np.stack([put(b, y) for b, _, y, _, _ in s]), np.array([x[3] for x in s])*size, np.array([x[4] for x in s])*size


def close(s, plans, side):
    """つなぐ手どうしが近い（45 cm 以内）コマ"""
    a, b = plans["main"], plans[NAME]
    at = lambda p, sd: np.einsum("fij,fj->fi", p.root[:, :3, :3], p.P[s.rig.i["Hand."+sd]])+p.root[:, :3, 3]
    return np.flatnonzero(np.any([np.linalg.norm(at(a, x)-at(b, y), axis=1) < .45 for x, y in ((("L", "R"),) if side else (("L", "R"), ("R", "L")))], 0))


def finished(s, plans):
    """髪・裾・袖まで仕上げ、つないだ指が相手の手と前腕へ入っていないかを、その人物の実際の面で確かめる → {名前: Plan}。
    入っていなければ、そのまま返す。入っていた人物だけ、手を離し直して仕上げからやり直し、いちばん良い結果を返す"""
    from . import finish, pierced
    side = any(q["motion"]["pair"].get("way") == "side" for q in plans["main"].shots)
    first = {n: (p.D, p.P) for n, p in plans.items()}
    fat, best = pierced.girth(s.base), None
    for wide in (None, 0., .006, .014, .030, .050):
        rise_ = {}
        if wide is not None:
            for n, p in plans.items():
                p.D, p.P = first[n]
            hands = (("L", "R"),) if side else (("L", "R"), ("R", "L"))
            rise_ = rise(s, plans, hands, side, min(wide, .016))        # 触れている間は、肌とふくらんだ袖の布に入らない分だけ離す。大きい余裕は、取りに行く間だけ
            apart(s, plans, fat, wide)
        out = {}
        for n, p in plans.items():
            with sized(s, height(p)):
                out[n] = finish.apply(s, p)[0]              # 髪・裾・袖の当たりは、手を合わせた後の腕で解く
        got = pierced.check(s, out, NAME, side, close(s, out, side))
        for p in out.values():
            p.report["dance_pair"] = dict(p.report["dance_pair"], rise=rise_, pierced=[{k: v for k, v in q.items() if k != "frames"} for q in got[:6]])
        bad = sum(q["depth_mm"]*q["frames"] for q in got)
        if best is None or bad < best[0]:
            best = bad, out
        if not got or not fat:
            break
    return best[1]


def _off(s, a, sd, side):
    """主役の手（並ぶ時は前腕）に触れている面から、離れる向き (F,3)。世界の座標"""
    if side:
        world = lambda n: np.einsum("fij,fj->fi", a.root[:, :3, :3], a.P[s.rig.i[n]])
        f = unit(world("Hand.L")-world("Forearm.L"))
        return unit(np.array([0., 0., 1.])-f*f[:, 2:])
    n = frames(s.rig, sd, True, "touch")[0].T@(Z*np.cos(np.radians(TILT))-np.array([0., (1 if sd == "L" else -1)*np.sin(np.radians(TILT)), 0.]))
    return unit(np.einsum("fij,fj->fi", a.root[:, :3, :3], mv(a.D[s.rig.i["Hand."+sd]], n)))


def rise(s, plans, hands, side, more=0.):
    """つないでいる間に面が入っている分だけ、相手の手を触れる向きへ離す。量は区間の中で変えないので、手は滑らない"""
    from . import pierced
    a, b = plans["main"], plans[NAME]
    out = {}
    for sd, o in hands:
        on = np.flatnonzero(held(a)["Hand."+sd])
        if not len(on):
            continue
        some = np.unique(on[np.linspace(0, len(on)-1, min(9, len(on))).astype(int)])
        go = _off(s, a, sd, side)
        w = _weight(a, sd)[:, None]
        far = 0.
        while far < .030 and pierced.check(s, plans, NAME, side, some, ((sd, o),), True):
            _shift(s.rig, b, o, go*w*.002)
            far += .002
        more = min(more, RISE_MM/1000*s.scale*s.base.height/TALL_M-far) if far else 0.
        if more > 0:
            _shift(s.rig, b, o, go*w*more)
            far += more
        out[sd] = round(far, 4)
    return out


def apart(s, plans, arms=None, wide=0.):
    """つないでいない間に2人の手がぶつかる分だけ、主役の手を手前の下へ、相手の手を手前の上へ離す → 離した量 mm の最大。
    つなぐ時も相手の手が上から来るので、向きをそろえてある"""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    a, b = plans["main"], plans[NAME]
    side = any(q["motion"]["pair"].get("way") == "side" for q in a.shots)
    free = {sd: 1-_weight(a, sd, LAND, LAND) for sd in "LR"}      # 離した分は、拍へ向けてなめらかに 0 へ戻す
    world = lambda p: np.einsum("fij,fj->fi", p.root[:, :3, :3], p.P[s.rig.i["Pelvis"]])+p.root[:, :3, 3]
    if side:                                                # 並ぶ時につなぐのは、主役の左腕と相手の右手
        free["R"][:] = 1.
    most, fps = 0., a.fps
    for sd, o in (("L", "R"), ("R", "L"), ("L", "L"), ("R", "R")):
        loose = free[sd] if sd != o else np.minimum(free[sd], free[o])
        for _ in range(4):
            A, B = _rods(s.rig, a, sd, arms), _rods(s.rig, b, o, arms)
            near = np.flatnonzero((loose > .003) & (np.linalg.norm(A[0][0]-B[0][0], axis=1) < (.6 if arms else .45)))
            if not len(near):
                break
            A, B = ((X[0][:, near], X[1][:, near], X[2], X[3]) for X in (A, B))
            need = np.zeros(len(near))
            back = world(b)[near]-world(a)[near]                # 主役から相手への向き
            go = unit(np.c_[back[:, :2]/np.maximum(np.linalg.norm(back[:, :2], axis=1), 1e-9)[:, None], np.full(len(near), 1.)])
            for k in range(1, 31):                          # 触れなくなる、いちばん小さい量（5 mm きざみ）
                on = need >= (k-1)*.005-1e-9
                if not on.any():
                    break
                z = go[on]*need[on][:, None]
                hit = _clear((A[0][:, on]-z/2, A[1][:, on]-z/2, A[2], A[3]), (B[0][:, on]+z/2, B[1][:, on]+z/2, B[2], B[3]), 5).min((1, 2)) < .0004+wide
                need[np.flatnonzero(on)[hit]] = k*.005
            if need.max() <= 0:
                break
            x = np.zeros(a.F)
            x[near] = need
            n = max(0, round(HOLD_F*fps))
            x = gaussian_filter1d(maximum_filter1d(x, 2*n+1), SOFT_F*fps)*loose
            most = max(most, float(m_to_mm(x.max())))
            back = world(b)-world(a)
            way = unit(np.c_[back[:, :2]/np.maximum(np.linalg.norm(back[:, :2], axis=1), 1e-9)[:, None], np.ones(a.F)])
            _shift(s.rig, a, sd, -way*x[:, None]/2)
            _shift(s.rig, b, o, way*x[:, None]/2)
    return most


def _shift(rig, p, sd, go):
    """手を世界の go (F,3) だけ動かす。ひじは、今の曲がる面の中で置き直す"""
    from ..move.tools import between
    U, Fo, Ha = (rig.i[n+"."+sd] for n in ("UpperArm", "Forearm", "Hand"))
    M = p.root[:, :3, :3]
    v = np.einsum("fji,fj->fi", M, go)/(M[0, :, 0]@M[0, :, 0])                 # 骨格の座標へ
    A, E, W = p.P[U].copy(), p.P[Fo].copy(), p.P[Ha]+v
    l1, l2 = np.linalg.norm(rig.H[Fo]-rig.H[U]), np.linalg.norm(rig.H[Ha]-rig.H[Fo])
    L = np.clip(np.linalg.norm(W-A, axis=1), abs(l1-l2)*1.001, (l1+l2)*.9999)
    u = unit(W-A)
    side = unit((E-A)-u*((E-A)*u).sum(1)[:, None])
    k = (l1*l1-l2*l2+L*L)/(2*L)
    e = A+u*k[:, None]+side*np.sqrt(np.maximum(l1*l1-k*k, 0))[:, None]
    turn = {U: between(E-A, e-A), Fo: between(p.P[Ha]-E, A+u*L[:, None]-e)}
    p.D, p.P = p.D.copy(), p.P.copy()
    for i in range(len(rig.names)):                         # 親が先に並んでいる
        j, top = i, None
        while j >= 0 and top is None:
            top = j if j in (U, Fo, Ha) else None
            j = rig.p[j]
        if top is None:
            continue
        if top in turn:
            p.D[i] = turn[top]@p.D[i]
        if i != U:
            j = rig.p[i]
            p.P[i] = p.P[j]+mv(p.D[j], rig.H[i]-rig.H[j])


class _View:
    """倍率だけが違う、同じ場面。描画や素体は元の場面の物を使う"""
    def __init__(self, s, k):
        self._s, self.scale = s, s.scale*k

    def __getattr__(self, name):
        return getattr(self._s, name)


def view(s, p):
    """この動きの人物の倍率を持つ場面。背丈が同じなら元の場面のまま"""
    k = height(p)
    return s if k == 1. else _View(s, k)


def height(p):
    return p.report.get("dance_pair", {}).get("height", 1.)


def hugs(p, sd):
    """手を握っている（握りに行く・離す間を含む）コマ (F,)"""
    from .. import film
    from .build import around
    out = np.zeros(p.F, bool)
    for q, (a, n) in zip(p.shots, film.shot_frames(p.shots, p.fps)):
        s = _score(q["motion"])
        t = float(q.get("motion_start", 0))+np.arange(n)/p.fps
        for h in around(s, s.pair["hold"], t) if s.pair else ():
            if h["grip"] == "clasp" and sd in h["hands"]:
                out[a:a+n] |= (t >= h["t"]-TAKE) & (t <= h["off"]+LEAVE)
    return out


def held(p, wide=False):
    """手をつないでいるコマ {"Hand.L": (F,)}。wide: 取りに行く間と離す間も入れる"""
    from .. import film
    out = {"Hand.L": np.zeros(p.F, bool), "Hand.R": np.zeros(p.F, bool)}
    for q, (a, n) in zip(p.shots, film.shot_frames(p.shots, p.fps)):
        s = _score(q["motion"])
        t = float(q.get("motion_start", 0))+np.arange(n)/p.fps
        from .build import around
        for h in around(s, s.pair["hold"], t) if s.pair else ():
            on = (t >= h["t"]-(TAKE if wide else 1e-6)) & (t <= h["off"]+(LEAVE if wide else 1e-6))
            for sd in h["hands"]:
                out["Hand."+sd][a:a+n] |= on
    return out


# ---- 検査 ----
def points(s, p, sd, lead):
    """つなぐ指の面の、世界の位置 (F,3)"""
    i = s.rig.i["Hand."+sd]
    h = p.shots[0]["motion"]["pair"].get("height", 1.)
    at = np.where(hugs(p, sd)[:, None], frames(s.rig, sd, lead, "clasp", h)[1], frames(s.rig, sd, lead, "touch", h)[1])
    x = p.P[i]+mv(p.D[i], at)
    return np.einsum("fij,fj->fi", p.root[:, :3, :3], x)+p.root[:, :3, 3]


def measure(s, plans, surface=True, say=lambda m: None, frames=None):
    a, b = plans["main"], plans[NAME]
    r, k = s.rig, s.scale
    out = dict(hold=[], bad=[], warn=[])
    big = float(k*s.base.height)/TALL_M
    world = lambda p, n: np.einsum("fij,fj->fi", p.root[:, :3, :3], p.P[r.i[n]])+p.root[:, :3, 3]
    ha, hb = held(a), held(b)
    side = any(q["motion"]["pair"].get("way") == "side" for q in a.shots)
    gap = np.linalg.norm((world(a, "Pelvis")-world(b, "Pelvis"))[:, :2], axis=1)
    front = lambda p: np.einsum("fij,fj->fi", p.root[:, :3, :3], p.D[r.i["UpperChest"]][:, :, 0])[:, :2]
    fa, fb = front(a), front(b)
    off = np.degrees(np.arccos(np.clip((1 if side else -1)*(fa*fb).sum(1)/np.linalg.norm(fa, axis=1)/np.linalg.norm(fb, axis=1), -1, 1)))
    out["distance_m"] = [round(float(gap.min()), 3), round(float(gap.max()), 3)]
    for sd, o in (("L", "R"), ("R", "L")):
        on = ha["Hand."+sd]
        if not np.array_equal(on, hb["Hand."+o]):
            out["bad"].append("2人の手をつなぐ時刻が違います")
            continue
        if side:                                    # 主役の前腕の面と、相手の手のひら
            full = (np.linalg.norm(r.H[r.i["Forearm.L"]]-r.H[r.i["UpperArm.L"]])+np.linalg.norm(r.H[r.i["Hand.L"]]-r.H[r.i["Forearm.L"]]))*np.linalg.norm(a.root[0, :3, 0])
            x = on_arm(world(a, "Hand.L"), world(a, "Forearm.L"), full)
            i = r.i["Hand.R"]
            y = np.einsum("fij,fj->fi", b.root[:, :3, :3], b.P[i]+mv(b.D[i], np.broadcast_to(palm(r, "R"), (b.F, 3))))+b.root[:, :3, 3]
        else:
            x, y = points(s, a, sd, True), points(s, b, o, False)
        far = b.report.get("dance_pair", {}).get("rise", {}).get(sd, 0.)
        if far:                                     # 面が入らないように離した分は、ずれに数えない
            x = x+far*_off(s, a, sd, side)
            if m_to_mm(far) > RISE_MM*big:
                out["bad"].append(f"{sd} 手が相手から {m_to_mm(far):.0f} mm 浮いています")
        d = m_to_mm(np.linalg.norm(x-y, axis=1))
        slip = np.r_[0., m_to_mm(np.linalg.norm(np.diff(x-y, axis=0), axis=1))]
        for i, j in runs(on):
            f = slice(i, j)
            far = 0.
            for p, z in ((a, sd), (b, o)):
                U, Fo, Ha = (r.i[n+"."+z] for n in ("UpperArm", "Forearm", "Hand"))
                full = np.linalg.norm(r.H[Fo]-r.H[U])+np.linalg.norm(r.H[Ha]-r.H[Fo])
                far = max(far, float((np.linalg.norm(p.P[Ha, f]-p.P[U, f], axis=1)/full).max()))
            q = dict(hand=sd, first=i, last=j-1, gap_mm=round(float(d[f].max()), 2), slip_mm=round(float(slip[i+1:j].max(initial=0.)), 2), arm=round(far, 3),
                     distance_m=[round(float(gap[f].min()), 3), round(float(gap[f].max()), 3)], facing_deg=round(float(off[f].max()), 1))
            why = []
            if q["gap_mm"] > (ARM_MM if side else TOUCH_MM)*big:
                why.append(f"指の面が {q['gap_mm']} mm ずれています")
            if q["slip_mm"] > SLIP_MM*(4 if side else 1)*big:
                why.append(f"つないだ手が1コマで {q['slip_mm']} mm 滑ります")
            if q["arm"] > REACH:
                why.append(f"腕が伸びきっています（長さの {q['arm']*100:.0f}%）。distance を小さくしてください")
            if q["facing_deg"] > FACE_DEG:
                why.append(f"{'並んだ向き' if side else '向かい合わせ'}から {q['facing_deg']} 度ずれています")
            q["result"] = "不合格" if why else "合格"
            q["reason"] = why
            out["hold"].append(q)
            out["bad"] += [f"{i}〜{j-1} コマの {sd} 手　{x}" for x in why]
    if surface:
        say("2人の面の重なりを検査")
        from ..motion_studio import touch
        c = touch.Scene(s, plans, "main")
        wa, wb = held(a, True), held(b, True)
        deep, rest = 0., []
        for q in c.expand(c.scan(frames, frames is None)):
            who = dict((n, z) for n, z in q["sides"] if n)
            if len(who) < 2:
                continue
            f = q["frame"]
            both = all(who[n].startswith("手") and w["Hand."+who[n][-1]][f] for n, w in (("main", wa), (NAME, wb)))
            touch_ = side and wa["Hand.L"][f] and {who["main"][:2], who[NAME][:2]} <= {"手", "手.", "前腕"} and q["depth_mm"] <= SLEEVE_MM
            if both and q["depth_mm"] <= DEEP_MM or touch_:
                deep = max(deep, q["depth_mm"])
            else:
                rest.append(dict(frame=int(f), zones=[who["main"], who[NAME]], depth_mm=round(q["depth_mm"], 1), length_mm=round(q["length_mm"], 1)))
        from . import pierced
        out["fingers"] = pierced.check(s, plans, NAME, side, frames)
        if out["fingers"]:
            q = out["fingers"][0]
            who = "主役" if q["who"] == "main" else "相手"
            out["bad"].append(f"{q['frame']} コマ　{who}の指（{q['finger']}）が、もう1人の {q['into']} を {q['depth_mm']} mm 突き抜けます（{len(out['fingers'])} か所）")
        rest.sort(key=lambda q: -q["depth_mm"])
        out["hands_overlap_mm"] = round(deep, 1)
        soft = lambda q: any(z in ("裾", "髪") for z in q["zones"])
        out["cloth"] = [q for q in rest if soft(q)][:12]
        out["surface"] = [q for q in rest if not soft(q) and q["depth_mm"] >= touch.DEEP_MM][:12]
        if out["surface"]:
            q = out["surface"][0]
            out["bad"].append(f"{q['frame']} コマ　主役の {q['zones'][0]} と相手の {q['zones'][1]} が {q['depth_mm']} mm 重なります")
        if out["cloth"] and out["cloth"][0]["depth_mm"] >= 25:
            q = out["cloth"][0]
            line = f"{q['frame']} コマ　主役の {q['zones'][0]} と相手の {q['zones'][1]}（布・髪）が {q['depth_mm']} mm 重なります。"
            if side and q["zones"] == ["裾", "裾"] and q["depth_mm"] < HEM_MM:
                out["warn"].append(line+"並んで腕に手が届く間隔では、広げても減りません")
            else:
                out["bad"].append(line+"distance を大きくしてください")
    out["result"] = "不合格" if out["bad"] else "注意" if out["warn"] else "合格"
    return out


def note(r, s, plans, progress=lambda m: None):
    """試算の結果へ書く"""
    from ..motion_studio import dance
    r["pair"] = q = measure(s, plans, say=progress)
    with sized(s, height(plans[NAME])):
        q["partner"] = dance.measure(s, plans[NAME])
    r["warnings"] += ["2人の踊り　"+x for x in q["bad"]+q["warn"]]
    for x in q["partner"]:
        if x["result"] != "合格":
            r["warnings"].append("相手の拍・足・表情・継ぎ目に不合格があります")
