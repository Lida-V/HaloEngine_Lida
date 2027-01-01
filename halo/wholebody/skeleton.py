# Copyright (c) 2026 Lida
"""全身の骨格。人物の骨（halo の Rig）から、力の計算に使う24個の節を作る。

  節   : 骨盤、背骨3節、首、頭、左右の 肩帯（胸の付け根 → 肩関節）・肩甲骨・上腕・前腕・手・もも・すね・足・足の指
  重さ : halo.move.body の既存の質量配分を分ける。分けた後も、合計の重さ・重心・回りにくさは変わらない
  肩   : 鎖骨は、肩甲骨の外の端と胸の付け根を結ぶ棒。肩甲骨の内の縁の2点は、胸郭（だ円体）の上を滑る
  関節 : 自由に回る向きと、骨・靭帯が止める向きを分ける。可動域の端では、靭帯が押し戻す
人物の名前や寸法は決め打ちしない。身長に対する割合で書いた値は【比】、出典の無い値は【仮】を付ける。"""
import numpy as np

from halo.move import body as solid
from halo.move.shape import across

TRUNK = ["Pelvis", "Spine", "Chest", "UpperChest", "Neck", "Head"]
LIMB = ["Shoulder", "Scapula", "UpperArm", "Forearm", "Hand", "UpperLeg", "LowerLeg", "Foot", "Toes"]
NODE = TRUNK+[f"{b}.{s}" for s in "LR" for b in LIMB]
UP = dict(Spine="Pelvis", Chest="Spine", UpperChest="Chest", Neck="UpperChest", Head="Neck", Shoulder="UpperChest", Scapula="Shoulder",
          UpperArm="Scapula", Forearm="UpperArm", Hand="Forearm", UpperLeg="Pelvis", LowerLeg="UpperLeg", Foot="LowerLeg", Toes="Foot")
LABEL = dict(Pelvis="骨盤", Spine="腰", Chest="胸の下", UpperChest="胸", Neck="首", Head="頭", Shoulder="鎖骨", Scapula="肩甲骨", UpperArm="肩",
             Forearm="ひじ", Hand="手首", UpperLeg="股", LowerLeg="ひざ", Foot="足首", Toes="足の指")
HINGE = ("LowerLeg", "Forearm", "Toes")          # 曲がる軸を、お手本の動きから測る関節
G = 9.80665


def skew(v):
    o = np.zeros(np.shape(v)[:-1]+(3, 3))
    v = np.asarray(v)
    o[..., 0, 1], o[..., 0, 2], o[..., 1, 2] = -v[..., 2], v[..., 1], -v[..., 0]
    o[..., 1, 0], o[..., 2, 0], o[..., 2, 1] = v[..., 2], -v[..., 1], v[..., 0]
    return o


def of(name):
    """節の名前 → (部位, 側)"""
    a, _, s = name.partition(".")
    return a, s


def label(name):
    a, s = of(name)
    return {"": "", "L": "左の", "R": "右の"}[s]+LABEL[a]


def up(name):
    a, s = of(name)
    u = UP[a]
    return u if u in TRUNK else f"{u}.{s}"


class Skeleton:
    def __init__(s, rig, scale, mass=None, held=None):
        """scale: 骨格の単位 → m。mass: 体重 kg（省くと面の体積から）。held: {"Hand.R": (kg, [手から見た重心 m])} 手に持った物"""
        b = solid.Body(rig, scale, mass)
        s.rig, s.k, s.body = rig, scale, b
        sh = b.sh
        s.tall = float(sh.top*scale)
        n = len(NODE)
        s.n, s.names, s.i = n, NODE, {a: k for k, a in enumerate(NODE)}
        s.up = np.array([-1]+[s.i[up(a)] for a in NODE[1:]])
        s.path = np.zeros((n, n), bool)                          # [節, 関節]：その関節を回すと動くか
        for k in range(n):
            j = k
            while j >= 0:
                s.path[k, j] = True
                j = s.up[j]
        H = rig.H*scale
        head = lambda a: H[rig.i[a]]
        seat = np.array([head(a if not a.startswith("Scapula") else a.replace("Scapula", "UpperArm")) for a in NODE])
        s.seat = seat                                            # 休止の付け根（世界、m）
        s.off = np.array([seat[0]]+[seat[k]-seat[s.up[k]] for k in range(1, n)])
        s.off[0] = 0
        s.bone = np.array([rig.i[a] if a in rig.i else -1 for a in NODE])
        s._weigh(b, held or {})
        s._girdle()
        # 床に着く点（足の節から見た場所）
        pts = []
        for d in "LR":
            y = lambda x: across(sh, d, x)*scale
            z = -sh.ankle*scale
            for x, w in ((sh.heel, 0.), (sh.ball, .8), (sh.ball, -.8)):
                pts.append((s.i["Foot."+d], [x*scale, y(x)+w*sh.half*scale, z], d))
            j = s.i["Toes."+d]
            pts.append((j, [sh.tip*scale-s.off[j][0], y(sh.tip)-s.off[j][1], z-s.off[j][2]], d))
        s.pts = [p[0] for p in pts]
        s.local = np.array([p[1] for p in pts], float)
        s.side = [p[2] for p in pts]
        s._joints()

    # ---- 重さ
    def _weigh(s, b, held):
        n, rig, tall = s.n, s.rig, s.tall
        m, c, J = np.zeros(n), np.zeros((n, 3)), np.zeros((n, 3, 3))
        for i, w, q, I in zip(b.i, b.m, b.c0, b.J):
            k = s.i[rig.names[i]]
            m[k], c[k], J[k] = w, np.asarray(q)*s.k, I
        off = lambda a: s.off[s.i[a]]

        def split(src, dst, part, at, r):
            """src の重さの part を dst へ移す。at: dst から見た重心、r: (長さの向き, 長さ, 太さ) の棒とみなした回りにくさ"""
            a, e = s.i[src], s.i[dst]
            w = m[a]*part
            d, L, R = np.asarray(r[0], float), r[1], r[2]
            d = d/np.linalg.norm(d)
            I = w*(L*L/12+R*R/4)*(np.eye(3)-np.outer(d, d))+w*R*R/2*np.outer(d, d)
            p = s.seat[e]+at-s.seat[a]                          # src から見た、移した分の重心（休止）
            whole, w0 = c[a].copy(), m[a]
            rest = (whole*w0-p*w)/(w0-w)
            par = lambda v, q: q*(v@v*np.eye(3)-np.outer(v, v))
            K = J[a]-I-par(p-whole, w)-par(rest-whole, w0-w)
            val, vec = np.linalg.eigh(K)
            J[a] = vec@np.diag(np.maximum(val, .15*np.linalg.eigvalsh(J[a]).min()))@vec.T
            m[a], c[a] = w0-w, rest
            m[e], c[e], J[e] = w, at, I

        # 割合は de Leva 1996 の女性の値（頭と首 6.68% のうち首は【仮】、手 0.56%、足の指は【仮】）
        split("Head", "Neck", .17, .5*off("Head"), (off("Head"), np.linalg.norm(off("Head")), .032*tall))
        up3 = off("Chest")
        split("Chest", "Spine", .42, .5*up3, (up3, np.linalg.norm(up3), .07*tall))
        for d in "LR":
            side = 1 if d == "L" else -1
            sh_ = off("UpperArm."+d)+off("Scapula."+d)
            split("UpperChest", "Shoulder."+d, .03, .5*sh_, (sh_, np.linalg.norm(sh_), .012*tall))
            split("UpperChest", "Scapula."+d, .075, np.array([-.022, -.030*side, -.020])*tall, ([0, 0, 1], .085*tall, .02*tall))
            f = off("Hand."+d)
            split("Forearm."+d, "Hand."+d, .29, .30*f, (f, .10*tall, .014*tall))
            t = np.array([s.body.sh.tip*s.k-off("Toes."+d)[0], 0, 0])
            split("Foot."+d, "Toes."+d, .15, .45*t, ([0, 1, 0], .05*tall, .008*tall))
        for a, (w, at) in held.items():
            k, at = s.i[a], np.asarray(at, float)
            whole = (c[k]*m[k]+at*w)/(m[k]+w)
            for v, q in ((c[k]-whole, m[k]), (at-whole, w)):
                J[k] += q*(v@v*np.eye(3)-np.outer(v, v))
            m[k], c[k] = m[k]+w, whole
        s.m, s.c, s.J = m, c, J
        s.mass = float(m.sum())
        s.half = np.array([.5*np.trace(I)*np.eye(3)-I for I in J])           # 回転の勢いを、回転の積だけで書くための形
        s.weight = s.mass*G

    # ---- 肩甲骨と胸郭
    def _girdle(s):
        """肩甲骨の点（肩関節から見た休止の場所）と、胸郭のだ円体（胸の節から見た場所）。寸法は身長に対する割合【比・仮】"""
        t = s.tall
        s.scap = {}
        for d in "LR":
            y = 1 if d == "L" else -1
            gh = s.seat[s.i["UpperArm."+d]]-s.seat[s.i["UpperChest"]]
            sc = s.off[s.i["Shoulder."+d]]
            ac = np.array([-.004, -.004*y, .018])*t              # 肩峰：肩関節の真上の少し内
            # T字の姿勢では、肩甲骨は上向きに約30度回っている。内の縁は、付け根より外へ傾く
            wide = min(.052*t, .7*abs(gh[1])); ts = np.array([-.040*t, -wide*y, .012*t])
            ai = np.array([-.040*t, -.35*wide*y, -.058*t])
            centre = np.array([0., 0., .25*gh[2]])
            # だ円体：内の縁の2点が、休止で面の上に来る大きさ
            broad, high = .105*t, .150*t
            p = gh+ts-centre
            q = 1-(p[1]/broad)**2-(p[2]/high)**2
            deep = abs(p[0])/np.sqrt(max(q, .2))
            A = np.array([deep, broad, high])
            e = gh+ai-centre
            ai[0] += -deep*np.sqrt(max(1-(e[1]/broad)**2-(e[2]/high)**2, .05))-e[0]
            s.scap[d] = dict(ac=ac, ts=ts, ai=ai, centre=centre, size=A, sc=sc, length=float(np.linalg.norm(gh+ac-sc)))

    # ---- 関節
    def _joints(s):
        """自由に回る向き・可動域（度）。角度は [曲げ, 横, ねじれ] = 休止からの、親の節から見た回転ベクトルの成分に近い量"""
        # 軸の並び（左半身）。右は左右を写す。範囲は (下, 上)
        from .limits import RANGE
        s.axis, s.low, s.high, s.free, s.long = np.zeros((s.n, 3, 3)), np.full((s.n, 3), -np.inf), np.full((s.n, 3), np.inf), np.ones((s.n, 3), bool), np.zeros((s.n, 3))
        for k, name in enumerate(NODE):
            s.axis[k] = np.eye(3)
            if not k:
                continue
            a, d = of(name)
            j = RANGE[a]
            mirror = np.array([-1., 1., -1.]) if d == "R" else np.ones(3)     # 回転の軸は、左右を写すと x・z が逆になる
            E = np.array([v[0] for v in j["axes"]], float)*mirror
            s.axis[k] = E/np.linalg.norm(E, axis=1)[:, None]
            s.low[k] = np.radians([v[1] for v in j["axes"]])
            s.high[k] = np.radians([v[2] for v in j["axes"]])
            s.free[k] = [v[3] for v in j["axes"]]
            s.long[k] = s.axis[k][2]                              # 3番目は、いつもねじれの軸


def pose(s, D, P):
    """骨の回転 D (骨,F,3,3)・位置 P（骨格の単位）→ 節の回転 (F,n,3,3) と骨盤の場所 (F,3) m。肩甲骨は、まだ肩帯と同じ向き"""
    F = D.shape[1]
    R = np.empty((F, s.n, 3, 3))
    for k, b in enumerate(s.bone):
        R[:, k] = D[b] if b >= 0 else D[s.bone[s.up[k]]]
    return R, P[s.bone[0]]*s.k


def places(s, R, p):
    """節の付け根 x、付け根から重心までの腕 r、重心 c。(F,n,3)"""
    x = np.empty(R.shape[:2]+(3,))
    x[:, 0] = p
    for k in range(1, s.n):
        x[:, k] = x[:, s.up[k]]+R[:, s.up[k]]@s.off[k]
    r = np.einsum("fnij,nj->fni", R, s.c)
    return x, r, x+r
