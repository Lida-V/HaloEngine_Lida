# Copyright (c) 2026 Lida
"""筋。引く向きと腕の長さ、長さと縮む速さで変わる力を求める。

  表   : muscles.json（体幹・首・肩甲骨・肩・股の回旋・足首の横・手首）と、halo/creature/human.json（脚・ひじ）
  形   : 点を結ぶ線で引く物と、関節に巻き付くので腕の長さだけで書く物
  力   : 力 = 働き(0〜1) × 最大の力 × 長さの曲線 × 速さの曲線。速さは、関節の回る速さと腕の長さから出す（仕事のつじつまが必ず合う）
腱は伸びないものとして扱う。アキレス腱のばねの分は、数えていない。"""
import json
from pathlib import Path

import numpy as np

from .skeleton import of, skew

FASTEST = 10.                   # 最大の縮む速さ（線維の長さ/秒）
CURVE = .25                     # 縮むときの力と速さの曲がり（Hill）
HOLD = 1.4                      # 伸ばされながらこらえる力の上限（止まった時に対する倍率）
WIDE = .45                      # 長さの曲線の幅
AXIS = {"股": ("UpperLeg", {"後ろ": 0, "開く": 1, "ひねる": 2}), "ひざ": ("LowerLeg", {"曲げ": 0}), "足首": ("Foot", {"つま先を下げる": 0}), "ひじ": ("Forearm", {"曲げ": 0})}


def rows():
    d = json.loads(Path(__file__).with_name("muscles.json").read_text("utf8"))
    import halo
    old = json.loads((Path(halo.__file__).parent/"creature/human.json").read_text("utf8"))
    keep = {m["id"]: m for m in old["muscles"]}
    return d, [keep[a] for a in d["take"]]


class Muscles:
    def __init__(s, body, strong=1.):
        """strong: 力の倍率。数、または {"胴": .7, …}（部位は group を見る）"""
        s.body = b = body
        d, legs = rows()
        t = b.tall
        grow = (b.mass/d["reference_kg"])**(2/3)
        s.names, s.force, s.fiber, s.group, s.least = [], [], [], [], []
        seg, wrap, rest = [], [], []
        for side in "LR":
            y = 1. if side == "L" else -1.
            full = lambda a: b.i[a if a in b.i else f"{a}.{side}"]
            m3 = np.array([1, y, 1])
            # 右の筋：横とねじれは左右が逆。ただし手足の軸はもう写してあるので、そのまま
            for m in d["muscles"]:
                k = len(s.names)
                s._new(m, side, grow, t/d["reference_m"]*m["fiber"], strong)
                for a, v in (m.get("arm") or {}).items():
                    q = full(a)
                    mid = "." not in b.names[q]
                    for ax, r in enumerate(v):
                        if r:
                            wrap.append((k, q, ax, r*t*(y if mid and ax else 1)))
                p = [(full(a), np.array(v)*m3*t) for a, v in m.get("path", [])]
                for (i, u), (j, v) in zip(p, p[1:]):
                    seg.append((k, i, u, j, v))
            for m in legs:
                k = len(s.names)
                f = m.get("fiber", d["fiber_guess"].get(m["id"]))
                s._new(m, side, grow, t/d["reference_m"]*f, strong)
                last = None
                for p in m["path"]:
                    if isinstance(p, dict):
                        (jn, arms), = p.items()
                        for dof, r in arms.items():
                            node, ax = AXIS[jn]
                            wrap.append((k, full(node), ax[dof], r*t))
                        last = None
                        continue
                    on, near, along, off = p
                    i, j = full(on), full(near)
                    kid = np.flatnonzero(b.up == j)
                    way = b.off[kid[0]] if len(kid) else np.zeros(3)
                    at = b.seat[j]-b.seat[i]+way*along+np.array(off)*m3*t
                    if last is not None and last[0] != i:
                        seg.append((k, *last, i, at))
                    last = (i, at)
        s.M = len(s.names)
        s.force, s.fiber, s.least = np.array(s.force), np.array(s.fiber), np.array(s.least)*t
        s.sk, s.sa, s.sb = (np.array([q[a] for q in seg]) for a in (0, 1, 3))
        s.pa, s.pb = np.array([q[2] for q in seg]), np.array([q[4] for q in seg])
        s.wk, s.wj, s.wax = (np.array([q[a] for q in wrap]) for a in (0, 1, 2))
        s.wr = np.array([q[3] for q in wrap])
        # 線がまたぐ関節
        q, j = np.nonzero(b.path[s.sa] != b.path[s.sb])
        s.cq, s.cj, s.sign = q, j, np.where(b.path[s.sa[q], j], 1., -1.)
        s.ball = np.array([of(b.names[x])[0] == "UpperArm" for x in j])
        s.rest = s._length(np.tile(np.eye(3), (1, b.n, 1, 1)), None)[0]

    def _new(s, m, side, grow, fiber, strong):
        s.names.append(f"{m['id']}.{side}")
        g = group(m["id"])
        s.group.append(g)
        s.force.append(m["force"]*grow*(strong.get(g, 1.) if isinstance(strong, dict) else strong))
        s.fiber.append(fiber)
        s.least.append(m.get("least", 0.))

    def _length(s, R, angle):
        """筋の長さ (F,M)。巻き付く分は、腕の長さ×角度"""
        b = s.body
        F = R.shape[0]
        x = np.zeros((F, b.n, 3))
        for k in range(1, b.n):
            x[:, k] = x[:, b.up[k]]+R[:, b.up[k]]@b.off[k]
        A = x[:, s.sa]+np.einsum("fqij,qj->fqi", R[:, s.sa], s.pa)
        B = x[:, s.sb]+np.einsum("fqij,qj->fqi", R[:, s.sb], s.pb)
        L = np.zeros((F, s.M))
        np.add.at(L, (slice(None), s.sk), np.linalg.norm(B-A, axis=-1))
        if angle is not None:
            np.add.at(L, (slice(None), s.wk), -s.wr*angle[:, s.wj, s.wax])
        return L

    def pull(s, R, x, axes, angle):
        """1N で引いたとき、各関節を回す力 (F,M,n,3)（親の節から見た向き）と、長さの曲線 (F,M)
        axes: (F,n,3,3) 親から見た関節の軸（行）。angle: (F,n,3) 軸ごとの角度"""
        b = s.body
        F = R.shape[0]
        out = np.zeros((F, s.M, b.n, 3))
        A = x[:, s.sa]+np.einsum("fqij,qj->fqi", R[:, s.sa], s.pa)
        B = x[:, s.sb]+np.einsum("fqij,qj->fqi", R[:, s.sb], s.pb)
        u = B-A
        u /= np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-9)
        q, j = s.cq, s.cj
        T = np.cross(A[:, q]-x[:, j], u[:, q])*s.sign[:, None]
        # 肩の筋：骨頭に巻き付くので、腕の長さは骨頭の太さより短くならない。まっすぐ伸び切る所では、なだらかに 0
        size = np.linalg.norm(T, axis=-1)
        arm = np.linalg.norm(np.where(s.sign[:, None] > 0, A[:, q], B[:, q])-x[:, j], axis=-1)
        sin = size/np.maximum(arm, 1e-9)
        want = s.least[s.sk[q]]*np.clip(sin/.25, 0, 1)
        fix = s.ball & (size < want)
        T = T*np.where(fix, want/np.maximum(size, 1e-9), 1.)[..., None]
        P = R[:, b.up[j]]
        np.add.at(out, (slice(None), s.sk[q], j), np.einsum("fqji,fqj->fqi", P, T))
        np.add.at(out, (slice(None), s.wk, s.wj), s.wr[:, None]*axes[:, s.wj, s.wax])
        L = s._length(R, angle)
        stretch = 1+(L-s.rest)/s.fiber                          # 休止（T字・直立）を、いちばん力の出る長さとみなす【仮】
        return out, np.exp(-np.square(np.clip(stretch, .3, 1.9)-1)/WIDE), stretch

    def quick(s, v):
        """縮む速さ v（線維の長さ/秒、縮むと正）→ 力の倍率と、その傾き"""
        u = v/FASTEST
        a = np.clip(u, 0, 1)
        f = (1-a)/(1+a/CURVE)
        d = -(1+1/CURVE)/np.square(1+a/CURVE)*(u < 1)
        e = np.clip(-u, 0, None)
        k = (1+1/CURVE)/(HOLD-1)                                # 0 の前後で傾きがつながる
        g = HOLD-(HOLD-1)/(1+k*e)
        dg = -(HOLD-1)*k/np.square(1+k*e)
        return np.where(u >= 0, np.maximum(f, .0), g), np.where(u >= 0, d, dg)/FASTEST


def group(name):
    for g, words in (("首", ("胸鎖", "首の", "斜角", "板状", "半棘")), ("肩甲骨", ("僧帽", "菱形", "挙筋", "前鋸", "小胸", "鎖骨下")),
                     ("肩", ("三角", "大胸", "広背", "大円", "棘上", "棘下", "肩甲下")), ("ひじ・手首", ("上腕", "回外", "回内", "手首")),
                     ("足首", ("腓腹", "ヒラメ", "すね前", "後脛", "腓骨", "足の指")), ("脚", ("殿筋", "腸腰", "内転", "もも", "大腿", "広筋", "股の"))):
        if any(w in name for w in words):
            return g
    return "胴"
