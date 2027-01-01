# Copyright (c) 2026 Lida
"""解いた動き（骨格の回転と位置）を、ほかの動きと同じ素材 JSON にする。halo.move.clips.retarget の逆の計算。

素材は assets/motions/joined/<名前>.json に置く。作品では "motion": "<名前>" と書いて使う。
"""
import json
import re

import numpy as np
from scipy.spatial.transform import Rotation

from ..move import clips
from ..move.shape import of
from ..move.tools import between

MARK = "creature-mend"      # この道具が作った素材の印。印のある物だけ、同じ名前で作り直してよい


def check_name(name):
    if not re.fullmatch(r"[\w\-]{1,60}", name):
        raise ValueError("素材の名前は、文字・数字・_・- だけの60字以内にしてください")
    p = clips.path(name)
    if p.is_file() and json.loads(p.read_text("utf8")).get("made_by") != MARK:
        raise ValueError(f"{name} という素材がもうあります。別の名前にしてください")


def make(rig, D, P, touch, fps, name, title, source, hands=None, non_commercial=()):
    """1カット分の D (骨,F,3,3)・P (骨,F,3 骨格の単位) → 素材の辞書"""
    std = clips.load("P002")        # 休止姿勢と足の高さの決まりだけを借りる
    Q = clips.Q
    rest = {k: Q@np.array(v) for k, v in std["rest"].items()}
    H = lambda n: rig.H[rig.i[n]]
    k, drop, n = clips.leg_ratio(rig, std), of(rig).drop, D.shape[1]
    W, rot = {}, {}
    for h in std["bones"]:
        t = clips.MAP[h]
        g = D[rig.i[t]]
        base, sd = (t.split(".")+[""])[:2]
        key = {"Hand": "Forearm"}.get(base, base)
        if key in clips.SRC:        # 素材と体の、休止の腕・脚の向きの差を戻す
            side = "left" if sd == "L" else "right"
            x, y = clips.SRC[key].split()
            g = g@between(H(f"{clips.NEXT[key]}.{sd}")-H(f"{key}.{sd}"), rest[side+y]-rest[side+x]).T
        W[h] = Q.T@g@Q
        local = np.swapaxes(W[clips.PAR[h]], -1, -2)@W[h] if h in clips.PAR else W[h]
        q = Rotation.from_matrix(local).as_quat()
        s = np.sign((q[1:]*q[:-1]).sum(1))
        rot[h] = np.round(q*np.r_[1, np.cumprod(np.where(s == 0, 1, s))][:, None], 6).tolist()
    hips = (P[rig.i["Pelvis"]]-H("Pelvis")-[0, 0, drop])/k@Q
    foot, toe, contact = {}, {}, {}
    for s, sd in (("left", "L"), ("right", "R")):
        r0, h0 = rest[f"{s}Foot"], H(f"Foot.{sd}")+[0, 0, drop]
        at = (P[rig.i[f"Foot.{sd}"]]-h0)/k
        at = np.c_[at[:, :2]+r0[:2], at[:, 2]+std["ankle_height"]]
        foot[s] = np.round(at@Q, 6).tolist()
        toe[s] = np.round((at+np.einsum("fij,j->fi", D[rig.i[f"Foot.{sd}"]], rest[f"{s}Toes"]-r0))@Q, 6).tolist()
        contact[s] = np.asarray(touch[sd]).astype(int).tolist()
    return dict(version=2, id=name, name=title, category="11_直した動き", source=source, made_by=MARK, fps=float(fps), frames=n, hips_height=std["hips_height"],
                ankle_height=std["ankle_height"], toe_height=std["toe_height"], loop=dict(type="restart", delta=[0, 0, 0], blend=12, hold=10), bones=std["bones"],
                rest=std["rest"], hips_pos=np.round(hips, 6).tolist(), foot=foot, toe=toe, contact=contact, rot=rot, hands=hands or {}, non_commercial=sorted(non_commercial))


def write(m):
    check_name(m["id"])
    clips.JOINED.mkdir(parents=True, exist_ok=True)
    p = clips.JOINED/f"{m['id']}.json"
    t = p.with_suffix(".tmp")
    t.write_text(json.dumps(m, ensure_ascii=False, separators=(",", ":")), "utf8")
    t.replace(p)
    return p


def hands_of(shot, n, fps):
    """元の素材の手の形を、このカットのコマへ読み替える"""
    m = shot.get("motion")
    if not isinstance(m, str):
        return {}
    c = clips.load(m)
    h = c.get("hands") or {}
    t = np.arange(n)/fps+float(shot.get("motion_start", 0))
    f = clips.sampler(c, t, float(shot.get("speed", 1.)))[1]

    def one(v):
        v = dict(v)
        if isinstance(v.get("weight"), dict):
            v["weight"] = {s: np.round(np.interp(f, np.arange(len(w)), w), 3).tolist() for s, w in v["weight"].items()}
        return v
    return dict(mix=[one(v) for v in h["mix"]]) if h.get("mix") else one(h)
