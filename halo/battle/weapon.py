# Copyright (c) 2026 Lida
"""剣を人物へ持たせる。手の骨の子に「Weapon」の骨を1本足し、剣を部品として付けるので、描画・2人目・GLB・交差の検査は体と同じ道を通る。"""
import base64
import io
import json

import numpy as np

from ..core.geom import ROOT, Material, Part
from ..move.sword import hand
from ..move.tools import *

BONE, PART, HIDE = "Weapon", "Weapon.Sword", "AFXF_NoWeapon"
BLADE = .18, .82            # 刃の始まりと切先。柄の中心から m（腕の長さ .419 m の体）
HALF = .011                 # 刃の厚みの半分 m
KG = 1.1                    # 剣の重さ kg【仮】。両手で使う剣の実物は 1.1〜1.8 kg ほど
MIDDLE = .20                # 柄の中心から重心まで m（腕の長さ .419 m の体）【仮】


def size(rig):
    """体に合わせた剣の倍率（骨格の単位）。腕の長さの比で決める"""
    H = lambda n, s: rig.H[rig.i[f"{n}.{s}"]]
    ln = np.mean([np.linalg.norm(H("Forearm", s)-H("UpperArm", s))+np.linalg.norm(H("Hand", s)-H("Forearm", s)) for s in "LR"])
    return float(ln/.419)


def attach(base):
    """骨と剣を足す → 部品。2回目は、前に足した物を返す"""
    if PART in base.parts:
        return base.parts[PART]
    from PIL import Image
    rig = base.rig
    g, k = hand(rig, "R"), size(rig)
    at = rig.H[rig.i["Hand.R"]]+g["off"]
    b0, s0 = g["th"], unit(g["f"])
    old = list(rig.names)
    rig.b[BONE] = dict(head=at.tolist(), tail=(at+b0*BLADE[1]*k).tolist(), parent="Hand.R")
    rig.refresh(old)
    j = json.loads((ROOT/"assets/motions/PROP_sword.json").read_text("utf8"))
    raw = lambda key: base64.b64decode(j[key])
    V = np.frombuffer(raw("pos"), "<f4").reshape(-1, 3).astype(float)
    T = np.frombuffer(raw("idx"), "<u4" if len(raw("idx")) == j["tris"]*12 else "<u2").reshape(-1, 3)
    V = V*[1, 1, 1]
    V = at+(V[:, :1]*np.cross(b0, s0)+V[:, 1:2]*b0+V[:, 2:]*s0)*k
    img = np.asarray(Image.open(io.BytesIO(raw("tex"))).convert("RGB"))
    m = Material(name="Weapon.Sword", color=(1., 1., 1.), role="metal", texture=img, gloss=.35, rough=.28, metal=.6)
    m.kind = "metal"
    p = Part(PART, V, T.astype(np.int64), [m], uv=np.frombuffer(raw("uv"), "<f4").reshape(-1, 2).astype(float), W={BONE: np.ones(len(V))})
    p.keys[HIDE] = at-V         # 素手の人では、柄の中心へ縮めて消す
    base.parts[PART] = p
    return p


def turn(rig, blade, side):
    """刃の向きと、刃の幅の向き → 武器の骨の回転"""
    g = hand(rig, "R")
    return frame(blade, side)@frame(g["th"], g["f"]).T


def axis(rig, D, P, k):
    """剣の (柄の中心, 刃の向き, 幅の向き)。位置は m、骨格軸"""
    g, i = hand(rig, "R"), rig.i[BONE]
    return P[i]*k, mv(D[i], np.broadcast_to(g["th"], P[i].shape)), mv(D[i], np.broadcast_to(unit(g["f"]), P[i].shape))
