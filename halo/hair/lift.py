# Copyright (c) 2026 Lida
"""上腕の花びらがたわむとき、袖の近くの髪にも横から押される形を付ける。"""
import numpy as np


def _ramp(t):
    u = np.clip(t, 0., 1.)
    return u * u * (3 - 2 * u)


class _Front:
    """袖が頬の横を通る間は横髪を前へ、耳の横を通る間は後ろ髪を後方へ逃がす。"""
    rear = ()  # 後ろ髪の補正がない版で保存した人物も読めるようにする。
    trim = ()

    def __init__(self, previous, sides, rear=(), trim=()):
        self.previous = previous
        self.sides = sides
        self.rear = rear
        self.trim = trim

    def __call__(self, rig, D):
        from ..core.geom import unit
        weights = dict(self.previous(rig, D))
        chest = D[rig.i["UpperChest"]].swapaxes(-1, -2)
        for side in ("L", "R"):
            if side not in self.sides and side not in self.rear and side not in self.trim: continue
            arm = rig.i["UpperArm." + side]
            axis = unit(rig.H[rig.i["Forearm." + side]] - rig.H[arm])
            direction = np.einsum("...ij,...j->...i", chest, D[arm] @ axis)
            x, z = direction[..., 0], direction[..., 2]
            # 前・上の成分の積は45度で最大。真上に近づくと従来の補正に戻す。
            amount = _ramp((2 * x * z - .43) / .29) * _ramp((x - .42) / .12)
            if side in self.sides and amount.any(): weights["Pose.arm_front_up." + side] = amount
            if side in self.trim:
                # 銀飾りが頬の高さに届く前に細い毛を動かすと、肌にめり込む。
                trim = amount * _ramp((z - .65) / .038)
                if trim.any(): weights["Pose.arm_trim." + side] = trim
            if side in self.rear:
                # 前から耳の横を通り、真上に抜けるまで。真横から上げた腕には効かせない。
                reach = _ramp((z - .84) / .09) * _ramp((.32 - x) / .13) * _ramp((x - .016) / .08)
                if reach.any(): weights["Pose.arm_reach." + side] = reach
        return weights


def attach(base, hair):
    sleeves = [p for p in base.parts.values() if getattr(p, "arm_fold", 0) > 0]
    if not sleeves: return
    rig = base.rig
    if not {"Head", "UpperArm.L", "UpperArm.R"} <= rig.i.keys(): return
    head = rig.H[rig.i["Head"]]
    width = (rig.H[rig.i["UpperArm.L"], 1] - rig.H[rig.i["UpperArm.R"], 1]) * .5
    if width <= 1e-6: return
    # 肩幅の半分を単位にする。挙上では耳の後ろも、前挙では横髪の毛先も対象。
    x, y, z = ((hair.V - head) / width).T
    high = _ramp((z + .48) / .48)
    front = _ramp((x - .42) / .35) * _ramp((z + 1.6) / .54)
    forward = np.maximum(front, high * _ramp((x + .2) / .58))
    side = np.abs(y) - .5
    fade = _ramp((1.53 - z) / .62) * _ramp((x + 1.3) / .55) * _ramp((1.6 - np.abs(y)) / .4)
    # 横髪の厚みの途中で移動量が急に変わると、内側の面が裏返る。
    lock = (_ramp((.72 - z) / .64) * _ramp((z + .84) / .61) * _ramp((x + .15) / .48)
            * _ramp((np.abs(y) - .22) / .36) * _ramp((1.5 - np.abs(y)) / .42))
    # 花冠に近い細い毛は前へ抜き、銀飾りに当たる外側の束は内へ寄せる。
    # 同じ方向に押すと、頬に沿う内側の束まで折れてしまう。
    edge = (_ramp((1.4 - np.abs(y)) / .32) * _ramp((.55 - z) / .22)
            * _ramp((z + .46) / .38) * _ramp((x + .13) / .25))
    fine = edge * _ramp((np.abs(y) - .46) / .24) * _ramp((.45 - x) / .24) * _ramp((.35 - z) / .23)
    outer = edge * _ramp((np.abs(y) - .73) / .16) * _ramp((.81 - x) / .38)
    back = (_ramp((.31 - x) / .47) * _ramp((x + 1.55) / .74) * _ramp((z + .69) / .50)
            * _ramp((.84 - z) / .54) * _ramp((np.abs(y) - .28) / .32) * _ramp((1.52 - np.abs(y)) / .44))
    use = np.flatnonzero((lock > 0) | (fine > 0) | (outer > 0) | (back > 0)
                         | ((side > 0) & (fade > 0) & ((high > 0) | (forward > 0))))
    if not len(use): return
    # 肌までの空きと中心線までの余裕の小さい方を超えない。頭皮に沿う根元は動かさない。
    from ..core.geom import Tree
    skin = Tree(base.face.V, base.face.T)
    q, face = skin.near(hair.V[use])
    # 最近面が切り替わる所でも距離が連続するように、法線は表裏の判定だけに使う。
    offset = hair.V[use] - q
    outside = (offset * skin.normal(face)).sum(1) > 0
    gap = np.linalg.norm(offset, axis=1) / width * outside
    room = np.maximum(gap - .05, 0.)
    a = np.maximum(side[use], 0.)
    push = room * a / np.sqrt(room**2 + a**2 + .07**2)
    push = width * fade[use] * push / np.sqrt(1 + (push / .4)**2)
    push *= _ramp((a + .05) / .275)
    # 頭上では、耳に沿う下側を残し、袖に当たる編み込みの上端だけ少し内側へ。
    braid = _ramp((z - .71) / .06) * _ramp((np.abs(y) - .87) / .09)
    sides, rear, trim = [], [], []
    for suffix, sign in (("L", 1), ("R", -1)):
        for pose, amount in (("arm_fwd95", .72 * forward), ("arm_up45", (.8 + .05 * braid) * high), ("arm_up100", .8 * high)):
            name = f"Pose.{pose}.{suffix}"
            if not any(name in p.keys for p in sleeves): continue
            move = amount[use] * push * (sign * y[use] > 0)
            if not move.any(): continue
            delta = np.zeros_like(hair.V, dtype=np.float32)
            delta[use, 1] = -sign * move
            if pose == "arm_fwd95":
                # 耳の横は持ち上がる袖に沿って斜め後ろへ。毛先は肩に押し込まない。
                slide = move * high[use]
                delta[use, 0] = -.75 * slide
                delta[use, 2] = .55 * slide
            hair.keys[name] = hair.keys.get(name, 0.) + delta
        if (not getattr(base, "_drive", None) or "UpperChest" not in rig.i
                or "Forearm." + suffix not in rig.i
                or not any("Pose.arm_fwd95." + suffix in p.keys for p in sleeves)):
            continue
        # 耳の後ろは頭側へ押すと肌に入る。根元を残し、肩幅に合わせて後ろへ流す。
        if any("Pose.arm_up100." + suffix in p.keys for p in sleeves):
            sweep = back[use] * _ramp((gap - .01) / .12) * (sign * y[use] > 0)
            if sweep.any():
                delta = np.zeros_like(hair.V, dtype=np.float32)
                delta[use, 0] = -.19 * width * sweep
                hair.keys["Pose.arm_reach." + suffix] = delta
                rear.append(suffix)
        # 耳の前の横髪だけを前・内・下へ流す。頭皮、頭頂、毛先へ向けて滑らかに弱める。
        free = width * _ramp((gap - .02) / .09) * (sign * y[use] > 0)
        if np.any(free * (fine[use] + outer[use])):
            delta = np.zeros_like(hair.V, dtype=np.float32)
            delta[use] = (free * fine[use])[:, None] * np.array([.074, -.045 * sign, -.037])
            delta[use, 1] -= .030 * sign * free * outer[use]
            hair.keys["Pose.arm_trim." + suffix] = delta
            trim.append(suffix)
        if not np.any(free * lock[use]): continue
        delta = np.zeros_like(hair.V, dtype=np.float32)
        delta[use] = (free * lock[use])[:, None] * np.array([.235, -.147 * sign, -.162])
        hair.keys["Pose.arm_front_up." + suffix] = delta
        sides.append(suffix)
    if sides or rear or trim: base._drive = _Front(base._drive, tuple(sides), tuple(rear), tuple(trim))
