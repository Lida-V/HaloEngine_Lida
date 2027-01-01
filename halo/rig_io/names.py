# Copyright (c) 2026 Lida
"""方式ごとの骨の名前。Halo の名前（standard.py）→ 相手の名前。

  vrm      VRM 1.0 の人型（VRMC_vrm の humanoid.md）
  unity    Unity の HumanBodyBones
  mixamo   Mixamo のリグ（mixamorig:）
  ue5      Unreal Engine 5 のマネキン（Manny / Quinn）
  ue4      Unreal Engine 4 のマネキン
UE の名前と親は、UE 5.9 に付属の SK_Mannequin から骨の表を読んで確かめた（docs/人物の書き出し.md）"""
import re
from . import standard as S

SIDE = {"L": "left", "R": "right"}
_vrm = {"Pelvis": "hips", "Spine": "spine", "Chest": "chest", "UpperChest": "upperChest", "Neck": "neck", "Head": "head"}
_limb = {"Shoulder": "Shoulder", "UpperArm": "UpperArm", "Forearm": "LowerArm", "Hand": "Hand", "UpperLeg": "UpperLeg", "LowerLeg": "LowerLeg", "Foot": "Foot", "Toes": "Toes"}
_seg = {"Thumb": ("Metacarpal", "Proximal", "Distal"), **{f: ("Proximal", "Intermediate", "Distal") for f in ("Index", "Middle", "Ring", "Little")}}
VRM = dict(_vrm) | {f"{n}.{s}": SIDE[s] + v for s in S.SIDES for n, v in _limb.items()} | {f"{f}{k}.{s}": f"{SIDE[s]}{f}{_seg[f][k - 1]}" for s in S.SIDES for f in S.FINGER for k in (1, 2, 3)}
VRM_REQUIRED = tuple(v for k, v in VRM.items() if k in ("Pelvis", "Spine", "Head") or k.split(".")[0] in ("UpperArm", "Forearm", "Hand", "UpperLeg", "LowerLeg", "Foot"))      # 15本
VRM_PARENT = {VRM[k]: (VRM[p] if p else None) for k, p in {**S.REQUIRED, **S.FINGERS}.items()} | {"leftEye": "head", "rightEye": "head", "jaw": "head"}
# Unity：親指だけ、VRM と1節ずれた名前（Proximal が付け根）
UNITY = {k: (v[0].upper() + v[1:]).replace("ThumbProximal", "ThumbIntermediate").replace("ThumbMetacarpal", "ThumbProximal") for k, v in VRM.items()}
UNITY_REQUIRED = tuple(UNITY[k] for k, v in VRM.items() if v in VRM_REQUIRED)
_mix = {"Shoulder": "Shoulder", "UpperArm": "Arm", "Forearm": "ForeArm", "Hand": "Hand", "UpperLeg": "UpLeg", "LowerLeg": "Leg", "Foot": "Foot", "Toes": "ToeBase"}
MIXAMO = {k: "mixamorig:" + v for k, v in ({"Pelvis": "Hips", "Spine": "Spine", "Chest": "Spine1", "UpperChest": "Spine2", "Neck": "Neck", "Head": "Head"} | {f"{n}.{s}": SIDE[s].capitalize() + v for s in S.SIDES for n, v in _mix.items()} | {f"{f}{k}.{s}": f"{SIDE[s].capitalize()}Hand{'Pinky' if f == 'Little' else f}{k}" for s in S.SIDES for f in S.FINGER for k in (1, 2, 3)}).items()}

_ue = {"Shoulder": "clavicle", "UpperArm": "upperarm", "Forearm": "lowerarm", "Hand": "hand", "UpperLeg": "thigh", "LowerLeg": "calf", "Foot": "foot", "Toes": "ball"}
_uf = {"Thumb": "thumb", "Index": "index", "Middle": "middle", "Ring": "ring", "Little": "pinky"}
_low = {"L": "l", "R": "r"}
_ue_limb = {f"{n}.{s}": f"{v}_{_low[s]}" for s in S.SIDES for n, v in _ue.items()} | {f"{f}{k}.{s}": f"{v}_0{k}_{_low[s]}" for s in S.SIDES for f, v in _uf.items() for k in (1, 2, 3)}
# ねじれの番号は、上腕・ももは付け根から 01→02、前腕・すねは先（手首・足首）の側が 01
_ue_twist = {f"{a}.{s}": f"{b}_{_low[s]}" for s in S.SIDES for a, b in (("UpperArmTwist1", "upperarm_twist_01"), ("UpperArmTwist2", "upperarm_twist_02"), ("ForearmTwist1", "lowerarm_twist_02"), ("ForearmTwist2", "lowerarm_twist_01"), ("UpperLegTwist1", "thigh_twist_01"), ("UpperLegTwist2", "thigh_twist_02"), ("ElbowBend", "lowerarm_bend"), ("KneeBend", "calf_bend"))}
UE5 = {"Root": "root", "Pelvis": "pelvis", "Spine": "spine_01", "Chest": "spine_03", "UpperChest": "spine_05", "Neck": "neck_01", "Head": "head"} | _ue_limb | _ue_twist
UE4 = {"Root": "root", "Pelvis": "pelvis", "Spine": "spine_01", "Chest": "spine_02", "UpperChest": "spine_03", "Neck": "neck_01", "Head": "head"} | _ue_limb | _ue_twist
# マネキンにあって Halo に無い骨。(名前, 親, 子, 子までの割合)：親と子の間に、重みなしで足す
UE5_BETWEEN = [("spine_02", "Spine", "Chest", .5), ("spine_04", "Chest", "UpperChest", .5), ("neck_02", "Neck", "Head", .5)] + [(f"{v}_metacarpal_{_low[s]}", f"Hand.{s}", f"{f}1.{s}", .35) for s in S.SIDES for f, v in _uf.items() if f != "Thumb"]
# ほかの骨の写し。(名前, 親, 写す骨)。IK の目標に使う
UE_IK = [("ik_foot_root", "root", None), ("ik_foot_l", "ik_foot_root", "Foot.L"), ("ik_foot_r", "ik_foot_root", "Foot.R"), ("ik_hand_root", "root", None), ("ik_hand_gun", "ik_hand_root", "Hand.R"), ("ik_hand_l", "ik_hand_gun", "Hand.L"), ("ik_hand_r", "ik_hand_gun", "Hand.R")]
# 形式ごとの、休止の手の向き。値は standard.hands と同じ（前腕を真横へ伸ばしたときの、手のひらの回り 0 下・90 前、親指が横から前へ開く角度、上がる角度）。
# (休止の腕, twist, thumb, thumb_up, 根拠)。None は、公式の文にも手元のファイルにも値が無い物
HANDS = {"halo": ("T字", 0., 41., -11., "実測：素体 lida_face・std_full*"), "vrm": ("T字", 0., 45., 0., "仕様：VRMC_vrm-1.0 の tpose.md（手のひらの面が -Y、親指は +X と +Z の間で水平）"),
         "ue5": ("Aポーズ、ひじが曲がり、指も軽く曲がる", 9., 33., -20., "実測：UE 5.9 付属の SK_Mannequin（161本）"), "ue4": ("Aポーズ、ひじが曲がり、指も軽く曲がる", 12., 37., -26., "実測：UE 5.9 付属の UE4 型の SK_Mannequin（68本）"),
         "unity": ("T字", None, None, None, "公式の手引きは「T字」とだけ書く。手の向きの決まりは見つからない"), "mixamo": ("T字", None, None, None, "公式の手引きを読めず、手元に実物も無い。未確認"), "booca": ("T字", 90., 20., 51., "実測：booca-all-sports の骨組み（コミット ba802ff8）")}
STYLE = {"halo": {}, "vrm": VRM, "unity": UNITY, "mixamo": MIXAMO, "ue5": UE5, "ue4": UE4}
KIND = {"髪": "hair", "スカート": "skirt", "布・飾り": "cloth", "羽": "wing", "軟体": "soft", "揺れ": "sway", "目": "eye", "あご": "jaw", "顔": "face", "操作": "ctrl", "補助": "helper", "ねじれ": "twist", "不明": "bone"}


def plain(name): return re.fullmatch(r"[A-Za-z0-9_.:\-|' ]+", name) is not None


def rename(bones, style="halo", chains=(), avoid=()):
    """Halo の骨の名前の列 → 相手の名前の列（英数字だけ、重複なし）。chains: 揺れの列（骨の名前の列の列）、avoid: 使わない名前（部品の名前。UE は大文字と小文字を区別しない）。
    mixamo では、追加の骨にも mixamorig: を付ける（1本でも付いていないと、UE は頭の文字を外せず、骨組みを見分けられない）"""
    if style not in STYLE: raise ValueError(f"骨の名前の方式 {style!r} はありません（使えるのは {', '.join(STYLE)}）")
    t = STYLE[style]; at = {b: (i, j) for i, c in enumerate(chains) for j, b in enumerate(c)}; used, out, count = {x.lower() for x in avoid}, [], {}; ue = style.startswith("ue")
    for n in bones:
        if n in t: q = t[n]
        elif plain(n) and not ue: q = n
        else:
            kind = KIND.get((S.extra(n, at) or S.Extra("不明")).kind, "bone")
            if n in at and not (kind == "soft" and plain(n)): q = f"{kind}_{at[n][0] + 1:02d}_{at[n][1] + 1}"
            elif plain(n): q = re.sub(r"[^a-z0-9_]+", "_", re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", n).lower())
            else: count[kind] = count.get(kind, 0) + 1; q = f"{kind}_{count[kind]:02d}{'_' + S.side(n) if S.side(n) else ''}"
        if style == "mixamo" and n not in t: q = "mixamorig:" + q
        k, r = q, 2
        while q.lower() in used and n not in t: q = f"{k}_{r}"; r += 1
        used.add(q.lower()); out.append(q)
    return out


def parts(names):
    """部品・材質・表情の名前 → 英数字だけの名前 {元: 新}。変えなくてよい物はそのまま。決まった骨の名前（head など）と同じ物は _mesh を付ける"""
    o, used, bone = {}, set(), {v.lower() for t in STYLE.values() for v in t.values()} | {n.lower().replace(".", "_") for n in S.MOTION}
    for i, n in enumerate(names):
        q = re.sub(r"[ |:.]+", "_", n) if plain(n) else f"part_{i + 1:02d}"
        if q.lower() in bone: q += "_mesh"
        k, r = q, 2
        while q.lower() in used: q = f"{k}_{r}"; r += 1
        used.add(q.lower()); o[n] = q
    return o


# ARKit の表情（52項目）。Halo の表情のキーは、この名前のまま
ARKIT = tuple("browDownLeft browDownRight browInnerUp browOuterUpLeft browOuterUpRight cheekPuff cheekSquintLeft cheekSquintRight eyeBlinkLeft eyeBlinkRight eyeLookDownLeft eyeLookDownRight eyeLookInLeft eyeLookInRight eyeLookOutLeft eyeLookOutRight eyeLookUpLeft eyeLookUpRight eyeSquintLeft eyeSquintRight eyeWideLeft eyeWideRight jawForward jawLeft jawOpen jawRight mouthClose mouthDimpleLeft mouthDimpleRight mouthFrownLeft mouthFrownRight mouthFunnel mouthLeft mouthLowerDownLeft mouthLowerDownRight mouthPressLeft mouthPressRight mouthPucker mouthRight mouthRollLower mouthRollUpper mouthShrugLower mouthShrugUpper mouthSmileLeft mouthSmileRight mouthStretchLeft mouthStretchRight mouthUpperUpLeft mouthUpperUpRight noseSneerLeft noseSneerRight tongueOut".split())
