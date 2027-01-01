# Copyright (c) 2026 Lida
"""骨の決まり（1か所）。動きのデータ・検証・書き出しは、この表を読む。文書は docs/骨の決まり.md。

  REQUIRED   体の22本 {名前: 親}。全部の人物が持つ
  FINGERS    指の30本 {名前: 親}。指を省いた人物では、指ごとに（3節まとめて）省いてよい
  hands(付け根) 休止の手のひらと親指の向き。HAND が Halo の決まり（手のひらが下、親指が斜め前）
  extra(名前) それ以外の骨の種類と、何の動きから決まるか。動きのデータには入れず、Halo が52本の動きから計算するか、揺れとして解く
  check(骨格) 決まりに合うかの照合。{"ok", "problems", "notes", …}

ほかの層を読み込まないので、どこからでも呼べる（from halo.rig_io import standard）"""
from dataclasses import dataclass, asdict

SIDES = ("L", "R")
TRUNK = {"Pelvis": None, "Spine": "Pelvis", "Chest": "Spine", "UpperChest": "Chest", "Neck": "UpperChest", "Head": "Neck"}
LIMB = {"Shoulder": "UpperChest", "UpperArm": "Shoulder", "Forearm": "UpperArm", "Hand": "Forearm", "UpperLeg": "Pelvis", "LowerLeg": "UpperLeg", "Foot": "LowerLeg", "Toes": "Foot"}
FINGER = ("Thumb", "Index", "Middle", "Ring", "Little")
_side = lambda n, s: n if n in TRUNK else f"{n}.{s}"
REQUIRED = dict(TRUNK) | {f"{n}.{s}": _side(p, s) for s in SIDES for n, p in LIMB.items()}      # 22本
FINGERS = {f"{f}{k}.{s}": f"Hand.{s}" if k == 1 else f"{f}{k - 1}.{s}" for s in SIDES for f in FINGER for k in (1, 2, 3)}      # 30本
MOTION = tuple(REQUIRED) + tuple(FINGERS)      # 動きのデータが持つ52本。この並びで書く
HAND = dict(twist=0., thumb=45.)      # 休止の手。twist 手のひらの回り（0 下、90 前）、thumb 親指が横から前へ開く角度。手と指の回転は、この向きからの差で渡す
ROOT = "Root"      # 足もとの原点。無くてもよい。動きのデータでは、体全体の移動は Pelvis の位置で持つ


@dataclass(frozen=True)
class Extra:
    """追加の骨。kind 種類、by 動きの元になる骨、share その割合、how 決まり方の説明、motion 52本の動きだけで決まるか"""
    kind: str
    by: tuple = ()
    share: float = None
    how: str = ""
    motion: bool = False
    parent: str = None      # あるべき親。決まっていないときは None
    def as_dict(s): return asdict(s)


def _twists():
    o = {}
    for s in SIDES:
        for limb, up in (("UpperArm", f"Shoulder.{s}"), ("UpperLeg", "Pelvis")):
            for k, f in ((1, 0.), (2, .5)): o[f"{limb}Twist{k}.{s}"] = Extra("ねじれ", (f"{limb}.{s}", up), f, f"{limb} の向き。付け根から見たひねりは {f:.0%} だけ", True, f"{limb}.{s}")
        for k, f in ((1, .36), (2, .72)): o[f"ForearmTwist{k}.{s}"] = Extra("ねじれ", (f"Hand.{s}", f"Forearm.{s}"), f, f"手首のひねりの {f:.0%}", True, f"Forearm.{s}")
        o[f"ElbowBend.{s}"] = Extra("補助", (f"Forearm.{s}", f"UpperArm.{s}"), .5, "ひじの曲げの半分", True, f"UpperArm.{s}"); o[f"KneeBend.{s}"] = Extra("補助", (f"LowerLeg.{s}", f"UpperLeg.{s}"), .5, "ひざの曲げの半分", True, f"UpperLeg.{s}")
    return o


HELPERS = _twists()      # 名前まで決まっている追加の骨（16本）。持っていない人物があってよい。書き出しは、ある物だけを出し、無い物を報告する
HARM = {"ForearmTwist": "手首をひねると、手首の近くだけがねじれて細くなる", "UpperArmTwist": "腕をひねると、肩がねじれて細くなる", "UpperLegTwist": "脚をひねると、股がねじれて細くなる", "ElbowBend": "深く曲げたひじが細くなる", "KneeBend": "深く曲げたひざが細くなる"}
# 名前の頭で見分ける追加の骨 (頭, 種類, 決まり方)。上から順に見る
PREFIX = (
    (("Eye.",), "目", "視線。向ける先か、視線の項目（eyeLook…）から決める"), (("Jaw",), "あご", "口の開き（jawOpen）から決める"),
    (("Hair", "Side.", "Ponytail"), "髪", "揺れとして解く"), (("Skirt", "Trail", "Hem"), "スカート", "揺れとして解く"), (("Sleeve", "Ribbon", "Cape", "Cloth", "Belt", "Tail", "Accessory", "Swing"), "布・飾り", "揺れとして解く"),
    (("Wing", "Quill", "Feather"), "羽", "開閉の設定か、揺れとして解く"), (("Breast", "Bust", "Hip_", "Soft"), "軟体", "体の動きに遅れて揺れる"),
    (("CTRL",), "操作", "人が動かすつまみ。形は持たない"), (("Brow", "Lid", "Lash", "Lip", "Mouth", "Cheek", "Nose", "Nostril", "Teeth", "Tongue", "EyeCorner", "EyeTrack"), "顔", "表情の項目から決める"),
    (("Axilla",), "補助", "わきの形を保つ。作った側の決まりで動かす"))


def side(name): return name[-1] if name[-2:] in (".L", ".R") else ""
def mirror(name): return name[:-1] + {"L": "R", "R": "L"}[name[-1]] if side(name) else name


def extra(name, sway=()):
    """追加の骨の種類。sway: 揺れの列に入っている骨の名前（分かるとき）。22本・30本・原点の骨では None"""
    if name in REQUIRED or name in FINGERS or name == ROOT: return None
    if name in HELPERS: return HELPERS[name]
    for heads, kind, how in PREFIX:
        if name.startswith(heads): return Extra(kind, how=how)
    return Extra("揺れ", how="揺れとして解く") if name in sway else Extra("不明", how="何の動きから決まるかが、決まりに無い")


def lacking(names):
    """決まりにあって、この人物に無い骨 → [(骨の名前の列, 起きること)]。無くてよい物だけ（必須の骨の不足は check の problems）"""
    names = set(names); o = [(L, w) for k, w in HARM.items() if (L := [n for n in HELPERS if n.startswith(k) and n not in names])]
    if L := [f"{f}.{s}" for f in FINGER for s in SIDES if f"{f}1.{s}" not in names]: o.append((L, "その指は動かない。形は、付いている骨と一緒に動く"))
    return o


def hands(at):
    """休止の手の向き。at {名前: 付け根の位置（前・左・上）} → {側: {palm (前, 外, 上), twist, thumb, thumb_up}}。手か指が無い側は入らない。
    twist     前腕を真横へ伸ばしたときの、手のひらの回り（度）。0 下、90 前、-90 後ろ
    thumb     同じ姿勢で、親指が横（指の向き）から前へ開く角度（度）。thumb_up は水平から上へ上がる角度。親指が無ければ None"""
    import numpy as np
    u = lambda v: np.asarray(v, float) / np.linalg.norm(v); o = {}
    for s, k in (("L", 1.), ("R", -1.)):
        row = [np.asarray(at[f"{f}1.{s}"], float) for f in FINGER[1:] if f"{f}1.{s}" in at]
        if len(row) < 2 or f"Forearm.{s}" not in at or f"Hand.{s}" not in at: continue
        a = u(np.asarray(at[f"Hand.{s}"], float) - at[f"Forearm.{s}"]); palm = u(np.cross(row[-1] - row[0], np.mean(row, 0) - at[f"Hand.{s}"]) * k); w = np.array([0, k, 0.]); c = np.cross(a, w); K = np.array([[0, -c[2], c[1]], [c[2], 0, -c[0]], [-c[1], c[0], 0]]); R = np.eye(3) + K + K @ K / max(1 + a @ w, 1e-9); p = R @ palm; q = dict(palm=[round(float(x), 3) for x in palm * [1, k, 1]], twist=round(float(np.degrees(np.arctan2(p[0], -p[2]))), 1), thumb=None, thumb_up=None)
        if f"Thumb1.{s}" in at and f"Thumb3.{s}" in at: t = R @ u(np.asarray(at[f"Thumb3.{s}"], float) - at[f"Thumb1.{s}"]); q |= dict(thumb=round(float(np.degrees(np.arctan2(t[0], t[1] * k))), 1), thumb_up=round(float(np.degrees(np.arcsin(np.clip(t[2], -1, 1)))), 1))
        o[s] = q
    return o


def table():
    """表の全部を、JSON に書ける形で返す"""
    return dict(required=dict(REQUIRED), fingers=dict(FINGERS), motion=list(MOTION), hand=dict(HAND), helpers={k: v.as_dict() for k, v in HELPERS.items()}, prefix=[dict(heads=list(a), kind=b, how=c) for a, b, c in PREFIX])


def _read(rig):
    """Rig か {名前: {"parent": …, "head": …}} → {名前: (親, 付け根)}"""
    b = getattr(rig, "b", rig); return {n: (v.get("parent"), v.get("head")) for n, v in b.items()}


def check(rig, sway=()):
    """決まりとの照合。problems があると、動きのデータを渡せない。notes は、動くが見た目が落ちる物・人が確かめる物。
    lacks: 決まりにあって持っていない追加の骨"""
    import numpy as np
    B = _read(rig); bad, note = [], []
    def up(n):
        """追加の骨を飛ばした親"""
        p = B[n][0]
        while p is not None and p not in REQUIRED and p not in FINGERS and p in B: p = B[p][0]
        return p
    for n, p in REQUIRED.items():
        if n not in B: bad.append(dict(bone=n, reason="必須の骨が無い")); continue
        if up(n) != p: bad.append(dict(bone=n, reason="親が違う", want=p, got=up(n)))
        elif B[n][0] not in (p, None) and not (p is None and B[n][0] == ROOT): note.append(dict(bone=n, reason="必須の骨の間に、別の骨がはさまっている", bone_between=B[n][0]))
    fingers = {}
    for s in SIDES:
        for f in FINGER:
            has = [k for k in (1, 2, 3) if f"{f}{k}.{s}" in B]; fingers[f"{f}.{s}"] = len(has)
            if has and len(has) < 3: bad.append(dict(bone=f"{f}.{s}", reason="指の節が3つそろっていない（省くときは、指ごとまとめて）", got=has))
            for k in has:
                n = f"{f}{k}.{s}"
                if up(n) != FINGERS[n]: bad.append(dict(bone=n, reason="親が違う", want=FINGERS[n], got=up(n)))
    for f in FINGER:
        if fingers[f"{f}.L"] != fingers[f"{f}.R"]: note.append(dict(bone=f, reason="左右で指の節の数が違う"))
    H = {n: np.asarray(h, float) for n, (_, h) in B.items() if h is not None}
    for n in LIMB:
        l, r = f"{n}.L", f"{n}.R"
        if l in H and r in H and H[l][1] <= H[r][1]: bad.append(dict(bone=n, reason="左右が逆（骨格の座標の左は +Y）"))
    for n, p in {**REQUIRED, **FINGERS}.items():
        if n in H and p in H and np.linalg.norm(H[n] - H[p]) < 1e-5: bad.append(dict(bone=n, reason="親と同じ場所にある"))
    kinds, unknown = {}, []
    for n in B:
        e = extra(n, sway)
        if e is None: continue
        kinds.setdefault(e.kind, []).append(n)
        if e.kind == "不明": unknown.append(n)
        if e.parent and up(n) != e.parent: note.append(dict(bone=n, reason="追加の骨の親が決まりと違う", want=e.parent, got=up(n)))
    core = set(REQUIRED) | set(FINGERS) | {ROOT}; stray = [n for n in B if n not in core and up(n) not in set(core) - {ROOT}]
    if stray: bad.append(dict(bone="・".join(stray[:6]) + ("…" if len(stray) > 6 else ""), reason=f"追加の骨 {len(stray)}本が、必須の骨につながっていない"))
    hand = hands(H)
    for s, q in hand.items():
        if abs(q["twist"] - HAND["twist"]) > 45: bad.append(dict(bone=f"Hand.{s}", reason="休止の手のひらの向きが違う。このまま動きを当てると手がねじれる", want="下", got=f"下から前へ {q['twist']:.0f}度"))
        elif abs(q["twist"] - HAND["twist"]) > 15: note.append(dict(bone=f"Hand.{s}", reason=f"休止の手のひらが、真下から {q['twist']:.0f}度 回っている"))
    if unknown: note.append(dict(bone="・".join(unknown[:6]) + ("…" if len(unknown) > 6 else ""), reason=f"種類の分からない追加の骨 {len(unknown)}本"))
    lacks = [n for n in HELPERS if n not in B]
    for L, w in lacking(B): note.append(dict(bone="・".join(L), reason=("追加の骨が無い。" if L[0] in HELPERS else "指の骨が無い（省いてよい）。") + w))
    return dict(ok=not bad, bones=len(B), required=sum(n in B for n in REQUIRED), fingers=sum(n in B for n in FINGERS), extra={k: len(v) for k, v in kinds.items()}, extra_bones=kinds, hand=hand, lacks=lacks, problems=bad, notes=note)


def drive(rig, D):
    """52本の動きから決まる追加の骨（ねじれ・補助）を計算して D に書く。D (骨,F,3,3) は休止からの世界の回転。
    core.rig.Rig.fk と body.rig.BodyRig.fk が行う計算と同じ物を、決まりの表だけから行う（合っているかは tests/rig_io_check.py の「追加の骨」）"""
    import numpy as np
    from ..body.rig import rot, swing_twist
    from ..core.geom import unit
    T = lambda R: np.swapaxes(R, -1, -2)
    for n, e in HELPERS.items():
        if n not in rig.i: continue
        a, b = (rig.i[x] for x in e.by)
        if e.kind == "補助":
            M = D[a] + D[b]; U, _, V = np.linalg.svd(M); U[..., :, 2] *= np.sign(np.linalg.det(U @ V))[..., None]; D[rig.i[n]] = U @ V
        elif n.startswith("Forearm"): ax = unit(rig.T[b] - rig.H[b]); _, t = swing_twist(T(D[b]) @ D[a], ax); D[rig.i[n]] = D[b] @ rot(ax, np.degrees(t * e.share))
        else: ax = unit(rig.T[a] - rig.H[a]); S, t = swing_twist(T(D[b]) @ D[a], ax); D[rig.i[n]] = D[b] @ S @ rot(ax, np.degrees(t * e.share))
    return D
