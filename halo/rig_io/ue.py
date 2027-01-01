# Copyright (c) 2026 Lida
"""Unreal Engine 向け。マネキン（UE5 の SK_Mannequin、または UE4）と同じ骨の名前・階層・軸・Aポーズで、FBX を書く。

    ue.save("SK_Lida.fbx", figure, base, kind="ue5")

- 骨の名前と親は names.py の UE5・UE4。Halo に無い骨（spine_02・neck_02・index_metacarpal_l など）は、重みなしで間に足し、親に付いて動く。ik_foot_l などは、足・手の写し
- 軸は frames()。UE 5.9 付属のマネキンの休止の姿勢を読んで決めた規則で、位置だけから作る
- ファイルは正面 −Y・上 +Z・cm。UE の取り込み（ConvertScene）の目標と同じ向きなので、root に回転が付かない
- 補正（Pose.*）とねじれは、動きの中ではコマごとの値で入れる。UE の中で動かすときの決まりは、同じ名前の .json に書く"""
import json
import os
from pathlib import Path

import numpy as np

from ..core.geom import unit
from . import fbx, names as K, rest, standard as S

U = np.array([[0, 1., 0], [1, 0, 0], [0, 0, 1]])      # 骨格の座標（正面 +X・左 +Y・上 +Z）→ UE の座標（正面 +Y・左 +X・上 +Z。左手系）
FLIP = np.diag([1., -1, 1])      # UE の座標 ⇔ ファイルの座標（正面 −Y・左 +X・上 +Z）
THUMB = unit([.70, -.30, .65])      # 親指の爪の向き（左、T字、骨格の座標）


def basis(x, y=None, z=None):
    """UE の座標の軸 (3,3)（列が X Y Z）。x と、y か z のどちらか（x に直角へそろえる）。UE は左手系だが、数の上では Z = X×Y"""
    x = unit(np.asarray(x, float))
    if y is not None: y = np.asarray(y, float); y = unit(y - (y @ x) * x); return np.stack([x, y, np.cross(x, y)], 1)
    z = np.asarray(z, float); z = unit(z - (z @ x) * x); return np.stack([x, np.cross(z, x), z], 1)


def frames(at, hinge, dorsal, nail, last):
    """マネキンの軸の規則。at {UE の骨の名前: 位置（UE の座標）} → {名前: 軸 (3,3)}。
    背骨・首・頭   X 先の骨へ、Y 正面                 鎖骨    X 先へ、Y 正面
    上腕・前腕     X 先へ、Z ひじの軸（曲がる側が +Y）  手・指   X 先へ、Y 手の甲の側
    もも・すね     X 先の逆（上）、Y 正面              足      X 真上、Y つま先の側      つま先 X 正面、Y 真下
    右は、左の鏡を3軸とも逆にする。hinge・dorsal・nail {側: 向き}、last {名前: 先の向き}（先の骨が無いとき）"""
    o, up, front, m = {}, np.array([0, 0, 1.]), np.array([0, 1., 0]), np.array([-1., 1, 1]); chain = [n for n in ("pelvis", "spine_01", "spine_02", "spine_03", "spine_04", "spine_05", "neck_01", "neck_02", "head") if n in at]
    for a, b in zip(chain, chain[1:]): o[a] = basis(at[b] - at[a], y=front)
    if chain: o[chain[-1]] = basis(up, y=front)
    for s, k in (("l", np.ones(3)), ("r", m)):
        p = {n[:-2]: v * k for n, v in at.items() if n.endswith("_" + s)}; g = {}; to = lambda a, b: p[b] - p[a]; h, d, t = (np.asarray(x[s], float) * k for x in (hinge, dorsal, nail)); h = h if h[2] > 0 else -h
        if "clavicle" in p: g["clavicle"] = basis(to("clavicle", "upperarm"), y=front)
        if "upperarm" in p: g["upperarm"] = basis(to("upperarm", "lowerarm"), z=h); g["lowerarm"] = basis(to("lowerarm", "hand"), z=h)
        knuckle = next((n for n in ("middle_01", "index_01", "ring_01", "pinky_01") if n in p), None)
        if "hand" in p: g["hand"] = basis(to("hand", knuckle) if knuckle else to("lowerarm", "hand"), y=d)
        for f in ("thumb", "index", "middle", "ring", "pinky"):
            row = [n for n in (f"{f}_metacarpal", f"{f}_01", f"{f}_02", f"{f}_03") if n in p]
            for i, n in enumerate(row): g[n] = basis(to(n, row[i + 1]) if i + 1 < len(row) else np.asarray(last[f"{n}_{s}"], float) * k, y=t if f == "thumb" else d)
        if "thigh" in p: g["thigh"] = basis(-to("thigh", "calf"), y=front); g["calf"] = basis(-to("calf", "foot"), y=front)
        if "foot" in p and "ball" in p: v = to("foot", "ball") * [1, 1, 0]; g["foot"] = basis(up, y=v); g["ball"] = basis(v, y=-up)
        for n in ("upperarm_twist_01", "upperarm_twist_02", "lowerarm_twist_01", "lowerarm_twist_02", "thigh_twist_01", "thigh_twist_02", "calf_twist_01", "calf_twist_02"):
            if n in p: g[n] = g[n.split("_twist")[0]]
        for n, q in (("lowerarm_bend", "upperarm"), ("calf_bend", "thigh")):
            if n in p and q in g: g[n] = g[q]
        for n, F in g.items(): o[f"{n}_{s}"] = F if s == "l" else -(F * m[:, None])
    return o


def _add(q, name, parent, H, copy=None):
    """骨を1本足す。copy: 写す骨の番号。省くと親に付いて動く"""
    q.bones.append(name); q.parent = np.append(q.parent, parent); q.H = np.vstack([q.H, H]); q.T = np.vstack([q.T, H]); k = copy if copy is not None else parent
    for c in q.clips:
        D = c.D[k] if k >= 0 else np.tile(np.eye(3), (c.D.shape[1], 1, 1)); P = np.einsum("fij,j->fi", D, H - (q.H[k] if k >= 0 else 0)) + (c.P[k] if k >= 0 else 0); c.D, c.P = np.concatenate([c.D, D[None]]), np.concatenate([c.P, P[None]])
    return len(q.bones) - 1


def adapt(f, base, kind="ue5", deg=40.):
    """Halo の人物 → (マネキンの骨組みの Figure, 骨の名前, 軸 (骨,3,3) UE の座標, 補正の量を決める関数)。人物が Root を持たないときは足す"""
    if kind not in ("ue5", "ue4"): raise ValueError(f"kind は ue5 か ue4 です（{kind!r}）")
    q = rest.arms(f, base, deg); amount, R0 = q.fix, q.rest_pose; q = rest.floor(q); q.notes = list(f.notes)
    if deg > 0 and not any(n in f.i for n in S.HELPERS if n.startswith("UpperArmTwist")): q.note("腕をひねったときの肩の形", "ねじれの骨が無い体を Aポーズへ付け替えると、腕をひねったとき肩とわきの面が元とずれる（エリースで、30度で最大8mm、60度で最大14mm）", "--arms 0 を付けると T字のまま書き、ずれは無くなる。そのときは IK Retargeter の側で、腕を下げた姿勢に合わせる")
    if S.ROOT not in q.bones: r = _add(q, S.ROOT, -1, np.zeros(3)); q.parent[:r][q.parent[:r] < 0] = r
    n0 = len(q.bones); i = q.i; names = K.rename(q.bones, kind, [[q.bones[k] for k in c["bones"]] for c in q.chains], K.parts([m.name for m in q.meshes]).values())
    for n, a, b, t in K.UE5_BETWEEN if kind == "ue5" else ():
        if a not in i or b not in i: continue
        k = _add(q, n, i[a], q.H[i[a]] * (1 - t) + q.H[i[b]] * t); names.append(n); c = i[b]
        if q.parent[c] == i[a]: q.parent[c] = k
    at = {n: k for k, n in enumerate(names)}
    for n, p, src in K.UE_IK:
        if src is not None and src not in i: continue
        k = _add(q, n, at[p], q.H[i[src]] if src else np.zeros(3), i[src] if src else at["root"]); names.append(n); at[n] = k
    # 軸：T字での向きを、Aポーズの回転で回す
    X = {n: U @ q.H[k] for n, k in at.items()}; turn = lambda b, v: U @ (R0["D"][i[b]] @ np.asarray(v, float)); side = {"l": "L", "r": "R"}; my = np.array([1., -1, 1]); hinge = {s: turn(f"UpperArm.{c}", [0, 0, 1.]) for s, c in side.items()}; dorsal = {s: turn(f"Hand.{c}", [0, 0, 1.]) for s, c in side.items()}; nail = {s: turn(f"Hand.{c}", THUMB * (1 if s == "l" else my)) for s, c in side.items()}; last = {names[k]: U @ (q.T[k] - q.H[k]) for k in range(n0)}
    F = frames(X, hinge, dorsal, nail, last); axis = np.tile(np.eye(3), (len(names), 1, 1))
    for k, n in enumerate(names):
        if n in F: axis[k] = F[n]
        elif k < n0 and n != "root" and np.linalg.norm(q.T[k] - q.H[k]) > 1e-5: v = U @ (q.T[k] - q.H[k]); axis[k] = basis(v, y=[0, 1., 0] if abs(unit(v)[1]) < .95 else [0, 0, 1.])      # 揺れの骨など：X が骨の向き
    for n, p, src in K.UE_IK:
        if n in at and src: axis[at[n]] = axis[i[src]]
    return q, names, axis, amount


def _aim(p, table):
    """補正の見本の曲げ軸。前と横の間でだけ効く股の補正（mix）は、いちばん効く斜めの向きにする"""
    if "mix" not in p: return p
    m = p["mix"][1]; return p | dict(axis=np.sqrt(1 - m) * table["hip_fwd90"]["axis"] + np.sqrt(m) * table["hip_out45"]["axis"])


HOW = "見本の点 local には、values の量をそのまま使う。1 にそろえない（補正は、その向きでの実際の量で割って作ってあるので、0.75 の物を 1 にすると約1.3倍動きすぎる）。combined の min_of は、左右の小さい方の値をそのまま使う"


def rules(d, morphs=()):
    """.json の補正の決まりの検査。合わない所の一覧（空なら合格）。morphs: ファイルにあるモーフの名前"""
    e = [f"{x['morph']}: 見本の向きで、自分の量が {x['values'].get(x['morph'], 0.):.2f}（ほぼ 1 のはず）" for x in d["morphs"] if x["values"].get(x["morph"], 0.) < .7]      # 斜めに深く曲げた股は、骨が曲げ軸と直角でないので 0.75 まで下がる
    known = {x["morph"] for x in d["morphs"] + d["combined"]}
    return e + [f"{m}: 決まりに載っていない" for m in morphs if m.startswith("Pose_") and m not in known]


def drivers(f, q, names, axis, base, kind, deg, amount):
    """UE の中で動かすときの決まり（補正のモーフ・ねじれ・補助・揺れ）を、JSON に書ける形で返す。
    morphs: その骨が、親に対してこの向き（local、UE の四元数 x y z w）になったとき、モーフがほぼ 1。values は、同じ向きで効いている、同じ骨のモーフ全部の量（重ねて効く補正がある）。Pose Driver（回転の補間）の見本の点には、local と values を組で使う。
    combined: 左右の両方で決まる物（min_of：左右の小さい方）と、決まりを書けない物"""
    from scipy.spatial.transform import Rotation
    from ..body import fix
    i = q.i; back = q.rest_pose["D"]; quat = lambda M: [round(float(x), 6) for x in Rotation.from_matrix(M).as_quat()]; have = set(q.morph_names()); key = K.parts(q.morph_names()); W = lambda D, k: U @ D @ U.T @ axis[k]; no = back.shape[0]
    def loc(D, k): p = int(q.parent[k]); p = p if p < no else int(q.parent[p]); return quat(W(D[p] @ back[p].T, p).T @ W(D[k] @ back[k].T, k))
    T = np.tile(np.eye(3), (no, 1, 1)); morphs, table = [], fix.poses() | fix.more(base.rig); host = lambda k: "UpperArm" if k.startswith(("Pose.arm_t.", rest.ARM_X)) else table.get(k[5:-2], {}).get("bone"); vals = lambda D, bone, s: {key[k]: round(float(np.ravel(v)[0]), 4) for k, v in sorted(amount(D[:, None]).items()) if k in key and k.endswith("." + s) and host(k) == bone and abs(np.ravel(v)[0]) > 1e-3}
    for n, p in table.items():
        for s in S.SIDES:
            m = f"{n}.{s}" if n.startswith("Pose.") else f"Pose.{n}.{s}"
            if m not in have: continue
            G = fix.pose_G(base.rig, _aim(p, table), side=s); D = base.rig.fk(G, np.zeros((1, 3)))[0][:, 0]; k = i[f"{p['bone']}.{s}"]; morphs.append(dict(morph=key[m], bone=names[k], parent=names[int(q.parent[k])], degrees=float(p["deg"]), local=loc(D, k), values=vals(D, p["bone"], s), group=p["group"]))
    for s in S.SIDES:
        if f"{rest.ARM_T}.{s}" in have: k = i[f"UpperArm.{s}"]; morphs.append(dict(morph=key[f"{rest.ARM_T}.{s}"], bone=names[k], parent=names[int(q.parent[k])], degrees=0., local=loc(T, k), values=vals(np.tile(np.eye(3), (len(base.rig.names), 1, 1)), "UpperArm", s), group="arm_t"))
    for n, (ax, deg_) in (rest.BARE | rest.MORE).items():
        for s in S.SIDES:
            m = f"{rest.ARM_X}{n}.{s}"
            if m in have: k = i[f"UpperArm.{s}"]; D = base.rig.fk({f"UpperArm.{s}": rest._rot(unit(np.asarray(ax, float)) * ([1, 1, 1] if s == "L" else [-1, 1, -1]), deg_[1])[None]}, np.zeros((1, 3)))[0][:, 0]; morphs.append(dict(morph=key[m], bone=names[k], parent=names[int(q.parent[k])], degrees=float(deg_[1]), local=loc(D, k), values=vals(D, "UpperArm", s), group="arm_x", added=True))
    done = {x["morph"] for x in morphs}; other = [dict(morph=key[m], min_of=[key[m[:-2] + s] for s in S.SIDES]) if m.endswith(".LR") and key.get(m[:-2] + "L") in done else dict(morph=key[m], how="動きの中のコマごとの値だけ。UE で動かす決まりは無い") for m in sorted(have) if m.startswith("Pose.") and key[m] not in done]
    helper = [dict(bone=names[i[n]], source=names[i[e.by[0]]], reference=names[i[e.by[1]]], share=e.share, kind="twist" if e.kind == "ねじれ" else "half", how=e.how) for n, e in S.HELPERS.items() if n in i]; spring = [dict(kind=c["kind"], bones=[names[k] for k in c["bones"]], **{k: round(float(v), 4) for k, v in c["feel"].items()}) for c in q.chains]; hit = [dict(bone=names[c["bone"]], a_cm=[round(float(x), 3) for x in U @ (c["a"] - q.H[c["bone"]]) * 100], b_cm=[round(float(x), 3) for x in U @ (c["b"] - q.H[c["bone"]]) * 100], radius_cm=round(float(c["r"] * 100), 3), to=c["to"]) for c in q.colliders]
    return dict(kind=kind, a_pose_degrees=deg, quaternion="UE のコンポーネント空間（左手系）の回転を、数のまま x y z w で書いた物", how=HOW, morphs=sorted(morphs, key=lambda x: x["morph"]), combined=other, helpers=helper, springs=spring, colliders=hit, retarget=retarget(names, kind))


def retarget(bones, kind):
    """IK Rig・IK Retargeter へ渡す骨の列。UE 5.9 の IK Rig が、マネキンの骨組みを自動で見分けるときの表（IKRigAutoCharacterizer.cpp）と同じ骨・同じ分け方。
    無い指は入れない。名前がそろっているので、UE では IK Rig の自動の割り当てが、この列と同じ物を作る見込み（実物の UE では未確認）"""
    has = set(bones); five = kind == "ue5"; L = [("Spine", "spine_01", "spine_05" if five else "spine_03"), ("Neck", "neck_01", "neck_02" if five else "neck_01"), ("Head", "head", "head")]
    for w, s in (("Left", "l"), ("Right", "r")):
        L += [(f"{w}Leg", f"thigh_{s}", f"foot_{s}"), (f"{w}Foot", f"ball_{s}", f"ball_{s}"), (f"{w}Clavicle", f"clavicle_{s}", f"clavicle_{s}"), (f"{w}Arm", f"upperarm_{s}", f"hand_{s}")]
        if five: L += [(f"{w}{f.capitalize()}Metacarpal", f"{f}_metacarpal_{s}", f"{f}_metacarpal_{s}") for f in ("index", "middle", "ring", "pinky")]
        L += [(f"{w}{f.capitalize()}", f"{f}_01_{s}", f"{f}_03_{s}") for f in ("thumb", "index", "middle", "ring", "pinky")]
    return dict(root="root", pelvis="pelvis", chains=[dict(name=n, start=a, end=b) for n, a, b in L if a in has and b in has], missing=[n for n, a, b in L if a not in has or b not in has])


def template_score(bones, parents, template):
    """UE の IK Rig の自動の見分けと同じ数え方（FAbstractHierarchy::Compare）→ (名前と親の両方が合う骨の数, ひな形のうち見つかった割合)。
    bones・parents {骨: 親}、template {骨: 親}。頭にそろって付く文字（mixamorig: など）は、UE と同じく先に外す"""
    def clean(t): k = len(os.path.commonprefix(sorted(t))); return {n[k:].lower(): (p[k:].lower() if p else None) for n, p in t.items()}
    a, b = clean({n: parents[n] for n in bones}), clean(template); have = [n for n in b if n in a]; same = [n for n in have if a[n] == b[n]]; return len(same), (len(have) / len(b) + (len(b) - (len(have) - len(same))) / len(b)) / 2


def save(path, f, base, kind="ue5", deg=40., *, title=None):
    """FBX と、同じ名前の .json（補正・ねじれ・揺れの決まり）を書く"""
    q, names, axis, amount = adapt(f, base, kind, deg); file = np.einsum("ij,bjk,kl->bil", FLIP, axis, FLIP); r = fbx.save(path, q, up="z", frames=file, bones=names, title=title); d = drivers(f, q, names, axis, base, kind, deg, amount); j = Path(path).with_suffix(".json"); j.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf8")
    q.note("モーフを骨の角度で動かす仕組み", "FBX には決まりが無い", f"動きの中ではコマごとの値で入れた。UE で動かす決まりは {j.name}"); return r | dict(kind=kind, drivers=str(j), added=[n for n in names if n not in K.UE5.values() and (n in {x[0] for x in K.UE5_BETWEEN} or n.startswith("ik_"))], lift_m=round(q.lift, 4), notes=q.notes, _figure=q, _axis=axis, _amount=amount, _names=names)


def imported(M):
    """ファイルの 4×4（正面 −Y・上 +Z、cm）→ UE の取り込み後の (位置, 軸)。UE 5.9 の FFbxDataConverter と同じ、Y の反転"""
    return FLIP @ M[:3, 3], FLIP @ M[:3, :3] @ FLIP


def check(v, kind="ue5", deg=40.):
    """読み戻した FBX（fbx_read.Fbx）が、マネキンの決まりに合うか。合わない所の一覧（空なら合格）。deg: 書いたときの腕の角度（0 は T字のまま）"""
    e = []; bad = lambda w, r: e.append(f"{w}: {r}"); table = K.UE5 if kind == "ue5" else K.UE4; W = v.rest(); up = {v.name[i]: v.name.get(v.parent[i]) for i in v.bones}; want = {}
    lost = {f"{g}{k}.{s}" for g in S.FINGER for s in S.SIDES for k in (1, 2, 3) if not any(table[f"{g}{j}.{s}"] in up for j in (1, 2, 3))}      # 指ごと省いた人物では、その指を求めない
    for n, p in {**S.REQUIRED, **S.FINGERS}.items():
        if n not in lost: want[table[n]] = table[p] if p else "root"
    for n, a, b, _ in K.UE5_BETWEEN if kind == "ue5" else ():
        if b not in lost: want[n] = table[a]; want[table[b]] = n
    for n, p, _ in K.UE_IK: want[n] = p
    want["root"] = None
    for n, p in want.items():
        if n not in up: bad(n, "骨が無い")
        elif up[n] != p: bad(n, f"親が {up[n]}（マネキンは {p}）")
    if e: return e
    if v.setting.get("UpAxis") != 2 or v.setting.get("FrontAxis") != 1 or v.setting.get("FrontAxisSign") != -1: bad("軸の設定", "正面 −Y・上 +Z でない")
    P, A = {}, {}
    for n, M in W.items(): P[n], A[n] = imported(M)
    ang = lambda a, b: float(np.degrees(np.arccos(np.clip(unit(a) @ unit(b), -1, 1)))); turn = lambda a, b: float(np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1))))
    if turn(A["root"], np.eye(3)) > .01 or np.abs(P["root"]).max() > .01: bad("root", "原点・回転なしでない")
    for n, M in A.items():
        if np.abs(M.T @ M - np.eye(3)).max() > 1e-4 or np.linalg.det(M) < 0: bad(n, "軸が直角でないか、裏返っている")
    for a, b, k in (("pelvis", "spine_01", 1), ("spine_01", "spine_02", 1), ("neck_01", "neck_02" if kind == "ue5" else "head", 1), ("clavicle_l", "upperarm_l", 1), ("upperarm_l", "lowerarm_l", 1), ("lowerarm_l", "hand_l", 1), ("index_01_l", "index_02_l", 1), ("thumb_01_l", "thumb_02_l", 1), ("thigh_l", "calf_l", -1), ("calf_l", "foot_l", -1)):
        if a in P and b in P and (t := ang(A[a][:, 0], k * (P[b] - P[a]))) > 3: bad(a, f"+X が骨の向き{'の逆' if k < 0 else ''}から {t:.0f}度")
    for n in ("pelvis", "spine_01", "head", "clavicle_l", "upperarm_l", "thigh_l", "calf_l", "foot_l"):
        if (t := ang(A[n][:, 1], np.array([0, 1., 0]))) > 45: bad(n, f"+Y が正面から {t:.0f}度")
    if A["hand_l"][2, 1] < .3: bad("hand_l", "+Y が手の甲の側でない")
    m = np.array([-1., 1, 1])
    for n in list(A):
        if n.endswith("_l") and n[:-2] + "_r" in A and n[:-2] in ("clavicle", "upperarm", "lowerarm", "hand", "thigh", "calf", "foot", "ball", "index_01", "thumb_01") and (t := turn(-(A[n] * m[:, None]), A[n[:-2] + "_r"])) > 8: bad(n[:-2] + "_r", f"左の鏡の3軸を逆にした向きから {t:.0f}度")
    d = P["lowerarm_l"] - P["upperarm_l"]; t = float(np.degrees(np.arcsin(-unit(d)[2])))
    if deg <= 0 and abs(t) > 12: bad("T字", f"腕が水平から {t:.0f}度")
    if deg > 0 and not 25 < t < 65: bad("Aポーズ", f"腕が水平から {t:.0f}度（マネキンは約50〜55度、Halo の既定は40度）")
    low = min(float(v.mesh(i)["V"][:, 2].min()) for i in v.meshes)
    if abs(low) > .5: bad("足もと", f"高さが {low:.1f}cm（0 にする）")
    return e
