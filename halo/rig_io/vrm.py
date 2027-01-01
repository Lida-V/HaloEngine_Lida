# Copyright (c) 2026 Lida
"""VRM 1.0 の書き出し。仕様：vrm-c/vrm-specification の VRMC_vrm-1.0・VRMC_node_constraint-1.0・VRMC_springBone-1.0・VRMC_materials_mtoon-1.0。

    vrm.save("リダ.vrm", figure, base, meta={"name": "リダ"})

- 軸は glTF（正面 +Z・左 +X・上 +Y、m）。腕を水平へそろえ、靴底を高さ 0 に置く
- ねじれ・ひじ・ひざの骨は、VRMC_node_constraint で動かす（_helpers。Halo の計算と同じ式になる節の組み方）
- 髪・スカートは VRMC_springBone。作った形から垂れない重さまで下げる
- 骨の角度で動く形の補正（Pose.*）は、VRM に決まりが無いので入れない"""
from pathlib import Path

import numpy as np

from ..core.glb import Writer
from ..core.geom import unit
from . import names as K, rest, standard as S
from .figure import encode

Q = np.eye(3)[[1, 2, 0]]      # 骨格の座標 → glTF の座標
LICENSE = "https://vrm.dev/licenses/1.0/"
META = dict(name="", version="1.0", authors=["Lida"], copyrightInformation="", contactInformation="", references=[], thirdPartyLicenses="", licenseUrl=LICENSE, avatarPermission="onlyAuthor", allowExcessivelyViolentUsage=False, allowExcessivelySexualUsage=False, commercialUsage="personalNonProfit", allowPoliticalOrReligiousUsage=False, allowAntisocialOrHateUsage=False, creditNotation="required", allowRedistribution=False, modification="prohibited", otherLicenseUrl="")
PRESET = {"happy": "joy", "angry": "angry", "sad": "sad", "relaxed": "smile", "surprised": "surprised", "aa": "a", "ih": "i", "ou": "u", "ee": "e", "oh": "o"}      # VRM の名前 → film.face の表情
DIRECT = {"blink": ("eyeBlinkLeft", "eyeBlinkRight"), "blinkLeft": ("eyeBlinkLeft",), "blinkRight": ("eyeBlinkRight",), "lookUp": ("eyeLookUpLeft", "eyeLookUpRight"), "lookDown": ("eyeLookDownLeft", "eyeLookDownRight"), "lookLeft": ("eyeLookOutLeft", "eyeLookInRight"), "lookRight": ("eyeLookInLeft", "eyeLookOutRight")}
CUSTOM = {"shy": "shy", "winkLeft": "wink_l", "winkRight": "wink_r"}
OVER = {"happy": dict(overrideBlink="block", overrideMouth="blend"), "angry": dict(overrideBlink="blend", overrideMouth="blend"), "sad": dict(overrideBlink="blend"), "surprised": dict(overrideBlink="blend", overrideMouth="blend"), "winkLeft": dict(overrideBlink="block"), "winkRight": dict(overrideBlink="block")}      # 足し合わせるとまぶた・唇が裂ける組を、片方だけにする
LINE = .55      # 輪郭線の太さの割合。エンジンは寄ると線を細くする（画素で頭打ち）が、MToon の線は寄っても太さが変わらないので、上半身を写す距離の太さに合わせる
STEP = 1 / 60      # 揺れの値を換算するときの1コマ


def _quat(R):
    from scipy.spatial.transform import Rotation
    q = Rotation.from_matrix(R).as_quat(); return q * (1 if q[3] >= 0 else -1)


def _frame(x, up):
    """1列目が x、2列目がなるべく up の向き"""
    x = unit(x); z = np.cross(x, up); z = unit(z) if np.linalg.norm(z) > 1e-6 else unit(np.cross(x, [0, 0, 1.])); return np.stack([x, np.cross(z, x), z], 1)


class _Nodes:
    """節の木。世界の位置 H と向き R から、親からの差を書く"""
    def __init__(s): s.name, s.up, s.H, s.R, s.ext, s.hang = [], [], [], [], {}, []
    def add(s, name, up, H, R=None): s.name.append(name); s.up.append(up); s.H.append(np.asarray(H, float)); s.R.append(np.eye(3) if R is None else R); return len(s.name) - 1
    def write(s):
        o = []
        for i, n in enumerate(s.name):
            p = s.up[i]; R = s.R[i] if p < 0 else s.R[p].T @ s.R[i]; t = s.H[i] if p < 0 else s.R[p].T @ (s.H[i] - s.H[p]); d = dict(name=n, translation=[float(x) for x in t]); q = _quat(R)
            if np.abs(q[:3]).max() > 1e-9: d["rotation"] = [float(x) for x in q]
            kids = [k for k, u in enumerate(s.up) if u == i]
            if kids: d["children"] = kids
            if i in s.ext: d["extensions"] = s.ext[i]
            o.append(d)
        return o


def _constraint(kind, **v): return {"VRMC_node_constraint": dict(specVersion="1.0", constraint={kind: v})}


def _helpers(T, f, H):
    """ねじれ・補助の骨を、制約で動く節にする。T: 節の木（番号は骨と同じ）。
    ひじ・ひざ   rotation：曲げの半分
    前腕         roll：手首のひねりの 36%・72%
    上腕・もも   01 は肩（腰）の子に置き、aim でひじ（ひざ）へ向ける＝ひねりの無い振りだけ。02 はその下で、四肢の骨のひねりの 50% を roll で足す"""
    i = f.i; done = []; G = lambda v: Q @ v
    for s in S.SIDES:
        for a, b, c in (("ElbowBend", "UpperArm", "Forearm"), ("KneeBend", "UpperLeg", "LowerLeg")):
            if f"{a}.{s}" in i: k = i[f"{a}.{s}"]; T.up[k] = i[f"{b}.{s}"]; T.ext[k] = _constraint("rotation", source=i[f"{c}.{s}"], weight=.5); done.append(f"{a}.{s}")
        a = i[f"Forearm.{s}"]; ax = G(f.T[a] - f.H[a])
        for k in (1, 2):
            n = f"ForearmTwist{k}.{s}"
            if n in i: T.up[i[n]] = a; T.R[i[n]] = _frame(ax, np.array([0, 1., 0])); T.ext[i[n]] = _constraint("roll", source=i[f"Hand.{s}"], rollAxis="X", weight=S.HELPERS[n].share); done.append(n)
        for limb, tip, up in (("UpperArm", f"Forearm.{s}", f"Shoulder.{s}"), ("UpperLeg", f"LowerLeg.{s}", "Pelvis")):
            n1, n2 = f"{limb}Twist1.{s}", f"{limb}Twist2.{s}"
            if n1 not in i or n2 not in i: continue
            b = i[f"{limb}.{s}"]; A = _frame(G(f.H[i[tip]] - f.H[b]), np.array([0, 0, 1.])); T.up[i[n1]] = i[up]; T.H[i[n1]] = H[b]; T.R[i[n1]] = A; T.ext[i[n1]] = _constraint("aim", source=i[tip], aimAxis="PositiveX", weight=1.)
            m = T.add(f"{n1}_base", i[n1], H[b]); T.up[i[n2]] = m; T.R[i[n2]] = A; T.ext[i[n2]] = _constraint("roll", source=b, rollAxis="X", weight=S.HELPERS[n2].share); done += [n1, n2]
    return done


def _materials(w, f, name):
    """MToon。影の色・境・輪郭線は、エンジンのトゥーンの式から写す"""
    j, tex = w.j, {}; rgb = lambda c: [float(x) for x in np.clip(c, 0, 1)]
    def add(a):
        if id(a) not in tex:
            b, t = encode(a); j.setdefault("images", []).append(dict(bufferView=w.blob(b), mimeType=t, name=f"tex_{len(j.get('images', [])):02d}")); j.setdefault("samplers", [dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497)]); j.setdefault("textures", []).append(dict(source=len(j["images"]) - 1, sampler=0)); tex[id(a)] = len(j["textures"]) - 1
        return dict(index=tex[id(a)])
    for k, m in enumerate(f.mats):
        d = dict(name=f"{name[m.name]}_{k:03d}", doubleSided=m.double, pbrMetallicRoughness=dict(baseColorFactor=[*rgb(m.color), float(m.alpha)], metallicFactor=0., roughnessFactor=.9)); t = dict(specVersion="1.0", shadeColorFactor=rgb(m.shade), shadingShiftFactor=float(m.edge[0]), shadingToonyFactor=float(np.clip(m.edge[1], 0, 1)), giEqualizationFactor=.9, outlineWidthMode="none")
        if m.tex is not None: d["pbrMetallicRoughness"]["baseColorTexture"] = add(m.tex); t["shadeMultiplyTexture"] = add(m.tex)
        if m.ink > 0: t |= dict(outlineWidthMode="worldCoordinates", outlineWidthFactor=float(m.ink * LINE), outlineColorFactor=rgb(m.ink_color), outlineLightingMixFactor=0.)
        if max(m.glow) > 0: d["emissiveFactor"] = rgb(m.glow)
        if m.mask: d |= dict(alphaMode="MASK", alphaCutoff=.5)
        elif m.alpha < 1: d["alphaMode"] = "BLEND"
        d["extensions"] = {"VRMC_materials_mtoon": t}; j["materials"].append(d)


def _faces(f, base):
    """表情 {名前: {キー: 値}} の、標準と自由"""
    from ..film.face import solve
    have = set(f.morph_names()); use = lambda d: {k: float(v) for k, v in d.items() if k in have and abs(float(v)) > 1e-3}; pre, own = {}, {}
    if "jawOpen" in have:
        for n, h in PRESET.items(): pre[n] = use(solve({h: 1}, marks=base))
        for n, h in CUSTOM.items(): own[n] = use(solve({h: 1}, marks=base))
    for n, q in DIRECT.items():
        if all(k in have for k in q): pre[n] = {k: 1. for k in q}
    own |= {k[0].upper() + k[1:]: {k: 1.} for k in K.ARKIT if k in have}; own |= {k: {k: 1.} for k in f.morph_names() if k not in K.ARKIT and not k.startswith(("Pose.", "AFXF_")) and k not in own and k not in PRESET and k not in DIRECT and k != "neutral"}
    return {k: v for k, v in pre.items() if v}, {k: v for k, v in own.items() if v}


def _springs(T, f, H, chains=True):
    """揺れの列 → VRMC_springBone の辞書。Halo の値（加速度）を、1コマ（1/60秒）あたりの移動へ直す"""
    if not f.chains or not chains: return None
    G = lambda v: np.asarray(v, float) @ Q.T; col, cid, groups, springs, root = [], {}, [], [], next((k for k, n in enumerate(f.bones) if n == S.ROOT), None)
    for a, c in enumerate(f.chains):
        b = c["bones"]; e = c["feel"]; end = T.add(f"{T.name[b[-1]]}_end", b[-1], G(f.T[b[-1]]), T.R[b[-1]]); tips = np.array([H[k] for k in b[1:]] + [T.H[end]]); L = np.linalg.norm(tips - H[b], axis=1); n = len(b); joints = []; hang = np.maximum(-unit(tips - H[b])[:, 1], 0); T.hang.append([float(9.8 * e["gravity"] * STEP * v) for v in hang])
        for m, k in enumerate(b): fade = .30 ** (m / max(n - 1, 1)) if c["kind"] in ("skirt", "cape", "cloth") else 1 - .5 * m / n; joints.append(dict(node=int(k), hitRadius=round(float(e["r"]), 5), stiffness=round(float(e["back"] * fade * L[m] * STEP), 5), gravityPower=round(float(9.8 * e["gravity"] * STEP), 5), gravityDir=[0., -1., 0.], dragForce=round(float(np.clip(e["air"] * STEP, 0, 1)), 4)))
        joints.append(dict(node=end)); mine = []
        for i, q in enumerate(f.colliders if c["kind"] != "soft" else ()):      # 胸などの軟体は、自分の体の中にあるので、体の当たりを付けない（付けると休止のまま押し出される）
            if q["to"] != ("skirt" if c["kind"] == "skirt" else "hair") and c["kind"] in ("skirt", "hair"): continue
            A, B = G(q["a"]), G(q["b"]); t = np.clip(((tips - A) @ (B - A)) / max((B - A) @ (B - A), 1e-9), 0, 1); room = np.linalg.norm(tips - A - t[:, None] * (B - A), axis=1).min() - e["r"] - .001; r = min(q["r"], room)      # 休止で触れない太さまで細くする
            if r < .45 * q["r"]: continue
            key = i, round(float(r), 3)
            if key not in cid: k = q["bone"]; cid[key] = len(col); col.append(dict(node=int(k), shape=dict(capsule=dict(offset=[float(x) for x in T.R[k].T @ (A - T.H[k])], radius=float(key[1]), tail=[float(x) for x in T.R[k].T @ (B - T.H[k])]))))
            mine.append(cid[key])
        s = dict(name=f"{c['kind']}_{a + 1:02d}", joints=joints)
        if mine:
            if (g := dict(name=f"{c['kind']}_{a + 1:02d}", colliders=mine)) not in groups: groups.append(g)
            s["colliderGroups"] = [len(groups) - 1]
        if root is not None: s["center"] = root
        springs.append(s)
    o = dict(specVersion="1.0", springs=springs)
    if col: o |= dict(colliders=col, colliderGroups=groups)
    return o


def _calm(j, hang, limit=.008):
    """Halo は「作った形が、重さとつり合った形」とみなすが、VRM では休止のままでも重さで垂れる。止まる位置が作った形から limit（m）より離れないよう、
    列ごとに重さを下げ、下げた分の「真下へ戻る力」は硬さへ移す（揺れの速さが変わらない）→ {列: (重さの割合, ずれ mm)}"""
    from .vrm_read import Springs
    s = j["extensions"]["VRMC_springBone"]["springs"]; first = [[(q.get("gravityPower", 0.), q.get("stiffness", 0.)) for q in x["joints"][:-1]] for x in s]; n = len(s); lo, hi = np.zeros(n), np.ones(n)
    def drift(k):
        for x, g, h, a in zip(s, first, hang, k):
            for q, (v, c), u in zip(x["joints"], g, h): q["gravityPower"], q["stiffness"] = round(float(v * a), 5), round(float(c + u * (1 - a)), 5)
        return Springs(j).settle()
    d = drift(hi); done = d <= limit
    for _ in range(0 if done.all() else 6): k = np.where(done, 1., (lo + hi) / 2); good = drift(k) <= limit; lo, hi = np.where(good, k, lo), np.where(good, hi, k)
    lo = np.where(done, 1., lo); d = drift(lo); return {x["name"]: (round(float(a), 3), round(float(v * 1000), 2)) for x, a, v in zip(s, lo, d)}


def _damp(j, f):
    """揺れの止まりやすさ。VRM は1コマごとに関節の長さをそろえるので、戻る力の分だけ余分に止まる（先の横のずれが 1/(1+s) になる。s = 硬さ×1コマ/長さ）。
    1コマで残る速さが Halo の exp(-air/60) になるように、dragForce を決める。
    式は関節が1つの列（胸など）でだけ成り立つ。髪やスカートのように続く列へ使うと、根元の揺れが先へ重なって止まらなくなる（リダの髪で、3秒後に33mm残った）"""
    x = j["extensions"]["VRMC_springBone"]
    for c, q in zip(f.chains, x["springs"]):
        if len(q["joints"]) != 2: continue
        keep = np.exp(-c["feel"]["air"] * STEP)
        for a, b in zip(q["joints"], q["joints"][1:]): L = max(float(np.linalg.norm(j["nodes"][b["node"]]["translation"])), 1e-4); a["dragForce"] = round(float(np.clip(1 - keep * (1 + STEP * a["stiffness"] / L), 0, 1)), 4)


def prepare(f, base):
    """VRM の休止（腕を水平、手のひらを下、親指を斜め前45度、靴底が 0）へ付け替えた Figure"""
    a = rest.angles(f)[0]; hand = S.hands(dict(zip(f.bones, f.H))).values(); off = max([a[f"{n}.{s}"] for n in ("UpperArm", "Forearm") for s in S.SIDES] + [abs(h["twist"]) for h in hand] + [a.get(f"Thumb.{s}", 0.) for s in S.SIDES]); q, bend = rest.straight(f, base) if off > .5 else (f.copy(), 0.); return rest.floor(q), bend


def save(path, f, base, meta=None, *, springs=True, arkit=True):
    """figure.read の戻り値 f を VRM 1.0 で書く。戻り値は要約。f の形の補正（Pose.*）は落とす（f.notes に残る）"""
    q, bend = prepare(f, base); part, matn = K.parts([m.name for m in q.meshes]), K.parts(list(dict.fromkeys(m.name for m in q.mats))); G = lambda v: np.asarray(v, float) @ Q.T; H = G(q.H); w = Writer(); j = w.j; f4 = lambda a: np.ascontiguousarray(a, np.float32); T = _Nodes(); bone = K.rename(q.bones, "halo", [[q.bones[k] for k in c["bones"]] for c in q.chains])
    for k, n in enumerate(bone): T.add(n, int(q.parent[k]), H[k])
    done = _helpers(T, q, H); spring = _springs(T, q, H, springs); nb = len(q.bones)
    B = np.tile(np.eye(4), (nb, 1, 1))
    for k in range(nb): B[k, :3, :3] = T.R[k].T; B[k, :3, 3] = -T.R[k].T @ T.H[k]
    j["skins"] = [dict(name="body", joints=list(range(nb)), inverseBindMatrices=w.acc(f4(B.transpose(0, 2, 1).reshape(nb, 16)), "MAT4"), skeleton=int(np.flatnonzero(q.parent < 0)[0]))]; _materials(w, q, matn); pre, own = _faces(q, base)
    if not arkit: own = {k: v for k, v in own.items() if k in CUSTOM}
    bind = {}      # 表情 → [(部品, キー, 値)]。値が 1 を超える物・項目の多い物は、1つのキーにまとめて焼く
    for m in q.meshes:
        used = [k for k in m.morphs if any(k in v for v in (*pre.values(), *own.values()))]; keys = {k: m.morphs[k] for k in used if not k.startswith("AFXF_")}
        for n, v in {**pre, **own}.items():
            mine = {k: a for k, a in v.items() if k in m.morphs}
            if not mine: continue
            if len(mine) <= 2 and max(mine.values()) <= 1 and all(k in keys for k in mine): bind.setdefault(n, []).extend((m.name, k, a) for k, a in mine.items()); continue
            d, g = np.zeros((len(m.V), 3)), np.zeros((len(m.V), 3))
            for k, a in mine.items(): i, x, y = m.morphs[k]; d[i] += a * x; g[i] += a * y
            i = np.flatnonzero((np.abs(d).max(1) > 1e-7) | (np.abs(g).max(1) > 1e-3))
            if len(i): keys[f"vrm_{n}"] = i, d[i], g[i]; bind.setdefault(n, []).append((m.name, f"vrm_{n}", 1.))
        at = dict(POSITION=w.acc(f4(G(m.V)), "VEC3", 34962, True), NORMAL=w.acc(f4(unit(G(m.N))), "VEC3", 34962), TEXCOORD_0=w.acc(f4(m.uv), "VEC2", 34962), JOINTS_0=w.acc(np.ascontiguousarray(m.J, np.uint8 if nb < 256 else np.uint16), "VEC4", 34962), WEIGHTS_0=w.acc(f4(m.W), "VEC4", 34962)); tg, prim = [], []
        for k, (i, d, n) in keys.items(): V, N = np.zeros((len(m.V), 3)), np.zeros((len(m.V), 3)); V[i], N[i] = G(d), G(n); tg.append(dict(POSITION=w.sparse(V), NORMAL=w.sparse(N)))
        for s in np.unique(m.mat):
            d = dict(attributes=dict(at), indices=w.acc(np.ascontiguousarray(m.T[m.mat == s].ravel(), np.uint32), "SCALAR", 34963), material=int(s))
            if tg: d["targets"] = tg
            prim.append(d)
        me = dict(name=part[m.name], primitives=prim)
        if tg: me["weights"], me["extras"] = [0.] * len(tg), dict(targetNames=list(keys))
        j["meshes"].append(me); m._keys = list(keys)
    j["nodes"] = T.write(); first = len(j["nodes"])
    for k, m in enumerate(q.meshes): j["nodes"].append(dict(name=part[m.name], mesh=k, skin=0))
    j["scenes"][0]["nodes"] = [k for k, u in enumerate(T.up) if u < 0] + list(range(first, first + len(q.meshes))); at = {m.name: k for k, m in enumerate(q.meshes)}
    def expression(n): return dict(morphTargetBinds=[dict(node=first + at[p], index=q.meshes[at[p]]._keys.index(k), weight=float(a)) for p, k, a in bind[n]], isBinary=False) | OVER.get(n, {})
    from ..film.dims import strength
    look = strength(base).look if hasattr(strength(base), "look") else dict(In=30, Out=30, Up=20, Down=20); mt = {k: v for k, v in (META | (meta or {})).items() if v not in ("", [], None)}; mt.setdefault("name", q.name); span = lambda a: dict(inputMaxValue=float(a), outputScale=1.)
    if (extra := set(mt) - set(META)): raise ValueError(f"meta の {', '.join(sorted(extra))} は使えません。使えるのは {', '.join(META)}")
    human = {K.VRM[n]: dict(node=k) for k, n in enumerate(q.bones) if n in K.VRM}; ex = {"VRMC_vrm": dict(specVersion="1.0", meta=mt, humanoid=dict(humanBones=human), firstPerson=dict(meshAnnotations=[dict(node=first + k, type="auto") for k in range(len(q.meshes))]), expressions=dict(preset={n: expression(n) for n in pre if n in bind}, custom={n: expression(n) for n in own if n in bind}))}
    if {"lookUp", "lookDown", "lookLeft", "lookRight"} <= set(bind): ex["VRMC_vrm"]["lookAt"] = dict(type="expression", offsetFromHeadBone=[float(x) for x in Q @ (q.face["eye"] - q.H[q.i["Head"]])], rangeMapHorizontalInner=span(look["In"]), rangeMapHorizontalOuter=span(look["Out"]), rangeMapVerticalDown=span(look["Down"]), rangeMapVerticalUp=span(look["Up"]))
    used = ["VRMC_vrm", "VRMC_materials_mtoon"] + (["VRMC_node_constraint"] if done else []) + (["VRMC_springBone"] if spring else [])
    if spring: ex["VRMC_springBone"] = spring
    j["extensionsUsed"], j["extensions"] = used, ex; calm = _calm(j, T.hang) if spring else {}; spring and _damp(j, q); w.save(path); pose = [k for k in f.morph_names() if k.startswith("Pose.")]; f = q
    if pose: f.note(f"曲げたときの形の補正 {len(pose)}個（Pose.*）", "VRM には、骨の角度で形を変える決まりが無い", "入れない。ねじれ・ひじ・ひざの骨は制約で動く")
    f.note("目・あごの骨", "この人物の目とあごは表情のキーで動き、骨には重みが無い", "人型の対応表には入れず、視線は表情（lookUp など）で動かす")
    if spring: f.note("揺れの、となりの列どうしのつながり・風・曲げの上限", "springBone に項目が無い", "列ごとに独立して揺れる")
    return dict(path=str(path), bones=nb, nodes=len(j["nodes"]), human=len(human), constraints=len(done), springs=len(spring["springs"]) if spring else 0, colliders=len(spring.get("colliders", [])) if spring else 0, calm=calm, preset=list(ex["VRMC_vrm"]["expressions"]["preset"]), custom=len(ex["VRMC_vrm"]["expressions"]["custom"]), parts=len(q.meshes), triangles=int(sum(len(m.T) for m in q.meshes)), materials=len(q.mats), images=len(j.get("images", [])), straightened_deg=round(bend, 2), mb=round(Path(path).stat().st_size / 1e6, 1), notes=f.notes)
