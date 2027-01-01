# Copyright (c) 2026 Lida
"""VRM 1.0 の読み戻しと検査。書き出し（vrm.py）のコードは使わず、仕様の文から作る。

    v = Vrm("リダ.vrm")
    v.check()                         仕様に合わない所の一覧（空なら合格）
    v.pose({"leftUpperArm": R, …})    人型の骨の回転（休止からの世界の回転）→ {部品: (点, 向き)}。ねじれ・ひじ・ひざの骨は、ファイルの制約から計算する
    Springs(v.j).run(…)               髪・スカートの揺れ"""
import numpy as np

from ..core.glb import Glb
from ..core.geom import unit
from .names import VRM_PARENT, VRM_REQUIRED

EMOTION = ("happy", "angry", "sad", "relaxed", "surprised"); PRESETS = (*EMOTION, "aa", "ih", "ou", "ee", "oh", "blink", "blinkLeft", "blinkRight", "lookUp", "lookDown", "lookLeft", "lookRight", "neutral")
ENUM = dict(avatarPermission=("onlyAuthor", "onlySeparatelyLicensedPerson", "everyone"), commercialUsage=("personalNonProfit", "personalProfit", "corporation"), creditNotation=("required", "unnecessary"), modification=("prohibited", "allowModification", "allowModificationRedistribution"))
FLAGS = ("allowExcessivelyViolentUsage", "allowExcessivelySexualUsage", "allowPoliticalOrReligiousUsage", "allowAntisocialOrHateUsage", "allowRedistribution")
META = ("name", "version", "authors", "copyrightInformation", "contactInformation", "references", "thirdPartyLicenses", "thumbnailImage", "licenseUrl", "otherLicenseUrl", "extensions", "extras", *ENUM, *FLAGS)
AXIS = {"PositiveX": (1, 0, 0), "NegativeX": (-1, 0, 0), "PositiveY": (0, 1, 0), "NegativeY": (0, -1, 0), "PositiveZ": (0, 0, 1), "NegativeZ": (0, 0, -1)}


def q2m(q): x, y, z, w = np.asarray(q, float) / np.linalg.norm(q); return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
def m2q(m): from scipy.spatial.transform import Rotation; return Rotation.from_matrix(m).as_quat()
def mul(a, b): return np.array([a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0], a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]])
def inv(q): return np.array([-q[0], -q[1], -q[2], q[3]])
def turn(q, v): return q2m(q) @ np.asarray(v, float)
def from_to(a, b):
    a, b = unit(np.asarray(a, float)), unit(np.asarray(b, float)); d = a @ b
    if d < -1 + 1e-9: ax = unit(np.cross(a, [1, 0, 0] if abs(a[0]) < .8 else [0, 1, 0])); return np.array([*ax, 0.])
    q = np.array([*np.cross(a, b), 1 + d]); return q / np.linalg.norm(q)
def slerp(a, b, t):
    d = a @ b; b = b if d >= 0 else -b; d = min(abs(d), 1.)
    if d > 1 - 1e-12: q = a + t * (b - a); return q / np.linalg.norm(q)
    w = np.arccos(d); return (np.sin((1 - t) * w) * a + np.sin(t * w) * b) / np.sin(w)


class Vrm:
    def __init__(s, path):
        s.g = Glb(path); s.j = s.g.j; s.nodes = s.j.get("nodes", []); s.x = s.j.get("extensions", {}); n = len(s.nodes); s.up = np.full(n, -1)
        for i, q in enumerate(s.nodes):
            for c in q.get("children", []): s.up[c] = i
        s.T0 = np.array([q.get("translation", [0, 0, 0]) for q in s.nodes], float).reshape(-1, 3); s.Q0 = np.array([q.get("rotation", [0, 0, 0, 1]) for q in s.nodes], float).reshape(-1, 4); s.order = s._order(); s.R0, s.X0 = s.world(s.Q0, s.T0); s.human = {k: v["node"] for k, v in s.x.get("VRMC_vrm", {}).get("humanoid", {}).get("humanBones", {}).items()}; s.con = {i: q["extensions"]["VRMC_node_constraint"]["constraint"] for i, q in enumerate(s.nodes) if "VRMC_node_constraint" in q.get("extensions", {})}

    def _order(s):
        o, stack = [], [i for i in range(len(s.nodes)) if s.up[i] < 0]
        while stack: i = stack.pop(); o.append(i); stack += s.nodes[i].get("children", [])
        return o

    def world(s, q, t):
        R, X = np.zeros((len(q), 3, 3)), np.zeros((len(q), 3))
        for i in s.order: p = s.up[i]; L = q2m(q[i]); R[i], X[i] = (L, t[i]) if p < 0 else (R[p] @ L, R[p] @ t[i] + X[p])
        return R, X

    def solve(s, q, t):
        """制約を、参照元が決まった順に解く（VRMC_node_constraint）"""
        q = q.copy(); todo = list(s.con)
        def deps(i): kind, c = next(iter(s.con[i].items())); return c["source"], kind, c
        def above(i):
            while i >= 0: yield i; i = s.up[i]
        done = set()
        while todo:
            ready = [i for i in todo if not any(k in todo and k != i for k in (*above(deps(i)[0]), *above(s.up[i])))]
            if not ready: raise ValueError("制約の参照が輪になっています")
            R, X = s.world(q, t)
            for i in ready:
                src, kind, c = deps(i); w = c.get("weight", 1.); r0 = s.Q0[i]
                if kind == "rotation": to = mul(r0, mul(inv(s.Q0[src]), q[src]))
                elif kind == "roll":
                    d = mul(inv(s.Q0[src]), q[src]); d = mul(mul(s.Q0[src], d), inv(s.Q0[src])); d = mul(mul(inv(r0), d), r0); ax = np.eye(3)["XYZ".index(c["rollAxis"])]; to = mul(mul(r0, inv(from_to(ax, turn(d, ax)))), d)
                else:
                    P = m2q(R[s.up[i]]) if s.up[i] >= 0 else np.array([0, 0, 0, 1.]); a = turn(mul(P, r0), AXIS[c["aimAxis"]]); to = mul(mul(mul(inv(P), from_to(a, X[src] - X[i])), P), r0)
                q[i] = slerp(r0, to, w); done.add(i)
            todo = [i for i in todo if i not in done]
        return q

    def local(s, D, move=None):
        """D {節の番号: 休止からの世界の回転 (3,3)}（書かれていない節は、親に付いて行く）→ 節の局所の回転と位置"""
        q, t = s.Q0.copy(), s.T0.copy(); W = [None] * len(q)
        for i in s.order:
            p = s.up[i]; up = np.eye(3) if p < 0 else W[p]; base = up @ q2m(s.Q0[i])
            if i in D: W[i] = D[i] @ s.R0[i]; q[i] = m2q(up.T @ W[i])
            else: W[i] = base
        if move is not None: h = s.human["hips"]; p = s.up[h]; R, X = s.world(q, t); t[h] = np.asarray(move, float) if p < 0 else R[p].T @ (np.asarray(move, float) - X[p])
        return q, t

    def pose(s, D, hips=None, face=None, meshes=None, extra=None):
        """D {人型の骨の名前: 休止からの世界の回転}、hips: 腰の位置、face: {表情: 値}、extra: {節の番号: 回転}（揺れの骨など）"""
        q, t = s.local({s.human[k]: v for k, v in D.items() if k in s.human} | (extra or {}), hips); q = s.solve(q, t); return s.shape(*s.world(q, t), s.morph(face or {}), meshes)

    def morph(s, face):
        """表情 → {節: {キーの番号: 値}}"""
        e = s.x["VRMC_vrm"].get("expressions", {}); o = {}
        for n, a in face.items():
            for b in (e.get("preset", {}) | e.get("custom", {}))[n].get("morphTargetBinds", []): m = o.setdefault(b["node"], {}); m[b["index"]] = m.get(b["index"], 0.) + a * b["weight"]
        return o

    def shape(s, R, X, morph=None, meshes=None):
        o = {}
        for i, n in enumerate(s.nodes):
            if "mesh" not in n or (meshes is not None and n["name"] not in meshes): continue
            me = s.j["meshes"][n["mesh"]]; a = me["primitives"][0]["attributes"]; A = s.g.acc; V, N, J, W = A(a["POSITION"]).astype(float), A(a["NORMAL"]).astype(float), A(a["JOINTS_0"]).astype(int), A(a["WEIGHTS_0"]).astype(float); sk = s.j["skins"][n["skin"]]; B = A(sk["inverseBindMatrices"]).astype(float).reshape(-1, 4, 4).transpose(0, 2, 1)
            for k, v in (morph or {}).get(i, {}).items():
                t = me["primitives"][0]["targets"][k]; V += v * A(t["POSITION"]); N += v * A(t["NORMAL"]) if "NORMAL" in t else 0
            jt = np.array(sk["joints"]); M = np.zeros((len(jt), 3, 4)); M[:, :, :3] = R[jt]; M[:, :, 3] = X[jt]; M = M @ B; m = np.einsum("vk,vkij->vij", W, M[J]); o[n["name"]] = np.einsum("vij,vj->vi", m[:, :, :3], V) + m[:, :, 3], unit(np.einsum("vij,vj->vi", m[:, :, :3], N))
        return o

    # ---- 仕様の検査 ----
    def check(s):
        e = []; bad = lambda w, r: e.append(f"{w}: {r}"); j, x, n = s.j, s.x, len(s.nodes); node = lambda i: isinstance(i, int) and 0 <= i < n; used = set(j.get("extensionsUsed", [])); v = x.get("VRMC_vrm")
        if v is None: return ["VRMC_vrm: 無い"]
        for k, q in x.items():
            if k not in used: bad("extensionsUsed", f"{k} が書かれていない")
            if q.get("specVersion") != "1.0": bad(k, "specVersion が 1.0 でない")
        if j.get("animations") or j.get("cameras"): bad("VRMC_vrm", "animations・cameras は入れない")
        m = v.get("meta", {})
        if not m.get("name"): bad("meta.name", "空")
        if not m.get("authors") or not all(isinstance(a, str) and a for a in m["authors"]): bad("meta.authors", "1人以上")
        if m.get("licenseUrl") != "https://vrm.dev/licenses/1.0/": bad("meta.licenseUrl", "決められた URL でない")
        for k in m:
            if k not in META: bad("meta", f"{k} という項目は無い")
        for k, q in ENUM.items():
            if k in m and m[k] not in q: bad(f"meta.{k}", f"{m[k]} は使えない")
        for k in FLAGS:
            if k in m and not isinstance(m[k], bool): bad(f"meta.{k}", "真偽値でない")
        h = s.human
        for k in VRM_REQUIRED:
            if k not in h: bad("humanoid", f"必須の骨 {k} が無い")
        for k, i in h.items():
            if k not in VRM_PARENT: bad("humanoid", f"{k} という骨は無い")
            elif not node(i): bad("humanoid", f"{k} の節の番号が範囲外")
        if len(set(h.values())) != len(h): bad("humanoid", "1つの節を2つの骨が使っている")
        good = {k: i for k, i in h.items() if k in VRM_PARENT and node(i)}; back = {i: k for k, i in good.items()}
        for k, i in good.items():
            want = VRM_PARENT[k]
            while want and want not in good: want = VRM_PARENT[want]
            p = s.up[i]
            while p >= 0 and p not in back: p = s.up[p]
            if (back.get(int(p)) if p >= 0 else None) != want: bad("humanoid", f"{k} の親が {back.get(int(p)) if p >= 0 else None}（決まりは {want}）")
        if "upperChest" in h and "chest" not in h: bad("humanoid", "upperChest には chest が要る")
        for i, q in enumerate(s.nodes):
            if "scale" in q and (min(q["scale"]) <= 0 or np.ptp(q["scale"]) > 1e-6): bad(f"nodes[{i}]", "拡大率が正で一様でない")
            if abs(np.linalg.norm(q.get("rotation", [0, 0, 0, 1])) - 1) > 1e-4: bad(f"nodes[{i}]", "回転の長さが 1 でない")
        if not e: s._tpose(bad)
        s._mesh(bad); s._express(bad, v, node); s._constraints(bad, node, used); s._spring(bad, node); s._mtoon(bad, used); return e

    def _tpose(s, bad):
        X = lambda k: s.X0[s.human[k]]; ang = lambda a, b: float(np.degrees(np.arccos(np.clip(unit(a) @ np.asarray(b, float), -1, 1))))
        for side, k in (("left", 1.), ("right", -1.)):
            for a, b in (("UpperArm", "LowerArm"), ("LowerArm", "Hand")):
                if (t := ang(X(side + b) - X(side + a), [k, 0, 0])) > 1.: bad("T字", f"{side}{a} が水平から {t:.1f}度")
            for a, b in (("UpperLeg", "LowerLeg"), ("LowerLeg", "Foot")):
                if (t := ang(X(side + b) - X(side + a), [0, -1, 0])) > 12.: bad("T字", f"{side}{a} が真下から {t:.1f}度")
        from .standard import hands
        from .names import VRM
        for side, h in hands({n: X(b)[[2, 0, 1]] for n, b in VRM.items() if b in s.human}).items():
            if abs(h["twist"]) > 10: bad("T字", f"手 {side} の手のひらが、真下から {h['twist']:.0f}度 回っている")
            if h["thumb"] is not None and (abs(h["thumb"] - 45) > 15 or abs(h["thumb_up"]) > 15): bad("T字", f"親指 {side} が、斜め前45度・水平でない（前へ {h['thumb']:.0f}度、上へ {h['thumb_up']:.0f}度）")
        if not X("head")[1] > X("hips")[1] > X("leftFoot")[1]: bad("T字", "上が +Y でない")
        if "leftToes" in s.human and X("leftToes")[2] <= X("leftFoot")[2]: bad("T字", "正面が +Z でない")
        tall = X("head")[1]
        if not .3 < tall < 4: bad("大きさ", f"頭の高さが {tall:.2f}m。単位は m")
        low = min(s.j["accessors"][p["attributes"]["POSITION"]]["min"][1] for m in s.j["meshes"] for p in m["primitives"])
        if abs(low) > .005: bad("T字", f"足もとの高さが {low * 1000:.1f}mm（0 にする）")

    def _mesh(s, bad):
        G, seen = s.g.acc, {}
        for i, q in enumerate(s.nodes):
            if "mesh" not in q: continue
            me = s.j["meshes"][q["mesh"]]; w = f"meshes[{q['mesh']}] {me.get('name', '')}"; counts = {len(p.get("targets", [])) for p in me["primitives"]}; names = me.get("extras", {}).get("targetNames", [])
            if len(counts) != 1: bad(w, "変形の数が、面の組ごとに違う")
            if names and len(names) != max(counts): bad(w, "targetNames の数が、変形の数と違う")
            for p in me["primitives"]:
                a = p["attributes"]; key = tuple(sorted(a.items()))
                if any("TANGENT" in t for t in p.get("targets", [])): bad(w, "変形に TANGENT がある")
                if key not in seen:
                    V, J, W = G(a["POSITION"]), G(a["JOINTS_0"]), G(a["WEIGHTS_0"]); seen[key] = len(V)
                    if not np.isfinite(V).all(): bad(w, "点に有限でない値")
                    if np.abs(W.sum(1) - 1).max() > 1e-3: bad(w, f"重みの合計が 1 でない（最大のずれ {np.abs(W.sum(1) - 1).max():.3f}）")
                    if (W < 0).any(): bad(w, "負の重み")
                    if J.max() >= len(s.j["skins"][q["skin"]]["joints"]): bad(w, "骨の番号が範囲外")
                if G(p["indices"]).max() >= seen[key]: bad(w, "面の点の番号が範囲外")
        for k, sk in enumerate(s.j.get("skins", [])):
            B = G(sk["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1); jt = np.array(sk["joints"]); d = np.abs(np.einsum("bij,bjk->bik", s.R0[jt], B[:, :3, :3]) - np.eye(3)).max(); m = np.abs(np.einsum("bij,bj->bi", s.R0[jt], B[:, :3, 3]) + s.X0[jt]).max()
            if d > 1e-4 or m > 1e-4: bad(f"skins[{k}]", f"休止の行列が節と合わない（{m * 1000:.2f}mm）")

    def _express(s, bad, v, node):
        x = v.get("expressions", {})
        for k in x.get("preset", {}):
            if k not in PRESETS: bad("expressions.preset", f"{k} という表情は無い")
        for k in x.get("custom", {}):
            if k in PRESETS: bad("expressions.custom", f"{k} は標準の名前")
        for k, q in (x.get("preset", {}) | x.get("custom", {})).items():
            for b in q.get("morphTargetBinds", []):
                if not node(b["node"]) or "mesh" not in s.nodes[b["node"]]: bad(f"expressions.{k}", "形の無い節を指している"); continue
                if b["index"] >= len(s.j["meshes"][s.nodes[b["node"]]["mesh"]]["primitives"][0].get("targets", [])): bad(f"expressions.{k}", "変形の番号が範囲外")
                if not 0 <= b["weight"] <= 1: bad(f"expressions.{k}", "値が 0〜1 でない")
            for o in ("overrideMouth", "overrideBlink", "overrideLookAt"):
                if q.get(o, "none") not in ("none", "block", "blend"): bad(f"expressions.{k}.{o}", "使えない値")
        for a in v.get("firstPerson", {}).get("meshAnnotations", []):
            if not node(a.get("node")) or a.get("type") not in ("auto", "both", "thirdPersonOnly", "firstPersonOnly"): bad("firstPerson", "節か type が正しくない"); break
        l = v.get("lookAt")
        if l and l.get("type") not in ("bone", "expression"): bad("lookAt.type", "使えない値")
        if l and l.get("type") == "expression" and not {"lookUp", "lookDown", "lookLeft", "lookRight"} <= set(x.get("preset", {})): bad("lookAt", "視線の表情が足りない")
        if l and l.get("type") == "bone" and not {"leftEye", "rightEye"} <= set(s.human): bad("lookAt", "目の骨が無い")

    def _constraints(s, bad, node, used):
        if s.con and "VRMC_node_constraint" not in used: bad("extensionsUsed", "VRMC_node_constraint が書かれていない")
        for i, c in s.con.items():
            w = f"制約 {s.nodes[i].get('name', i)}"
            if len(c) != 1 or next(iter(c)) not in ("roll", "aim", "rotation"): bad(w, "roll・aim・rotation のどれか1つ"); continue
            k, q = next(iter(c.items()))
            if not node(q.get("source")) or q["source"] == i: bad(w, "参照元が正しくない")
            if k == "roll" and q.get("rollAxis") not in ("X", "Y", "Z"): bad(w, "rollAxis が正しくない")
            if k == "aim" and q.get("aimAxis") not in AXIS: bad(w, "aimAxis が正しくない")
            if not 0 <= q.get("weight", 1.) <= 1: bad(w, "weight が 0〜1 でない")
            if i in s.human.values(): bad(w, "人型の骨に制約が付いている")
        try: s.solve(s.Q0, s.T0)
        except ValueError as x: bad("制約", str(x))

    def _spring(s, bad, node):
        x = s.x.get("VRMC_springBone")
        if not x: return
        C, G, seen = x.get("colliders", []), x.get("colliderGroups", []), {}
        for i, c in enumerate(C):
            if not node(c.get("node")) or len(c.get("shape", {})) != 1 or next(iter(c["shape"])) not in ("sphere", "capsule"): bad(f"colliders[{i}]", "節か形が正しくない")
        for i, g in enumerate(G):
            if not g.get("colliders") or max(g["colliders"]) >= len(C): bad(f"colliderGroups[{i}]", "当たりの番号が正しくない")
        for k, q in enumerate(x.get("springs", [])):
            J = [a["node"] for a in q.get("joints", [])]; w = f"springs[{k}]"
            if not J or not all(map(node, J)): bad(w, "節の番号が正しくない"); continue
            for a, b in zip(J, J[1:]):
                p = s.up[b]
                while p >= 0 and p != a: p = s.up[p]
                if p != a: bad(w, f"{b} が {a} の子孫でない")
            for a in J:
                if a in seen: bad(w, f"節 {a} を2つの列が使っている")
                seen[a] = k
                if a in s.human.values(): bad(w, "人型の骨を揺らしている")
            if any(i >= len(G) for i in q.get("colliderGroups", [])): bad(w, "当たりの組の番号が範囲外")
            if "center" in q:
                p = J[0]
                while p >= 0 and p != q["center"]: p = s.up[p]
                if p != q["center"]: bad(w, "center が先頭の節の祖先でない")
            for a in q["joints"]:
                if not 0 <= a.get("dragForce", .5) <= 1 or min(a.get("stiffness", 1.), a.get("gravityPower", 0.), a.get("hitRadius", 0.)) < 0: bad(w, "値が範囲外"); break

    def _mtoon(s, bad, used):
        for i, m in enumerate(s.j.get("materials", [])):
            t = m.get("extensions", {}).get("VRMC_materials_mtoon")
            if t is None: continue
            w = f"materials[{i}] {m.get('name', '')}"
            if "VRMC_materials_mtoon" not in used: bad("extensionsUsed", "VRMC_materials_mtoon が書かれていない")
            if t.get("specVersion") != "1.0": bad(w, "specVersion が 1.0 でない")
            for k in ("shadeColorFactor", "outlineColorFactor", "parametricRimColorFactor", "matcapFactor"):
                if k in t and (len(t[k]) != 3 or min(t[k]) < 0 or max(t[k]) > 1): bad(f"{w}.{k}", "0〜1 の3つの値でない")
            for k in ("shadingToonyFactor", "giEqualizationFactor", "outlineLightingMixFactor", "rimLightingMixFactor"):
                if k in t and not 0 <= t[k] <= 1: bad(f"{w}.{k}", "0〜1 でない")
            if t.get("outlineWidthMode", "none") not in ("none", "worldCoordinates", "screenCoordinates"): bad(f"{w}.outlineWidthMode", "使えない値")
            if t.get("outlineWidthFactor", 0) < 0 or t.get("outlineWidthFactor", 0) > .05: bad(f"{w}.outlineWidthFactor", "線の太さが 0〜5cm でない（単位は m）")


class Springs:
    """VRMC_springBone の計算。列をまとめて進める（親の関節から順）"""
    def __init__(s, j):
        s.j = j; N = j["nodes"]; n = len(N); s.up = np.full(n, -1)
        for i, q in enumerate(N):
            for c in q.get("children", []): s.up[c] = i
        s.T0 = np.array([q.get("translation", [0, 0, 0]) for q in N], float); s.L0 = np.array([q2m(q.get("rotation", [0, 0, 0, 1])) for q in N]); x = j["extensions"]["VRMC_springBone"]; s.x = x; S = x["springs"]; s.M = max(len(q["joints"]) for q in S) - 1; s.N = len(S); K = np.full((s.N, s.M + 1), -1); g = lambda k, d: np.array([[q["joints"][m].get(k, d) if m < len(q["joints"]) - 1 else 0. for m in range(s.M)] for q in S], float)
        for a, q in enumerate(S): K[a, :len(q["joints"])] = [b["node"] for b in q["joints"]]
        s.K, s.ok = K, K[:, 1:] >= 0; s.stiff, s.grav, s.drag, s.hit = g("stiffness", 1.), g("gravityPower", 0.), g("dragForce", .5), g("hitRadius", 0.); s.order = []; stack = [i for i in range(n) if s.up[i] < 0]
        while stack: i = stack.pop(); s.order.append(i); stack += N[i].get("children", [])
        s.axis = np.where(s.ok[..., None], s.T0[np.maximum(K[:, 1:], 0)], [0, 1., 0]); s.len = np.maximum(np.linalg.norm(s.axis, axis=2), 1e-9); s.axis = s.axis / s.len[..., None]; s.C = [(c["node"], np.array(v.get("offset", [0, 0, 0.])), np.array(v.get("tail", v.get("offset", [0, 0, 0.]))), v.get("radius", 0.)) for c in x.get("colliders", []) for v in c["shape"].values()]; s.on = np.zeros((s.N, len(s.C)), bool); G = x.get("colliderGroups", [])
        for a, q in enumerate(S):
            for k in q.get("colliderGroups", []): s.on[a, G[k]["colliders"]] = True
        s.root = s.up[K[:, 0]]

    def rest(s):
        R, X = np.zeros((len(s.up), 3, 3)), np.zeros((len(s.up), 3))
        for i in s.order: p = s.up[i]; R[i], X[i] = (s.L0[i], s.T0[i]) if p < 0 else (R[p] @ s.L0[i], R[p] @ s.T0[i] + X[p])
        return R, X

    def tails(s, R, X):
        """休止の形のままの、関節ごとの先の位置 (列,節,3)"""
        o = np.zeros((s.N, s.M, 3)); q, x = R[s.root], X[s.root]
        for m in range(s.M): k = np.maximum(s.K[:, m], 0); x = np.einsum("nij,nj->ni", q, s.T0[k]) + x; q = q @ s.L0[k]; o[:, m] = np.einsum("nij,nj->ni", q, s.axis[:, m]) * s.len[:, m, None] + x
        return o

    def run(s, frames, dt=1 / 60, start=None):
        """frames: [(R, X)]（節の世界の回転と位置。揺れの節の値は使わない）→ 先の位置 (コマ,列,節,3) と、節の世界の回転 (コマ,列,節,3,3)"""
        R, X = frames[0]; cur = s.tails(R, X) if start is None else start; prev = cur.copy(); P, W = [], []; turnm = lambda a, b: _between(a, b)
        for R, X in frames:
            q, x = R[s.root], X[s.root]; new = cur.copy(); w = np.zeros((s.N, s.M, 3, 3)); A = np.array([R[c[0]] @ c[1] + X[c[0]] for c in s.C]) if s.C else None; B = np.array([R[c[0]] @ c[2] + X[c[0]] for c in s.C]) if s.C else None; rad = np.array([c[3] for c in s.C])
            for m in range(s.M):
                k, on = np.maximum(s.K[:, m], 0), s.ok[:, m]; x = np.einsum("nij,nj->ni", q, s.T0[k]) + x; b = q @ s.L0[k]; ax = np.einsum("nij,nj->ni", b, s.axis[:, m]); y = cur[:, m] + (cur[:, m] - prev[:, m]) * (1 - s.drag[:, m, None]) + dt * s.stiff[:, m, None] * ax + dt * s.grav[:, m, None] * np.array([0, -1., 0]); keep = lambda v: x + unit(v - x) * s.len[:, m, None]; y = keep(y)
                for c in range(len(s.C)):
                    u = B[c] - A[c]; t = np.clip(((y - A[c]) @ u) / max(u @ u, 1e-12), 0, 1); d = y - A[c] - t[:, None] * u; r = np.linalg.norm(d, axis=1); push = rad[c] + s.hit[:, m] - r; go = s.on[:, c] & on & (push > 0)
                    if go.any(): y = np.where(go[:, None], keep(y + d / np.maximum(r, 1e-9)[:, None] * push[:, None]), y)
                new[:, m] = np.where(on[:, None], y, x); q = np.where(on[:, None, None], turnm(ax, unit(y - x)) @ b, b); w[:, m] = q
            prev, cur = cur, new; P.append(cur); W.append(w)
        return np.array(P), np.array(W)

    def settle(s, frames=150):
        """休止のまま止まったときの、列の先のずれ（m）"""
        R, X = s.rest(); P, _ = s.run([(R, X)] * frames); d = np.linalg.norm(P[-1] - s.tails(R, X), axis=2); return np.where(s.ok, d, 0).max(1)


def _between(a, b):
    """単位の向き a → b の最小の回転 (n,3,3)"""
    v = np.cross(a, b); c = (a * b).sum(1); k = 1 / np.maximum(1 + c, 1e-6); z = np.zeros(len(a)); K = np.stack([z, -v[:, 2], v[:, 1], v[:, 2], z, -v[:, 0], -v[:, 1], v[:, 0], z], 1).reshape(-1, 3, 3); return np.eye(3) + K + K @ K * k[:, None, None]
