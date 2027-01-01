# Copyright (c) 2026 Lida
"""MP36 場面GLBの照合。背景・配置物・カメラ・灯り・材質の透明な部分を、書き出したファイルから読み直して全コマで比べる。
人物は output_match.compare_glb に渡せる形（人物だけの GLB）へ抜き出す。書き出し側（scene_glb）の計算は使わない。"""
import copy
import io
import json
import struct
from pathlib import Path
import numpy as np

from ..core.coords import R_GLB_WORLD, R_WORLD_GLB, glb_to_world, m_to_mm
from ..core.geom import Material, Part, lin, normals, unit
from ..core.glb import Glb

PASS, FAIL, NONE = "合格", "不合格", "未測定"
LIMIT = dict(object_mm=.1, normal_deg=1., camera_mm=.1, camera_deg=.01, lens_deg=.02, light_mm=.1, light=2e-3, image=6., hole=.002)
KEPT = 40                                                                             # 種類ごとに残す記録の数


def quat(q):
    """四元数 (…,4)（x,y,z,w）→ 回転 (…,3,3)"""
    x, y, z, w = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(*np.shape(x), 3, 3)


def curve(t, v, at, turn=False):
    """glTF の LINEAR。回転は短い弧で補間する"""
    k = np.clip(np.searchsorted(t, at, "right") - 1, 0, max(len(t) - 2, 0))
    if len(t) == 1: return np.repeat(v[:1], len(at), 0)
    u = np.clip((at - t[k]) / (t[k + 1] - t[k]), 0, 1)[:, None]
    a, b = v[k], v[k + 1]
    if not turn: return a + (b - a) * u
    d = (a * b).sum(1, keepdims=True)
    b, d = np.where(d < 0, -b, b), np.clip(np.abs(d), 0, 1)
    w = np.arccos(d)
    s = np.where(w > 1e-5, np.sin(w), 1.)
    q = np.where(w > 1e-5, np.sin((1 - u) * w) / s * a + np.sin(u * w) / s * b, a + (b - a) * u)
    return q / np.linalg.norm(q, axis=1, keepdims=True)


class Nodes:
    """ノードの世界行列（GLB の座標）を、好きな時刻で計算する"""
    def __init__(s, g):
        s.g, s.n = g, g.j["nodes"]
        s.up = {c: i for i, n in enumerate(s.n) for c in n.get("children", ())}
        s.track, s.end = {}, 0.
        for a in g.j.get("animations", [])[:1]:
            for c in a["channels"]:
                q, z = a["samplers"][c["sampler"]], c["target"]
                if q.get("interpolation", "LINEAR") != "LINEAR": raise ValueError("LINEAR 以外の補間は照合できません")
                s.track[z["node"], z["path"]] = q["input"], q["output"]
        s.cache = {}

    def moves(s, i):
        while i is not None:
            if any((i, p) in s.track for p in ("translation", "rotation", "scale")): return True
            i = s.up.get(i)
        return False

    def local(s, i, at):
        n, M = s.n[i], np.tile(np.eye(4), (len(at), 1, 1))
        if "matrix" in n:
            M[:] = np.reshape(n["matrix"], (4, 4)).T
            return M
        def value(path, rest):
            if (i, path) not in s.track: return np.repeat(np.asarray(n.get(path, rest), float)[None], len(at), 0)
            a, b = s.track[i, path]
            return curve(s.g.acc(a).ravel().astype(float), s.g.acc(b).astype(float), at, path == "rotation")
        M[:, :3, :3] = quat(value("rotation", (0, 0, 0, 1))) * value("scale", (1, 1, 1))[:, None]
        M[:, :3, 3] = value("translation", (0, 0, 0))
        return M

    def world(s, i, at):
        """at: 秒の並び → (時刻,4,4)"""
        key = i, at.tobytes()
        if key not in s.cache:
            up = s.up.get(i)
            s.cache[key] = s.local(i, at) if up is None else s.world(up, at) @ s.local(i, at)
        return s.cache[key]


def person_file(path, out):
    """場面GLBから人物だけの GLB を作る。数値の列はそのまま使い、骨と人物の部品に付くチャンネルだけを残す"""
    g = Glb(path)
    j = copy.deepcopy(g.j)
    if len(j.get("skins", ())) != 1: raise ValueError(f"場面GLBの人物は1人だけ照合できます（{len(j.get('skins', ()))}人）")
    keep = set(j["skins"][0]["joints"]) | {i for i, n in enumerate(j["nodes"]) if "skin" in n}
    for i, n in enumerate(j["nodes"]):
        if i not in keep: n.pop("mesh", None)
    for a in j.get("animations", ()): a["channels"] = [c for c in a["channels"] if c["target"]["node"] in keep]
    b = json.dumps(j, ensure_ascii=False, separators=(",", ":")).encode()
    b += b" " * (-len(b) % 4)
    d = g.bin + b"\0" * (-len(g.bin) % 4)
    Path(out).write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(b) + len(d)) + struct.pack("<II", len(b), 0x4E4F534A) + b + struct.pack("<II", len(d), 0x004E4942) + d)
    return Path(out)


# ---- 材質 ----
def holes(part, m):
    """画像の透明な部分を抜いて描く材質か。描画（render）と同じ決まり"""
    if m.texture is None or np.ndim(m.texture) != 3 or np.shape(m.texture)[2] != 4: return False
    if part.W:
        from ..world.rain_garment import cutout
        return cutout(m, part.name)
    return bool(m.cutout)


class Holes:
    """透明な部分を通り抜ける光線。uv: 点ごとの画像の座標、mask: 面ごとの画像の番号（−1は抜けの無い面）"""
    DEPTH = 64                                                                        # 重なった葉や毛先を、何枚まで通り抜けるか
    def __init__(s): s.images, s.ids = [], {}

    def add(s, part, m):
        """材質 → 画像の番号"""
        if not holes(part, m): return -1
        k = id(m.texture), float(m.alpha)
        if k not in s.ids:
            s.ids[k] = len(s.images)
            s.images.append(np.asarray(m.texture)[..., 3] * m.alpha < 127.5)
        return s.ids[k]

    def faces(s, part): return np.array([s.add(part, m) for m in part.mats] or [-1], int)[part.mat]

    def open(s, image, uv):
        out = np.zeros(len(uv), bool)
        for k in np.unique(image[image >= 0]):
            a, q = s.images[k], image == k
            h, w = a.shape
            x = ((uv[q] - np.floor(uv[q])) * [w, h]).astype(int) % [w, h]
            out[q] = a[x[:, 1], x[:, 0]]
        return out

    def ray(s, tree, uv, mask, O, D):
        """tree.ray と同じ戻り値。透明な部分に当たった光線は、その先へ進める"""
        dist, t = tree.ray(O, D)
        if not len(s.images) or not (mask >= 0).any(): return dist, t
        todo = np.flatnonzero((t >= 0) & (mask[t] >= 0))
        for _ in range(s.DEPTH):
            if not len(todo): break
            X, T = O[todo] + D[todo] * dist[todo, None], tree.T[t[todo]]
            a, b, c = (tree.V[T[:, k]] for k in range(3))
            n = np.cross(b - a, c - a)
            q = np.maximum((n * n).sum(1), 1e-30)
            u, v = (np.cross(b - X, c - X) * n).sum(1) / q, (np.cross(c - X, a - X) * n).sum(1) / q
            z = uv[T[:, 0]] * u[:, None] + uv[T[:, 1]] * v[:, None] + uv[T[:, 2]] * (1 - u - v)[:, None]
            todo = todo[s.open(mask[t[todo]], z)]
            if not len(todo): break
            step = dist[todo] + 1e-5
            far, k = tree.ray(O[todo] + D[todo] * step[:, None], D[todo])
            dist[todo], t[todo] = np.where(k >= 0, step + far, np.inf), k
            todo = todo[(k >= 0) & (mask[np.maximum(k, 0)] >= 0)]
        return dist, t


class Looks:
    """材質の照合。色・濃さ・両面・画像・透明な部分。同じ画像は1度だけ読む"""
    def __init__(s, g, lim): s.g, s.lim, s.images, s.done, s.events, s.seen, s.worst = g, lim, {}, {}, [], 0, 0.

    def image(s, tex):
        i = s.g.j["textures"][tex["index"]]["source"]
        if i not in s.images:
            from PIL import Image
            with Image.open(io.BytesIO(s.g.image(i))) as im: s.images[i] = np.asarray(im.convert("RGBA") if "A" in im.getbands() else im.convert("RGB"))
        return s.images[i]

    def check(s, part, m, index):
        cut = holes(part, m)
        if (id(m), index, cut) in s.done: return
        s.done[id(m), index, cut] = m
        s.seen += 1
        q = s.g.j["materials"][index]
        p = q.get("pbrMetallicRoughness", {})
        def bad(what, **k): s.events.append(dict(kind="material", part=part.name, material=m.name, what=what, **k))
        if q.get("name") != m.name: return bad("材質の名前", glb=q.get("name"))
        have, want = np.asarray(p.get("baseColorFactor", (1, 1, 1, 1)), float), np.r_[np.clip(np.asarray(m.color[:3], float), 0, 1) if part.name.startswith("world.") else np.asarray(m.color[:3], float), m.alpha]
        if np.abs(have - want).max() > 1e-4: bad("色と濃さ", glb=[round(float(x), 4) for x in have], engine=[round(float(x), 4) for x in want])
        if bool(q.get("doubleSided")) != bool(m.double): bad("裏面", glb=bool(q.get("doubleSided")), engine=bool(m.double))
        mode = q.get("alphaMode", "OPAQUE")
        need = "MASK" if cut else "BLEND" if m.alpha < 1 else "OPAQUE"
        if mode != need: bad("透明の扱い", glb=mode, engine=need)
        elif cut and abs(q.get("alphaCutoff", .5) * 1. - .5) > 1e-6: bad("透明の境目", glb=q.get("alphaCutoff"), engine=.5)
        if (m.texture is not None) != ("baseColorTexture" in p): return bad("画像の有無", glb="baseColorTexture" in p, engine=m.texture is not None)
        if m.texture is None: return
        a, b = np.asarray(m.texture), s.image(p["baseColorTexture"])
        if a.shape[:2] != b.shape[:2]: return bad("画像の大きさ", glb=list(b.shape[:2]), engine=list(a.shape[:2]))
        if cut:
            x, y = a[..., 3] * m.alpha >= 127.5, b[..., 3] * have[3] >= 127.5 if b.shape[2] == 4 else np.ones(b.shape[:2], bool)
            d = float((x != y).mean())
            if d > s.lim["hole"]: bad("画像の透明な部分", differs=round(d, 4), engine_open=round(float((~x).mean()), 4), glb_open=round(float((~y).mean()), 4))
        if m.iris is None:                                                             # 瞳は、書き出すときに色を焼き直す
            e = np.abs(a[..., :3].astype(np.int16) - b[..., :3])
            if cut: e = e[a[..., 3] > 127]
            d = float(e.mean()) if e.size else 0.
            s.worst = max(s.worst, d)
            if d > s.lim["image"]: bad("画像の色", mean=round(d, 2))


def person_looks(g, base, lim=LIMIT):
    """人物の部品の材質を照合する"""
    L, helpers = Looks(g, lim), set(getattr(base, "helpers", ()))
    mesh = {g.j["meshes"][n["mesh"]]["name"]: g.j["meshes"][n["mesh"]] for n in g.j["nodes"] if "mesh" in n and "skin" in n}
    for p in base.parts.values():
        if p.name in helpers or p.name not in mesh: continue
        ids = np.unique(p.mat)
        prims = mesh[p.name]["primitives"]
        if len(ids) != len(prims):
            L.events.append(dict(kind="material", part=p.name, what="材質の数", glb=len(prims), engine=len(ids)))
            continue
        for i, q in zip(ids, prims): L.check(p, p.mats[i], q["material"])
    return L


# ---- 場面 ----
def rows(T, M=None):
    """面の並び順によらない比べ方（頂点の並びは保つ）"""
    T = np.asarray(T, np.int64).reshape(-1, 3)
    T = np.take_along_axis(T, (np.argmin(T, 1)[:, None] + np.arange(3)) % 3, 1)
    q = T if M is None else np.c_[T, M]
    return q[np.lexsort(q.T[::-1])]


def pieces(world):
    """背景の部品 → (部品, 配置物の id か None, 始め, 終わり)。面のある所だけ"""
    spans = {}
    for o in world.objects:
        for n, a, b in o["spans"]: spans.setdefault(n, []).append((o["key"], a, b))
    for p in world.parts:
        show = np.array([m.visible for m in p.mats], bool)[p.mat] if len(p.T) else np.zeros(0, bool)
        if not show.any(): continue
        if p.name not in spans:
            yield p, None, 0, len(p.V), np.flatnonzero(show)
            continue
        z = sorted(spans[p.name], key=lambda q: q[1])
        at = np.searchsorted([q[1] for q in z], p.T[:, 0], "right") - 1
        order = np.argsort(at, kind="stable")
        cut = np.searchsorted(at[order], np.arange(len(z) + 1))
        for k, (key, a, b) in enumerate(z):
            f = order[cut[k]:cut[k + 1]]
            f = f[show[f]]
            if len(f): yield p, key, a, b, f


class SceneGlb:
    """場面GLBの背景。部品・配置物ごとの点と、コマごとの行列"""
    def __init__(s, path):
        s.g = Glb(path)
        s.nodes, s.parts, s.camera, s.lights, s.lens = Nodes(s.g), {}, None, [], []
        s.twice = []
        n = s.nodes.n
        for i, q in enumerate(n):
            if "mesh" in q and "skin" not in q:
                up = s.nodes.up.get(i)
                key = q["name"], (n[up].get("extras", {}).get("layoutId") if up is not None else None)
                if key in s.parts: s.twice.append(key)
                s.parts[key] = i
            if "camera" in q:
                if q.get("name") == "Camera" and s.camera is None: s.camera = i
                else: s.lens.append(i)
            if "KHR_lights_punctual" in q.get("extensions", {}): s.lights.append((i, s.g.j["extensions"]["KHR_lights_punctual"]["lights"][q["extensions"]["KHR_lights_punctual"]["light"]]))

        s.lens = [i for i in s.lens if s.nodes.up.get(i) == s.camera]                  # 動くカメラに付いた、カットごとのカメラ

    def mesh(s, i):
        P = s.g.j["meshes"][s.nodes.n[i]["mesh"]]["primitives"]
        A = P[0]["attributes"]
        return P, A, s.g.acc(A["POSITION"]).astype(float), s.g.acc(A["NORMAL"]).astype(float)

    def fov(s, F, fps):
        """コマごとの縦の画角（度）。カットごとのレンズがあれば使う"""
        j = s.g.j["cameras"]
        v = np.full(F, np.degrees(j[s.nodes.n[s.camera]["camera"]]["perspective"]["yfov"]))
        for i in s.lens:
            e = s.nodes.n[i].get("extras", {})
            if "startFrame" in e: v[e["startFrame"]:e["endFrame"] + 1] = np.degrees(j[s.nodes.n[i]["camera"]]["perspective"]["yfov"])
        return v

    def show(s, R, f, fps):
        """読み直した背景を描画へ送る。図を見比べるため"""
        at, mats = np.array([f / fps]), s.__dict__.setdefault("mats", {})
        for (name, key), i in s.parts.items():
            P, A, V, N = s.mesh(i)
            M = s.nodes.world(i, at)[0]
            part = s.__dict__.setdefault("shown", {}).get((name, key))
            if part is None:
                for q in P:
                    if q["material"] in mats: continue
                    m, look = s.g.j["materials"][q["material"]], Looks(s.g, LIMIT)
                    look.images = s.__dict__.setdefault("images", {})
                    p = m["pbrMetallicRoughness"]
                    t = look.image(p["baseColorTexture"]) if "baseColorTexture" in p else None
                    mats[q["material"]] = Material(m["name"], tuple(p["baseColorFactor"][:3]), "world", texture=t, vcol="COLOR_0" in q["attributes"], alpha=p["baseColorFactor"][3], double=bool(m.get("doubleSided")),
                                                   ink=0, world=True, cutout=m.get("alphaMode") == "MASK")
                T = [s.g.acc(q["indices"]).reshape(-1, 3) for q in P]
                col = s.g.acc(A["COLOR_0"])[:, :3] if "COLOR_0" in A else next((s.g.acc(q["attributes"]["COLOR_0"])[:, :3] for q in P if "COLOR_0" in q["attributes"]), None)
                part = s.shown[name, key] = Part(f"{name}|{key}", V, np.concatenate(T).astype(np.int32), [mats[q["material"]] for q in P], np.concatenate([np.full(len(t), k) for k, t in enumerate(T)]),
                                                 N=N, col=col, uv=s.g.acc(A["TEXCOORD_0"]) if "TEXCOORD_0" in A else None)
            part.N = unit(N @ np.linalg.inv(M[:3, :3])) @ R_GLB_WORLD.T
            part.V = glb_to_world(V @ M[:3, :3].T + M[:3, 3])
            R.add(part)


def compare(stage, plan, path, limits=None):
    """場面GLBの背景・配置物・カメラ・灯りを、全コマで照合する。人物は含まない"""
    lim = LIMIT | dict(limits or {})
    s, w = SceneGlb(path), stage.world
    if w is None: raise ValueError("場面の無い作品です")
    F, fps = plan.F, plan.fps
    at = np.arange(F) / fps
    shots = [next(i for i, c in enumerate(plan.cams) if c.start <= f < c.start + c.n) for f in range(F)]
    events, total, peak = [], {}, dict(object_mm=0., normal_deg=0., camera_mm=0., camera_deg=0., lens_deg=0., light_mm=0.)

    def event(kind, **k):
        total[kind] = total.get(kind, 0) + 1
        if "frame" in k: k["shot"] = shots[k["frame"]]
        events.append(dict(kind=kind, **k))

    structure, video = [], []
    if s.twice: structure.append(f"同じ部品が2つあります: {s.twice[:5]}")
    looks, tracked, seen, count = Looks(s.g, lim), {o["key"] for o in w.tracked}, set(), 0
    w.update(0.)
    self_moving = set(w.update(0.)) - {n for o in w.tracked for n, *_ in o["spans"]}   # 花びら・水面のように自分で動く物
    move = []
    for p, key, a, b, faces in pieces(w):
        i = s.parts.get((p.name, key))
        seen.add((p.name, key))
        if i is None:
            event("missing", part=p.name, object=key)
            continue
        P, A, V, N = s.mesh(i)
        count += 1
        if len(V) != b - a:
            event("shape", part=p.name, object=key, what="点の数", glb=len(V), engine=b - a)
            continue
        ids = [k for k in np.unique(p.mat[faces])]
        if len(ids) != len(P):
            event("shape", part=p.name, object=key, what="材質の数", glb=len(P), engine=len(ids))
            continue
        for k, q in zip(ids, P):
            if not np.array_equal(rows(s.g.acc(q["indices"])), rows(p.T[faces[p.mat[faces] == k]] - a)): event("shape", part=p.name, object=key, what="面のつながり", material=p.mats[k].name)
            looks.check(p, p.mats[k], q["material"])
            if p.mats[k].vcol and p.col is not None:
                ok = "COLOR_0" in q["attributes"] and np.abs(s.g.acc(q["attributes"]["COLOR_0"])[:, :3] - np.clip(p.col[a:b, :3], 0, 1)).max() < 2e-3
                if not ok: event("shape", part=p.name, object=key, what="点の色", material=p.mats[k].name)
        if p.uv is not None and any(p.mats[k].texture is not None for k in ids):
            if "TEXCOORD_0" not in A or np.abs(s.g.acc(A["TEXCOORD_0"]) - p.uv[a:b]).max() > 1e-4: event("shape", part=p.name, object=key, what="画像の座標")
        M = s.nodes.world(i, at[:1])[0]
        e = np.linalg.norm(glb_to_world(V @ M[:3, :3].T + M[:3, 3]) - (w.update(0.).get(p.name, p.V) if key in tracked or p.name in self_moving else p.V)[a:b], axis=1)
        if key in tracked or p.name in self_moving or s.nodes.moves(i): move.append((p, key, a, b, i, V))
        else:
            far = m_to_mm(float(e.max()))
            peak["object_mm"] = max(peak["object_mm"], far)
            fine = lim["object_mm"] + 1.2e-4 * float(np.abs(V).max(initial=0))         # 遠い景色は、単精度の丸めの分だけゆるめる（1kmで0.12mm）
            if not far <= fine: event("object", part=p.name, object=key, mm=round(far, 3), frame=0, vertex=int(e.argmax()) + a)
        rest = normals(p.V, p.T, p.weld) if p.N is None else unit(p.N)
        used = np.unique(p.T[faces]) - a
        n = unit(N[used] @ np.linalg.inv(M[:3, :3])) @ R_GLB_WORLD.T
        c = np.einsum("ij,ij->i", n, rest[a:b][used])
        c = c[np.linalg.norm(rest[a:b][used], axis=1) > .5]
        turn = 0. if key in tracked or not len(c) else float(np.degrees(np.arccos(np.clip(c.min(), -1, 1))))    # 動く物の向きは、点の位置で分かる
        peak["normal_deg"] = max(peak["normal_deg"], turn)
        if turn > lim["normal_deg"]: event("shape", part=p.name, object=key, what="面の向き", deg=round(turn, 2))
    for k in [k for k in s.parts if k not in seen]: event("extra", part=k[0], object=k[1])

    own = {}
    if move:
        for f in range(F):
            moved = w.update(at[f])
            for p, key, a, b, i, V in move:
                M = s.nodes.world(i, at)[f]
                e = np.linalg.norm(glb_to_world(V @ M[:3, :3].T + M[:3, 3]) - np.asarray(moved.get(p.name, p.V))[a:b], axis=1)
                far = m_to_mm(float(e.max()))
                if key not in tracked and p.name in self_moving:
                    if far > own.get(p.name, (0,))[0]: own[p.name] = far, f
                    continue
                peak["object_mm"] = max(peak["object_mm"], far)
                if not far <= lim["object_mm"]: event("object", part=p.name, object=key, mm=round(far, 3), frame=f, vertex=int(e.argmax()) + a)
        for n, (mm, f) in own.items():
            if mm > lim["object_mm"]: video.append(dict(what="自分で動く背景", part=n, max_mm=round(mm, 1), frame=f, reason="場面GLBには配置キーの動きだけが入る"))
    if getattr(w, "fluid", None) is not None: video.append(dict(what="水面・波・雨", reason="描画のときにだけ作る形なので、場面GLBには入らない。川や池は底だけになる"))
    drawn = sorted({n for q in plan.shots for n, k in (("VFX", "vfx"), ("作画・画面効果", "fx"), ("字幕", "caption")) if q.get(k)})
    if drawn: video.append(dict(what="・".join(drawn), reason="絵へ重ねる効果なので、場面GLBには入らない"))
    # カメラ
    if s.camera is None: structure.append("カメラがありません")
    else:
        M = s.nodes.world(s.camera, at)
        view, eye = np.concatenate([c.view for c in plan.cams]), np.concatenate([c.eye for c in plan.cams])
        d = m_to_mm(np.linalg.norm(glb_to_world(M[:, :3, 3]) - eye, axis=1))
        R = R_WORLD_GLB @ view[:, :3, :3].transpose(0, 2, 1)
        c = np.degrees(2 * np.arcsin(np.clip(np.linalg.norm(M[:, :3, :3] - R, axis=(1, 2)) / 8 ** .5, 0, 1)))
        lens = np.array([c_.fov(i) for c_ in plan.cams for i in range(c_.n)])
        lens_ = np.abs(s.fov(F, fps) - lens)
        peak.update(camera_mm=float(d.max()), camera_deg=float(c.max()), lens_deg=float(lens_.max()))
        for f in np.flatnonzero(~((d <= lim["camera_mm"]) & (c <= lim["camera_deg"]))): event("camera", frame=int(f), mm=round(float(d[f]), 3), deg=round(float(c[f]), 4))
        zoom = [i for i, q in enumerate(plan.cams) if np.ptp([q.fov(k) for k in range(q.n)]) > lim["lens_deg"]]
        for f in np.flatnonzero(lens_ > lim["lens_deg"]):
            if shots[f] in zoom: continue
            event("lens", frame=int(f), glb=round(float(s.fov(F, fps)[f]), 3), engine=round(float(lens[f]), 3))
        for i in zoom:
            q = plan.cams[i]
            video.append(dict(what="カット内で変わるレンズ", shot=i, max_deg=round(float(lens_[q.start:q.start + q.n].max()), 2), reason="glTF の標準ではレンズを動かせない。カメラの extras.yfov に全コマの値を残す"))
        asp = s.g.j["cameras"][s.nodes.n[s.camera]["camera"]]["perspective"].get("aspectRatio")
        if abs((asp or 0) - plan.size[0] / plan.size[1]) > 1e-4: structure.append(f"画面の縦横比 {asp}")
    cuts = [int(c.start) for c in plan.cams[1:]]
    if cuts: video.append(dict(what="カットの境目", frames=cuts, reason="GLBはコマの間を補間するので、毎秒のコマ数を上げて再生すると、境目の1コマの間だけ前後のカットの途中が見える"))
    # 灯り
    sun = [q for q in s.lights if q[1]["type"] == "directional"]
    points = [q for q in s.lights if q[1]["type"] == "point"]
    want = np.asarray(lin(w.sky["sun_color"]), float) * w.sky["sun_power"]
    if len(sun) != 1: structure.append(f"太陽が {len(sun)} 個")
    else:
        from ..stage import orbit
        _, v = orbit([0., 0., 0.], w.sky["sun_yaw"], w.sky["sun_pitch"], 1.)
        a, b = s.nodes.world(sun[0][0], at[:1])[0][:3, :3] @ [0, 0, 1], R_WORLD_GLB @ v[2, :3]
        turn = float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))
        if turn > .1: event("light", what="太陽の向き", deg=round(turn, 2))
        if np.abs(np.multiply(sun[0][1]["color"], sun[0][1]["intensity"]) - want).max() > lim["light"] * max(1, want.max()): event("light", what="太陽の色と強さ")
    if len(points) != len(w.lights): structure.append(f"灯り {len(points)} 個（計算は {len(w.lights)} 個）")
    else:
        for f in (range(F) if w.tracked else range(1)):
            w.update(at[f])
            for k, ((i, q), (x, y, z, c, power, radius)) in enumerate(zip(points, w.lights)):
                mm = m_to_mm(float(np.linalg.norm(glb_to_world(s.nodes.world(i, at)[f][:3, 3]) - [x, y, z])))
                peak["light_mm"] = max(peak["light_mm"], mm)
                if mm > lim["light_mm"]: event("light", what="灯りの位置", light=k, frame=f, mm=round(mm, 3))
                if f == 0 and np.abs(np.multiply(q["color"], q["intensity"]) - np.maximum(c, 0) * power).max() > lim["light"] * max(1, power): event("light", what="灯りの色と強さ", light=k)
    for q in looks.events:
        total["material"] = total.get("material", 0) + 1
        events.append(q)
    order = "missing extra shape material object camera lens light".split()
    events.sort(key=lambda q: (order.index(q["kind"]), -q.get("mm", 0)))
    kept = [q for k in order for q in [e for e in events if e["kind"] == k][:KEPT]]
    r = dict(result=FAIL if structure or events else PASS if count else NONE, path=str(path), frames=F, pieces=count, moving=len(move), materials=looks.seen, lights=len(s.lights), structure=structure,
             counts=total, bad_frames=sorted({q["frame"] for q in events if "frame" in q}), limits=lim, max={k: round(v, 5) for k, v in peak.items()} | dict(image=round(looks.worst, 2)), events=kept, video_only=video)
    return r, s
