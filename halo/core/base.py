# Copyright (c) 2026 Lida
"""素体。GLB から髪と衣装を除いて取り込み、エンジン独自の形式（.npz＋.json＋画像）で持つ。"""
import hashlib, io, json, sys
import numpy as np
from .geom import *
from . import roles
from .rig import Rig
from .glb import Glb
# エリースの GLB から取り込む部品の名前の頭と、目印の位置。別の GLB では convert() に渡す
KEEP = ("Face.Head52", "Tongue", "Orbit.Backing", "Lash.", "L1 |", "L2 |", "L3 |", "L4 |", "Brow.", "Body_HipsSkin", "Body_Nails", "Elyse_InnerShorts")
LANDMARKS = dict(eye=[.122, .033, 1.361], mouth=[.139, 0, 1.318], nose=[.1479, 0, 1.3445], chin=[.119, 0, 1.2946], head_center=[.045, 0, 1.375])
DROP_BONES = ("Hair", "Skirt", "Side", "Trail", "Ponytail", "CTRL", "Collider")


def _edges(T): return np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1)


INNER = ("Oral", "Teeth", "Tongue", "Socket", "Orbital", "LidShade")   # 外から見えない面の材質名の頭


def clean(V, T, mat, extra, hole=.012, front=False):
    """取り込んだ網目の乱れを直す。extra: 点ごとの値の一覧（UV・色・重み・表情の差）。形・UV・表情は変えない。
    front: 開いた薄い板を正面（+X）へ向ける。
    つぶれた面を外す、枝分かれした辺の余分な面を外す、裏向きの閉じた塊を返す、hole m より小さい穴をふさぐ、全部の値が同じ点をまとめる（口の中と外は分けたまま）
    extra は UV・色・重み・表情の差の順。→ (残す点の番号, UV を取る点の番号, 三角, 材質, 報告)"""
    g = np.unique(np.round(np.concatenate([V, *extra[3:]], 1) / 1e-5).astype(np.int64), axis=0, return_inverse=True)[1].ravel(); q = g[T]   # 閉じた唇のように、表情で離れる点は別の点とみなす
    ok = (q[:, 0] != q[:, 1]) & (q[:, 1] != q[:, 2]) & (q[:, 0] != q[:, 2]); T, mat = T[ok], mat[ok]; rep = dict(flat=int((~ok).sum()), extra=0, flipped=0, filled=0)
    k = np.sort(g[T], 1); _, first = np.unique(k, axis=0, return_index=True); u = np.zeros(len(T), bool); u[first] = True; rep["extra"] += int((~u).sum()); T, mat = T[u], mat[u]   # 同じ3点を2回使う面
    for _ in range(4):   # 3面以上が集まる辺：ほかの辺がいちばん開いている小さい面を外す
        E, i, c = np.unique(_edges(g[T]), axis=0, return_inverse=True, return_counts=True); c3 = c[i.ravel()].reshape(3, -1); bad = np.flatnonzero((c3 > 2).any(0))
        if not len(bad): break
        A = np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1); drop = min(bad, key=lambda x: (-(c3[:, x] == 1).sum(), A[x])); T, mat = np.delete(T, drop, 0), np.delete(mat, drop); rep["extra"] += 1
    E, i, c = np.unique(_edges(g[T]), axis=0, return_inverse=True, return_counts=True); opened = (c[i.ravel()].reshape(3, -1) == 1).any(0); comp = components(g.max() + 1, g[T])[g[T[:, 0]]]
    for n in np.unique(comp):
        m = comp == n; o = V[T[m]].mean((0, 1)); v = np.einsum("ij,ij->i", V[T[m, 0]] - o, np.cross(V[T[m, 1]] - o, V[T[m, 2]] - o)).sum()
        w = opened[m].mean()
        if v < 0 and w < .2 or front and w >= .2 and np.cross(V[T[m, 1]] - V[T[m, 0]], V[T[m, 2]] - V[T[m, 0]])[:, 0].sum() < 0: T[m] = T[m][:, ::-1]; rep["flipped"] += int(m.sum())
    D = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); one = c[i.ravel()] == 1; nxt = {}; [nxt.setdefault(int(g[a]), []).append((int(g[b]), int(a), int(b), int(r % len(T)))) for r, (a, b) in zip(np.flatnonzero(one), D[one])]; seen, add, am, copy, paint = set(), [], [], [], []; known = {tuple(e) for e in E.tolist()}; face3 = {tuple(e) for e in np.sort(g[T], 1).tolist()}
    for s in list(nxt):
        if s in seen: continue
        loop, x = [], s
        while x in nxt and len(nxt[x]) == 1 and x not in seen and len(loop) < 24: seen.add(x); y, a, b, r = nxt[x][0]; loop.append((a, r)); x = y
        P = V[[a for a, _ in loop]] if loop else np.zeros((1, 3))
        inner = {tuple(sorted((int(g[loop[0][0]]), int(g[a])))) for a, _ in loop[2:-1]}   # ふさぐ面が作る辺が、もうある辺と重ならないこと
        if x == s and 3 <= len(loop) and np.linalg.norm(np.ptp(P, axis=0)) < hole and not inner & known and len({a for a, _ in loop}) == len(loop) and tuple(sorted(int(g[a]) for a, _ in loop)) not in face3:
            n0 = len(V) + len(copy); copy += [a for a, _ in loop]; paint += [loop[0][0]] * len(loop)   # ふさぐ面は、縁の1点の色だけを使う（画像の離れた所をまたがない）
            for j in range(1, len(loop) - 1): add.append((n0, n0 + j + 1, n0 + j)); am.append(mat[loop[0][1]])
            rep["filled"] += 1
    if add: T, mat = np.r_[T, np.array(add)], np.r_[mat, np.array(am)]
    deep = np.zeros((len(V), 1)); deep[T[(T < len(V)).all(1) & np.array([str(m).startswith(INNER) for m in mat])]] = 1   # 口の中と外の面は、同じ場所でも点を分ける（法線が別）
    src, uv = np.r_[np.arange(len(V)), np.array(copy, int)], np.r_[np.arange(len(V)), np.array(paint, int)]
    _, f, inv = np.unique(np.concatenate([V[src], extra[0][uv], *(np.asarray(x, float).reshape(len(V), -1)[src] for x in extra[1:]), deep[src]], 1).round(7), axis=0, return_index=True, return_inverse=True); o = np.argsort(f); rank = np.empty(len(f), int); rank[o] = np.arange(len(f)); T = rank[inv.ravel()][T]; use = np.unique(T); re = np.full(len(f), -1); re[use] = np.arange(len(use)); rep["merged"] = len(V) - len(f) + len(copy); return src[f[o][use]], uv[f[o][use]], re[T], mat, rep


def convert(src, name, keep=KEEP, landmarks=None, *, complete=False):
    """GLB（正面 +Z・左 +X・上 +Y）→ 骨格座標。complete は髪・衣装・付属の骨も取り込む。"""
    from PIL import Image
    from ..world.rain_garment import part_kind
    g = Glb(src); j = g.j; G, par = g.globals(); sw = lambda v: np.asarray(v, float)[..., [2, 0, 1]]; N = j["nodes"]; sk = j["skins"][0]; joints = sk["joints"]; ibm = g.acc(sk["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1); JM = np.array([G[a] @ b for a, b in zip(joints, ibm)]); jn = [N[a]["name"] for a in joints]; out, info = {}, dict(name=name, parts=[], images={}, materials={})
    head = {n: sw(G[a][:3, 3]) for a, n in zip(joints, jn)}; pn = {}
    for a, n in zip(joints, jn):
        p = par.get(a)
        while p is not None and p not in joints: p = par.get(p)
        pn[n] = N[p]["name"] if p is not None else None
    if complete:
        # 別の画像を使う同名材質が後から上書きされないよう区別する。
        used = set()
        for i, mat in enumerate(j["materials"]):
            key = mat.get("name") or f"material_{i}"
            while key in used: key += f".{i}"
            mat["name"] = key
            used.add(key)
    drop = set() if complete else {n for n in jn if any(k.lower() in n.lower() for k in DROP_BONES)}
    bones = {}
    for n in jn:
        if n in drop: continue
        kids = [c for c in jn if pn[c] == n and c not in drop]; main = [c for c in kids if not any(k in c for k in ("Bend", "Axilla", "Lid", "Brow", "Thumb"))]; t = head[(main or kids)[0]] if kids else head[n] + (unit(head[n] - head[pn[n]]) * .022 if pn[n] else [0, 0, .1])
        if n == "Head": t = head[n] + [0, 0, .17]
        q = pn[n]
        while q in drop: q = pn[q]
        bones[n] = dict(head=head[n].tolist(), tail=np.asarray(t, float).tolist(), parent=q)
    tn = None
    for i, nd in enumerate(N):
        if "mesh" not in nd or (not complete and not nd.get("name", "").startswith(tuple(keep))): continue
        me = j["meshes"][nd["mesh"]]; names = me.get("extras", {}).get("targetNames", []); V, T, U, C, W, K, M, o = [], [], [], [], [], {n: [] for n in names}, [], 0
        for q in me["primitives"]:
            A = q["attributes"]; v = g.acc(A["POSITION"]).astype(float); n = len(v); w = np.zeros((n, len(jn)))
            if "JOINTS_0" in A and "skin" in nd:
                J, x = g.acc(A["JOINTS_0"]).astype(int), g.acc(A["WEIGHTS_0"]).astype(float); np.add.at(w, (np.repeat(np.arange(n), J.shape[1]), J.ravel()), x.ravel()); B = np.einsum("vj,jab->vab", w, JM)
            else:
                p = i
                while p is not None and p not in joints: p = par.get(p)
                w[:, jn.index(N[p]["name"]) if p is not None else jn.index("Head")] = 1; B = np.repeat(G[i][None], n, 0)
            V.append(sw(np.einsum("vab,vb->va", B[:, :3, :3], v) + B[:, :3, 3])); W.append(w); T.append(g.acc(q["indices"]).reshape(-1, 3).astype(int) + o); U.append(g.acc(A["TEXCOORD_0"])[:, :2] if "TEXCOORD_0" in A else np.zeros((n, 2))); C.append(g.acc(A["COLOR_0"])[:, :3].astype(float) if "COLOR_0" in A else np.ones((n, 3))); mn = j["materials"][q["material"]]["name"]; M += [mn] * len(T[-1]); o += n
            for k, t in zip(names, q.get("targets", [])): K[k].append(sw(np.einsum("vab,vb->va", B[:, :3, :3], g.acc(t["POSITION"]).astype(float))))
            m = j["materials"][q["material"]]; pb = m.get("pbrMetallicRoughness", {}); tx = pb.get("baseColorTexture"); info["materials"][mn] = dict(color=pb.get("baseColorFactor", [1, 1, 1, 1]), image=j["textures"][tx["index"]]["source"] if tx else None, vcol="COLOR_0" in A)
            if m.get("alphaMode") in ("MASK","BLEND"):
                info["materials"][mn]["cutoff"] = m.get("alphaCutoff",.5) if m["alphaMode"]=="MASK" else .5
        V, T, W = np.concatenate(V), np.concatenate(T), np.concatenate(W); M = np.array(M); U, C = np.concatenate(U), np.concatenate(C); K = {k: np.concatenate(x) for k, x in K.items() if x}
        if not complete and nd["name"].startswith(("Face", "Body_Hips")):   # 体に残った衣装の切れ端を外す
            c = components(len(V), T); wd = weld(V, 1e-5); c = components(wd.max() + 1, wd[T])[wd]; cnt = np.bincount(c); top = np.full(len(cnt), -9.); np.maximum.at(top, c, V[:, 2]); bad = (cnt < 260) & (top < 1.2) if nd["name"].startswith("Face") else cnt < cnt.max(); t = ~bad[c[T[:, 0]]]; T, M = T[t], M[t]
        use = np.unique(T); re = np.full(len(V), -1); re[use] = np.arange(len(use)); T = re[T]; keep2, uvk, T, M, rep = clean(V[use], T, M, [U[use], C[use], W[use], *[d[use] for d in K.values()]], front=nd["name"].startswith("Lash")); U = U[use[uvk]]; use = use[keep2]; V, C, W = V[use], C[use], W[use]; k = nd["name"]; info.setdefault("cleaned", {})[k] = rep if any(rep.values()) else {}; mats = sorted(set(M)); idx = len(info["parts"]); nz = [b for b in range(len(jn)) if W[:, b].max() > 1e-4 and jn[b] not in drop]
        info["parts"].append(dict(name=k, mats=mats, bones=[jn[b] for b in nz], keys=list(K))); out |= {f"{idx}_V": V.astype(np.float32), f"{idx}_T": T.astype(np.int32), f"{idx}_uv": U.astype(np.float32), f"{idx}_col": C.astype(np.float32), f"{idx}_mat": np.array([mats.index(x) for x in M], np.uint8), f"{idx}_W": W[:, nz].astype(np.float32)}
        for a, (kn, d) in enumerate(K.items()): d = d[use]; h = np.flatnonzero(np.abs(d).max(1) > 1e-7); out[f"{idx}_k{a}i"] = h.astype(np.int32); out[f"{idx}_k{a}d"] = d[h].astype(np.float32)
    d = ROOT / "assets/base" / name; d.mkdir(parents=True, exist_ok=True)
    masked = {info["materials"][n]["image"] for p in info["parts"] if part_kind(p["name"])
              for n in p["mats"] if "cutoff" in info["materials"][n]}
    for m in info["materials"].values():
        if m["image"] is not None and str(m["image"]) not in info["images"]:
            alpha = m["image"] in masked
            im = Image.open(io.BytesIO(g.image(m["image"]))).convert("RGBA" if alpha else "RGB")
            f = f"{m['image']}.jpg" if im.width > 1024 and not alpha else f"{m['image']}.png"
            if im.width > 2048 and not alpha: im = im.resize((2048, 2048), Image.LANCZOS)
            im.save(d / f, quality=95)
            info["images"][str(m["image"])] = f
    info["bones"] = bones; info["roles"] = {n: roles.guess(n) for n in info["materials"]}; info |= {k: v for k, v in dict(hip_skin="Body_HipsSkin", underwear="Elyse_InnerShorts").items() if any(q["name"] == v for q in info["parts"])}; info["landmarks"] = landmarks or LANDMARKS; np.savez_compressed(d / "base.npz", **out); (d / "base.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), "utf8"); return info


def _sig(z, i): h = hashlib.sha1(); [h.update(np.ascontiguousarray(z[f"{i}_{k}"]).tobytes()) for k in "VTW"]; return h.hexdigest()


def save_pose(name, keys):
    """姿勢の補正を assets/base/<名前>/pose.npz に保存する。keys: {部品名: {"Pose.…": 差 (n,3)}}（骨格の座標・休止の形への差）。
    作ったときの形・面・重みの印を付け、どれかが変わったら Base は使わない"""
    d = ROOT / "assets/base" / name; info = json.loads((d / "base.json").read_text("utf8")); z = np.load(d / "base.npz"); at = {p["name"]: i for i, p in enumerate(info["parts"])}; head, out = [], {}
    for part, ks in keys.items():
        i = at[part]; n = len(z[f"{i}_V"])
        for k, v in ks.items():
            v = np.asarray(v, float)
            if not k.startswith("Pose."): raise ValueError(f"{k}: 姿勢の補正の名前は Pose. で始めてください")
            if v.shape != (n, 3) or not np.isfinite(v).all(): raise ValueError(f"{part} の {k}: 差は ({n}, 3) の有限の値にしてください")
            m = len(head); h = np.flatnonzero(np.abs(v).max(1) > 1e-7); out[f"{m}i"], out[f"{m}d"] = h.astype(np.int32), v[h].astype(np.float32); head.append([part, k, _sig(z, i)])
    np.savez_compressed(d / "pose.npz", head=json.dumps(head, ensure_ascii=False), **out); return d / "pose.npz"


class Base:
    """読み込んだ素体。parts は名前 → Part"""
    def __init__(s, name="elyse"):
        from PIL import Image
        if Path(name).name.casefold() == "lida_look":
            raise ValueError("この試験素体は廃止済みです。projects/lida または elyse_body63 を使用してください")
        d = ROOT / "assets/base" / name; s.info = json.loads((d / "base.json").read_text("utf8")); s.roles = roles.table(s.info); z = np.load(d / "base.npz"); s._drive = None; s.rig = s._rig(); s.parts = {}; s.chains = []; img = {k: np.asarray(Image.open(d / f)) for k, f in s.info["images"].items()}; s.landmarks = {k: np.array(v) for k, v in s.info["landmarks"].items()}
        for i, p in enumerate(s.info["parts"]):
            V = z[f"{i}_V"].astype(float); keys = {}
            for a, k in enumerate(p["keys"]): q = np.zeros_like(V); q[z[f"{i}_k{a}i"]] = z[f"{i}_k{a}d"]; keys[k] = q
            mats = []
            for m in p["mats"]:
                x = s.info["materials"][m]
                tex = img[str(x["image"])] if x["image"] is not None else None
                if "cutoff" in x:
                    from ..world.rain_garment import part_kind
                    if part_kind(p["name"]):
                        # 同じ画像を不透明な別部品と共有しても、抜きはこの材質だけ。
                        tex = np.full((1,1,4),255,np.uint8) if tex is None else tex.copy()
                        tex[:,:,3] = (tex[:,:,3].astype(float)*x["color"][3] >= 255*x["cutoff"])*255
                elif tex is not None and tex.shape[-1]==4:
                    tex = tex[:,:,:3]
                mats.append(Material(m, tuple(x["color"][:3]), "skin", texture=tex, vcol=x["vcol"], behind=p.get("behind", 0.)))      # behind は部品ごと。裏地に書く
                mats[-1].kind = s.roles[m]
                if x.get("flat"): mats[-1].role = "flat"      # 光を受けない（絵の色のまま）
                for k in ("ink_color", "shade"):      # 線の色と影の色（素体が決めている材質だけ）
                    if x.get(k) is not None: setattr(mats[-1], k, tuple(x[k]))
                if x.get("rim") is not None: mats[-1].rim = float(x["rim"])      # 縁に足す光の強さ
            uv = z[f"{i}_uv"].astype(float)
            if q := p.get("uv"): q = np.array(q, float); uv[q[:, 0].astype(int)] = q[:, 1:]      # 貼り違いの直し [[点, u, v], …]（halo/mesh/paste.py の mend）
            W = z[f"{i}_W"]; s.parts[p["name"]] = Part(p["name"], V, z[f"{i}_T"], mats, z[f"{i}_mat"], uv=uv, col=z[f"{i}_col"].astype(float), ink=np.ones(len(V)), W={b: W[:, a].astype(float) for a, b in enumerate(p["bones"])}, keys=keys, weld=weld(V, 1e-5))
        f = d / "pose.npz"
        if f.is_file():
            q = np.load(f); sig = {p["name"]: _sig(z, i) for i, p in enumerate(s.info["parts"])}; old = set()
            for m, (part, k, h) in enumerate(json.loads(str(q["head"]))):
                if sig.get(part) != h: old.add(part); continue
                v = np.zeros_like(s.parts[part].V); v[q[f"{m}i"]] = q[f"{m}d"]; s.parts[part].keys[k] = v
            if old: print(f"注意: {name} の {'、'.join(sorted(old))} は形か重みが変わったので、姿勢の補正（pose.npz）を使いません。作り直してください", file=sys.stderr)
        if s._drive is None and any(k.startswith("Pose.") for p in s.parts.values() for k in p.keys): from ..body import drive; s._drive = drive
        if q := s.info.get("bends"): from ..bends import mend; mend.apply(s, q)      # 素体が持つ、曲げ崩れの直し（書き方は bends.json と同じ）
        if q := s.info.get("lap"): from ..bends import lap; lap.shade(s, q)      # 脚を上げると太ももへ載る布の、陰影の向き
        s.height = float(max(p.V[:, 2].max() for p in s.parts.values()))
    def _rig(s):
        """素体を作った側が骨格と姿勢の補正を持っていれば、それを使う"""
        if "humanoid" in s.info:
            from ..move.humanoid import adapt
            s.bone_names = adapt(s.info)
        if s.info.get("made_by") != "halo.body": return Rig(s.info["bones"])
        from ..body import drive; from ..body.rig import BodyRig
        s._drive = drive; return BodyRig(s.info["bones"])
    def drive(s, D):
        """姿勢 D (骨,F,3,3) から決まる形の補正 {キー: (F,)}。無い素体では空"""
        return s._drive(s.rig, D) if s._drive else {}
    @property
    def face(s):
        """顔の部品。base.json の "face" に名前があればそれ、無ければ表情などのキーがいちばん多い部品"""
        return s.parts[s.info["face"]] if "face" in s.info else max(s.parts.values(), key=lambda p: (len(p.keys), len(p.V)))
    def add(s, part):
        """制作中の重みは本数を制限せず、表示・出力時に選ぶ。"""
        if part.W:
            total = sum(np.maximum(w, 0.) for w in part.W.values())
            if any(np.any(w < 0) for w in part.W.values()) or np.any((total > 0) & (total != 1)):
                divisor = np.where(total > 0, total, 1.)
                part.W = {n: np.maximum(w, 0.) / divisor for n, w in part.W.items()}
        s.parts[part.name] = part
        return part
    def store(s, src, name):
        """形・キー・面を変えた素体を、src の材質・画像・骨と一緒に assets/base/<name>/ へ書く。部品の並びは src のまま。
        新しい材質や画像は s.info の materials・images に足しておく"""
        d, e = ROOT / "assets/base" / src, ROOT / "assets/base" / name; info = json.loads((d / "base.json").read_text("utf8")); e.mkdir(parents=True, exist_ok=True); z = {}; have = {q["name"] for q in info["parts"]}; info["parts"] += [dict(name=n, bones=[]) for n in s.parts if n not in have]
        if "humanoid" in s.info:
            info["bones"] = s.info["bones"]
            info.pop("humanoid",None)
        for i, q in enumerate(info["parts"]):
            p = s.parts[q["name"]]; bones = [k for k in p.W if np.any(p.W[k])] if isinstance(p.W, dict) else q["bones"]; q |= dict(mats=[m.name for m in p.mats], bones=bones, keys=list(p.keys))
            z |= {f"{i}_V": p.V.astype(np.float32), f"{i}_T": np.asarray(p.T).astype(np.int32), f"{i}_uv": p.uv.astype(np.float32), f"{i}_col": p.col.astype(np.float32), f"{i}_mat": np.asarray(p.mat).astype(np.uint8), f"{i}_W": np.stack([p.W[k] for k in bones], 1).astype(np.float32)}
            for a, v in enumerate(p.keys.values()): h = np.flatnonzero(np.abs(v).max(1) > 1e-7); z[f"{i}_k{a}i"], z[f"{i}_k{a}d"] = h.astype(np.int32), v[h].astype(np.float32)
        info |= dict(name=name, landmarks={k: np.asarray(v, float).tolist() for k, v in s.landmarks.items()}, materials=s.info["materials"], images=s.info["images"], roles=s.info.get("roles", info.get("roles")), store=src); np.savez_compressed(e / "base.npz", **z); (e / "base.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), "utf8")
        for f in info["images"].values():
            if d != e and (d / f).is_file(): (e / f).write_bytes((d / f).read_bytes())
        return e
    def warp(s, fn, names=None):
        """fn(P, part, 休止の点) → 新しい点。表情の行き先にも同じ変形を掛ける"""
        for n in names or list(s.parts):
            p = s.parts[n]; b = p.V.copy(); v = fn(b.copy(), p, b)
            for k, d in p.keys.items():
                # ほとんどの補正は一部の点だけ。変形自体は周囲を参照し得るので全点を渡す。
                x, y, z = d.T
                h = np.flatnonzero(np.maximum(np.maximum(np.abs(x), np.abs(y)), np.abs(z)) > 0)
                if len(h):
                    d = d.copy()
                    q = fn(b + d, p, b)
                    d[h] = q[h] - v[h]
                    p.keys[k] = d
            p.V = v
