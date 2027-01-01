# Copyright (c) 2026 Lida
"""形を直接直す。設定画のコマの上で「ここをつかんで、ここへ」と書くと、その場所の立体が動く。

    d = Desk("projects/<名前>")                                        組み立てて待つ（see.Board に、直しの積み重ねを足した物）
    d.do("grab", view=("body8", 2), at=(.61, .16), to=(.60, .16), r=40)   絵の上の位置（コマの横・縦 0〜1）でつかんで動かす。r は及ぶ半径 mm。core を足すと、その半径の中は形を保ったまま動く
    d.do("push", view=("body8", 2), at=(.6, .2), r=30, mm=-4)             面の向きへふくらませる・へこませる
    d.do("smooth", view=…, at=…, r=30, amount=.5)                       ならす
    d.do("scale", view=…, at=…, r=60, by=(1, .95, 1))                    前後・左右・上下の倍率
    d.do("turn", view=…, at=…, r=60, deg=5, axis="y")                    回す（x 前後の軸、y 左右の軸、z 上下の軸）
    d.follow({"body8": [0, 2]}, box=(.4, .02, .2, .22), r=45)           補正ガイドの矢印に沿って動かす。複数の向きを1つの動きにまとめる。
                                                                        絵の線が別の物（髪・飾り・服）なら引っぱられて崩れる。同じ物の線だけが入る範囲で使い、必ず見て決める
    d.undo(); d.save()                                                 1つ戻す・projects/<名前>/edits.json へ残す

直しは点の番号でなく場所で覚えるので、寸法や網目を作り直しても当て直せる。元の形は変えず、edits.json を消せば戻る。
mirror=True（初期値）で左右を同じに動かす。parts に部品名の先頭を書くと、その部品だけを動かす（書かなければ、及ぶ範囲の全部品）。
表情・骨の重み・陰影の向きは、動いた形に付いて行く。面を増やす・切る操作は、まだ無い。"""
import json
import numpy as np
from .core.geom import lin, normals, Fan, unit, weld, follow_normals
from .see import Board, lines, moves
from .spec import validate_edits
AXIS = dict(x=0, y=1, z=2)


def inside(P, at, r):
    """中心から半径 r の箱に入る点の番号（球で調べる前の絞り込み）"""
    i = np.flatnonzero(np.abs(P[:, 2] - at[2]) <= r); i = i[np.abs(P[i, 0] - at[0]) <= r]; return i[np.abs(P[i, 1] - at[1]) <= r]


def near(P, at, r, core=0.):
    """中心から core までは 1、半径 r で 0 になる、なめらかな重み"""
    at = np.asarray(at); i = inside(P, at, r + 1e-9); t = np.maximum(np.linalg.norm(P[i] - at, axis=1) - core, 0) / max(r - core, 1e-6); w = np.zeros(len(P)); w[i] = np.where(t < 1, (1 - np.clip(t, 0, 1) ** 2) ** 2, 0.); return w


def field(q, P, N=None, T=None, g=None):
    """直し q が、点 P (n,3) をどれだけ動かすか (n,3)。m。q は左右のどちらか片方の分"""
    k, r = q["op"], q["r"] / 1000
    if k == "follow":
        C, W = np.asarray(q["c"]), np.asarray(q["w"]); lo, hi = C.min(0) - 3 * r, C.max(0) + 3 * r; i = np.flatnonzero(((P > lo) & (P < hi)).all(1)); D = np.zeros_like(P)
        for a in range(0, len(i), 20000): j = i[a:a + 20000]; D[j] = np.exp(-((P[j, None] - C[None]) ** 2).sum(2) / (2 * r * r)) @ W
        return D
    c = np.asarray(q["at"]); w = near(P, c, r, q.get("core", 0) / 1000)[:, None]
    if k == "grab": return w * np.asarray(q["move"]) / 1000
    if k == "push": A, B = q["face"]; i = np.flatnonzero(w[:, 0]); D = np.zeros_like(P); D[i] = w[i] * unit(np.exp(-((P[i, None] - A[None]) ** 2).sum(2) / (2 * (r * .45) ** 2)) @ B + 1e-12) * q["mm"] / 1000; return D
    if k == "scale": return w * (P - c) * (np.asarray(q["by"], float) - 1)
    if k == "turn": a = np.radians(q["deg"]); e = np.eye(3)[AXIS[q["axis"]]]; X = P - c; return w * (X * np.cos(a) + np.cross(e, X) * np.sin(a) + np.outer(X @ e, e) * (1 - np.cos(a)) - X)
    if k == "smooth":
        h = np.zeros(g.max() + 1, bool); h[g[w[:, 0] > 0]] = True; T = T[h[g[T]].any(1)]      # 動く点に触れる面だけを数える
        if not len(T): return np.zeros_like(P)
        h[:] = False; h[g[T]] = True; v = np.flatnonzero(h[g]); a = np.cumsum(h) - 1; full, g = np.zeros_like(P), a[g]; k = g[v]; n = int(h.sum())      # その面の点だけに番号を振り直す
        Q = np.zeros((n, 3)); np.add.at(Q, k, P[v]); Q /= np.bincount(k)[:, None]; u = np.zeros((n, 1)); np.maximum.at(u, k, w[v])
        E = np.unique(np.sort(g[np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])], 1), axis=0); E = E[E[:, 0] != E[:, 1]]; m = np.maximum(np.bincount(E.ravel(), minlength=n), 1)[:, None]; Z = Q.copy(); s = q.get("amount", .5)
        lone = np.zeros(n, bool); e2, c2 = np.unique(np.sort(np.concatenate([g[T[:, [0, 1]]], g[T[:, [1, 2]]], g[T[:, [2, 0]]]]), 1), axis=0, return_counts=True); lone[e2[c2 == 1].ravel()] = True; u[lone] = 0      # 開いた縁は動かさない
        for i in range(2 * q.get("times", 6)): A = np.zeros((n, 3)); np.add.at(A, E[:, 0], Z[E[:, 1]]); np.add.at(A, E[:, 1], Z[E[:, 0]]); Z += u * (s if i % 2 == 0 else -s * .94) * (A / m - Z)      # 縮みを戻しながらならす
        full[v] = (Z - Q)[k]; return full
    raise ValueError(f"知らない直し方です: {k}（grab・push・smooth・scale・turn・follow）")


def facing(b, q):
    """押す向き：つかんだ所の表側の面だけから、なめらかな向きを作る材料 (点, 向き)。口の中や歯の細かい面が、ばらばらに動かないように"""
    c, r = np.asarray(q["at"], float), q["r"] / 1000; best = None
    for n, p in b.parts.items():
        if not p.W or n in getattr(b, "helpers", ()) or q.get("parts") and not n.startswith(tuple(q["parts"])): continue
        i = inside(p.V, c, r + 1e-9) if best is None or best[0] <= r else slice(None); i = i if isinstance(i, slice) or len(i) else slice(None) if best is None or best[0] > r else i
        if isinstance(i, slice) or len(i): d = np.linalg.norm(p.V[i] - c, axis=1); j = int(d.argmin()); best = min(best or (9., None, 0), (d.min(), n, j if isinstance(i, slice) else int(i[j])), key=lambda x: x[0])      # 半径の中に点があれば、その中だけで探す
    p = b.parts[best[1]]; j = np.union1d(np.flatnonzero(np.linalg.norm(p.V - c, axis=1) < 1.3 * r), best[2]); M = Fan(p.T, p.weld if p.weld is not None else weld(p.V, 1e-6)).normals(j, p.V)[0]; N = np.zeros_like(p.V); N[j] = M; i = j[(np.linalg.norm(p.V[j] - c, axis=1) < 1.3 * r) & (M @ N[best[2]] > .2)]; i = i[np.unique(np.round(p.V[i] / (r * .15)), axis=0, return_index=True)[1]]; return p.V[i], N[i]


def flip(q):
    """左右を入れ替えた直し"""
    q = dict(q); m = np.array([1, -1, 1.])
    if q["op"] == "follow": q["c"], q["w"] = np.asarray(q["c"]) * m, np.asarray(q["w"]) * m; return q
    q["at"] = np.asarray(q["at"]) * m
    if "face" in q: q["face"] = tuple(x * m for x in q["face"])
    if "move" in q: q["move"] = np.asarray(q["move"]) * m
    if q["op"] == "turn" and q["axis"] != "y": q["deg"] = -q["deg"]
    return q


def _movement(ops, points, triangles=None, groups=None):
    changes = [field(x, points, None, triangles, groups) for x in ops]
    if len(changes) == 1 or ops[0]["op"] == "follow":
        return sum(changes)
    # 中央の左右が重なる所では、二重に動かさない。
    a, z = (near(points, x["at"], x["r"]/1000, x.get("core", 0)/1000)[:, None] for x in ops)
    return (changes[0]*a + changes[1]*z) / np.maximum(a+z, 1e-9)


def _move_eyes(part, ops, rest):
    """目を閉じた点にも同じ空間変形を掛け、編集後の静止形からの差に戻す。"""
    if ops[0]["op"] == "smooth":
        return  # 隣接点を使う平滑化は空間変形ではない
    for name, delta in getattr(part, "keys", {}).items():
        if not name.startswith("eye"):
            continue
        ids = np.flatnonzero(delta.any(axis=1))
        if not len(ids):
            continue
        change = _movement(ops, part.V[ids] + delta[ids]) - rest[ids]
        if change.any():
            updated = delta.copy()
            updated[ids] += change
            part.keys[name] = updated


def apply(b, ops, skip=(), *, only=None, marks=True):
    """人物 b（Base）へ直しを順に当てる。部品の形と陰影の向き、顔の目印を動かす → 動いた部品の名前"""
    validate_edits(ops)
    done = set()      # skip この名前の部品は、parts で名指しされたときだけ動かす
    for q in ops:
        if q.get("solver") == "arap":
            from .geo.surface import offsets
            n = q["parts"][0]
            if n not in b.parts or (only is not None and n not in only) or n in skip:
                continue
            p = b.parts[n]
            if not p.W or n in getattr(b, "helpers", ()):
                raise ValueError(f"ARAP の対象にできない部品です {n}")
            handles = [q]
            if q.get("mirror", True) and abs(q["at"][1]) >= 1e-4:
                handles.append(flip(q))
            d = offsets(p.V, p.T, handles, p.weld)
            if np.abs(d).max() >= 1e-7:
                if p.N is not None:
                    p.N = follow_normals(unit(p.N), normals(p.V, p.T, p.weld), normals(p.V+d, p.T, p.weld))
                p.V = p.V + d
                done.add(n)
            continue
        if q.get("parts") and not any(n.startswith(tuple(q["parts"])) and p.W for n,p in b.parts.items()):
            continue  # 部品別プレビューや、服を追加する前の組み立て
        if q["op"] == "push": q = dict(q, face=facing(b, q))
        both = [q] + ([flip(q)] if q.get("mirror", True) else []); c = np.asarray(q.get("at", (1, 1, 1))); on_mid = q["op"] != "follow" and abs(c[1]) < 1e-4
        for n, p in b.parts.items():
            if only is not None and n not in only: continue
            if not p.W or (not n.startswith(tuple(q["parts"])) if q.get("parts") else n in skip): continue
            if q["op"] != "follow" and not any((np.linalg.norm(p.V[inside(p.V, a, q["r"] / 1000 + 1e-9)] - a, axis=1) <= q["r"] / 1000).any() for a in (np.asarray(x["at"], float) for x in both)): continue      # 届かない部品は計算しない
            g = p.weld if p.weld is not None else weld(p.V, 1e-6)
            ops_here = both[:1] if on_mid else both
            D = _movement(ops_here, p.V, p.T, g)
            if np.abs(D).max() < 1e-7: continue
            _move_eyes(p, ops_here, D)
            V, p.V = p.V, p.V + D; done.add(n)
            if p.N is not None: f = Fan(p.T, g); i = f.touched(np.flatnonzero(D.any(1))); N = np.array(p.N, float); N[i] = follow_normals(unit(N[i]), *f.normals(i, V, p.V)); p.N = N      # 向きが変わるのは、動いた点に触れる面の点だけ
        if marks and q["op"] in ("grab", "follow", "scale"):
            for k, v in list(b.landmarks.items()):
                v = np.asarray(v, float)
                if v.shape == (3,): b.landmarks[k] = v + sum(field(x, v[None])[0] for x in (both[:1] if on_mid else both))
    return done


def saved_ops(folder):
    """未保存と、全操作を取り消して保存した空配列を区別する。"""
    from pathlib import Path
    from .spec import read_design
    folder = Path(folder)
    return read_design(folder, "edits") if (folder / "edits.json").exists() else None


def read_ops(folder):
    return saved_ops(folder) or []


def serialized(ops):
    return json.dumps(ops, ensure_ascii=False, default=lambda a: np.asarray(a).tolist())


def prepare(b, folder):
    """点の操作が指定している形（体型・かかと）を先に復元する。"""
    from .body import form
    form.load(b, folder)
    return heeled(b, folder)


def heeled(b, folder):
    """かかとの高さに合わせて足首から先を下げる（shoes.json）→ 靴の設計。無ければ None"""
    path = folder / "shoes.json"
    shoes = json.loads(path.read_text("utf8")) if path.exists() else None
    if shoes:
        from .make.gown import heels
        heels(b, float(shoes.get("heel", .05)))
    return shoes


def own_edits(b, ops, made):
    # 体に合わせて追加した服には名指しされた操作だけを再生する。
    selected = []
    for q in ops:
        if q.get("solver") == "arap":
            if q["parts"][0] in made: selected.append(q)
            continue
        if q.get("parts"):
            names = [n for n in made if n.startswith(tuple(q["parts"]))]
            if names: selected.append(dict(q, parts=names))
    return apply(b, selected, only=set(made), marks=False)


def restore(b, folder, ops=...):
    """faces.json 適用後、描画・検査・書き出しの前に一度だけ呼ぶ。"""
    if ops is ...: ops = saved_ops(folder)
    if ops is None:
        if not getattr(b, "model_edits", None): return
        ops = []
    shoes = prepare(b, folder)
    apply(b, ops)
    if shoes or (folder / "models").is_dir() or getattr(b, "model_edits", None):
        made = []
        def own(p):
            b.parts[p.name] = p
            made.append(p.name)
        build_parts(b, folder, shoes, own)
        own_edits(b, ops, made)


PARTS = ("made", "rims", "face", "snug", "torso", "under", "riders", "shells", "wide", "over", "feet", "close", "pending", "steps", "tailor", "shoes")      # 服を組む間に持ち回る物


def build_parts(b, folder, shoes, own):
    """編集窓と出力で同じ形状・骨の重みを作り、登録先だけを切り替える。"""
    w = parts_begin(b, folder, shoes)
    for file in sorted((folder / "models").glob("*.json")): parts_file(b, file, w, own)
    parts_end(b, w, own)


def parts_begin(b, folder, shoes, fits=None):
    """服を組む準備。parts_file を1つずつ、最後に parts_end を呼ぶ（halo/person.py が、途中の結果を残すのに使う）"""
    if (shoes or {}).get("last"):      # 靴型のある作品：靴をはく足を、靴型の足に合わせてから服を着せる（halo/sew/last.py）
        from .sew import last
        last.wear(b, last.read(folder / shoes["last"]))
    made, rims, face, snug = {}, {}, {}, set()
    torso = set(); under = []      # "cover": true の布：すっぽり覆う布（下ばき・タイツ）。縁から離れた所の肌は描かない
    riders, shells, wide, over, feet = [], [], {}, {}, set()
    close = []      # "follow": true の布：肌にぴったり付く（下ばき・手袋）。体と同じ重みと、曲げの補正をそのまま受け取る
    pending = {}
    steps = getattr(b, "model_edits", ())
    from .sew import fit
    tailor = fit.read(folder, b, fits)      # 体型の違う人の寸法で書いた服（"fit"）：その体へ写して仕立て、逆に戻す
    return {"made": made, "rims": rims, "face": face, "snug": snug, "torso": torso, "under": under, "riders": riders, "shells": shells, "wide": wide, "over": over, "feet": feet, "close": close, "pending": pending, "steps": steps, "tailor": tailor, "shoes": shoes}


def _garment(file, text, V, T, joints, layers, present):
    """骨の重みを付ける前の形と、次の服へ渡す面・縁だけを一緒に保存する。"""
    from . import poly
    before = [dict(items) for items in layers]
    parts, rims, face = maps = [layer.copy() for layer in before]
    against = dict(V=V, T=T, at=dict(joints), parts=parts, rims=rims, face=face, _surfaces={})
    made = poly.build(json.loads(text), file, against)
    return made, [{k: v for k, v in layer.items() if k not in old}
                  for layer, old in zip(maps, before)]


def _clothes(q, text, file, f, rig, tailor, made, rims, face, shoes=None):
    from . import poly
    from .core import stages
    V, T = tailor.V if tailor else f.V, f.T
    at = tailor.at if tailor else {x: rig.H[k] for x, k in rig.i.items()}
    if (shoes or {}).get("last") and any("shoe" in p for p in q["parts"]):      # 靴型（halo/sew/last.py）：靴は、素足を作り直しても変わらないように、決めた足の形から作る
        from .sew import last
        V, T = last.swap(V, T, last.read(file.parent.parent / shoes["last"]), [at["Foot.L"], at["Foot.R"]])
    # shell の網目と体型合わせは後段でも書き換える。既存の部品を置き換える指定も直接組む。
    layers = (made, rims, face)
    if (not stages.recording() or tailor or not q["parts"] or any(k.startswith("#shell ") for k in rims)
            or any("shell" in p or any(p["name"] in layer for layer in layers) for p in q["parts"])):
        return poly.build(q, file, dict(V=V, T=T, at=at, parts=made, rims=rims, face=face, _surfaces={}))
    # 重なった面をたどる順も入力。ファイルが新たに作られた場合は、以前の読取記録には残っていない。
    folder = file.parent.parent
    present = [(folder / name).exists() for name in ("sew.json", "body.json")]
    args = (file, text, V, T, list(at.items()), [list(layer.items()) for layer in layers], present)
    parts, added = stages.product("衣装の形と絵", _garment, args, folder)
    for layer, new in zip(layers, added): layer.update(new)
    return parts


def parts_file(b, file, w, own):
    """models/*.json を1つ組んで、骨の重みを付ける"""
    from scipy.spatial import cKDTree
    f = b.face
    made, rims, face, snug, torso, under, riders, shells, wide, over, feet, close, pending, steps, tailor, shoes = (w[k] for k in PARTS)
    text = file.read_text("utf8")
    q = json.loads(text); L = _clothes(q, text, file, f, b.rig, tailor, made, rims, face, shoes)
    for p in L if tailor else (): tailor.dress(p)
    snug.update(d["name"] for d in q["parts"] if d.get("snug"))
    for p, d in zip(L, q["parts"]):
        if not any(m.visible for m in p.mats): b.helpers = [*(n for n in (getattr(b, "helpers", None) or ()) if n != p.name), p.name]      # 影だけを落とす部品は、人物GLBへ出さない
        k = d.get("bone", "body")
        if d.get("cover"): under.append(p.name); wide[p.name] = {x: v / 100 for x, v in d["cover"].items()} if isinstance(d["cover"], dict) else {}      # {"keep": 縁から残す cm, "reach": 布までの距離 cm}
        if d.get("cover") and d.get("steps") and d["steps"][0][0] == "under" and d["steps"][0][1].get("bottom", 0) < 0: feet.add(p.name)      # 足の裏まで包む布（タイツの足・足袋）
        if d.get("covers"): over[p.name] = {x: {} for x in d["covers"]} if isinstance(d["covers"], list) else {x: {k_: v_ / 100 for k_, v_ in q_.items()} for x, q_ in d["covers"].items()}      # 下に着ている服のうち、この服に隠れる所を描かない（曲げたとき、下の服が表へ抜けない）。[部品, …] か {部品: {"keep": 縁から残す cm, "reach": 布までの距離 cm}}
        if d.get("torso"): torso.add(p.name)      # 胴の服：腕の裏の肌を「いちばん近い肌」に選ばない。まん中の重みもならさない
        if d.get("shell"):      # 体から起こした服：布の下の肌の重みと曲げの補正を、布の上でならして受け取る
            from .sew import shell
            shell.bind(p, f, {x: b.rig.H[k] for x, k in b.rig.i.items()}); shells.append(p.name)
        elif d.get("cape"):      # 肩から垂れる布：立ち姿で体の外へ出してから、T字へ戻す
            from .sew import cape
            cape.bind(p, b, [(pending if x in pending else b.parts)[x] for x in d["cape"].get("over", ())]); made[p.name] = (tailor.to(p.V) if tailor else p.V, p.T)
        elif d.get("follow"):
            if k != "body": raise ValueError(f"{file.name} {p.name}: follow は、体に付く布（bone なし）だけに使えます")
            j = limbs(f) if d.get("torso") else np.arange(len(f.V)); q_ = cKDTree(f.V[j]).query(p.V, 4); j = q_[0], j[q_[1]]; w = 1 / (j[0] + 1e-5) ** 2; w /= w.sum(1, keepdims=True); p.W = {a: (x[j[1]] * w).sum(1) for a, x in f.W.items()}; p.W = {a: x for a, x in p.W.items() if x.max() > 1e-3}; close.append(p.name)
        elif d.get("ride"):      # "ride": [部品, …] の飾り：載せた布（"体" は肌）と同じ重みを受け取る。布が動いても、浮いたり埋もれたりしない
            H = [f if x == "体" else (pending if x in pending else b.parts).get(x) for x in d["ride"]]
            if None in H: raise ValueError(f"{file.name} {p.name}: ride の部品 {d['ride'][H.index(None)]} がまだありません")
            L_ = ride(p, H); p.W = {}
            for h, m, v, w in L_:
                for a, x in h.W.items(): p.W.setdefault(a, np.zeros(len(p.V)))[m] = (x[v] * w).sum(1)
            p.W = {a: x for a, x in p.W.items() if x.max() > 1e-3}; riders.append((p, L_))
        elif k == "body": j = cKDTree(f.V).query(p.V, 4); w = 1 / (j[0] + 1e-4); w /= w.sum(1, keepdims=True); p.W = {a: (x[j[1]] * w).sum(1) for a, x in f.W.items()}; p.W = {a: x for a, x in p.W.items() if x.max() > 1e-3}; near = cKDTree(p.V).query(p.V, min(20, len(p.V)))[1]; p.W = {a: x[near].mean(1)[near].mean(1) for a, x in p.W.items()}      # 表と裏・重なる布の重みを近くでそろえる（ずれると、曲げたとき裏が表へ抜ける）
        elif k in b.rig.i: p.W = {k: np.ones(len(p.V))}
        else: raise ValueError(f"{file.name} {p.name}: 骨 {k} がありません（{'、'.join(b.rig.names)}）")
        if d.get("torso") or d.get("hips"):      # 胴の服・腰布：脚の骨の分は骨盤へ移す。脚を上げても、スカートと一緒に腰に留まる
            for a in [a for a in p.W if a.startswith(("UpperLeg", "LowerLeg", "Foot", "Toes"))]: p.W["Pelvis"] = p.W.get("Pelvis", 0) + p.W.pop(a)
        if getattr(p, "shoe", False): from .sew import shoe; shoe.grip(p)
        p.W = four(p.W)
        if steps:
            if p.name in pending or p.name in b.parts:
                raise ValueError(f"faces.json model_edits: 部品名が重複しています {p.name}")
            pending[p.name] = p
        else:
            own(p)


def parts_end(b, w, own):
    """全部の服がそろった後の仕上げ：面の直し・靴・曲げの補正・服の下の肌"""
    from scipy.spatial import cKDTree
    f = b.face
    made, rims, face, snug, torso, under, riders, shells, wide, over, feet, close, pending, steps, tailor, shoes = (w[k] for k in PARTS)
    if tailor: made = {n: (tailor.back(v), t) for n, (v, t) in made.items()}; rims = {n: [tailor.back(x) for x in r] for n, r in rims.items() if not n.startswith("#shell ")}
    if steps:
        from .carry import apply_steps, cut_rim
        for name in dict.fromkeys(apply_steps(pending, steps, "model_edits", tell=getattr(b, "notes", None))):
            part = pending[name]
            cut = cut_rim(*made[name], part.V, part.T)      # 切ってできた縁。ここから先の肌は見えるので、元の縁と同じ扱いにする
            if len(cut) and (name in rims or name in under): rims[name] = [*rims.get(name, ()), cut]
            made[name] = (part.V, part.T)
        for part in pending.values():
            own(part)
    if shoes and not shoes.get("strap", True) and not any(n.startswith(("Gown_Shoe", "Gown_Sole", "Gown_Strap", "Gown_AnkleWing")) for n in b.parts):
        # ここで残すのは足首のひもだけ。ひも無しでも、肌を隠す前の採寸は残す。
        from .make.wear_pattern import measure
        measure(b)
    elif shoes:
        from .make import gown; from .make.outfit import Body; from .core.geom import Material
        c = shoes; k = set(b.parts); m = dict(cloth=Material("Shoes", (1, 1, 1), "cloth", vcol=True, ink=.8, gloss=.25)); F = gown.Fit(b, Body(b)); C = {a: lin(c.get(a, z)) for a, z in (("main", "#f3f4fb"), ("sub", "#dfe2f2"), ("hem", "#c9d0ee"))}; [gown.shoe(F, {}, C, m, sd, sg) for sd, sg in (("L", 1), ("R", -1))]
        for x in [x for x in b.parts if x not in k]: own(b.parts[x]) if "Strap" in x and c.get("strap", True) else b.parts.pop(x)
    if close:
        from .make.character import follow_regions, pose_regions
        regions = pose_regions(f, .05)
        follow_regions(b, [n for n in close if n in b.parts and n not in torso], f.T, .05, regions)
        trunk = [n for n in close if n in b.parts and n in torso]
        if trunk:
            own_ = np.zeros(len(f.V), bool); own_[limbs(f)] = True
            follow_regions(b, trunk, f.T[own_[f.T].all(1)], .05, regions)
        for n in torso & set(b.parts): p = b.parts[n]; p.keys = {k: v for k, v in p.keys.items() if not k.startswith(("Pose.hip", "Pose.knee", "Pose.ankle"))}      # へこみをまたいで張った所（肌から離れた布）にも、同じ動きを届かせる
        from .body import turn
        calmed = []
        for n in under:
            if n in close and n in b.parts and n not in torso: calm(b.parts[n]); b.parts[n].W = four(b.parts[n].W); calmed.append(b.parts[n])
        for p, L_ in riders:      # 骨への付き方をならした布に載る飾りは、ならした後の付き方を受け取る。前の値のままだと、脚を上げたとき縁だけがとがって布から離れる
            if any(h is c for h, *_ in L_ for c in calmed):
                W = {}
                for h, m, v, w in L_:
                    for a, x in h.W.items(): W.setdefault(a, np.zeros(len(p.V)))[m] = (x[v] * w).sum(1)
                p.W = four({a: x for a, x in W.items() if x.max() > 1e-3})
        for n in close:
            if n in b.parts and any(k.startswith("Pose.") for k in b.parts[n].keys): turn.set(b, part=b.parts[n])
    if shells:
        from .body import turn
        for n in shells:
            if n in b.parts and any(k.startswith("Pose.") for k in b.parts[n].keys): turn.set(b, part=b.parts[n])
    for p, L_ in riders:      # 載せた布の曲げの補正も、同じだけ受け取る
        for h, m, v, w in L_:
            for n, x in h.keys.items():
                if n.startswith("Pose.") and np.abs(x[v]).max() > 1e-6: p.keys.setdefault(n, np.zeros((len(p.V), 3)))[m] = (x[v] * w[..., None]).sum(1)
    # 共通の半径でたわむ花びらに載せた飾りは、付け根の補間で厚みがつぶれないよう
    # 飾りの点の位置で同じ変位を求める。上の曲げ補正の転写とは二重に掛けない。
    folds = {n: b.parts[n].arm_fold for n in made if n in b.parts and hasattr(b.parts[n], "arm_fold")}
    if folds:
        from .sew import petal
        for p, hosts in riders:
            radii = {folds.get(h.name) for h, *_ in hosts}
            if len(radii) != 1 or None in radii: continue
            folds[p.name] = radius = radii.pop()
            if len(hosts) > 1 and p.W:
                p.W = four(petal.trim_weights(p, radius))
        for n, radius in folds.items(): petal.fold_arm(b, b.parts[n], radius)
    # 体に沿う短い襟と、その襟だけに乗る縁に、共通の重みを付ける。
    for n in close:
        if n in torso and n in snug and n in b.parts:
            from .sew import neck
            trim = [p.name for p, hosts in riders if len(hosts) == 1 and hosts[0][0] is b.parts[n]]
            neck.bind(b, n, trim)
    facing = None if f.N is None else np.array(f.N, float)
    from .core import stages
    if stages.recording() and made:
        # 服の内側への移動は休止形で決まる。姿勢ごとの直しが変わっても使える。
        weights = [(n, v) for n, v in f.W.items() if n.startswith(("UpperArm", "Forearm", "Foot", "Toes"))]
        feet_at = (b.rig.i, b.rig.H) if "靴" in made else None
        args = (f.V, f.T, f.weld, f.N, weights, b.landmarks["chin"], feet_at,
                list(made.items()), rims, sorted(snug))
        f.V, f.N = stages.product("服の内側の肌", _tucked, args)
    else:
        tuck(b, f, made, rims, snug)
    for n in rims:
        if getattr(b.parts.get(n), "shoe", False): from .sew import shoe; shoe.settle(b, b.parts[n], rims[n], facing)
    for n in under:
        hide(f, b.parts[n], rims.get(n), **wide.get(n, {}))
        if (getattr(b.parts[n], "shell", None) or {}).get("kind") == "foot" or n in feet: hide_foot(f, b.parts[n], .004 if n in feet else .02)
    for n, L_ in over.items():
        lost = [x for x in L_ if x not in b.parts]
        if lost: raise ValueError(f"{n}: covers の部品 {'・'.join(lost)} がありません")
        for x, q_ in L_.items(): hide(b.parts[x], b.parts[n], rims.get(n), **(q_ or wide.get(n, {})))
    for p in list(b.parts.values()):
        for x, ok in (getattr(p, "hides", None) or {}).items():
            if x in b.parts and len(ok) == len(b.parts[x].V): drop(b.parts[x], ok)


def four(W):
    """1点に効く骨を、重い順に4本までにして、合計を1にそろえる（描画とGLBは4本まで）"""
    if not W: return W
    k = list(W); X = np.stack([W[a] for a in k], 1); X = np.where(X.argsort(1)[:, ::-1].argsort(1) < 4, X, 0); X = X / np.maximum(X.sum(1, keepdims=True), 1e-12); return {a: X[:, i] for i, a in enumerate(k) if X[:, i].max() > 1e-3}


def limbs(f, most=.5):
    """腕でない肌の点の番号（腕・手の骨の重みが most 未満）"""
    return np.flatnonzero(sum((w for k, w in f.W.items() if k.startswith(("UpperArm", "Forearm", "Hand", "Thumb", "Index", "Middle", "Ring", "Little"))), np.zeros(len(f.V))) < most)


def ride(p, hosts):
    """飾り p の点ごとに、いちばん近い相手の面 → [(相手, 点の範囲, 面の3点, 混ぜる割合), …]"""
    from .core.geom import Tree
    R = []
    for h in hosts:
        V, T = np.asarray(h.V, float), np.asarray(h.T); q, t = Tree(V, T).near(p.V)[:2]; A, B, C = (V[T[t, i]] for i in range(3)); N = np.cross(B - A, C - A); n = np.maximum((N * N).sum(1), 1e-18); u = (np.cross(C - B, q - B) * N).sum(1) / n; v = (np.cross(A - C, q - C) * N).sum(1) / n; w = np.clip(np.stack([u, v, 1 - u - v], 1), 0, 1); R.append((np.linalg.norm(q - p.V, axis=1), T[t].copy(), w / w.sum(1, keepdims=True)))
    at = np.stack([r[0] for r in R]).argmin(0); return [(h, at == i, v[at == i], w[at == i]) for i, (h, (_, v, w)) in enumerate(zip(hosts, R)) if (at == i).any()]


def calm(p, wide=.06, times=60):
    """すっぽり覆う布のまん中（左右の境から wide m）で、骨の重みと曲げの補正をならす。へこみをまたいだ布は、右と左の肌のどちらに付くかが隣の点で入れ替わり、片脚を上げると裂けて見える。すその縁は、縁飾りと離れないように動かさない"""
    g = p.weld if p.weld is not None else weld(p.V, 1e-6); m = g.max() + 1; T = g[p.T]; E = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0); E = E[E[:, 0] != E[:, 1]]; dg = np.maximum(np.bincount(E.ravel(), minlength=m), 1)[:, None]; cnt = np.maximum(np.bincount(g, minlength=m), 1)[:, None]
    mean = lambda X: np.stack([np.bincount(g, X[:, k], m) for k in range(X.shape[1])], 1) / cnt; w = np.clip(1.5 * (1 - np.abs(mean(p.V)[:, 1:2]) / wide), 0, 1); z = mean(p.V)[:, 2:3]; w = w * np.clip((z - z.min() - .02) / .03, 0, 1); names = list(p.W); keys = [k for k in p.keys if k.startswith("Pose.") and np.abs(p.keys[k]).max() > 1e-7]; X0 = mean(np.concatenate([np.stack([p.W[n] for n in names], 1)] + [p.keys[k] * 20 for k in keys], 1)); X = X0.copy()
    from scipy.sparse import coo_matrix
    A = coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (m, m)).tocsr()
    active = np.flatnonzero(w[:, 0])
    if len(active):
        # 動かない点は境界条件として残す。列は元の順で読み、足し算の順序も同じにする。
        A = A[active]
        scale, degree = .6 * w[active], dg[active]
        for _ in range(times):
            old = X[active]
            X[active] = old + scale * ((A @ X) / degree - old)
    D = (X - X0)[g]; n = len(names); W = np.maximum(np.stack([p.W[k] for k in names], 1) + D[:, :n], 0); W /= np.maximum(W.sum(1, keepdims=True), 1e-9); p.W = {k: W[:, i] for i, k in enumerate(names)}
    for i, k in enumerate(keys): p.keys[k] = p.keys[k] + D[:, n + 3 * i:n + 3 * i + 3] / 20


def drop(f, ok):
    """ok の点だけでできた面を外す（点は残す）"""
    gone = ok[f.T].all(1); q = f.quads if f.quads is not None and np.shape(f.quads)[-1] == 4 else None
    if q is not None:
        four = q[:, 3] >= 0; row = ok[np.where(q >= 0, q, q[:, :1])].all(1); g = np.repeat(row, np.where(four, 2, 1))
        if len(g) == len(f.T): gone = g; f.quads = q[~row]
        else: f.quads = None
        if hasattr(f, "faces"): f.faces = f.quads
    f.T, f.mat = f.T[~gone], np.asarray(f.mat)[~gone]


def hide_foot(f, shoe, keep=.02):
    """つま先の閉じた靴・足袋の中の足を外す。履き口のいちばん低い所から keep m 下より下は、足の形が靴に合わない人でも描かない"""
    V = shoe.V
    for s in (1, -1):
        k = V[:, 1] * s > 0; P = V[k]; top = P[P[:, 2] > np.percentile(P[:, 2], 97)]; back = P[P[:, 0] < np.percentile(P[:, 0], 60)]
        z = min(top[:, 2].min(), back[:, 2].max()) - keep; ok = (f.V[:, 1] * s > 0) & (f.V[:, 2] < z) & (np.abs(f.V[:, 1] - P[:, 1].mean()) < .12); drop(f, ok)


def hide(f, cloth, rim, keep=.014, reach=.035):
    """布にすっぽり覆われた肌の面を外す（点は残す）。曲げたときに、布の下の肌が布から出るのを防ぐ。布の縁から keep m までは残す"""
    from scipy.spatial import cKDTree
    from .core.geom import Tree
    lo, hi = cloth.V.min(0) - .01, cloth.V.max(0) + .01; i = np.flatnonzero(((f.V > lo) & (f.V < hi)).all(1)); n = normals(f.V, f.T, f.weld if f.weld is not None else weld(f.V, 1e-6)); t = Tree(cloth.V, cloth.T).ray(f.V[i] - n[i] * .004, n[i] + 0., reach)[0]; ok = np.zeros(len(f.V), bool); ok[i] = np.isfinite(t) & (t < reach)
    if rim is not None and len(rim): edge = np.concatenate([np.asarray(q, float).reshape(-1, 3) for q in rim]); ok[i] &= cKDTree(edge).query(f.V[i])[0] > keep
    q = f.quads if f.quads is not None and np.shape(f.quads)[-1] == 4 else None
    if q is None: gone = ok[f.T].all(1)
    else:
        four = q[:, 3] >= 0; row = ok[np.where(q >= 0, q, q[:, :1])].all(1); gone = np.repeat(row, np.where(four, 2, 1))
        if len(gone) != len(f.T): gone = ok[f.T].all(1); f.quads = None
        else: f.quads = q[~row]
        if hasattr(f, "faces"): f.faces = f.quads
    f.T, f.mat = f.T[~gone], np.asarray(f.mat)[~gone]; return int(gone.sum())


def _smooth_rim(D, E, dg, free, rim):
    """更新する点の行だけを作る。隣の固定点も読み、辺の始点・終点別の加算順を保つ。"""
    from scipy.sparse import csr_matrix
    active = np.flatnonzero(free | rim)
    if not len(active): return
    at = np.full(len(D), -1, int)
    at[active] = np.arange(len(active))
    def rows(a, b):
        keep = at[a] >= 0
        i, j = at[a[keep]], b[keep]
        return csr_matrix((np.ones(len(i)), (i, j)), shape=(len(active), len(D)))
    a, b = E.T
    left, right = rows(a, b), rows(b, a)
    move, edge, degree = free[active], rim[active], dg[active]
    for step in range(80):
        mean = (left @ D + right @ D) / degree
        D[free] = mean[move]
        if step % 8 == 7: D[rim] = .5 * (D[rim] + mean[edge])


def _tucked(V, T, weld, N, weights, chin, feet, made, rims, snug):
    from types import SimpleNamespace as NS
    b = NS(landmarks={"chin": chin})
    if feet is not None: b.rig = NS(i=feet[0], H=feet[1])
    f = NS(V=V.copy(), T=T, weld=weld, N=N, W=dict(weights))
    tuck(b, f, dict(made), rims, snug)
    return f.V, f.N


def tuck(base, f, made, rims, snug, gap=.004):
    """服の下の肌を、布の内側へ gap だけ引っ込める（点の番号と数は変えない）。靴の中の足は芯へ縮める"""
    from .core.geom import Tree
    from scipy.spatial import cKDTree
    n = normals(f.V, f.T, f.weld if f.weld is not None else weld(f.V, 1e-6)); before = f.V.copy(); L = [made[k] for k in made if len(made[k][1]) and k in rims]
    if L:
        o, V, T = 0, [], []
        for v, t in L: V.append(np.asarray(v, float)); T.append(np.asarray(t) + o); o += len(v)
        i = np.flatnonzero((f.V[:, 2] < base.landmarks["chin"][2] - .005)); t = Tree(np.concatenate(V), np.concatenate(T)).ray(f.V[i] - n[i] * .024, n[i], .034)[0]; q = np.isfinite(t); m = np.where(q, np.clip(.024 + gap - t, 0, .026), 0); f.V[i] -= n[i] * m[:, None]
    for k in made:      # 胴を囲む服：軸から見て布より外にある肌を、布の内側へ
        if k not in snug: continue
        v = np.asarray(made[k][0], float); c = np.array([(v[:, 0].min() + v[:, 0].max()) / 2, 0.]); i = np.flatnonzero((f.V[:, 2] > v[:, 2].min()) & (f.V[:, 2] < v[:, 2].max()) & (np.abs(f.V[:, 1]) < v[:, 1].max() + .004)); d = f.V[i, :2] - c; r = np.linalg.norm(d, axis=1); d = np.c_[d / np.maximum(r, 1e-6)[:, None], 0 * r]; o = np.c_[np.tile(c, (len(i), 1)), f.V[i, 2]]; t = Tree(v, np.asarray(made[k][1])).ray(o, d, .3)[0]; a = np.clip(1.9 - 2 * sum((w for n_, w in f.W.items() if n_.startswith(("UpperArm", "Forearm"))), np.zeros(len(f.V)))[i], 0, 1); e_ = np.concatenate([np.asarray(l, float) for l in rims[k]]) if len(rims.get(k, ())) else None; u_ = np.ones(len(i)) if e_ is None else np.clip(cKDTree(e_).query(f.V[i])[0] / .025, 0, 1); u_ = u_ * u_ * (3 - 2 * u_); m = np.where(np.isfinite(t), np.clip(r - (t - gap * (.15 + 2.45 * u_)), 0, .034), 0) * a;      # 布の縁では布のすぐ内側まで、25mm 奥で gap の 2.6 倍まで。縁から深く押し込むと、縁の上の肌に溝ができる
        f.V[i] -= d * m[:, None]
    q = np.linalg.norm(f.V - before, axis=1) > 1e-6
    if q.any():      # 引っ込めた所の縁で肌が段にならないよう、まわり 20mm へ、網目に沿ってなだらかに消す（点ごとの近さで決めると、縁の外に細かい刻みが出る）
        g = f.weld if f.weld is not None else weld(before, 1e-6); m_ = g.max() + 1; cnt = np.maximum(np.bincount(g, minlength=m_), 1)[:, None]; mean = lambda X: np.stack([np.bincount(g, X[:, k], m_) for k in range(X.shape[1])], 1) / cnt; Q = mean(before); D = mean(f.V - before); hot = np.linalg.norm(D, axis=1) > 1e-6; far = np.zeros(m_); far[hot] = cKDTree(Q[~hot]).query(Q[hot])[0]; k_ = np.clip(far / .018, 0, 1); l_ = np.linalg.norm(D, axis=1); D *= (np.maximum(l_ - .0035 * (1 - k_ * k_ * (3 - 2 * k_)), 0) / np.maximum(l_, 1e-9))[:, None]      # 布の縁では 3.5mm まで押し込まず、18mm 奥へ向けて徐々に引っ込める（縁に沿って肌が溝になるのを防ぐ）
        low = Q[:, 2] < base.landmarks["chin"][2] - .02
        from .body.form import _edges
        E = _edges(g[f.T], m_)
        dg = np.maximum(np.bincount(E.ravel(), minlength=m_), 1)[:, None]; e = np.full(m_, 9.); e[low] = cKDTree(Q[hot]).query(Q[low])[0]; free = ~hot & (e < .02); rim = np.zeros(m_, bool); a = hot[E].sum(1) == 1; rim[E[a].ravel()] = True; near_ = np.zeros(m_, bool); near_[E[rim[E].any(1)].ravel()] = True; near_ &= low
        _smooth_rim(D, E, dg, free, near_)
        f.V = before + D[g]
    if "靴" in made:
        l = np.concatenate(rims["靴"]); foot = sum((w for a, w in f.W.items() if a.startswith(("Foot", "Toes"))), np.zeros(len(f.V))) > .3; r = base.rig; j = np.flatnonzero(foot); g = f.V[j]; low = np.array([l[np.abs(l[:, 0] - x) < .008][:, 2].min() if (np.abs(l[:, 0] - x) < .008).any() else 9 for x in g[:, 0]]); m = (g[:, 0] > l[:, 0].max() - .004) | (g[:, 2] < low - .006)
        for sd, sg in (("L", 1), ("R", -1)):
            a, b = r.H[r.i[f"Foot.{sd}"]], r.H[r.i[f"Toes.{sd}"]]; k = j[m & (g[:, 1] * sg > 0)]; p = f.V[k]; u = np.clip((p[:, 0] - a[0]) / (b[0] - a[0]), 0, 1)[:, None]; c = a + (b - a) * u; c[:, 0] = np.maximum(p[:, 0], a[0] - .030); c[:, 2] = np.minimum(c[:, 2], p[:, 2] + .012); f.V[k] = c + (p - c) * .55
    if f.N is not None and np.abs(f.V - before).max() > 1e-9:      # 引っ込めた形に、陰影の向きも合わせる（合わせないと、服の縁にしわ・刻みが見える）
        from .core.geom import follow_normals
        f.N = follow_normals(unit(f.N), n, normals(f.V, f.T, f.weld if f.weld is not None else weld(before, 1e-6)))


class Desk(Board):
    """重ねて見ながら直す机。取り消しのため、Stageには編集前の形を渡してもらう。"""
    defer_edits = True

    def build(s):
        disk = read_ops(s.folder)
        saved = serialized(disk)
        if not hasattr(s, "ops") or saved != s._saved:
            if hasattr(s, "ops") and serialized(s.ops) != s._saved:
                raise ValueError("edits.json が別の場所で変更されました。未保存の操作を確認してください")
            s.ops = disk
        s._saved = saved
        s.shot = None
        from .body import form
        plain = form.load.__module__ == "halo.body.form"      # 髪の机は、体の大きな形だけを当てる手順に差し替える。そのときは保存を使わない
        s.defer_edits = "体の形" if plain else True
        super().build()
        b = s.shot.b
        s.made = ()
        s.count = {n: len(p.V) for n, p in b.parts.items()}
        s.shoes = s.shot.st.person["shoes"] if plain else prepare(b, s.folder)
        s.recount({n for n, p in b.parts.items() if n in s.count and len(p.V) != s.count[n]})
        s.join([n for n in b.parts if n not in s.count])
        s.kept = {n: (p.V, p.N) for n, p in b.parts.items()}
        s.eye_keys = {n: {k: v for k, v in p.keys.items() if k.startswith("eye")}
                      for n, p in b.parts.items() if p.keys}
        s.marks = dict(b.landmarks)
        names = apply(b, s.ops)
        if s.shoes or (s.folder / "form.json").is_file(): names.update(b.parts)
        s.models()
        s.kept.update({n: (b.parts[n].V, b.parts[n].N) for n in s.made})
        s._put({n for n in names if n in b.parts} | own_edits(b, s.ops, s.made))

    def recount(s, names):
        """点の数が変わった部品（form.json の refine）に合わせて、描画と照合の並びを作り直す"""
        if not names: return
        h, R = s.shot, s.shot.st.R; V, T, I, o, first = [], [], [], 0, 0; keys = {}
        for n, p in s.parts:
            old = s.all[1][(s.all[0][:, 0] >= first) & (s.all[0][:, 0] < first + (len(p.V) if n not in names else s.count[n]))]; first += len(p.V) if n not in names else s.count[n]; I.append(old if n not in names else np.full(len(p.T), old[0])); V.append(p.V); T.append(p.T + o)
            for k, v in p.keys.items():
                if k.startswith("AFXF_Design"): keys.setdefault(k, []).append((o, v))
            o += len(p.V)
            if n in names and n in R.mesh: R.show(n, False); del R.mesh[n], R._mesh_cache[n]
            if n in names: R.add(p, s.shot.b.rig.i)
        h.V, h.T, h.id = np.concatenate(V), np.concatenate(T), np.concatenate(I); s.all = (h.T, h.id); h.keys = {}
        for k, L in keys.items():
            h.keys[k] = np.zeros_like(h.V)
            for a, v in L: h.keys[k][a:a + len(v)] = v

    def join(s, names):
        """体づくり（form.json）で増えた部品（爪など）を、描画と照合の並びの後ろへ足す"""
        h, b = s.shot, s.shot.b
        for n in names:
            p, k = b.parts[n], len(h.V); h.st.R.add(p, b.rig.i); s.parts.append((n, p)); h.names.append((n, n)); h.V = np.concatenate([h.V, p.V]); h.T = np.concatenate([s.all[0], p.T + k]); h.id = np.concatenate([s.all[1], np.full(len(p.T), len(h.names) - 1)]); s.all = (h.T, h.id); h.keys = {a: np.concatenate([v, np.zeros((len(p.V), 3))]) for a, v in h.keys.items()}

    def leave(s, names, size):
        """着せると無くなった部品（靴の中の足の爪）を、描画と照合の並びから外す。size 着せる前の点の数"""
        if not names: return
        h, R = s.shot, s.shot.st.R; stay = np.concatenate([np.full(size[n], n not in names) for n, _ in s.parts]); at = np.cumsum(stay) - 1; T, I = s.all; f = stay[T].all(1)
        left = np.array([n not in names for n, _ in h.names]); slot = np.cumsum(left) - 1
        h.V = h.V[stay]; h.keys = {k: v[stay] for k, v in h.keys.items()}; h.T, h.id = at[T[f]], slot[I[f]]; s.all = (h.T, h.id)
        s.parts[:] = [q for q in s.parts if q[0] not in names]; h.names[:] = [q for q in h.names if q[0] not in names]
        for n in names:
            s.kept.pop(n, None)
            if n in R.mesh: R.show(n, False); del R.mesh[n]; R._mesh_cache.pop(n, None)

    def models(s):
        """作品の models/*.json（halo/poly.py の手順）を、人物の部品として足す。部品の bone に骨の名前、または "body"（いちばん近い体の重みに付いて行く。初期値）"""
        b, h = s.shot.b, s.shot
        from . import person, poly
        plain = s.defer_edits is True or poly.build.__module__ != "halo.poly"
        size = {m: len(p.V) for m, p in s.parts}
        more = [] if plain else person.dressed(b, h.spec["character"], s.folder, s.ops, partial=s.person is not None)
        s.leave([m for m, _ in s.parts if m not in b.parts], size)
        V, T, I = [h.V], [s.all[0]], [s.all[1]]
        n = len(h.V)
        s._back = []
        def own(p): nonlocal n; b.parts[p.name] = p; s.made = (*s.made, p.name); h.st.R.add(p, b.rig.i); s.parts.append((p.name, p)); h.names.append((p.name, p.name)); V.append(p.V); T.append(p.T + n); I.append(np.full(len(p.T), len(h.names) - 1)); n += len(p.V)
        if plain: build_parts(b, s.folder, s.shoes, own)
        else: [own(p) for p in more]
        h.V, h.T, h.id = np.concatenate(V), np.concatenate(T), np.concatenate(I); s.all = (h.T, h.id); s.worn = None; h.keys = {k: np.concatenate([v, np.zeros((n - len(v), 3))]) for k, v in h.keys.items()}
        s.sync()

    def sync(s):
        """点の数が変わった部品（着せる段の皿の輪など）を、描画へ登録し直す。最後に肌の形を送り直す"""
        b, h = s.shot.b, s.shot
        s.parts[:] = [(m, b.parts.get(m, p)) for m, p in s.parts]      # 体づくりが部品を作り直すことがある（髪の机）。今の物へ差し替える
        s.count = {m: len(h.st.R.mesh[m][1]) for m, p in s.parts if m in h.st.R.mesh}      # 着せる段（皿の輪など）で点が増えた部品は、描画へ登録し直す
        grown = {m for m, p in s.parts if m in s.count and len(p.V) != s.count[m]}
        a = 0
        for m, p in s.parts if grown else ():      # 面だけ減った部品も一緒に。残すと、面と部品の番号の並びがずれる
            c = s.count.get(m, len(p.V))
            if m in s.count and ((s.all[0][:, 0] >= a) & (s.all[0][:, 0] < a + c)).sum() != len(p.T): grown.add(m)
            a += c
        if b.face.name not in grown: h.st.R.add(b.face, b.rig.i)
        if grown: s.recount(grown)

    def _put(s, names):
        for n in names: s.shot.st.R.add(s.shot.b.parts[n], edited=True); s.shot.st.R.shape.pop(n, None)      # 送り直すと曲げの補正が外れる。同じ向きをもう一度描くときも、掛け直させる
        s.worn = None; s.memo = {}; [s.pic.pop(k) for k in [k for k in s.pic if len(k) == 2 and k[0] != "im" and isinstance(k[1], int) and not s.pinned]]

    def show(s, sheet, i, mode="guide", size=(700, 700), zoom=(.5, .5, 1.), look=None):
        """see.Board の見え方に、ruler（設定画に目盛りを重ねる。横＝体の軸からの距離、縦＝床からの高さ cm。3Dの外形は青い線）を足した物"""
        if mode in ("normal", "gray", "depth"): return s.relief(sheet, i, size, zoom, mode)[0]
        if mode != "ruler": return super().show(sheet, i, mode, size, zoom, look)
        import cv2
        from .see import lines
        im = s.art(sheet, i, size, zoom).copy(); a, c = s.panel(sheet, i); W, H = size; mm = c["h"] * zoom[2] / H; asp = a.shape[1] / a.shape[0]; X = c["o"] @ c["r"] + (zoom[0] - .5) * c["h"] * asp; Z = c["o"] @ c["u"] + (.5 - zoom[1]) * c["h"]; px = lambda x: int(round(W / 2 + (x - X) / mm)); py = lambda z: int(round(H / 2 - (z - Z) / mm)); step = next(v for v in (.01, .02, .05, .1, .2) if v / mm > 34); B = lines(s.draw(sheet, i, size, zoom), H / 900)[1]
        for x, y in B[:, :2].astype(int): im[max(0, y - 1):y + 1, max(0, x - 1):x + 1] = (45, 110, 225)
        for k in range(int(np.floor((X - W * mm / 2) / step)), int(np.ceil((X + W * mm / 2) / step)) + 1): v = k * step; q = px(v); cv2.line(im, (q, 0), (q, H), (200, 40, 40) if k == 0 else (150, 150, 165), 1); cv2.putText(im, f"{v * 100:.0f}", (q + 2, H - 5), 0, .42, (150, 20, 20), 1, cv2.LINE_AA)
        for k in range(int(np.floor((Z - H * mm / 2) / step)), int(np.ceil((Z + H * mm / 2) / step)) + 1): v = k * step; q = py(v); cv2.line(im, (0, q), (W, q), (150, 150, 165), 1); cv2.putText(im, f"{v * 100:.0f}", (2, q - 3), 0, .42, (150, 20, 20), 1, cv2.LINE_AA)
        return im

    def relief(s, sheet, i, size=(560, 560), zoom=(.5, .5, 1.), mode="normal"):
        """面の起伏を比べる。normal：設定画の法線 | 3Dの法線 | 傾きの差（青 近い〜赤 40度以上）。gray：設定画のグレースケール | 同じ光・同じ灰色で描いた3D（mold）。
        depth：設定画の深度 | 3Dの深度 | 前後の差（赤 3Dが手前に出すぎ・青 引っこみすぎ、30mm で最大。深度の絵の濃さは3Dへ合わせてから比べる） → 絵と、部品ごとの差
        生成した絵は目安。細かい所でなく、広い面がどちらへ傾いているかを見る"""
        import cv2
        from . import maps
        keep = s.panel(sheet, i); k = ("kind", sheet, mode, i)
        if k not in s.pic: q = s.cams(sheet); a = maps.load(s.sheets[sheet].with_suffix(".png"), mode); n = q["cols"]; w = a.shape[1] / n; h = w if "o" in q["cams"][i] else a.shape[0] / -(-len(q["cams"]) // n); s.pic[k] = cv2.resize(a[int(i // n * h):int(i // n * h + h), int(i % n * w):int(i % n * w + w)], keep[0].shape[1::-1], interpolation=cv2.INTER_AREA)
        s.pic[(sheet, i)] = (s.pic[k], keep[1]); A = s.art(sheet, i, size, zoom); s.pic[(sheet, i)] = keep
        if mode == "gray": return np.concatenate([A, s.mold(sheet, i, size, zoom)], 1), []
        a, c = keep; W, H = size; px = max(W, H); h = c["h"] * zoom[2] * px / H; o = c["o"] + c["r"] * (zoom[0] - .5) * c["h"] * a.shape[1] / a.shape[0] + c["u"] * (.5 - zoom[1]) * c["h"]; I, N = s.shot.seen(dict(c, o=o / s.shot.k, h=h / s.shot.k, pitch=c.get("pitch", 0)), px); y, x = (px - H) // 2, (px - W) // 2; I, N = I[y:y + H, x:x + W], N[y:y + H, x:x + W]; f = lambda v: cv2.GaussianBlur(v.astype(np.float32), (0, 0), max(1.5, H / 110)); hit = I >= 0; bg = np.median(A[:4].reshape(-1, 3), 0); on = (np.abs(A.astype(int) - bg).max(2) > 12) & hit; A = A.astype(np.float32); t0 = np.median(A[:4].reshape(-1, 3), 0) - 127.5
        if mode == "depth": return s._depth(A, c, o, h, px, (x, y, W, H), I, hit, on)
        A = np.concatenate([np.clip(A[..., :2] - (t0[:2] if np.abs(t0[:2]).max() < 24 else 0), 0, 255), A[..., 2:]], 2); n = f(A / 127.5 - 1);      # 背景（こちらを向く面）の色のかたよりを引く
        n /= np.linalg.norm(n, axis=2, keepdims=True) + 1e-9; m = f(N); m /= np.linalg.norm(m, axis=2, keepdims=True) + 1e-9; e = np.degrees(np.arccos(np.clip((n * m).sum(2), -1, 1))); v = np.clip(e / 40, 0, 1)[..., None]; D = np.where(on[..., None], (1 - np.clip(2 * v, 0, 1)) * [70, 120, 225] + np.clip(2 * v, 0, 1) * [245, 235, 215], 246.); D = np.where(on[..., None] & (v > .5), (2 - 2 * v) * [245, 235, 215] + (2 * v - 1) * [225, 40, 50], D); B = np.where(hit[..., None], (N + 1) * 127.5, 246.); T = []
        for j in np.unique(I[on]):
            q = on & (I == j)
            if q.sum() < .004 * W * H: continue
            t = (m[q] - n[q]).mean(0); T.append(dict(部品=str(s.shot.names[j][0] if isinstance(s.shot.names[j], (tuple, list)) else s.shot.names[j]), 差の中央=round(float(np.median(e[q])), 1), 向き="3Dは設定画より" + "・".join(([("右" if t[0] > 0 else "左")] if abs(t[0]) > .06 else []) + ([("上" if t[1] > 0 else "下")] if abs(t[1]) > .06 else []) or ["ほぼ同じ向き"]) + ("を向く" if max(abs(t[0]), abs(t[1])) > .06 else ""), 広さ=int(q.sum())))
        return np.concatenate([A.astype(np.uint8), B.astype(np.uint8), D.astype(np.uint8)], 1), sorted(T, key=lambda q: -q["広さ"])

    def light(s, sheet, i=None):
        """設定画のグレースケールの光を、法線の絵との対応から読む → 面の向き (右, 上, 手前) を明るさ 0〜255 にする係数。同じ光で3Dを描けば、明暗の違いがそのまま形の違いになる。i を渡すと、そのコマの光（生成した絵は、コマごとに光が少し違う）"""
        from . import maps
        k = ("light", sheet, i)
        if k not in s.pic:
            f = s.sheets[sheet].with_suffix(".png"); g, n = (maps.load(f, m) for m in ("gray", "normal"))
            if i is not None: q = s.cams(sheet); g, n = (a[b[1]:b[3], b[0]:b[2]] for a, b in ((x, maps.box(q, i, x.shape[1], x.shape[0])) for x in (g, n)))
            h = max(1, len(g) // 700); g, n = g[::h, ::h].astype(float).mean(2), n[::h, ::h].astype(float) / 127.5 - 1; g = g[:len(n), :n.shape[1]]; n = n[:len(g), :g.shape[1]]; bg = np.median(g[:4]); on = (np.abs(g - bg) > 14) & (np.linalg.norm(n, axis=2) > .8); n, y = n[on] / np.linalg.norm(n[on], axis=1, keepdims=True), g[on]; X = s._tone(n); w = np.ones(len(y))
            for _ in range(6): c = np.linalg.lstsq(X * w[:, None], y * w, rcond=None)[0]; e = y - X @ c; w = np.where(e > 0, 1., 1 / (1 + (e / 12) ** 2))      # くぼみの影で暗い所は、光の係数に入れない
            s.pic[k] = c, float(bg)
        return s.pic[k]

    @staticmethod
    def _tone(n): return np.stack([np.ones(len(n)), n[:, 0], n[:, 1], n[:, 2], n[:, 0] ** 2, n[:, 1] ** 2, n[:, 1] * n[:, 2]], 1)

    def mold(s, sheet, i, size=(560, 560), zoom=(.5, .5, 1.), only=None, ss=2, parts=False):
        """設定画のグレースケールと同じ光・同じ灰色で描いた3D（色と線なし）。肉づきを見比べるための図。only 部品名の先頭（体だけを見るときなど）"""
        import cv2
        from .core.geom import Tree
        c0, bg = s.light(sheet, i); a, c = s.panel(sheet, i); W, H = size[0] * ss, size[1] * ss; h = c["h"] * zoom[2]; o = c["o"] + c["r"] * (zoom[0] - .5) * c["h"] * a.shape[1] / a.shape[0] + c["u"] * (.5 - zoom[1]) * c["h"]; V, T, I = s.shot.V, s.shot.T, s.shot.id
        if only: ok = np.array([str(n[0] if isinstance(n, (tuple, list)) else n).startswith(tuple(only)) for n in s.shot.names]); q = ok[I]; T = T[q]
        N = np.zeros_like(V); f = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); g = np.unique(np.round(V / 2e-5).astype(np.int64), axis=0, return_inverse=True)[1].ravel(); F = np.zeros((g.max() + 1, 3)); [np.add.at(F, g[T[:, k]], f) for k in range(3)]; N = F[g]; N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-15)
        X, Y = np.meshgrid((np.arange(W) + .5) / H - W / H / 2, .5 - (np.arange(H) + .5) / H); P = o + (X[..., None] * c["r"] + Y[..., None] * c["u"]) * h + c["n"] * 2; d, t = Tree(V, T).ray(P.reshape(-1, 3), np.broadcast_to(-c["n"], (W * H, 3)) + 0., 5.); on = t >= 0; k = T[t[on]]; Q = P.reshape(-1, 3)[on] - c["n"] * d[on][:, None]; A, B, C = (V[k[:, j]] for j in range(3)); n0 = np.cross(B - A, C - A); m = np.maximum((n0 * n0).sum(1), 1e-20); u = (np.cross(C - B, Q - B) * n0).sum(1) / m; v = (np.cross(A - C, Q - C) * n0).sum(1) / m; n = u[:, None] * N[k[:, 0]] + v[:, None] * N[k[:, 1]] + (1 - u - v)[:, None] * N[k[:, 2]]; n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12); n = n @ np.stack([c["r"], c["u"], c["n"]], 1); n *= np.where(n[:, 2:] < 0, -1, 1)
        # 影の濃さは設定画の肌で測った値（tests/mold_shade.py）。広くさえぎられても絵は1割ほどしか暗くならず、2cm以内で触れ合う所だけが濃い
        im = np.full(W * H, bg); im[on] = s._tone(n) @ c0; # まわりにさえぎられて暗くなる分：実際に光線を飛ばして数える（奥行きの絵をぼかす近似だと、輪郭の内側に偽の線が出る）
        G = np.zeros((H, W), bool); G.ravel()[on] = True; pick = np.zeros((H, W), bool); pick[::ss, ::ss] = True; m = (G & pick).ravel(); at = np.cumsum(on) - 1; q = at[m]; rng = np.random.default_rng(0); nn = n[q] @ np.stack([c["r"], c["u"], c["n"]]); k_ = 20; hid = np.zeros(len(q)); tight = np.zeros(len(q)); tr = Tree(V, T); u0 = np.cross(nn, np.where(np.abs(nn[:, :1]) < .8, [[1., 0, 0]], [[0, 1., 0]])); u0 /= np.linalg.norm(u0, axis=1, keepdims=True); v0 = np.cross(nn, u0); turn = rng.random(len(q)) * 6.283
        for r in range(k_): e = np.sqrt((r + .5) / k_); f = r * 2.39996 + turn; w = nn * np.sqrt(1 - e * e) + (u0 * np.cos(f)[:, None] + v0 * np.sin(f)[:, None]) * e; t = tr.ray(Q[q] + nn * .0015, w + 0., .35)[0]; hid += np.where(np.isfinite(t) & (t < .35), 1 - t / .35 * .7, 0); tight += np.where(np.isfinite(t) & (t < .02), 1 - t / .02, 0)
        ao = np.zeros((H, W), np.float32); ao.ravel()[m] = (.14 * hid + .75 * tight) / k_; wt = np.zeros((H, W), np.float32); wt.ravel()[m] = 1; B = lambda x: cv2.GaussianBlur(x, (0, 0), 1.6 * ss); ao = np.where(G, B(ao) / np.maximum(B(wt), 1e-6), 0)
        im = np.clip(im.reshape(H, W) * np.clip(1 - ao, .15, 1), 0, 255).astype(np.uint8); im = cv2.resize(im, tuple(size), interpolation=cv2.INTER_AREA)
        if parts: return im, np.where(G, 1 - ao, 0)[::ss, ::ss]      # 影の濃さの検査用（1 が影なし）
        return np.repeat(im[..., None], 3, 2)

    pinned = True      # カメラを固定したまま直す（直すたびに位置合わせをやり直すと、動いた分が見えなくなる）

    def _all(s):
        # 追加の服は編集後の体から生成する。取り消したときはその依存関係も戻す。
        if s.made:
            s.build()
            return
        b = s.shot.b
        for n, (V, N) in s.kept.items():
            if n in b.parts: b.parts[n].V, b.parts[n].N = V, N
        for n, keys in getattr(s, "eye_keys", {}).items():
            if n in b.parts:
                b.parts[n].keys.update(keys)
        b.landmarks.update(s.marks); apply(b, s.ops, s.made); s._put([n for n in s.kept if n in b.parts])

    def _before(s): b = s.shot.b; return len(s.ops), {n: (p.V, p.N, dict(p.keys)) for n, p in b.parts.items()}, dict(b.landmarks)

    def undo(s):
        """1つ戻す。この机で直した分は、直す前の形へそのまま戻す。開く前から保存されていた分は、組み直して戻す"""
        if not s.ops: return 0
        s.ops.pop(); b = s.shot.b; k, was, marks = s._back.pop() if s._back else (None, {}, {})
        if k != len(s.ops) or list(was) != list(b.parts) or any(len(v[0]) != len(b.parts[n].V) for n, v in was.items()): s._back = []; s._all(); return len(s.ops)
        moved = [n for n, (V, N, _) in was.items() if b.parts[n].V is not V or b.parts[n].N is not N]
        for n in moved: b.parts[n].V, b.parts[n].N, b.parts[n].keys = was[n]
        b.landmarks.clear(); b.landmarks.update(marks); s._put(moved); return len(s.ops)

    def save(s):
        from tempfile import NamedTemporaryFile
        from pathlib import Path
        validate_edits(s.ops)
        saved = serialized(s.ops)
        if serialized(read_ops(s.folder)) != s._saved:
            raise ValueError("edits.json が別の場所で変更されました。再読込してから保存してください")
        # 書き込み途中の配列を他の表示・出力処理が読み込まないようにする。
        temp = None
        try:
            with NamedTemporaryFile(dir=s.folder, delete=False, suffix=".tmp") as f:
                temp = Path(f.name)
                f.write(saved.encode("utf8"))
            temp.replace(s.folder / "edits.json")
        finally:
            if temp is not None: temp.unlink(missing_ok=True)
        s._saved = saved
        return len(s.ops)

    # ---- 絵の上の位置 ⇔ 立体
    def flat(s, sheet, i):
        """見えている点を、コマの横・縦（0〜1）へ写す → (点の番号, 横縦, 手前)"""
        s.ready(sheet); a, c = s.panel(sheet, i); V = s.shot.V; j = np.flatnonzero(~s.gone); X = V[j] - c["o"]; r = a.shape[1] / a.shape[0]; return j, np.c_[.5 + X @ c["r"] / c["h"] / r, .5 - X @ c["u"] / c["h"]], X @ c["n"]

    def rest(s, j, d=None):
        """画面に出ている姿勢の点 → 休止の場所。d（動き）も休止の向きへ直す"""
        o = 0; P = np.zeros((len(j), 3)); R = np.zeros((len(j), 3, 3)); D = s.shot.pose[0]; rig = s.shot.b.rig
        for n, p in s.parts:
            m = (j >= o) & (j < o + len(p.V))
            if m.any(): k = j[m] - o; P[m] = p.V[k]; w = np.stack([p.W[a][k] for a in p.W], 1); w = w / np.maximum(w.sum(1, keepdims=True), 1e-9); R[m] = np.einsum("nb,bij->nij", w, np.stack([D[rig.i[a], 0] for a in p.W]))
            o += len(p.V)
        return P if d is None else (P, np.einsum("ni,nij->nj", d, R))

    def spot(s, sheet, i, at):
        """絵の上の1点の下にある、いちばん手前の面 → (点の番号, 部品名, 休止の場所)。面が無ければ、いちばん近い外形"""
        j, U, z = s.flat(sheet, i); a, c = s.panel(sheet, i); q = np.asarray(at) * [a.shape[1] / a.shape[0], 1]; d = np.linalg.norm(U * [a.shape[1] / a.shape[0], 1] - q, axis=1); k = np.flatnonzero(d < max(d.min() * 1.5, .006)); k = k[z[k] > z[k].max() - .02]; v = j[k[d[k].argmin()]]; o = 0
        for n, p in s.parts:
            if v < o + len(p.V): return v, n, p.V[v - o]
            o += len(p.V)

    def do(s, op, view=None, at=None, to=None, r=30., **k):
        """1つ直す。view と at（コマの上の位置）か、at に休止の場所 (x,y,z) m を渡す → 何を動かしたか"""
        q = dict(op=op, r=float(r), **k)
        if view:
            v, name, P = s.spot(*view, at); a, c = s.panel(*view); q["on"] = [*view, *at]
            if q.get("solver") == "arap":
                if q.get("parts") and list(q["parts"]) != [name]:
                    raise ValueError(f"指定した部品と画面でつかんだ部品 {name} が異なります")
                q["parts"] = [name]
            if to is not None: d = (c["r"] * (to[0] - at[0]) * a.shape[1] / a.shape[0] - c["u"] * (to[1] - at[1])) * c["h"] * 1000; q["move"] = s.rest(np.array([v]), d[None])[1][0]
            q["at"] = P
        else: name = None; q["at"] = np.asarray(at, float)
        q["at"] = np.where(np.abs(q["at"]) < 1e-4, 0, q["at"])
        validate_edits([q], allow_cli=True)
        was = s._before(); n = apply(s.shot.b, [q])
        if q.get("solver") == "arap" and not n:
            raise ValueError("ARAP の対象部品名・位置・半径・移動量を確認してください")
        s._back.append(was); s.ops.append(q)
        s._put(n)
        return dict(つかんだ所=name, 場所m=np.round(q["at"], 3).tolist(), 動いた部品=sorted(n))

    def follow(s, views, box=(0, 0, 1, 1), r=45., amount=1., most=25., parts=None, mirror=True, size=1000):
        """補正ガイドの矢印を集め、全部の向きをなるべく満たす1つのなめらかな動きを解いて当てる。
        views {シート: [コマ]}、box コマの中の範囲（左・上・幅・高さ）、r 動きのなめらかさ mm、most これより大きい矢印は使わない mm → 向きごとのずれの前と後"""
        P, D, before = [], [], {}
        for sh, L in views.items():
            for i in L:
                m, mm = s._arrows(sh, i, box, size); j, U, z = s.flat(sh, i); a, c = s.panel(sh, i); asp = a.shape[1] / a.shape[0]; use = np.linalg.norm(m[:, 2:], axis=1) * mm < most if len(m) else np.zeros(0, bool); before[f"{sh} {i}"] = round(float(np.mean(np.linalg.norm(m[:, 2:], axis=1) * mm)), 2) if len(m) else None
                for x, y, u, v in m[use]:
                    w = np.array([box[0] + x / size * box[3] / asp, box[1] + y / size * box[3]]); d = np.linalg.norm((U - w) * [asp, 1], axis=1); k = np.flatnonzero(d < max(d.min() * 1.3, .003)); k = k[z[k].argmax()]; g = (c["r"] * u - c["u"] * v) * mm / 1000; p, g = s.rest(j[[k]], g[None])
                    if parts and not s._name(j[k]).startswith(tuple(parts)): continue
                    P.append(p[0]); D.append(g[0])
        if len(P) < 3: return dict(動かせる矢印=len(P), 前mm=before)
        P, D = np.array(P), np.array(D); l = np.linalg.norm(D, axis=1); N = D / l[:, None]; R = r / 1000; C = P
        if mirror: m = np.array([1, -1, 1.]); P, N, l = np.concatenate([P, P * m]), np.concatenate([N, N * m]), np.concatenate([l, l]); C = P
        C = C[np.unique(np.round(C / (R * .5)), axis=0, return_index=True)[1]]; K = np.exp(-((P[:, None] - C[None]) ** 2).sum(2) / (2 * R * R)); A = (K[:, :, None] * N[:, None, :]).reshape(len(P), -1); G = np.exp(-((C[:, None] - C[None]) ** 2).sum(2) / (2 * R * R)); reg = np.kron(G, np.eye(3)) * .12 + np.eye(3 * len(C)) * .02; w = np.linalg.solve(A.T @ A + reg, A.T @ l).reshape(-1, 3)      # 矢印の向きの成分だけを合わせる
        q = dict(op="follow", r=float(r), c=np.round(C, 5), w=np.round(w * amount, 6), mirror=False, parts=parts, on=[views, list(box)]); s._back.append(s._before()); s.ops.append(q); n = apply(s.shot.b, [q]); s._put(n); after = {}
        for sh, L in views.items():
            for i in L: m, mm = s._arrows(sh, i, box, size); after[f"{sh} {i}"] = round(float(np.mean(np.linalg.norm(m[:, 2:], axis=1) * mm)), 2) if len(m) else 0.
        return dict(使った矢印=len(D), 動いた部品=sorted(n), 前mm=before, 後mm=after)

    def _depth(s, A, c, o, h, px, box, I, hit, on):
        import cv2
        from .core.geom import Tree
        x, y, W, H = box; g = (np.arange(px) + .5) / px - .5; X, Y = np.meshgrid(g, -g); P = o + X[..., None] * h * c["r"] + Y[..., None] * h * c["u"] + c["n"] * 1.5; d, t = Tree(s.shot.V, s.shot.T).ray(P.reshape(-1, 3), np.broadcast_to(-c["n"], (px * px, 3)), 4.); z = np.where(t >= 0, 1.5 - d, 0).reshape(px, px)[y:y + H, x:x + W]; f = lambda v: cv2.GaussianBlur(v.astype(np.float32), (0, 0), max(2., H / 90)); a = f(A.mean(2)); on = cv2.erode((on & (A.mean(2) > 14)).astype(np.uint8), np.ones((5, 5))) > 0; q = on.copy()
        for _ in range(4): k = np.polyfit(a[q], z[q], 1); e = z - np.polyval(k, a); q = on & (np.abs(e) < 2 * np.std(e[q]))
        e = f(np.where(on, e, 0)) / np.maximum(f(on), .3) * 1000; v = np.clip(e / 30, -1, 1)[..., None]; D = np.where(on[..., None], np.where(v > 0, (1 - v) * [246, 243, 236] + v * [225, 40, 50], (1 + v) * [246, 243, 236] - v * [40, 95, 220]), 246); lo, hi = np.percentile(z[hit], [1, 99]); B = np.where(hit, 40 + 205 * np.clip((z - lo) / max(hi - lo, 1e-6), 0, 1), 0)[..., None].repeat(3, 2); T = []
        for j in np.unique(I[on]):
            m = on & (I == j)
            if m.sum() > .004 * W * H: T.append(dict(部品=str(s.shot.names[j][0] if isinstance(s.shot.names[j], (tuple, list)) else s.shot.names[j]), 前後mm=round(float(np.median(e[m])), 1), 広さ=int(m.sum())))
        return np.concatenate([A.astype(np.uint8), B.astype(np.uint8), D.astype(np.uint8)], 1), sorted(T, key=lambda q: -q["広さ"])

    def _name(s, v):
        o = 0
        for n, p in s.parts:
            if v < o + len(p.V): return n
            o += len(p.V)

    def _arrows(s, sheet, i, box, size):
        a, c = s.panel(sheet, i); asp = a.shape[1] / a.shape[0]; W = max(64, int(size * box[2] * asp / box[3])); z = (box[0] + box[2] / 2, box[1] + box[3] / 2, box[3]); A, B = s.art(sheet, i, (W, size), z), s.draw(sheet, i, (W, size), z, "toon"); return moves(lines(A, size / 900), lines(B, size / 900), size * .075, size * .034), c["h"] * box[3] / size * 1000
