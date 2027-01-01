# Copyright (c) 2026 Lida
"""作品の動画・静止画・GLB へ、布の重なりの計算をつなぐ。

    from halo.softbody.movie import moving
    from halo.overlap.movie import solved
    with moving(stage, plan) as Q:          # 肌の揺れ
        with solved(stage, Q) as R:         # その肌の上で布を解く
            stage.draw(R, f)

作品の overlap.json に "film": true と書いた時だけ働く。カットごと・組ごとに解いて、合格か注意なら布の変位を載せ、不合格か、布が大きく震えたら今の動きのまま出す。どれを使ったかは plan.report["overlap"] に残る。
腕を開く設定 open は使わない（手の位置が変わるため）。立ち姿と計算は、ポリゴンを下げる前の布（p.source）で行い、体との当たりは、いま表示している肌（揺れた後）で見る。
結果は work/cache/overlap/ に残し、人物・動き・設定・計算のコードが同じなら読むだけにする。"""
import copy, hashlib, json, os, sys, time
from contextlib import contextmanager
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from ..core.geom import Tree
from ..sew.sway import posed
from . import check, lift, person, scene, show, solver
from .cmd import Work, code
from .spec import FILE, SKIN, cloths, read
ROOT = Path(__file__).resolve().parents[2]
NAME = "CL02"       # 布の変位を載せるキーの名前（CL02.コマ）
AGAIN = dict(pull=.3, off=(.004, .008), skin=True, cover=True, solver=dict(sub=40, iters=2))      # ポリゴンを下げた布で解き直すとき：目標へ引く強さ・体から空ける幅 m・計算の値
RETRY = dict(cover=False)      # それで不合格のときだけ、もう一度解く値。立ち姿で覆われて見えない体の面（太ももとお尻の境など。動くと表に出る）も相手にする。いつも入れると、走る・蹴るで体との重なりが少し増える
SHAKY = 1.5, 4.      # がたつき（99%）が、今のこの倍＋この mm を超えたカットは使わない
MOVES = 1e-5, 5e-5  # m。布の点・当てる肌の点を、これより動かすキーだけを、布に効く物とみなす
TINY = 1e-6         # m。これより小さい動きは載せない


def say(*a): print(*a, file=sys.stderr, flush=True)


class Take(person.Motion):
    """plan の1カット。骨の動きに、表情・姿勢の補正と、1コマだけ効くキー（肌の揺れ）も入れる"""
    def __init__(s, base, plan, a, n):
        super().__init__(base, plan.D[:, a:a + n], plan.P[:, a:a + n], plan.fps)
        for k, w in plan.w.items():
            w = np.asarray(w, float); s.key[k] = np.full(n, float(w)) if w.ndim == 0 or w.size == 1 else np.ravel(w)[a:a + n] if len(np.ravel(w)) == plan.F else np.zeros(n)
        on = {k: np.flatnonzero(np.abs(w) > 1e-4) for k, w in s.key.items()}; s.key = {k: w for k, w in s.key.items() if len(on[k])}; s.once = {}
        for k in s.key:
            if len(on[k]) == 1 and "." in k and k.rsplit(".", 1)[1].isdigit(): s.once.setdefault(int(on[k][0]), []).append(k)
        s.flash = {k for v in s.once.values() for k in v}

    def at(s, p, frames=None, k=slice(None)):
        if not s.flash & set(p.keys): return super().at(p, frames, k)
        f = np.arange(len(s)) if frames is None else np.asarray(frames).ravel(); o = []      # 1コマずつ、そのコマで効くキーだけを足す（全部のキーを全部のコマに掛けると、コマ数の2乗の時間になる）
        for i in f: use = {a: v[[i]] for a, v in s.key.items() if a not in s.flash or a in s.once.get(int(i), ())}; o.append(posed(p, s.base, s.D[:, [i]], s.P[:, [i]], k, use)[0])
        return np.stack(o) - s.root[f][:, None]


def lifted(p, take):
    """表示の部品 p → 計算に使う、ポリゴンを下げる前の部品。下げた後で足された1コマのキー（服に写した肌の揺れ）は、残った点から補間する"""
    a = getattr(p, "source", None)
    if a is None: return p
    extra = [k for k in p.keys if k not in a.keys and k in take.key]; q = copy.copy(a)
    if not extra: return q
    d, i = cKDTree(np.asarray(a.V)[a.kept]).query(a.V, k=min(4, len(a.kept))); w = 1 / (d + 1e-5) ** 2; w /= w.sum(1, keepdims=True); q.keys = dict(a.keys)
    for k in extra: q.keys[k] = np.einsum("nj,njk->nk", w, np.asarray(p.keys[k], float)[i]).astype("f4")
    return q


def mark(*A):
    """中身の印"""
    h = hashlib.sha256()
    for a in A: a = np.ascontiguousarray(a); h.update(str((a.dtype, a.shape)).encode()); h.update(a.data)
    return h.hexdigest()[:16]


def busy(g):
    """計算に効く布。布として解く所が無い組（硬い飾りだけ）では、飾りを運ぶ布とよける相手だけ。残りの still は数を測るためだけに入っているので、今の動きのままにする"""
    return [n for n in cloths(g) if g["move"] or n not in g["still"] or n == g["hard"]["on"] or n in g["hard"]["avoid"]]


def heed(w, base, g, take):
    """組 g の計算に効く物だけを残した動きと、効く骨の番号。布・載る飾り・当てる肌の点を動かさないキー（表情・まばたき・見る角度ごとの顔や髪の補正）と骨（目や頭）は外す。
    これをしないと、カメラを回す・表情を変えるだけで、同じ布を数分かけて解き直す"""
    r = base.rig; top = {"Neck"}
    for i, n in enumerate(r.names):      # 首と頭と、その先の骨
        j = i
        while j >= 0 and r.names[j] != "Head": j = r.p[j]
        if j >= 0: top.add(n)
    near = {n: {"R": w.b.parts[n].V} for n in cloths(g)}; L = [w.b.parts[n] for n in [*busy(g), *([g["hard"]["root"]] if g["hard"] and g["hard"]["root"] else [])]] + [base.parts[n] for n in busy(g) + g["ride"]]; L = [(p, slice(None)) for p in L]
    for h in (g, {**g, "skin": None}) if g["cling"] else (g,):
        for p, _ in scene.skin(w.b, h, near): x = sum((p.W[n] for n in p.W if n in top), np.zeros(len(p.V))); L.append((p, np.flatnonzero(x <= .05)))
    K = {k for p, i in L for k, d in p.keys.items() if k in take.key and np.abs(np.asarray(d)[i]).max(initial=0) > MOVES[not isinstance(i, slice)]}; B = {r.i["Pelvis"]}
    for p, i in L:
        for n, x in p.W.items():
            if np.max(np.asarray(x)[i], initial=0) > (.05 if not isinstance(i, slice) else .01 if n in top else 1e-4): B.add(r.i[n])
    for j in list(B):      # 立ち姿からの助走は、親に対する向きで動かす
        while (j := r.p[j]) >= 0: B.add(j)
    t = copy.copy(take); t.key = {k: v for k, v in take.key.items() if k in K}; return t, sorted(B)


def same(x):
    """計算の端数（1e-12 ほど。カメラ目線で首を回すだけで、腰の骨にも出る）では変わらない形にする"""
    return np.round(np.asarray(x, float), 5) + 0.


def print_of(p, take=None):
    """部品の形・重み・効いているキーの印（take を省くと、形と重みだけ）"""
    l = getattr(p, "lost", None); K = sorted(k for k in p.keys if take is not None and k in take.key); W = sorted(p.W)
    return [p.name, W, K, mark(p.V, p.T, *(np.asarray(p.W[k]) for k in W), *(np.asarray(p.keys[k]) for k in K), *((l["at"], l["w"], l["off"], l["T"]) if l else ()))]


def bench(base, J, L, folder, take, fresh):
    """命令 halo overlap の段取り（Work）を、組み上がった人物と1カットの動きで使う"""
    w = Work.__new__(Work); w.J, w.every, w.groups, w.fresh, w.done, w.code = J, L, L, fresh, set(), code(); w.b = copy.copy(base); w.b.parts = dict(base.parts)
    for g in L:
        for n in cloths(g): w.b.parts[n] = lifted(base.parts[n], take)
    w.out = folder; return w


def coarse(w, base, g, S, c, X, motion, values=None):
    """ポリゴンを下げた布の網目の上で、細かい解 X を目標にもう一度解く → (立ち姿, 位置, 数)。細かい解の点をそのまま抜き出すと、粗い面が折り目や脚を切る（リダの歩くで、脚との重なりが 0 → 1,049 mm）"""
    v = {**AGAIN, **(values or {})}; u = copy.copy(w); u.b = copy.copy(base); u.b.parts = dict(base.parts); h = {**g, "fine": [], "order": [[a, b] for a, b in g["order"]]}
    for n in cloths(g): q = u.b.parts[n] = copy.copy(base.parts[n]); q.lost = None      # lost が残っていると、減らす前の面へ戻ってしまう
    u.out = w.out / "下げた網目"; u.who = person.key(w.who, "粗い", [mark(u.b.parts[n].V, u.b.parts[n].T) for n in cloths(g)]); Z, rn = u.stand(h)
    if rn["解けない組"]: raise ValueError("ポリゴンを下げた布の立ち姿に、ほどけない重なりが残っている：" + "・".join(rn["解けない組"]))
    L = []
    for q in c["cloths"]:
        n = q["name"]; d, i = cKDTree(S[n]["R"]).query(Z[n]["R"]); free = not q["fixed"]; gap = np.linalg.norm(w.near.near(Z[n]["V"])[0] - Z[n]["V"], axis=1) if free else 0
        L.append(dict(name=n, V=Z[n]["V"], R=Z[n]["V"], T=Z[n]["T"], X=(X[n][:, i] + (Z[n]["R"] - S[n]["R"][i])).astype("f4"), fixed=q["fixed"], pin=np.asarray(q["pin"])[i], pull=np.maximum(np.asarray(q["pull"])[i], v["pull"]), off=np.where(np.asarray(q["pin"])[i], -1., np.clip(gap * .9, v["off"][0], v["off"][1])) if free else np.full(len(i), -1.)))
    B, T = scene.body(scene.skin(w.b, g, S), motion, *scene.times(g, motion), cover=v["cover"])
    if v["skin"]: L.append(dict(name=SKIN, V=B[0].astype("f8"), R=B[0].astype("f8"), T=T, X=B, fixed=True, pin=np.ones(B.shape[1], bool), pull=np.ones(B.shape[1]), off=np.full(B.shape[1], -1.)))      # 体の当たりは布の点しか見ない。粗い面は、体の点に内側から突かれるので、体も動かない布として入れて、面と点・辺と辺でも見る
    return Z, *solver.solve(dict(c, cloths=L), {**g["solver"], **v["solver"]}, say, check=False)


def cut_(base, J, L, take, folder, fresh=False, every=6):
    """1カット → ({部品: 表示の点 (コマ,点,3)}, {組: 記録})"""
    w = bench(base, J, L, folder, take, fresh); Y, r = {}, {}; whole = take
    for g in L:
        t = time.time(); take, bones = heed(w, base, g, whole); motion = copy.copy(take); motion.base = w.b; look = {**g, "fine": []}; names = [*cloths(g), g["hard"]["root"]] if g["hard"] and g["hard"]["root"] else cloths(g)      # fine（細かい網目での表示）は使わない。動画は、いまの部品の点だけを動かす
        body = [base.face.name, *g["skin_with"]]; w.who = person.key([print_of(w.b.parts[n]) for n in names], [print_of(base.parts[n]) for n in body], mark(base.rig.H))      # 立ち姿は、動きによらない
        moved_ = [print_of(w.b.parts[n], take)[2:] for n in names if n not in cloths(g) or n in busy(g)] + [print_of(base.parts[n], take)[2:] for n in body]
        shown = [print_of(base.parts[n], take if n in busy(g) + g["ride"] else None) for n in cloths(g) + g["ride"]]; key = person.key(w.who, moved_, shown, g, w.code, mark(*(same(x) for x in (take.D[bones], take.P[bones])), *(same(take.key[k]) for k in sorted(take.key))), sorted(take.key), take.fps, every, check.SAME, check.MORE, AGAIN, RETRY, SHAKY)
        high = max((float(x.max()) for x in lift.raised(whole).values()), default=0) if g["move"] else 0; more = lift.carried(base, cloths(g), [n for n in check.neighbours(base, g) if n not in g["ride"] and not any(n in q["move"] + q["ride"] for q in L)]) if high > lift.FULL else []; key = person.key(key, "脚", [print_of(base.parts[n], take) for n in more]) if more or high > lift.FULL else key
        f = folder / g["name"] / f"{key}.npz"; f.parent.mkdir(parents=True, exist_ok=True)

        def make():
            S, rn = w.stand(g)
            if rn["解けない組"]: return {}, dict(判定="不合格", 理由=["立ち姿に、ほどけない重なりが残っている：" + "・".join(rn["解けない組"])])
            c, note = scene.build(w.b, g, S, w.axis(g), motion, say); X, q = solver.solve(c, g["solver"], say, check=False)
            if not q.get("有限", True): return {}, dict(判定="不合格", 理由=["計算の結果に、数でない値がある"])
            low = any(getattr(base.parts[n], "source", None) is not None for n in g["move"]); w.near = Tree(c["body"]["X"][0].astype("f8"), c["body"]["T"]) if low else None

            def finish(values=None):      # 表示の点にして、今の動きと比べる
                A, Y, r = coarse(w, base, g, S, c, X, motion, values) if low else (S, X, q)
                if not r.get("有限", True): return {}, dict(判定="不合格", 理由=["計算の結果に、数でない値がある"])
                O, _ = show.show(base, look, A, c, Y, take, say, scene.skin(base, g, A) if g["move"] else None); z = check.judge(check.compare(base, look, A, take, take, O, every, say=say), r)
                shaky = [n for n, v in z["がたつきmm"].items() if v["計算後"][0] > v["今"][0] * SHAKY[0] + SHAKY[1]]
                if shaky: z["判定"] = "不合格"; z["理由"] = ["布が震える：" + "・".join(shaky), *z["理由"]]
                O = {n: x for n, x in O.items() if n not in cloths(g) or n in busy(g)}
                return (O if z["判定"] != "不合格" else {}), {k: z[k] for k in ("判定", "理由", "重なりmm", "体の中の点%", "がたつきmm", "増えた組")}
            O, z = finish()
            if low and not O: say("不合格なので、覆われて見えない体の面も相手にして、もう一度解く"); O, z = finish(RETRY)
            return O, z

        def legs():      # 脚を高く上げて、布の計算では直せないカット
            T = scene.skin(base, g, {n: {"R": base.parts[n].V, "V": base.parts[n].V, "T": base.parts[n].T} for n in cloths(g)}); say("脚を高く上げるカットなので、布を脚の外へ回す"); return lift.solve(base, cloths(g), more, whole, T)

        def either():
            if high > lift.SURE: return legs()
            O, z = make()
            if O or high <= lift.FULL: return O, z
            A, y = legs(); return (A, {**y, "布の計算": z}) if A else (O, {**z, "脚に合わせる": y})
        try: A, z = w.keep(f, key, either)
        except (RuntimeError, ValueError, OSError) as e: A, z = {}, dict(判定="不合格", 理由=[f"計算できなかった：{e}"])
        Y.update(A); r[g["name"]] = {"使った": bool(A), **z, "今回の秒": round(time.time() - t, 1)}; say(f"組「{g['name']}」 {z['判定']} {'使う' if A else '今の動きのまま'}")
    return Y, r


def fitted(stage, plan, Y, a, n):
    """表示の点 Y（腰の移動を引いた骨格の座標）→ コマごとの {部品: (点の番号, 立ち姿の座標での変位)}。描画と同じ4本の重みで戻す"""
    from ..film.output_match import Frames
    F = Frames(stage, plan); S = {q.part.name: q for q in F.person}; i = stage.rig.i["Pelvis"]; o = [{} for _ in range(n)]
    for f in range(n):
        pose = F.pose(a + f, False); root = plan.root[a + f]; hip = plan.P[i, a + f] - stage.rig.H[i]; M = pose[0].reshape(-1, 12)
        for name, X in Y.items():
            q = S[name]; d = (np.asarray(X[f], float) + hip) @ root[:3, :3].T + root[:3, 3] - q.vertices(*pose); k = np.flatnonzero(np.linalg.norm(d, axis=1) > TINY)
            if len(k): o[f][name] = k, np.linalg.solve((q.weights[k] @ M).reshape(-1, 3, 4)[:, :, :3].astype(float), d[k][..., None])[..., 0].astype("f4")
    return o


@contextmanager
def worn(stage, plan, data):
    """{コマ: {部品: (点, 変位)}} を、そのコマだけ効くキーとして載せた plan を渡す。終われば、途中で止まっても元へ戻す"""
    if not data: yield plan; return
    Q = copy.copy(plan); Q.w = dict(plan.w); B = stage.base.parts; old = {n: B[n].keys for d in data.values() for n in d}
    def forget(n):
        if stage.R is not None and n in stage.R.mesh: stage.R._mesh_cache[n].pop("shape", None)
    try:
        for n in old: B[n].keys = dict(old[n]); forget(n)
        for f, d in data.items():
            k = f"{NAME}.{f}"; c = np.zeros(plan.F); c[f] = 1.
            if k in Q.w or any(k in B[n].keys for n in B): raise ValueError(f"変形の名前が重なっています（{k}）。布の計算を2重に載せていないか確かめてください")
            Q.w[k] = c
            for n, (i, v) in d.items(): x = np.zeros(B[n].V.shape, "f4"); x[i] = v; B[n].keys[k] = x
        yield Q
    finally:
        for n, k in old.items():
            if stage.R is not None and n in stage.R.mesh: stage.R.apply_shapes([B[n]], {})
            forget(n); B[n].keys = k


def wanted(stage):
    """→ (設定, [組], 理由)。使わない時は設定が None"""
    if getattr(stage, "base", None) is None: return None, [], None
    at = Path(getattr(stage, "actor", None) or stage.folder)
    if not (at / FILE).is_file(): return None, [], None
    J, L = read(at, stage.base)
    if not J["film"]: return None, [], None
    try: from ..slim.use import tied
    except ModuleNotFoundError: tied = lambda _: False      # ポリゴンを下げる道具がまだ無い版
    own = Path(stage.folder)
    if own.resolve() != at.resolve() and (own / FILE).is_file() and not json.loads((own / FILE).read_text("utf-8-sig")).get("film", False): return None, [], None      # 人物を借りる作品は、自分のフォルダの {"film": false} で切れる
    if tied(own): return None, [], "着脱の撮り置きがある作品なので、布は撮り置きの動きを使う"
    why = solver.lack(); return (None if why else J), L, why


def solve(stage, plan, fresh=False, frames=None):
    """plan のカットを解く（frames を渡すと、そのコマがあるカットを、いちばん後のコマまで）→ ({コマ: {部品: (点, 変位)}}, 記録)"""
    from ..film import shot_frames
    J, L, why = wanted(stage)
    if J is None: return {}, ({"使った": False, "理由": why} if why else None)
    folder = ROOT / "work/cache/overlap" / Path(getattr(stage, "actor", None) or stage.folder).name; data, rows = {}, []
    for c, (a, n) in enumerate(shot_frames(plan.shots, plan.fps)):
        if frames is not None: n = max([f - a + 1 for f in frames if a <= f < a + n], default=0)
        if n < 1: continue
        take = Take(stage.base, plan, a, n); Y, r = cut_(stage.base, J, L, take, folder, fresh); rows.append(dict(カット=c, 始まり=a, コマ=n, 組=r))
        if Y: data.update({a + f: d for f, d in enumerate(fitted(stage, plan, Y, a, n)) if d})
    return data, dict(使った=bool(data), カット=rows, 使わなかった=[f"カット{r['カット']}の{g}" for r in rows for g, z in r["組"].items() if not z["使った"]])


@contextmanager
def solved(stage, plan, frames=None):
    """作品に設定があれば、布を解いた plan を渡す。無い・切ってある・使えない端末では、そのまま渡す。静止画のように一部のコマしか使わないときは frames に番号を渡すと、そこまでで計算を止める"""
    data, r = solve(stage, plan, frames=frames)
    if r is not None and isinstance(getattr(plan, "report", None), dict): plan.report["overlap"] = r
    with worn(stage, plan, data) as Q: yield Q
