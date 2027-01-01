# Copyright (c) 2026 Lida
"""MC22。表地と交差する裏地のうち、外しても後ろに布が残る所だけを外す履歴を作る。

面を動かすと、ひだの間隔より狭い所で別の交差が生まれる。見えない面や、表へ突き抜けて見える面は外す方が確実。
必要な所と不要な所が混ざる面は、辺の中点で分けてから不要な小片だけを外す。
"""
from concurrent.futures import ThreadPoolExecutor
from copy import copy, deepcopy
import numpy as np
from .core.coords import mm_to_m, m_to_mm
from .core.geom import Tree
from .film.output_match import Frames
from .model_crossings import hits
from .modeling import Surface
from .move.audit import Surface as Skin


def directions(n, below=45., turn=0.):
    """全周の向き。見上げは確認図と同じ角度までにする。turn を変えると検査用の別の組になる。"""
    k = np.arange(n)
    z = 1-2*(k+.5)/n
    a = k*np.pi*(3-5**.5)+turn
    r = np.sqrt(1-z*z)
    d = np.c_[r*np.cos(a), r*np.sin(a), z]
    return d[z >= -np.sin(np.radians(below))]


def lattice(m):
    """三角形の中の等間隔の点。辺の上は隣の面と前後が決まらないので使わない。"""
    a = [[i+1/3, j+1/3] for i in range(m) for j in range(m-i)]
    b = [[i+2/3, j+2/3] for i in range(m-1) for j in range(m-1-i)]
    g = np.array(a+b)/m
    return np.c_[g, 1-g.sum(1)]


def normal(tri):
    n = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    return n/np.maximum(np.linalg.norm(n, axis=1), 1.e-15)[:, None]


class View:
    """1つの姿勢。裏地以外は動かないので、探索木を使い回す。"""
    def __init__(self, frames, pair, f):
        self.f = f
        self.pose = None if f < 0 else frames.pose(f)
        self.scale = frames.stage.scale
        v = [self.place(q) for q in frames.person]
        self.a = frames.person[frames.names.index(pair[0])]
        self.x = v[frames.names.index(pair[0])]
        self.outer = Tree(self.x, self.a.tri)
        rest = [(q, w) for q, w in zip(frames.person, v) if q.part.name != pair[1]]
        start = np.cumsum([0]+[len(w) for _, w in rest])
        self.other = Tree(np.vstack([w for _, w in rest]), np.vstack([q.tri+s for (q, _), s in zip(rest, start)]))

    def place(self, q):
        return np.asarray(q.part.V*self.scale if self.pose is None else q.vertices(*self.pose), float)

    def classify(self, skin, pick, points, look, near, behind):
        """面×点ごとに、突き抜け・後ろに布・穴 の見えた回数を返す。pick は skin.tri の行番号。"""
        y = self.place(skin)
        whole = Tree(y, skin.tri)
        # 候補どうしで互いを当てにしないよう、後ろの布には候補の面を含めない。
        spare = np.delete(skin.tri, pick, 0)
        back = Tree(np.vstack([self.x, y]), np.vstack([self.a.tri, spare+len(self.x)]))
        tri = y[skin.tri[pick]]
        side = np.where(normal(tri)@look.T < 0, -1., 1.)
        n = normal(tri)
        out = np.zeros((3, len(pick), len(points)), int)
        for k, w in enumerate(points):
            x = np.einsum("c,tcd->td", w, tri)
            o = x[:, None]+n[:, None]*side[..., None]*2.e-5
            d = np.broadcast_to(look, o.shape)
            free = whole.ray(o, d, 3.)[1] < 0
            i, j = np.nonzero(free)
            keep = self.other.ray(o[i, j], look[j], 3.)[1] < 0
            i, j = i[keep], j[keep]
            if not len(i):
                continue
            t, face = self.outer.ray(x[i]-1.e-6*look[j], -look[j], near)
            poke = (face >= 0) & (t < near)
            poke[poke] = (self.outer.normal(face[poke])*look[j][poke]).sum(1) > 0
            t, face = back.ray(x[i]-1.e-6*look[j], -look[j], behind)
            cloth = (face >= 0) & (t < behind)
            for row, mask in enumerate((poke, ~poke & cloth, ~poke & ~cloth)):
                np.add.at(out[row][:, k], i[mask], 1)
        return out


def skin_of(state, part, frames):
    """編集中の網目を、映像と同じ4本の重みで動かせる形にする。"""
    mesh = state.mesh()
    t, src = mesh.triangulate()
    p = copy(part)
    p.V, p.T, p.mat, p.quads, p.N = mesh.vertices, t, mesh.materials[src], None, None
    x = state.values
    p.W = {k: x[:, 3+i] for i, k in enumerate(part.W)}
    s = 3+len(p.W)
    p.keys = {k: x[:, s+3*i:s+3*i+3] for i, k in enumerate(part.keys)}
    return Skin(p, frames.rig, frames.stage.scale), src


def longest(state, face):
    v = state.values[:, :3]
    f = state.faces[face]
    k = max(range(len(f)), key=lambda i: np.linalg.norm(v[f[i]]-v[f[(i+1) % len(f)]]))
    a, b = f[k], f[(k+1) % len(f)]
    from .modeling.history import edge
    return edge(state.ids[a], state.ids[b]), float(np.linalg.norm(v[a]-v[b]))


def crossings(views, skin, src):
    """姿勢ごとの交差。裏地は編集中の面番号で返す。"""
    out = []
    for w in views:
        rows, h = hits(w.a, skin, w.x, w.place(skin))
        out.append(([(i, int(src[j])) for i, j in rows], h))
    return out


def prune(source, steps):
    """外した面につながらない分割を履歴から除く。後ろから1つずつ抜き、結果が同じ形になる物だけを消す。"""
    from .modeling import History
    cuts = [s for s in steps if s["op"] == "split_edge"]
    used = {k for s in steps if s["op"] == "delete" for k in s["ids"]}
    for s in reversed(cuts):
        # 子の面の名前は「親/分割の名前:番号」。以後の操作に名前が出なければ要らない。
        mark, point = f"/{s['id']}:", f"{s['id']}."
        others = [k for q in steps if q is not s for k in q["ids"]]
        if any(mark in k+":" or point in k for k in others) or any(mark in k for k in used):
            continue
        steps = [q for q in steps if q is not s]
    History(source, steps).evaluate()
    return steps


def suggest(stage, plan, pair, *, samples=None, look=600, near_mm=8., behind_mm=12., piece_mm=3., rounds=5, spare=.2, leak=.05):
    """元の作品は変えず、追加する履歴と記録を返す。

    leak: 突き抜けて見えた回数に対し、外すと後ろが抜ける回数がこの割合までなら丸ごと外す。
    0 にすると、わずかに要る小片だけが残り、色の違う破片が散って見える。
    """
    frames = Frames(stage, plan)
    part = stage.base.parts[pair[1]]
    if samples is None:
        samples = [-1, *np.unique(np.linspace(0, plan.F-1, 7).round().astype(int)).tolist()]
    views = [View(frames, pair, f) for f in samples]
    look, rough = directions(look), directions(200)
    from .modifiers import surface
    source = surface(part)
    state, steps, log = deepcopy(source), [], []
    near, behind, piece = map(mm_to_m, (near_mm, behind_mm, piece_mm))

    def cross_faces(skin, src):
        return {j for rows, _ in crossings(views, skin, src) for _, j in rows}

    def look_at(skin, rows, points, look=look):
        with ThreadPoolExecutor(4) as pool:
            return sum(pool.map(lambda w: w.classify(skin, rows, points, look, near, behind), views))

    skin, src = skin_of(state, part, frames)
    first = cross_faces(skin, src)
    # 交差しなくても、表地の外側へ丸ごと出ている面がある。最初の回だけ全部の面を粗く見る。
    coarse = look_at(skin, np.arange(len(skin.tri)), lattice(2), rough)
    active = first | {int(src[i]) for i in np.flatnonzero(coarse[0].sum(1))}
    active = {state.fid[i] for i in active}
    for level in range(rounds+1):
        index = {k: i for i, k in enumerate(state.fid)}
        faces = sorted(index[k] for k in active if k in index)
        if not faces:
            break
        rows = np.flatnonzero(np.isin(src[skin.faces], faces))
        seen = look_at(skin, rows, lattice(5 if level == 0 else 4))
        total = np.zeros((3, len(state.fid)), int)
        for k in range(3):
            np.add.at(total[k], src[skin.faces[rows]], seen[k].sum(1))
        # 3回目からは、突き抜けが見える小片だけを割る。隠れた交差のために履歴を長くしない。
        # 外せる点の割合。全部が必要な面は割っても得が無い。
        free = np.zeros(len(state.fid))
        np.maximum.at(free, src[skin.faces[rows]], (seen[2] == 0).mean(1))
        cross = cross_faces(skin, src)
        drop = [i for i in faces if total[2, i] <= leak*total[0, i] and (i in cross or total[0, i])]
        log.append(dict(level=level, checked=len(faces), dropped=len(drop), crossing=len(cross)))
        gone = {state.fid[i] for i in drop}
        cut = [state.fid[i] for i in faces if i not in set(drop) and level < rounds and free[i] >= spare
               and (total[0, i] or (level < 2 and i in cross))]
        if drop:
            step = dict(id=f"lining_drop{level}", op="delete", ids=sorted(gone), targets=["film"])
            state.apply(step)
            steps.append(step)
        active = set()
        for k, name in enumerate(cut):
            if name not in state.fid:            # 隣の面の分割で、もう分かれている
                continue
            key, length = longest(state, state.fid.index(name))
            if length <= piece:
                continue
            before = set(state.fid)
            step = dict(id=f"lining_cut{level}_{k}", op="split_edge", ids=[key], targets=["film"])
            state.apply(step)
            steps.append(step)
            active |= set(state.fid)-before
        skin, src = skin_of(state, part, frames)
    steps = prune(source, steps)
    return dict(part=pair[1], samples=samples, rounds=log, steps=steps,
                removed=sum(len(s["ids"]) for s in steps if s["op"] == "delete"),
                cuts=sum(s["op"] == "split_edge" for s in steps))


def table(part, steps):
    """履歴の結果を、元の頂点の組み合わせ（疎行列）と面にする。毎回の再生が要らなくなる。"""
    from scipy.sparse import csr_matrix
    from .modeling import History
    from .modifiers import surface, signature
    source = surface(part)                      # 頂点IDは元の部品で決める。その後に単位行列を載せて再生する
    n = len(part.V)
    source.values = np.column_stack((source.values, np.eye(n)))
    state = History(source, steps).evaluate()
    m = csr_matrix(state.values[:, -n:])
    mesh = state.mesh()
    t, src = mesh.triangulate()
    if mesh.polygons() is not None and part.quads is not None:
        raise ValueError(f"{part.name}: 四角面のある部品は未対応です")
    return dict(part=part.name, source=signature(part),
                data=m.data, indices=m.indices, indptr=m.indptr, shape=np.array(m.shape),
                T=t, mat=mesh.materials[src], weld=np.unique(state.ids, return_inverse=True)[1].ravel())


def save_table(base_name, rows):
    """素体の元データは変えず、隣に trim.npz を置く。"""
    import json
    from .core.geom import ROOT
    path = ROOT/"assets/base"/base_name/"trim.npz"
    head = [dict(part=r["part"], source=r["source"]) for r in rows]
    np.savez_compressed(path, head=json.dumps(head, ensure_ascii=False),
                        **{f"{i}_{k}": v for i, r in enumerate(rows) for k, v in r.items() if k not in ("part", "source")})
    return path


def adopt(base, entries=None):
    """素体に trim.npz があれば、採用済みの裏地に替える。戻り値は替えた部品名。
    同じ素体の下ばきの裾が、脚の肌の切り口まで届いていなければ下げる（届いていれば何もしない）。

    作品の modifiers.json にその部品の履歴があり、元の面番号で書かれていれば替えない。
    元の形を使いたい作品は {"parts": {部品名: {"steps": []}}} と書く。
    """
    import json
    from scipy.sparse import csr_matrix
    from .core.geom import ROOT, unit
    from .modifiers import attributes, signature
    path = ROOT/"assets/base"/str(base.info.get("name"))/"trim.npz"
    if not path.is_file():
        return []
    from .make.outfit import hips, reach
    under = hips(base)[1]
    if under in base.parts and under not in (entries or {}):
        base.parts[under] = copy(base.parts[under])
        reach(base, under)
    done = []
    with np.load(path) as z:
        for i, row in enumerate(json.loads(str(z["head"]))):
            name, source = row["part"], row["source"]
            p = base.parts.get(name)
            entry = (entries or {}).get(name)
            if p is None or (entry is not None and entry.get("source", source) == source):
                continue
            if signature(p) != source:
                import sys
                print(f"注意: {base.info['name']} の {name} は面が変わったので、裏地の直し（trim.npz）を使いません。作り直してください", file=sys.stderr)
                continue
            m = csr_matrix(tuple(z[f"{i}_{k}"] for k in ("data", "indices", "indptr")), shape=z[f"{i}_shape"])
            move = lambda x: (m@x).astype(x.dtype, copy=False)
            q = copy(p)
            for k, x in attributes(p).items():
                setattr(q, k, move(x))
            q.V, q.W, q.keys = move(p.V), {k: move(x) for k, x in p.W.items()}, {k: move(x) for k, x in p.keys.items()}
            q.N = None if p.N is None else unit(m@p.N)
            q.nkeys = {}
            for k, (idx, d) in p.nkeys.items():
                full = np.zeros_like(p.V, dtype=float)
                full[idx] = d
                full = m@full
                hit = np.flatnonzero(full.any(1))
                q.nkeys[k] = (hit, full[hit])
            q.T, q.mat, q.weld, q.quads = z[f"{i}_T"], z[f"{i}_mat"], z[f"{i}_weld"], None
            base.parts[name] = q
            done.append(name)
    return done


def command(args):
    import json
    from pathlib import Path
    from . import cli, stage
    from .cloth_patch import history
    from .modifiers import read, signature, character_source
    folder, cfg = cli.load(args.project)
    cli.person(cfg)
    movie = cfg.get("movie")
    if not movie or not movie.get("shots"):
        raise ValueError("lining には movie.shots が必要です")
    if args.pair[0] == args.pair[1]:
        raise ValueError("--pair は 表地 裏地 の順に、異なる2部品を指定してください")
    out = Path(args.out) if args.out else None
    if out and out.exists():
        raise ValueError(f"上書きしません {out}")
    st = stage.Stage(cfg, folder, plan_only=True, detail="元")
    if args.pair[1] in st.trimmed:
        raise ValueError(f"{args.pair[1]} は素体で裏地の直しを採用済みです。作り直すときは、作品の modifiers.json に "
                         f'{{"parts": {{"{args.pair[1]}": {{"steps": []}}}}}} と書いて元の形から始めてください')
    missing = [k for k in args.pair if k not in st.base.parts]
    if missing:
        raise ValueError(f"部品がありません {missing}")
    spec = history(st, args.pair)               # 面の番号が元のままの履歴だけを受け付ける
    plan = st.plan(movie["shots"], movie["fps"], movie["size"])
    result = suggest(st, plan, args.pair, rounds=args.rounds,
                     samples=[-1, *np.unique(np.linspace(0, plan.F-1, args.samples).round().astype(int)).tolist()])
    if out and result["steps"]:
        doc = read(folder)
        entry = dict(spec, steps=spec.get("steps", [])+result["steps"], normals="follow")
        entry.setdefault("source", signature(character_source(st.base, args.pair[1])))
        doc.setdefault("parts", {})[args.pair[1]] = entry
        out.write_text(json.dumps(doc, ensure_ascii=False, indent=1), "utf8")
        result["saved"] = str(out)
        result["steps"] = len(result["steps"])
    return result


def register(add):
    x = add("lining", command, "表地と交差する裏地のうち、外しても後ろに布が残る所だけを外す案を作る（作品には書き込まない）")
    x.add_argument("--pair", nargs=2, required=True, metavar=("表地", "裏地"))
    x.add_argument("--samples", type=int, default=8, help="休止のほかに調べる姿勢の数")
    x.add_argument("--rounds", type=int, default=5, choices=range(0, 7), help="面を細かく割る回数。0 は面ごと外すだけ")
    x.add_argument("--out", help="案を足した modifiers.json の新しい保存先")
