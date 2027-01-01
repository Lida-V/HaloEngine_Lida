# Copyright (c) 2026 Lida
"""できた部品へ、骨の重み・表情・UV・色・陰影の向きを保ったまま、面を足す・切る。操作は halo/poly.py の物をそのまま使う。

    s = Carry(b.parts["Halo_Skirt"])
    s.do("extrude", sel={"box": [[…], […]]}, d=.01)       押し出す。先の面も脇の面も、元の場所の重みと表情に付いて行く
    b.parts["Halo_Skirt"] = s.close()

作品では projects/<名前>/faces.json に書く。静止画・動画・GLB・窓・確認図・検査・設定画との重ね見（halo see）・採点に出る。消せば元に戻る。
    {"edits": [{"part": "Face.Skin", "mirror": true, "materials": {"角": {"color": "#e8dcc8"}},
                "steps": [["inset", {"sel": {"near": [.08, .03, 1.5], "r": .01}, "w": .003}], ["extrude", {"d": .03, "scale": .4, "steps": 4, "name": "角", "mat": "角"}]]}]}
  part       部品の名前（halo see・--ask で分かる）
  models/*.json の部品だけは、同じ形式の操作を edits の代わりに model_edits に並べる。
  steps      面の操作。inset・extrude・extend・bevel・cut・loop_cut・delete・fill・bridge・solidify・move・smooth など（halo/poly.py）と、選んだ面を丸い板にそろえる round。位置は m（休止の姿勢、正面 +X・左 +Y・上 +Z）
             2つ目からの操作で sel を省くと、直前の操作で作った・動かした面を使う
             ["add", {"steps": […], "rigid": true}] は別に作った形を足す。いちばん近い面に付いて行く。rigid はボタンや金具のように、ゆがませない物
  materials  足す材質。操作の mat に名前で書く（extrude の mat は脇の面だけ。先の面は続けて paint で塗る）
  mirror     反対側にも同じことをする（左右の位置だけを入れ替える）
つないだ面の画像は ["bridge", {…, "look": "mix"・"color"・"a"・"b"・"both"}] で選ぶ（halo/poly.py の bridge）。服を切ると、組み立てで隠していた肌のうち、見えるようになった所が戻る。
3枚以上の面が集まる辺（生成した布に多い）は、操作の後に残ると作品の注意書きに場所が出る。操作の前に ["untangle", {}] を足すとほどける。場所の一覧は python -m halo.carry projects/<作品> [部品名]

足した点は、切った辺の上なら両端の間を割合どおりに、押し出した点・延ばした点・裏の点なら元になった点の値をそのまま、2つの輪をつなぐ間の点なら両側の点を割合どおりに混ぜて受け継ぐ。面の内側に作った点は、その場所の値になる。
それ以外は、つながっている元の面のいちばん近い所から読む（重なっていても、つながっていない面からは読まない。閉じた口の上下の唇など）。
選ぶ面が見つからない・2つ以上に当てはまって決まらない・点が面から離れすぎているときは、元の部品を変えずに、場所と直し方を書いて止まる。
元の点の番号は変えず、新しい点は後ろへ足す。触っていない面は、点・UV・陰影の向きまで元と同じ。"""
import copy, inspect, json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix, identity
from . import fast, poly
from .core.geom import components, follow_normals, normals, tris, unit, weld
from .poly import Poly
FLAT = ("uv", "col", "ink", "ridge", "Nk", "wind", "solid_xyz")      # 面の角ごとに違ってよい値
NOT = ("mirror", "array", "subdiv", "reduce", "merge")
WHOLE = ("bend", "twist", "taper", "solidify")      # 部品全体に掛かる操作


def on_triangles(p, A, B, C):
    """点 p にいちばん近い、三角の上の点 → (距離の2乗, 重み (n,3))"""
    e0, e1, d = B - A, C - A, p - A; a, b, c = (e0 * e0).sum(1), (e0 * e1).sum(1), (e1 * e1).sum(1); x, y = (e0 * d).sum(1), (e1 * d).sum(1); D = np.maximum(a * c - b * b, 1e-30); v, w = (c * x - b * y) / D, (a * y - b * x) / D; W = [np.stack([1 - v - w, v, w], 1)]; W[0][(W[0] < 0).any(1)] = np.nan
    for i, j, P, Q in ((0, 1, A, B), (1, 2, B, C), (2, 0, C, A)): q = Q - P; t = np.clip(((p - P) * q).sum(1) / np.maximum((q * q).sum(1), 1e-30), 0, 1); z = np.zeros((len(A), 3)); z[:, i], z[:, j] = 1 - t, t; W.append(z)
    W = np.stack(W); X = W[..., 0:1] * A + W[..., 1:2] * B + W[..., 2:] * C; r = ((X - p) ** 2).sum(2); r[np.isnan(r)] = np.inf; k = r.argmin(0); i = np.arange(len(A)); return r[k, i], W[k, i]


def _lin(c): c = np.asarray(c, float) / 255; return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


class Carry(Poly):
    """元の部品とのつながりを覚えている網目。V・F は Poly と同じ（同じ場所の点は1つにまとめてある）"""
    def __init__(s, part):
        s.p = p = part; T = p.T; g = weld(p.V, 1e-6) if p.weld is None else np.asarray(p.weld)
        s.weld = g; g = np.unique(g, return_inverse=True)[1].ravel()
        if p.keys:      # 場所が同じでも、動き方の違う点は分ける（閉じた唇の上と下）
            D = np.concatenate([np.asarray(k) for k in p.keys.values()], 1); left = np.arange(len(g)); n = 0; h = np.zeros(len(g), int)
            while len(left): q, a, r = np.unique(g[left], return_index=True, return_inverse=True); ok = np.abs(D[left] - D[left[a[r.ravel()]]]).max(1) < 2e-6; h[left[ok]] = n + r.ravel()[ok]; n += len(q); left = left[~ok]
            g = h
        from .modeling import Mesh
        s.at, s.of = (np.ravel(x) for x in np.unique(g, return_index=True, return_inverse=True)[1:])
        n = len(s.at)
        mesh, refs = Mesh.read(p.V, T, p.mat, p.quads)
        s.corner, s.tri = [], []
        for face, ids in zip(mesh.faces, refs):
            if len(set(s.of[list(face)])) != len(face):
                continue
            s.corner.append(list(face))
            s.tri.append(ids)
        names = [m.name for m in p.mats]
        super().__init__(p.V[s.at], [[int(s.of[a]) for a in f] for f in s.corner]); s.m = [int(p.mat[t[0]]) for t in s.tri]; s.g = [names[k] for k in s.m]; s.F0 = [list(f) for f in s.F]; s.A = identity(n, format="csr"); s.own = np.arange(n); s.mats = list(p.mats); s.fresh = {}; s.rows = list(range(n)); s.on = {}; s.stiff = []; s.last = None; s.half = np.zeros(n, bool); s.made = np.zeros(n, bool); s.span = None; s.light = False; s.told = []

    # ---- 点の出入りを数える。rows[i] は、操作の前のどの点から受け継ぐか：番号、[(番号, 割合), …]、None なら面の上の場所（on）から読む
    def _new(s, P, of=None, on=None):
        P = np.asarray(P, float).reshape(-1, 3); n = len(s.V); r = super()._new(P)
        if of is None: of = [None] * len(P)
        if isinstance(of, tuple): a, b, w = of; w = np.broadcast_to(np.asarray(w, float), (len(P),)); rows = [s._mix(x, y, float(k), n + i) for i, (x, y, k) in enumerate(zip(a, b, w))]
        else:
            rows = [None if a is None else s.rows[a] for a in of]; O = np.asarray(P if on is None else on, float).reshape(-1, 3)
            for i, a in enumerate(of):
                if rows[i] is None: s.on[n + i] = O[i] if a is None else s.on[a]
        if len(rows) != len(P): raise RuntimeError("面の操作の作りが変わり、点の対応を追えません")
        s.rows += rows; s.own = np.r_[s.own, np.full(len(P), -1)]; s.half, s.made = (np.r_[x, np.zeros(len(P), bool)] for x in (s.half, s.made)); return r

    def _mix(s, a, b, w, i):
        """点 a と b の間、b の割合が w"""
        A, B = s.rows[a], s.rows[b]
        if A is None or B is None: g = lambda k: s.on[k] if s.rows[k] is None else s.V[k]; s.on[i] = g(a) * (1 - w) + g(b) * w; return None
        o = {}
        for r, k in ((A, 1 - w), (B, w)):
            for c, v in ((r, 1.),) if type(r) is int else r: o[c] = o.get(c, 0.) + v * k
        return list(o.items())

    def tidy(s):
        u = np.unique([a for f in s.F if len({*f}) > 2 for a in f]).astype(int); V = s.V[u]; super().tidy()
        if not np.array_equal(V, s.V): raise RuntimeError("面の操作の作りが変わり、点の対応を追えません")
        s.rows = [s.rows[a] for a in u]; s.on = {i: s.on[a] for i, a in enumerate(u.tolist()) if s.rows[i] is None}; s.own, s.half, s.made = s.own[u], s.half[u], s.made[u]; return s

    # ---- 選び方：人物の部品では、面から離れた点を黙って受け取らない
    def _mat(s, q): return [q] if not isinstance(q, str) else [i for i, m in enumerate(s.mats) if m.name == q] or [s.material(q)]

    def _reach(s, x, what):
        x = np.asarray(x, float)
        if x.shape != (3,) or not np.isfinite(x).all(): raise ValueError(f"{what} は [x, y, z]（m）で書いてください: {x.tolist()}")
        T, k = tris(s.F); a, b, c = (s.V[T[:, i]] for i in range(3)); d, w = on_triangles(x, a, b, c); j = int(d.argmin()); f = s.V[s.F[k[j]]]; far = d[j] ** .5; lim = max(.005, .25 * float(np.linalg.norm(f - f.mean(0), axis=1).max()))
        if far > lim: raise ValueError(f"{what} {s._at(x)[0]} は、この部品の面から {far * 1000:.1f}mm 離れています。いちばん近い面の上の点は {s._at(w[j] @ np.stack([a[j], b[j], c[j]]))[0]} です")

    def pick(s, sel=None):
        if isinstance(sel, dict) and "near" in sel and "r" not in sel: s._reach(sel["near"], "near")
        return super().pick(sel)

    def loop(s, near=None):
        L = super().loop(near)
        if near is not None:
            X = s.V[L]; c = X.mean(0); far = min(float(np.linalg.norm(X - near, axis=1).min()), float(np.linalg.norm(c - near))); size = float(np.linalg.norm(X - c, axis=1).max())
            if far > max(.005, size): raise ValueError(f"{near} の近くに開いた縁がありません。いちばん近い縁は中心 {s._at(c)[0]}、縁の上の点 {s._at(X[np.linalg.norm(X - near, axis=1).argmin()])[0]} です")
        return L

    def round(s, sel=None, r=None, flat=1.):
        """選んだ面のまとまりを、丸い板にそろえる（角・筒・丸い穴を作る前に）。r 半径（なければ、縁のいちばん近い所の9割。それより大きいと、まわりの面へはみ出しやすい）、flat 0〜1 で平らにする割合"""
        sel = s.pick(sel); nx, _, _ = s._rim(sel); a = next(iter(nx)); L = [a]
        while (b := nx[L[-1]][0]) != a and len(L) <= len(nx): L.append(b)
        if len(L) != len(nx): raise ValueError("選んだ面が、穴のないひとまとまりになっていません")
        X = s.V[L]; c = X.mean(0); n = unit(s.normal(sel).mean(0)); u = unit(np.cross(n, [0, 0, 1.] if abs(n[2]) < .9 else [1., 0, 0])); v = np.cross(n, u); h = (X - c) @ n; q = np.arctan2((X - c) @ v, (X - c) @ u); k = np.arange(len(L)) * 2 * np.pi / len(L); o = np.angle(np.exp(1j * (q - k)).mean()); R = float(np.linalg.norm(X - c - np.outer(h, n), axis=1).min()) * .9 if r is None else r; w = k + o
        U = sorted({a for i in sel for a in s.F[i]} - set(L)); s.V[L] = c + R * (np.cos(w)[:, None] * u + np.sin(w)[:, None] * v) + ((1 - flat) * h)[:, None] * n
        if U:      # 中の点は、縁に合わせて均等に広げる
            E = np.array(list(s.edges(sel))); at = {a: i for i, a in enumerate(U)}; d = np.zeros(len(s.V)); np.add.at(d, E.ravel(), 1.)
            for _ in range(60): Z = np.zeros((len(s.V), 3)); np.add.at(Z, E[:, 0], s.V[E[:, 1]]); np.add.at(Z, E[:, 1], s.V[E[:, 0]]); s.V[U] = Z[U] / d[U, None]
        return s
    def add(s, o, rigid=False):
        n, m = len(s.V), len(o.V); super().add(o); s.rows += [None] * m; s.on.update({n + i: v for i, v in enumerate(o.V)}); s.own = np.r_[s.own, np.full(m, -1)]; s.half, s.made = (np.r_[x, np.zeros(m, bool)] for x in (s.half, s.made))
        if rigid: s.stiff.append((n, len(s.V)))
        return s

    # ---- 操作
    def do(s, op, sel=None, **k):
        """1つの操作。元の値の受け継ぎまで済ませる。できなければ、この操作の前へ戻してから止まる"""
        keep = dict(vars(s), V=s.V.copy(), F=[list(f) for f in s.F], g=list(s.g), m=list(s.m), sharp=dict(s.sharp), mats=list(s.mats), fresh=dict(s.fresh))
        try: return s._do(op, sel, k)
        except Exception as e:
            why = str(e)
            if isinstance(e, (StopIteration, IndexError, KeyError, ZeroDivisionError, np.linalg.LinAlgError)):
                c = Poly.check(Poly(keep["V"], keep["F"])); why = f"この面のまとまりには使えませんでした（部品の 三面以上の辺 {c['三面以上の辺']}・向きの食い違い {c['向きの食い違い']}・つぶれた面 {c['つぶれた面']}）{'' if not why else ' ' + repr(e)}"
            vars(s).clear(); vars(s).update(keep)
            if not isinstance(e, (ValueError, TypeError, StopIteration, LookupError, ArithmeticError)): raise      # 道具の側の誤りは、指示の誤りに見せない
            raise ValueError(why) from e

    def _do(s, op, sel, k):
        if op in NOT or op != "add" and (op != "round" and op not in poly.OPS or isinstance(vars(Poly).get(op), classmethod)): raise ValueError(f"できた部品には使えない操作です: {op}（使えるのは add・round・{'、'.join(sorted(o for o in poly.OPS if o not in NOT and not isinstance(vars(Poly)[o], classmethod)))}）")
        if op == "bridge" and k.get("look", "mix") != "mix": s._again()      # ここまでを一度部品にして、縁の内側の画像をたどれるようにする
        V, F = s.V.copy(), [list(f) for f in s.F]; s.rows = list(range(len(V))); s.on = {}; s.stiff = []; s.span = None
        if op == "add":
            q = dict(k); o = q.pop("o", None); bad = set(q) - {"steps", "rigid"}
            if bad: raise ValueError(f"知らない項目 {'、'.join(sorted(bad))}（使えるのは steps、rigid）")
            o = poly.run(q.pop("steps"), "add") if o is None else o; s.add(o, **q); s.last = list(range(len(F), len(s.F)))
        else:
            f = getattr(s, op); names = inspect.signature(f).parameters; bad = set(k) - set(names)
            if bad: raise ValueError(f"知らない項目 {'、'.join(sorted(bad))}（使えるのは {'、'.join(names)}）")
            bad = [q for q, v in k.items() if isinstance(v, str) and q not in ("mat", "inner", "name", "keep", "axis", "up", "look")]
            if bad: raise ValueError(f"{'、'.join(bad)} は数で書いてください: {'、'.join(k[q] for q in bad)}")
            for q in ("mat", "inner"):
                if isinstance(k.get(q), str): k[q] = s.material(k[q])
                elif k.get(q) is not None and not 0 <= k[q] < len(s.mats): raise ValueError(f"材質の番号 {k[q]} はありません（0〜{len(s.mats) - 1}。名前でも書けます）")
            if op == "bevel" and sel is None and (k.get("angle") is not None or k.get("edges") is not None): pass      # 折れた辺の全部
            elif op == "untangle" and sel is None: pass      # 部品全体
            elif "sel" in names:
                if sel is None:
                    if s.last is None: raise ValueError("sel に、どの面かを書いてください")
                    sel = s.last
                else:
                    sel = s.pick(sel); twice = [i for i in sel if s.half[s.F[i]].all()] if op not in ("paint", "rename") else []
                    if twice: raise ValueError(f"mirror の反対側で、すでに操作した面を {len(twice)} 枚選んでいます（{s._at(s.center(twice[:1]))[0]} など）。左右に分かれる選び方にするか、mirror を外してください")
                k["sel"] = sel = s.pick(sel)
            elif sel is not None: raise ValueError(f"{op} に sel はありません")
            if op == "loop_cut": s._reach(k.get("at"), "at")
            if op == "cut":
                n = unit(np.asarray(k.get("normal", (0, 0, 1)), float)); d = (s.V[np.unique([a for f_ in s.F for a in f_])] - np.asarray(k.get("at", (0, 0, 0)), float)) @ n
                if d.min() > 1e-9 or d.max() < -1e-9: raise ValueError(f"切る平面が、この部品を通っていません（いちばん近い所まで {np.abs(d).min() * 1000:.1f}mm。部品の範囲 {s._at(s.V.min(0))[0]}〜{s._at(s.V.max(0))[0]}）")
            n = len(s.F); f(**k); s.last = list(map(int, sel)) if sel is not None and op in ("extrude", "inset", "round", "move", "smooth", "paint", "rename", "flip") else [i for i in range(n, len(s.F))] or None
        if not len(s.F): raise ValueError("部品の面が1つも残りません")
        if not np.isfinite(s.V).all(): raise ValueError("点の位置が計算できませんでした")
        s._inherit(V, F)
        if op == "untangle": s.light = True      # 切り離した所の陰影は、元のまま
        elif op in ("bevel", "bridge", "inset", "extrude", "extend", "fill", "loop_cut", "solidify", "cut") and s.last:
            near = {a for i in s.last for a in s.F[i]}; L = s.tangles({i for i, f in enumerate(s.F) if not near.isdisjoint(f)})
            if L: s.told.append(f"{op}: 3枚以上の面が集まる辺が {sum(q['辺'] for q in L)} 本残っています（{'、'.join(str(q['中心']) for q in L[:4])}{' ほか' if len(L) > 4 else ''}）。元の部品のつながりの乱れです。直すときは、この操作の前に [\"untangle\", {{\"sel\": …}}] を足してください")
        if s.span: s._again(s._paint(len(F)), s.last)
        return s

    def _again(s, skin=None, last=None):
        """ここまでの形を部品にして、開き直す。元の点の番号は変わらない"""
        at = lambda x: tuple(np.round(x, 9).tolist()); half, made = ({at(v) for v in s.V[k]} for k in (s.half, (s.own < 0) | s.made)); want = {frozenset(at(s.V[a]) for a in s.F[i]) for i in last or ()}; fresh, told = s.fresh, s.told; p = s.close(skin=skin); s.__init__(p); s.fresh, s.told = fresh, told; P = [at(v) for v in s.V]
        s.half, s.made = (np.array([v in q for v in P], bool) for q in (half, made)); s.last = [i for i, f in enumerate(s.F) if frozenset(P[a] for a in f) in want] or None

    # ---- つないだ面の画像
    def _span(s, A, B, look, mat): s.span = (A, B, look, mat)

    def _paint(s, first):
        """つないだ面（first 番目から後ろ）の角ごとの、画像の位置か色 → {面: [角ごとの {項目: 値}]}。縁から内側へ、面の上をまっすぐたどって読む"""
        A, B, look, mat = s.span; s.span = None; p = s.p; n, m = len(A), len(B); E = s.edges(range(first))
        if look != "color" and p.uv is None: raise ValueError(f"look: {look} は、画像のある部品だけで使えます。この部品では color か、mat で材質を選んでください")
        comp = components(len(p.V), p.T); ring = {}      # 点 → (a の輪の上の位置, b の輪の上の位置)
        for i, a in enumerate(A): ring[a] = (float(i), i / n * m)
        for j, b in enumerate(B): ring[b] = (j / m * n, float(j))
        new = sorted({a for f in s.F[first:] for a in f} - set(ring)); ring.update({a: (float(q % n), q % n / n * m) for q, a in enumerate(new)})      # 間の段は、輪と同じ数ずつ並ぶ
        side = []
        for L in (A, B):
            k = len(L); host = [E[(min(L[i], L[(i + 1) % k]), max(L[i], L[(i + 1) % k]))][0][0] for i in range(k)]; X = s.V[L]; D = np.zeros((k, 3)); N = s.normal(host)
            for i, h in enumerate(host): e = unit(X[(i + 1) % k] - X[i]); d = np.cross(N[i], e); d = d if d @ (s.V[s.F[h]].mean(0) - X[i]) > 0 else -d; D[i] += d; D[(i + 1) % k] += d
            side.append(dict(X=X, D=unit(D + 1e-12), host=host, isle=np.array([comp[s.corner[h][0]] for h in host]), k=k))
        def edge(q, u): i = np.floor(u).astype(int); w = (u - i)[:, None]; i %= q["k"]; j = (i + 1) % q["k"]; return q["X"][i] * (1 - w) + q["X"][j] * w, unit(q["D"][i] * (1 - w) + q["D"][j] * w)
        def lane(f, z):      # この面が、輪 z のどの辺の続きか
            u = np.array([ring[a][z] for a in f]); k = side[z]["k"]; u = np.where(u < u.max() - k / 2, u + k, u); return int(np.floor(u.mean() - 1e-6)) % k
        faces = range(first, len(s.F)); out = {i: [{} for _ in s.F[i]] for i in faces}
        if look == "color":
            C = []
            for q in side:      # 縁の内側 6mm の平均の色。輪に沿って少しならす
                c = np.zeros((q["k"], 3))
                for g in np.unique(q["isle"]): i = np.flatnonzero(q["isle"] == g); c[i] = np.mean([s._colour(*s._walk(comp == g, q["X"][i], q["D"][i], np.full(len(i), x))) for x in (.0005, .002, .004, .006)], 0)
                for _ in range(3): c = c / 2 + (np.roll(c, 1, 0) + np.roll(c, -1, 0)) / 4
                C.append(c)
            h = side[0]["host"][0]; o = p.mats[s.m[h]] if mat is None else s.mats[mat]; w = copy.copy(o); w.texture = w.iris = w.solid = None; w.color, w.vcol, w.name = (1., 1., 1.), True, f"{o.name}・つなぎ"; same = [i for i, x in enumerate(s.mats) if x.name == w.name]; z = same[0] if same else len(s.mats)
            if not same: s.mats.append(w)
            for i in faces:
                s.m[i] = z
                for r, a in zip(out[i], s.F[i]): ua, ub = (np.array([x]) for x in ring[a]); x = s.V[a]; da, db = (float(np.linalg.norm(x - edge(q, u)[0][0])) for q, u in zip(side, (ua, ub))); t = da / max(da + db, 1e-12); mix = lambda c, u: c[int(u[0]) % len(c)] * (1 - u[0] % 1) + c[(int(u[0]) + 1) % len(c)] * (u[0] % 1); r["col"] = mix(C[0], ua) * (1 - t) + mix(C[1], ub) * t
            if p.col is None: s.p = copy.copy(p); s.p.col = np.ones((len(p.V), 3))
            return out
        jobs = {}
        for i in faces:
            f = s.F[i]; z = {"a": 0, "b": 1}.get(look)
            if z is None: x = s.V[f].mean(0); z = int(np.mean([np.linalg.norm(s.V[a] - edge(side[0], np.array([ring[a][0]]))[0][0]) for a in f]) > np.mean([np.linalg.norm(s.V[a] - edge(side[1], np.array([ring[a][1]]))[0][0]) for a in f]))
            j = lane(f, z)
            if mat is None: s.m[i] = s.m[side[z]["host"][j]]
            q = side[z]["X"]; mid = (q[j] + q[(j + 1) % len(q)]) / 2; jobs.setdefault((z, int(side[z]["isle"][j])), []).extend((i, c, a, j, mid) for c, a in enumerate(f))
        for (z, g), L in jobs.items():
            X, D = edge(side[z], np.array([ring[q[2]][z] for q in L])); v, w = s._walk(comp == g, X + (np.array([q[4] for q in L]) - X) * .02, D, np.linalg.norm(s.V[[q[2] for q in L]] - X, axis=1))      # 画像の切れ目の上では、この面の側から読む
            for k in ("uv", "col"):
                if getattr(p, k) is not None:
                    q = (np.asarray(getattr(p, k), float)[v] * w[..., None]).sum(1)
                    for (i, c, *_), x in zip(L, q): out[i][c][k] = x
            fine = np.linalg.norm(p.uv[p.T[:, 0]] - p.uv[p.T[:, 1]], axis=1) / np.maximum(np.linalg.norm(p.V[p.T[:, 0]] - p.V[p.T[:, 1]], axis=1), 1e-9); fine = float(np.median(fine))
            for i, j in {q[0]: q[3] for q in L}.items():      # たどる途中で画像の切れ目を渡った面：いちばん縁に近い角から、縁の内側の面と同じ割合で画像を広げる
                f, h = s.F[i], side[z]["host"][j]; x = s.V[f]; U = np.array([r["uv"] for r in out[i]]); q = p.V[s.corner[h]]; q, r = q - q[0], p.uv[s.corner[h]] - p.uv[s.corner[h][0]]; J = np.linalg.lstsq(q, r, rcond=1e-3)[0]; o = np.linalg.norm(J, 2); J *= min(1., 1.5 * fine / max(o, 1e-12)); big = 2.5 * min(o, 1.5 * fine)
                if (np.linalg.norm(U - np.roll(U, 1, 0), axis=1) <= big * np.linalg.norm(x - np.roll(x, 1, 0), axis=1) + 1e-9).all(): continue
                u = np.array([[ring[a][z]] for a in f]); u = np.where(u < u.max() - side[z]["k"] / 2, u + side[z]["k"], u); X, D = zip(*(edge(side[z], w) for w in u)); X, D = np.concatenate(X), np.concatenate(D); d = np.linalg.norm(x - X, axis=1); c = int(d.argmin()); U = U[c] + (X + D * d[:, None] - X[c] - D[c] * d[c]) @ J
                for r, w in zip(out[i], U): r["uv"] = w
        return out

    def _walk(s, on, X, D, L, step=.0015):
        """部品の面のうち、点の組 on の所だけを、X から D の向きへ L m まっすぐ進む → 着いた所の (三角の点 (n,3), 割合 (n,3))。端まで来たら折り返す"""
        from .core.geom import Tree
        p = s.p; T = p.T[on[p.T].all(1)]; t = Tree(p.V, T); x, k = t.near(X + D * 1e-7); D = D.copy(); n = int(np.clip(np.ceil(L.max() / step), 1, 400)); h = L / n
        for _ in range(n):
            N = t.normal(k); D = unit(D - (D * N).sum(1)[:, None] * N + 1e-15); y, j = t.near(x + D * h[:, None]); back = ((y - x) * D).sum(1) < .5 * h; D[back] *= -1; x, k = np.where(back[:, None], x, y), np.where(back, k, j)
        v = T[k]; a, b, c = (p.V[v[:, i]] for i in range(3)); e, f, r = b - a, c - a, x - a; ee, ef, ff, re, rf = ((q * z).sum(1) for q, z in ((e, e), (e, f), (f, f), (r, e), (r, f))); d = np.maximum(ee * ff - ef * ef, 1e-30); u, w = (ff * re - ef * rf) / d, (ee * rf - ef * re) / d; w = np.clip(np.stack([1 - u - w, u, w], 1), 0, 1); return v, w / w.sum(1, keepdims=True)

    def _colour(s, v, w):
        """面の上の場所の色（画像 × 材質の色 × 点の色。線形）"""
        p = s.p; of = {}
        for t, k in zip(np.sort(p.T, 1).tolist(), p.mat.tolist()): of.setdefault(tuple(t), k)
        m = np.array([of[tuple(sorted(q))] for q in v.tolist()]); out = np.zeros((len(v), 3)); uv = None if p.uv is None else (p.uv[v] * w[..., None]).sum(1)
        for k in np.unique(m):
            i, M = m == k, p.mats[k]; c = np.tile(np.asarray(M.color[:3], float), (int(i.sum()), 1))
            if M.texture is not None and uv is not None:
                a = np.asarray(M.texture); h, l = a.shape[:2]; x, y = uv[i, 0] * l - .5, uv[i, 1] * h - .5; x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int); g = lambda r, q: _lin(a[r % h, q % l, :3]); fx, fy = (x - x0)[:, None], (y - y0)[:, None]; c = c * ((g(y0, x0) * (1 - fx) + g(y0, x0 + 1) * fx) * (1 - fy) + (g(y0 + 1, x0) * (1 - fx) + g(y0 + 1, x0 + 1) * fx) * fy)
            if M.vcol and p.col is not None: c = c * (np.asarray(p.col, float)[v[i], :3] * w[i][..., None]).sum(1)
            out[i] = c
        return out

    def material(s, name):
        if name in s.fresh: return s.fresh[name]
        k = [i for i, m in enumerate(s.mats) if m.name == name]
        if not k: raise ValueError(f"材質 {name!r} がありません（{'、'.join(m.name for m in s.mats)}）")
        return k[0]

    def _inherit(s, V, F):
        """新しい点が、操作の前のどの点からどれだけ受け継ぐかを決める"""
        n = len(V); new = np.array([i for i, q in enumerate(s.rows) if q is None], int); one = np.array([q if type(q) is int else -1 for q in s.rows], int); k = np.flatnonzero(one >= 0); mix = [(i, c, w) for i, q in enumerate(s.rows) if type(q) is list for c, w in q]; r, c, w = [k], [one[k]], [np.ones(len(k))]
        if mix: a, b, d = zip(*mix); r.append(np.array(a, int)); c.append(np.array(b, int)); w.append(np.array(d, float))
        if len(new):
            hold = {int(a): i for i, a in enumerate(new)}; link = [set() for _ in new]; side = [set() for _ in new]; near = [[] for _ in new]; up = lambda a: () if s.rows[a] is None else (s.rows[a],) if type(s.rows[a]) is int else tuple(q[0] for q in s.rows[a])
            for f in s.F:
                q = [hold[a] for a in f if a in hold]
                if q: known = {b for a in f for b in up(a)}; [link[i].update(known) or side[i].update(q) or near[i].append(known) for i in q]
            while True:      # 新しい点だけに囲まれた点は、隣の新しい点を通してたどる
                go = [(i, set().union(*(link[j] for j in side[i]))) for i in range(len(new)) if not link[i]]; go = [(i, q) for i, q in go if q]
                if not go: break
                for i, q in go: link[i] = q
            on = {}; X = np.array([s.on[int(a)] for a in new])
            for i, f in enumerate(F): [on.setdefault(a, []).append(i) for a in f]
            far = [i for i in range(len(new)) if not link[i]]; best = np.zeros((len(new), 3), int); bw = np.zeros((len(new), 3)); gap = np.zeros(len(new))
            for i in range(len(new)):
                if not link[i]: continue
                own = max(near[i], key=len, default=()); tight = set.intersection(*(set(on.get(a, ())) for a in own)) if own else set()      # 切った面そのもの。同じ場所を通る別の面より先に見る
                for J in (tight, {j for a in link[i] for j in on.get(a, ())}):
                    if not J: continue
                    t = np.array([(F[j][0], F[j][k], F[j][k + 1]) for j in J for k in range(1, len(F[j]) - 1)]); d, q = on_triangles(X[i], *(V[t[:, k]] for k in range(3))); k = d.argmin(); best[i], bw[i], gap[i] = t[k], q[k], d[k]
                    if d[k] < 1e-16: break
            if far:      # つながっていない形は、いちばん近い面から
                from .core.geom import Tree
                T = tris(F)[0]; P, k = Tree(V, T).near(X[far])
                for i, x, j in zip(far, X[far], k): d, q = on_triangles(x, *(V[T[j:j + 1, a]] for a in range(3))); best[i], bw[i], gap[i] = T[j], q[0], d[0]
            for a, b in s.stiff: q = np.array([i for i, v in enumerate(new) if a <= v < b], int); k = q[gap[q].argmin()]; best[q], bw[q] = best[k], bw[k]
            r.append(np.repeat(new, 3)); c.append(best.ravel()); w.append(bw.ravel())
        M = csr_matrix((np.concatenate(w), (np.concatenate(r), np.concatenate(c))), (len(s.V), n)); s.A = (M @ s.A).tocsr(); s.A.data[s.A.data < 1e-9] = 0; s.A.eliminate_zeros()

    def _ground(s, cf, host, mat, comp, FN, FO, X0, PX):
        """元の面の上にある新しい面が、画像の切れ目の向こう側へほとんど乗っている所（小さな面の内側に、面より広い縁を作ったときなど）は、実際に下にある面から値を読む → host を書き換える"""
        p, A = s.p, s.A; n = len(X0); lo, hi = np.full(n, len(comp)), np.full(n, -1); np.minimum.at(lo, s.of, comp); np.maximum.at(hi, s.of, comp); seam = lo < hi      # 画像の切れ目の上の点
        c, o, m = fast.corners(cf); near = np.asarray(A[c] @ seam.astype(float)) > 0; go = np.flatnonzero(np.logical_or.reduceat(near, o) & (m > 2) & (m < 5))
        if not len(go): return
        isle = np.array([comp[q[0]] for q in s.corner]); of = {}; [of.setdefault(a, []).append(j) for j, f in enumerate(s.F0) for a in f if seam[a]]; use = {a for z in go for a in cf[z]}; src = {a: set(A.indices[A.indptr[a]:A.indptr[a + 1]].tolist()) for a in use}
        for z in go.tolist():
            f = cf[z]; c = set().union(*(src[a] for a in f))
            if c == set(s.F0[host[z]]) and all(len(src[a]) == 1 for a in f): continue      # 元の面そのもの（裏・押し出した先）
            J = sorted({j for x in c for j in of.get(x, ()) if p.mat[s.tri[j][0]] == mat[z] and FN[z] @ FO[j] > .3})
            if len({isle[j] for j in J} | {isle[host[z]]}) < 2: continue
            P = PX[f]; T, k = tris([s.F0[j] for j in J]); G = isle[np.array(J)[k]]; I = [(0, 1, 2)] if len(f) == 3 else [(0, 1, 2), (0, 2, 3)]; area = [float(np.linalg.norm(np.cross(P[b] - P[a], P[d] - P[a]))) for a, b, d in I]; vote = {}
            if sum(area) < 1e-10: continue      # 押し出した脇の面
            for (a, b, d), r in zip(I, area):
                for w in ((1 / 3, 1 / 3, 1 / 3), (.6, .2, .2), (.2, .6, .2), (.2, .2, .6), (.45, .45, .1), (.45, .1, .45), (.1, .45, .45)):
                    q = on_triangles(np.array(w) @ P[[a, b, d]], *(X0[T[:, x]] for x in range(3)))[0]; m = float(q.min()); own = q[G == isle[host[z]]]; g = isle[host[z]] if len(own) and own.min() <= m + 1e-14 else G[q.argmin()]; vote[g] = vote.get(g, 0.) + r
            g = max(vote, key=vote.get)
            if g != isle[host[z]] and vote[g] > .75 * sum(vote.values()):
                x = P.mean(0); i = np.flatnonzero(G == g); wide = float(((P - x) ** 2).sum(1).max())
                if max(on_triangles(q, *(X0[T[i, r]] for r in range(3)))[0].min() for q in P) > .09 * wide: continue      # 角がその島から離れていれば、引き伸ばされるので替えない
                host[z] = J[k[i[on_triangles(x, *(X0[T[i, q]] for q in range(3)))[0].argmin()]]]

    # ---- 部品へ戻す
    def close(s, smooth=40., skin=None):
        """部品にする。smooth 度より折れた足した面の角は、陰影をつなげない。skin は {面: [角ごとの {項目: 値}]}（画像の位置・色を、受け継ぐ値の代わりに使う）"""
        from dataclasses import replace
        p = s.p; n0, ng = len(p.V), len(s.at); A = s.A; old = s.own >= 0; move = np.zeros((ng, 3)); move[s.own[old]] = s.V[old] - p.V[s.at[s.own[old]]]; move[np.abs(move).max(1) < 1e-12] = 0; V0 = p.V + move[s.of]; X0 = V0[s.at]
        moved = move.any(); N0 = p.N if p.N is None or not moved else follow_normals(unit(p.N), normals(p.V, p.T, s.weld), normals(V0, p.T, s.weld))
        flat = {k: np.asarray(getattr(p, k), float) for k in FLAT if getattr(p, k) is not None}; own = np.where(s.own < 0, -1 - np.arange(len(s.own)), s.own).tolist(); h = fast.match([[own[a] for a in f] for f in s.F], s.m, s.F0, [p.mat[x[0]] for x in s.tri]).tolist(); change = [i for i, x in enumerate(h) if x < 0]; keep = sorted((x, i) for i, x in enumerate(h) if x >= 0)      # 同じ点を同じ向きで使う面が何枚も重なっていても（輪郭線の向きの重み付けなど）、1枚ずつ元と結ぶ
        hold = np.zeros(len(p.T), bool); [hold.__setitem__(list(s.tri[h]), True) for h, _ in keep]; seen = {t for x in s.tri for t in x}; hold[[t for t in range(len(p.T)) if t not in seen]] = True      # 1点につぶれた面は、触らずに残す
        lies = np.linalg.norm(A @ X0 - s.V, axis=1) < 1e-7; FN = s.normal(); C0, _, nf = fast.corners(s.F); up = fast.around(C0, np.repeat(np.arange(len(s.F)), nf), ng if len(s.V) < ng else len(s.V))
        cos = np.cos(np.radians(smooth)); size = fast.length(fast.cross_sum(s.V, s.F))
        row = lambda a: (A.indices[A.indptr[a]:A.indptr[a + 1]], A.data[A.indptr[a]:A.indptr[a + 1]]); FO = Poly(p.V[s.at], s.F0).normal()
        comp = copies = isle = None
        def afar(c, w, h, mid):
            """元の面 h の角に無い点の値：h と UV がつながる面の上で読む（切れ目の向こうの画像をまたがない）"""
            nonlocal comp, copies, isle
            if isle is None:      # 描画の点（UVの切れ目で分かれる）ごとの面
                isle = {}
                for j, q in enumerate(s.corner): [isle.setdefault(a, []).append(j) for a in q]
            x = w @ X0[c]; t = np.array([(q[0], q[z], q[z + 1]) for j in sorted({j for a in s.corner[h] for j in isle[a]}) for q in (s.corner[j],) for z in range(1, len(q) - 1)]); d, q = on_triangles(x, *(V0[t[:, z]] for z in range(3))); k = int(d.argmin()); f = V0[s.corner[h]]
            if d[k] < .01 * float(((f - f.mean(0)) ** 2).sum(1).max()): return t[k].tolist(), q[k]
            if copies is None: comp = components(len(p.V), p.T) if comp is None else comp; o = np.argsort(s.of, kind="stable"); copies = np.split(o, np.cumsum(np.bincount(s.of))[:-1])
            v = []
            for a in c:      # 離れた所（つないだ先の輪など）は、同じ島の中のその点。無ければ、島の縁の値
                z = copies[a][comp[copies[a]] == comp[s.corner[h][0]]]
                if not len(z): return t[k].tolist(), q[k]
                v.append(int(z[0] if mid is None else z[((p.uv[z] - mid) ** 2).sum(1).argmin()]))
            return v, w
        cf = [s.F[i] for i in change]; ch = np.array(change, np.int64); a_, o_, n_ = fast.corners(cf); w_ = np.repeat(np.arange(len(cf)), n_); at_ = np.array([s.m[i] for i in change], np.int64); PX = A @ X0
        host = fast.hosts(cf, s.F0, (A.indptr, A.indices), ng, X0, PX, at_, np.array([p.mat[x[0]] for x in s.tri], np.int64)) if len(cf) else np.zeros(0, np.int64)      # 値を読む元の面
        if p.uv is not None and len(cf): comp = components(len(p.V), p.T); s._ground(cf, host, at_, comp, FN[ch], FO, X0, PX)
        off = np.logical_or.reduceat(~lies[a_], o_) | ((FN[ch] * FO[host]).sum(1) < cos) if len(cf) else np.zeros(0, bool)      # 元の面から折れている面（切り口のふた・裏・背中合わせ）は、元の陰影の向きを借りない
        need = N0 is not None or s.light or bool(off.any()); base = N0 if N0 is not None else normals(V0, p.T, s.weld) if need else None
        uh, hr = np.unique(host, return_inverse=True); hc = [s.F0[h] for h in uh]; hw, _, hn = fast.corners(hc); hv = fast.corners([s.corner[h] for h in uh])[0]; key = np.repeat(np.arange(len(uh)), hn) * ng + hw; q = np.argsort(key); key, hv = key[q], hv[q]      # 元の面の角：元の点 → 描画の点
        one = np.diff(A.indptr)[a_] == 1; first = A.indices[np.minimum(A.indptr[a_], len(A.indices) - 1)]; wt = A.data[np.minimum(A.indptr[a_], len(A.data) - 1)]; look = hr.ravel()[w_] * ng + first; k = np.minimum(np.searchsorted(key, look), max(len(key) - 1, 0)); plain = one & (key[k] == look) if len(key) else np.zeros(len(a_), bool)
        if skin: plain &= ~np.isin(ch, list(skin))[w_]
        v_ = np.where(plain, hv[k], -1) if len(key) else np.full(len(a_), -1); E = {q: np.zeros((len(a_), *z.shape[1:])) for q, z in flat.items()}; NNs = np.zeros((len(a_), 3)); far_ = off[w_]; reuse = plain & (s.own[a_] >= 0) & ~far_ if len(a_) else np.zeros(0, bool)
        for q, z in flat.items(): E[q][plain] = z[v_[plain]] * wt[plain].reshape(-1, *[1] * (z.ndim - 1))
        if need:
            j = np.flatnonzero(far_); NNs[j] = fast.bent_normals(a_[j], ch[w_[j]], up, FN, size, cos)
            j = np.flatnonzero(plain & ~far_); x = base[v_[j]] * wt[j, None]; q = fast.length(x); NNs[j] = np.where((q > .1)[:, None], x / np.maximum(q, 1e-30)[:, None], FN[ch[w_[j]]])
        low = v_.copy()      # 角ごとの、いちばん先の描画の点（つぶれた細い面の向きに使う）
        for z in np.flatnonzero(~plain).tolist():      # 2点以上から混ぜる角・画像の切れ目をまたぐ角は、1つずつ
            i, a = change[w_[z]], int(a_[z]); h = int(host[w_[z]]); see = dict(zip(s.F0[h], s.corner[h])); mid = None if p.uv is None else p.uv[s.corner[h]].mean(0); put = (skin or {}).get(i); c, w = row(a); c = c.tolist()
            if all(x in see for x in c): v = [see[x] for x in c]
            else: v, w = afar(c, w, h, mid)
            e = {k: np.tensordot(w, z_[v], 1) for k, z_ in flat.items()}; put = None if put is None else put[z - int(o_[w_[z]])]; kept = put is None or all(np.abs(x - e[k]).max() < 1e-7 for k, x in put.items())
            if not kept: e.update(put)
            if need and not far_[z]: nn = w @ base[v]; q = float(np.sqrt(nn @ nn)); NNs[z] = nn / q if q > .1 else FN[i]      # 打ち消し合う向きの間では、面の向き
            low[z] = v[0]; reuse[z] = s.own[a] >= 0 and len(v) == 1 and not far_[z] and kept
            for k, x in e.items(): E[k][z] = x
        if need:
            for z in np.flatnonzero((NNs * NNs).sum(1) < .5).tolist(): NNs[z] = next((unit(x) for x in (FO[host[w_[z]]], base[low[z]]) if x @ x > .01), np.array([0, 0, 1.]))      # つぶれた細い面
        z = np.flatnonzero(~reuse); g, k = fast.first_rows(np.column_stack([a_[z], *(np.round(E[q][z].reshape(len(z), int(np.prod(E[q].shape[1:]))), 6) for q in flat), *([np.round(NNs[z], 4)] if need else [])])); low[z] = n0 + g; k = z[k]; NG = a_[k]; NV, NN, NW = s.V[NG], NNs[k], {q: E[q][k] for q in flat}; x = low.tolist(); NF = [x[a:a + n] for a, n in zip(o_.tolist(), n_.tolist())]
        m = len(NV); G = np.array(NG, int); tri = [[0, 1, 2]]; Z = [tri if len(f) == 3 else poly.pieces(s.V[f]) for f in cf]; rows = [[f[a] for a in x] for f, z in zip(NF, Z) for x in z]; mt = [s.m[i] for i, z in zip(change, Z) for _ in z]; T, k = tris(rows) if rows else (np.zeros((0, 3), np.int64), np.zeros(0, int)); Ag = A[G] if m else csr_matrix((0, ng)); cat = lambda a, z: np.concatenate([a, z]) if m else np.array(a)
        W = {b: cat(w, Ag @ np.asarray(w, float)[s.at]) for b, w in p.W.items()}; keys = {b: cat(d, Ag @ np.asarray(d, float)[s.at]) for b, d in p.keys.items()}; quads = None
        if p.quads is not None or any(len(f) == 4 for f in rows):
            from .modeling.mesh import pack_faces
            faces = [s.corner[h] for h, _ in keep]
            faces.extend(t for i, t in enumerate(p.T) if i not in seen)
            faces.extend(rows)
            quads = pack_faces(faces)
        fresh = np.unique(np.where(s.own[G] >= 0, -1, G), return_inverse=True)[1].ravel() if m else G; gid = np.where(s.own[G] >= 0, s.weld[s.at[s.own[G]]], s.weld.max() + fresh + (0 if m and (s.own[G] >= 0).any() else 1)) if m else G; dt = lambda k, z: np.asarray(z).astype(np.asarray(getattr(p, k)).dtype)
        r = replace(p, V=cat(V0, np.array(NV)) if m else V0, T=np.concatenate([p.T[hold], T]), mat=np.concatenate([p.mat[hold], np.array(mt, int)[k]]) if len(T) else p.mat[hold], mats=list(s.mats), W=W, keys=keys, weld=None if p.weld is None and not m and not moved else np.r_[s.weld, gid], quads=quads, N=None if not need else cat(base, np.array(NN)), **{k: dt(k, cat(getattr(p, k), np.array(NW[k]))) for k in flat}); [setattr(r, k, v) for k, v in vars(p).items() if k not in vars(r) and k != "faces"]
        for k, v in vars(p).items():      # 点ごとの追加の情報（髪の房の番号など）は、いちばん強く受け継ぐ点の値
            if m and k not in p.__dataclass_fields__ and k != "faces" and isinstance(v, np.ndarray) and v.ndim and len(v) == n0: setattr(r, k, np.concatenate([v, v[s.at[np.array([row(a)[0][row(a)[1].argmax()] for a in NG])]]]))
        if hasattr(p, "faces"): r.faces = quads
        s.new = np.arange(n0, n0 + m); return r


def flip(q):
    """操作の左右を入れ替える"""
    if isinstance(q, dict):
        o = {}
        for k, v in q.items():
            if k in ("at", "vec", "near", "normal", "along", "axis", "a", "b") and isinstance(v, (list, tuple)) and len(v) == 3 and not isinstance(v[0], (list, tuple, dict)): o[k] = [v[0], -v[1], v[2]]
            elif k == "box": o[k] = [[x, -y, z] for x, y, z in v]
            elif k in ("sel", "not", "all"): o[k] = flip(v)
            elif k == "turn" and q.get("axis", "z") != "y": o[k] = -v
            else: o[k] = v
        return o
    return [flip(x) for x in q] if isinstance(q, list) and q and isinstance(q[0], dict) else q


def edit(part, steps, mirror=False, materials=None, where="", tell=None):
    """部品1つに手順を当てる → 新しい部品。元の部品は変えない。tell に一覧を渡すと、残っている乱れの場所を書き足す"""
    s = Carry(part)
    for n, m in (materials or {}).items():
        if "graph" in m: raise ValueError(f"{where}材質 {n}: graph は、models/*.json の部品だけで使えます（faces.json では使えません）")
        s.fresh[n] = len(s.mats); s.mats.append(poly.material(n, m))
    for side in (0, 1)[:2 if mirror else 1]:
        s.last = None
        if side: s.half = (s.own < 0) | s.half | s.made
        for i, st in enumerate(steps):
            at = f"{where}{i + 1}番目"
            if not (isinstance(st, str) or isinstance(st, (list, tuple)) and st and isinstance(st[0], str) and (len(st) == 1 or len(st) == 2 and isinstance(st[1], dict))): raise ValueError(f"{at}: [\"操作\", {{項目}}] の形で書いてください: {json.dumps(st, ensure_ascii=False, default=str)[:80]}")
            op, k = (st, {}) if isinstance(st, str) else (st[0], dict(st[1]) if len(st) > 1 else {}); q = k.get("sel")
            try:
                if mirror and op in WHOLE: raise ValueError("部品全体に掛かる操作です。mirror を付けると2回掛かるので、別の項目に分けて mirror を外してください")
                if mirror and q is not None and not isinstance(q, (str, dict)): raise ValueError("面の番号は、反対側では別の面になります。場所（near・box・normal）か名前で選んでください")
                if op == "add" and side: o = poly.run(k.pop("steps"), "add"); o.V = o.V * [1, -1, 1]; o.F = [f[::-1] for f in o.F]; k = dict(k, o=o)
                s.do(op, **(flip(k) if side else k))
                if mirror and not side and op in ("move", "smooth", "round", "flip") and s.last: s.half[np.unique([a for j in s.last for a in s.F[j]])] = True
            except (ValueError, TypeError, KeyError) as e: raise ValueError(f"{at}（{op}）{'・反対側' if side else ''}: {e}") from e
    if tell is not None: tell += [f"{where.rstrip(' の') or part.name}: {x}" for x in dict.fromkeys(s.told)]
    return s.close()


def instructions(folder):
    """前段 edits と、models/*.json の部品を組んでから行う model_edits。"""
    f = Path(folder) / "faces.json"
    if not f.is_file():
        return [], []
    q = json.loads(f.read_text("utf8"))
    if not isinstance(q, dict) or not q:
        raise ValueError("faces.json: edits または model_edits が必要です")
    bad = set(q) - {"edits", "model_edits"}
    if bad:
        raise ValueError(f"faces.json: 知らない項目です: {'、'.join(sorted(bad))}")
    for group, entries in q.items():
        if not isinstance(entries, list):
            raise ValueError(f"faces.json {group}: 配列が必要です")
        for i, e in enumerate(entries, 1):
            at = f"faces.json {group} {i}つ目"
            if (not isinstance(e, dict) or not isinstance(e.get("part"), str)
                    or not e["part"] or not isinstance(e.get("steps"), list)):
                raise ValueError(f"{at}: part と steps が必要です")
            bad = set(e) - {"part", "steps", "mirror", "materials"}
            if bad:
                raise ValueError(f"{at}: 知らない項目です: {'、'.join(sorted(bad))}")
    return q.get("edits", []), q.get("model_edits", [])


def apply_steps(parts, entries, group, partial=False, tell=None):
    """部品の辞書に手順を当てる。1つでも誤りがあれば、どの部品も変えずに止まる。tell は edit と同じ"""
    done, made = [], {}
    for i, e in enumerate(entries, 1):
        name = e["part"]
        at = f"faces.json {group} {i}つ目"
        if name not in parts:
            if partial:
                continue
            from difflib import get_close_matches
            like = get_close_matches(name, parts, 3, .5)
            raise ValueError(f"{at}: 部品 {name!r} がありません{'。もしかして ' + '・'.join(like) if like else ''}（{'、'.join(parts)}）")
        made[name] = edit(made.get(name, parts[name]), e["steps"], e.get("mirror", False),
                          e.get("materials"), f"{at} {name} の ", tell)
        done.append(name)
    for name in made:
        parts[name] = made[name]
    return done


def apply(b, folder, partial=False):
    """人物への操作だけを先に適用。追加部品用の手順を同じ読込から引き継ぐ。"""
    entries, b.model_edits = instructions(folder)
    if entries and hasattr(b, "face") and any(e["part"] == b.face.name for e in entries):
        restore_polygons(b)
    before, skin = dict(b.parts), hidden_skin(b) if entries else None
    done = apply_steps(b.parts, entries, "edits", partial, getattr(b, "notes", None))
    if skin is not None:
        uncover(b, before, skin)
    return done


def hidden_skin(b):
    """服に隠れるので、組み立てのときに外した肌の面 → (三角, 材質, 面ごとの三角の組, 四角の一覧)。外した面が無ければ None"""
    if not hasattr(b, "bare"): return None
    f = b.face; T, mat = b.bare; g = f.weld if f.weld is not None else weld(f.V, 1e-7); key = lambda t: [tuple(x) for x in np.sort(g[t], 1).tolist()]; shown = set(key(f.T)); gone = np.array([k not in shown for k in key(T)], bool)
    from .make.outfit import hips
    if hips(b)[0] in b.parts: z = f.V[T][:, :, 2].mean(1); gone &= ~((z > .90) & (z < 1.075))      # 素体を作ったときの腰の切れ端。肌ではない
    if not gone.any(): return None
    q = getattr(b, "bare_quads", None)
    if q is not None and f.quads is not None and (x := tris(q))[0].shape == T.shape and np.array_equal(x[0], T): own, quads = x[1], np.asarray(q)
    else: own, quads = np.arange(len(T)), None
    return np.flatnonzero(gone), own, quads


def cut_rim(V0, T0, V, T, far=.004):
    """布を切ってできた縁の点。元の布のうち今は無い所（いまの面から far m より離れた所）に、いちばん近い点。切っていなければ空"""
    from scipy.spatial import cKDTree
    from .core.geom import Tree
    V0, V = np.asarray(V0, float), np.asarray(V, float)
    if not len(T0) or not len(T): return np.zeros((0, 3))
    X = np.concatenate([V0[np.unique(T0)], V0[T0].mean(1)]); X = X[np.linalg.norm(Tree(V, T).near(X)[0] - X, axis=1) > far]; use = np.unique(T); return V[use[np.unique(cKDTree(V[use]).query(X)[1])]] if len(X) else np.zeros((0, 3))


def uncover(b, before, skin, margin=.03, views=64, least=3):
    """服を切って見えるようになった肌を戻す。面の中ほどから外へ views 本の光線を出し、切る前は服に当たり、今はどこにも当たらない向きが least 本以上あれば「見えるようになった」とみなす（1〜2本は、布と布のすき間を抜けただけの光線）。
    もともと服より外へ出ていた肌（締めた胴着の下など）は光線では分からないので、すぐ近くにあった服が無くなったかどうかで見る。服の縁の内側は margin m だけ余分に残す。点は組み立てのときから残っているので、重み・表情・UV はそのまま使える"""
    from scipy.spatial import cKDTree
    from .core.geom import Tree
    f = b.face; gone, own, quads = skin; T, mat = b.bare; new = [n for n, p in b.parts.items() if p is not before.get(n) and n != f.name]
    if not new: return 0
    skip = {f.name, *getattr(b, "helpers", ())}; join = lambda P: Tree(np.concatenate([f.V] + [p.V for p in P]), np.concatenate([T] + [p.T + k for p, k in zip(P, np.cumsum([len(f.V)] + [len(p.V) for p in P[:-1]]))]))
    now, old = (join([p for n, p in q.items() if n not in skip]) for q in (b.parts, before)); g = f.weld if f.weld is not None else weld(f.V, 1e-7); V = f.V
    u, at = np.unique(own[gone], return_inverse=True); at = at.ravel(); n = np.maximum(np.bincount(at), 1)[:, None]; x = np.cross(V[T[gone, 1]] - V[T[gone, 0]], V[T[gone, 2]] - V[T[gone, 0]]); C = np.stack([np.bincount(at, V[T[gone]].mean(1)[:, k]) for k in range(3)], 1) / n; N = unit(np.stack([np.bincount(at, x[:, k]) for k in range(3)], 1))
    i = np.arange(views) + .5; z = 1 - .95 * i / views; r = np.sqrt(1 - z * z); a = i * np.pi * (3 - 5 ** .5); e = unit(np.cross(N, np.where(np.abs(N[:, 2:]) < .9, [[0, 0, 1.]], [[1., 0, 0]]))); w = np.cross(N, e)
    D = N[:, None] * z[None, :, None] + e[:, None] * (r * np.cos(a))[None, :, None] + w[:, None] * (r * np.sin(a))[None, :, None]; O = np.broadcast_to((C + N * 1e-4)[:, None], D.shape); far = 3.
    free = ~np.isfinite(now.ray(O, D, far)[0]); hit = np.zeros(len(C), int); k = np.flatnonzero(free.any(1))
    if len(k): hit[k] = (np.isfinite(old.ray(O[k], D[k], far)[0]) & free[k]).sum(1)
    see = hit >= least
    P = [p for n, p in before.items() if n not in skip]; Q = [b.parts[n] for n in b.parts if n not in skip]; cloth = [Tree(np.concatenate([p.V for p in L]), np.concatenate([p.T + k for p, k in zip(L, np.cumsum([0] + [len(p.V) for p in L[:-1]]))])) for L in (P, Q)]; had, has = (np.isfinite(t.ray(C, N, .04)[0]) | np.isfinite(t.ray(C, -N + 0., .04)[0]) for t in cloth); see |= had & ~has & (free.sum(1) >= least)
    if not see.any(): return 0
    while True:      # 続きの面は、1本でも抜ければ見える（袖の口から奥をのぞいた所など）
        k = np.flatnonzero(~see & (hit > 0)); k = k[cKDTree(C[see]).query(C[k])[0] < 2 * margin] if len(k) else k
        if not len(k): break
        see[k] = True
    rest = np.flatnonzero(~see); rest = rest[cKDTree(C[see]).query(C[rest])[0] < margin]
    if len(rest): over = now.ray(C[rest] + N[rest] * 1e-4, N[rest] + 0., .05)[0]; see[rest[np.isfinite(over)]] = True
    lit = np.ones(own.max() + 1, bool); lit[u] = see; E = np.sort(np.concatenate([g[T[:, [k, (k + 1) % 3]]] for k in range(3)]), 1); o = np.lexsort((E[:, 1], E[:, 0])); j = np.flatnonzero((E[o[1:]] == E[o[:-1]]).all(1)); a, c = np.tile(own, 3)[o[j]], np.tile(own, 3)[o[j + 1]]; a, c = np.r_[a, c][(k := np.r_[a != c, a != c])], np.r_[c, a][k]
    mine = np.zeros(len(lit), bool); mine[u[see]] = True
    while True:      # 戻した面に囲まれて1枚だけ残った穴を埋める
        k = np.zeros(len(lit), bool); k[u] = True; m = np.bincount(a, lit[c], len(lit)); k &= ~lit & (m >= .7 * np.maximum(np.bincount(a, minlength=len(lit)), 1)) & (np.bincount(a, mine[c], len(lit)) > 0)
        if not k.any(): break
        lit |= k; mine |= k
    see = mine[u]; back = np.zeros(len(T), bool); back[gone[see[at]]] = True; G0 = normals(V, f.T, g); q = f.quads
    if quads is not None:
        from .make.wear_parts import keep_quads
        q = np.concatenate([np.asarray(q), keep_quads(quads, back)]) if np.ndim(q) == 2 else [*q, *([int(a) for a in x if a >= 0] for x in keep_quads(quads, back))]
    f.T, f.mat, f.quads = np.concatenate([f.T, T[back].astype(f.T.dtype)]), np.concatenate([f.mat, mat[back].astype(f.mat.dtype)]), q
    if hasattr(f, "faces"): f.faces = q
    if f.N is not None:      # 面が増えた所の陰影の向き。使われていなかった点は向きを持っていない
        G1 = normals(V, np.concatenate([f.T, T[gone[~see[at]]]]), g); m = np.zeros(g.max() + 1, bool); m[g[T[back]]] = True; m = m[g]; blank = m & (np.abs(G0).max(1) < 1e-9); f.N = f.N.copy(); turn = m & ~blank; f.N[blank] = G1[blank]; f.N[turn] = follow_normals(unit(f.N[turn]), G0[turn], G1[turn])
    if hasattr(b, "notes"): b.notes.append(f"服を切って見えるようになった肌を戻しました（{int(back.sum())}三角）")
    return int(back.sum())


def restore_polygons(b):
    """別保存の素体の元面は、頂点と三角の対応を確認できる場合だけ編集に使う。"""
    if b.face.quads is None:
        from .quality.source import quads
        face = b.face
        source = quads(b, {face.name: face}).get(face.name)
        if source is not None:
            face.quads = source
            if hasattr(face, "faces"):
                face.faces = source


def main():
    """作品の部品のうち、3枚以上の面が集まる辺がある所を並べる： python -m halo.carry projects/<作品> [部品名 …]"""
    import sys
    from . import spec
    from .stage import Stage
    sys.stdout.reconfigure(encoding="utf8"); d = Path(sys.argv[1]); b = Stage(spec.normalize(json.loads((d / "project.json").read_text("utf8"))), d, world=False, plan_only=True, detail="元").base; out = {}
    for n in sys.argv[2:] or b.parts:
        if n not in b.parts: raise SystemExit(f"部品 {n!r} がありません（{'、'.join(b.parts)}）")
        s = Carry(b.parts[n]); L = s.tangles()
        if L: out[n] = dict(辺=sum(q["辺"] for q in L), 場所=L[:20])
    print(json.dumps(dict(parts=out, notes=b.notes), ensure_ascii=False, indent=1))


if __name__ == "__main__": main()
