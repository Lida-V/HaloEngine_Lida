# Copyright (c) 2026 Lida
"""面の流れ（トポロジー）の参考図。標準素体の実際の網目と、面の操作（halo/poly.py）で作れる型を描く。

    python -m halo flow                              参考図を docs/参考/トポロジー/ に作り直す（顔・胴・関節と手・型）
    python -m halo flow projects/<名前> --part Gown   作った部品の流れを、同じ描き方で見る（部品名の先頭。書かなければ全部）
点の色：青＝辺が3本、橙＝5本、赤＝6本以上。4本の点には印を付けない。線の色は、目・口・関節を囲む輪。"""
from pathlib import Path
import numpy as np
from .core.geom import ROOT, unit
OUT = ROOT / "docs/参考/トポロジー"
RED, BLUE, GREEN, GOLD, PURPLE, INK = (220, 50, 70), (45, 110, 225), (30, 155, 90), (225, 145, 20), (140, 70, 200), (110, 116, 128)


def valence(F, n):
    """点に集まる辺の数と、開いた縁の点"""
    E = np.concatenate([np.stack([f, np.roll(f, -1)], 1) for f in F]); u, c = np.unique(np.sort(E, 1), axis=0, return_counts=True); return np.bincount(u.ravel(), minlength=n), np.isin(np.arange(n), u[c == 1])


def wire(V, F, yaw=0., pitch=0., size=(560, 560), at=None, span=None, tint=None, loops=(), poles=True, line=1.2, only=None):
    """網目を正投影で描く。正面 +X・上 +Z、yaw を増やすと本人の左側から見る。tint 面ごとの色、loops [(点の並び, 色, 閉じるか)]"""
    import cv2
    V = np.asarray(V, float); F = [np.asarray(f, int)[np.asarray(f, int) >= 0] for f in F]; a, p = np.radians([yaw, pitch]); n = np.array([np.cos(a) * np.cos(p), np.sin(a) * np.cos(p), np.sin(p)]); r = np.array([-np.sin(a), np.cos(a), 0]); u = np.cross(n, r); W, H = size; S = 2; U = V if only is None else V[np.unique(np.concatenate([F[i] for i in only]))]; c = (U.max(0) + U.min(0)) / 2 if at is None else np.asarray(at, float); X = V - c; q = np.stack([X @ r, X @ u, X @ n], 1); span = span or 1.12 * max(np.ptp((U - c) @ u), np.ptp((U - c) @ r) * H / W); k = H * S / span; P = np.stack([W * S / 2 + q[:, 0] * k, H * S / 2 - q[:, 1] * k], 1); im = np.full((H * S, W * S, 3), 250, np.uint8); N = np.array([unit(sum(np.cross(V[f[j]] - V[f[0]], V[f[j + 1]] - V[f[0]]) for j in range(1, len(f) - 1)) + 1e-30) for f in F]); face = N @ n; z = np.array([q[f, 2].mean() for f in F]); val, rim = valence(F, len(V)); L = unit(n + .45 * u - .25 * r); own = {}
    for m, (ids, col, shut) in enumerate(loops): [own.setdefault((min(x, y), max(x, y)), col) for x, y in zip(ids, list(ids[1:]) + ([ids[0]] if shut else []))]
    I = lambda x: np.round(x * 8).astype(np.int32); w = int(round(line * S))
    for i in np.argsort(z):
        if face[i] <= 0 or only is not None and i not in only: continue
        f = F[i]; t = np.array(tint[i] if tint is not None else (236, 238, 243), float) * (.80 + .20 * max(N[i] @ L, 0)); cv2.fillPoly(im, [I(P[f])], t.tolist(), cv2.LINE_AA, 3)
        for x, y in zip(f, np.roll(f, -1)):
            col = own.get((min(x, y), max(x, y))); cv2.line(im, I(P[x]).tolist(), I(P[y]).tolist(), col or INK, w * 3 if col else w, cv2.LINE_AA, 3)
        if poles: [cv2.circle(im, I(P[x]).tolist(), int(3.4 * S * 8), BLUE if val[x] == 3 else GOLD if val[x] == 5 else RED, -1, cv2.LINE_AA, 3) for x in f if val[x] != 4 and not rim[x]]
    return cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)


def text(im, L):
    """[(x, y, 大きさ, 文字, 色)] を書く"""
    from PIL import Image, ImageDraw, ImageFont
    from .core import fonts
    p = Image.fromarray(im); d = ImageDraw.Draw(p); f = fonts.find(True, "YuGothB.ttc"); [d.multiline_text((x, y), t, font=ImageFont.truetype(f, s), fill=c, spacing=6) for x, y, s, t, c in L]; return np.array(p)


def board(title, cells, cols, note=()):
    """見出しと説明つきで並べる。cells [(絵, 見出し, 説明)]"""
    h, w = cells[0][0].shape[:2]; G, T, B = 16, 74, 96; rows = -(-len(cells) // cols); W = cols * (w + G) + G; im = np.full((T + rows * (h + B + G) + 34 * len(note) + 12, W, 3), 255, np.uint8); L = [(G, 16, 32, title, (30, 34, 44))]
    for k, (a, t, s) in enumerate(cells): x, y = G + k % cols * (w + G), T + k // cols * (h + B + G); im[y:y + h, x:x + w] = a; L += [(x + 4, y + h + 6, 21, t, (30, 34, 44)), (x + 4, y + h + 36, 16, s, (90, 96, 108))]
    y = T + rows * (h + B + G); L += [(G, y + 34 * k, 18, t, c) for k, (t, c) in enumerate(note)]; return text(im, L)


POLE = [("点の印：青＝辺が3本　橙＝5本　赤＝6本以上（目・口の縁、関節の真ん中、よく光る面に置かない）", (60, 66, 78))]


def rings(F, start, k, n):
    """縁 start から k 段までの、縁を囲む辺 [段ごとの (点, 点) の並び]"""
    Q = np.asarray(F); e = np.concatenate([Q[:, [i, (i + 1) % 4]] for i in range(4)]); d = np.full(n, 99); d[start] = 0
    for i in range(1, k + 1): x = e[(d[e[:, 0]] == i - 1) & (d[e[:, 1]] > i)][:, 1]; y = e[(d[e[:, 1]] == i - 1) & (d[e[:, 0]] > i)][:, 0]; d[x] = i; d[y] = i
    u = np.unique(np.sort(e, 1), axis=0); return [u[(d[u] == i).all(1)] for i in range(k + 1)]


def faces():
    """顔：目・口を囲む輪と、区画の流れ"""
    from . import body, face
    from .core.geom import tris
    from .face import quad
    b = body.build("standard", fixes=False); h = face.head(b.V, tris(b.F)[0], b.face_marks, density="mid"); V, F = h.V, h.F; n = len(V); L = []
    for s in "LR": e = np.concatenate([np.ravel(x) for x in (h.eye[s].values() if isinstance(h.eye[s], dict) else [h.eye[s]])]).astype(int); L += [([int(a), int(c)], BLUE if i else PURPLE, False) for i, r in enumerate(rings(F, e, 4, n)) for a, c in r]
    m = np.concatenate([np.ravel(x) for x in (h.mouth.values() if isinstance(h.mouth, dict) else [h.mouth])]).astype(int); L += [([int(a), int(c)], RED if i else PURPLE, False) for i, r in enumerate(rings(F, m, 5, n)) for a, c in r]; L += [([int(a) for a in h.ring], GREEN, True)]
    pal = np.array([(244, 214, 214), (214, 226, 246), (216, 238, 220), (247, 234, 205), (232, 220, 244), (212, 238, 240), (246, 222, 236), (228, 232, 214)]); T = pal[h.patch % len(pal)]; c = np.array([.0, 0, (V[:, 2].max() + V[h.ring, 2].min()) / 2]); sp = 1.1 * (V[:, 2].max() - V[h.ring, 2].min()); eye = np.asarray(b.face_marks["eye_L"], float); mo = np.asarray(b.face_marks["mouth"], float); w = lambda **k: wire(V, F, tint=T, loops=L, **k)
    return board("顔の面の流れ（標準素体の実物）", [(w(at=c, span=sp), "正面", "色は区画。目と口を輪で囲み、\n区画の間は四角の格子でつなぐ"), (w(yaw=45, at=c, span=sp), "斜め45度", "輪はほおとこめかみへ広がる。\n5本の点は動きの小さい所へ逃がす"), (w(yaw=90, at=c, span=sp), "真横", "あごの線に沿う列と、\n首を回る輪（緑）"),
        (w(at=eye, span=.085), "目", "まぶたの縁（紫）から輪を4段以上。\nまばたきで縁がつぶれない"), (w(at=mo, span=.085), "口", "唇の縁（紫）から輪を5段。\n口角の先まで同じ輪が続く"), (w(yaw=180, at=c, span=sp), "後ろ", "後頭部は粗い格子でよい。\n動かないので輪はいらない")], 3, POLE)


def limbs():
    """体：関節の輪と、曲げたとき"""
    from . import body
    from .body.rig import rot
    b = body.build("standard"); mk = b.marks if isinstance(b.marks, dict) else {}; V, F, g = b.V, b.F, np.asarray(b.group); n = len(V); D0 = {}
    def loop3(k): e = np.asarray(mk[k], int); return [([int(a), int(c)], RED if i == 0 else BLUE, False) for i, r in enumerate(rings(F, e, 2, n)) for a, c in r]
    L = sum((loop3(k) for k in mk if k.startswith(("ring_elbow", "ring_knee", "ring_shoulder", "ring_thigh", "ring_wrist"))), []); J = lambda k: b.rig.H[b.rig.i[k]]
    G = {"Forearm.L": rot([0, 0, -1], 100)[None], "LowerLeg.L": rot([0, 1, 0], 100)[None]}; D, P = b.rig.fk(G, np.zeros((1, 3))); X = b.pose(D, P); near = lambda A, c, r: np.flatnonzero(np.linalg.norm(A[F].mean(1) - c, axis=1) < r); e, k, s, h = J("Forearm.L"), J("LowerLeg.L"), J("UpperArm.L"), J("Hand.L"); w = lambda A, c, sp, **q: wire(A, F, at=c, span=sp, loops=L, only=set(near(A, c, sp * 1.3).tolist()), **q)
    return board("関節と手の面の流れ（標準素体の実物）", [(w(V, s, .34), "肩", "首から腕へ流れる面と、\n腕の付け根を回る輪"), (w(V, e, .22, pitch=60), "ひじ（伸ばす）", "赤が曲がる中心の輪。\n両側に青の支えの輪"), (w(X, e, .26, pitch=80), "ひじ（100度）", "外側の間隔が開き、内側が詰まる。\n輪が3本あると太さが残る"),
        (w(V, h + [0, .08, 0], .24, pitch=88), "手の甲", "指は8本の列。指の股の5本の点は、\n曲がらない所へ置く"), (w(V, k, .30, yaw=20), "ひざ（伸ばす）", "ひざ頭の上下に支えの輪"), (w(X, k, .36, yaw=90), "ひざ（100度）", "真横から見て、角が出ずに丸く曲がる")], 3, POLE + [("輪の色：赤＝曲がる中心　青＝支え", (60, 66, 78))])


def trunk():
    """胴：胸・お尻を囲む輪、付け根の輪、肋骨と骨盤に沿う段。格子だけの網目と、曲げたときを比べる"""
    from . import body
    from .body import fix, topo
    B = {k: body.build("standard", flow=k) for k in (2, 1)}; h = B[2].d.height; c = np.array([0, 0, .62 * h]); cells = []
    def marks(b):
        N = b.net; L = [(N.loop([topo.leg(0, m) for m in range(12)]), RED, True)]
        for R, C in topo.BLOCKS[N.kind].values():
            for k in (0, 1): e = [(0, a) for a in range(3)] + [(a, 3) for a in range(3)] + [(3, a) for a in (3, 2, 1)] + [(a, 0) for a in (3, 2, 1)]; L.append((N.loop([topo.inset(R, C, k, *ij) for ij in e]), BLUE, True))
        if N.kind == 2: L += [(N.loop([("T", r, j) for j in range(11)], closed=False), GREEN, False) for r in (7, 4)]
        both = []
        for ids, col, shut in L:
            ids = np.asarray(ids); both += [(ids.tolist(), col, shut), (N.mirror[ids].tolist(), col, shut)]
        return both
    def view(b, V, yaw, at=c, sp=.50 * h, box=(.36, .90)): C = V[b.F].mean(1); rest = b.V[b.F].mean(1); only = set(np.flatnonzero((rest[:, 2] > box[0] * h) & (rest[:, 2] < box[1] * h) & (np.abs(rest[:, 1]) < .17 * h)).tolist()); return wire(V, b.F, yaw=yaw, at=at, span=sp, loops=marks(b), only=only, line=1.)
    def bent(b): q = next(x for x in fix.poses().values() if x["group"] == "hip_fwd" and x["deg"] == 90); D, P = b.rig.fk(fix.pose_G(b.rig, q), np.zeros((1, 3))); return b.pose(D, P)
    n, o = B[2], B[1]; hip = np.array([-.01, .03 * h, .53 * h])
    return board("胴の面の流れ（標準素体の実物、body.json の flow: 2）", [(view(n, n.V, 25), "斜め前", "胸は丸みを囲む輪（青）。お腹の段は、\n肋骨の下の縁と骨盤の縁（緑）に沿う"), (view(n, n.V, 90), "真横", "脚の付け根の輪（赤）は、曲げの線に沿って\n前が高く、後ろはお尻の付け根へ下がる"), (view(n, n.V, 180), "後ろ", "お尻は丸みを囲む輪。5本の点は仙骨の横と\n大転子の後ろ、背中のまん中は1本の列"),
        (view(o, bent(o), 135, hip, .34 * h, (.30, .80)), "× 輪と列の格子だけで、脚を90度上げる", "付け根に足りる輪が無く、\n面が大きく折れて角が立つ"), (view(n, bent(n), 135, hip, .34 * h, (.30, .80)), "○ 流れに沿わせて、脚を90度上げる", "付け根の輪が開いて、\nお尻からももまで丸くつながる"), (view(n, bent(n), 62, hip, .34 * h, (.30, .80)), "○ 斜め前から", "前の付け根は、輪が詰まって\n折れ目を受ける")], 3, POLE + [("輪の色：赤＝脚の付け根　青＝丸みを囲む輪　緑＝肋骨の下の縁・骨盤の上の縁", (60, 66, 78))])


def chest():
    """胸：輪が格子の位置に残ったままと、丸みの中心から円く置き直した後を比べる。流れ 2 の素体（assets/base）が無ければ作らない"""
    import json
    from .body import form, rings, topo
    from .core.base import Base
    name = next((q.parent.name for q in sorted(Path("assets/base").glob("*/base.json")) if (json.loads(q.read_text("utf8")).get("dims") or {}).get("flow") == 2), None)
    if name is None: return None
    dome = {"at": [6.9, 115.7], "front": 14.4, "up": 6.9, "down": 7.2, "in": 6.1, "side": 5.9, "full": [.75, .95], "wide": 2.}; per = [(0, a) for a in range(3)] + [(a, 3) for a in range(3)] + [(3, a) for a in (3, 2, 1)] + [(a, 0) for a in (3, 2, 1)]; V = []
    for on in (False, True): b = Base(name); form.bust(b, dict(dome, rings=on), "."); sh, at = rings.match(b); V.append(b.face.V[at].astype(float))
    N = sh.N; C = V[1][N.F].mean(1); z = dome["at"][1] / 100; only = set(np.flatnonzero((np.abs(C[:, 2] - z) < .15) & (np.abs(C[:, 1]) < .17)).tolist()); L = [(N.loop([topo.inset(*topo.BLOCKS[2]["胸"], j, *e) for e in per]), c) for j, c in enumerate((BLUE, BLUE, BLUE))]; L = [(q, c, True) for i, c in L for q in (np.asarray(i).tolist(), N.mirror[np.asarray(i)].tolist())]
    view = lambda P, yaw: wire(P, N.F, yaw=yaw, at=(.03, 0, z), span=.30, loops=L, only=only, line=1.)
    return board("胸を囲む輪（細かくする前の網目）", [(view(V[0], 0), "× 輪が格子の位置に残っている", "形だけをふくらませると、輪が四角くゆがむ。\n細かくしたとき、丸みの途中に角が出る"), (view(V[0], 45), "× 斜めから", "外側の輪が、ふくらみの縁より内に入る"), (view(V[1], 0), "○ 丸みの中心から、円く置く", "いちばん出た所のまわりに同心の輪。\n上の外の角だけ、腕の付け根へ伸ばす"), (view(V[1], 45), "○ 斜めから", "縁の輪が、ふくらみの付け根に重なる。\nform.json の bust に \"rings\": true")], 4, POLE)


def patterns():
    """よく使う型。どれも halo/poly.py の操作で作れる"""
    from .poly import Poly
    flat = lambda q, **k: wire(q.V[:, [2, 0, 1]] * [1, 1, 1], q.F, size=(420, 420), **k); C = []
    a = Poly.grid((1, 1), (6, 6)); hole = {"box": [[-.2, -.2, -1], [.2, .2, 1]]}; a.inset(hole, .055, name="穴"); a.inset("穴", .04); a.delete("穴"); a.V[:] = a.V; C.append((flat(a), "穴を輪で囲む", "inset を2回してから delete。\n目・口・ボタン穴・窓の基本形"))
    k = 24; R = Poly.sheet([[[r * np.cos(t), r * np.sin(t), 0] for t in np.linspace(0, 2 * np.pi, k, endpoint=False)] for r in (.5, .42)], True); R.reduce([.42, 0, 0], scale=.62); R.extend(R.V[np.linalg.norm(R.V, axis=1).argmin()].tolist(), scale=.6); C.append((flat(R), "列を3分の1に減らす", "reduce。四角面のまま粗い所へつなぐ。\n細かい顔から粗い頭へ、など"))
    q = Poly.grid((.5, 1), (3, 6), (-.25, 0, 0)); q.add(Poly.grid((.5, .5), (3, 3), (.25, -.25, 0))); q.merge(1e-6); C.append((flat(q), "角を曲がる流れ", "L字は格子のまま曲げる。\n三角面で角を埋めない"))
    def limb(z, deg, wide):
        t = np.linspace(0, 2 * np.pi, 12, endpoint=False); s = Poly.sheet([[[.13 * np.cos(x), .13 * np.sin(x), y] for x in t] for y in z], True); w = np.clip((s.V[:, 2] + wide) / (2 * wide), 0, 1); w = w * w * (3 - 2 * w); a_ = np.radians(deg); X = s.V.copy(); Y = X.copy(); Y[:, 0], Y[:, 2] = X[:, 0] * np.cos(a_) + X[:, 2] * np.sin(a_), -X[:, 0] * np.sin(a_) + X[:, 2] * np.cos(a_); s.V = X * (1 - w[:, None]) + Y * w[:, None]; return s
    side = lambda s: wire(s.V, s.F, yaw=90, size=(420, 420), at=(.16, 0, -.10), span=1.12); C.append((side(limb([-.5, 0, .5], 95, .02)), "× 関節の輪が1本", "曲げると内側がつぶれ、\n太さが無くなる")); C.append((side(limb([-.5, -.32, -.16, -.055, 0, .055, .16, .32, .5], 95, .11)), "○ 中心と支えの輪", "loop_cut で中心と両側に足す。\n曲げても太さが残る"))
    F_ = Poly.box((1, 1, 1)); F_.extrude("前", .5, scale=.6, steps=2); F_.subdiv(1); C.append((wire(F_.V, F_.F, yaw=32, pitch=24, span=1.75, size=(420, 420)), "押し出してからなめらかに", "extrude → subdiv。\n付け根に支えが無いと、角が丸く溶ける"))
    B = Poly.box((1, 1, 1)); B.extrude("前", .5, scale=.6, steps=2); B.bevel(.035, 25); B.subdiv(1); C.append((wire(B.V, B.F, yaw=32, pitch=24, span=2.0, size=(420, 420)), "角を残してなめらかに", "bevel → subdiv。\n金具・箱・建物の角に使う"))
    S = Poly.sheet([[[ (r := .30 + .12 * z_ + .045 * z_ * np.cos(8 * t_)) * np.cos(t_), r * np.sin(t_), -.6 * z_] for t_ in np.linspace(0, 2 * np.pi, 48, endpoint=False)] for z_ in np.linspace(0, 1, 9)], True); C.append((wire(S.V, S.F, yaw=20, pitch=14, span=1.1, size=(420, 420)), "布は落ちる向きに列を流す", "縦の列をひだの山と谷に置く。\n横の列は裾と平行にする"))
    return board("面の流れの型（どれもエンジンの操作で作れる）", C, 4, POLE)


def standard(out=OUT):
    from concurrent.futures import ProcessPoolExecutor
    from PIL import Image
    out = Path(out); out.mkdir(parents=True, exist_ok=True); N = {"顔": faces, "胴": trunk, "胸": chest, "関節と手": limbs, "型": patterns}
    with ProcessPoolExecutor(5) as ex: R = {n: ex.submit(f) for n, f in N.items()}; R = {n: r.result() for n, r in R.items()}
    R = {n: a for n, a in R.items() if a is not None}
    for n, a in R.items(): Image.fromarray(a).save(out / f"{n}.png")
    return [str(out / f"{n}.png") for n in R]


def polys(p):
    """部品の元の面（四角面を持っていれば四角、無ければ三角）を、同じ場所の点をまとめて返す → V, F"""
    from .core.geom import weld
    from .modeling import pair_triangles
    g = p.weld if p.weld is not None else weld(p.V, 1e-6); k = np.unique(g, return_index=True)[1]; r = np.unique(g, return_inverse=True)[1].ravel(); F = pair_triangles(p.T)[0] if p.quads is None or np.shape(p.quads)[-1] != 4 else p.quads; F = [r[np.asarray(f, int)[np.asarray(f, int) >= 0]] for f in F]; return p.V[k], [f for f in F if len(set(f.tolist())) > 2]


def order(V, F, reach=.022, least=24):
    """点ごとに、まわり reach m の網目がどれだけそろっているか → (辺が4本の点の割合, 三角の割合)。点が least 個より少ない所は nan"""
    from scipy.spatial import cKDTree
    val, rim = valence(F, len(V)); k = np.flatnonzero((val > 0) & ~rim); C = np.array([V[f].mean(0) for f in F]); tri = np.array([len(f) == 3 for f in F], float); A, B = np.full(len(V), np.nan), np.full(len(V), np.nan)
    if not len(k): return A, B
    near = cKDTree(V[k]).query(V[k], min(80, len(k)), distance_upper_bound=reach); on = np.isfinite(near[0]); four = np.r_[val[k] == 4, False]; n = on.sum(1); a = (four[np.minimum(near[1], len(k))] * on).sum(1) / np.maximum(n, 1); q = cKDTree(C).query(V[k], min(80, len(C)), distance_upper_bound=reach); on2 = np.isfinite(q[0]); t = (np.r_[tri, 0][np.minimum(q[1], len(C))] * on2).sum(1) / np.maximum(on2.sum(1), 1); good = n >= least; A[k[good]], B[k[good]] = a[good], t[good]; return A, B


def warp(V, F, reach=.022, angle=55., least=12):
    """点ごとに、まわり reach m の四角のうち、角が直角から angle 度より外れてつぶれた物の割合。辺の数がそろっていても、斜めに引き伸ばされた所はここで出る（すねのように筒なりに縦長なだけの四角は数えない）。面が least 枚より少ない所は nan"""
    from scipy.spatial import cKDTree
    q = np.array([f for f in F if len(f) == 4]); out = np.full(len(V), np.nan)
    if not len(q): return out
    e = np.roll(V[q], -1, 1) - V[q]; L = np.linalg.norm(e, axis=2); u = e / np.maximum(L, 1e-12)[..., None]; a = np.degrees(np.arccos(np.clip(-(np.roll(u, 1, 1) * u).sum(2), -1, 1))); bad = np.r_[np.abs(a - 90).max(1) > angle, False]; k = np.unique(q); d, i = cKDTree(V[q].mean(1)).query(V[k], min(80, len(q)), distance_upper_bound=reach); on = np.isfinite(d); n = on.sum(1); out[k] = np.where(n >= least, (bad[i] * on).sum(1) / np.maximum(n, 1), np.nan); return out


def show(parts, out, names=()):
    """部品の面の流れを、4方向で描く → 図と、部品ごとの面の数・四角面の割合・3本と5本の点の数"""
    from PIL import Image
    V, F, n, R = [], [], 0, []
    for k, p in parts.items():
        if names and not k.startswith(tuple(names)): continue
        v, f = polys(p); val, rim = valence(f, len(v)); q = val[~rim]; R.append(dict(部品=k, 面=len(f), 四角面=round(float(np.mean([len(x) == 4 for x in f])), 3), 三本の点=int((q == 3).sum()), 五本の点=int((q == 5).sum()), 六本以上の点=int((q > 5).sum()))); V.append(v); F += [x + n for x in f]; n += len(v)
    if not F: raise ValueError(f"部品がありません: {'・'.join(names)}（あるのは {'・'.join(parts)}）")
    V = np.concatenate(V); Image.fromarray(board("面の流れ", [(wire(V, F, yaw=y, size=(620, 760), line=.8), t, "") for y, t in ((0, "正面"), (45, "斜め"), (90, "真横"), (180, "後ろ"))], 4, POLE)).save(out); return dict(絵=str(out), 部品=R)
