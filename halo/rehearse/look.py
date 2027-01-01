# Copyright (c) 2026 Lida
"""同じ角度・同じコマを、シェーダー付き・グレースケール・ワイヤーフレームで並べる。着たままと、スカートや飾りを外した下ばき姿の両方で見る。

決まり（docs/動きと構造の検証.md）：動きは、全身が切れずに精密に映る状態で見る。体の動きは下ばき姿、服の動きは着たままで、別の検査にする。
着たままの色つきの図だけだと、布の下の崩れ・面のゆがみ・網目のよれが見えない。寄りの図は、全身で見つけた所の補足。"""
from pathlib import Path

import numpy as np

SKINS = ("シェーダー", "グレースケール", "ワイヤー")
# 下ばき姿で外す物。胴着・下ばき・手袋・靴は残す
LAYER = ("腕の花", "腕の銀", "袖", "足首の飾り", "足首の羽", "靴の飾り", "胸元のひも", "影の")
TIGHT, LOOSE = (120, 86, 210), (236, 120, 40)      # 縮んだ面・伸びた面


def layers(s):
    """隠せる組に「飾り」を足し、下ばき姿で隠す組の名前を返す"""
    s.group("飾り", LAYER); return {k for k in ("スカート", "髪", "羽と飾り", "飾り") if k in s.sets}


def edges(p):
    """描く辺か（三角ごとに3本）。四角を割った対角線は描かない"""
    T = np.asarray(p.T); on = np.ones((len(T), 3), bool); q = getattr(p, "quads", None)
    if q is None or not len(q): return on
    n = len(p.V) + 1; L = [np.asarray(f, int)[np.asarray(f, int) >= 0] for f in q] if not isinstance(q, np.ndarray) else None
    if L is None: a = np.asarray(q, int); b = np.where(a >= 0, a, a[:, :1]); nx = np.roll(b, -1, 1); A, B = b.ravel(), nx.ravel()
    else: A = np.concatenate(L); B = np.concatenate([np.roll(f, -1) for f in L])
    g = np.asarray(p.weld) if p.weld is not None and len(p.weld) == len(p.V) else np.arange(len(p.V)); key = lambda a, b: np.minimum(g[a], g[b]).astype(np.int64) * n + np.maximum(g[a], g[b]); real = np.unique(key(A, B)); k = np.stack([key(T[:, i], T[:, (i + 1) % 3]) for i in range(3)], 1); hit = np.isin(k, real); some = hit.any(1); return np.where(some[:, None], hit, True)


def _near(S, T, W, H, c=8):
    """人物が写るかもしれない画素の番号。背景の画素へは光線を飛ばさない（全身の図では、画素の7割が背景）"""
    import cv2
    m = np.zeros((H // c + 2, W // c + 2), np.uint8); lo, hi = S[T].min(1), S[T].max(1); ok = np.isfinite(lo).all(1) & np.isfinite(hi).all(1) & (hi[:, 0] >= 0) & (hi[:, 1] >= 0) & (lo[:, 0] <= W) & (lo[:, 1] <= H); lo, hi = lo[ok], hi[ok]; big = (hi - lo).max(1) > 2 * c; p = np.clip(((lo + hi) / 2 / c).astype(int), 0, [m.shape[1] - 1, m.shape[0] - 1]); m[p[:, 1], p[:, 0]] = 1; m = cv2.dilate(m, np.ones((5, 5), np.uint8))
    for a, b in zip(np.maximum(lo[big] / c - 1, 0).astype(int), (hi[big] / c + 2).astype(int)): m[a[1]:b[1], a[0]:b[0]] = 1
    return np.flatnonzero(np.repeat(np.repeat(m, c, 0), c, 1)[:H, :W])


def mesh(s, size, line=1.0, ss=2):
    """いまの視点と姿勢の網目。奥の線は隠す。休止より大きく伸びた面は橙、縮んだ面は紫で塗る"""
    import cv2
    from ..core.geom import Tree
    from .takes import posed_parts
    off = s.off(); D, P = s.poses[s.pose_name]; W, H = size[0] * ss, size[1] * ss; s.size = size; eye, view, proj = s.matrices(); V, T, E, C, n = [], [], [], [], 0
    memo = s.__dict__.setdefault("_mesh", {}) if s.__dict__.get("_mesh_of") is s.base else s.__dict__.update(_mesh={}, _mesh_of=s.base) or s._mesh; u = float(np.linalg.norm(s.root[:3, 0]))
    for q, X in posed_parts(s.base, D, P, off):
        X = X @ s.root[:3, :3].T + s.root[:3, 3]; t = np.asarray(q.T); a = np.linalg.norm(np.cross(X[t[:, 1]] - X[t[:, 0]], X[t[:, 2]] - X[t[:, 0]]), axis=1); 
        if q.name not in memo: R = np.asarray(q.V, float) * u; memo[q.name] = edges(q), np.linalg.norm(np.cross(R[t[:, 1]] - R[t[:, 0]], R[t[:, 2]] - R[t[:, 0]]), axis=1)
        e, b = memo[q.name]; V.append(X); T.append(t + n); E.append(e); C.append(np.where(b > 1e-9, a / np.maximum(b, 1e-12), 1.)); n += len(X)
    V, T, E, C = np.concatenate(V), np.concatenate(T), np.concatenate(E), np.concatenate(C); M = np.asarray(proj, float) @ np.asarray(view, float); I = np.linalg.inv(M); q = np.c_[V, np.ones(len(V))] @ M.T; S = np.stack([(q[:, 0] / q[:, 3] + 1) / 2 * W, (1 - q[:, 1] / q[:, 3]) / 2 * H], 1); near = _near(S, T, W, H); x, y = near % W, near // W; x, y = (x + .5) / W * 2 - 1, 1 - (y + .5) / H * 2; far = np.stack([x, y, np.full(len(x), .9), np.ones(len(x))], 1) @ I.T; d = far[:, :3] / far[:, 3:] - eye; d /= np.linalg.norm(d, axis=1, keepdims=True); d += 0.
    t, f = Tree(V, T).ray(np.broadcast_to(np.asarray(eye, float), d.shape) + 0., d, 40.); on = f >= 0; k = np.asarray(f)[on]; p = np.stack([(x[on] + 1) / 2 * W, (1 - y[on]) / 2 * H], 1); best = np.full(len(k), np.inf)
    for i in range(3):
        a, b = S[T[k, i]], S[T[k, (i + 1) % 3]]; e = b - a; w = np.abs(e[:, 0] * (p[:, 1] - a[:, 1]) - e[:, 1] * (p[:, 0] - a[:, 0])) / np.maximum(np.linalg.norm(e, axis=1), 1e-9); best = np.where(E[k, i], np.minimum(best, w), best)
    N = np.cross(V[T[k, 1]] - V[T[k, 0]], V[T[k, 2]] - V[T[k, 0]]); N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12); shade = .72 + .28 * np.abs((N * -d[on]).sum(1)); c = np.full((len(k), 3), 240.); r = C[k]; hot, cold = np.clip((r - 1.7) / 1.6, 0, .8)[:, None], np.clip((.5 - r) / .4, 0, .7)[:, None]; c = c * (1 - hot) + np.array(LOOSE) * hot; c = c * (1 - cold) + np.array(TIGHT) * cold; c *= shade[:, None]; A, B, Q = S[T[k, 0]], S[T[k, 1]], S[T[k, 2]]; long = np.maximum(np.maximum(np.hypot(*(B - A).T), np.hypot(*(Q - B).T)), np.hypot(*(A - Q).T)); tall = np.abs((B - A)[:, 0] * (Q - A)[:, 1] - (B - A)[:, 1] * (Q - A)[:, 0]) / np.maximum(long, 1e-9); a = np.clip(line * ss * .5 + .5 - best, 0, 1)[:, None] * (.78 * np.clip(tall / (4. * ss), .22, 1))[:, None];      # 細かすぎる所は線を薄くして、塗りつぶれるのを防ぐ
    c = c * (1 - a) + np.array([44., 56., 96.]) * a
    im = np.full((W * H, 3), 255.); im[near[on]] = c; return cv2.resize(im.reshape(H, W, 3).astype(np.uint8), size, interpolation=cv2.INTER_AREA)


def gray(image):
    """無地の図を、灰色の濃淡だけにする"""
    g = np.asarray(image)[..., :3].astype(float) @ [.299, .587, .114]; return np.repeat(g[..., None], 3, 2).clip(0, 255).astype(np.uint8)


def points(s, D, P, off, most=6000):
    """見えている物の点（世界の座標）。全身が入る距離を決めるのに使う"""
    from .takes import posed_parts
    X = np.concatenate([x[:: max(1, len(x) * 40 // most)] for _, x in posed_parts(s.base, np.asarray(D, float)[:, None], np.asarray(P, float)[:, None], off)]); return X @ s.root[:3, :3].T + s.root[:3, 3]


def fit(s, X, yaw, pitch, size, margin=.03):
    """点 X が全部入る、いちばん近い視点。頭から足先・裾・羽の先まで切らない"""
    s.size, s.yaw, s.pitch, s.target = size, float(yaw), float(pitch), (X.min(0) + X.max(0)) / 2; s.dist = 4.; Q = np.c_[X, np.ones(len(X))]
    for _ in range(12):
        e, v, p = s.matrices(); q = Q @ (np.asarray(p, float) @ np.asarray(v, float)).T; x = q[:, :2] / q[:, 3:]; lo, hi = x.min(0), x.max(0); I = np.linalg.inv(np.asarray(v, float))[:3, :3]; z = float(np.linalg.norm(np.asarray(e, float) - s.target)); half = z / np.array([p[0][0], p[1][1]], float); m = (lo + hi) / 2 * half; s.target = s.target + I[:, 0] * m[0] + I[:, 1] * m[1]; k = float(((hi - lo) / 2).max() / (1 - 2 * margin)); s.dist = float(np.clip(s.dist * k, .3, 40.))
        if abs(k - 1) < .004 and np.abs(m).max() < .003: break
    return dict(yaw=s.yaw, pitch=s.pitch, dist=s.dist, target=s.target.copy())


def lay_floor(s, on=True, r=1.5, n=72):
    """高さ0に、床の円い板を置く（on=False で隠す）。座る・寝る姿は、床が無いと、布や羽が床を抜けて見えるのか、床に隠れるのかが分からない"""
    from ..core.geom import Material, Part
    if not on: s.R.show("検証の床", False); return
    a = np.linspace(0, 2 * np.pi, n, endpoint=False); V = np.concatenate([np.zeros((1, 3)), *[np.stack([k * r * np.cos(a), k * r * np.sin(a), 0 * a], 1) for k in (.25, .5, .75, 1.)]]) + (s.root @ [0, 0, 0, 1.])[:3]; i = np.arange(n); j = (i + 1) % n
    T = np.concatenate([np.stack([0 * i, 1 + i, 1 + j], 1)] + [np.concatenate([np.stack([a_ + i, b_ + i, b_ + j], 1), np.stack([a_ + i, b_ + j, a_ + j], 1)]) for a_, b_ in ((1 + k * n, 1 + (k + 1) * n) for k in range(3))]); s.R.add(Part("検証の床", V, T, [Material("検証の床", (.80, .81, .85))], np.zeros(len(T), int), ink=np.zeros(len(V)))); s.R.show("検証の床", True)


def draw(s, jobs, skins=SKINS, shader="luster", say=None, fine=2, floor=False):
    """[(D, P, 隠す組, 視点, (幅, 高さ))] → [{見た目: 絵}]。floor は床の板を出す（ワイヤーには出さない）。見た目ごとにまとめて描く（つやの塗りと無地を交互に替えると、毎回送り直しになって遅い）"""
    keep = set(s.hidden), s.pose_name, s.look_name; out = [{} for _ in jobs]
    try:
        for k in skins:
            s.look_name = {"シェーダー": shader, "グレースケール": "clay"}.get(k, "clay")
            if floor and k != "ワイヤー": s.draw((64, 64)); lay_floor(s)      # 見た目を替えると部品を送り直すので、そのたびに置く
            for o, (D, P, hide, v, size) in zip(out, jobs):
                s.poses["検証"] = np.asarray(D, float)[:, None], np.asarray(P, float)[:, None]; s.pose_name = "検証"; s.hidden = set(hide); s.yaw, s.pitch, s.dist, s.target = v["yaw"], v["pitch"], v["dist"], v["target"]; o[k] = mesh(s, size, ss=fine) if k == "ワイヤー" else np.asarray(s.draw(size))[..., :3] if k == "シェーダー" else gray(s.draw(size))
            say and say(f"　{k}")
    finally:
        s.hidden, s.pose_name, s.look_name = keep
        if floor and s.R: lay_floor(s, False)
    return out


def hide_for(s, stage):
    """検査ごとに隠す組。体の動きは下ばき姿、服の動きは着たまま"""
    L = layers(s); return L if stage == "体" else set()


def sheet(s, stage, name, frames, path, views=((28, 3), (90, 3), (152, 3)), size=(700, 1180), note="", say=None):
    """1つの動きの確認図。横に3種類、縦に向き（斜め前・真横・斜め後ろ）。frames は [(コマ, D, P)]。全身を大きく出すため、横は1体ずつにする"""
    from PIL import Image, ImageDraw
    from ..core.fonts import font
    hide = hide_for(s, stage); off = {n for g in hide for n in s.sets.get(g, ())}; W, H = size; X = [points(s, D, P, off) for _, D, P in frames]; jobs = []
    wide = max(_span(x, facing(s, D) + y) for (_, D, P), x in zip(frames, X) for y, p in views); size = W, H = int(np.clip(H * .94 * wide * 1.08, W, H * 1.15)) // 2 * 2, H      # 脚や腕を横へ伸ばした姿は、枠を広げて同じ大きさで見せる
    for (_, D, P), x in zip(frames, X):
        for y, p in views: jobs.append((D, P, hide, fit(s, x, facing(s, D) + y, p, size), size))
    R = draw(s, jobs, say=say, floor=stage == "服"); top, bar = 58, 40; n = len(views); im = Image.new("RGB", (3 * W, top + n * len(frames) * (H + bar)), "white"); d = ImageDraw.Draw(im); d.text((14, 12), f"{'体の動き' if stage == '体' else '服の動き'}　{name}　{note}", font=font(28, True), fill=(24, 28, 44))
    for i, r in enumerate(R):
        f, v = divmod(i, n)
        for k, z in enumerate(SKINS): x, y = k * W, top + i * (H + bar); d.text((x + 12, y + 8), f"{frames[f][0]}コマ　{z}　{_way(views[v][0])}", font=font(20, True), fill=(60, 66, 90)); im.paste(Image.fromarray(r[z]), (x, y + bar))
    im.save(path); return str(path)


def facing(s, D):
    """腰の正面の向き（度）。体が回る動きでも、斜め前・真横・斜め後ろを体から見た向きにそろえる"""
    A = s.root[:3, :3] @ np.asarray(D[s.base.rig.i["Pelvis"]], float); f = A[:, 0] if abs(A[2, 2]) > .35 else A[:, 2] * (-1 if A[:2, 2] @ A[:2, 0] < -.2 else 1); g = s.root[:3, 0]      # 寝た姿は、体の長い向き。真横が、頭の側からの図にならない
    return float(np.degrees(np.arctan2(f[1], f[0]) - np.arctan2(g[1], g[0])))


def _span(X, yaw):
    """その向きから見た、横幅 ÷ 高さ"""
    a = np.radians(yaw); w = X[:, :2] @ [np.cos(a), np.sin(a)]; return float(np.ptp(w) / max(np.ptp(X[:, 2]), 1e-6))


def _way(y): return "前" if abs(y) < 20 else "斜め前" if abs(y) < 75 else "真横" if abs(y) < 110 else "斜め後ろ" if abs(y) < 165 else "後ろ"


def film(s, stage, name, D, P, path, yaw=30, pitch=3, size=(640, 1080), fps=24, step=2, say=None):
    """全身の動画。同じ角度の3種類を横に並べる。カメラは腰を追い、動きの間じゅう全身が入る距離で止める"""
    from ..film import video
    from ..core.fonts import font
    from PIL import Image, ImageDraw
    hide = hide_for(s, stage); off = {n for g in hide for n in s.sets.get(g, ())}; K = list(range(0, D.shape[1], step)); r = s.base.rig.i["Pelvis"]; at = [(s.root @ np.r_[P[r, k] * [1, 1, 0], 1.])[:3] for k in K]; X = np.concatenate([points(s, D[:, k], P[:, k], off, 2500) - a for k, a in list(zip(K, at))[:: max(1, len(K) // 10)]]); v = fit(s, X, yaw, pitch, size); jobs = [(D[:, k], P[:, k], hide, dict(v, target=v["target"] + a), size) for k, a in zip(K, at)]; R = draw(s, jobs, say=say, fine=1); F = []
    for k, q in zip(K, R):
        im = Image.fromarray(np.concatenate([q[z] for z in SKINS], 1)); d = ImageDraw.Draw(im); d.text((14, 10), f"{'体の動き' if stage == '体' else '服の動き'}　{name}　{k}コマ", font=font(24, True), fill=(24, 28, 44)); F.append(np.asarray(im))
    video.write(Path(path), iter(F), fps / step); return str(path)


NEAR = {"手": ("Hand", "Thumb", "Index", "Middle", "Ring", "Little"), "足": ("Foot", "Toes"), "肩": ("Shoulder", "UpperArm", "Neck", "Chest", "UpperChest")}


def _joints(rig, D, P, stems, sides):
    """骨の付け根と先の場所（骨格の座標）"""
    K = [k for k, n in enumerate(rig.names) if n.rstrip("123.LR") in stems and (not n.endswith((".L", ".R")) or n[-1] in sides)]; H, T = np.asarray(rig.H, float), np.asarray(rig.T, float); return np.concatenate([[P[k], P[k] + D[k] @ (T[k] - H[k])] for k in K])


PART = {"足": ("LowerLeg", "LowerLegTwist", "Foot", "Toes"), "手": ("Forearm", "ForearmTwist", "Hand", "Thumb", "Index", "Middle", "Ring", "Little")}


def _only(base, where, names=None):
    """手か足だけの人物。寄りの図に体を写さず、体や頭に隠れて見えなくなるのも防ぐ"""
    import copy
    b = copy.copy(base); b.parts = {}
    for n, p in base.parts.items():
        if not len(p.T) or not (p is base.face or (("Nail" in n) if names is None else n in names)): continue
        w = sum((np.asarray(w, float) for k, w in p.W.items() if k.split(".")[0].rstrip("0123456789") in PART[where]), np.zeros(len(p.V))); f = w[p.T].min(1) > .6
        if f.any(): q = copy.copy(p); q.T, q.mat, q.quads = p.T[f], np.asarray(p.mat)[f], None; b.parts[n] = q
    return b


def near(s, where, D, P, path, name="", size=(460, 460), say=None):
    """手・足・肩の寄り。全身の図の補足で、同じ姿勢を数方向から、つやと無地で。足は靴を外して素足で見る"""
    from PIL import Image, ImageDraw
    from ..core.fonts import font
    if where == "足":
        from . import limits
        b = limits.barefoot(s.folder)      # 靴の中の肌は、靴の形へ押し込んである。靴をはく前の足で描く
        if b is not None and b is not s.base:
            import copy
            q = copy.copy(s); b = _only(b, "足"); q.base, q.sent, q.poses, q.more, q._frame, q._rest = b, False, dict(s.poses), {}, {}, {}; T = limits.solve(b, name, s.scale); from .takes import deepest; f = deepest(T)
            try: return near(q, "素足", T.D[:, f], T.P[:, f], path, name, size, say)
            finally: s.R, s.sent = q.R, False      # 描画の部品は1組だけ。次に描くとき、着た体を送り直す
    if where == "手":
        import copy
        q = copy.copy(s); q.base, q.sent, q.poses, q.more, q._frame, q._rest = _only(s.base, "手", set(s.base.parts) - set(hide_for(s, "体"))), False, dict(s.poses), {}, {}, {}
        try: return near(q, "手だけ", D, P, path, name, size, say)
        finally: s.R, s.sent = q.R, False
    bare, where = where in ("素足", "手だけ"), {"素足": "足", "手だけ": "手"}.get(where, where); rig = s.base.rig; hide = set() if bare else hide_for(s, "体"); R = s.root[:3, :3]; jobs, L = [], []
    for sd in ("LR",) if where == "肩" else ("L", "R"):
        X = _joints(rig, D, P, NEAR[where], sd); c = X.mean(0); X = np.concatenate([c + (X - c) * (1.12 if where == "手" else 1.4), X]) @ R.T + s.root[:3, 3]; w = {"L": "左", "R": "右", "LR": ""}[sd]; f = facing(s, D); k = 1 if sd == "L" else -1
        if where == "肩": V = (("前", f, 8), ("後ろ", f + 180, 8), ("斜め後ろ", f + 140, 12), ("横", f + 90, 5), ("上", f + 180, 62))
        else:
            i = rig.i[f"{'Hand' if where == '手' else 'Foot'}.{sd}"]; d = R @ (D[i] @ (np.array([0, k, 0.]) if where == "手" else np.array([1., 0, 0]))); a = float(np.degrees(np.arctan2(d[1], d[0]) - np.arctan2(s.root[1, 0], s.root[0, 0]))) if np.hypot(d[0], d[1]) > .25 else f
            def way(v):      # 手そのものの向き（甲・手のひら・親指・小指・指先）から見る。世界の上下で決めると、手を立てたとき体に隠れる
                v = R @ (D[i] @ np.array(v, float)); v /= np.linalg.norm(v); return float(np.degrees(np.arctan2(v[1], v[0]) - np.arctan2(s.root[1, 0], s.root[0, 0]))) if np.hypot(v[0], v[1]) > .1 else a + 180, float(np.clip(np.degrees(np.arcsin(v[2])), -80, 80))
            V = tuple((n, *way(v)) for n, v in (("甲", (0, 0, 1)), ("手のひら", (0, 0, -1)), ("親指側", (1, 0, .1)), ("小指側", (-1, 0, .1)), ("指先", (0, k, .1)))) if where == "手" else (("外", a + 90 * k, 6), ("内", a - 90 * k, 6), ("斜め前", a + 40 * k, 24), ("かかと", a + 180, 10), ("裏", a, -50))
        for n, y, p in V: jobs.append((D, P, hide, fit(s, X, y, p, size, .04), size)); L.append(w + where + "　" + n)
    Q = draw(s, jobs, skins=SKINS[:2], say=say); n = len(V); W, H = size; bar = 32; rows = len(jobs) // n; im = Image.new("RGB", (n * W, 48 + rows * 2 * (H + bar)), "white"); d = ImageDraw.Draw(im); d.text((12, 8), f"{name}　{where}の寄り" + ("（素足）" if bare and where == "足" else ""), font=font(26, True), fill=(24, 28, 44))
    for j, q in enumerate(Q):
        r, c = divmod(j, n)
        for b, z in enumerate(SKINS[:2]): y = 48 + (r * 2 + b) * (H + bar); d.text((c * W + 8, y + 5), f"{L[j]}　{z}", font=font(18, True), fill=(60, 66, 90)); im.paste(Image.fromarray(q[z]), (c * W, y + bar))
    im.save(path); return str(path)
