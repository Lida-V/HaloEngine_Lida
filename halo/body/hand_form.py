# Copyright (c) 2026 Lida
"""手の形を、手だけの設定画（色分けのシート）から読んで3Dの手へ写す（form.json の "hand"）。

{"hand": {"sheet": "hand8"}}
  sheet    （省くと、絵を使わずに親指の長さだけを人の手の目安へそろえる）design/<名前>_parts.png と <名前>.json。json の regions に指・手のひら・爪の色、"read" に読むコマ {"fingers": 指がまっすぐ見えるコマ, "thumb": 親指の爪が正面のコマ, "nails": 甲のコマ, "web": 親指と人差し指の間に背景が見えるコマの並び（親指の長さを読む）, "line": 色分けが輪郭線の分だけ細い px（片側。既定 2）}
  length   指の長さの差を、指（1）と手のひらの幅（0）のどちらで埋めるか（既定 .5）
  thumb    親指の長さ（股から先まで）を合わせる強さ（既定 1。0 で変えない）。絵に "web" が無ければ、人差し指の .67 倍（人の手の目安）にする
  flesh    節・指の腹・手のひらの肉の付け方の強さ（既定 1。0 で太さと長さだけ）
  roots    指の付け根を、設定画の太さ（先へ向かって細くなる形）にする強さ（既定 1。0 で変えない）
  blush    指先と節の赤みの強さ（既定 1）      nails  爪。true（既定）・false、または形や色の設定（halo/body/nail.py の先頭）
  palm     手のひらの柔らかい影と線を絵から写す濃さ（既定 1。0 で写さない）
指の長さ・太さは「手のひらの幅」に対する割合で読むので、絵の大きさは関係しない。関節も一緒に動く。見比べは python -m halo hand <作品>"""
import json
from pathlib import Path
import numpy as np
from ..core.geom import Material, Part, Tree, lin, unit

NAMES = {"人差し指": "Index", "中指": "Middle", "薬指": "Ring", "小指": "Little", "親指": "Thumb"}
THUMB = .67      # 親指 ÷ 人差し指（どちらも股から先まで）。人の手の目安。3DCharaMakeStudio の hand-rig.md と同じ測り方
SEEN = (28., -90.)      # 絵が無いときに、親指の長さを測る向き（0=親指の側、90=甲、-90=手のひら）
BASE = .45      # 親指を詰めるとき、股より付け根の側へ回す割合（0 だと先だけが縮む。1 だと股が手首の方へ大きく動く）
TAPER = np.linspace(0, 1, 26)      # 股（0）から指先（1）まで。ここで太さの移り変わりを読む
ROOT = (.05, .10, .16)      # 付け根の太さを測る所（股から先までの割合）
FAR = (.02, .05, .09, .14, .20, .28, .38, .50, .64, .80)      # 指先からの距離（手のひらの幅に対する割合）。ここで太さを読む


def ramp(x, a, b): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def table(mask, nail=None):
    """指1本の塗り分け → 長さ px、[(指先からの距離 px, 幅 px)]、爪の (長さ, 幅) px。指先は下（+y）"""
    y, x = np.nonzero(mask); P = np.stack([x, y], 1).astype(float); c = P.mean(0); u = np.linalg.svd(P - c, full_matrices=False)[2][0]; u = u * np.sign(u[1]); s = np.array([-u[1], u[0]]); t, v = (P - c) @ u, (P - c) @ s; end = t.max(); L = float(np.ptp(t)) + 1
    k = np.round(end - t).astype(int); lo, hi = np.full(k.max() + 1, np.inf), np.full(k.max() + 1, -np.inf); np.minimum.at(lo, k, v); np.maximum.at(hi, k, v); w = np.where(np.isfinite(lo), hi - lo + 1, 0.); n = None
    if nail is not None and nail.any(): y, x = np.nonzero(nail); q = np.stack([x, y], 1) - c; n = float(np.ptp(q @ u)) + 1, float(np.ptp(q @ s)) + 1
    return L, w, n


def base_width(w, palm):
    """股から先までの太さ（px）→ 手のひらの幅に対する割合。付け根は塗り分けの境が斜めで太さが読めないので、少し先（股から 12〜45%）の細り方をそのまま延ばす"""
    w = np.array([np.nan if v is None else v for v in w], float) / palm; k = (TAPER > .11) & (TAPER < .46) & np.isfinite(w); s, c = np.polyfit(TAPER[k], w[k], 1); return np.where((TAPER < .12) | ~np.isfinite(w), c + min(s, 0.) * TAPER, w).tolist()


def valley(skin, A, a0, u, B, b0):
    """影絵の中で、親指（先 A・付け根 a0・向き u）と人差し指（先 B・付け根 b0）の間の谷底を探し、谷底から親指の先までの長さを返す。
    絵も3Dも、必ずこれで測る（3Dだけ面の計算で股を決めたら、図で見える谷より指先寄りを拾って、長い親指を合格にしてしまった）"""
    H, W = skin.shape; best = 0.
    for k in np.linspace(.02, .98, 97):
        P, G = A + (B - A) * k, a0 + (b0 - a0) * k; Q = np.clip((P + (G - P) * np.linspace(0, 1, 400)[:, None]).round().astype(int), 0, [W - 1, H - 1]); v = skin[Q[:, 1], Q[:, 0]]
        if not v[0] and v.any(): best = max(best, float((A - Q[int(np.argmax(v))]) @ u))
    return best


def read(folder, name):
    """手のシート → {"指": {名前: dict(length, width=[FAR ごと], nail=(長さ, 幅))}, "色": {...}}。長さはどれも手のひらの幅に対する割合"""
    f = Path(folder) / "design" / name
    if not f.with_suffix(".json").is_file():
        bp = Path(folder) / "baked_steps.npz"
        if bp.is_file():
            key = f"hand_read_{name}"
            with np.load(bp, allow_pickle=False) as z:
                if key in z.files:
                    return json.loads(str(z[key].item()))
    from PIL import Image
    from scipy.ndimage import binary_dilation, label
    meta = json.loads(f.with_suffix(".json").read_text("utf8")); G = meta["regions"]; key = list(G); rgb = lambda h: [int(h[i:i + 2], 16) for i in (1, 3, 5)]; M = np.asarray(Image.open(f"{f}_parts.png").convert("RGB")); cols = np.array([rgb(G[k]["color"][0]) for k in key] + [[0, 0, 0]], np.int32); n = meta["cols"]; W, H = M.shape[1] // n, M.shape[0] // -(-len(meta["cams"]) // n); r = meta["read"]; box = lambda i: (i % n * W, i // n * H, i % n * W + W, i // n * H + H); seen = {}
    def cell(i):
        if i not in seen:
            x0, y0, x1, y1 = box(i)
            c = M[y0:y1, x0:x1].astype(np.int32)
            # RGB の距離の二乗は最大 195075。全色分の画像は保持しない。
            best = np.full(c.shape[:2], 195076, np.int32)
            seen[i] = np.zeros(best.shape, int)
            for j, color in enumerate(cols):
                d = c - color
                dist = np.einsum("ijk,ijk->ij", d, d)
                closer = dist < best
                seen[i][closer] = j
                np.minimum(best, dist, out=best)
        return seen[i]
    def biggest(q): l, k = label(q); return l == 1 + np.argmax(np.bincount(l.ravel())[1:]) if k else q
    def finger(c, name_):
        q = biggest(c == key.index(name_)); near = binary_dilation(q, iterations=4); l, k = label(c == key.index("爪")); hit = [((l == j) & near).sum() for j in range(1, k + 1)]; nail = l == 1 + int(np.argmax(hit)) if hit and max(hit) > 20 else None
        return table(q if nail is None else q | nail, nail)
    def web(i):      # 親指の、人差し指との股から先までの px。2本の先を結ぶ線から付け根へ向かって、背景の谷のいちばん深い所を探す
        c = cell(i); skin = c < len(key) - 1; E = []
        for a in ("親指", "人差し指"):
            q = biggest(c == key.index(a)); near = binary_dilation(q, iterations=4); l, k = label(c == key.index("爪")); hit = [((l == j) & near).sum() for j in range(1, k + 1)]; q = q | (l == 1 + int(np.argmax(hit))) if hit and max(hit) > 20 else q; y, x = np.nonzero(q); P = np.stack([x, y], 1).astype(float); m = P.mean(0); u = np.linalg.svd(P - m, full_matrices=False)[2][0]; u = u * np.sign(u[1]); t = (P - m) @ u; E.append((m + u * t.max(), m + u * t.min(), u))
        (A, a0, u), (B, b0, _) = E; return valley(skin, A, a0, u, B, b0)
    c = cell(r["fingers"]); p = biggest(c == key.index("手のひら・甲")); y = np.flatnonzero(p.any(1)); wide = np.array([np.ptp(np.flatnonzero(p[v])) + 1 for v in y]); e = 2 * r.get("line", 2); palm = float(np.median(wide[int(len(y) * .65):int(len(y) * .88)])) + e; out = {}
    def fit(a):      # 爪の幅 ÷ 爪のまん中での指の幅、爪の長さ ÷ 幅。大きさの違うコマをまたがないよう、同じコマの中で割る
        L, w, n_ = finger(cell(r["thumb"] if a == "親指" else r["nails"]), a); return None if n_ is None else ((n_[1] - e / 2) / (float(np.median(w[max(int(n_[0] * .5) - 3, 0):int(n_[0] * .5) + 4])) + e), n_[0] / n_[1])
    for a in NAMES:
        i = r["thumb"] if a == "親指" else r["fingers"]; L, w, nail = finger(cell(i), a); L += e / 2; w = np.r_[np.zeros(e // 2), np.where(w > 0, w + e, 0)]; nail = nail or finger(cell(r["nails"]), a)[2]; at = lambda d: float(np.median(w[max(int(d * palm) - 2, 0):int(d * palm) + 3])) if d * palm < len(w) - 3 else None
        if a == "親指": L = float(np.mean([web(j) for j in r["web"]])) + e / 2 if r.get("web") else THUMB * out["人差し指"]["length"] * palm      # 塗り分けの境は手のひらの中にあるので、長さは股から測る
        out[a] = dict(length=L / palm, width=[None if at(d) is None else at(d) / palm for d in FAR], taper=None if a == "親指" else base_width([at(L / palm * (1 - v)) for v in TAPER], palm), nail=None if nail is None else (nail[0] / palm, nail[1] / palm), nail_fit=fit(a))
    out["親指"]["yaws"] = [float(meta["cams"][j]["yaw"]) for j in r["web"]] if r.get("web") else list(SEEN)
    k = Image.open(f.with_suffix(".png")).convert("RGB"); z = k.width / M.shape[1], k.height / M.shape[0]; A = np.concatenate([np.asarray(k.crop(tuple(int(v * z[j % 2]) for j, v in enumerate(box(i)))).resize((W, H), 0)).reshape(-1, 3) for i in seen]); flat = np.concatenate([seen[i].ravel() for i in seen]); med = lambda k, q=50: np.percentile(A[flat == key.index(k)], q, axis=0); return {"指": out, "色": {"肌": med("手のひら・甲", 60).tolist(), "爪": med("爪").tolist()}}


class Hand:
    """片手の寸法（休止の形で測る）。side L・R"""
    def __init__(s, b, side):
        s.b, s.side, s.p = b, side, b.face; r = s.r = b.rig; s.k = 1. if side == "L" else -1.; V = s.p.V.astype(float); i = lambda n: r.i[f"{n}.{side}"]; s.w = {f: sum((s.p.W.get(f"{f}{j}.{side}", np.zeros(len(V))) for j in (1, 2, 3)), np.zeros(len(V))) for f in NAMES.values()}; s.palm_w = s.p.W.get(f"Hand.{side}", np.zeros(len(V))); s.ax = {}
        for f in NAMES.values():
            a, e = r.H[i(f + "1")].astype(float), r.T[i(f + "3")].astype(float); d = unit(e - a); up = np.array([.93, 0, .37]) if f == "Thumb" else np.array([0, 0, 1.]); up = unit(up - d * (up @ d)); s.ax[f] = a, d, up, np.cross(d, up)
        s.y = unit(np.sum([s.ax[f][1] for f in ("Index", "Middle", "Ring", "Little")], 0)); s.z = unit(np.array([0, 0, 1.]) - s.y * s.y[2]); s.x = np.cross(s.y, s.z) * s.k; s.wrist = r.H[i("Hand")].astype(float); s.root = np.mean([s.ax[f][0] for f in ("Index", "Middle", "Ring", "Little")], 0)
        all_ = s.palm_w + sum(s.w.values()); X = s.p.T[(all_[s.p.T] > .4).all(1)]; use = np.unique(X); Q = V[use]; at = np.zeros(len(V), int); at[use] = np.arange(len(use)); X = at[X]; s.web = {}; F = ("Index", "Middle", "Ring", "Little"); t = (Q - s.root) @ s.y
        for a, c in zip(F, F[1:]):      # 隣の指との股：2本の指の真ん中で肌を切り、いちばん指先寄りの所
            A, D, *_ = s.ax[a]; B, E, *_ = s.ax[c]; pa, pb = A + ((Q - A) @ s.y / (D @ s.y))[:, None] * D, B + ((Q - B) @ s.y / (E @ s.y))[:, None] * E; m = pb - pa; u = ((Q - pa) * m).sum(1) / np.maximum((m * m).sum(1), 1e-12) - .5; best = [-1.]
            for i_, j_ in ((0, 1), (1, 2), (2, 0)): p_, q_ = X[:, i_], X[:, j_]; k = u[p_] * u[q_] < 0; p_, q_ = p_[k], q_[k]; best.append(float((t[p_] + (t[q_] - t[p_]) * u[p_] / (u[p_] - u[q_])).max(initial=-1.)))
            s.web[a, c] = max(best)
        w = [s.web[k] for k in zip(F, F[1:])]; cut = dict(Index=w[0], Middle=(w[0] + w[1]) / 2, Ring=(w[1] + w[2]) / 2, Little=w[2]); s.cut = {f: float((s.root + s.y * cut[f] - s.ax[f][0]) @ s.y / (s.ax[f][1] @ s.y)) for f in F}; row = np.abs((V - s.root) @ s.y - (min(w) - .004)) < .003; row &= (s.palm_w + sum(s.w[f] for f in F)) > .6; s.palm = float(np.ptp(V[row] @ s.x)); s.tip = {f: float(((V[s.w[f] > .5] - s.ax[f][0]) @ s.ax[f][1]).max()) for f in NAMES.values()}
        # 親指の股から先まで：2本の指の面に向けた影絵（.25mm）で測る
        import cv2
        D, E = s.ax["Thumb"][1], s.ax["Index"][1]; e2 = unit(E - D * (E @ D)); o = s.ax["Thumb"][0]; two = lambda v: np.stack([(np.atleast_2d(v) - o) @ e2, (np.atleast_2d(v) - o) @ D], 1) / .00025 + 160; C = two(Q); size = np.ceil(C.max(0)).astype(int) + 8; im = np.zeros((size[1], size[0]), np.uint8)
        for v in np.round(C[X]).astype(np.int32): cv2.fillConvexPoly(im, v, 1)
        pt = lambda v: two(v)[0]; tip = lambda f: s.ax[f][0] + s.ax[f][1] * s.tip[f]; s.cut["Thumb"] = s.tip["Thumb"] - valley(im > 0, pt(tip("Thumb")), pt(r.H[i("Thumb1")].astype(float) * .4 + r.H[i("Thumb2")].astype(float) * .6), np.array([0, 1.]), pt(tip("Index")), pt(s.ax["Index"][0])) * .00025

    def seen(s, yaws=SEEN):
        """親指の、股から先までの長さ（手のひらの幅に対する割合）。力を抜いて下ろした手を、絵と同じ向きの影絵にして測る。
        T字に開いた親指は股が浅く見えて短く出るので、開いたままの手で合わせない"""
        import cv2
        from .hands import hand
        r = s.b.rig; D, P = r.fk({k: np.asarray(v)[None] for k, v in hand(r, "hang", s.side).items()}, np.zeros((1, 3))); faces = s.p.T[((s.palm_w + sum(s.w.values()))[s.p.T] > .3).all(1)]; on = np.unique(faces); at = np.zeros(len(s.p.V), int); at[on] = np.arange(len(on)); T = at[faces]; X = s.p.V[on].astype(float)
        go = lambda x, n: (x - r.H[r.i[n]]) @ np.asarray(D[r.i[n]][0]).T + np.asarray(P[r.i[n]][0]); V = np.zeros_like(X); sum_ = np.zeros(len(X))
        for n, w in s.p.W.items():
            k = w[on]
            if k.any(): V += k[:, None] * go(X, n); sum_ += k
        V /= sum_[:, None]; tip = lambda f: go((s.ax[f][0] + s.ax[f][1] * s.tip[f])[None], f"{f}3.{s.side}")[0]; J = lambda n: go(r.H[r.i[f"{n}.{s.side}"]].astype(float)[None], f"{n}.{s.side}")[0]; out = []
        for y in yaws:
            a = np.radians(y); e = unit(np.cross(-s.y, s.x * np.cos(a) + s.z * np.sin(a))); two = lambda v: np.stack([(np.atleast_2d(v) - s.wrist) @ e, (np.atleast_2d(v) - s.wrist) @ s.y], 1) / s.palm * 240 + [420, 120]; im = np.zeros((900, 840), np.uint8)
            for q in np.round(two(V)[T]).astype(np.int32): cv2.fillConvexPoly(im, q, 1)
            A = two(tip("Thumb"))[0]; out.append(valley(im > 0, A, two(J("Thumb1") * .4 + J("Thumb2") * .6)[0], unit(A - two(J("Thumb2"))[0]), two(tip("Index"))[0], two(J("Index1"))[0]) / 240)
        return float(np.mean(out))

    def local(s, f, X): a, d, up, l = s.ax[f]; q = X - a; return q @ d, q @ l, q @ up

    def _section(s, f, V=None):
        """寸法を測る指の面だけを局所座標へ。形が変わる前の断面に限って共有する。"""
        w = s.w[f] > .3
        T = s.p.T[w[s.p.T].all(1)]
        use, ix = np.unique(T, return_inverse=True)
        X = s.p.V[use].astype(float) if V is None else V[use]
        return ix.reshape(T.shape), *s.local(f, X)

    def width(s, f, far, V=None):
        """指先から far（m）の所を軸に直角に切った、横の幅と甲から腹までの厚み"""
        return s._width(f, far, s._section(f, V))

    def _width(s, f, far, section):
        T, t, l, u = section
        o = []
        for x in s.tip[f] - np.atleast_1d(far):
            P = []
            for a, b in ((0, 1), (1, 2), (2, 0)):
                i, j = T[:, a], T[:, b]; q = (t[i] - x) * (t[j] - x) < 0; i, j = i[q], j[q]; k = (x - t[i]) / (t[j] - t[i]); P.append(np.stack([l[i] + (l[j] - l[i]) * k, u[i] + (u[j] - u[i]) * k], 1))
            P = np.concatenate(P); o.append(np.ptp(P, axis=0) if len(P) > 3 else (np.nan, np.nan))
        return np.array(o)

    def span(s, f, far):
        """指先から far（m）の所の、軸から見た左右の端。[(小さい側, 大きい側)]"""
        T, t, l, _ = s._section(f); o = []
        for x in s.tip[f] - np.atleast_1d(far):
            P = []
            for a, b in ((0, 1), (1, 2), (2, 0)): i, j = T[:, a], T[:, b]; q = (t[i] - x) * (t[j] - x) < 0; i, j = i[q], j[q]; P.append(l[i] + (l[j] - l[i]) * (x - t[i]) / (t[j] - t[i]))
            P = np.concatenate(P); o.append((P.min(), P.max()))
        return np.array(o)

    def report(s, yaws=SEEN):
        """絵と同じ定義の寸法（手のひらの幅に対する割合）"""
        return {n: dict(length=s.seen(yaws) if f == "Thumb" else (s.tip[f] - s.cut[f]) / s.palm, width=[float(v) / s.palm for v in s.width(f, np.array(FAR) * s.palm)[:, 0]], root=None if f == "Thumb" else float(np.mean(s.width(f, (s.tip[f] - s.cut[f]) * (1 - np.array(ROOT)))[:, 0])) / s.palm) for n, f in NAMES.items()}


    def ratios(s):
        """手の中の比。[(何, 今, 人の手の目安)]。目安と測り方は 3DCharaMakeStudio の hand-rig.md"""
        r = s.b.rig; y = lambda X: float((X - s.wrist) @ s.y); web = y(s.root) + s.web["Index", "Middle"]; tip = s.ax["Thumb"][0] + s.ax["Thumb"][1] * s.tip["Thumb"]; H = [r.H[r.i[f"Thumb{j}.{s.side}"]].astype(float) for j in (1, 2, 3)] + [tip]; n = [float(np.linalg.norm(H[k + 1] - H[k])) for k in range(3)]; long_ = web + s.tip["Middle"] - s.cut["Middle"]
        return [("親指 ÷ 人差し指（股から先）", s.seen() * s.palm / (s.tip["Index"] - s.cut["Index"]), THUMB), ("親指の届く位置 ÷ 手のひらの長さ", y(tip) / web, 1.15), ("親指の骨全部 ÷ 手の長さ", sum(n) / long_, .56), ("親指の付け根の骨 ÷ 手の長さ", n[0] / long_, .25), ("手のひらの長さ ÷ 手の長さ", web / long_, .57), ("手のひらの長さ ÷ 幅", web / s.palm, 1.25)]


def sync(rig):
    """動かした関節を、骨の元の表（rig.b）へ書き戻す。しないと、後の手順で表を作り直したとき、関節だけが元の所へ戻る"""
    for n, k in rig.i.items(): rig.b[n]["head"], rig.b[n]["tail"] = rig.H[k].tolist(), rig.T[k].tolist()
    rig.refresh(rig.names)


def thumb(b, side, want, yaws=SEEN, grade=1.):
    """親指を詰める・伸ばす。want は股から先までの長さ（手のひらの幅に対する割合。Hand.seen で測る）。おもに股から先を縮め、付け根の側は少しだけ縮める。曲げの補正（Pose.*）も同じ割合で縮める"""
    return _thumb(b, side, want, yaws, grade, None)


def _thumb(b, side, want, yaws, grade, moves):
    from ..core import stages
    p, r = b.face, b.rig
    # 股・先端・影絵に使うのは手の骨が効く面だけ。動かす点には微小な重みも含める。
    names = {f"{f}{j}.{side}" for f in NAMES.values() for j in (1, 2, 3)}
    names.add(f"Hand.{side}")
    keep = np.zeros(len(p.V), bool)
    for name in names.intersection(p.W):
        keep |= p.W[name] != 0
    ids = np.flatnonzero(keep)
    index = np.empty(len(p.V), int)
    index[ids] = np.arange(len(ids))
    faces = index[p.T[keep[p.T].all(1)]]
    weights = [(n, x) for n, v in p.W.items() if (x := v[ids]).any()]
    # 幅の変更直後は関節位置と親からの差が別々に更新されるため、両方を照合する。
    args = (p.V[ids], faces, weights, r.names, r.p, r.H, r.T, r._off, side, want, yaws, grade)
    points, joints, tips, local, factor, d, L0, want = stages.product("親指の長さ合わせ", _fit_thumb, args)
    p.V = p.V.astype(float)
    p.V[ids] = points
    N = [r.i[f"Thumb{j}.{side}"] for j in (1, 2, 3)]
    # 探索の初手（倍率1）と同様、以前の姿勢が参照する関節表を切り離す。
    r.H, r.T = r.H.copy(), r.T.copy()
    r.H[N], r.T[N] = joints, tips
    sync(r)
    active = ids[local]
    if moves is None:
        _thumb_keys(p, active, factor, d)
    else:
        moves.append((active, factor, d))
    return L0, want


def _thumb_keys(p, active, factor, d):
    m = np.ones(len(p.V))
    m[active] = factor
    for n in list(p.keys):
        K = np.asarray(p.keys[n]); g = active[np.abs(K[active]).max(1) > 1e-9]
        if len(g): K = K.copy(); K[g] += (((m[g] - 1) * (K[g] @ d))[:, None] * d).astype(K.dtype); p.keys[n] = K


def _rig(names, parents, heads, tails, offsets):
    from ..core.rig import Rig
    rig = Rig({n: dict(head=heads[i], tail=tails[i], parent=names[j] if j >= 0 else None)
               for i, (n, j) in enumerate(zip(names, parents))})
    rig.refresh(names)
    rig._off = offsets.copy()
    return rig


def _fit_thumb(points, faces, weights, names, parents, heads, tails, offsets, side, want, yaws, grade):
    """手だけの複製で9回の二分探索を行い、指の位置と補正の倍率を返す。"""
    from types import SimpleNamespace
    rig = _rig(names, parents, heads, tails, offsets)
    b = SimpleNamespace(face=SimpleNamespace(V=points, T=faces, W=dict(weights)), rig=rig)
    p, r = b.face, b.rig; V0 = p.V.astype(float); h = Hand(b, side); a, d, *_ = h.ax["Thumb"]; at = lambda X: (X - a) @ d; J = np.array([float(at(r.H[r.i[f"Thumb{j}.{side}"]].astype(float))) for j in (1, 2, 3)] + [h.tip["Thumb"]]); w = np.clip(h.w["Thumb"], 0, 1); w = w * w * (3 - 2 * w); t = at(V0); L0 = h.seen(yaws); want = L0 + (want - L0) * grade
    def go(s):      # 付け根の側は少しだけ、股から先は s 倍。境目はなめらかに
        c = h.cut["Thumb"]; x = np.linspace(-.01, J[3] + .02, 600); g = 1 + (s - 1) * BASE; k = np.interp(x, [J[0], J[0] + .3 * c, .8 * c, 1.25 * c], [1, g, g, s]); y = np.r_[0, np.cumsum((k[1:] + k[:-1]) / 2 * np.diff(x))]; return lambda v: np.interp(v, x, y - np.interp(0, x, y)), lambda v: np.interp(v, x, k)
    N = [r.i[f"Thumb{j}.{side}"] for j in (1, 2, 3)]; H0, T0 = r.H[N].copy(), r.T[N].copy()
    def put(s):      # 点と関節を一緒に動かす（関節が前の所のままだと、股の位置を読み違える）
        f, k = go(s); p.V = (V0 + ((f(t) - t) * w)[:, None] * d).astype(V0.dtype); r.H[N], r.T[N] = (A + (f(at(A.astype(float))) - at(A.astype(float)))[:, None] * d for A in (H0, T0)); sync(r); return k
    lo, hi = .4, 1.6
    for _ in range(9): s = (lo + hi) / 2; put(s); lo, hi = (s, hi) if Hand(b, side).seen(yaws) < want else (lo, s)
    k = put((lo + hi) / 2); m = 1 + (k(t) - 1) * w
    active = np.flatnonzero(w > 1e-4)
    return p.V, r.H[N], r.T[N], active, m[active], d, L0, want


def shape(b, q, ref):
    """指の長さ・太さ・節と、手のひらの肉を、ref（read の結果）に合わせて動かす"""
    from ..core import stages
    if not stages.recording():
        return _shape(b, q, ref, None)
    p, r = b.face, b.rig
    args = (q, ref, p.V, p.T, p.weld, list(p.W.items()), r.names, r.p, r.H, r.T, r._off)
    p.V, H, T, moves, prior = stages.product("手の休止形と関節", _rest, args)
    # 最初の sync までは既存の姿勢も同じ関節表を参照している。
    r.H[:], r.T[:] = prior
    r.H, r.T = H, T
    sync(r)
    # 姿勢だけの編集は静止形を変えない。親指の倍率は今のキーに順に掛け直す。
    for move in moves: _thumb_keys(p, *move)


def _rest(q, ref, V, T, weld, weights, names, parents, heads, tails, offsets):
    from types import SimpleNamespace
    p = SimpleNamespace(V=V, T=T, W=dict(weights), weld=weld)
    r = _rig(names, parents, heads, tails, offsets)
    prior = r.H, r.T
    moves = []
    _shape(SimpleNamespace(face=p, rig=r), q, ref, moves)
    return p.V, r.H, r.T, moves, prior


def _shape(b, q, ref, moves):
    share, flesh = q.get("length", .5), q.get("flesh", 1.); p = b.face
    for side in ("L", "R"):
        h = Hand(b, side); T = ref["指"]; F = ("Index", "Middle", "Ring", "Little"); back = {v: k for k, v in NAMES.items()}; now = {f: h.tip[f] - h.cut[f] for f in F}; gap = float(np.mean([now[f] / (T[back[f]]["length"] * h.palm) for f in F])); grow = gap ** (1 - share); hand = np.clip(h.palm_w + sum(h.w.values()), 0, 1); mid = h.ax["Middle"][0]
        # 手のひらの幅（中指の付け根を中心に、手首から付け根へ向けて効かせる）
        def wide(X): t = (X - h.wrist) @ h.y / max((h.root - h.wrist) @ h.y, 1e-6); return X + (((X - mid) @ h.x) * (grow - 1) * ramp(t, .15, .85))[:, None] * h.x
        V = p.V.astype(float); th = np.clip(h.w["Thumb"], 0, 1)[:, None]; V = V + (wide(V) - V) * hand[:, None] * (1 - th); r = b.rig; move = [n for n in r.names if n.endswith("." + side) and n[:-3] in F]
        for n in move:
            for A in (r.H, r.T): A[r.i[n]] = wide(A[r.i[n]][None].astype(float))[0]
        p.V = V
        if q.get("thumb", 1.): _thumb(b, side, T["親指"]["length"], T["親指"].get("yaws", SEEN), q.get("thumb", 1.), moves)
        h = Hand(b, side)
        for f in NAMES.values():
            a, d, up, l = h.ax[f]
            w = np.clip(h.w[f] * 1.6 - .3, 0, 1)
            active = np.flatnonzero(w)
            t, x, z = h.local(f, p.V[active].astype(float))
            want = T[back[f]]; pal = h.palm
            if f == "Thumb": c0, L0, L1 = h.tip[f] - .60 * pal, .60 * pal, .60 * pal
            else: c0 = h.cut[f]; L0 = h.tip[f] - c0; L1 = want["length"] * pal
            along = lambda t: np.where(t > c0, c0 + (t - c0) * (1 + (L1 / L0 - 1) * ramp(t - c0, 0, .3 * L0)), t)
            tip = float(along(np.array([h.tip[f]]))[0]); far = np.array(FAR) * pal; ok = np.array([v is not None for v in want["width"]]); have = h.width(f, far / (L1 / L0)); aim = np.array([v if v else np.nan for v in want["width"]]) * pal; use = ok & np.isfinite(have[:, 0]) & (far < (.50 * pal if f == "Thumb" else L1 * .93)); sx = aim[use] / have[use, 0]; flat = np.interp(far[use], [.0, .10 * pal, .25 * pal, .6 * pal], [.80, .88, .93, .97]); sz = aim[use] * flat / have[use, 1]
            t2 = along(t); dist = tip - t2; base = ramp(t2 - c0, .02 * L1, .22 * L1); kx, kz = (1 + (np.interp(dist, far[use], v) - 1) * base for v in (sx, sz)); J = [float(along(np.array([(r.H[r.i[f"{f}{j}.{side}"]] - a) @ d]))[0]) for j in (1, 2, 3)]; bell = lambda v, c, s_: np.exp(-((v - c) / s_) ** 2); rad = np.hypot(x * kx, z * kz); c, sn = z / np.maximum(np.hypot(x, z), 1e-9), np.abs(x) / np.maximum(np.hypot(x, z), 1e-9); top, low = np.clip(c, 0, 1) ** 2, np.clip(-c, 0, 1) ** 1.5; mm = pal / .0536 * .001 * flesh
            bump = top * (.40 * bell(t2, J[1], .0030) + .18 * bell(t2, J[2], .0024) - .18 * bell(t2, (J[1] + J[2]) / 2, .0035)) + sn ** 2 * (.22 * bell(t2, J[1], .0030)) + low * (.75 * bell(dist, .15 * pal, .0050) + .45 * bell(t2, (J[1] + J[2]) / 2, .0035) + .45 * bell(t2, (max(c0, J[0]) + J[1]) / 2, .0055) - .30 * bell(t2, J[1], .0016) - .30 * bell(t2, J[2], .0014)); k = 1 + bump * mm / np.maximum(rad, .0015) * base
            new = a + t2[:, None] * d + (x * kx * k)[:, None] * l + (z * kz * k)[:, None] * up; p.V[active] += (new - p.V[active]) * w[active, None]
            for j in (1, 2, 3):
                for A in (r.H, r.T): e = A[r.i[f"{f}{j}.{side}"]].astype(float); A[r.i[f"{f}{j}.{side}"]] = e + (float(along(np.array([(e - a) @ d]))[0]) - (e - a) @ d) * d
        roots(b, side, T, q.get("roots", 1.))
        # 手のひら・甲の肉
        h = Hand(b, side); V = p.V.astype(float); n = unit_normals(p); g = np.clip(hand * 1.5 - .25, 0, 1) * (1 - np.clip(sum(h.w[f] * ramp((V - h.ax[f][0]) @ h.ax[f][1], h.cut.get(f, .02), h.cut.get(f, .02) + .006) for f in F), 0, 1)) * (1 - ramp((V - h.ax["Thumb"][0]) @ h.ax["Thumb"][1], .030, .045) * h.w["Thumb"]); up, dn = np.clip(n @ h.z, 0, 1), np.clip(-(n @ h.z), 0, 1); at = lambda c, s_: np.exp(-(((V - c) @ h.x) ** 2 + ((V - c) @ h.y) ** 2) / s_ ** 2); K = [h.ax[f][0] for f in F]; oval = lambda c, d, a_, b_: (lambda e, q: np.exp(-((q @ e) / a_) ** 2 - ((q @ np.cross(e, h.z)) / b_) ** 2))(unit(d - h.z * (d @ h.z)), V - c); mm = h.palm / .0536 * .001 * flesh; H1, H2 = r.H[r.i[f"Thumb1.{side}"]], r.H[r.i[f"Thumb2.{side}"]]
        lift = up * (sum(g_ * at(c + h.y * .001, .0050) for c, g_ in zip(K, (.8, .9, .75, .45))) - sum(.55 * at((c + e) / 2 + h.y * .002, .0042) for c, e in zip(K, K[1:]))); webbing = at(H2 + (K[0] - H2) * .42, .0085); press = dn * (7.0 * oval(H1 * .52 + H2 * .48 - h.x * .003, H2 - H1, .0190, .0115) * (1 - .75 * webbing) + 2.3 * at(h.wrist + (K[3] - h.wrist) * .45 - h.x * .004, .012) + sum(g_ * at(c + h.y * .003, .0060) for c, g_ in zip(K, (.9, .9, .8, .4))) - 1.8 * at(h.wrist + (h.root - h.wrist) * .64 - h.x * .003, .0100)); out = np.cross(unit(H2 - H1), h.z) * -h.k; out = out * np.sign(out @ h.x); edge_ = ramp((V - H1) @ out, -.001, .007); flank = np.clip(n @ out, 0, 1) * edge_ * 4.4 * oval(H1 * .45 + H2 * .55, H2 - H1, .0165, .05); p.V = V + ((lift - press) * mm * g)[:, None] * h.z + (flank * mm * g)[:, None] * out

        valleys(b, side)
    sync(b.rig)


def roots(b, side, T, grade=1., gap=.017):
    """指の付け根を、設定画の太さにする。股の谷を細くして、指の両わきを付け根まで太らせる（人の指も絵の指も、付け根がいちばん太い）。
    隣の指との間は gap（手のひらの幅に対する割合）より狭めない。人差し指・小指の外側は、手のひらの縁の線を保つ"""
    if not grade: return
    rim(b, side); p = b.face; F = ("Index", "Middle", "Ring", "Little"); back = {v: k for k, v in NAMES.items()}; h = Hand(b, side); V = p.V.astype(float); all_ = sum(h.w.values()); D = np.zeros_like(V); u = np.linspace(0, .62, 24); near = {}
    X = lambda f, t: ((h.ax[f][0] - h.root) @ h.x) + t * (h.ax[f][1] @ h.x)      # 指の軸の、横の位置
    for i, f in enumerate(F):
        a, d, up, l = h.ax[f]; L = h.tip[f] - h.cut[f]; s = np.sign(l @ (h.ax["Little"][0] - h.ax["Index"][0])); t, x, z = h.local(f, V); on = p.T[(h.w[f][p.T] > .3).all(1)]; hi, lo = np.zeros(len(u)), np.zeros(len(u)); at = h.cut[f] + u * L
        for k, c in enumerate(at):      # 軸から左右の壁までの距離
            o = []
            for m, n in ((0, 1), (1, 2), (2, 0)): A, B = on[:, m], on[:, n]; q = (t[A] - c) * (t[B] - c) < 0; A, B = A[q], B[q]; o.append(x[A] + (x[B] - x[A]) * (c - t[A]) / (t[B] - t[A]))
            o = np.concatenate(o) * s; hi[k], lo[k] = o.max(), -o.min()
        near[f] = at, hi, lo, l * s
    for i, f in enumerate(F):
        a, d, up, l = h.ax[f]; L = h.tip[f] - h.cut[f]; at, hi, lo, e = near[f]; full = np.interp(u, TAPER, T[back[f]]["taper"]) * h.palm; room = []      # hi は小指の側、lo は人差し指の側
        for g, sg in ((F[i + 1] if i < 3 else None, 1), (F[i - 1] if i else None, -1)): room.append(np.full(len(u), np.inf) if g is None else (np.abs(X(g, at + (a - h.ax[g][0]) @ h.y) - X(f, at)) * full / (full + np.interp(u, TAPER, T[back[g]]["taper"]) * h.palm) - gap * h.palm / 2))
        fade = 1 - ramp(u, .34, .58); Hi, Lo = (np.minimum(full / 2, r) for r in room); Hi, Lo = (hi if i == 3 else Hi), (lo if i == 0 else Lo)
        if i == 0: Hi = np.minimum(full - lo, room[0])
        if i == 3: Lo = np.minimum(full - hi, room[1])
        kh, kl = (1 + (np.maximum(A / B, .9) - 1) * fade * grade for A, B in ((Hi, hi), (Lo, lo))); t, x, z = ((V - a) @ v for v in (d, e, up)); v = (t - h.cut[f]) / L; k = np.where(x > 0, np.interp(v, u, kh), np.interp(v, u, kl)); own = ramp(h.w[f] - (all_ - h.w[f]), -.10, .15) * (h.w["Thumb"] < .1) * ramp(t - h.cut[f], -.0012, .0022); D += ((x * (k - 1)) * own)[:, None] * e
    p.V = V + D


def valleys(b, side, times=26):
    """甲の側の、指と指の間の谷をなだらかにする。付け根を太らせると谷が狭くなり、面の角が影になって出る"""
    from scipy.sparse import coo_matrix
    p = b.face; h = Hand(b, side); g = p.weld if p.weld is not None else np.arange(len(p.V)); m = g.max() + 1; first = np.unique(g, return_index=True)[1]; Q = p.V[first].astype(float); T = g[p.T]; F = ("Index", "Middle", "Ring", "Little"); w = np.zeros(m); k = h.palm / .0536
    for a, c in zip(F, F[1:]): O = (h.ax[a][0] + h.ax[c][0]) / 2; O = O + h.y * ((h.root - O) @ h.y + h.web[a, c] - .0035 * k); q = Q - O; w = np.maximum(w, np.exp(-((q @ h.x) / (.0052 * k)) ** 2 - ((q @ h.y) / (.0060 * k)) ** 2) * ramp(q @ h.z, -.002 * k, .002 * k))
    on = np.flatnonzero(w > .02); e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); e = np.unique(np.sort(e[np.isin(e, on).any(1)], 1), axis=0); e = np.r_[e, e[:, ::-1]]; A = coo_matrix((np.ones(len(e)), e.T), (m, m)).tocsr()[on]; deg = np.asarray(A.sum(1)); P = Q.copy()
    for i in range(times): P[on] += (.62 if i % 2 == 0 else -.60) * w[on][:, None] * (A @ P / deg - P[on])      # 縮まない、行きと戻りのならし
    p.V = p.V + (P - Q)[g]


def rim(b, side, soft=.10):
    """人差し指と小指の外側を、手のひらの縁から指の途中まで、ひと続きのなめらかな線にする。長さや太さを場所ごとに変えたあとに残る、付け根の小さな段を消す。soft は、ならす幅（手のひらの幅に対する割合）"""
    p = b.face; h = Hand(b, side); V = p.V.astype(float); all_ = h.palm_w + sum(h.w.values()); T = p.T[(all_[p.T] > .5).all(1) & (h.w["Thumb"][p.T] < .5).all(1)]; D = np.zeros_like(V)
    for f, sg, back in (("Index", -1., .30), ("Little", 1., .55)):      # 人差し指の側は、親指との股より先だけ
        a, d, up, _ = h.ax[f]; e = unit(h.x - d * (h.x @ d)); e = e * np.sign(e @ (h.ax["Little"][0] - h.ax["Index"][0])) * sg; L = h.tip[f] - h.cut[f]; t, x = (V - a) @ d, (V - a) @ e; at = np.linspace(h.cut[f] - back * L, h.cut[f] + .80 * L, 70); w = []
        for c in at:
            o = []
            for m, n in ((0, 1), (1, 2), (2, 0)): A, B = T[:, m], T[:, n]; q = (t[A] - c) * (t[B] - c) < 0; A, B = A[q], B[q]; o.append(x[A] + (x[B] - x[A]) * (c - t[A]) / (t[B] - t[A]))
            w.append(np.concatenate(o).max())
        w = np.array(w); step = at[1] - at[0]; g = np.exp(-.5 * ((at[:, None] - at) / (soft * h.palm)) ** 2); Q = np.stack([np.stack([np.ones(len(at)), at - c], 1) for c in at]); fair = np.array([np.linalg.lstsq(q * np.sqrt(k)[:, None], w * np.sqrt(k), rcond=None)[0][0] for q, k in zip(Q, g)])      # 場所ごとに直線を当てる（端で縮まない）
        u = (at - h.cut[f]) / L; k = 1 + (fair / w - 1) * ramp(u, -.9 * back, -.45 * back) * (1 - ramp(u, .45, .75)); on = (x > 0) & (t > at[0]) & (t < at[-1]) & (h.w["Thumb"] < .5); far = x / np.interp(t, at, w); own = np.clip((all_ - sum(h.w[n] for n in h.w if n != f)) * 1.5 - .25, 0, 1) * ramp(far, .15, .75) * (1 - ramp(far, 1.08, 1.3)); D += (x * (np.interp(t, at, k) - 1) * own * on)[:, None] * e
    p.V = V + D


def unit_normals(p):
    from ..core.geom import normals, weld
    return normals(p.V, p.T, p.weld if p.weld is not None else weld(p.V, 1e-6))


def blush(b, q):
    """指先・節の赤み（点の色）。アニメ調の肌はほぼ1色なので、指が棒に見える"""
    g = q.get("blush", 1.); p = b.face
    if not g: return
    skin = next(m for m in p.mats if m.name == "Skin.Body"); own = np.zeros(len(p.V), bool); own[p.T[p.mat == p.mats.index(skin)].ravel()] = True; col = np.ones((len(p.V), 3)) if p.col is None else np.asarray(p.col, float).copy(); k = np.zeros(len(p.V))
    for side in ("L", "R"):
        h = Hand(b, side)
        for f in NAMES.values():
            t, x, z = h.local(f, p.V.astype(float)); J = [(b.rig.H[b.rig.i[f"{f}{j}.{side}"]] - h.ax[f][0]) @ h.ax[f][1] for j in (2, 3)]; d = h.tip[f] - t; w = np.clip(h.w[f] * 1.4 - .2, 0, 1); k = np.maximum(k, w * np.maximum(.85 * (1 - ramp(d, .05 * h.palm, .34 * h.palm)), .30 * np.exp(-((t - J[0]) / .0045) ** 2) * np.clip(z / .004, 0, 1)))
    red = lin("#f6c9c0") / lin("#fce9e2"); col[own] *= (1 - (1 - red) * (k * g)[:, None])[own]; p.col = col; skin.vcol = True


def palm(b, q, folder):
    """手のひらのコマの影と線を、両手の手のひらへ写す（halo/body/tone.py と同じ描き方）"""
    from ..core import stages
    from . import tone
    maps = {}
    for side in ("L", "R"):
        # paint は縫い目の頂点を増やすため、反対側の重みは塗った後に読む。
        h = Hand(b, side)
        if h.palm not in maps:
            maps[h.palm] = stages.product("手のひらの陰", lambda name, width: _palm_map(folder, name, width),
                                         (q["sheet"], h.palm), folder)
        R, U, out = maps[h.palm]
        O = h.root + h.y * h.web["Middle", "Ring"]; row = np.abs((b.face.V - h.root) @ h.y - (min(h.web.values()) - .004)) < .003; row &= (h.palm_w + sum(h.w[f_] for f_ in ("Index", "Middle", "Ring", "Little"))) > .6; c = (b.face.V[row] - O) @ h.x; O = O + h.x * float((c.min() + c.max()) / 2); tone.paint(b, R, U, out, (O, h.x, -h.y, -h.z), dict(gain=q.get("palm", 1.), feather=[.5, .5]))


def _palm_map(folder, name, width):
    """同じ手幅の左右は読み取りとぼかしを共有する。位置合わせは片手ごとに行う。"""
    f = Path(folder) / "design" / name
    if not f.with_suffix(".json").is_file():
        bp = Path(folder) / "baked_steps.npz"
        if bp.is_file():
            pfx = f"hand_palm_{name}_"
            with np.load(bp, allow_pickle=False) as z:
                if pfx + "R" in z.files:
                    return (
                        z[pfx + "R"].astype(np.float64),
                        z[pfx + "U"].astype(np.float64),
                        z[pfx + "out"].astype(np.float64),
                    )
    from PIL import Image
    from scipy.ndimage import distance_transform_edt, gaussian_filter as soft
    from . import tone
    import cv2
    meta = json.loads(f.with_suffix(".json").read_text("utf8")); M = np.asarray(Image.open(f"{f}_parts.png").convert("RGB")).astype(int); A = np.asarray(Image.open(f.with_suffix(".png")).convert("RGB").resize((M.shape[1], M.shape[0]), 1)); n = meta["cols"]; W, H = M.shape[1] // n, M.shape[0] // -(-len(meta["cams"]) // n); i = meta["read"]["fingers"]; cut = (slice(i // n * H, i // n * H + H), slice(i % n * W, i % n * W + W)); A, M = A[cut], M[cut]
    if meta["cams"][i].get("flip"): A, M = A[:, ::-1], M[:, ::-1]
    is_ = lambda k: np.abs(M - tone._rgb(meta["regions"][k]["color"][0])).max(2) < 60; own = is_("手のひら・甲"); skin = own | np.any([is_(k) for k in NAMES], 0); y = np.flatnonzero(own.any(1)); wide = np.array([np.ptp(np.flatnonzero(own[v])) + 1 for v in y]); band = slice(int(len(y) * .65), int(len(y) * .88)); px = float(np.median(wide[band])) + 2 * meta["read"].get("line", 2); mid = float(np.median([np.flatnonzero(own[v]).mean() for v in y[band]])); up_ = [np.flatnonzero(is_(k).any(1)).min() for k in ("中指", "薬指")]; web = float(np.mean(up_)); lum = A.astype(float).mean(2); base = np.median(A[own & (lum >= np.percentile(lum[own], 70))], 0)
    k = width / px; R, U = np.arange(-.70, .90, tone.STEP / width) * width, np.arange(-.24, 1.26, tone.STEP / width) * width; X, Y = np.meshgrid(R / k + mid, web - U / k); at = lambda x, how: cv2.remap(np.ascontiguousarray(x), X.astype(np.float32), Y.astype(np.float32), how, borderMode=cv2.BORDER_REPLICATE); C, on = at(A.astype(np.float32), cv2.INTER_AREA).astype(float), at(skin.astype(np.uint8), cv2.INTER_NEAREST) > 0; d = distance_transform_edt(np.pad(on, 1, constant_values=True))[1:-1, 1:-1] * tone.STEP; w = np.clip((d - .0022) / .0015, 0, 1); L = np.clip(tone._lin(C) / tone._lin(base), .05, 1.); out, got = np.zeros_like(L), np.zeros(w.shape)
    for s in (1.2, 4, 10, 30):
        g = soft(w, s); v = np.stack([soft(L[..., c] * w, s) for c in range(3)], 2) / np.maximum(g, 1e-6)[..., None]; t = np.clip(g / .25, 0, 1) * (1 - got); out += v * t[..., None]; got += t
    out = np.where(got[..., None] > 1e-3, out / np.maximum(got, 1e-6)[..., None], 1.); fade = ramp(U / width, -.10, .02) * (1 - ramp(U / width, .66, 1.02)); out = 1 + (out - 1) * fade[:, None, None]
    return R, U, out


def apply(b, q, folder):
    if "sheet" not in q:      # 絵が無いとき：親指の長さだけを、人の手の目安にそろえる
        for side in ("L", "R"): h = Hand(b, side); thumb(b, side, THUMB * (h.tip["Index"] - h.cut["Index"]) / h.palm, grade=q.get("thumb", 1.))
        return None
    from ..core import stages
    ref = stages.product("手の設定画", lambda name: read(folder, name), (q["sheet"],), folder)
    shape(b, q, ref)
    return ref
