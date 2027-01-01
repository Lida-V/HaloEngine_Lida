# Copyright (c) 2026 Lida
"""爪を作る。指先の肌に爪の床と、まわりの肉（甘皮）の縁を作り、丸みのある板を1枚ずつ載せる（form.json の "hand" の "nails"）。

{"hand": {"sheet": "hand8", "nails": {"shape": "oval", "over": 0.7}}}      true と書くと、すべて既定。false で付けない
  shape   先の形：oval（既定）・round・square・almond・point
  wide    指の幅に対する爪の幅（絵のシートがあれば絵から。無ければ .62。親指は .70）
  long    爪の幅に対する長さ（絵から。無ければ 1.6。親指は 1.5）
  over    指先の肌から出す長さ mm（既定 .7）
  arch    横の丸み。1 で指の丸みと同じ（既定 1.1）
  thick   板の厚み mm（既定 .38）
  fold    まわりの肉の高さ mm（既定 .24。0 で盛らない）
  lift    指先を甲の側へ寄せる量。指の厚みに対する割合（既定 .16）。横から見て、爪の線がまっすぐ先へ抜け、指の腹が丸く受ける形になる
  color   色 "#rrggbb"（無ければ絵の爪の色、絵も無ければ肌を少し赤くした色）
  art     デザイン："angel"・"bloom"・"crystal" か、指ごとの柄の表（nail_art.py の説明）。書くと絵と石が付き、color・white は使わない
  line    根元とわきの細い線の濃さ 0〜1（既定 1）      shine  縦の光のすじの濃さ 0〜1（既定 .7）      white  先の白い所の長さ（爪の長さに対する割合。既定 0）
爪は指先の骨だけに付く硬い板。爪の下の肌も同じ骨だけに付けるので、曲げても浮かず、刺さらない。見比べは python -m halo hand <作品>（表の「爪」と、--nails で指先の寄り）"""
import numpy as np
from ..core.geom import Fan, Material, Part, Tree, lin, normals, unit, weld
from ..core.plane import cross2

KEYS = {"shape", "wide", "long", "over", "arch", "thick", "fold", "lift", "color", "line", "shine", "white", "art"}
SHAPES = {"round": (.36, 2.2, 0.), "oval": (.52, 2., .03), "square": (.13, 4.5, 0.), "almond": (.92, 1.92, .13), "point": (1.05, 1.22, .12)}      # 先の丸みの深さ（爪の幅に対する割合）、丸みの指数、先細り
U = np.array([-1, -.985, -.93, -.80, -.64, -.48, -.32, -.16, 0, .16, .32, .48, .64, .80, .93, .985, 1.]); V = np.array([0, .025, .09, .20, .33, .46, .58, .69, .79, .87, .93, .97, .992, 1.])
nu, nv = len(U), len(V)


def validate(q):
    """設定の書き間違いを、作り始める前に知らせる"""
    if isinstance(q, bool): return
    if not isinstance(q, dict): raise ValueError("nails は true・false か、設定の辞書で書いてください")
    if set(q) - KEYS: raise ValueError(f"nails に知らない項目があります：{'・'.join(sorted(set(q) - KEYS))}（使えるのは {'・'.join(sorted(KEYS))}）")
    if q.get("shape", "oval") not in SHAPES: raise ValueError(f"爪の形 {q['shape']} はありません：{'・'.join(SHAPES)}")
    if "art" in q:
        from .nail_art import resolve
        resolve(q["art"])
    for k, lo, hi in (("wide", .3, .95), ("long", .6, 5.), ("over", 0., 20.), ("arch", .3, 2.5), ("thick", .1, 1.5), ("fold", 0., .6), ("lift", 0., .4), ("line", 0., 1.), ("shine", 0., 1.), ("white", 0., .6)):
        if k in q and not (isinstance(q[k], (int, float)) and lo <= q[k] <= hi): raise ValueError(f"nails の {k} は {lo}〜{hi} の数で書いてください（今は {q[k]}）")


def ramp(x, a, b): t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def grid(W, L, shape):
    """板を上から見た形。(nv, nu) の s（根元から先への距離）と x（横）。根元は浅い丸、わきはほぼまっすぐ"""
    deep, p, slim = SHAPES[shape]; round_ = lambda k, d: d * (1 - (1 - np.minimum(np.abs(U), 1) ** k) ** (1 / k)); a, e = round_(2.1, .46 * W), L - round_(p, min(deep * W, .72 * L)); s = a + V[:, None] * (e - a); r = s / L
    return s, U * W / 2 * (1 - .09 * (1 - r) ** 2 - slim * ramp(r, .35, 1.))


def outline(s, x):
    """縁の点を一周ぶん。[(s, x)]"""
    r = lambda A: np.concatenate([A[0], A[1:, -1], A[-1, -2::-1], A[-2:0:-1, 0]]); return np.stack([r(s), r(x)], 1)


def far(poly, Q, foot=False):
    """縁からの距離（内側は負）。foot を真にすると、縁の上のいちばん近い点も返す"""
    A, B = poly, np.roll(poly, -1, 0); d = B - A; k = np.clip(((Q[:, None] - A) * d).sum(2) / np.maximum((d * d).sum(1), 1e-18), 0, 1); F = A + k[..., None] * d; g = np.linalg.norm(Q[:, None] - F, axis=2); at = g.argmin(1); g = g.min(1); x, y = Q.T; c = (A[:, 1] > y[:, None]) != (B[:, 1] > y[:, None])
    with np.errstate(divide="ignore", invalid="ignore"): h = x[:, None] < A[:, 0] + (y[:, None] - A[:, 1]) * d[:, 0] / d[:, 1]
    g = np.where((c & h).sum(1) % 2 == 1, -g, g); return (g, F[np.arange(len(Q)), at]) if foot else g


def sizes(ref=None):
    """{指: (指の幅に対する爪の幅, 爪の幅に対する長さ)}。4本の指は、いちばん正面を向いた爪（指の幅に対していちばん細く見えるもの）の値にそろえる。斜めの爪は幅が広く読める。そろえると、左右に残る肌の幅が指ごとにそろう"""
    from .hand_form import NAMES
    o = {f: (.70, 1.5) if f == "Thumb" else (.62, 1.6) for f in NAMES.values()}
    if ref is None: return o
    r = {}
    for n, f in NAMES.items():
        if ref["指"][n].get("nail_fit"): r[f] = ref["指"][n]["nail_fit"]
    four = [r[f] for f in ("Index", "Middle", "Ring", "Little") if f in r]; m = min(four) if four else o["Index"]; return {f: r.get(f, o[f]) if f == "Thumb" else m for f in o}


def frame(h, f, size):
    """爪を置く座標。o 根元の中心の下（指の軸の上）、d 先の向き、l 横、up 甲の向き、W 幅、L 長さ、root 根元の軸の位置"""
    a, d, up, l = h.ax[f]; wide, long = size
    section = h._section(f)
    W = .5 * float(h._width(f, .012, section)[0, 0])
    for _ in range(6): W = .5 * W + .5 * wide * float(h._width(f, .5 * long * W, section)[0, 0])
    L = W * long; g = np.array([.3, .5, .7, .9, 1.1]) * L; k, m = np.polyfit(h.tip[f] - g, h.span(f, g).mean(1), 1); return dict(thumb=h.ax["Index"][0] - h.ax["Little"][0], a=a, d=d, l=l, up=up, W=W, L=L, mid=lambda v: k * v + m)


def split_tips(b, side, sizes_):
    """指先の面を、四角のまま半分に割る（爪のまわりの縁を作るため）"""
    from ..modeling import pair_triangles, split_quads
    from .hand_form import Hand, NAMES
    p = b.face; h = Hand(b, side); f = np.asarray(p.quads, np.int64) if p.quads is not None and np.shape(p.quads)[-1] == 4 else pair_triangles(p.T, p.mat)[0]; q = f[:, 3] >= 0; on = np.zeros(len(f), bool)
    for n in NAMES.values(): c = frame(h, n, sizes_[n]); t = h.local(n, p.V.astype(float))[0]; on |= (h.w[n][f] > .6).all(1) & (t[f].min(1) > h.tip[n] - 1.45 * c["L"])
    r = split_quads(p.V, f, on & q, p.weld)
    if r is None: return
    at = np.r_[0, np.cumsum(np.where(q, 2, 1))[:-1]]
    # split_quads は元頂点を順番通りに残す。補間は追加された点だけでよい。
    added = r.blend[len(p.V):]
    def mix(x):
        if x is None: return None
        x = np.asarray(x, float)
        return np.concatenate((x, added @ x))
    for k in ("uv", "col", "ink", "ridge", "Nk", "wind", "solid_xyz"): setattr(p, k, mix(getattr(p, k)))
    N = mix(p.N); p.N = None if N is None else unit(N); p.mat = np.asarray(p.mat)[at][r.source]; p.W = {k: mix(x) for k, x in p.W.items()}; p.keys = {k: mix(x) for k, x in p.keys.items()}; p.V, p.T, p.quads, p.weld = r.vertices, r.triangles, r.faces, r.weld
    if hasattr(p, "faces"): p.faces = p.quads


def snap(g, foot, Q, T, least):
    """縁をまたぐ辺ごとに、近い方の点を縁の上へ動かす。[点の番号], [行き先 (s, x)]。面の角が縁をまたいで、ぎざぎざに見えるのを防ぐ"""
    e = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0); e = e[(g[e[:, 0]] < 0) != (g[e[:, 1]] < 0)]; e = e[(np.abs(g[e]) < 5).all(1)]; done, near_ = {}, {}
    for a, c in e: near_.setdefault(a, []).append(c); near_.setdefault(c, []).append(a)
    size = lambda P: cross2(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); A = size(Q); never = set()
    for _ in range(12):      # 動かすと面が折り返す・つぶれる点は外して、その辺の反対の端で選び直す
        done = {}
        for v in sorted(near_, key=lambda v: abs(g[v])):
            if v in never or all(n in done for n in near_[v]) or any(np.linalg.norm(done[n] - foot[v]) < least for n in near_[v] if n in done): continue
            done[v] = foot[v]
        P = Q.copy(); k = np.array(list(done), int); P[k] = np.array([done[v] for v in k]).reshape(-1, 2); t = T[np.isin(T, k).any(1) & (size(P) * np.sign(A) < .06 * np.abs(A))]
        out = {max((v for v in f if v in done), key=lambda v: np.linalg.norm(done[v] - Q[v])) for f in t}
        if not out: break
        never |= out
    done = {} if out else done
    k = np.array(list(done), int); return k, np.array([done[v] for v in k]).reshape(-1, 2)


def settle(b, side, f, q, size, tree=None):
    """指1本：指先を甲へ寄せ、爪の床と縁の肉を作り、爪の下の肌を指先の骨だけに付ける。戻り値は板の (nv, nu, 3) の上の面と下の面"""
    from .hand_form import Hand
    p = b.face; h = Hand(b, side); c = frame(h, f, size); a, d, l, up, W, L = (c[k] for k in ("a", "d", "l", "up", "W", "L")); mm = h.palm / .0536 * .001; X = p.V.astype(float); t, x, z = h.local(f, X); own = np.clip(h.w[f] * 2 - .6, 0, 1); dist = h.tip[f] - t
    deep = h.width(f, L)[0, 1]; z = z + own * q["lift"] * deep * np.clip(1 - dist / (1.7 * L), 0, 1.1) ** 2; X = X + ((z - h.local(f, X)[2])[:, None]) * up
    root = h.tip[f] + q["over"] * mm - L; B = L - max(q["over"] - .7, 0) * mm; s, u = grid(W, L, q["shape"]); e = np.linspace(.0, 1.1, 40) * L; half = np.array([np.max(np.abs(u[:, -1])[np.abs(s[:, -1] - v) < .04 * L], initial=0) if s[0, -1] <= v <= s[-1, -1] else np.interp(v, s[-1, nu // 2:][::-1], u[-1, nu // 2:][::-1]) if v > s[-1, -1] else 0. for v in e]); have = h.width(f, np.maximum(h.tip[f] - root - e, .0004))[:, 0] / 2; k = np.maximum((half + (.38 - .55 * ramp(e, .70 * B, .96 * B)) * mm) / np.maximum(have, 1e-4), 1.) * (e > .3 * B) + (e <= .3 * B); k = 1 + (k - 1) * (1 - ramp(q["over"], .7, 1.8) * ramp(e, .50 * (L - q["over"] * mm), .92 * (L - q["over"] * mm))); k = np.convolve(np.pad(k, 3, mode="edge"), np.ones(7) / 7, "valid"); m0 = c["mid"](t); X = X + ((x - m0) * (np.interp(t - root, e, np.minimum(k, 1.9)) - 1) * own)[:, None] * l; x = h.local(f, X)[1]
    near = (own > .3) & (dist < 1.6 * L); T = p.T[near[p.T].all(1)]; tr = Tree(X, T); at = lambda s_, u_: a + (root + s_)[..., None] * d + (c["mid"](root + s_) + u_)[..., None] * l
    # 肌の面に、縦は2次・横は丸みの面を当てる
    S, Y = np.meshgrid(np.linspace(-.06, .80, 16) * B, np.linspace(-.44, .44, 11) * W); D = tr.ray((at(S, Y) + up * .03).reshape(-1, 3), np.tile(-up, (S.size, 1)) + 0., .06)[0]; H = .03 - D; k = np.isfinite(H); S, Y, H = S.ravel()[k], Y.ravel()[k], H[k]; m = np.linalg.lstsq(np.stack([np.ones(len(S)), S, S * S, Y * Y, Y * Y * S, Y], 1), H, rcond=None)[0]
    def top(s_, u_):      # 板の上の面の高さ。肌の無い先は、.8 の所の傾きのまま伸ばす
        e = .72 * B; v = np.minimum(s_, e); g = m[1] + 2 * m[2] * e; return m[0] + m[1] * v + min(m[2], 0.) * v * v + (max(g, -.75) if m[2] <= 0 else m[1]) * (s_ - v) + q["arch"] * (m[3] + m[4] * v) * u_ * u_ + m[5] * u_ + .16 * mm
    edge = outline(s, u); th = q["thick"] * mm; Q = np.stack([t - root, x - c["mid"](t)], 1); weld_ = p.weld if p.weld is not None else weld(X, 1e-6); fan = Fan(p.T, weld_)
    # 縁に揃える点には、縫い目を挟んで同じ位置の点も含める。
    groups = np.zeros(fan.n, bool)
    groups[weld_[near]] = True
    active = np.flatnonzero(groups[weld_])
    rise = np.zeros(len(X))
    rise[active] = fan.normals(active, X)[0] @ up
    face = near & (rise > -.25); open_ = ramp(rise, .02, .34); g, foot = np.full(len(X), 9.), np.zeros((len(X), 2)); g[face], foot[face] = far(edge, Q[face], True)
    first = np.unique(weld_, return_index=True)[1]; k, to = snap(g[first], foot[first], Q[first], weld_[T], .16 * mm); move = np.zeros((len(first), 2)); move[k] = to - Q[first][k]; line = np.zeros(len(first), bool); line[k] = True; move, line = move[weld_], line[weld_] & (Q[:, 0] < .80 * B); hug = (1 - ramp(Q[:, 0], .60 * B, .80 * B)) * line * open_; move = move * hug[:, None]; Q = Q + move; X = X + move[:, :1] * d + move[:, 1:] * l; g = np.where(line, g * (1 - hug), g); z = (X - a) @ up
    # 肉の盛り上げと骨の固定には own が掛かる。
    active = np.flatnonzero(own)
    N = np.zeros_like(X)
    N[active] = fan.normals(active, X)[0]
    ztop = top(Q[:, 0], Q[:, 1]); free = ramp(Q[:, 0], .62 * B, .82 * B); inside = face & (g < 0); dz = np.where(inside, ztop - th - .06 * mm - z, 0.); dz = np.where(dz > 0, dz * (1 - free) * open_, dz); under = np.minimum(ztop - th - .06 * mm + 1.3 * np.maximum(g, 0) - z, 0) * free * (1 - ramp(g, 1.2 * mm, 2.4 * mm)) * face; dz = np.where(inside, dz, _soft(np.where(inside, dz, under), X, T, weld_, 5)); dz = dz + hug * (ztop - .42 * th - z - dz); out = dz[:, None] * up      # 床は板の下、縁の点は板のわきの途中。爪が指を離れる所では、縁へそろえるのを少しずつやめる（急にやめると、そこの細い面が折れて黒い点になる）。指の横の壁の点は、真上から見て縁に重なっていても引き上げない
    if q["fold"]: lip = q["fold"] * mm * np.exp(-((g - .42 * mm) / (.72 * mm)) ** 2) * (g > 0) * (1 - ramp(Q[:, 0], .50 * B, .86 * B)) * face; lip = _soft(lip, X, T, weld_, 3); out += (lip * own)[:, None] * N
    p.V = X + out; soft = 1 - (1 - ramp(g, .05 * mm, .6 * mm)) * (1 - ramp(Q[:, 0], .78 * B, .95 * B)) * face; p.ink = soft * (1. if p.ink is None else np.asarray(p.ink, float))      # 縁の溝に、肌の輪郭線が黒い点で出ないようにする
    # 爪の下を、指先の骨に固く付ける。甲のまわりへは3mmほど、腹の側へは爪の長さの6割ほどかけて戻す（指の先は、面が急に回り込むので、腹まで一緒に固く動かす）
    hold = own * np.maximum(near * ramp(N @ up, -.05, .55) * (1 - ramp(g, .2 * mm, 3.2 * mm)), ramp(t, root + .20 * B, root + .85 * B)); bone = f"{f}3.{side}"
    # split_tips 後でも、呼び出し側で重みを共有している場合がある。
    moving = np.flatnonzero(hold)
    for n, weights in p.W.items():
        values = weights[moving]
        if n != bone and not values.any() and weights.dtype == hold.dtype: continue
        updated = weights.astype(np.result_type(weights, hold))
        updated[moving] = values * (1 - hold[moving]) + (hold[moving] if n == bone else 0.)
        p.W[n] = updated
    # 曲げの補正は指先を丸ごと動かす。消すと境目の面が2倍に伸びるので、爪の下の動きを「ずれ＋回り」にまとめ、板も肌も同じだけ動かす
    k = np.flatnonzero(inside & (hold > .5)); c["keys"] = {}
    if len(k):
        o = p.V[k].mean(0); arm = lambda v: np.concatenate([np.tile(np.eye(3), (len(v), 1, 1)), _cross(v - o)], 2); A = arm(p.V[k]).reshape(-1, 6)
        for n, K in list(p.keys.items()):
            if np.abs(np.asarray(K)[k].astype(float)).max() < 2e-6: continue
            K = np.asarray(K, float)
            m6 = np.linalg.lstsq(A, K[k].ravel(), rcond=None)[0]; h_ = np.flatnonzero(hold > 1e-4); K = K.copy(); K[h_] += hold[h_, None] * (arm(p.V[h_]) @ m6 - K[h_]); p.keys[n] = K; c["keys"][n] = lambda v, m6=m6: arm(v) @ m6
    e = -far(edge, np.stack([s.ravel(), u.ravel()], 1)).reshape(s.shape); P = at(s, u) + (top(s, u) - .5 * th * np.exp(-np.maximum(e, 0) / (.16 * mm)))[..., None] * up; c["on"] = lambda s_, u_: at(s_, u_) + top(s_, u_)[..., None] * up; c["on"].up, c["on"].hand = up, float(np.sign(np.cross(l, d) @ up)); c["su"] = s, u; return P, at(s, u) + (top(s, u) - th)[..., None] * up, c


def _cross(v):
    """回りの量 w を掛けると w×v になる行列 (n,3,3)"""
    o = np.zeros(len(v)); return np.stack([np.stack([o, v[:, 2], -v[:, 1]], 1), np.stack([-v[:, 2], o, v[:, 0]], 1), np.stack([v[:, 1], -v[:, 0], o], 1)], 1)


def _soft(v, X, T, g, times):
    """点の値を、つながりでならす"""
    e = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1), axis=0); e = g[np.r_[e, e[:, ::-1]]]; n = g.max() + 1; w = np.zeros(n); w[g] = v; c = np.bincount(e[:, 0], minlength=n)
    for _ in range(times): w = np.where(c > 0, .5 * w + .5 * np.bincount(e[:, 0], w[e[:, 1]], n) / np.maximum(c, 1), w)
    return w[g]


def apply(b, q=True, ref=None):
    """爪10枚を1つの部品 Body_Nails にする。q は nails の設定（true なら既定）、ref は hand_form.read の結果"""
    from .hand_form import NAMES
    validate(q); q = {} if q is True else dict(q); given = sizes(ref); size = {f: (q["wide"] * (1.13 if f == "Thumb" else 1) if "wide" in q else w, q.get("long", g)) for f, (w, g) in given.items()}; q = {**dict(shape="oval", over=.7, arch=1.1, thick=.38, fold=.24, lift=.16, line=1., shine=.7, white=0.), **q}; p = b.face
    for side in ("L", "R"): split_tips(b, side, size)
    from ..core import stages
    skin = next(m for m in p.mats if m.name.startswith("Skin.Body") or m.role == "skin")
    base, tone = _tone(p, skin, q, ref)
    if p.weld is None:
        # 溶接表が無いときは各指を動かした後の位置で縫い目を検出する。
        o, gems = _plates(b, q, size, base, tone, skin.role)
    else:
        ids, mesh = _hand_mesh(p)
        rig = b.rig
        o, gems, edits = stages.product("指先と爪", _local_plates,
                                        (mesh, rig.i, rig.H, rig.T, q, size, base, tone, skin.role))
        _restore(p, ids, edits)
    if p.N is not None:
        k = sum(p.W[n] for n in o.W) > .02
        p.N = np.where(k[:, None], normals(p.V, p.T, p.weld if p.weld is not None else weld(p.V, 1e-6)), p.N)
    m = o.mats[0]
    for k in ("ink_color", "shade", "receive", "rim"):
        if getattr(skin, k, None) is not None: setattr(m, k, getattr(skin, k))
    b.parts["Body_Nails"] = o; b.roles["Body_Nails"] = "nail"; b.parts.pop("Body_NailGems", None)
    if gems is not None: b.parts["Body_NailGems"] = gems
    return o


def _hand_mesh(p):
    """手の骨が効く点、縫い目の反対側と、法線を決める隣接面。元の面順と点順を保つ。"""
    from .hand_form import NAMES
    bones = {f"{f}{j}.{side}" for f in NAMES.values() for j in (1, 2, 3) for side in "LR"}
    bones.update(("Hand.L", "Hand.R"))
    active = np.zeros(len(p.V), bool)
    for n in bones.intersection(p.W):
        active |= p.W[n] != 0
    groups = np.zeros(p.weld.max() + 1, bool)
    groups[p.weld[active]] = True
    keep = groups[p.weld]
    faces = p.T[keep[p.T].any(1)]
    keep[faces] = True
    ids = np.flatnonzero(keep)
    index = np.empty(len(p.V), int)
    index[ids] = np.arange(len(ids))
    weld_ = np.unique(p.weld[ids], return_inverse=True)[1].ravel()
    # 補正の並びも鍵に含める。指先が動かない表情などの配列は保存しない。
    keys = [(n, x) for n, v in p.keys.items() if (x := v[ids]).any()]
    weights = [(n, v[ids]) for n, v in p.W.items()]
    return ids, (p.V[ids], index[faces], weld_, None if p.ink is None else p.ink[ids], weights, keys)


def _local_plates(mesh, indices, heads, tails, q, size, base, tone, role):
    from types import SimpleNamespace
    V_, T, groups, ink, weights, keys = mesh
    p = SimpleNamespace(V=V_, T=T, weld=groups, ink=ink, W=dict(weights), keys=dict(keys))
    b = SimpleNamespace(face=p, rig=SimpleNamespace(i=indices, H=heads, T=tails))
    o, gems = _plates(b, q, size, base, tone, role)
    changed = lambda items, now: {n: now[n] for n, v in items if now[n] is not v}
    return o, gems, (p.V, p.ink, changed(weights, p.W), changed(keys, p.keys))


def _restore(p, ids, edits):
    V_, ink, weights, keys = edits
    def merge(full, local):
        result = np.asarray(full).astype(local.dtype)
        result[ids] = local
        return result
    p.V = merge(p.V, V_)
    p.ink = merge(np.ones(len(p.V)) if p.ink is None else p.ink, ink)
    for n, v in weights.items(): p.W[n] = merge(p.W[n], v)
    for n, v in keys.items(): p.keys[n] = merge(p.keys[n], v)


def _plates(b, q, size, base, tone, role):
    from .hand_form import NAMES
    Vs, Ts, Cs, Is, W, Ks, plates = [], [], [], [], {}, {}, []; G = np.arange(nu * nv).reshape(nv, nu); q0 = np.stack([G[:-1, :-1], G[:-1, 1:], G[1:, 1:], G[1:, :-1]], -1).reshape(-1, 4); r = np.concatenate([G[0], G[1:, -1], G[-1, -2::-1], G[-2:0:-1, 0]]); n = np.roll(r, -1); quad = np.concatenate([q0, q0[:, ::-1] + nu * nv, np.stack([n, r, r + nu * nv, n + nu * nv], 1)])
    uu, vv = np.meshgrid(U, V); side_ = np.maximum(ramp(np.abs(uu), .93, .985), 1 - ramp(vv, .025, .09)); line = np.maximum(side_ * (1 - .55 * ramp(vv, .80, 1.)), .30 * ramp(vv, .97, .992)) * q["line"]; shine = q["shine"] * np.exp(-((uu - .34) / .20) ** 2) * ramp(vv, .14, .34) * (1 - ramp(vv, .62, .86)); C = 1 + (np.array([.50, .30, .30]) - 1) * line[..., None]; back = np.ones_like(C) * [1., .97, .97]; C = C * (1 + (tone - 1) * shine[..., None]) * (1 - np.array([0, .05, .05]) * ramp(vv, .45, 1.)[..., None])
    if q["white"]: C = np.where((vv > 1 - q["white"])[..., None], C * lin("#fff4ef") / base, C)
    ink = np.maximum(ramp(vv, .60, .90), ramp(1 - np.abs(uu), .10, .45) * ramp(vv, .02, .20))      # 輪郭線：正面から見た縁には出さず、横から見た背と、先の縁にだけ出す
    for side in ("L", "R"):
        for f in NAMES.values():
            P, Q, c = settle(b, side, f, q, size[f]); X = np.concatenate([P.reshape(-1, 3), Q.reshape(-1, 3)]); F = quad; k = sum(map(len, Vs))
            if np.cross(X[F[0, 1]] - X[F[0, 0]], X[F[0, 2]] - X[F[0, 0]]) @ c["up"] < 0: F = F[:, ::-1]
            Vs.append(X); Ts.append(F[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3) + k); Cs += [(C if c["l"] @ c["thumb"] > 0 else C[:, ::-1]).reshape(-1, 3), back.reshape(-1, 3)]; Is.append(np.tile(ink.ravel(), 2)); W[f"{f}3.{side}"] = k; plates.append((f, side, k, *c["su"], c["L"], c["W"], float(np.sign(c["l"] @ c["thumb"])), c["on"], c["keys"]))
            for n_, fn in c["keys"].items(): Ks.setdefault(n_, []).append((k, fn(X)))
    X = np.concatenate(Vs); m = Material("Body_Nails", tuple(base), role, gloss=.35, ink=.6)
    m.kind, m.vcol = "nail", True; w = {}
    for n, k in W.items(): w[n] = np.zeros(len(X)); w[n][k:k + 2 * nu * nv] = 1.
    o = Part("Body_Nails", X, np.concatenate(Ts), [m], uv=np.zeros((len(X), 2)), col=np.concatenate(Cs), ink=np.concatenate(Is), W=w); o.grid = (nv, nu); o.size = size
    for n, L_ in Ks.items():
        K = np.zeros_like(X)
        for k, v in L_: K[k:k + len(v)] = v
        o.keys[n] = K
    gems = None
    if q.get("art"):
        from .nail_art import dress
        gems = dress(o, plates, q["art"])
    return o, gems


def _tone(p, skin, q, ref):
    """爪の色と、光のすじの色の倍率（どちらも線形）。肌に絵が貼ってあるときは、指の肌が指す画素を掛けた色から決める"""
    base = np.array(skin.color[:3], float); enc = lambda v: np.where(v <= .0031308, v * 12.92, 1.055 * np.maximum(v, 0) ** (1 / 2.4) - .055); dec = lambda v: np.where(v <= .04045, v / 12.92, ((v + .055) / 1.055) ** 2.4)
    if skin.texture is not None: at = np.asarray(p.uv)[p.T[p.mat == p.mats.index(skin)][0, 0]] % 1; h, w = skin.texture.shape[:2]; base = base * dec(np.asarray(skin.texture)[int(at[1] * h) % h, int(at[0] * w) % w, :3] / 255.)
    c = lin(q["color"]) if q.get("color") else dec(np.clip(enc(base) * (.25 + .75 * np.array(ref["色"]["爪"]) / np.maximum(ref["色"]["肌"], 1) if ref else np.array([.97, .87, .87])), 0, 1)); return np.asarray(c, float)[:3], np.clip(dec(np.clip(enc(c) * .35 + .65, 0, 1)) / np.maximum(c, 1e-3), 1, 3)


def check(b):
    """爪ごとの具合。[{指, 幅（指の幅に対する）, 長さ（幅に対する）, 先（先から1割の所の幅 ÷ いちばん広い所）, 出（指先から mm）, 左右（肌の余りの差 mm）, 沈み（肌より下にある割合）, 浮き（根元とわきの、板の下の面から肌まで mm）, 折れ（爪のわきに見える肌の、隣り合う面の角度の最大）}]"""
    from .hand_form import Hand, NAMES
    o = b.parts.get("Body_Nails"); r = []
    if o is None or not hasattr(o, "grid"): return r
    nv_, nu_ = o.grid; p = b.face; back = {v: k for k, v in NAMES.items()}; tr = Tree(p.V, p.T); cover = Tree(o.V.astype(float), o.T)
    for side in ("L", "R"):
        h = Hand(b, side)
        for f in NAMES.values():
            k = int(np.argmax(o.W[f"{f}3.{side}"] > .5)); X = o.V[k:k + 2 * nv_ * nu_].astype(float); a, d, up, l = h.ax[f]; t, x, z = h.local(f, X); P = X[:nv_ * nu_].reshape(nv_, nu_, 3); tt, xx = t[:nv_ * nu_].reshape(nv_, nu_), x[:nv_ * nu_].reshape(nv_, nu_); L, W = tt.max() - tt.min(), np.ptp(xx, 1).max(); e = np.stack([tt[:, -1], xx[:, -1]]), np.stack([tt[:, 0], xx[:, 0]])
            row = lambda c: np.ptp([v for i, j in _cuts(tt, xx, c) for v in (i, j)]) if _cuts(tt, xx, c) else 0.; t0 = tt.max() - .5 * L; s = h.span(f, h.tip[f] - t0)[0]; c = np.mean([xx[nv_ // 2].max(), xx[nv_ // 2].min()]); sk = _drop(tr, P[2:-3, 3:-3].reshape(-1, 3), up); low = X[nv_ * nu_:].reshape(nv_, nu_, 3); rim = np.concatenate([low[0, 1:-1], low[1:nv_ // 2, 0], low[1:nv_ // 2, -1]]); fl = _drop(tr, rim, up)
            r.append(dict(指=back[f], 側=side, 幅=W / h.width(f, .5 * L)[0, 0], 長さ=L / W, 先=row(tt.max() - .1 * L) / W, 出=(tt.max() - h.tip[f]) * 1000, 左右=abs((s[1] - c) - (c - s[0])) * 1000, 沈み=float((sk < 0).mean()), 浮き=float(np.nanmax(fl)) * 1000, 折れ=_bent(h, f, p, cover)))
    return r


def faults(b, ref=None, size=None):
    """直す所の一覧。[{指, 側, text, by}]（by は大きさの目安。1 で気になり始める）。size は {指の骨の名前: (幅, 長さ)}"""
    from .hand_form import NAMES
    size = size or getattr(b.parts.get("Body_Nails"), "size", None) or sizes(ref); o = []
    for q in check(b):
        w, g = size[NAMES[q["指"]]]; n = f"{q['指']}の爪"
        for bad, by, text in ((q["折れ"] > 125, q["折れ"] / 100, f"{n}のわきで肌が折れている（{q['折れ']:.0f}度。黒い点に見える）"), (abs(q["幅"] - w) > .08, abs(q["幅"] - w) / .08, f"{n}の幅が合わない（指の幅の {q['幅'] * 100:.0f}%。目安 {w * 100:.0f}%）"), (abs(q["長さ"] / g - 1) > .18, abs(q["長さ"] / g - 1) / .18, f"{n}の長さが合わない（幅の {q['長さ']:.1f}倍。目安 {g:.1f}倍）"), (q["先"] < .30, .30 / max(q["先"], .05), f"{n}の先がくびれている・とがっている"), (q["沈み"] > .05, q["沈み"] / .05, f"{n}が肌に沈んでいる（面の {q['沈み'] * 100:.0f}%）"), (q["浮き"] > .25, q["浮き"] / .25, f"{n}が肌から浮いている（{q['浮き']:.1f}mm）"), (q["左右"] > .6, q["左右"] / .6, f"{n}が指の中央から寄っている（{q['左右']:.1f}mm）")):
            if bad: o.append(dict(指=q["指"], 側=q["側"], text=text, by=round(float(by), 1)))
    return o


def _cuts(tt, xx, c):
    """板の縁が、軸の位置 c を横切る所の横の位置"""
    e = outline(tt, xx); n = np.roll(e, -1, 0); k = (e[:, 0] - c) * (n[:, 0] - c) < 0; v = e[k, 1] + (n[k, 1] - e[k, 1]) * (c - e[k, 0]) / (n[k, 0] - e[k, 0]); return [(v.min(), v.max())] if len(v) > 1 else []


def _bent(h, f, p, cover):
    """爪に隠れない指先の肌で、隣り合う面がいちばん強く折れている角度。120度を超えると、わきに黒い点が出る"""
    V = p.V.astype(float); g = p.weld if p.weld is not None else weld(V, 1e-6); t = h.local(f, V)[0]; k = np.flatnonzero(((h.w[f] > .6) & (h.tip[f] - t < .11 * h.palm))[p.T].all(1))
    if len(k) < 2: return 0.
    P, T = V[p.T[k]], g[p.T[k]]; N = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); A = np.linalg.norm(N, axis=1); N /= np.maximum(A, 1e-15)[:, None]; E = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1); F = np.tile(np.arange(len(k)), 3); r = np.lexsort(E.T); E, F = E[r], F[r]; m = (E[1:] == E[:-1]).all(1); i, j = F[:-1][m], F[1:][m]; d = np.degrees(np.arccos(np.clip((N[i] * N[j]).sum(1), -1, 1))); q = (np.minimum(A[i], A[j]) > 2e-8) & (d > 60)
    if not q.any(): return float(d.max())
    C = (P[i[q]].mean(1) + P[j[q]].mean(1)) / 2; d = d[q][~np.isfinite(cover.ray(C, np.tile(h.ax[f][2], (len(C), 1)) + 0., .02)[0])]; return float(d.max(initial=60.))


def _drop(tr, X, up):
    """点から肌までの、甲の向きに測った高さ m（肌より下なら負）"""
    D = tr.ray(X + up * .02, np.tile(-up, (len(X), 1)) + 0., .06)[0]; return np.where(np.isfinite(D), D - .02, np.nan)
