# Copyright (c) 2026 Lida
"""スカートの揺れの骨。models/*.json のどれかに "sway" を書くと、腰から下がる布へ骨の列と重みを付ける。動きの計算は halo/move/sway.py が受け持つ。

"sway": [{"name": "スカート", "of": ["段1", "段2"], "with": ["腰布"], "top": 92.5, "columns": [0, 20, 40, 60, 80, 100, 125, 150, 180], "joints": 4}]
of       揺れる布の部品の名前
with     腰に付いたまま、top より下だけ布と一緒に動く部品（腰布・腰の飾り。part の元の重みに重ねる）
top      揺れ始める高さ（床から cm）。骨の列は、ここを中心に曲がる
band     腰の骨から列の骨へ移る帯の幅の半分（cm、既定 3）。帯の中心が top になる
columns  骨の列を置く向き（度。0 正面・90 本人の左・180 後ろ）。0〜180 だけ書けば、反対側へ写る。脚に押される前は細かく、後ろは粗くてよい
joints   上から裾までの節の数（どの向きも同じ数）
press    脚を前へ上げたとき、外側の段を内側の布へ寝かせる割合 0〜0.9（既定 0.5）。0 だと、重なったフリルが立ったまま持ち上がる
apart    {部品: mm}。脚を高く上げて寝かせたとき、外の段の間に残す間隔（内側から順に大きく書く）。寝かせると間隔が詰まり、下の布が上の布の前へ細かく出る所に使う。ももが45度より上がるまでは効かない
pin      {飾り: 服}。飾りのうち、揺れない服（胴着など）に載っている所を、その服に付いて動かす。書かないと、脚を上げたとき飾りだけが布と一緒に動いて服の中へ沈む
feel     揺れ方。back 形へ戻る強さ・air 空気の抵抗・wind 風の受け方・gravity 重さ・bend 1節の曲がりの上限（度）・link となりの列とそろう割合など。省くとスカートの既定

重みは部品ごとでなく、場所（腰のまわりの向きと、裾までの割合）だけで決める。重なった段・表と裏が同じ動きになるので、動いても互いに食い込まない。
骨は、いちばん内側の布に沿わせる（脚との当たりは骨の点で決まるので、外側の段に置くと脚が内側の布を抜ける）"""
import json
from pathlib import Path
import numpy as np
from ..core.geom import chain_weights
KEYS = {"name", "of", "with", "top", "band", "columns", "joints", "press", "apart", "pin", "feel", "note"}
MOST = 256      # 描画は、人物全体で256本の骨まで


class Proxy:
    """布の代わりに計算へ渡す、目の粗い面。描かない"""
    def __init__(s, name, V, T, W, outer): s.name, s.V, s.T, s.W, s.outer, s.keys, s.mats = name, V, T, W, outer, {}, []


def read(folder):
    """作品の models/*.json に書かれた sway を集める → [(ファイル名, 組)]"""
    out = []
    for f in sorted((Path(folder) / "models").glob("*.json")):
        q = json.loads(f.read_text("utf8")).get("sway")
        if q is None: continue
        if not isinstance(q, list): raise ValueError(f"{f.name}: sway は、揺らす組を並べた一覧です")
        out += [(f.name, x) for x in q]
    return out


def check(q, parts, where="sway"):
    """検査して既定値を埋めた写し"""
    from ..move.sway import FEEL_KEYS
    if not isinstance(q, dict): raise ValueError(f"{where}: sway の組は {{\"name\", \"of\", \"top\", …}} の形で書いてください")
    q = dict(q); x = set(q) - KEYS; n = q.get("name")
    if not isinstance(n, str) or not n.strip(): raise ValueError(f"{where}: sway の name を書いてください（今は {n!r}）")
    w = f"{where} sway「{n}」"
    if x: raise ValueError(f"{w}: 知らない項目 {'、'.join(sorted(x))}（使えるのは {'、'.join(sorted(KEYS))}）")
    for k in ("of", "with"):
        L = q.setdefault(k, [])
        if not isinstance(L, list) or not all(isinstance(a, str) for a in L) or k == "of" and not L: raise ValueError(f"{w}: {k} は、部品の名前を並べてください（今は {L!r}）")
        lost = [a for a in L if a not in parts]
        if lost: raise ValueError(f"{w}: {k} の部品 {'・'.join(lost)} がありません")
    both = set(q["of"]) & set(q["with"])
    if both: raise ValueError(f"{w}: {'・'.join(sorted(both))} を of と with の両方に書いています")
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v)
    q.setdefault("band", 3.)
    if not num(q.get("top")) or not 20 <= q["top"] <= 200: raise ValueError(f"{w}: top は床からの高さ cm（20〜200）です（今は {q.get('top')!r}）")
    if not num(q["band"]) or not .5 <= q["band"] <= 10: raise ValueError(f"{w}: band は 0.5〜10 cm です（今は {q['band']!r}）")
    j = q.setdefault("joints", 4)
    if isinstance(j, bool) or not isinstance(j, int) or not 2 <= j <= 8: raise ValueError(f"{w}: joints は 2〜8 の整数です（今は {j!r}）")
    if not num(q.setdefault("press", .5)) or not 0 <= q["press"] <= .9: raise ValueError(f"{w}: press は 0〜0.9 です（今は {q['press']!r}）")
    for k in ("apart", "pin"):
        d = q.setdefault(k, {}); L = q["of"] + q["with"]; lost = [a for a in d if a not in L] if isinstance(d, dict) else None
        if lost is None: raise ValueError(f"{w}: {k} は {{部品: {'mm' if k == 'apart' else '服の部品'}}} の形で書いてください（今は {d!r}）")
        if lost: raise ValueError(f"{w}: {k} の {'・'.join(lost)} は、of にも with にもありません")
        bad = [f"{a}: {v!r}" for a, v in d.items() if (not num(v) or not 0 <= v <= 20 if k == "apart" else not isinstance(v, str) or v not in parts or v in L)]
        if bad: raise ValueError(f"{w}: {k} の値が使えません（{'・'.join(bad)}）。{'0〜20 mm' if k == 'apart' else '一緒に揺れない部品の名前'} を書いてください")
    c = q.setdefault("columns", list(range(0, 181, 20)))
    if not isinstance(c, list) or len(c) < 3 or not all(num(a) and 0 <= a <= 180 for a in c) or sorted(set(c)) != c: raise ValueError(f"{w}: columns は、0〜180 の向きを小さい順に3つ以上並べてください（今は {c!r}）")
    f = q.setdefault("feel", {})
    if not isinstance(f, dict) or set(f) - set(FEEL_KEYS) or not all(num(v) and v >= 0 for v in f.values()): raise ValueError(f"{w}: feel は {'・'.join(FEEL_KEYS)} の 0 以上の数です（今は {f!r}）")
    return q


def turn(a): return (np.asarray(a, float) + 180) % 360 - 180


def around(V, C): return np.degrees(np.arctan2(V[:, 1] - C[1], V[:, 0] - C[0]))      # 腰のまわりの向き（度）


def _angles(c): return np.array(sorted({float(turn(a)) for x in c for a in (x, -x)}))


def _column(V, a, r, at, half, z0, joints):
    """向き at の布の、いちばん内側の線を、長さで等分した関節 (節+1, 2)＝（中心からの距離, 高さ）"""
    for grow in (1., 1.5, 2.2, 3.2):
        k = np.abs(turn(a - at)) < half * grow
        if k.sum() > 60: break
    z, r = V[k, 2], r[k]; end = np.percentile(z, 1.) if len(z) else z0 - .1; end = min(end, z0 - .06); Z = np.linspace(z0, end, 25); gap = (Z[0] - Z[-1]) / 24; R = np.full(25, np.nan)
    for i, h in enumerate(Z):
        m = np.abs(z - h) < max(gap, .012)
        if m.sum() > 5: R[i] = np.percentile(r[m], 20)
    ok = np.isfinite(R); R = np.interp(-Z, -Z[ok], R[ok]) if ok.any() else np.full(25, .12)
    for _ in range(3): R[1:-1] = .25 * R[:-2] + .5 * R[1:-1] + .25 * R[2:]
    d = np.r_[0, np.cumsum(np.hypot(np.diff(R), np.diff(Z)))]; t = np.linspace(0, d[-1], joints + 1); return np.c_[np.interp(t, d, R), np.interp(t, d, Z)]


class Skirt:
    """1組の骨の列と、場所から重みを引く表"""
    def __init__(s, base, q):
        s.q = q; s.C = np.r_[base.rig.H[base.rig.i["Pelvis"]][:2], 0.]; s.z0 = q["top"] / 100; s.h = q["band"] / 100; s.A = A = _angles(q["columns"]); m = q["joints"]
        V = np.concatenate([base.parts[n].V for n in q["of"]]).astype(float); a, r = around(V, s.C), np.hypot(V[:, 0] - s.C[0], V[:, 1] - s.C[1]); gap = np.abs(turn(np.roll(A, -1) - A)); half = np.minimum(gap, np.roll(gap, 1)) / 2; J = np.array([_column(V, a, r, x, w, s.z0, m) for x, w in zip(A, half)])
        s.R, s.Z = J[..., 0], J[..., 1]; u = np.radians(A)[:, None]; s.J = np.stack([s.C[0] + s.R * np.cos(u), s.C[1] + s.R * np.sin(u), s.Z], -1); s.names = [[f"Skirt_{q['name']}{j}_{i}" for i in range(m)] for j in range(len(A))]
        s.stops = []
        for Z in s.Z:
            mid = (Z[:-1] + Z[1:]) / 2; h = min(s.h, (Z[0] - Z[1]) * .9); st = [Z[0] + h, Z[0] - h]; st.append(min(mid[0], st[1] - 1e-4)); [st.append(min(x, st[-1] - 1e-4)) for x in mid[1:]]; s.stops.append(st)      # 腰→1節目へ移る帯は、回る中心の上下に同じだけ取る

    def weights(s, V):
        """場所 → {骨: 重み}。腰の骨の分は "Pelvis" """
        V = np.asarray(V, float); a = around(V, s.C); n = len(s.A); W = {"Pelvis": np.zeros(len(V))}; k = (np.searchsorted(s.A, a, "right") - 1) % n; nx = (k + 1) % n; w = np.clip(turn(a - s.A[k]) % 360 / np.maximum(turn(s.A[nx] - s.A[k]) % 360, 1e-9), 0, 1)
        for j in range(n):
            own = np.where(k == j, 1 - w, 0.) + np.where(nx == j, w, 0.); m = np.flatnonzero(own)
            if not len(m): continue
            b = s.names[j]
            for x, v in chain_weights(["Pelvis", b[0], *b], V[m, 2], s.stops[j]).items(): W.setdefault(x, np.zeros(len(V)))[m] += v * own[m]
        return W

    def lay(s, V):
        """脚を上げた側ごとに、外側の段を内側の布の線へ寄せるずれ {"L": (n,3), "R": (n,3)}。いちばん内側の線からの距離だけを縮めるので、段の順は変わらない"""
        V = np.asarray(V, float); a, r = around(V, s.C), np.hypot(V[:, 0] - s.C[0], V[:, 1] - s.C[1]); R = np.stack([np.interp(-V[:, 2], -z, x) for z, x in zip(s.Z, s.R)]); n = len(s.A); k = (np.searchsorted(s.A, a, "right") - 1) % n; nx = (k + 1) % n; w = np.clip(turn(a - s.A[k]) % 360 / np.maximum(turn(s.A[nx] - s.A[k]) % 360, 1e-9), 0, 1); i = np.arange(len(V)); line = R[k, i] * (1 - w) + R[nx, i] * w
        ss = lambda x, y, v: (lambda t: t * t * (3 - 2 * t))(np.clip((v - x) / (y - x), 0, 1)); front = 1 - ss(60, 115, np.abs(a)); low = ss(0, .05, s.z0 + s.h * .5 - V[:, 2]); left = ss(-35, 35, a); d = -(s.q["press"] * front * low * np.maximum(r - line, 0))[:, None] * np.c_[np.cos(np.radians(a)), np.sin(np.radians(a)), 0 * a]
        return {"L": d * left[:, None], "R": d * (1 - left)[:, None]}

    def proxy(s, base, outer=False, step=5., rows=30):
        """いちばん内側（outer なら外側）の布を、向き step 度・高さ rows 段のますで拾った面"""
        V = np.concatenate([base.parts[n].V for n in s.q["of"]]).astype(float); a, r = around(V, s.C), np.hypot(V[:, 0] - s.C[0], V[:, 1] - s.C[1]); n = int(360 / step); top, low = s.z0 + s.h * 1.2, V[:, 2].min(); i = np.floor((a % 360) / step).astype(int) % n; j = np.floor((top - V[:, 2]) / (top - low + 1e-9) * rows).astype(int); ok = (j >= 0) & (j < rows); at = np.full((n, rows), -1); o = np.flatnonzero(ok); o = o[np.argsort(r[o] if outer else -r[o], kind="stable")]; at[i[o], j[o]] = o      # 内側（外側）の点が後から上書きする
        ids = np.flatnonzero(at.ravel() >= 0); new = np.full(n * rows, -1); new[ids] = np.arange(len(ids)); new = new.reshape(n, rows); p = V[at.ravel()[ids]]; T = []
        for x in range(n):
            y = (x + 1) % n; A, B, C, D = new[x, :-1], new[x, 1:], new[y, 1:], new[y, :-1]; k = (A >= 0) & (B >= 0) & (C >= 0) & (D >= 0); T += [np.c_[A[k], B[k], C[k]], np.c_[A[k], C[k], D[k]]]
        return Proxy(s.q["name"], p, np.concatenate(T), s.weights(p), outer)


def _resting(p, on, others, near=.02, soft=.006):
    """飾り p の点ごとの、服 on に載っている割合 0〜1。ほかの布 others の方が近い所は 0。飾りの線に沿ってなだらかに変える"""
    from ..core.geom import Tree
    far = lambda q: np.linalg.norm(Tree(q.V, q.T).near(p.V)[0] - p.V, axis=1); d = far(on); e = np.min([far(q) for q in others], 0) if others else d + soft; m = np.clip((e - d) / soft + .5, 0, 1) * (d < near)
    z = p.weld if p.weld is not None else np.arange(len(p.V)); n = int(z.max()) + 1; E = z[np.concatenate([p.T[:, [0, 1]], p.T[:, [1, 2]], p.T[:, [2, 0]]])]; x = np.bincount(z, m, n) / np.maximum(np.bincount(z, minlength=n), 1); g = np.maximum(np.bincount(E.ravel(), minlength=n), 1)
    for _ in range(20): x = .5 * x + .5 * (np.bincount(E[:, 0], x[E[:, 1]], n) + np.bincount(E[:, 1], x[E[:, 0]], n)) / g
    return x[z]


def settle(base, folder, rows=None):
    """apart と pin を当てる → 変えた部品。立ち姿の点は動かさない。面を減らす・網目の直しは、当てる前の形に合わせてあるので、その後に呼ぶ"""
    from ..core.geom import Tree
    from ..edit import four
    done = []; step = lambda x, y, v: (lambda t: t * t * (3 - 2 * t))(np.clip((v - x) / (y - x), 0, 1))
    for where, q in read(folder) if rows is None else [("sway", q) for q in rows]:
        q = check(q, base.parts, where); C = base.rig.H[base.rig.i["Pelvis"]]; edge = (q["top"] + q["band"]) / 100; L = q["of"] + q["with"]; loose = {}
        for n, on in q["pin"].items():
            p, o = base.parts[n], base.parts[on]; m = _resting(p, o, [base.parts[x] for x in L if x != n]); at = o.T[Tree(o.V, o.T).near(p.V)[1]]; W = {k: np.asarray(v)[at].mean(1) for k, v in o.W.items()}
            W = four({k: np.asarray(p.W.get(k, 0.)) * (1 - m) + W.get(k, 0.) * m for k in {**p.W, **W}}); t = sum(W.values()); p.W = {k: v / t for k, v in W.items()}; p.keys = {k: (np.asarray(v, float) * (1 - m)[:, None]).astype(np.float32) if k.startswith("Pose.hip_fwd") else v for k, v in p.keys.items()}; loose[n] = 1 - m; done.append(n)
        for n, mm in q["apart"].items():
            if not mm or not getattr(base, "_drive", None): continue
            p = base.parts[n]; a = around(p.V, C); u = np.radians(a); front = 1 - step(60, 115, np.abs(a)); left = step(-35, 35, a); d = (mm / 1000 * front * step(0, .03, edge - p.V[:, 2]) * loose.get(n, 1.))[:, None] * np.c_[np.cos(u), np.sin(u), 0 * u]; p.keys = dict(p.keys); done.append(n)
            for side, w in (("L", left), ("R", 1 - left)):
                for deg in (90, 130): k = f"Pose.hip_fwd{deg}.{side}"; p.keys[k] = (np.asarray(p.keys.get(k, 0.), float) + d * w[:, None]).astype(np.float32)
    base.rig.__dict__.pop("_single_pose", None); return list(dict.fromkeys(done))


def posed(p, base, D, P, k=slice(None), key=None):
    """部品 p の点 k を、骨の姿勢 (骨,コマ,3,3)・(骨,コマ,3) で動かした位置 (コマ, 点, 3)。姿勢の補正（Pose.*。ひざや太もものふくらみ）も入れる"""
    V = np.asarray(p.V[k], float); key = base.drive(D) if key is None else key; F = D.shape[1]; X = np.broadcast_to(V, (F, *V.shape)).copy()
    for n, d in p.keys.items():
        w = key.get(n)
        if w is None: continue
        w = np.broadcast_to(np.ravel(w), (F,)); d = np.asarray(d[k], float)
        if np.abs(w).max() > 1e-4 and np.abs(d).max() > 1e-6: X += w[:, None, None] * d
    o = np.zeros_like(X)
    for n, w in p.W.items():
        w = np.asarray(w[k], float); m = np.flatnonzero(w > 1e-5)
        if len(m): i = base.rig.i[n]; o[:, m] += w[m, None] * (np.einsum("fij,fnj->fni", D[i], X[:, m] - base.rig.H[i]) + P[i][:, None])
    return o


def _legs(base):
    """脚の当たりの球の元になる、肌の輪切り → [(骨の番号, 肌の点の番号, 休止で布に触れないために引く量 m, 持ち上げた布を外へ寄せる割合, 輪切りの面の軸)]。
    骨の太さからの見積もりは、細い脚では肌より2〜3cm 太く、立っているだけで布を押してしまう"""
    old = getattr(base, "_balls", None)
    if old is not None: return old
    from scipy.spatial import cKDTree
    rig, f = base.rig, base.face; leg = sum((np.asarray(w, float) for k, w in f.W.items() if k.startswith(("UpperLeg", "LowerLeg", "Foot", "Toes", "Pelvis"))), np.zeros(len(f.V))) > .5; cloth = cKDTree(np.concatenate([p.V[sum(w for k, w in p.W.items() if k != "Pelvis") > .5] for p in base.cloth_proxy if not p.outer])); o = []
    for side, sg in (("L", 1), ("R", -1)):
        skin = np.flatnonzero(leg & (f.V[:, 1] * sg > 0)); V = f.V[skin].astype(float); hip, knee, foot = (rig.H[rig.i[f"{k}.{side}"]] for k in ("UpperLeg", "LowerLeg", "Foot"))
        for bone, a, b, ts, out in (("UpperLeg", hip, knee, np.linspace(.2, 1, 15), 0.), ("LowerLeg", knee, foot, np.linspace(.07, 1, 13), .5)):
            for t in ts:
                x = a + (b - a) * t; m = np.flatnonzero((np.abs(V[:, 2] - x[2]) < .012) & (np.hypot(V[:, 0] - x[0], V[:, 1] - x[1]) < .13))
                if len(m) < 8: continue
                c, r = _ring(V[m][None]); d = float(cloth.query(np.r_[c[0], x[2]])[0]); o.append((rig.i[f"{bone}.{side}"], skin[m[:: max(1, len(m) // 120)]], float(np.clip(r[0] + ROOM - (d - .001), 0, .012)), out, (0, 1, 2)))
        foot_ = np.flatnonzero(sum((np.asarray(w, float) for k, w in f.W.items() if k in (f"Foot.{side}", f"Toes.{side}")), np.zeros(len(f.V))) > .5)      # 足は前後に長いので、前後に切る。靴の分だけ太くする
        if len(foot_) > 40:
            x = f.V[foot_, 0]; cut = np.quantile(x, np.linspace(0, 1, 6)); o += [(rig.i[f"Foot.{side}"], m[:: max(1, len(m) // 120)], -.010, .5, (1, 2, 0)) for m in (foot_[(x >= a) & (x <= b)] for a, b in zip(cut, cut[1:])) if len(m) > 7]
    base._balls = o; return o


ROOM = .004      # 肌と布のすき間


def _ring(X):
    """輪切りの点 (コマ, 点, 2以上) → 中心 (コマ,2)・半径 (コマ,)"""
    q = X[..., :2]; a, b = np.percentile(q, (2, 98), axis=1); c = (a + b) / 2; return c, np.percentile(np.linalg.norm(q - c[:, None], axis=2), 92, axis=1)


def balls(base, D, P):
    """姿勢ごとの球 → 中心 (コマ, 球, 3)・半径 (コマ, 球)・外へ寄せる割合 (球,)。曲げたときの太もものふくらみも入る"""
    o = _legs(base); rig, f, key = base.rig, base.face, base.drive(D); all_ = np.unique(np.concatenate([q[1] for q in o])); X = posed(f, base, D, P, all_, key); pel = D[rig.i["Pelvis"]]; C, R = [], []
    for i, m, less, _, ax in o:
        Y = np.einsum("fji,fnj->fni", D[i], X[:, np.searchsorted(all_, m)] - P[i][:, None]); c, r = _ring(Y[..., ax]); z = np.median(Y[..., ax[2]], 1); at = np.zeros((len(c), 3)); at[:, ax[:2]] = c; at[:, ax[2]] = z; axis = np.einsum("fij,j->fi", D[i], [0., 0., -1.]); lift = np.degrees(np.arccos(np.clip(-np.einsum("fij,fi->fj", pel, axis)[:, 2], -1, 1))); C.append(np.einsum("fij,fj->fi", D[i], at) + P[i]); R.append(r + ROOM - (less if less < 0 else less * np.clip(1 - lift / 35, 0, 1)))
    outward = [q[3] for q in o]
    # 事前計算だけ、肌の外へ出るかかと・靴底も当てる。足とつま先は別に曲がる。
    for part in getattr(base, "skirt_footwear", ()):
        for side in ("L", "R"):
            weight = sum((np.asarray(v) for k, v in part.W.items()
                          if k in (f"Foot.{side}", f"Toes.{side}")), np.zeros(len(part.V)))
            ids = np.flatnonzero(weight > .5)
            if not len(ids):
                continue
            # 立ち姿で約3cmの升に分け、スキニング後の各升を包む球を足す。
            _, cell = np.unique(np.floor(part.V[ids] / .03), axis=0, return_inverse=True)
            V = posed(part, base, D, P, ids, key)
            for j in range(cell.max() + 1):
                points = V[:, cell.ravel() == j]
                center = (points.min(1) + points.max(1)) / 2
                C.append(center)
                R.append(np.linalg.norm(points - center[:, None], axis=2).max(1) + .012)
                outward.append(.5)
    return np.stack(C, 1), np.stack(R, 1), np.array(outward)


def attach(base, folder, rows=None):
    """組み上がった人物へ、スカートの揺れの骨を付ける → 足した列。元の骨の並びは変えない"""
    from . import hang
    more = hang.attach(base)      # 着物の袖・マント（部品の中の sway）
    rows = read(folder) if rows is None else [("sway", q) for q in rows]
    if not rows: return more
    from ..edit import four
    rig, first, used, new = base.rig, list(base.rig.names), {}, []
    for where, q in rows:
        q = check(q, base.parts, where); s = Skirt(base, q)
        for n in q["of"] + q["with"]:
            if n in used: raise ValueError(f"{where}: {n} は「{used[n]}」でも揺らしています。どちらか1つにしてください")
            used[n] = q["name"]
        for J, b in zip(s.J, s.names):
            for i, n in enumerate(b): rig.b[n] = dict(head=J[i].tolist(), tail=J[i + 1].tolist(), parent="Pelvis" if not i else b[i - 1])
            new.append(dict(bones=list(b), kind="skirt", snug=True, feel=dict(q["feel"])))
        for n in q["of"]: p = base.parts[n]; p.W = {k: v for k, v in s.weights(p.V).items() if v.max() > 1e-6}
        for n in q["with"]:
            p = base.parts[n]; w = s.weights(p.V); keep = w.pop("Pelvis"); p.W = four({k: np.asarray(p.W.get(k, 0)) * keep + w.get(k, 0) for k in {**p.W, **w}} if keep.min() < 1 else p.W); t = sum(p.W.values()); p.W = {k: v / t for k, v in p.W.items()}      # ごく小さい重みを捨てた分をそろえる
        if q["press"] and getattr(base, "_drive", None):
            for n in q["of"] + q["with"]:
                p = base.parts[n]
                for side, d in s.lay(p.V).items():
                    if np.abs(d).max() < 1e-5: continue
                    for deg, g in ((45, .55), (90, 1.), (130, 1.)): p.keys[f"Pose.hip_fwd{deg}.{side}"] = (d * g).astype(np.float32)
        base.cloth_proxy = [*getattr(base, "cloth_proxy", ()), s.proxy(base), s.proxy(base, True)]
    rig.refresh(first); base.chains += new; base._balls = None
    if len(rig.names) > MOST: raise ValueError(f"{where}: 揺れの骨を足すと、人物の骨が {len(rig.names)} 本になります。描けるのは {MOST} 本までなので、columns か joints を減らしてください")
    return more + new
