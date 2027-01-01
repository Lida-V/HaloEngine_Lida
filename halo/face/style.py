# Copyright (c) 2026 Lida
"""絵から読んだ見た目（目元・口・頬・鼻・耳）を、できている素体に付ける。頭の形には頼らないので、形を直した後に流し直せば同じ見た目が付く。
  style.wear("素体の名前", "三面図の絵.png", "新しい名前")     assets/base/<新しい名前>/ に書く。元の素体は変えない。正面と真横は自動で分ける
  s = style.read("絵.png", box, profile_box=…)               絵だけ先に読む（四角を手で決めるとき・使い回すとき）。wear の2つ目に渡す
目の部品は、まぶたの縁（肌と目の奥の境）の動きから、表情ごとの動きを作り直す。どの長さも、目の幅か頭の大きさに対する比。"""
import json, shutil, time
from contextlib import contextmanager
from pathlib import Path
import numpy as np
from ..core import roles
from ..core.geom import ROOT, Tree, components, ss, unit, weld
DIR = ROOT / "assets/base"
CLOSE = .62       # 目を閉じたとき、まつ毛の帯の高さ（開いたときに対する比）
SPIKE = .30       # 同じく、帯から上へ出た毛先
STEPS = (.25, .5, .75)


@contextmanager
def patient(tries=7):
    """この中では、点の表（npz）の書き込みを断られても、少し待って書き直す。書いた直後のファイルは、ウイルス対策などが開いている一瞬、Windows が上書きを断る（Errno 22）。1つの素体を続けて何度か書くので、混んだPCでは数回に1回止まっていた"""
    plain = np.savez_compressed
    def write(p, *a, **k):
        for i in range(tries):
            try: return plain(p, *a, **k)
            except OSError:
                if i == tries - 1: raise
                time.sleep(.3 * 2 ** i)
    np.savez_compressed = write
    try: yield
    finally: np.savez_compressed = plain


class Body:
    """素体のファイル。点は m（骨格の座標）"""
    def __init__(s, name):
        s.dir = DIR / name; s.info = json.loads((s.dir / "base.json").read_text("utf8")); z = np.load(s.dir / "base.npz"); s.z = {k: z[k] for k in z.files}; s.roles = roles.table(s.info); s.face = s.info["face"] if "face" in s.info else max(s.names, key=lambda n: len(s.keys(n)))
        L = s.info["landmarks"]; s.mid = float(L["chin"][1]); s.unit = float(L["eye"][2] - L["chin"][2])   # 左右の中心と、目からあご先まで
    @property
    def names(s): return [p["name"] for p in s.info["parts"]]
    def i(s, n): return s.names.index(n)
    def p(s, n): return s.info["parts"][s.i(n)]
    def V(s, n): return s.z[f"{s.i(n)}_V"].astype(float)
    def T(s, n): return s.z[f"{s.i(n)}_T"].astype(np.int64)
    def keys(s, n): return s.p(n)["keys"]
    def kind(s, n): return np.array([s.roles[m] for m in s.p(n)["mats"]])[s.z[f"{s.i(n)}_mat"].astype(int)]
    def kinds(s, n): return {s.roles[m] for m in s.p(n)["mats"]}
    def key(s, n, k):
        i, a = s.i(n), s.keys(n).index(k); d = np.zeros_like(s.V(n)); d[s.z[f"{i}_k{a}i"]] = s.z[f"{i}_k{a}d"]; return d
    def find(s, kind, side):
        """役割 kind だけの部品（その側の物を全部）"""
        return [n for n in s.names if n != s.face and s.kinds(n) == {kind} and (s.V(n)[:, 1].mean() > s.mid) == (side == "L")]
    def drop(s, names):
        keep = [k for k, n in enumerate(s.names) if n not in names]; z = {}
        for new, old in enumerate(keep): z |= {f"{new}_{k.split('_', 1)[1]}": v for k, v in s.z.items() if k.split("_", 1)[0] == str(old)}
        s.z = z | {k: v for k, v in s.z.items() if not k.split("_", 1)[0].isdigit()}; s.info["parts"] = [s.info["parts"][k] for k in keep]
    def add(s, name, V, T, mat, uv, keys, bone="Head", col=None):
        s.drop([name]); i = len(s.info["parts"]); keys = {k: v for k, v in keys.items() if np.abs(v).max() > 1e-6}; s.info["parts"].append(dict(name=name, mats=[mat], bones=[bone], keys=list(keys)))
        s.z |= {f"{i}_V": V.astype(np.float32), f"{i}_T": T.astype(np.int32), f"{i}_uv": uv.astype(np.float32), f"{i}_col": np.ones((len(V), 3), np.float32) if col is None else col.astype(np.float32), f"{i}_mat": np.zeros(len(T), np.uint8), f"{i}_W": np.ones((len(V), 1), np.float32)}
        for a, v in enumerate(keys.values()): h = np.flatnonzero(np.abs(v).max(1) > 1e-7); s.z[f"{i}_k{a}i"], s.z[f"{i}_k{a}d"] = h.astype(np.int32), v[h].astype(np.float32)
    def put(s, n, V=None, keys=None):
        """形と動きを書き換える（点の数は同じ）"""
        i = s.i(n)
        if V is not None: s.z[f"{i}_V"] = V.astype(np.float32)
        for k, v in (keys or {}).items():
            if k not in s.keys(n): s.p(n)["keys"].append(k)
            a = s.keys(n).index(k); h = np.flatnonzero(np.abs(v).max(1) > 1e-7); s.z[f"{i}_k{a}i"], s.z[f"{i}_k{a}d"] = h.astype(np.int32), v[h].astype(np.float32)
    def material(s, name, role, image=None, color=(1, 1, 1, 1), vcol=False): s.info["materials"][name] = dict(color=[float(v) for v in color], image=image, vcol=vcol); s.info.setdefault("roles", {})[name] = role; s.roles[name] = role
    def save(s, name, images=()):
        d = DIR / name; use = {str(m["image"]) for p in s.info["parts"] for n in p["mats"] if (m := s.info["materials"][n])["image"] is not None}; s.info["images"] = {k: v for k, v in s.info["images"].items() if k in use}; d.mkdir(parents=True, exist_ok=True); used = {m for p in s.info["parts"] for m in p["mats"]}; s.info["materials"] = {k: v for k, v in s.info["materials"].items() if k in used}; s.info["roles"] = {k: v for k, v in s.info["roles"].items() if k in used}; s.info["name"] = name
        for f in set(s.info["images"].values()):
            if f not in images and s.dir != d: shutil.copyfile(s.dir / f, d / f)
        for f in ("quads.npz", "head.npz", "marks.json"):
            if (s.dir / f).is_file() and s.dir != d: shutil.copyfile(s.dir / f, d / f)
            elif s.dir != d: (d / f).unlink(missing_ok=True)   # 前に別の土台から作った物を残さない
        if getattr(s, "more", None) is not None and (d / "quads.npz").is_file(): q = dict(np.load(d / "quads.npz")); q["split"] = np.r_[q["split"], q["split"][s.more]]; np.savez_compressed(d / "quads.npz", **q)   # 増えた点も元の点とみなす
        np.savez_compressed(d / "base.npz", **s.z); (d / "base.json").write_text(json.dumps(s.info, ensure_ascii=False, indent=1), "utf8"); return d


class Skin:
    """顔の肌だけの面。mix の表情を付けた形で、前から見た面の位置を返す"""
    def __init__(s, b, mix=None, box=None):
        n = b.face; k = b.kind(n); T = b.T(n)[np.isin(k, ("skin", "skin_plain"))]; V = b.V(n).copy()
        if box is not None: c = V[T].mean(1); T = T[((c > box[0]) & (c < box[1])).all(1)]
        for q, w in (mix or {}).items():
            if q in b.keys(n): V += w * b.key(n, q)
        s.V, s.T, s.tree, s.x = V, T, Tree(V, T), V[T].max((0, 1))[0] + .05
    def x_at(s, y, z):
        d, _ = s.tree.ray(np.stack([np.full(len(y), s.x), y, z], 1), np.broadcast_to([-1., 0, 0], (len(y), 3))); return np.where(np.isfinite(d), s.x - d, -9.)
    def bary(s, P):
        """いちばん近い肌の面の、3点の重みと番号"""
        X, t = s.tree.near(P); A, B, C = (s.V[s.T[t, i]] for i in range(3)); N = np.cross(B - A, C - A); q = np.maximum((N * N).sum(1), 1e-20); u = np.clip((np.cross(C - B, X - B) * N).sum(1) / q, 0, 1); v = np.clip((np.cross(A - C, X - C) * N).sum(1) / q, 0, 1 - u); return [(w, s.T[t, i]) for i, w in enumerate((u, v, 1 - u - v))]
    def front(s, y, z, lift): return np.stack([s.x_at(y, z) + lift, y, z], 1)


def loop(b, side):
    """まぶたの縁の点（顔の部品の番号）を、目のまわりの角度の順に"""
    n = b.face; V, T, k = b.V(n), b.T(n), b.kind(n); w = weld(V, 1e-5); sk = np.unique(w[T[np.isin(k, ("skin", "skin_plain"))]]); so = np.unique(w[T[k == "socket"]]); e = np.intersect1d(sk, so); first = np.full(w.max() + 1, -1); first[w[::-1]] = np.arange(len(w))[::-1]; i = first[e]
    g = 1 if side == "L" else -1; i = i[g * (V[i, 1] - b.mid) > 0]; p = V[i, 1:] - (V[i, 1:].min(0) + V[i, 1:].max(0)) / 2; return i[np.argsort(np.arctan2(p[:, 1], g * p[:, 0]))]


def closed(p, n=240):
    """閉じた折れ線を等間隔の n 点に。いちばん外（x が最大）の点から、左回り"""
    p = np.asarray(p, float); a = np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]); p = p if a > 0 else p[::-1]; q = np.vstack([p, p[:1]]); t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; u = np.linspace(0, t[-1], n, endpoint=False); return np.stack([np.interp(u, t, q[:, c]) for c in range(2)], 1)


def around(p, th):
    """閉じた折れ線を、中心から見た角度 th の点で読む（縦横を 1 にそろえた角度）"""
    c, r = (p.min(0) + p.max(0)) / 2, np.ptp(p, axis=0) / 2; q = closed(p, 720); e = (q - c) / r; a = np.arctan2(e[:, 1], e[:, 0]); o = np.argsort(a); a, e = a[o], e[o]; a = np.r_[a - 2 * np.pi, a, a + 2 * np.pi]; e = np.vstack([e] * 3); return c + r * np.stack([np.interp(th, a, e[:, k]) for k in (0, 1)], -1)


def inside(q, p):
    """閉じた折れ線 q の中か"""
    a, b = q[:-1], q[1:]; r = np.zeros(len(p), bool)
    for i in range(0, len(p), 2000): y = p[i:i + 2000]; k = (a[:, 1] > y[:, 1:]) != (b[:, 1] > y[:, 1:]); x = a[:, 0] + (y[:, 1:] - a[:, 1]) * (b[:, 0] - a[:, 0]) / np.where(b[:, 1] == a[:, 1], 1e-30, b[:, 1] - a[:, 1]); r[i:i + 2000] = (k & (y[:, :1] < x)).sum(1) % 2 == 1
    return r


def sheet(P, step):
    """外形の折れ線の一覧 → 三角の面 (点 (n,2), 三角)。中にも step おきに点を置く"""
    from scipy.spatial import Delaunay
    out, tri, o = [], [], 0
    for p in P:
        q = np.vstack([p, p[:1]]); l = np.linalg.norm(np.diff(q, axis=0), axis=1); e = np.concatenate([a + (b - a) * np.linspace(0, 1, max(1, int(np.ceil(d / step))), endpoint=False)[:, None] for a, b, d in zip(q[:-1], q[1:], l)]); lo, hi = p.min(0), p.max(0); g = np.stack(np.meshgrid(np.arange(lo[0], hi[0], step), np.arange(lo[1], hi[1], step * .87)), -1); g[1::2, :, 0] += step / 2; g = g.reshape(-1, 2); g = g[inside(q, g)]
        from scipy.spatial import cKDTree
        g = g[cKDTree(e).query(g)[0] > .55 * step] if len(g) else g; X = np.vstack([e, g]); t = Delaunay(X).simplices; c = X[t].mean(1); d1, d2 = X[t[:, 1]] - X[t[:, 0]], X[t[:, 2]] - X[t[:, 0]]; a = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]; k = inside(q, c) & (np.abs(a) > 1e-9); t = t[k]; a = a[k]; t[a < 0] = t[a < 0][:, ::-1]; use = np.unique(t); r = np.full(len(X), -1); r[use] = np.arange(len(use)); out.append(X[use]); tri.append(r[t] + o); o += len(use)
    return np.vstack(out), np.vstack(tri)


class Eye:
    """片目の、絵の座標と素体の間の写し。g: 左右の符号"""
    def __init__(s, b, side, st):
        s.b, s.side, s.g = b, side, 1 if side == "L" else -1; f = b.face; s.i = loop(b, side); P = b.V(f)[s.i]; s.P = P; y = s.g * (P[:, 1] - b.mid); old = (b.info.get("face_look") or {}).get("eye_frame"); q = np.stack([y, P[:, 2]], 1); lo, hi = q.min(0), q.max(0)
        # 絵の座標（目の幅 1）→ 素体。目印の縁どうしの四角をそろえる。前に形を直した素体では、そのとき書いた比を使う
        if old: lo, hi = lo + (hi - lo) * np.array(old["lo"]), hi + (hi - lo) * np.array(old["hi"])
        J = np.vstack([st["up"], st["low"]]); a, c = J.min(0), J.max(0); s.k = (hi - lo)[0] / (c - a)[0]; s.o = (lo + hi) / 2 - s.k * (a + c) / 2; s.box = (lo, hi)
        s.target = st["open"] * s.k + s.o   # 絵の目の開き（素体の左右の座標、m）
        n = f; s.moves = {k: b.key(n, k)[s.i] for k in b.keys(n)}; s.moves = {k: v for k, v in s.moves.items() if np.abs(v).max() > 2e-5}
    def at(s, p): return np.asarray(p, float) * s.k + s.o            # 絵 → (外向きの y, z)
    def world(s, q, x): return np.stack([x, s.g * q[:, 0] + s.b.mid, q[:, 1]], 1)


def reshape_eye(b, E, reach=1.0):
    """目の開きを絵の形に直す。まぶたの縁の動く量を、まわりへ滑らかに広げ、目のまわりの肌・壁・線に同じ写像を掛ける。眼球の面からの浮きは保つ"""
    from .fit import Rbf
    q = np.stack([E.g * (E.P[:, 1] - b.mid), E.P[:, 2]], 1); c, r = (q.min(0) + q.max(0)) / 2, np.ptp(q, axis=0) / 2; e = (q - c) / r; th = np.arctan2(e[:, 1], e[:, 0]); t = around(E.target, th); d = t - q
    if (b.info.get("face_look") or {}).get("eye_frame") and np.linalg.norm(d, axis=1).mean() < .022 * E.k: return b.info["face_look"]["eye_frame"], 0.   # もう合っている
    k = np.arange(0, len(q), max(1, len(q) // 48)); far = np.stack([np.cos(a := np.linspace(0, 2 * np.pi, 24, endpoint=False)), np.sin(a)], 1); X = np.vstack([q[k], c + far * r * 2.1, c + far * r * 2.8]); U = np.vstack([d[k], np.zeros((48, 2))]); f = Rbf(X * 1000, U * 1000, 6.); ball = Ball(b, E)
    def move(P):
        y = np.stack([E.g * (P[:, 1] - b.mid), P[:, 2]], 1); u = np.linalg.norm((y - c) / r, axis=1); w = (1 - ss(1.75, 2.7, u)) * (y[:, 0] > 0); o = P.copy(); k = w > 0
        if k.any(): m = f(y[k] * 1000) / 1000 * w[k, None]; n = y[k] + m; h = 1 - ss(.9, 1.5, u[k]); o[k, 0] += h * (ball(n) - ball(y[k])); o[k, 1] = E.g * n[:, 0] + b.mid; o[k, 2] = n[:, 1]
        return o
    for n in [b.face] + [n for r_ in ("line", "lash", "lid_shade", "socket") for n in b.find(r_, E.side)]:
        V = b.V(n); near = np.abs(V[:, 2] - c[1]) < 4 * r[1] + .02; N = V.copy(); N[near] = move(V[near]); K = {}
        for k in b.keys(n):
            D = b.key(n, k); h = np.flatnonzero((np.abs(D).max(1) > 1e-7) & near)
            if len(h): D[h] = move(V[h] + D[h]) - N[h]; K[k] = D
        b.put(n, N, K)
    lo, hi = E.box; q2 = np.stack([E.g * (b.V(b.face)[E.i, 1] - b.mid), b.V(b.face)[E.i, 2]], 1); a, z = q2.min(0), q2.max(0); return dict(lo=((lo - a) / (z - a)).tolist(), hi=((hi - z) / (z - a)).tolist()), float(np.abs(d).max())


def shut_line(b, E):
    """閉じた目の線の形。戻り値：(目頭からの割合 t, 今の高さ, 自然な弧の高さ)。高さは素体の座標、長さはどれも目の幅に対する比で決める"""
    k = next(k for k in E.moves if k.endswith("Blink" + {"L": "Left", "R": "Right"}[E.side])); q = np.stack([E.g * (E.P[:, 1] - b.mid), E.P[:, 2]], 1); c = q + E.moves[k][:, 1:] * [E.g, 1]; a, z = q[:, 0].argmin(), q[:, 0].argmax(); y0, w = q[a, 0], np.ptp(q[:, 0]); t = np.linspace(0, 1, 41); f = lambda p, u, h: (lambda e: (lambda v: (v.max(), v.min()))(p[e <= max(h, np.sort(e)[3]), 1]))(np.abs((p[:, 0] - y0) / w - np.clip(u, .02, .98)))
    now = np.array([np.mean(f(c, u, .06)) for u in t]); now = np.convolve(np.pad(now, 3, "edge"), np.ones(7) / 7, "valid"); up, lo = f(q, .5, .08); mid = lo + .25 * (up - lo); tilt = np.clip(.35 * (q[z, 1] - q[a, 1]), -.08 * w, .08 * w); end = [max(min(mid + .15 * w + g * tilt / 2, q[i, 1]), q[i, 1] - .25 * w) for i, g in ((a, -1), (z, 1))]
    line = end[0] + (end[1] - end[0]) * t; return k, y0, w, t, now, line - 4 * t * (1 - t) * (line[20] - mid)


def natural_shut(b, E):
    """目を閉じた線が、目頭や目尻へ片寄って斜めになるときだけ、まん中が低い浅い弧へ直す。土台の閉じ目を大きく変形すると、土台の線の傾きが拡大されるため。戻り値：直した量の最大 m"""
    k, y0, w, t, now, arc = shut_line(b, E); low = t[now.argmin()]
    a, z = now[:3].mean(), now[-3:].mean(); deep = min(a, z) - now.min()
    if abs(z - a) < .20 * w and (.40 <= low <= .68 or deep < .08 * w): return 0.   # ほぼ平らな線は、低い所が端にあっても斜めではない
    d = arc - now; ball = Ball(b, E)
    for n in [b.face] + [n for r_ in ("line", "lash", "lid_shade", "socket") for n in b.find(r_, E.side)]:
        if k not in b.keys(n): continue
        V = b.V(n); D = b.key(n, k).copy(); C = V + D; y = E.g * (C[:, 1] - b.mid); u = (y - y0) / w; h = C[:, 2] - np.interp(u, t, now); side = np.maximum(np.maximum(-u, u - 1), 0) / .40; m = np.interp(u, t, d) * np.maximum(1 - side ** 2, 0) ** 2 * np.maximum(1 - (h / w / np.where(h > 0, .75, .60)) ** 2, 0) ** 2 * (y > 0)
        if n == b.face: m[np.abs(C[:, 0] - E.P[:, 0].mean()) > 1.2 * w] = 0   # 後頭部には効かせない
        j = np.flatnonzero(np.abs(m) > 1e-7)
        if not len(j): continue
        q = np.stack([y[j], C[j, 2]], 1); near = 1 - ss(.10, .45, np.abs(h[j]) / w); D[j, 2] += m[j]; D[j, 0] += near * (ball(q + np.stack([0 * m[j], m[j]], 1)) - ball(q)); K = {x: b.key(n, x) for x in b.keys(n)}; K[k] = D; b.put(n, V, K)
    return float(np.abs(d).max())


class Ball:
    """眼球の前の面 x = f(外向きの y, z)。目の開きのまわりで、白目の部品の奥行きに2次の面を当てた物。まぶた（開いた・閉じた）より必ず奥に置く。room: 閉じたまぶたとのすき間 m"""
    def __init__(s, b, E):
        n = max(b.find("sclera", E.side), key=lambda n: np.ptp(b.V(n), axis=0).max()); V, T = b.V(n), b.T(n); s.name = n; q = np.stack([E.g * (E.P[:, 1] - b.mid), E.P[:, 2]], 1); s.c, s.r = (q.min(0) + q.max(0)) / 2, np.ptp(q, axis=0) / 2
        g = np.stack(np.meshgrid(np.linspace(-1.25, 1.25, 31), np.linspace(-1.25, 1.25, 31), indexing="ij"), -1).reshape(-1, 2); g = g[np.linalg.norm(g, axis=1) < 1.25]; p = s.c + g * s.r; x0 = V[:, 0].max() + .02; tr = Tree(V, T); d, _ = tr.ray(np.stack([np.full(len(p), x0), E.g * p[:, 0] + b.mid, p[:, 1]], 1), np.broadcast_to([-1., 0, 0], (len(p), 3))); ok = np.isfinite(d); s.w = np.zeros(6); x = (x0 - d)[ok]; F = s.f(g[ok]); w = np.ones(len(x))
        for _ in range(12): s.w = np.linalg.lstsq(F * w[:, None], x * w, rcond=None)[0]; r = F @ s.w - x; w = 1 / (1 + (r / .0012) ** 2)
        s.w[3:5] = np.minimum(s.w[3:5], -.0004); s.err = float(np.sqrt(np.mean(r ** 2))); s.back = 0.; s.room = .0015
    @staticmethod
    def f(e): return np.stack([1 + 0 * e[:, 0], e[:, 0], e[:, 1], e[:, 0] ** 2, e[:, 1] ** 2, e[:, 0] * e[:, 1]], 1)
    def fit_lids(s, b, E, sk, shut):
        """縁の点と、閉じたまぶたの肌の、いちばん奥の所に合わせて下げる"""
        a = np.linspace(0, 2 * np.pi, 40, endpoint=False); e = np.concatenate([[[0, 0]]] + [r * np.stack([np.cos(a), np.sin(a)], 1) for r in (.25, .5, .7, .85, .95)]); p = s.c + e * s.r; g = shut.x_at(E.g * p[:, 0] + b.mid, p[:, 1]) - s(p); q = np.stack([E.g * (E.P[:, 1] - b.mid), E.P[:, 2]], 1); g = np.r_[g[g > -.05], E.P[:, 0] - s(q) + .0006]; low = float(g.min()); s.room = float(np.clip(low, .0011, .0022)); s.back = max(0., s.room - low); return s
    def __call__(s, q): return s.f((np.asarray(q, float) - s.c) / s.r) @ s.w - s.back


def ride(E, q, st=None):
    """縁に付いて動く点 q（素体の左右の座標）の、縁の点ごとの重み (n, 縁)"""
    if hasattr(E, "weights"): return E.weights(q)
    P = np.stack([E.g * (E.b.V(E.b.face)[E.i, 1] - E.b.mid), E.b.V(E.b.face)[E.i, 2]], 1); d = np.linalg.norm(q[:, None] - P[None], axis=2); m = d.min(1, keepdims=True); w = np.exp(-(d ** 2 - m ** 2) / ((.035 * E.k) ** 2 + (.45 * m) ** 2)); return w / w.sum(1, keepdims=True), P


def eye_part(b, E, name, polys, mat, st, lift, bulge=0., band=False, stick=False, step=.022, skins=None, ball=None, uv=None):
    """外形の折れ線を、目の前の面に載せた1枚にする。band: まつ毛（目を閉じたとき、帯を薄くする）"""
    p, T = sheet(polys, step); q = E.at(p); w, P = ride(E, q); up = q - w @ P; P3 = b.V(b.face)[E.i]   # 縁からのずれ
    from scipy.spatial import cKDTree
    edge = np.concatenate([np.concatenate([a + (c - a) * np.linspace(0, 1, 8)[:, None] for a, c in zip(x, np.roll(x, -1, 0))]) for x in polys]); t = cKDTree(edge).query(p)[0]; high = bulge * E.k * np.sqrt(np.clip(t / .05, 0, 1))   # 中ほどを少し厚く
    from scipy.sparse import coo_matrix, diags
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); A = coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (len(q), len(q))).tocsr(); A.data[:] = 1; A = diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
    def depth(sk, y):   # 肌と眼球の、手前の方。段はならし、ならした後も前に出す
        x0 = np.maximum(sk.x_at(E.g * y[:, 0] + b.mid, y[:, 1]), ball(y) + .010 * E.k) + lift * E.k; x = x0.copy()
        for _ in range(12): x = np.maximum(A @ x, x0)
        return x
    rest = E.world(q, depth(skins[()], q) + high); K = {}; g = E.g; stuck = skins[()].bary(rest) if stick else []
    for k, D in E.moves.items():
        d = w @ D if not stick else E.old[0](rest) @ E.old[1][k] if hasattr(E, "old") else sum(c[:, None] * b.key(b.face, k)[i] for c, i in stuck)
        if stick == "arc": B_ = np.vander(p[:, 0], 3); d = B_ @ np.linalg.lstsq(B_, d, rcond=None)[0]
        if np.abs(d).max() < 2e-5: continue
        y = q + np.stack([g * d[:, 1], d[:, 2]], 1)
        if band and "Blink" in k:   # 帯は薄く、上へ出た毛先は低く。目尻のはねは、そのまま
            out = ss(.38, .62, p[:, 0]); h = up[:, 1]; b0 = .13 * E.k; c = np.where(h > b0, CLOSE * b0 + SPIKE * (h - b0), np.where(h > 0, CLOSE * h, h * .5)); y[:, 1] += (c - h) * (1 - out * .75); e = (w @ (P3 + D))[:, 1:] * [g, 1] - [g * b.mid, 0]; m = (p[:, 0] > -.30) & (p[:, 0] < .40); y[:, 1] -= .8 * ss(-.28, -.45, p[:, 0]) * np.maximum(e[:, 1] - np.polyval(np.polyfit(e[m, 0], e[m, 1], 2), e[:, 0]), 0)
        sk = skins.get(((k, 1.),)) or skins.setdefault(((k, 1.),), Skin(b, {k: 1.}, skins["box"])) if np.abs(D).max() > 4e-4 else None; x = depth(sk, y) + high if sk is not None else rest[:, 0] + d[:, 0]; K[k] = E.world(y, x) - rest
    blink = next((k for k in K if "Blink" in k), None)
    if blink:   # 途中の強さでも、肌より前
        from .parts import above
        for t in STEPS: skins.get(((blink, t),)) or skins.setdefault(((blink, t),), Skin(b, {blink: t}, skins["box"]))
        above(rest, K, np.arange(len(rest)), [(blink, t, skins[((blink, t),)]) for t in (0., *STEPS) if t] + [(blink, 0., skins[()]), (blink, 1., skins[((blink, 1.),)])], lift * E.k * .6)
    U = p * st["uv"][:2] + st["uv"][2:] if uv is None else uv(p); b.add(name, rest, T if g > 0 else T[:, ::-1], mat, U, K); return len(p)


def iris(b, E, st, ball, *lids):
    """瞳・角膜・白い点を、絵の場所と大きさへ。視線の動きは、眼球を回す動き（位置の一次式）なので、今の部品から一次式を読んで新しい場所へ掛け直す"""
    A = b.find("iris", E.side); C = b.find("cornea", E.side); G = sorted(b.find("glint", E.side), key=lambda n: -np.ptp(b.V(n), axis=0).max()); ctr = E.at(st["iris"][None, :2])[0]; r = st["iris"][2:] * E.k; src = A + b.find("sclera", E.side); X = np.vstack([b.V(n) for n in src]); lin = {}
    for k in {k for n in src for k in b.keys(n)}: Y = np.vstack([b.key(n, k) if k in b.keys(n) else 0 * b.V(n) for n in src]); lin[k] = np.linalg.lstsq(np.c_[X, np.ones(len(X))], Y, rcond=None)[0]
    quad = lambda V: Ball.f(np.stack([(E.g * (V[:, 1] - b.mid) - ball.c[0]) / ball.r[0], (V[:, 2] - ball.c[1]) / ball.r[1]], 1)); near = np.abs(quad(X)[:, 1:3]).max(1) < 1.1   # 角度の補正（AFXF_…）は回転ではないので、2次の式で写す。目の層の全部に同じ式を掛けるので、前後の順は変わらない
    for k in [k for k in lin if not k.startswith("eyeLook")]: Y = np.vstack([b.key(n, k) if k in b.keys(n) else 0 * b.V(n) for n in src]); lin[k] = np.linalg.lstsq(quad(X)[near], Y[near], rcond=None)[0]
    turn = lambda V: {k: (np.c_[V, np.ones(len(V))] if k.startswith("eyeLook") else quad(V)) @ m for k, m in lin.items()}; g = E.g; gm = b.p(G[0])["mats"][0]; mats = [b.p(L[0])["mats"][0] if L else None for L in (b.find("sclera", E.side), A, C)]; names = (ball.name, A[0], C[0] if C else None); b.drop(b.find("sclera", E.side) + A + C); room = ball.room
    def wide(n=48):
        """白目の広さ：開きより外へ。肌から外へ出る手前で止める（向きごとの半径）"""
        t = np.linspace(0, 2 * np.pi, n, endpoint=False); d = np.stack([np.cos(t), np.sin(t)], 1); rs = np.arange(1.05, 1.52, .02); y = ball.c + (d[:, None] * rs[:, None]) * ball.r; q = y.reshape(-1, 2); bad = np.any([((x := k.x_at(E.g * q[:, 0] + b.mid, q[:, 1])) > -5) & (x < ball(q) + .0002) for k in lids], 0); bad = bad.reshape(n, -1); f = np.where(bad.any(1), rs[bad.argmax(1)] - .03, rs[-1]); f = np.min([np.roll(f, j) for j in (-1, 0, 1)], 0); return f[:, None] * ball.r
    def disc(c, r, lift, n, m, uv):
        t = np.linspace(0, 2 * np.pi, n, endpoint=False); e = np.concatenate([[[0, 0]]] + [k / m * np.stack([np.cos(t), np.sin(t)], 1) for k in range(1, m + 1)]); y = c + e * (np.vstack([r[:1]] + [r] * m) if np.ndim(r) > 1 else r); k = np.arange(n); T = [np.stack([0 * k, 1 + k, 1 + (k + 1) % n], 1)]
        for i in range(m - 1): o = 1 + i * n; a_, b_, c_, d_ = o + k, o + n + k, o + n + (k + 1) % n, o + (k + 1) % n; T += [np.stack([a_, b_, c_], 1), np.stack([a_, c_, d_], 1)]
        T = np.concatenate(T); return E.world(y, ball(y) + lift), T if g > 0 else T[:, ::-1], np.stack([.5 + (g if uv else 1) * e[:, 0] / 2.08, .5 - e[:, 1] / 2.08], 1)
    for n, m, a in zip(names, mats, ((ball.c, wide(), 0., 48, 14, False), (ctr, r, .30 * room, 40, 8, True), (ctr, r * 1.02, .45 * room, 40, 8, False))):
        if n: V, T, u = disc(*a); b.add(n, V, T, m, u, turn(V))
    own = sorted(st["glint"], key=lambda q: -np.ptp(q, axis=0).prod())
    for j, n in enumerate(G[:2]):   # 大きい2つだけを部品にする（残りは瞳の絵の中）
        if j >= len(own): b.drop([n]); continue
        p, T = sheet([own[j]], .09); y = ctr + p * r * [g, 1]; V = E.world(y, ball(y) + .52 * room); b.add(n, V, T, gm, 0 * p, turn(V))


class Brow:
    """眉の、絵の座標（長さ 1）と素体の間の写し。場所と長さは、素体の今の眉から取る（形合わせが決めた場所を動かさない）"""
    def __init__(s, b, side, st):
        s.b, s.side, s.g = b, side, 1 if side == "L" else -1; V = b.V(b.find("brow", side)[0]); y = s.g * (V[:, 1] - b.mid); X = np.vstack(st["shape"]); s.k = np.ptp(y) / np.ptp(X[:, 0]); s.o = np.array([(y.min() + y.max()) / 2, (V[:, 2].min() + V[:, 2].max()) / 2]) - s.k * (X.min(0) + X.max(0)) / 2; s.i = np.zeros(1, int); s.P = b.V(b.face)[:1]; n = b.find("brow", side)[0]; t = (y - y.min()) / np.ptp(y) * 2 - 1; F = np.vander(t, 4); s.moves = {k: np.full((1, 3), 1e-3) for k in b.keys(n)}; s.old = (lambda q: np.vander(np.clip((s.g * (q[:, 1] - b.mid) - y.min()) / np.ptp(y) * 2 - 1, -1.05, 1.05), 4), {k: np.linalg.lstsq(F, b.key(n, k), rcond=None)[0] for k in b.keys(n)})   # 動きは元の眉から。額の肌が動かない素体があるため
    at = Eye.at; world = Eye.world
    def weights(s, q): return np.ones((len(q), 1)), np.stack([s.g * (s.P[:, 1] - s.b.mid), s.P[:, 2]], 1)


class Lips:
    """口の、絵の座標（口の幅 1）と素体の間の写し。上唇の縁に留める。eye_part から目と同じ形で使う"""
    g = 1
    def __init__(s, b, st):
        s.b = b; n = b.face; V, T, k = b.V(n), b.T(n), b.kind(n); w = weld(V, 1e-5); a = np.unique(w[T[np.isin(k, ("skin", "skin_plain"))]]); o = np.unique(w[T[k == "oral"]]); first = np.full(w.max() + 1, -1); first[w[::-1]] = np.arange(len(w))[::-1]; J = b.key(n, "jawOpen"); at = np.arange(len(V)); r = np.isin(w, np.intersect1d(a, o)); r &= np.abs(V[:, 2] - b.info["landmarks"]["mouth"][2]) < .25 * b.unit; low = J[:, 2] < .35 * J[r, 2].min(); s.all = at[r]; s.i = at[r & ~low]; s.i = s.i[np.argsort(V[s.i, 1])]; s.P = V[s.i]; y = V[s.all, 1]
        s.lo, s.hi = y.min(), y.max(); s.k = s.hi - s.lo; m = np.abs(s.P[:, 1] - b.mid) < .12 * s.k; mid = st["line"]; c = np.interp(0, mid[:, 0], mid[:, 1]); s.o = np.array([(s.lo + s.hi) / 2 - b.mid, np.median(s.P[m, 2]) - c * s.k]); s.moves = {q: b.key(n, q)[s.i] for q in b.keys(n)}; s.moves = {q: v for q, v in s.moves.items() if np.abs(v).max() > 2e-5}
    at = Eye.at; world = Eye.world
    def weights(s, q):
        """左右の位置で、縁の点の間を直線で結ぶ"""
        P = np.stack([s.P[:, 1] - s.b.mid, s.P[:, 2]], 1); o = np.flatnonzero(np.r_[True, np.diff(P[:, 0]) > 1e-4]); x = P[o, 0]; j = np.clip(np.searchsorted(x, q[:, 0]) - 1, 0, len(x) - 2); f = np.clip((q[:, 0] - x[j]) / (x[j + 1] - x[j]), 0, 1); W = np.zeros((len(q), len(P))); r = np.arange(len(q)); W[r, o[j]] += 1 - f; W[r, o[j + 1]] += f; return W, P


def round_smile(b, st):
    """口角を上げる動き（mouthSmileLeft・Right）で、口の線が まん中から口角へ まっすぐな「V」や「へ」にならないように、弧（2次）へ近づける。戻り値：直した量の最大 m"""
    names = [k for k in ("mouthSmileLeft", "mouthSmileRight") if k in b.keys(b.face)]
    if len(names) < 2 or (b.info.get("face_look") or {}).get("mouth_drawn"): return 0.
    E = Lips(b, st); c = (E.lo + E.hi) / 2 - b.mid; r = E.k / 2; y = np.linspace(-1, 1, 41); at = lambda v: np.array([np.average(v, weights=np.exp(-(((E.P[:, 1] - b.mid - c) / r - t) / .07) ** 2) + 1e-12) for t in y]); D = E.moves[names[0]] + E.moves[names[1]]; z0 = at(E.P[:, 2]); z = at(E.P[:, 2] + D[:, 2]); a, e = z[20], (z[0] + z[-1]) / 2; d = a + (e - a) * np.abs(y) ** 1.9 - z; d = (d + d[::-1]) / 2 * (1 - ss(.72, 1, np.abs(y))); mz = float(np.median(z0)); V = b.V(b.face); q = (V[:, 1] - b.mid - c) / r; h = V[:, 2] - np.interp(q, y, z0); T, kd = b.T(b.face), b.kind(b.face); teeth = np.zeros(len(V), bool); teeth[T[kd == "teeth"].ravel()] = True
    f = np.interp(q, y, d) * np.exp(-(h / (.62 * r)) ** 2) * (1 - ss(1., 1.9, np.abs(q))) * (V[:, 0] > b.info["landmarks"]["mouth"][0] - 1.6 * r) * ~teeth
    low = np.setdiff1d(E.all, E.i); P = V[low]; X = b.key(b.face, names[0])[low] + b.key(b.face, names[1])[low]; lw = lambda v: np.array([np.average(v, weights=np.exp(-(((P[:, 1] - b.mid - c) / r - t) / .07) ** 2) + 1e-12) for t in y]); gap = np.maximum((z - z0) - (lw(P[:, 2] + X[:, 2]) - lw(P[:, 2])), 0) * (np.abs(y) < .97); gap *= gap.max() > 3e-4   # 笑うと下唇が遅れて、すき間が開く分
    f += np.interp(q, y, gap) * np.where(h <= 0, np.exp(-(h / (.5 * r)) ** 2), 0) * (np.abs(q) < 1) * (V[:, 0] > b.info["landmarks"]["mouth"][0] - 1.6 * r) * ~teeth * ~np.isin(np.arange(len(V)), E.i)
    for k, g in zip(names, (1, -1)): K = b.key(b.face, k); K[:, 2] += f * ss(-.25, .25, g * q); b.put(b.face, None, {k: K})
    return float(np.abs(d).max())


def smile(b, st):
    """閉じた口の線を、絵の弧に合わせる。口のまわりの肌と口の中を、同じなめらかな量だけ上下に動かす（歯は動かさない）"""
    E = Lips(b, st); line = E.at(st["line"]); y = np.linspace(E.lo, E.hi, 41) - b.mid; P = E.P; o = np.argsort(P[:, 1]); now = np.array([np.average(P[:, 2], weights=np.exp(-((P[:, 1] - b.mid - v) / (.03 * E.k)) ** 2) + 1e-12) for v in y]); c = (E.lo + E.hi) / 2 - b.mid; w = np.ptp(line[:, 0]); t = np.interp((y - c) / E.k, (line[:, 0] - line[:, 0].mean()) / w, line[:, 1]); d = t - now; d = (d + d[::-1]) / 2; r = E.k * .5; mz = float(np.median(now)); most = 0.
    if (b.info.get("face_look") or {}).get("mouth_drawn"): return 0.   # この絵の弧に、もう合わせてある
    for n in b.names:
        V = b.V(n); q = V[:, 1] - b.mid; k = (np.abs(q - c) < 2.4 * r) & (np.abs(V[:, 2] - mz) < 1.6 * r) & (V[:, 0] > b.info["landmarks"]["mouth"][0] - 1.6 * r)
        if n == b.face: T, kd = b.T(n), b.kind(n); teeth = np.zeros(len(V), bool); teeth[T[kd == "teeth"].ravel()] = True; k &= ~teeth
        elif n != "Mouth.Line": continue
        z = V[k, 2] - np.interp(q[k], y, now); f = np.exp(-(z / (.62 * r)) ** 2) * (1 - ss(1., 2.2, np.abs(q[k] - c) / r)); V[k, 2] += np.interp(q[k], y, d) * f; most = max(most, float(np.abs(d).max())) if k.any() else most; b.put(n, V)
    E = Lips(b, st); low = np.setdiff1d(E.all, E.i); V = b.V(b.face); lay = lambda i: np.array([np.average(V[i, 2], weights=np.exp(-((V[i, 1] - b.mid - v) / (.06 * E.k)) ** 2) + 1e-12) for v in y]); a_, l_ = lay(E.i), lay(low); gap = np.maximum(a_ - l_, 0)   # 休止で開いている唇のすき間は、下唇を上げて閉じる（口の線の部品で隠す作りの素体のため）
    if gap.max() > 3e-4: q = V[:, 1] - b.mid; h = V[:, 2] - np.interp(q, y, l_); T, kd = b.T(b.face), b.kind(b.face); teeth = np.zeros(len(V), bool); teeth[T[kd == "teeth"].ravel()] = True; k = (h < 2e-4) & (h > -1.6 * r) & (np.abs(q - c) < r * 1.05) & (V[:, 0] > b.info["landmarks"]["mouth"][0] - 1.6 * r) & ~teeth & ~np.isin(np.arange(len(V)), E.i); V[k, 2] += np.interp(q[k], y, gap) * np.exp(-(h[k] / (.55 * r)) ** 2); b.put(b.face, V)
    L = b.info["landmarks"]["mouth"]; L[2] = float(L[2] + np.interp(0, y, d)); return most


def ears(b, aspect):
    """横から見た耳の範囲 → {"L": (x の始め, 終わり, z の始め, 終わり)}。耳の後ろの縁は、横から見ると奥へ急に落ちる。その段を探し、前の端は絵の耳の縦横比 aspect から決める"""
    from scipy.ndimage import label
    L = b.info["landmarks"]; u = b.unit; P = [(b.V(n), b.T(n)[np.isin(b.kind(n), ("skin", "skin_plain"))]) for n in b.names if b.kinds(n) & {"skin", "skin_plain"}]; o = np.cumsum([0] + [len(v) for v, _ in P]); V = np.concatenate([v for v, _ in P]); T = np.concatenate([t + k for (_, t), k in zip(P, o)]); T = T[V[T].mean(1)[:, 2] > L["chin"][2] - .3 * u]; tr = Tree(V, T); out = {}
    h = .0125 * u; xs = np.arange(L["eye"][0] - 2.0 * u, L["eye"][0] - .45 * u, h); zs = np.arange(L["chin"][2] + .1 * u, L["eye"][2] + .65 * u, h); X, Z = np.meshgrid(xs, zs, indexing="ij")
    for sd, g in (("L", 1), ("R", -1)):
        O = np.stack([X.ravel(), np.full(X.size, b.mid + g * 3 * u), Z.ravel()], 1); d, _ = tr.ray(O, np.broadcast_to([0., -g, 0], O.shape)); s = np.where(np.isfinite(d), 3 * u - d, 0).reshape(X.shape); s = np.where(s > .25 * u, s, 0); m = np.zeros(X.shape, bool); m[1:] |= s[1:] - s[:-1] > .045 * u; m[:, 1:] |= np.abs(np.diff(s, axis=1)) > .045 * u; m &= s > .4 * u; lb, n = label(m, np.ones((3, 3))); best = None
        for i in range(1, n + 1):
            p, q = np.nonzero(lb == i); t = np.ptp(q) * h
            if .28 * u < t < .95 * u and (best is None or t > best[1] - best[0]): best = (zs[q.min()], zs[q.max()], xs[p.min()])
        if best: z0, z1, x0 = best; out[sd] = (x0, x0 + aspect * (z1 - z0), z0, z1)
    return out


def split(b, n, chart):
    """面ごとの図の番号 chart が違う所で、点を分ける（増えた点は後ろに足す）。戻り値：点ごとの図の番号"""
    i = b.i(n); T = b.T(n); N = len(b.V(n)); own = np.full(N, -1); own[T[::-1].ravel()] = np.repeat(chart[::-1], 3); bad = own[T] != chart[:, None]; key = T * 16 + (chart[:, None] + 1); u, inv = np.unique(key[bad], return_inverse=True); src = u // 16; T = T.copy(); T[bad] = N + inv.ravel(); ext = lambda v: np.concatenate([v, v[src]]); own = np.r_[own, u % 16 - 1]
    for k in ("V", "uv", "col", "W"): b.z[f"{i}_{k}"] = ext(b.z[f"{i}_{k}"])
    for a in range(len(b.keys(n))): h, d = b.z[f"{i}_k{a}i"], b.z[f"{i}_k{a}d"]; full = np.full(N, -1); full[h] = np.arange(len(h)); q = np.flatnonzero(full[src] >= 0); b.z[f"{i}_k{a}i"], b.z[f"{i}_k{a}d"] = np.r_[h, N + q].astype(np.int32), np.concatenate([d, d[full[src][q]]])
    b.z[f"{i}_T"] = T.astype(np.int32); b.more = src if n == b.face else getattr(b, "more", None); return own


SIDE = 2048       # 肌の画像の大きさ。上の 3/4 が顔の正面、下の左右が耳
FRONT, EAR = .75, .22
EAR_DEEP = 1.35   # 耳の溝の濃さ（1 が絵のまま）。描くときの光で薄まる分


def paint_skin(b, st, amount=1.):
    """頬の赤み・鼻の印・ふたえの桃色・唇・耳の溝を、肌の画像にして貼る。正面から写した図と、真横から写した耳の図に分けるので、網目には頼らない"""
    import cv2
    L = b.info["landmarks"]; u = b.unit; n = b.face; S = st["skin"]; R = S["ratio"]; img = np.ones((SIDE, SIDE, 3), np.float32); f = int(SIDE * FRONT); half = 1.25 * u; z0, z1 = L["chin"][2] - .35 * u, L["chin"][2] - .35 * u + 2.5 * u   # 図の範囲 m
    # 図の画素 → 絵の画素。高さは目・鼻・口・あごの目印で合わせる
    y = b.mid + (np.arange(f) + .5) / f * 2 * half - half; z = z1 - (np.arange(f) + .5) / f * (z1 - z0); ez, eh = S["eye"]; k = eh / abs(L["eye"][1] - b.mid); a = [L["chin"][2], L["mouth"][2], L["nose"][2], L["eye"][2]]; q = [S["chin"], S["mouth"], S["nose"], ez]; pz = np.interp(z, a, q); sc = (S["chin"] - ez) / (a[3] - a[0]); pz = np.where(z > a[3], ez - (z - a[3]) * sc, np.where(z < a[0], S["chin"] + (a[0] - z) * sc, pz)); px = S["eyemid"] + (y - b.mid) * k; mx, mz = np.meshgrid(px.astype(np.float32), pz.astype(np.float32)); img[:f, :f] = cv2.remap(R, mx, mz, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(1, 1, 1))
    E = ears(b, st["ear"]["ratio"].shape[1] / st["ear"]["ratio"].shape[0]) if st.get("ear") else {}; es = int(SIDE * EAR); cell = {}
    for c, sd in enumerate("LR"):
        if sd not in E: continue
        x0, y0 = c * (es + 16) + 8, f + 16; r = np.clip(st["ear"]["ratio"], 0, 1) ** EAR_DEEP; h, w = r.shape[:2]; img[y0:y0 + es, x0:x0 + es] = cv2.resize(r, (es, es), interpolation=cv2.INTER_CUBIC); cell[sd] = (x0 / SIDE, y0 / SIDE, es / SIDE)
    img = 1 + (np.clip(img, 0, 1) - 1) * amount; mats = [m for m in b.p(n)["mats"] if b.roles[m] in ("skin", "skin_plain") and b.info["materials"][m]["image"] in (None, "skin")]; blank = np.array([.97, .97]); done = {}
    for part in [p for p in b.names if set(b.p(p)["mats"]) & set(mats) or b.kinds(p) == {"skin"} and any(b.info["materials"][m]["image"] in (None, "skin") for m in b.p(p)["mats"])]:
        i = b.i(part); V, T = b.V(part), b.T(part); M = np.array([m in mats for m in b.p(part)["mats"]])[b.z[f"{i}_mat"].astype(int)] if part == n else np.ones(len(T), bool); N = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); N = unit(N); C = V[T].mean(1); ch = np.where(M, 3, -1)
        for c, sd in enumerate("LR"):
            if sd in E: g = 1 if sd == "L" else -1; a0, a1, b0, b1 = E[sd]; e = .02 * u; ch[M & (C[:, 0] > a0 - e) & (C[:, 0] < a1 + e) & (C[:, 2] > b0 - e) & (C[:, 2] < b1 + e) & (g * (C[:, 1] - b.mid) > .3 * u) & (N[:, 1] * g > .02)] = 1 + c
        if part == n: ch[(ch == 3) & (N[:, 0] > .12) & (np.abs(C[:, 1] - b.mid) < half * .97) & (C[:, 2] > z0) & (C[:, 2] < z1) & (C[:, 0] > L["eye"][0] - .62 * u)] = 0
        if part == n:      # 正面の図は、横を向いた面には貼れない。貼れる範囲の縁の手前で、頬の色を肌の色へ消す（消さないと、赤みの端がギザギザに切れる）
            out = (ch == 3) & (C[:, 0] > L["eye"][0] - .62 * u) & (np.abs(C[:, 1] - b.mid) > .4 * u); g_ = np.linspace(L["mouth"][2] - .1 * u, L["eye"][2] + .1 * u, 40); d_ = np.abs(C[:, 1] - b.mid); lim = np.array([d_[out & (np.abs(C[:, 2] - v) < .05 * u)].min(initial=9.) for v in g_])
            k_ = np.exp(-.5 * (np.arange(-6, 7) / 2.) ** 2); lim = np.convolve(np.pad(lim, 6, "edge"), k_ / k_.sum(), "valid"); edge = np.interp(z, g_[::1], lim); fade = ss(0, .16 * u, (edge - .02 * u)[:, None] - np.abs(y - b.mid)[None, :]) if np.isfinite(lim).all() else np.ones((f, f)); at = ss(g_[0], g_[0] + .1 * u, z) * (1 - ss(g_[-1] - .1 * u, g_[-1], z)); fade = 1 - (1 - fade) * at[:, None]; img[:f, :f] = 1 + (img[:f, :f] - 1) * fade[..., None].astype(np.float32)
        if (ch < 0).all(): continue
        own = split(b, part, ch); V = b.V(part); uv = b.z[f"{i}_uv"].astype(float); uv[own == 3] = blank; k0 = own == 0; uv[k0] = np.stack([(V[k0, 1] - b.mid + half) / (2 * half), (z1 - V[k0, 2]) / (z1 - z0)], 1) * FRONT
        for c, sd in enumerate("LR"):
            k = own == 1 + c
            if k.any(): a0, a1, b0, b1 = E[sd]; o = cell[sd]; uv[k] = np.stack([o[0] + np.clip((a1 - V[k, 0]) / (a1 - a0), 0, 1) * o[2], o[1] + np.clip((b1 - V[k, 2]) / (b1 - b0), 0, 1) * o[2]], 1)
        b.z[f"{i}_uv"] = uv.astype(np.float32); done[part] = np.bincount(ch + 1, minlength=5).tolist()
        for m in b.p(part)["mats"]:
            if (part != n or m in mats) and b.info["materials"][m]["image"] is None: b.info["materials"][m]["image"] = "skin"
    # 点の色に入っていた古い赤み・しみは、顔の範囲だけ肌の色へそろえる
    i = b.i(n); col = b.z[f"{i}_col"].astype(float); V = b.V(n); T = b.T(n); kd = b.kind(n); mm = b.z[f"{i}_mat"].astype(int); sk = np.isin(mm, [b.p(n)["mats"].index(m) for m in mats if b.info["materials"][m]["vcol"]]); t = np.unique(T[sk]); keep = np.setdiff1d(t, np.unique(T[~sk])); top = V[:, 2] > L["eye"][2] + .45 * u; ref = np.median(col[np.intersect1d(t, np.flatnonzero(top & (V[:, 0] > L["eye"][0] - .5 * u)))], 0) if len(t) else None
    if len(t): w = ss(L["chin"][2] - .02 * u, L["chin"][2] + .12 * u, V[t, 2]) * ss(L["eye"][0] - 2.4 * u, L["eye"][0] - 2.0 * u, V[t, 0]); col[t] += (ref - col[t]) * w[:, None]; b.z[f"{i}_col"] = col.astype(np.float32)
    srgb = np.where(img <= .0031308, img * 12.92, 1.055 * np.clip(img, 1e-9, None) ** (1 / 2.4) - .055); b.info["images"]["skin"] = "skin.png"; b.info.setdefault("face_look", {})["nose_drawn"] = True; return (np.clip(srgb, 0, 1) * 255).round().astype(np.uint8), dict(耳={k: [round(float(x) * 1000, 1) for x in v] for k, v in E.items()}, 図ごとの面=done)


def wear(base, st, name):
    """見た目 st（絵のパスか、read の戻り値）を素体 base に付けて、assets/base/<name>/ に書く。戻り値 (フォルダ, 測った値の辞書)"""
    from PIL import Image
    st = read(st) if isinstance(st, (str, Path)) else st
    b = Body(base); rep = {}; frames = {}
    for sd in "LR":
        s = st["eye"]; E = Eye(b, sd, s); fr, mv = reshape_eye(b, E); rep[f"閉じた線を直した量 mm・{sd}"] = round(natural_shut(b, Eye(b, sd, s)) * 1000, 2); box = E.box; frames[sd] = fr; rep[f"まぶたの縁を動かした量 mm・{sd}"] = round(mv * 1000, 2); E = Eye(b, sd, s | dict()); lo, hi = box; J = np.vstack([s["up"], s["low"]]); E.k = (hi - lo)[0] / np.ptp(J[:, 0]); E.o = (lo + hi) / 2 - E.k * (J.min(0) + J.max(0)) / 2; ball = Ball(b, E)
        c = E.o; R = 1.6 * E.k; lo3, hi3 = np.array([-9, E.g * c[0] + b.mid - R, c[1] - R]), np.array([9, E.g * c[0] + b.mid + R, c[1] + R]); skins = {"box": (lo3, hi3)}; skins[()] = Skin(b, None, skins["box"]); shut = next(k for k in E.moves if "Blink" in k); skins[((shut, 1.),)] = Skin(b, {shut: 1.}, skins["box"]); ball.fit_lids(b, E, skins[()], skins[((shut, 1.),)]); rep[f"眼球の面・{sd}"] = dict(ずれ_mm=round(ball.err * 1000, 3), 奥へ_mm=round(ball.back * 1000, 2), すき間_mm=round(ball.room * 1000, 2)); iris(b, E, s, ball, skins[()], skins[((shut, 1.),)]); b.drop([n for r in ("lash", "line") for n in b.find(r, sd)])
        b.material("Lash.Drawn", "lash", "lash"); b.material("Lash.Drawn.Low", "lash", "lash"); b.material("Lash.Drawn.Fold", "line", "lash")
        rep[f"まつ毛の点・{sd}"] = eye_part(b, E, f"Lash.Upper.{sd}", s["lash"], "Lash.Drawn", s, .012, .018, True, skins=skins, ball=ball)
        if s["under"]: eye_part(b, E, f"Lash.Lower.{sd}", s["under"], "Lash.Drawn.Low", s, .008, skins=skins, ball=ball)
        if s["fold"]: eye_part(b, E, f"Lash.Fold.{sd}", s["fold"], "Lash.Drawn.Fold", s, .006, stick="arc", skins=skins, ball=ball)
    pic = {}
    if st.get("brow"):
        b.material("Brow.Drawn", "brow", "brow"); pic["brow"] = st["brow"]["image"]; b.info["images"]["brow"] = "brow.png"
        for sd in "LR":
            E = Brow(b, sd, st["brow"]); c = E.o; R = 1.1 * E.k; skins = {"box": (np.array([-9, E.g * c[0] + b.mid - R, c[1] - R]), np.array([9, E.g * c[0] + b.mid + R, c[1] + R]))}; skins[()] = Skin(b, None, skins["box"]); b.drop(b.find("brow", sd)); eye_part(b, E, f"Brow.{sd}", st["brow"]["shape"], "Brow.Drawn", st["brow"], .012, step=.03, stick=True, skins=skins, ball=lambda q: np.full(len(q), -9.))
    if st.get("mouth"):
        rep["口の線を動かした量 mm"] = round(smile(b, st["mouth"]) * 1000, 2); rep["笑いの弧を直した量 mm"] = round(round_smile(b, st["mouth"]) * 1000, 2); E = Lips(b, st["mouth"]); c = E.P.mean(0); R = 1.3 * E.k; skins = {"box": (np.array([-9, c[1] - R, c[2] - R]), np.array([9, c[1] + R, c[2] + R]))}; skins[()] = Skin(b, None, skins["box"]); b.drop(["Mouth.Line"]); b.material("Mouth.Line.Drawn", "line", "mouth"); eye_part(b, E, "Mouth.Line", st["mouth"]["lash"], "Mouth.Line.Drawn", st["mouth"], .012, step=.03, skins=skins, ball=lambda q: np.full(len(q), -9.)); pic["mouth"] = st["mouth"]["image"]; b.info["images"]["mouth"] = "mouth.png"
    if st.get("skin"): pic["skin"], rep["肌"] = paint_skin(b, st)
    L = b.info.setdefault("face_look", {}); L["eye_frame"] = frames["L"]; L["mouth_drawn"] = bool(st.get("mouth")); L.setdefault("color", {}).update(iris_image=True, socket="#f3eef2"); b.info["images"] |= dict(iris="iris.png", lash="lash.png"); d = b.save(name, ("iris.png", "lash.png", "skin.png", "mouth.png", "brow.png"))
    for f, a in ({k: st["image"][k] for k in ("iris", "lash")} | pic).items(): Image.fromarray(a).save(d / f"{f}.png")
    return d, rep


def read(img, box=None, marks=None, side="L", profile=None, profile_box=None):
    """正面の絵 → 見た目の値。marks: 目印（look.read の戻り値か JSON）。side: きれいに読める方の目。profile: 同じ高さに並んだ横顔の絵（髪なし。無ければ耳は塗らない）"""
    from . import look, paint
    if isinstance(img, (str, Path)) and box is None and profile is None and profile_box is None: q = look.panels(look.load(img)); box, profile_box = q["front"], q["profile"]   # 三面図は自動で分ける
    im = look.load(img) if not isinstance(img, np.ndarray) else img; im = im if box is None else im[int(box[1]):int(box[3]), int(box[0]):int(box[2])].copy(); J = json.loads(Path(marks).read_text("utf8")) if isinstance(marks, (str, Path)) else marks or look.read(im); e = look.eye_style(im, J, side); e.pop("debug"); I, _ = paint.iris(im, J, side, 1024)
    I = I[:, ::-1] if side == "R" else I; ear = None
    if (profile is not None or profile_box is not None) and J.get("ear"):
        p = look.load(img if profile is None else profile); p = p if profile_box is None else p[int(profile_box[1]):int(profile_box[3]), int(profile_box[0]):int(profile_box[2])].copy(); q = next(iter(J["ear"].values())); ear = look.ear_paint(p, q["top"][1], q["bottom"][1])
    q = look.mouth_style(im, J); q.pop("debug"); w = look.brow_style(im, J, side); w and w.pop("debug"); return dict(eye=e, mouth=q, brow=w, skin=look.skin_paint(im, J, e), ear=ear, marks=J, image=dict(iris=I, lash=e["image"]))
