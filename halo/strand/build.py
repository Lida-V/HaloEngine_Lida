# Copyright (c) 2026 Lida
"""JSON → 房の一覧 → 部品。大きな房で輪郭を決め、中・小の束を補う。"""
from dataclasses import dataclass
import numpy as np
from ..core.geom import *
from .wire import curve, dice, normalize
from .lock import Lock, clear, make_lock


@dataclass
class Strands:
    locks: list
    doc: dict
    def of(s, level): return [q for q in s.locks if q.level == level]
    def get(s, id): return next(q for q in s.locks if q.id == id)


def _guide(doc, g, head):
    S = doc["settings"]; W = [w for w in doc["wires"] if w["group"] == g["id"]]; n = max(S["rings"], int(abs(g["twist"]) / 6) + 1); C = [curve(w["points"], w["radius"] * S["scale"], n) for w in W]; P = np.array([c[0] for c in C]); R = np.array([c[1] for c in C]); L = float(np.mean([c[2] for c in C])); out = P[:, 1].mean(0) - head.C if head else np.array([1., 0, 1.]); m = S["sides"] if g["level"] == "large" else max(8, S["sides"] // 2 + S["sides"] // 2 % 2); m = max(m, 8 + 4 * len(W)) if len(W) > 1 else m    # 分割が粗すぎると、ねじれた薄い断面の表と裏が触れる
    make = lambda p: make_lock(g["id"], p, R, L, g, m, dice(doc["seed"], g["id"]), out, head and head.C, g["level"], g["order"], g["chain"])
    if not head: return make(P)
    lift = g["order"] * S["layer"] * ss(0, .25, np.linspace(0, 1, n)); return clear(make, P, head, S["gap"], S["root_free"], L, lift)


def _one(doc, id, level, p, r, q, head, out, parent, order, chain, gap):
    S = doc["settings"]; m = max(8, S["sides"] // 2 + S["sides"] // 2 % 2); p, r, L = curve(p, r, max(6, S["rings"] * (3 if level == "mid" else 2) // 4)); make = lambda P: make_lock(id, P, r[None], L, q, m, dice(doc["seed"], id + "/溝"), out, head and head.C, level, order, chain, parent)
    return clear(make, p[None], head, gap, S["root_free"], L) if head else make(p[None])


def _at(a, t): x = np.linspace(0, 1, len(a)); return np.stack([np.interp(t, x, a[:, i]) for i in range(a.shape[1])], 1) if a.ndim == 2 else np.interp(t, x, a)


def _mids(doc, big, q0, head):
    """groups に書いた順で隣り合う大きな房の間へ、少し奥・少し短い束を置く"""
    S = doc["settings"]; out = []
    for A, B in zip(big, big[1:]):
        if np.linalg.norm(A.path - B.path, axis=1).mean() > S["max_gap"] or not (q0[A.id]["fill"] and q0[B.id]["fill"]): continue
        for i in range(S["mid"]):
            id = f"{A.id}+{B.id}/中{i}"; rng = dice(doc["seed"], id); q = {**q0[A.id]}; j = q["jitter"]; f = (i + .5 + .3 * j * rng.uniform(-1, 1)) / S["mid"]; ln = S["mid_length"] * (1 - .10 * j * rng.uniform(0, 1)); s = np.linspace(0, 1, 12); a, b = _at(A.path, s * ln), _at(B.path, s * ln); u = unit(_at(A.U, s * ln) + _at(B.U, s * ln)); d = np.linalg.norm(a - b, axis=1)
            f = (.5 + (f - .5) * (.35 + .4 * s))[:, None]     # すき間は毛先へ開くので、束も毛先へ向けて散らす
            p = a * (1 - f) + b * f - u * (.55 * (_at(A.thick, s * ln) * (1 - f[:, 0]) + _at(B.thick, s * ln) * f[:, 0]) * ss(0, .2, s))[:, None]; f = f[:, 0]; r = np.clip(.42 * d / S["mid"] ** .6, .003, .7 * min(A.half.max(), B.half.max())); q["tip"] = min(1, q["tip"] + .1); q["tilt"] = q["twist"] = 0
            out.append(_one(doc, id, "mid", p, r, q, head, u[0], (A.id, B.id), min(A.order, B.order) - 1, A.chain if f[-1] < .5 else B.chain, S["gap"] * .5))
    return out


def _smalls(doc, big, q0, head):
    """大きな房の表に沿って途中から分かれる細い束。根元は房の中に隠す"""
    S = doc["settings"]; out = []
    for A in big:
        if not q0[A.id]["fill"]: continue
        for i in range(S["small"]):
            id = f"{A.id}/小{i}"; rng = dice(doc["seed"], id); q = {**q0[A.id]}; j = q["jitter"]; sg = 1 if (i + int(dice(doc["seed"], A.id + "/側").integers(2))) % 2 else -1; xi = sg * (.52 + .22 * j * rng.uniform(-1, 1)); t0, t1 = .22 + .16 * j * rng.uniform(0, 1), .93 - .16 * j * rng.uniform(0, 1); s = np.linspace(0, 1, 12); t = t0 + (t1 - t0) * s
            h = A.m // 2; cx = A.x[:h][::-1]; k = np.clip(t * (A.n - 1), 0, A.n - 1.001); i0 = k.astype(int); fr = k - i0; row = np.array([np.interp(xi, cx, A.top[z][::-1]) for z in range(A.n)]); top = row[i0] * (1 - fr) + row[i0 + 1] * fr; H, th = _at(A.half, t), _at(A.thick, t); up = unit(_at(A.U, t)); sd = unit(_at(A.S, t))
            width = S["small_width"] * A.half.max() * (1 + .3 * j * rng.uniform(-1, 1)); lim = H + S["stray"] * s ** 2; x = np.clip(xi * H + sg * S["stray"] * s ** 2, -lim, lim); y = top + th * (-.95 + .98 * ss(-.1, .85, s)) - .15 * width * q["flat"]
            p = _at(A.path, t) + sd * x[:, None] + up * y[:, None]; q["tip"], q["root"], q["groove"], q["wrap"], q["tilt"], q["twist"] = .85, .35, 0, 0, 0, 0; q["flat"] = min(1.2, q["flat"] * 1.25); out.append(_one(doc, id, "small", p, np.full(12, width), q, head, up[0], (A.id,), A.order + 1, A.chain, S["gap"])); out[-1].span = (t0, t1)
    return out


def build(doc, head=None):
    """JSON の中身 → Strands。head を渡さなければ、頭との当たりを見ない"""
    d = normalize(doc); q0 = {g["id"]: g for g in d["groups"]}; L = [_guide(d, g, head) for g in d["groups"]]; big = [q for q in L if q.level == "large"]; return Strands(L + _mids(d, big, q0, head) + _smalls(d, big, q0, head), d)


def _pack(sizes, pad):
    """長方形を実寸の比のまま正方形へ並べる → 左下の位置と一辺"""
    o = np.argsort([-h for _, h in sizes], kind="stable"); side = np.sqrt(sum((w + pad) * (h + pad) for w, h in sizes))
    while True:
        side *= 1.03; x = y = pad; row = 0.; pos = [None] * len(sizes); ok = True
        for i in o:
            w, h = sizes[i]
            if x + w + pad > side: x, y, row = pad, y + row + pad, 0.
            if x + w + pad > side or y + h + pad > side: ok = False; break
            pos[i] = (x, y); x += w + pad; row = max(row, h)
        if ok: return pos, side


def to_part(st, name="Halo_Strands", weights=None):
    """1 つの部品にする。UV は房ごとに 1 列（根元が上・毛先が下）、ふたはその上下。weld で継ぎ目をつなぐ"""
    A, B = lin(st.doc["color"]["root"]), lin(st.doc["color"]["tip"]); size = []; info = []
    for q in st.locks:
        g = q.grid(); per = np.linalg.norm(np.roll(g, -1, 1) - g, axis=2).sum(1).max(); capr, capt = (np.ptp(((g[i] - q.path[i]) * q.U[i]).sum(1)) for i in (0, -1)); e = .001; size.append((max(per, 2.2 * q.half[0]), q.length + capr + capt + 2 * e)); info.append((per, capr, capt, e))
    pos, side = _pack(size, .003); V, T, UV, C, G, K, own, n, nw = [], [], [], [], [], [], [], 0, 0
    for z, q in enumerate(st.locks):
        g = q.grid(); N, m = q.n, q.m; per, capr, capt, e = info[z]; x0, y0 = pos[z]; hi = y0 + capt + e + q.length; i, j = np.meshgrid(np.arange(N), np.arange(m + 1), indexing="ij"); ids = (i * m + j % m).ravel(); uv = np.stack([x0 + per * (1 - j / m), hi - q.length * i / (N - 1)], -1).reshape(-1, 2); face = grid_faces(N, m + 1, False)
        def cap(r, y, s): d = g[r] - q.path[r]; a, b = (d * q.S[r]).sum(1), (d * q.U[r]).sum(1); return np.stack([x0 + (s * a - (s * a).min()), y + b - b.min()], -1)
        o = N * (m + 1); ids = np.r_[ids, np.arange(m), np.arange(m) + (N - 1) * m]; uv = np.r_[uv, cap(0, hi + e, -1), cap(N - 1, y0, 1)]; k = m // 2 - 1; cr, ct = q.F[-2 * k:-k] + o, q.F[-k:] - (N - 1) * m + o + m; f = np.r_[face, cr, ct]
        t = np.linspace(0, 1, N)[ids // m]; x = q.x[ids]; tone = 1 + .07 * dice(st.doc["seed"], (q.parent[0] if q.level == "small" else q.id) + "/色").uniform(-1, 1) - (.10 if q.level == "mid" else 0); mix = ss(.35, 1, q.span[0] + (q.span[1] - q.span[0]) * t)[:, None]; c = (A * (1 - mix) + B * mix) * (tone * (1 - (.16 if q.level != "small" else .05) * np.abs(x) ** 3))[:, None]; V.append(q.V[ids]); T.append(tris(f)[0] + n); UV.append(uv / side); C.append(np.clip(c, 0, 1)); G.append(ids + nw); K.append(1 - .7 * ss(.7, 1, t)); own.append(np.full(len(ids), z)); n += len(ids); nw += len(q.V)
    V = np.concatenate(V); p = Part(name, V, np.concatenate(T), [Material(name.replace("_", " "), (1., 1., 1.), "hair", vcol=True, sphere=.18, ink=.8)], uv=np.concatenate(UV), col=np.concatenate(C), ink=np.concatenate(K), W=weights(np.concatenate(own), st) if callable(weights) else {"Head": np.ones(len(V))}, weld=np.concatenate(G)); p.own = np.concatenate(own); return p


def as_hair(q, tone=1.):
    """自動の髪の組み立て（房の辞書の一覧）へそのまま足せる形"""
    return dict(V=q.V, F=tris(q.F)[0], t=q.t, x=q.x, chain=q.chain, path=q.path, cut=0, tone=tone)
