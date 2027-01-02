# Copyright (c) 2026 Lida
"""カメラ。カットごとの指定（または画面の中の位置と大きさ）から、コマごとのカメラを解く。世界の座標。
画面の位置は 左上 (0,0)・右下 (1,1)。大きさは、対象の高さが画面の高さに占める割合。"""
import math
from dataclasses import dataclass, field
import numpy as np
from ..core.geom import unit
from ..core.render import look_at, perspective, fov_of
from . import dims as M

# 素体を渡さないときの対象の高さ m（身長 1.58 のとき。渡したときは dims.py が体から測る）と、何も書かないときの (大きさ, 画面の縦位置)
SIZE = dict(face=.212, bust=.62, body=1.58, feet=.22, hand=.20, hand_l=.20, hand_r=.20, foot_l=.22, foot_r=.22, hips=.45, point=.30)
DEFAULT = dict(face=(.42, .47), bust=(.80, .52), body=(.80, .52), feet=(.30, .55), hand=(.35, .5), point=(.35, .5))
NUM = ("yaw", "pitch", "distance", "lens", "roll", "x", "y", "size")
FROM = ("back", "side", "up")
ROOM = .10          # 地面からカメラまでの最小の高さ m
SCALARS = ("scale", "sizes")   # anchors のうち、コマごとの点でない物
BODY = .24          # 体の軸からカメラまでの最小の距離 m（身長 1.58 のとき）

# 型。書いた値が型より優先される
TYPES = {
    "front": {}, "three_quarter": dict(yaw=35, pitch=4), "side": dict(yaw=88), "back": dict(yaw=165, pitch=6),
    "push_in": dict(target="face", size=.24, lens=45, to=dict(size=.52)), "pull_out": dict(target="face", size=.5, lens=40, to=dict(target="body", size=.62)),
    "orbit": dict(target="bust", yaw=-50, pitch=4, to=dict(yaw=50)), "low": dict(target="body", pitch=-14, lens=26, size=.95, y=.5), "high": dict(target="body", pitch=38, lens=35, size=.7),
    "crane_up": dict(target="body", pitch=2, size=.85, to=dict(pitch=42, size=.5)), "dolly_zoom": dict(target="face", size=.4, lens=24, to=dict(lens=85)),
    "over_shoulder": {"target": "ahead", "from": dict(of="face", back=.62, side=.30, up=.06), "lens": 38, "x": .42, "y": .45},
    "pov": {"target": "ahead", "from": dict(of="face", back=-.16, side=0, up=0), "lens": 24}, "close_eyes": dict(target="face", size=1.25, lens=85, y=.5),
}
KEYS = {"reframe", "type", "target", "from", "to", "ease", "follow", "lag", "shake", "lock", "yaw_from", "keep_clear", *NUM}


@dataclass
class Shot:
    """1カットぶんのカメラ。start は動画の通しのコマ番号"""
    name: str; start: int; n: int; fps: int; aspect: float
    eye: np.ndarray; view: np.ndarray; lens: np.ndarray; want: np.ndarray; point: np.ndarray; height: np.ndarray; spec: dict = field(default_factory=dict); notes: list = field(default_factory=list)
    def fov(s, i): return fov_of(s.lens[i])
    def proj(s, i, far=1500.): return perspective(s.fov(i), s.aspect, far=far)
    def screen(s, P, i=None):
        """世界の点 → 画面の位置 (…,2)。i を省くと P は (コマ,3)"""
        V, l = (s.view, s.lens) if i is None else (s.view[i], s.lens[i]); return project(V, l, s.aspect, P)
    def focus(s): return -(np.einsum("fij,fj->fi", s.view[:, :3, :3], s.point) + s.view[:, :3, 3])[:, 2]   # 対象までの奥行き m（被写界深度用）


def tan_half(lens): return 13.5 / np.asarray(lens, float)


def project(view, lens, aspect, P):
    P = np.asarray(P, float); q = np.einsum("...ij,...j->...i", view[..., :3, :3], P) + view[..., :3, 3]; t = tan_half(lens); d = np.maximum(-q[..., 2], 1e-6); return np.stack([.5 + q[..., 0] / (2 * d * t * aspect), .5 - q[..., 1] / (2 * d * t)], -1)


def ease(kind, u):
    u = np.clip(u, 0, 1)
    if kind == "linear": return u
    if kind == "in": return u ** 3
    if kind == "out": return 1 - (1 - u) ** 3
    if kind == "snap": return 1 - (1 - np.clip(u * 3, 0, 1)) ** 4          # 一気に寄って止まる
    if kind == "smooth": return u ** 3 * (u * (6 * u - 15) + 10)
    raise ValueError(f"camera.ease: {kind!r} は使えません。使えるのは smooth, linear, in, out, snap")


def direction(yaw, pitch): y, p = np.radians(yaw), np.radians(pitch); return np.stack([np.sin(y) * np.cos(p), -np.cos(y) * np.cos(p), np.sin(p)], -1)


def aim(eye, point, x, y, lens, aspect, roll=0.):
    """カメラの位置を変えずに、point が画面の (x, y) に来る向きを解く → 行列 (…,4,4)"""
    eye, point = np.broadcast_arrays(np.asarray(eye, float), np.asarray(point, float)); sh = eye.shape[:-1]; t = tan_half(lens); a = (2 * np.asarray(x) - 1) * t * aspect; b = (1 - 2 * np.asarray(y)) * t; r = np.radians(roll)
    a, b = np.broadcast_to(a * np.cos(r) - b * np.sin(r), sh), np.broadcast_to(a * np.sin(r) + b * np.cos(r), sh)   # 傾ける前の画面での位置
    w = unit(point - eye); k = 1 / np.sqrt(1 + a * a + b * b); el = np.arcsin(np.clip(w[..., 2] / np.maximum(k * np.sqrt(1 + b * b), 1e-9), -1, 1)); ph = np.clip(el - np.arctan(b), -1.553, 1.553)
    fwd = k * (np.cos(ph) - b * np.sin(ph)); az = np.arctan2(w[..., 1], w[..., 0]) + np.arctan2(k * a, fwd)
    f = np.stack([np.cos(az) * np.cos(ph), np.sin(az) * np.cos(ph), np.sin(ph)], -1); R = np.stack([np.sin(az), -np.cos(az), 0 * az], -1); U = np.cross(R, f); c, s = np.cos(r), np.sin(r); c, s = (np.broadcast_to(q, sh)[..., None] for q in (c, s))
    R, U = R * c + U * s, U * c - R * s; M = np.zeros(sh + (4, 4)); M[..., :3, :3] = np.stack([R, U, -f], -2); M[..., :3, 3] = -np.einsum("...ij,...j->...i", M[..., :3, :3], eye); M[..., 3, 3] = 1; return M


def framing_lock(view, lens, point, new_lens, size=True, position=True):
    """レンズだけ替えて、point の画面での位置と大きさを保つ（向きは変えず、カメラを動かす）→ 新しい行列"""
    q = view[:3, :3] @ np.asarray(point, float) + view[:3, 3]; d = -q[2]; r = new_lens / lens
    if d <= 0: raise ValueError("対象がカメラの後ろにあります")
    D = d * r if size else d; k = (D / d) / (r if position else 1.); M = view.copy(); M[:3, 3] += np.array([q[0] * k, q[1] * k, -D]) - q; return M


def smooth(a, sigma):
    """時間方向のならし。端は値を伸ばす"""
    if sigma < .3 or len(a) < 2: return a
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(a, sigma, axis=0, mode="nearest")


def noise(n, fps, hz, seed):
    """なめらかな乱れ −1〜1 (n,)"""
    r = np.random.default_rng(seed); t = np.arange(n) / fps; return sum(a * np.sin(2 * math.pi * hz * f * t + r.uniform(0, 6.283)) for f, a in ((.43, .5), (1., .32), (2.17, .18)))


def _merge(cam):
    cam = dict(cam or {}); bad = set(cam) - KEYS
    if bad: raise ValueError(f"camera: 知らない項目 {', '.join(sorted(bad))}。使えるのは {', '.join(sorted(KEYS))}")
    if "reframe" in cam:
        from .reframe import validate
        validate(cam["reframe"])
    ty = cam.pop("type", None)
    if ty is not None and ty not in TYPES: raise ValueError(f"camera.type: {ty!r} は使えません。使えるのは {', '.join(TYPES)}")
    base = TYPES.get(ty, {}); out = {**base, **cam}
    if "distance" in cam and "size" not in cam: out.pop("size", None)
    if isinstance(base.get("to"), dict) and isinstance(cam.get("to"), dict): out["to"] = {**base["to"], **cam["to"]}
    return out


def _keys(cam):
    """始まり＋to（1つ、または t つきの列）を、全部の値がそろったキーの列にする"""
    k = {q: cam[q] for q in (*NUM, "target", "from") if q in cam}; k.setdefault("target", "bust"); tg = k["target"]; d = DEFAULT.get(tg if isinstance(tg, str) and tg in DEFAULT else "hand" if isinstance(tg, str) and tg[:4] == "hand" else "feet" if isinstance(tg, str) and tg[:4] == "foot" else "point")
    for q, v in dict(yaw=0., pitch=0., lens=40., roll=0., x=.5, y=d[1]).items(): k.setdefault(q, v)
    if "distance" not in k and "from" not in k: k.setdefault("size", d[0])
    out = [(0., k)]; to = cam.get("to"); to = [] if to is None else [dict(to, t=1.)] if isinstance(to, dict) else to
    for q in to:
        q = dict(q); t = float(q.pop("t", 1.)); bad = set(q) - {*NUM, "target", "from"}
        if bad: raise ValueError(f"camera.to: 知らない項目 {', '.join(sorted(bad))}")
        n = {**out[-1][1], **q}
        if "distance" in q and "size" not in q: n.pop("size", None)
        if "size" in q and "distance" not in q: n.pop("distance", None)
        if t <= out[-1][0]: raise ValueError("camera.to: t は 0 より大きく、順に増やしてください")
        if isinstance(q.get("from"), dict): n["from"] = {**out[-1][1].get("from", {}), **q["from"]}
        out.append((t, n))
    for _, q in out:
        if "size" in q and (not math.isfinite(float(q["size"])) or float(q["size"]) <= 0.): raise ValueError("camera.size: 正の有限値にしてください")
        if "distance" in q and (not math.isfinite(float(q["distance"])) or float(q["distance"]) <= 0.): raise ValueError("camera.distance: 正の有限値にしてください")
    return out


def shot_frames(shots, fps):
    """カットごとの (始まりのコマ, コマ数)。秒を足してから丸めるので、長い動画でも音とずれない"""
    e = np.round(np.cumsum([0.] + [float(s["seconds"]) for s in shots]) * fps).astype(int); return [(int(a), max(1, int(b - a))) for a, b in zip(e[:-1], e[1:])]


def anchors(rig, D, P, root, height=1.58, marks=None):
    """動きの結果から、カメラが追う点を作る。D (骨,F,3,3)・P (骨,F,3) は骨格の座標、root は (4,4) か (F,4,4)、height は身長 m。
    marks: 素体（Base）か film.marks(素体)。渡すと、点の位置と対象の大きさをその体から決める"""
    m = M.of(marks); F = D.shape[1]; root = np.broadcast_to(root, (F, 4, 4)); A = {}
    def put(n, bone, rest): i = rig.i[bone]; q = P[i] + np.einsum("fij,j->fi", D[i], np.asarray(rest, float) - rig.H[i]); A[n] = np.einsum("fij,fj->fi", root[:, :3, :3], q) + root[:, :3, 3]
    H, T = rig.H, rig.T; i = rig.i; h = H[i["Head"]]
    put("face", "Head", m.face if m else h + M.OLD_HEAD); put("chest", "UpperChest", m.chest if m else H[i["UpperChest"]] + [.04, 0, .02]); put("hips", "Pelvis", H[i["Pelvis"]])
    for s in "LR": put(f"hand_{s.lower()}", f"Hand.{s}", (H[i[f"Hand.{s}"]] + T[i[f"Middle1.{s}"]]) / 2); put(f"foot_{s.lower()}", f"Foot.{s}", (H[i[f"Foot.{s}"]] + T[i[f"Foot.{s}"]]) / 2)
    b = m.bust if m else .55; A["bust"] = A["face"] * b + A["chest"] * (1 - b); A["feet"] = (A["foot_l"] + A["foot_r"]) / 2; put("crown", "Head", m.crown if m else M.OLD_CROWN); sole = np.minimum(A["foot_l"][:, 2], A["foot_r"][:, 2]) - (m.sole * height / m.height if m else .08 * height / 1.58)
    A["body"] = np.c_[(A["hips"][:, :2] * 2 + A["face"][:, :2]) / 3, (A["crown"][:, 2] + sole) / 2]; f = np.einsum("fij,fjk,k->fi", root[:, :3, :3], D[i["Pelvis"]], [1., 0, 0]); A["facing"] = np.degrees(np.unwrap(np.arctan2(f[:, 0], -f[:, 1]))); A["scale"] = height / 1.58
    if m: A["sizes"] = {k: v * height / m.height for k, v in m.sizes.items()}
    return A


def _target(A, name, F):
    """→ 点 (F,3), 高さ m, 種類"""
    k = float(A.get("scale", 1.))
    if not isinstance(name, str): return np.broadcast_to(np.asarray(name, float), (F, 3)).copy(), SIZE["point"], "point"
    if name == "hand": name = "hand_r"
    if name == "ahead": f = np.radians(np.broadcast_to(A.get("facing", 0.), (F,))); return A["face"] + 4 * np.stack([np.sin(f), -np.cos(f), 0 * f], -1), SIZE["point"], "point"
    if name not in A or name in SCALARS or name == "facing": raise ValueError(f"camera.target: {name!r} は使えません。使えるのは face, bust, body, chest, hips, hand_l, hand_r, foot_l, foot_r, feet, ahead, [x,y,z]")
    return np.broadcast_to(np.asarray(A[name], float), (F, 3)).copy(), A["sizes"].get(name, A["sizes"]["hips"]) if "sizes" in A else SIZE.get(name, SIZE["hips"]) * k, name


def _distance(size, h, lens, pitch, x, y, aspect, kind):
    """大きさから、カメラと対象の距離を解く。顔・手は丸い物、体は立った高さとみなす"""
    t = tan_half(lens); c = np.maximum(np.cos(np.radians(pitch)), .5) if kind in ("body", "bust") else 1.; a, b = (2 * x - 1) * t * aspect, (1 - 2 * y) * t; return h * c / (2 * t * size) * np.sqrt(1 + a * a + b * b)


def _blend(keys, u, kind):
    """キーの間を補う。距離・レンズ・大きさは比で動かす（寄る速さが一定に見える）"""
    ts = np.array([t for t, _ in keys]); i = np.clip(np.searchsorted(ts, u, "right") - 1, 0, max(len(ts) - 2, 0)); j = np.minimum(i + 1, len(ts) - 1); w = np.where(j > i, ease(kind, (u - ts[i]) / np.maximum(ts[j] - ts[i], 1e-9)), 0.); return i, j, w


def _solve(s, n, start, fps, A, height, aspect, seed):
    cam = _merge(s.get("camera")); keys = _keys(cam); F = n; at = slice(start, start + n); u = np.arange(n) / max(n - 1, 1); notes = []; sc = float(A.get("scale", 1.))
    B = {k: (v if k in SCALARS or np.ndim(v) == 0 else np.asarray(v, float)[at] if len(v) > 1 else np.broadcast_to(np.asarray(v, float), (n,) + np.shape(v)[1:])) for k, v in A.items()}; i, j, w = _blend(keys, u, cam.get("ease", "smooth")); K = [k for _, k in keys]
    if "reframe" in cam:
        from .reframe import original_space
        B = original_space(s, B, height)
    follow = cam.get("follow", True); fo = 1. if follow is True else 0. if follow is False else float(follow); lag = float(cam.get("lag", .12)) * fps
    face = np.broadcast_to(np.asarray(B.get("facing", 0.), float), (n,)); fr = cam.get("yaw_from", "start"); base = dict(start=np.full(n, face[0]), body=smooth(face, .3 * fps), world=np.zeros(n)).get(fr)
    if base is None: raise ValueError("camera.yaw_from: start（カットの頭の体の向き）, body（いつも体の向き）, world のどれか")
    TG = [_target(B, k["target"], n) for k in K]
    def track(q): q = smooth(q, lag); return q[:1] + (q - q[:1]) * fo
    PT = np.stack([track(t[0]) for t in TG]); f = np.arange(n); pt = PT[i, f] * (1 - w)[:, None] + PT[j, f] * w[:, None]; H = np.array([t[1] for t in TG]); hh = H[i] ** (1 - w) * H[j] ** w
    val = lambda q, log=False: (lambda a: np.exp(np.log(a[i]) * (1 - w) + np.log(a[j]) * w) if log else a[i] * (1 - w) + a[j] * w)(np.array([float(k[q]) for k in K]))
    lens, x, y, roll, yaw, pitch = val("lens", True), val("x"), val("y"), val("roll"), val("yaw") + base, np.clip(val("pitch"), -80, 85)
    if (lens < 8).any() or (lens > 400).any(): raise ValueError("camera.lens: 8〜400 mm")
    if "from" in K[0]:
        r = np.radians(base); fw, lf = np.stack([np.sin(r), -np.cos(r), 0 * r], -1), np.stack([np.cos(r), np.sin(r), 0 * r], -1); E = []
        for k in K: o = {**dict(of="face", back=.6, side=.3, up=.05), **k["from"]}; E.append(track(_target(B, o["of"], n)[0]) + sc * (-fw * o["back"] + lf * o["side"] + np.array([0, 0, o["up"]])))
        E = np.stack(E); eye = E[i, f] * (1 - w)[:, None] + E[j, f] * w[:, None]
    else:
        lock = bool(cam.get("lock")); full = []   # lock: 距離で書いても、はじめの大きさを保つ
        for q, k in enumerate(K):
            kd = TG[q][2]; k = dict(k)
            if "size" not in k: k["size"] = float(H[q] / (2 * tan_half(k["lens"]) * k["distance"]) * (max(math.cos(math.radians(k["pitch"])), .5) if kd in ("body", "bust") else 1.) * np.sqrt(1 + ((2 * k["x"] - 1) * tan_half(k["lens"]) * aspect) ** 2 + ((1 - 2 * k["y"]) * tan_half(k["lens"])) ** 2))
            if lock and full: k["size"] = full[0]["size"]
            full.append(k)
        bysize = lock or any("size" in k for k in K)
        S = np.array([k["size"] for k in full]); size = np.exp(np.log(S[i]) * (1 - w) + np.log(S[j]) * w)
        dk = np.array([_distance(size, hh, lens, pitch, x, y, aspect, t[2]) for t in TG]); dist = np.exp(np.log(dk[i, f]) * (1 - w) + np.log(dk[j, f]) * w)
        if not bysize: dist = val("distance", True)
        p2 = _clear(pt, yaw, pitch, dist, height, n)
        if np.abs(p2 - pitch).max() > .05: notes.append(f"地面を避けて、見上げを最大 {np.abs(p2 - pitch).max():.1f}° 浅くしました"); pitch = p2
        eye = pt + dist[:, None] * direction(yaw, pitch)
    if cam.get("keep_clear", True) and "face" in B:
        e2 = _avoid(eye, pt, B, sc, "from" in K[0]); m = np.linalg.norm(e2 - eye, axis=1).max()
        if m > .005: notes.append(f"体に近すぎるので、カメラを最大 {m * 100:.0f}cm 離しました（大きさは指定より小さくなります）"); eye = e2
    low = np.array([height(*e[:2]) for e in eye]) + ROOM; up = np.maximum(low - eye[:, 2], 0)
    if up.max() > 1e-4: notes.append(f"地面の下に入るので、カメラを最大 {up.max() * 100:.0f}cm 上げました"); eye[:, 2] += np.maximum(smooth(up, .15 * fps), up)
    want = np.stack([x, y], -1); sx, sy, sr = _shake(_with_hits(cam.get("shake"), s), n, fps, seed); view = aim(eye, pt, x + sx, y + sy, lens, aspect, roll + sr); return Shot(s.get("name", ""), start, n, fps, aspect, eye, view, lens, want, pt, hh, cam, notes)


def _clear(pt, yaw, pitch, dist, height, n):
    """カメラと、対象までの間が地面より上に出る、いちばん近い見上げ角にする"""
    def bad(p):
        d = direction(yaw, p); r = np.zeros(n, bool)
        for u in (1., .8, .6, .4): q = pt + (dist * u)[:, None] * d; g = np.array([height(a, b) for a, b in q[:, :2]]); r |= q[:, 2] < g + ROOM * u
        return r
    b = bad(pitch)
    if not b.any(): return pitch
    lo, hi = pitch.copy(), np.full(n, 85.)
    for _ in range(16): m = (lo + hi) / 2; c = bad(m); lo, hi = np.where(c, m, lo), np.where(c, hi, m)
    out = np.where(b, hi, pitch); return np.maximum(smooth(out, 3), out)


def _avoid(eye, pt, A, sc, fixed):
    """体の軸（腰〜頭）と手から離す"""
    r = BODY * sc; o = unit(eye - (A["face"] if fixed else pt)); add = np.zeros(len(eye))
    for _ in range(12):
        q = eye + o * add[:, None]; m = np.full(len(eye), 9.)
        for a, b, k in (("hips", "chest", 1.), ("chest", "face", 1.), ("hand_l", "hand_l", .5), ("hand_r", "hand_r", .5)):
            if a not in A or b not in A: continue
            a, b = A[a], A[b]; d = b - a; u = np.clip(((q - a) * d).sum(1) / np.maximum((d * d).sum(1), 1e-9), 0, 1); m = np.minimum(m, np.linalg.norm(q - a - d * u[:, None], axis=1) - r * k)
        if fixed: m = np.linalg.norm(q - A["face"], axis=1) - (A["sizes"]["clear"] if "sizes" in A else .14 * sc)     # 肩越し・主観は、頭の中に入らなければよい
        g = np.maximum(-m, 0)
        if g.max() < 1e-4: break
        add += g * 1.05
    return eye + o * np.maximum(smooth(add, 3), add)[:, None]


def _with_hits(v, s):
    from .effects import hits
    h = hits(s)
    if not h: return v
    v = dict(v) if isinstance(v, dict) else dict(hand=float(v or 0)); return dict(v, hits=list(v.get("hits", [])) + h)


def _shake(v, n, fps, seed):
    """手持ちのゆれ。1 で画面の約1%。{"hand": 量, "hits": [[秒, 強さ], …]} で衝撃のゆれも足せる → 画面の横・縦・傾き"""
    if not v: z = np.zeros(n); return z, z, z
    v = dict(hand=float(v)) if isinstance(v, (int, float)) else v; h = float(v.get("hand", 0)) * .01; a, b, c = (noise(n, fps, 1.1, seed * 7 + k) for k in range(3)); X, Y, R = h * a * .8, h * b, h * c * 35; t = np.arange(n) / fps; r = np.random.default_rng(seed + 99)
    for t0, p in v.get("hits", []): d = np.where(t >= t0 - 1e-6, np.exp(-np.maximum(t - t0, 0) * 9) * p * .035, 0); ph = r.uniform(-.4, .4); X, Y, R = X + d * np.sin(2 * math.pi * 9.7 * (t - t0) + ph) * .6, Y + d * np.cos(2 * math.pi * 8.3 * (t - t0)), R + d * np.sin(2 * math.pi * 7.1 * (t - t0)) * 22
    return X, Y, R


def cameras(shots, fps, anchors, height=lambda x, y: 0., aspect=16 / 9, seed=1):
    """movie.shots → [Shot]。anchors は film.anchors()、または {"face": (F,3), …}（動かない物は (3,) でもよい）"""
    if not shots: return []
    A = {k: np.asarray(v, float) if k not in SCALARS else v for k, v in anchors.items()}; A = {k: v[None] if k not in SCALARS and (v.shape == (3,) or v.ndim == 0) else v for k, v in A.items()}; fr = shot_frames(shots, fps); F = fr[-1][0] + fr[-1][1]
    for k, v in A.items():
        if k not in SCALARS and len(v) not in (1,) and len(v) < F: raise ValueError(f"anchors.{k}: {len(v)} コマしかありません（必要なのは {F}）")
    out = []
    for q, (s, (a, n)) in enumerate(zip(shots, fr)):
        try:
            result = _solve(s, n, a, fps, A, height, aspect, seed + q)
            if "reframe" in result.spec:
                from .reframe import active, apply
                if layer := active(s):
                    apply(result, layer, height)
            out.append(result)
        except (ValueError, KeyError) as e: raise ValueError(f"movie.shots[{q}]（{s.get('name', q + 1)}）: {e}") from e
    return out
