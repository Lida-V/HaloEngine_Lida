# Copyright (c) 2026 Lida
"""髪とスカートの揺れ。関節の列を、重さ・空気の抵抗・作った形へ戻るばねで動かす。
・当たりは「休止で触れない太さ」まで自動で細くする ・カットの頭で 1.5 秒回して落ち着かせる
・空気の抵抗は、付け根が進む速さを大半差し引く（歩くだけで髪が後ろへ倒れたままになるのを防ぐ）
・スカートは、脚が押し出す向きの列を太ももの回転に一部ついて行かせ、となりの列とつなぐ
準備はここで行い、コマを進める計算は engine/halo_sway.cpp が受け持つ"""
import ctypes
import math
import numpy as np
from ..core.geom import dll
from .shape import of
from .surface import Guard
from . import live_pose
from .tools import *
def capsules(rig):
    """髪とスカートが当たる棒 [(骨, 点, 点, 太さ, 髪かスカートか)]。体の面から測った太さ（shape.py）を使う"""
    sh = of(rig); H = lambda n: rig.H[rig.i[n]]; L = sh.limb; o = [(n, a, b, r, "hair") for n, a, b, r in sh.trunk if n in ("Head", "UpperChest", "Chest")] + [("Neck", H("Neck"), H("Head"), L["Neck"], "hair")]
    for s in "LR":
        o += [(f"{a}.{s}", H(f"{a}.{s}"), H(f"{b}.{s}"), r, "hair") for a, b, r in (("Shoulder", "UpperArm", L["UpperArm"] * 1.1), ("UpperArm", "Forearm", L["UpperArm"] * 1.1), ("Forearm", "Hand", L["Forearm"] * 1.1))]
        o += [(f"{a}.{s}", H(f"{a}.{s}"), H(f"{b}.{s}"), r, "skirt") for a, b, r in (("UpperLeg", "LowerLeg", L["UpperLeg"] * 1.15), ("LowerLeg", "Foot", L["LowerLeg"] * 1.15))]
    return o


# back: 形へ戻る強さ m/秒²、air: 空気の抵抗 1/秒、ride: 付け根の速さを差し引く割合、r: 毛束・布の太さ
# wind: 風 1m/秒 あたりの力、link: となりの列とそろえる割合（1/120 秒ごと）、bend: 1つの関節で曲がる上限（度）、gravity: 重力倍率
FEEL = {
    "hair": dict(back=14., air=5.0, ride=.80, r=.012, link=.12, bend=34., wind=1.7, gravity=1.0),
    "skirt": dict(back=42., air=6.5, ride=.85, r=.012, link=.30, bend=70., wind=1.5, gravity=1.0),
    "ribbon": dict(back=8., air=8.5, ride=.65, r=.007, link=.08, bend=65., wind=3.6, gravity=.45),
    "cape": dict(back=18., air=6.0, ride=.72, r=.014, link=.42, bend=68., wind=2.4, gravity=1.15),
    "sleeve": dict(back=28., air=6.2, ride=.88, r=.012, link=.22, bend=55., wind=1.4, gravity=.95),
    "cloth": dict(back=24., air=6.0, ride=.80, r=.012, link=.26, bend=60., wind=1.8, gravity=1.0),
    "accessory": dict(back=65., air=3.5, ride=.90, r=.010, link=.04, bend=38., wind=.6, gravity=1.45),
}
FEEL_KEYS = ("back", "air", "ride", "r", "link", "bend", "wind", "gravity")
FIXED_HZ = 120.
FIXED_DT = 1. / FIXED_HZ
DEFAULT_FLOOR_Z = .012
WIND = dict(speed=0., yaw=180., gust=.45)
_PHYS_DEFAULT = dict(enabled=True, gravity_scale=1., stiffness=1., damping=1., wind_scale=1., impulse=None, floor_z=None)


def resolve_kind(kind):
    """未知の kind は汎用布 cloth へフォールバック"""
    return kind if kind in FEEL else "cloth"


def parse_physics(physics):
    """bool / None / dict を後方互換で正規化する"""
    if physics is None: return dict(_PHYS_DEFAULT)
    if isinstance(physics, bool): return dict(_PHYS_DEFAULT, enabled=physics)
    if isinstance(physics, dict):
        o = dict(_PHYS_DEFAULT)
        for k in ("gravity_scale", "stiffness", "damping", "wind_scale"):
            if k in physics and physics[k] is not None: o[k] = float(physics[k])
        if "enabled" in physics: o["enabled"] = bool(physics["enabled"])
        for k in ("impulse", "floor_z"):
            if k in physics: o[k] = physics[k]
        return o
    raise TypeError("physics は bool / dict / None で指定してください")


def impulse_at(imp, t, scale=1., s0=0, s1=None):
    """外力インパルス（骨格座標 m/秒²）→ W と同じ長さの (len(t), 3) 配列。未指定なら None"""
    if imp is None: return None
    n = len(t)
    if isinstance(imp, dict):
        at = float(imp.get("at", 0.)); dur = max(float(imp.get("dur", .15)), 1e-4)
        vec = np.asarray(imp.get("vec", (0., 0., 0.)), float) / scale
        u = np.clip((t - at) / dur, 0., 1.)
        w = np.where((t >= at) & (t <= at + dur), np.sin(np.pi * u), 0.)
        return w[:, None] * vec[None]
    arr = np.asarray(imp, float)
    out = np.zeros((n, 3))
    if arr.ndim == 1 and arr.shape[0] == 3:
        out[t >= 0] = arr / scale
        return out
    if arr.ndim == 2 and arr.shape[1] == 3:
        if arr.shape[0] == n: return arr / scale
        if s1 is not None and arr.shape[0] >= s1:
            fn = s1 - s0; out[n - fn:] = arr[s0:s1] / scale; return out
        m = min(n, arr.shape[0]); out[n - m:] = arr[:m] / scale; return out
    raise ValueError("impulse は (3,), (F,3), または {at, vec, dur} で指定してください")


def floor_array(floor_z, F):
    """floor_z（骨格座標 m）→ 長さ F の配列。未指定なら None（C++側で 0.012m）"""
    if floor_z is None: return None
    arr = np.asarray(floor_z, float)
    if arr.ndim == 0: return np.full(F, float(arr), float)
    if arr.ndim == 1 and len(arr) == F: return arr
    raise ValueError(f"floor_z はスカラーまたは長さ {F} の1次元配列で指定してください")


def wind_at(w, t, turn=0.):
    """風 {"speed": m/秒, "yaw": 吹いてくる向き 度（0=正面から）, "gust": 強弱} → 骨格の座標の速さ (F,3)"""
    w = WIND | (w or {}); g = 1 + w["gust"] * (.55 * np.sin(2 * np.pi * .31 * t + 1.) + .30 * np.sin(2 * np.pi * .83 * t + 2.3) + .15 * np.sin(2 * np.pi * 1.9 * t)); a = np.radians(w["yaw"]) + turn; sw = np.radians(14) * np.sin(2 * np.pi * .23 * t); return w["speed"] * np.maximum(g, 0)[:, None] * np.stack([-np.cos(a + sw), -np.sin(a + sw), .10 * np.sin(2 * np.pi * .5 * t)], 1)


INTS = ("N", "M", "F", "s0", "s1", "pre", "sub", "caps", "link", "guard", "fields", "spots", "wall", "fps")
IP = ("ok", "hair", "fbase", "fsx", "fsy", "trunk")
DP = ("A", "B", "root", "drive", "W", "vec", "u0", "hang", "ln", "back", "air", "ride", "wind", "share", "linkW", "linkDen", "R0", "bmax", "v0",
      "gD", "gP", "mid", "flat", "lo", "n", "H", "far", "half", "head", "eye", "chin", "edge", "near", "off", "lever", "home", "lim", "side", "reach", "grav", "floor_z", "imp", "follow")


class Args(ctypes.Structure):
    """engine/halo_sway.cpp の SwayArgs と同じ並び"""
    _fields_ = [(k, ctypes.c_int) for k in INTS] + [(k, ctypes.c_void_p) for k in IP + DP + ("turn",)] + [("g9", ctypes.c_double), ("out", ctypes.c_void_p)]


class CutCache:
    """同じStageでの再試写用。生の計算結果を手直し前に控え、使用量を制限する。"""
    def __init__(self, limit, *, persist=False):
        from collections import OrderedDict
        self.entries = OrderedDict()
        self.limit = limit
        self.persist = persist
        self.disk_hits = 0
        self.size = self.hits = self.misses = 0

    @staticmethod
    def fingerprint(arrays):
        import hashlib
        h = hashlib.sha256()
        for name, value in sorted(arrays.items()):
            v = np.ascontiguousarray(value)
            h.update(repr((name, v.shape, v.dtype.str)).encode())
            h.update(v.view(np.uint8))
        return h.digest()

    def solve(self, ints, arrays, g9, out, *, shared=None):
        from ..core import cache, film_bake
        section = out[:, :, ints["s0"]:ints["s1"]]
        fixed, signature = shared or ({}, b"")
        if section.nbytes > self.limit or not cache.enabled():
            return _native(ints, fixed | arrays, g9, out)
        # 実際の入力で照合する。視線に伴う首の向き、腕の再補正、風や床も含む。
        key = (tuple(sorted(ints.items())), float(g9), signature, self.fingerprint(arrays))
        if key in self.entries:
            self.hits += 1
            self.entries.move_to_end(key)
            section[:] = self.entries[key]
            return
        name = None
        layout = [(section.shape, section.dtype.str)]
        if self.persist:
            lib = dll()
            binary = getattr(getattr(lib, "base", lib), "_name", None)
            if binary:
                version = film_bake.signature("sway", None, [__file__, binary])
                name = film_bake.key(version, key, layout)
        saved = film_bake.load(name, layout)
        if saved is None:
            self.misses += 1
            _native(ints, fixed | arrays, g9, out)
            film_bake.save(name, [section])
        else:
            self.hits += 1
            self.disk_hits += 1
            section[:] = saved[0]
        while self.size + section.nbytes > self.limit:
            self.size -= self.entries.popitem(last=False)[1].nbytes
        self.entries[key] = section.copy() if saved is None else saved[0]
        self.size += section.nbytes


def _native(ints, arrays, g9, out):
    """1カット分の内側の計算。arrays: {名前: 配列}。無い物は使わない"""
    d = dll(); a = Args(**ints, g9=g9, out=out.ctypes.data); d.hs_sway.argtypes = [ctypes.c_void_p]; d.hs_sway.restype = None
    if d.hs_size() != ctypes.sizeof(Args): raise RuntimeError("bin/halo_core.dll が古いので、engine/build.cmd で作り直してください")
    keep = {k: np.ascontiguousarray(v, np.int32 if k in IP + ("turn",) else np.float64) for k, v in arrays.items()}
    for k, v in keep.items(): setattr(a, k, v.ctypes.data)
    d.hs_sway(ctypes.byref(a))


def _pull(u0, ok, back, grav, air, g9):
    """下の節が上の節を引っ張る力のうち、作った形を崩す分（重さの単位）。曲がった形の列は、これを引いておかないと、止まっていてもまっすぐへ伸びる。
    C++ 側は、長さへ引き戻した分の .92 を、根元の側の速さへ返す（halo_sway.cpp の fix）"""
    N, M = ok.shape; g = np.maximum(g9 * grav, 1e-3); keep = .92 * (1 - np.minimum(air / FIXED_HZ, .9)); o = np.zeros((N, M, 3)); pull = np.zeros((N, 3))
    for m in range(M - 1, -1, -1):
        u = u0[:, m]; along = (pull * u).sum(1); o[:, m] = np.where(ok[:, m, None], (pull - along[:, None] * u) / g[:, None], 0)
        pull = np.where(ok[:, m, None], (keep * (back[:, m] - g * u[:, 2] + along))[:, None] * u, 0)
    return o


class _BakedGuard:
    """ベイク復元用の軽量ガード（q.guard.all のみ保持。guard.fixed() は q.fixed に統合済）。"""
    def __init__(self, all_ids):
        arr = np.asarray(all_ids)
        if arr.ndim != 1 or not np.issubdtype(arr.dtype, np.integer):
            raise ValueError("guard_all は1次元整数配列が必要です")
        self.all = np.ascontiguousarray(arr, dtype=arr.dtype)


class Swing:
    """髪とスカート・リボン・マント等の揺れの、姿勢によらない表（1度だけ作る）と、姿勢ごとの表。動画（sway）と窓での実行（Live）が同じ物を使う"""
    def __init__(s, rig, chains, scale=1.054, base=None, physics=None):
        from .chains import indices
        groups = indices(rig, chains)
        s.rig, s.scale = rig, scale
        s.phys = phys = parse_physics(physics)
        s.N, s.M = N, M = len(groups), max(map(len, groups))
        s.K = K = np.full((N, M), -1)
        for a, group in enumerate(groups):
            K[a, :len(group)] = group
        s.ok = ok = K >= 0; s.kind = kind = np.array([resolve_kind(c.get("kind", "cloth")) for c in chains]); s.guard = guard = Guard(rig, base, [{**c, "kind": resolve_kind(c.get("kind", "cloth"))} for c in chains], K, ok, scale) if (base is not None and np.any(kind == "hair")) else None
        s.par = np.array([rig.p[k] for k in K[:, 0]]); vec = np.where(ok[..., None], rig.T[K] - rig.H[K], 0); ln = np.linalg.norm(vec, axis=2); u0 = vec / np.maximum(ln, 1e-9)[..., None]
        # チェーンごとの feel 上書き＋グローバル physics 倍率を適用
        rows = [FEEL[x] | {kk: float(vv) for kk, vv in (c.get("feel") or {}).items() if kk in FEEL_KEYS} for x, c in zip(kind, chains)]
        feel = {k: np.array([r[k] for r in rows], float) for k in FEEL_KEYS}
        feel["back"] *= phys["stiffness"]; feel["air"] *= phys["damping"]; feel["wind"] *= phys["wind_scale"]; feel["gravity"] *= phys["gravity_scale"]
        hang = -Z - (u0 @ -Z)[..., None] * u0; bmax = np.radians(feel["bend"])[:, None] * np.where(np.arange(M) == 0, 1.6, 1.); s.g9 = G9 / scale; s.sk = np.flatnonzero(kind == "skirt")
        raw_cap = capsules(rig); s.cap = cap = [(rig.i[n], a, b, r, kd) for n, a, b, r, kd in raw_cap]
        hair_skip = np.array([bool(guard and kd == "hair" and n.split(".")[0] in ("Head", "Neck", "UpperChest", "Chest", "UpperArm", "Forearm")) for n, _, _, _, kd in raw_cap])
        # 種別ごとの当たりカプセル（髪は既存通り、スカートは脚、マント・リボン・汎用布・飾りは胴＋腕＋脚、垂れ袖は腕以外）
        on = np.zeros((N, len(cap)), bool)
        for a, x in enumerate(kind):
            for ci, (n, _, _, _, kd) in enumerate(raw_cap):
                if x == "hair": on[a, ci] = (kd == "hair") and not hair_skip[ci]
                elif x == "skirt": on[a, ci] = (kd == "skirt")
                elif x == "sleeve": on[a, ci] = (kd == "skirt") or (n.split(".")[0] in ("Head", "Neck", "UpperChest", "Chest"))
                else: on[a, ci] = True
        A0, B0 = np.array([c[1] for c in cap]), np.array([c[2] for c in cap]); rad = np.array([c[3] for c in cap])
        s.cap_ids=np.array([c[0] for c in cap],int)
        s.cap_ends=np.stack((A0,B0),1)-rig.H[s.cap_ids,None]
        R0 = np.minimum(rad + feel["r"][:, None, None], np.sqrt(((np.where(ok[..., None], rig.T[K], 9.)[..., None, :] - A0 - np.clip(((np.where(ok[..., None], rig.T[K], 9.)[..., None, :] - A0) * (B0 - A0)).sum(-1) / np.maximum(((B0 - A0) ** 2).sum(-1), 1e-9), 0, 1)[..., None] * (B0 - A0)) ** 2).sum(-1)) - .002)
        R0 = np.where(on[:, None] & (R0 > .006), R0, -1.)   # 休止で触れない太さまで細くする
        link = np.zeros((N, N))   # となりの列：同じ種別で付け根が近い2本
        for kd in set(kind):
            q = np.flatnonzero(kind == kd)
            if len(q) < 3: continue
            max_d = .28 if kd == "cape" else .20
            o = rig.H[K[q, 0]]; far = np.linalg.norm(o[:, None] - o[None], axis=2) + 9 * np.eye(len(q))
            for a, i in enumerate(q):
                for b in np.argsort(far[a])[:2]:
                    if far[a, b] < max_d: link[i, q[b]] = 1
        many = link.sum(1); link /= np.maximum(many, 1)[:, None]; share = feel["link"] * (many > 0)
        m = np.arange(M); frac = m / max(M - 1, 1)
        decay = np.where(np.isin(kind, ("skirt", "cape", "cloth"))[:, None], .30 ** frac, np.where((kind == "ribbon")[:, None], .45 ** frac, 1 - .5 * m / M))
        back = decay * feel["back"][:, None] / scale
        snug = np.array([bool(c.get("snug")) for c in chains])
        droop = np.array([float(c.get("droop", 0.)) for c in chains])      # 0 作った形を保つ、1 重さに任せて垂れる
        if snug.any(): hang = np.where(snug[:, None, None], hang * (1 - droop)[:, None, None] + _pull(u0, ok, back, feel["gravity"], feel["air"], G9 / scale), hang)
        # D24: 頭傾き追従率 follow[N, M]（鎖の長さ・硬さ back・節位置から一般式で算出）
        L_seg = ln * scale
        L_tot = L_seg.sum(axis=1, keepdims=True)
        s_mid = (np.cumsum(L_seg, axis=1) - 0.5 * L_seg) / np.maximum(L_tot, 1e-6)
        len_f = ss(0.14, 0.23, L_tot)
        grav_f = np.clip(feel["gravity"][:, None], 0.0, 2.0)
        flex_f = grav_f / np.maximum(grav_f + 0.10 * (feel["back"][:, None] / 14.0) ** 2, 1e-6)
        pos_f = ss(0.0, 0.45, s_mid)
        follow = np.where((kind == "hair")[:, None] & ok, 1.0 - np.clip(len_f * flex_f * pos_f, 0.0, 1.0), 1.0)
        s.stay = np.array([float(c.get("stay", 0.)) for c in chains]); follow[s.stay > 0] = 1.; s.front = np.array([1. if c.get("front") else -1. for c in chains])      # 体の側に残る髪の傾きは lean が決める
        s.follow = follow
        s.fixed = dict(ok=ok, hair=(kind == "hair")[:, None] & ok, vec=vec, u0=u0, hang=hang, ln=ln, back=back, air=feel["air"], ride=feel["ride"], wind=feel["wind"], share=share, linkW=link, linkDen=np.maximum(link @ ok, 1e-9).T, R0=R0, bmax=np.broadcast_to(bmax, (N, M)), grav=feel["gravity"], follow=follow) | (guard.fixed() if guard else {})
        s.size = dict(N=N, M=M, caps=len(cap), link=int((many > 0).any()), guard=int(guard is not None), fields=len(guard.F) if guard else 0, spots=guard.off[0].shape[0] if guard else 0, wall=int(guard.wall) if guard else 0)

    def state(s) -> dict:
        """Guard / capsules を再構築せず復元できるベイク辞書を返す。"""
        return dict(
            version=1,
            names=list(s.rig.names),
            scale=float(s.scale),
            phys=dict(s.phys),
            N=int(s.N),
            M=int(s.M),
            K=s.K.copy(),
            ok=s.ok.copy(),
            kind=s.kind.copy(),
            par=s.par.copy(),
            g9=float(s.g9),
            sk=s.sk.copy(),
            cap_ids=s.cap_ids.copy(),
            cap_ends=s.cap_ends.copy(),
            stay=s.stay.copy(),
            front=s.front.copy(),
            follow=s.follow.copy(),
            fixed={k: np.array(v, copy=True) for k, v in s.fixed.items()},
            size=dict(s.size),
            guard_all=(s.guard.all.copy() if s.guard is not None else None),
        )

    @classmethod
    def from_state(cls, rig, chains, scale, physics, data) -> "Swing":
        """ベイク辞書を厳密検証し、Guard / capsules を呼ばずに全属性を復元する。"""
        if not isinstance(data, dict) or data.get("version") != 1:
            raise ValueError("Swing baked state の形式または version が不正です")
        req = {
            "version", "names", "scale", "phys", "N", "M", "K", "ok", "kind", "par",
            "g9", "sk", "cap_ids", "cap_ends", "stay", "front", "follow", "fixed", "size", "guard_all",
        }
        missing = req - set(data)
        if missing:
            raise ValueError(f"Swing baked state に必須キーが不足しています: {sorted(missing)}")
        if list(data["names"]) != list(rig.names):
            raise ValueError("Swing baked state の骨名一覧が現在の rig と一致しません")
        if int(data["N"]) != len(chains):
            raise ValueError(f"Swing baked state のチェーン数が不一致です: {data['N']} != {len(chains)}")
        if not np.isfinite(float(data["scale"])) or abs(float(data["scale"]) - float(scale)) > 1e-9:
            raise ValueError(f"Swing baked state の scale が不一致です: {data['scale']} != {scale}")
        if data["phys"] != parse_physics(physics):
            raise ValueError("Swing baked state の physics 設定が一致しません")
        g9 = float(data["g9"])
        if not np.isfinite(g9):
            raise ValueError(f"Swing baked state の g9 が非有限です: {g9}")
        fixed_raw = data["fixed"]
        if not isinstance(fixed_raw, dict):
            raise ValueError("Swing baked state の fixed は dict が必要です")
        fixed = {}
        for k, v in fixed_raw.items():
            arr = np.array(v, copy=True)
            if arr.dtype != bool and not np.isfinite(arr).all():
                raise ValueError(f"Swing baked state の fixed[{k}] に非有限値が含まれます")
            fixed[k] = arr
        n_bones = len(rig.names)
        K = np.array(data["K"], copy=True)
        par = np.array(data["par"], copy=True)
        cap_ids = np.array(data["cap_ids"], copy=True)
        cap_ends = np.array(data["cap_ends"], copy=True)
        if K.ndim != 2 or K.shape[0] != int(data["N"]) or K.shape[1] != int(data["M"]):
            raise ValueError("Swing baked state の K 形状が不正です")
        if not np.isfinite(cap_ends).all() or (len(cap_ids) and (cap_ids.min() < 0 or cap_ids.max() >= n_bones)):
            raise ValueError("Swing baked state の cap_ids / cap_ends が不正です")
        for nm in ("stay", "front", "follow"):
            a = np.asarray(data[nm])
            if not np.isfinite(a).all():
                raise ValueError(f"Swing baked state の {nm} に非有限値が含まれます")
        guard_all = data["guard_all"]
        guard = None
        if guard_all is not None:
            g_arr = np.asarray(guard_all)
            if g_arr.ndim != 1 or not np.issubdtype(g_arr.dtype, np.integer) or (len(g_arr) and (g_arr.min() < 0 or g_arr.max() >= n_bones)):
                raise ValueError("Swing baked state の guard_all が不正です")
            guard = _BakedGuard(g_arr)
        obj = cls.__new__(cls)
        obj.rig = rig
        obj.scale = float(scale)
        obj.phys = dict(data["phys"])
        obj.N = int(data["N"])
        obj.M = int(data["M"])
        obj.K = K
        obj.ok = np.array(data["ok"], copy=True)
        obj.kind = np.array(data["kind"], copy=True)
        obj.par = par
        obj.g9 = g9
        obj.sk = np.array(data["sk"], copy=True)
        obj.cap_ids = cap_ids
        obj.cap_ends = cap_ends
        obj.stay = np.array(data["stay"], copy=True)
        obj.front = np.array(data["front"], copy=True)
        obj.follow = np.array(data["follow"], copy=True)
        obj.fixed = fixed
        obj.size = dict(data["size"])
        obj.guard = guard
        return obj

    def lean(s, D, P, drive):
        """stay の髪が目指す向きを、頭に固定した向きから、体に対する元の場所へ寄せる（drive を書き換える）。
        首だけ回しても、前の髪は胸の前に、後ろの髪は背中に残る。体が倒れて支えが無くなる側では、真下へ垂れる"""
        # 揺れの鎖と静止骨から決まる項だけを同じSwingの中で再利用する。
        if not hasattr(s, "_lean"):
            k = np.flatnonzero(s.stay > 0)
            s._lean = None
            if len(k):
                b = s.rig.i["UpperChest"]
                q0 = s.K[k, 0]
                tip = s.rig.T[s.K[k, s.ok[k].sum(1) - 1]]
                s._lean = (k, b, q0, unit(tip - s.rig.H[q0]), tip - s.rig.H[b],
                           s.front[k, None, None], s.stay[k, None, None])
        if s._lean is None:
            return
        k, b, q0, d0, chest, front, stay = s._lean
        base = drive[k]
        u = np.einsum("nfij,nj->nfi", base, d0)
        v = unit(np.einsum("fij,nj->nfi", D[b], chest) + P[b] - P[q0])
        o = D[b][None, :, :, 0] * front
        v = unit(v + o * (.9 * np.maximum(((-Z - v) * o).sum(-1), 0))[..., None])
        w = unit(u * (1 - stay) + v * stay)
        drive[k] = between(u, w) @ base

    def pose(s, D, P):
        """姿勢 (骨,コマ,…) ごとの表"""
        rig, sk, K = s.rig, s.sk, s.K
        # 体の両端を全関節分一度に変換する。骨格→世界の和の順序は変えない。
        A,B=np.einsum("bfij,bej->efbi",D[s.cap_ids],s.cap_ends)+P[s.cap_ids].transpose(1,0,2)
        drive = D[s.par]
        if len(sk):   # 脚が布を押す向きの列だけ、太ももの回転に一部ついて行かせる
            c0 = rig.H[rig.i["Pelvis"]]; q = rig.H[K[sk, 0]] - c0; az = np.arctan2(q[:, 1], q[:, 0]); dirs = np.stack([np.cos(az), np.sin(az)], 1); Rp = D[rig.i["Pelvis"]]; wt, lg = [], []
            for sd, sg in (("L", 1), ("R", -1)):
                i = rig.i[f"UpperLeg.{sd}"]; rel = np.swapaxes(Rp, 1, 2) @ D[i]; d0 = unit(rig.H[rig.i[f"LowerLeg.{sd}"]] - rig.H[i]); d1 = mv(rel, d0); S = between(np.tile(d0, (D.shape[1], 1)), d1); push = np.einsum("nk,fk->nf", dirs, (d1 - d0)[:, :2]); side = ss(-.55, .35, dirs[:, 1] * sg)[:, None]; wt.append((.70 + .24 * ss(.30, .75, push)) * side * ss(.02, .40, push)); lg.append(log(S))
            wt = np.array(wt); tot = wt.sum(0); mid = 1 - .28 * (1 - ss(0, .45, np.abs(dirs[:, 1])))[:, None] * np.minimum(1, 2 * wt.min(0) / np.maximum(wt.max(0), 1e-9)); lim = .94 * mid   # 両ひざが上がっても1本分より多くは上がらず、ももの間の布は少し垂れる
            wt = wt * np.minimum(1, lim / np.maximum(tot, 1e-9)); s.push = wt; drive[sk] = Rp[None] @ exp(sum(w_[..., None] * l_[None] for w_, l_ in zip(wt, lg)))
        s.lean(D, P, drive)
        return dict(A=A, B=B, root=P[K[:, 0]], drive=drive) | (dict(gD=D[s.guard.all], gP=P[s.guard.all]) if s.guard else {})


# 床に座った姿の布。となりの列とのつながりは、床に着いた列が上へ押された分まで横の列へ配るので、座ると、ももや脚に乗った布が立ったまま持ち上がる。
# 座った度合いの分だけ「床なしで解き、床は最後に当てた布」へ替える。立った姿・しゃがんだ姿の結果は変えない
SEAT = (.38, .50)      # 股の高さ ÷ 脚の長さ。.50 より低くなると替え始め、.38 で替え終わる（しゃがむ .56、深いしゃがみ .51、正座 .34、あぐら .25）
UPRIGHT = (.25, .45)   # 腰の上向き（まっすぐ立てば 1、寝れば 0）。寝た姿では替えない
RISE = 3.              # 座った姿で、布の目標が、ももの向きより上を向いてよい角度（度）
THICK = .12            # 段の厚みの分として、節を床から持ち上げてよい高さ（m）
GRAIN = .018           # 沈みを測る点の間隔（m）
CLEAR = .006           # 布の点と床の間に残すすき間（m）。輪郭線の太さと、測る点の間のたわみの分
EDGE = 4               # 座った姿で始まる・終わるカットの端に足すコマの数
EVEN = 3               # 座った姿で、となりの列どうしの目標をなだらかにする回数（片脚だけ高い姿で、境の布が引き伸ばされるのを防ぐ）


LEAP = 40.             # 座った姿で、すその先の加速がこれを超えたら、急に切り替わったとみなす（m/秒²。重力の約4倍）
FALL = .3              # 切り替わりをならす時間の幅（秒）。布が 50cm ほど落ちるのにかかる時間


def seated(rig, D, P, floor):
    """コマごとの、床に座った度合い 0〜1。股が低く、腰が立っている姿だけ（寝た姿は 0）"""
    H = lambda n: rig.H[rig.i[n]]; leg = np.linalg.norm(H("LowerLeg.L") - H("UpperLeg.L")) + np.linalg.norm(H("Foot.L") - H("LowerLeg.L")); return (1 - ss(*SEAT, (np.minimum(P[rig.i["UpperLeg.L"]][:, 2], P[rig.i["UpperLeg.R"]][:, 2]) - floor) / leg)) * ss(*UPRIGHT, D[rig.i["Pelvis"]][:, 2, 2])


def _lower(rig, P, drive, u0, push, az):
    """布の目標 drive (列,コマ,3,3) が、押しているもも（push (左右,列,コマ)）より上を向く分を下げる"""
    u = np.einsum("nfij,nj->nfi", drive, u0); e = np.arcsin(np.clip(u[..., 2], -1, 1)); th = np.stack([unit(P[rig.i["LowerLeg." + x]] - P[rig.i["UpperLeg." + x]])[:, 2] for x in "LR"]); w = push.sum(0); top = (push * np.arcsin(np.clip(th, -1, 1))[:, None]).sum(0) / np.maximum(w, 1e-9) + np.radians(RISE)
    a = np.maximum(e - top, 0) * ss(.05, .40, w); ax = unit(np.cross(np.broadcast_to(Z, u.shape), u) + 1e-12); drive = exp(ax * a[..., None]) @ drive; u = np.einsum("nfij,nj->nfi", drive, u0); v = u[np.argsort(az)]
    for _ in range(EVEN): v = unit(np.roll(v, 1, 0) + 2 * v + np.roll(v, -1, 0))
    v = v[np.argsort(np.argsort(az))]; return between(u, v) @ drive


def _rows(R, root, vec):
    """列の回転 (列,節,コマ,3,3) → 節の先の場所 (列,節,コマ,3)"""
    return root[:, None] + np.cumsum(np.einsum("nmfij,nmj->nmfi", R, vec), 1)


def _mix(A, B, drive, u0, g):
    """2通りに解いた列を、節の向きで混ぜる。g は B の割合 (コマ,)。回転は、向きから作り直す"""
    a, b = (np.einsum("nmfij,nmj->nmfi", x, u0) for x in (A, B)); w = np.arccos(np.clip((a * b).sum(-1), -1, 1)); s = np.maximum(np.sin(w), 1e-6); d = unit(np.where((w < 1e-4)[..., None], a, a * (np.sin((1 - g) * w) / s)[..., None] + b * (np.sin(g * w) / s)[..., None])); R = drive; o = np.empty_like(A)
    for m in range(A.shape[1]): o[:, m] = R = between(np.einsum("nfij,nj->nfi", R, u0[:, m]), d[:, m]) @ R
    return o


def _rest_on(R, root, vec, floor, out):
    """床より下へ出た節を、長さを変えずに床へ寝かせる。真下へ垂れた節は倒れる向きが定まらないので、深く沈むほど、列の外向き out (列,コマ,2) へそろえる"""
    R = R.copy(); x = root; ln = np.linalg.norm(vec, axis=-1)
    for m in range(R.shape[1]):
        v = np.einsum("nfij,nj->nfi", R[:, m], vec[:, m]); L = ln[:, m, None]; z = np.clip(np.maximum(x[..., 2] + v[..., 2], floor[:, m]) - x[..., 2], -L, L); deep = z - v[..., 2]; low = deep > 1e-9
        h = v[..., :2] + out * (.5 * L * ss(0, .5, deep / np.maximum(L, 1e-9)))[..., None]; h = h / np.maximum(np.linalg.norm(h, axis=-1), 1e-6)[..., None] * np.sqrt(np.maximum(L * L - z * z, 0))[..., None]; n = np.where(low[..., None], np.concatenate([h, z[..., None]], -1), v); R[:, m] = np.where(low[..., None, None], between(v, n) @ R[:, m], R[:, m]); x = x + n
    return R


def _soften(R, root, vec, fps, sit):
    """脚よけは1コマずつ解くので、立てた足先に掛かった布が、突っ張った形から折れて垂れた形へ1〜2コマで替わることがある。そこだけ、布が落ちる時間をかけて移す"""
    F = R.shape[2]
    if F < 5: return R
    X = _rows(R, root, vec)[:, -1]; a = np.zeros(X.shape[:2]); a[:, 1:-1] = np.linalg.norm(np.diff(X, 2, axis=1), axis=-1) * fps * fps * np.minimum(np.minimum(sit[:-2], sit[1:-1]), sit[2:]); hit = ss(LEAP, 2 * LEAP, a)
    if not hit.any(): return R
    t = np.arange(F)[:, None] - np.arange(F); near = 1 - ss(.5, 1.1, np.abs(t) / (FALL * fps)); w = (hit[:, None] * near[None]).max(-1); w = np.maximum(w, .6 * np.maximum(np.roll(w, 1, 0), np.roll(w, -1, 0))) * (sit > 0); R = R.copy(); w = w[:, None, 1:-1, None]
    for _ in range(max(1, int(round((FALL * fps / 2.5) ** 2 / .48)))):
        v = log(R[:, :, 1:] @ R[:, :, :-1].swapaxes(-2, -1)); R[:, :, 1:-1] = exp(.24 * w * np.diff(v, axis=2)) @ R[:, :, 1:-1]
    return R


class _Bed:
    """床に寝かせた布。骨は布のいちばん内側にあるので、寝ると、重なった段とひだの厚みの分だけ床へ沈む。見える布の点で沈みを測り、その分だけ節を持ち上げる"""
    def __init__(s, rig, base, K):
        s.K, s.vec = K, rig.T[K] - rig.H[K]; s.pel = rig.i["Pelvis"]; s.hip = rig.H[s.pel]; s.H = rig.H[K].reshape(-1, 3); at = {rig.names[int(k)]: j for j, k in enumerate(K.ravel())}; V, W = [], []
        for p in base.parts.values() if base is not None else ():
            if not at.keys() & p.W.keys() or not any(getattr(m, "visible", True) for m in p.mats): continue      # 影だけを落とす部品は、沈んでも見えない
            w = np.zeros((len(p.V), K.size)); [np.add(w[:, at[n]], v, out=w[:, at[n]]) for n, v in p.W.items() if n in at]; k = np.flatnonzero(w.sum(1) > .5); k = k[np.unique(np.floor(p.V[k] / GRAIN).astype(int), axis=0, return_index=True)[1]]; V.append(np.asarray(p.V[k], float)); W.append(w[k])
        s.on = bool(V)
        if s.on: s.V, W = np.concatenate(V), np.concatenate(W); s.rest = 1 - W.sum(1); s.j = np.argsort(-W, 1)[:, :4]; s.w = np.take_along_axis(W, s.j, 1); s.near = [np.flatnonzero(x > .25) for x in W.T]

    def heights(s, R, x, D, P):
        """布の点の高さ (点, コマ)"""
        z = ((s.V - s.hip) @ D[s.pel][:, 2].T + P[s.pel][:, 2]) * s.rest[:, None]
        for c in range(4): j = s.j[:, c]; z += s.w[:, c, None] * (np.einsum("ifk,ik->if", R[j][:, :, 2], s.V - s.H[j]) + x[j][..., 2])
        return z

    def lay(s, R, root, D, P, floor, out):
        n, m = s.K.shape; F = R.shape[2]; up = np.zeros((n * m, F)); Q = R.copy()
        for turn in range(6):
            Q[:, :m] = q = _rest_on(R[:, :m], root, s.vec, floor + up.reshape(n, m, F), out)
            if turn == 5 or not s.on: return Q
            x = np.concatenate([root[:, None], _rows(q, root, s.vec)[:, :-1]], 1).reshape(n * m, F, 3)
            low = np.maximum(floor + CLEAR - s.heights(q.reshape(n * m, F, 3, 3), x, D, P), 0); tip = np.maximum(_rows(q, root, s.vec)[..., 2].reshape(n * m, F) - floor, 0)
            for j, k in enumerate(s.near):
                if len(k): h = low[k].max(0); up[j] = np.where(h > 0, np.maximum(up[j], tip[j]) + h, up[j])      # 先がもう床より高い節は、今の高さから上げる
            up = np.minimum(up, THICK)


def sway(rig, chains, G, pel, fps, cuts, scale=1.054, wind=None, base=None, props=None, physics=None, floor_z=None, *, drape_from=0, cut_cache=None):
    """G に揺れる骨の回転を足す。cuts: [(始まり, 終わり)]。wind: 風の辞書、またはカットごとの一覧。
    physics: 物理倍率辞書（gravity_scale, stiffness, damping, wind_scale, impulse, floor_z）。
    floor_z: コマごとの床高さ（骨格座標 m、未指定時は既定 0.012m）。
    drape_from は操作用の再生開始コマ。指定時はそれ以前の布の補正・集計値を使わない。"""
    if not chains: return {}
    phys = parse_physics(physics); fz_arr = floor_array(phys["floor_z"] if floor_z is None else floor_z, len(pel))
    D, P = rig.fk(G, pel); q = Swing(rig, chains, scale, base, phys); N, M, kind, par = q.N, q.M, q.kind, q.par; out = np.zeros((N, M, len(pel), 3, 3)); wn = wind if isinstance(wind, list) else [wind] * len(cuts)
    sub = max(1, int(round(FIXED_HZ / fps))); size = q.size | dict(F=len(pel), sub=sub, fps=int(fps))
    loose = np.flatnonzero([c.get("kind") == "skirt" and bool(c.get("snug")) for c in chains]); ground = np.full(len(pel), DEFAULT_FLOOR_Z) if fz_arr is None else fz_arr; sit = seated(rig, D, P, ground) if len(loose) else np.zeros(len(pel)); down = np.flatnonzero(sit > 0); away = P[q.K[loose, 0]] - P[rig.i["Pelvis"]][None]; away = away[..., :2] / np.maximum(np.linalg.norm(away[..., :2], axis=-1), 1e-6)[..., None]; bed = _Bed(rig, base, q.K[loose][:, :int(q.ok[loose].sum(1).max())]) if len(down) else None
    def solve_pass(fixed):
        solve_cloth(fixed, fz_arr); finish()
        if len(down):
            u0 = q.fixed["u0"][loose]; o = rig.H[q.K[loose, 0]] - rig.H[rig.i["Pelvis"]]; az = np.arctan2(o[:, 1], o[:, 0]); keep = out.copy(); firm = keep[loose]; drive = fixed["drive"].copy(); drive[loose] = _lower(rig, P, drive[loose], u0[:, 0], q.push[:, np.searchsorted(q.sk, loose)], az)
            solve_cloth(fixed | dict(drive=drive), np.full(len(pel), -99.)); soft = out[loose][:, :, down]; out[:] = keep; firm[:, :, down] = bed.lay(_mix(firm[:, :, down], soft, fixed["drive"][loose][:, down], u0, sit[down]), fixed["root"][loose][:, down], D[:, down], P[:, down], ground[down], away[:, down]); out[loose] = firm
    def solve_cloth(fixed, fz_arr):
        root = fixed["root"]
        # 複数カットに共通する全コマの配列は、補正の各パスで一度だけ照合する。
        if fz_arr is not None:
            fixed = fixed | dict(floor_z=fz_arr)
        if cut_cache is not None:
            shared = fixed, cut_cache.fingerprint(fixed)
        for (s0, s1), w in zip(cuts, wn):
            F = s1 - s0; pre = int(round(1.5 * fps)); t_arr = np.arange(-pre, F) / fps; W = wind_at(w, t_arr) / scale; imp = impulse_at(phys["impulse"], t_arr, scale, int(s0), int(s1))
            n = max(2, min(F, int(.3 * fps))); v0 = (root[:, s0 + n - 1] - root[:, s0]) / ((n - 1) / fps) if F > 2 else np.zeros((N, 3)); v0 = v0.mean(0); v0 = np.repeat((v0 if np.linalg.norm(v0) > .25 else 0 * v0)[None], N, 0)   # 助走の速さは全部の列で同じにする。列ごとに決めると、腰をひねって始まる動きで一部の列だけが離れ、髪とスカートが裏返る
            extra = dict(W=W, v0=v0)
            if imp is not None: extra["imp"] = imp
            args = size | dict(s0=int(s0), s1=int(s1), pre=pre)
            if cut_cache is None:
                _native(args, fixed | extra, q.g9, out)
            else:
                cut_cache.solve(args, extra, q.g9, out, shared=shared)
    def finish():
        if base is not None and len(q.sk):
            from .clearance import spread_hem
            skirts = out[q.sk]
            spread_hem(rig, q.K[q.sk], D, skirts)
            out[q.sk] = skirts
        for a, c in enumerate(chains):
            for m, b in enumerate(c["bones"]): G[b] = out[a, m]
    solve_pass(q.fixed | q.pose(D, P))
    clearance = {}
    if base is not None and len(q.sk):
        from .clearance import clear_arms
        clearance = clear_arms(base, chains, G, pel, cuts, fps, props)
        if clearance and np.any(kind=="hair"):
            # スカートは脚だけに当たる。髪は補正後の腕で解き直す。
            solve_pass(q.fixed | q.pose(*rig.fk(G, pel)))
        # 腕と髪を確定してから布だけを直す。G の各骨は out のビュー。
        from .drape import clear_legs
        skirts = out[q.sk]
        # 脚よけは、カットの最初と最後の1コマだけならさない。座って終わる（始まる）カットは、端のコマを足して渡し、止まった布が最後に跳ねるのを防ぐ
        take, spans, own = [], [], []
        for s0, s1 in cuts: a, z = (EDGE * int(sit[f] > 0) for f in (s0, s1 - 1)); n0 = len(take); take += [s0] * a + list(range(s0, s1)) + [s1 - 1] * z; own += range(n0 + a, n0 + a + s1 - s0); spans.append((n0, len(take)))
        if len(take) > len(pel): wide = skirts[:, :, take].copy(); clear_legs(base, q.K[q.sk], D[:, take], P[:, take], wide, spans, fps); skirts = wide[:, :, own]
        else: clear_legs(base, q.K[q.sk], D, P, skirts, cuts, fps, keep_from=drape_from)
        out[q.sk] = skirts
        if len(down):
            cloth = out[loose]; hip = rig.H[q.K[loose, 0]] - rig.H[rig.i["Pelvis"]]; ring = np.argsort(np.arctan2(hip[:, 1], hip[:, 0]))
            for s0, s1 in cuts:
                if (sit[s0:s1] > 0).any(): cloth[ring, :, s0:s1] = _soften(cloth[ring, :, s0:s1], P[q.K[loose, 0]][ring, s0:s1], bed.vec[ring], fps, sit[s0:s1])
            cloth[:, :, down] = bed.lay(cloth[:, :, down], P[q.K[loose, 0]][:, down], D[:, down], P[:, down], ground[down], away[:, down]); out[loose] = cloth
    tip = {k: round(float(np.median([np.degrees(np.linalg.norm(log(np.swapaxes(D[par[a]], 1, 2) @ out[a, len(chains[a]["bones"]) - 1]), axis=1)).max() for a in np.flatnonzero(kind == k)])), 0) for k in map(str, set(kind))}; return dict(chains=N, tip_turn_deg=tip, arm_clearance=clearance, sub=sub, dt_fixed=round(1. / (fps * sub), 6))


def _wind_pair(w,t,dt,out):
    """操作時は2時刻だけ。全コマ用の計算と同じ順に評価する。"""
    w=w or {}
    speed=w.get("speed",0.)
    yaw=math.radians(w.get("yaw",180.))
    gust=w.get("gust",.45)
    for i,x in enumerate((t,t+dt)):
        g=1+gust*(.55*math.sin(2*math.pi*.31*x+1.)+.30*math.sin(2*math.pi*.83*x+2.3)+.15*math.sin(2*math.pi*1.9*x))
        a=yaw+math.radians(14)*math.sin(2*math.pi*.23*x)
        v=speed*max(g,0.)
        out[i]=(-v*math.cos(a),-v*math.sin(a),v*(.10*math.sin(2*math.pi*.5*x)))
    return out


class Live:
    """今のコマの姿勢だけを受け取り、前の続きから1コマ進める（窓での実行用）。計算は sway と同じ（120Hz 基準）"""
    def __init__(s, rig, chains, scale, base, physics=None, baked=None):
        if baked is not None:
            if not isinstance(baked, dict) or baked.get("version") != 1 or "swing" not in baked:
                raise ValueError("Live baked state の形式または version が不正です")
            s.q = Swing.from_state(rig, chains, scale, physics, baked["swing"])
        else:
            s.q = Swing(rig, chains, scale, base, physics=physics)
        q = s.q; s.state = np.zeros((2, q.N, q.M, 3)); s.last = None; s.d = dll(); s.d.hs_live.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_void_p, ctypes.c_int]; s.d.hs_live.restype = None; s.a = Args(**q.size, g9=q.g9); s.keep = {}; s._set(q.fixed | dict(v0=np.zeros((q.N, 3))))
        # 別の場面の保存を読むと初回から last がある。作業用の配列は復元前に確保する。
        count = len(rig.names)
        s._pair = (np.empty((count, 2, 3, 3)), np.empty((count, 2, 3)))
        s._wind = np.empty((2, 3))
        s._floors = np.empty(2)
        from .clearance import ArmGuard
        if baked is not None:
            ag = baked.get("arm_guard")
            s.arm_guard = ArmGuard.from_state(rig, ag) if ag is not None else None
        else:
            s.arm_guard = ArmGuard(base, chains) if (base is not None and np.any(q.kind == "skirt")) else None
        if s.d.hs_size() != ctypes.sizeof(Args): raise RuntimeError("bin/halo_core.dll が古いので、engine/build.cmd で作り直してください")
    def baked_state(s) -> dict:
        """Swing・ArmGuard のベイク辞書を返す（s.state は C++/play_control 互換の NumPy 配列のまま維持）。"""
        return dict(
            version=1,
            swing=s.q.state(),
            arm_guard=(s.arm_guard.state() if s.arm_guard is not None else None),
        )
    def _set(s, arrays):
        for k, v in arrays.items(): s.keep[k] = v = np.ascontiguousarray(v, np.int32 if k in IP + ("turn",) else np.float64); setattr(s.a, k, v.ctypes.data)
    def prime(s, D, P, dt, wind, t, floor_z):
        """初期の90刻みをロード中に解く。初回入力の一致を確認するまで状態は進めない。"""
        from copy import deepcopy
        if s.last is not None or s.q.phys["impulse"] is not None:
            return
        state = s.state.copy()
        sample = getattr(s, "wind_sample", None)
        try:
            out = s.step(D, P, dt, wind, t, floor_z)
            if s.last is not None:
                s._first = (dt, deepcopy(wind), t, floor_z, s.last, s.state.copy(), s.wind_sample, out)
        finally:
            s.state[:] = state
            s.last = None
            s.wind_sample = sample

    def step(s, D, P, dt, wind=None, t=0., floor_z=None, impulse=None):
        """D (骨,3,3)・P (骨,3): 場所と向きも入れた、骨格の座標での姿勢。戻り値：(列, 節, 3, 3) の向き"""
        q,a=s.q,s.a
        new=s.last is None
        first = s.__dict__.pop("_first", None)
        if first is not None and new and impulse is None and q.phys["impulse"] is None:
            tick, air, stamp, floor, pose, state, sample, out = first
            if (tick == dt and stamp == t and np.isscalar(floor_z) and floor == floor_z
                    and air == wind and np.array_equal(D, pose[0][:,0])
                    and np.array_equal(P, pose[1][:,0])):
                s.last, s.wind_sample = pose, sample
                s.state[:] = state
                return out
        F,pre=(1,90) if new else (2,0)
        if new:
            now=two=(D[:,None].copy(),P[:,None].copy())
            t_arr=t+np.arange(-pre,F)*(1/60)
            velocity=wind_at(wind,t_arr)
        else:
            two=s._pair
            for x,prev,current in zip(two,s.last,(D,P)):
                x[:,0]=prev[:,0]
                x[:,1]=current
            now=(two[0][:,1:],two[1][:,1:])
            velocity=_wind_pair(wind,t,dt,s._wind)
        s.wind_sample=(t,wind,float(np.linalg.norm(velocity[pre])))
        extra = dict(W=velocity / q.scale)
        fz = q.phys["floor_z"] if floor_z is None else floor_z
        if not new and isinstance(fz,(float,int,np.floating)):
            fz_arr=s._floors
            fz_arr.fill(fz)
        else:
            fz_arr=floor_array(fz,F)
        if fz_arr is not None: extra["floor_z"] = fz_arr
        else: a.floor_z = None
        force=q.phys["impulse"] if impulse is None else impulse
        imp_arr=None
        if force is not None:
            if not new:t_arr=t+np.arange(F)*dt
            imp_arr=impulse_at(force,t_arr-t,q.scale)
        if imp_arr is not None: extra["imp"] = imp_arr
        else: a.imp = None
        # 固定アドレスの姿勢用配列は毎刻みポインタを詰め直さない。
        frames=live_pose.swing(q,*two)
        if getattr(s,"_bound",None) is not frames or not hasattr(q,"_frames") or frames is not q._frames.get(F):
            s._set(frames)
            s._bound=frames
        s._set(extra); o = np.zeros((q.N, q.M, F, 3, 3)); a.out = o.ctypes.data; a.F, a.s0, a.s1, a.pre, a.fps, a.sub = F, 0, 1, pre, 60, 2 if new else max(1, int(round(FIXED_HZ * dt))); s.d.hs_live(ctypes.byref(a), 60. if new else 1 / dt, s.state.ctypes.data, int(new)); s.last = now
        if not np.isfinite(o[:, :, -1]).all(): s.last = None; return s.step(D, P, dt, wind, t, floor_z, impulse) if not new else np.broadcast_to(D[q.par][:, None], (q.N, q.M, 3, 3))
        adjust = getattr(s, "skirt_output", None)
        if adjust is not None: adjust(o[:, :, -1], D)
        return o[:, :, -1]
    def clear_arms(s, D, P, dt):
        """軽量リアルタイム腕-布クリアランス。スカートが無い場合は無変更"""
        if not s.arm_guard: return D, P, {}
        return s.arm_guard.apply(D, P, dt)
