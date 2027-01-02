# Copyright (c) 2026 Lida
"""演出。集中線・閃光・画面の加工、コマ打ち・止め・速度の変化、手足を手前ほど大きく見せる誇張、のび縮み。"""
import numpy as np
from ..core.geom import ss, unit
from .camera import project, shot_frames
FX = ("lines", "flash", "vignette", "hit", "shake", "black", "invert", "mono"); VIGNETTE = .12


def track(shots, fps, cams, anchors, vignette=VIGNETTE):
    """カットの fx（[{"t", "type", "seconds", "strength", "at"}]）→ コマごとの辞書。
    lines・line_center・flash・vignette は Renderer.frame へそのまま渡し、残り（black invert mono）は post() で絵に掛ける"""
    out = []
    for s, c, (a, n) in zip(shots, cams, shot_frames(shots, fps)):
        t = np.arange(n) / fps; L, W, G, B, I, M = (np.zeros(n) for _ in range(6)); cen = np.full((n, 2), .5)
        for q in s.get("fx") or []:
            k = q.get("type")
            if k not in FX: raise ValueError(f"fx.type: {k!r} は使えません。使えるのは {', '.join(FX)}")
            t0 = round(float(q.get("t", 0)) * fps) / fps; d = float(q.get("seconds", dict(lines=.5, flash=.18, vignette=1., hit=.4, black=.1, invert=1 / fps, mono=2 / fps).get(k, .3)))
            if d <= 0: raise ValueError(f"fx.seconds: {d} は 0 より大きい値にしてください")
            p = float(q.get("strength", 1.)); u = t - t0 + 1e-6; on = (u >= 0) & (u < d); fall = np.where(on, 1 - np.clip(u / d, 0, 1), 0)
            if k in ("lines", "hit"):
                v = p * np.where(on, 1 - ss(.55, 1, u / d), 0) * (.8 if k == "hit" else 1.); at = q.get("at", "face")
                if isinstance(at, str):
                    if at not in anchors: raise ValueError(f"fx.at: {at!r} は使えません。使えるのは {', '.join(sorted(anchors))} または [x,y,z]")
                    P = np.asarray(anchors[at], float)
                else:
                    P = np.asarray(at, float)
                P = P[a:a + n] if P.ndim == 2 and len(P) > 1 else np.broadcast_to(P, (n, 3)); cen = np.where((v > L)[:, None], np.clip(project(c.view, c.lens, c.aspect, P), -.2, 1.2), cen); L = np.maximum(L, v)
            if k in ("flash", "hit"): W = np.maximum(W, p * (fall ** 2 if k == "flash" else np.where((u >= 0) & (u < 1.5 / fps), .55, 0)))
            if k == "vignette": e = min(.3, d / 3); G = np.maximum(G, p * ss(0, e, u) * (1 - ss(d - e, d, u)))
            if k == "black": B = np.maximum(B, p * fall)
            if k == "invert": I = np.maximum(I, on * p)
            if k == "mono": M = np.maximum(M, on * p)
        out += [dict(lines=float(L[i]), line_center=(float(cen[i, 0]), float(cen[i, 1])), flash=float(W[i]), vignette=float(vignette + G[i] * .6), black=float(B[i]), invert=float(I[i]), mono=float(M[i])) for i in range(n)]
        if "reframe" in (s.get("camera") or {}):
            from .reframe import active
            kind = active(s).get("projection", "normal")
            if kind != "normal":
                for i in range(n):
                    out[-n+i]["optics"] = (kind, float(c.lens[i]))
    return out


def split(fx): return {k: fx[k] for k in ("lines", "line_center", "flash", "vignette")}


def post(img, fx):
    """描いた絵への加工。black: 暗転、invert: 反転、mono: 白黒2値の衝撃コマ"""
    bk, iv, mn = float(fx["black"]), float(fx["invert"]), float(fx["mono"])
    if "optics" in fx:
        from .optics import project
        img = project(img, *fx["optics"])
    if not (bk or iv or mn): return img
    v = np.arange(256, dtype=np.float32)
    if iv: v += (255.0 - 2.0 * v) * iv
    if bk: v *= (1.0 - bk)
    lut = np.clip(v, 0, 255).astype(np.uint8)
    if not mn:
        # invert と black だけなら 256 要素 LUT で高速変換（float32 確保ゼロ）
        return lut[img]
    # 明るい絵でも白黒がおよそ半々になるしきいにする（整数演算＋LUT で高速化）
    g = ((img[..., 0].astype(np.uint16) * 77 + img[..., 1].astype(np.uint16) * 151 + img[..., 2].astype(np.uint16) * 28 + 128) >> 8).astype(np.uint8)
    th = float(np.percentile(g[::8, ::8], 45))
    mlut = np.clip((np.arange(256, dtype=np.float32) - th) * 6.0 + 128.0, 0, 255).astype(np.uint8)
    m = mlut[g]
    if mn >= 1.0 - 1e-6:
        return np.repeat(lut[m][..., None], 3, axis=2)
    # 部分ブレンド：uint8 LUT 同士の加算でオーバーフローせず float/uint16 確保ゼロ
    lut_x = (np.arange(256, dtype=np.float32) * (1.0 - mn)).astype(np.uint8)
    lut_m = (mlut.astype(np.float32) * mn).astype(np.uint8)
    out = lut_x[img]
    out += lut_m[g][..., None]
    if iv or bk:
        out = lut[out]
    return out


def hits(s):
    """カットの fx から、カメラのゆれを起こす衝撃 [[秒, 強さ]]"""
    return [[float(q.get("t", 0)), float(q.get("strength", 1))] for q in s.get("fx") or [] if q.get("type") in ("hit", "shake")]


def clock(shots, fps):
    """カットの timing → 描くコマごとの「動きのコマ番号」(F,)（小数あり。sample() で読む）。カメラは毎コマ動かしたままにできる。
    step: 2・3 で2コマ・3コマ打ち、holds: [[秒, 止める長さ]]（止めたあと、同じ長さで追いつく）、ramp: [[秒, 速さ], …]（間は滑らか）"""
    X = []
    for s, (a, n) in zip(shots, shot_frames(shots, fps)):
        q = s.get("timing") or {}; bad = set(q) - {"step", "holds", "ramp"}
        if bad: raise ValueError(f"timing: 知らない項目 {', '.join(sorted(bad))}。使えるのは step, holds, ramp")
        x = np.arange(n, dtype=float); r = q.get("ramp")
        if r is not None and len(r) == 0: raise ValueError("timing.ramp が空です")
        if r: r = sorted(r); tt = np.array([k[0] for k in r]) * fps; v = np.array([k[1] for k in r], float); i = np.clip(np.searchsorted(tt, x, "right") - 1, 0, len(r) - 1); j = np.minimum(i + 1, len(r) - 1); w = np.where(j > i, ss(0, 1, (x - tt[i]) / np.maximum(tt[j] - tt[i], 1e-9)), 0); sp = v[i] * (1 - w) + v[j] * w; x = np.r_[0, np.cumsum((sp[1:] + sp[:-1]) / 2)]
        y = x.copy(); st = int(q.get("step", 1))
        if st > 1: y = y[(np.arange(n) // st) * st]
        for t0, d in q.get("holds") or []:
            i, m = int(round(t0 * fps)), max(1, int(round(d * fps)))
            if i >= n: continue
            e = min(n - 1, i + 2 * m); y[i:min(i + m, n)] = x[i]; k = np.arange(min(i + m, n), e); y[k] = np.interp(k, [i + m - 1, e], [x[i], x[e]])
        X.append(a + np.clip(y, 0, n - 1))
    return np.concatenate(X)


def sample(D, P, x):
    """小数のコマ番号で姿勢を読む → (D, P)"""
    x = np.asarray(x, float); i = np.clip(np.floor(x + 1e-6).astype(int), 0, D.shape[1] - 1); j = np.minimum(i + 1, D.shape[1] - 1); w = np.clip(x - i, 0, 1); w = np.where(w < 1e-4, 0, w); A = D[:, i].copy(); m = w > 0
    if m.any():
        Am, Bm, wm = A[:, m], D[:, j][:, m], w[m]
        # 同じ回転（静止・単位行列）のペアは SVD をスキップ
        diff = np.abs(Am - Bm).max(axis=(-2, -1)) > 1e-7
        if diff.any():
            b_idx, f_idx = np.nonzero(diff)
            wf = wm[f_idx][:, None, None]
            M = Am[b_idx, f_idx] * (1.0 - wf) + Bm[b_idx, f_idx] * wf
            U, _, V = np.linalg.svd(M)
            U[..., 2] *= np.sign(np.linalg.det(U @ V))[..., None]
            out_m = Am.copy()
            out_m[b_idx, f_idx] = U @ V
            A[:, m] = out_m
    return A, P[:, i] * (1 - w)[:, None] + P[:, j] * w[:, None]


def _sub(rig, root):
    own = {rig.i[root]}
    for b in range(len(rig.names)):
        if rig.p[b] in own: own.add(b)
    return sorted(own)


LIMB = {"hand_l": ("UpperArm.L", "Forearm.L", "Hand.L"), "hand_r": ("UpperArm.R", "Forearm.R", "Hand.R"), "foot_l": ("UpperLeg.L", "LowerLeg.L", "Foot.L"), "foot_r": ("UpperLeg.R", "LowerLeg.R", "Foot.R")}


def foreshorten(M, rig, limb, eye, gain=.8, falloff=.35, always=False):
    """パンチ・キックの誇張。rig.matrices() の行列 M (骨,3,4) に掛ける → 新しい M。
    先（手・足）を 1+gain 倍、手前の節を falloff の割合で大きくし、関節でつながったまま。カメラへ向いているときだけ効く"""
    a, b, c = (rig.i[n] for n in LIMB[limb]); H = np.c_[rig.H, np.ones(len(rig.H))]; J = np.einsum("bij,bj->bi", M, H); d = unit(J[c] - J[a]); w = 1. if always else float(ss(.25, .8, d @ unit(np.asarray(eye, float) - J[c]))); g = gain * w
    if g < 1e-4: return M
    S = np.ones(len(M)); new = J.copy(); up, lo, tip = (set(_sub(rig, n)) for n in LIMB[limb]); s1, s2, s3 = 1 + g * falloff * .35, 1 + g * falloff, 1 + g
    for i in range(len(M)):
        if i not in up: continue
        s = s3 if i in tip else s2 if i in lo else s1; p = rig.p[i]; S[i] = s
        if i != a: new[i] = new[p] + (J[i] - J[p]) * S[p]
        if rig.names[i].startswith(("ElbowBend", "KneeBend")): S[i] = (s1 + s2) / 2
    N = M.copy()
    for i in up: N[i, :, :3] = M[i, :, :3] * S[i]; N[i, :, 3] = new[i] + (M[i, :, 3] - J[i]) * S[i]
    return N.astype(M.dtype)


def stretch(M, rig, amount, axis=(0, 0, 1), pivot=None, keep_head=True):
    """のび縮み。axis（世界の向き）へ 1+amount 倍、直角の向きは体積が変わらないよう細くする（負でつぶれる）。頭は形を保って付いていく"""
    k = 1 + float(np.clip(amount, -.6, 1.)); n = unit(axis); N = np.outer(n, n); S = N * k + (np.eye(3) - N) / np.sqrt(k); H = np.c_[rig.H, np.ones(len(rig.H))]; c = np.asarray(M[rig.i["Pelvis"]] @ H[rig.i["Pelvis"]] if pivot is None else pivot, float); O = M.astype(float).copy(); O[:, :, :3] = S @ M[:, :, :3]; O[:, :, 3] = (M[:, :, 3] - c) @ S.T + c
    if keep_head: h = _sub(rig, "Head"); i = rig.i["Head"]; j = M[i] @ H[i]; O[h, :, :3] = M[h, :, :3]; O[h, :, 3] = M[h, :, 3] - j + S @ (j - c) + c
    return O.astype(M.dtype)


def auto_stretch(v, fps, amount=.18, reference=4., recover=.12):
    """速さ (F,3) m/s から、のびる量 (F,) と向き (F,3) を作る。速いほどのび、ゆっくり戻る"""
    sp = np.linalg.norm(v, axis=1); x = np.clip(sp / reference, 0, 1); y = x.copy()
    for i in range(1, len(y)): y[i] = max(x[i], x[i] + (y[i - 1] - x[i]) * np.exp(-1 / fps / recover))
    return amount * y, unit(np.where(sp[:, None] > 1e-3, v, [0, 0, 1.]))


# ---- スクアッシュ＆ストレッチ（映像・モーション両対応）＋ 3D スミアフレーム ----
import math

STRETCH_PARTS = ("body", *LIMB)
SMEAR_PARTS = (*LIMB, "body")
_SMEAR_TIP = {
    "hand_r": "Hand.R",
    "hand_l": "Hand.L",
    "foot_r": "Foot.R",
    "foot_l": "Foot.L",
    "body": "Pelvis",
}
_STRETCH_KEYS = {"mode", "amount", "squash", "reference", "recover", "keep_head", "pivot", "part", "axis", "keys"}
_STRETCH_ITEM_KEYS = {"t", "amount", "axis", "pivot", "keep_head", "part"}
_SMEAR_KEYS = {"limbs", "threshold", "gain", "max_stretch", "keep_head", "t", "seconds"}


def _finite_num(v):
    return type(v) in (int, float) and math.isfinite(v)


def _check_axis(v, path):
    if v is None:
        return None
    if not isinstance(v, (list, tuple, np.ndarray)) or len(v) != 3 or not all(_finite_num(float(x)) if isinstance(x, (int, float, np.floating, np.integer)) and type(x) is not bool else False for x in v):
        raise ValueError(f"{path}: [x, y, z] の有限な3成分にしてください")
    arr = np.asarray(v, dtype=float)
    if float(np.linalg.norm(arr)) < 1e-8:
        raise ValueError(f"{path}: ゼロ以外の向きにしてください")
    return tuple(float(x) for x in unit(arr))


def _check_pivot(v, path):
    if isinstance(v, str):
        if v not in ("pelvis", "feet"):
            raise ValueError(f"{path}: 'pelvis'、'feet'、または [x, y, z] にしてください")
        return v
    if isinstance(v, (list, tuple, np.ndarray)) and len(v) == 3 and all(
        (type(x) in (int, float) or isinstance(x, (np.floating, np.integer))) and math.isfinite(float(x)) for x in v
    ):
        return tuple(float(x) for x in v)
    raise ValueError(f"{path}: 'pelvis'、'feet'、または有限な [x, y, z] にしてください")


def validate_stretch(spec, path="stretch"):
    """カットの stretch 指定を検証・正規化する。None / False なら None。"""
    if spec is None or spec is False:
        return None
    if spec is True or spec == "auto":
        return dict(
            mode="auto", amount=.18, squash=.12, reference=4., recover=.12,
            keep_head=True, pivot="pelvis", part="body", axis=None,
        )
    if isinstance(spec, list):
        spec = dict(mode="keys", keys=spec)
    if not isinstance(spec, dict):
        raise ValueError(f"{path}: true、'auto'、キー配列、または辞書にしてください")
    extra = set(spec) - _STRETCH_KEYS
    if extra:
        raise ValueError(f"{path}: 知らない項目 {sorted(extra)}。使えるのは {', '.join(sorted(_STRETCH_KEYS))}")
    mode = spec.get("mode", "keys" if "keys" in spec else "auto")
    if mode not in ("auto", "keys"):
        raise ValueError(f"{path}.mode: 'auto' または 'keys' にしてください")
    keep_head = spec.get("keep_head", True)
    if type(keep_head) is not bool:
        raise ValueError(f"{path}.keep_head: true か false にしてください")
    part = spec.get("part", "body")
    if part not in STRETCH_PARTS:
        raise ValueError(f"{path}.part: 使えるのは {', '.join(STRETCH_PARTS)}")
    pivot = _check_pivot(spec.get("pivot", "pelvis"), f"{path}.pivot")
    axis = _check_axis(spec.get("axis"), f"{path}.axis")

    if mode == "auto":
        amount = spec.get("amount", .18)
        squash = spec.get("squash", .12)
        reference = spec.get("reference", 4.)
        recover = spec.get("recover", .12)
        if not (_finite_num(amount) and 0. <= amount <= 1.):
            raise ValueError(f"{path}.amount: 0〜1.0 の数にしてください")
        if not (_finite_num(squash) and 0. <= squash <= .6):
            raise ValueError(f"{path}.squash: 0〜0.6 の数にしてください")
        if not (_finite_num(reference) and reference > 0.):
            raise ValueError(f"{path}.reference: 0 より大きい数にしてください")
        if not (_finite_num(recover) and recover > 0.):
            raise ValueError(f"{path}.recover: 0 より大きい数にしてください")
        return dict(
            mode="auto", amount=float(amount), squash=float(squash),
            reference=float(reference), recover=float(recover),
            keep_head=keep_head, pivot=pivot, part=part, axis=axis,
        )

    raw_keys = spec.get("keys")
    if not isinstance(raw_keys, list) or not raw_keys:
        raise ValueError(f"{path}.keys: 1件以上のキー配列にしてください")
    norm_keys = []
    for idx, item in enumerate(raw_keys):
        kp = f"{path}.keys[{idx}]"
        if not isinstance(item, dict):
            raise ValueError(f"{kp}: 辞書にしてください")
        kextra = set(item) - _STRETCH_ITEM_KEYS
        if kextra:
            raise ValueError(f"{kp}: 知らない項目 {sorted(kextra)}。使えるのは {', '.join(sorted(_STRETCH_ITEM_KEYS))}")
        t = item.get("t")
        amt = item.get("amount")
        if not (_finite_num(t) and t >= 0.):
            raise ValueError(f"{kp}.t: 0 以上の有限な秒数にしてください")
        if not (_finite_num(amt) and -.6 <= amt <= 1.):
            raise ValueError(f"{kp}.amount: -0.6〜1.0 の数にしてください")
        k_axis = _check_axis(item.get("axis"), f"{kp}.axis") if "axis" in item else (axis if axis is not None else (0., 0., 1.))
        if k_axis is None:
            k_axis = (0., 0., 1.)
        k_pivot = _check_pivot(item["pivot"], f"{kp}.pivot") if "pivot" in item else pivot
        k_head = item.get("keep_head", keep_head)
        if type(k_head) is not bool:
            raise ValueError(f"{kp}.keep_head: true か false にしてください")
        k_part = item.get("part", part)
        if k_part not in STRETCH_PARTS:
            raise ValueError(f"{kp}.part: 使えるのは {', '.join(STRETCH_PARTS)}")
        norm_keys.append(dict(t=float(t), amount=float(amt), axis=k_axis, pivot=k_pivot, keep_head=k_head, part=k_part))
    norm_keys.sort(key=lambda k: k["t"])
    return dict(mode="keys", keys=norm_keys, keep_head=keep_head, pivot=pivot, part=part, axis=axis)


def validate_smear(spec, path="smear"):
    """カットの smear（3Dスミアフレーム）指定を検証・正規化する。None / False なら None。"""
    if spec is None or spec is False:
        return None
    if spec is True or spec == "auto":
        return dict(
            limbs=["hand_r", "hand_l", "foot_r", "foot_l"],
            threshold=2.5, gain=.18, max_stretch=.85, keep_head=True, t=None, seconds=None,
        )
    if not isinstance(spec, dict):
        raise ValueError(f"{path}: true、'auto'、または辞書にしてください")
    extra = set(spec) - _SMEAR_KEYS
    if extra:
        raise ValueError(f"{path}: 知らない項目 {sorted(extra)}。使えるのは {', '.join(sorted(_SMEAR_KEYS))}")
    limbs = spec.get("limbs", ["hand_r", "hand_l", "foot_r", "foot_l"])
    if limbs == "all":
        limbs = list(SMEAR_PARTS)
    if not isinstance(limbs, list) or not limbs or any(x not in SMEAR_PARTS for x in limbs):
        raise ValueError(f"{path}.limbs: 'all' または {', '.join(SMEAR_PARTS)} の非空リストにしてください")
    threshold = spec.get("threshold", 2.5)
    gain = spec.get("gain", .18)
    max_stretch = spec.get("max_stretch", .85)
    keep_head = spec.get("keep_head", True)
    t0 = spec.get("t")
    secs = spec.get("seconds")
    if not (_finite_num(threshold) and threshold >= 0.):
        raise ValueError(f"{path}.threshold: 0 以上の数にしてください")
    if not (_finite_num(gain) and 0. <= gain <= 2.):
        raise ValueError(f"{path}.gain: 0〜2.0 の数にしてください")
    if not (_finite_num(max_stretch) and 0. <= max_stretch <= 1.5):
        raise ValueError(f"{path}.max_stretch: 0〜1.5 の数にしてください")
    if type(keep_head) is not bool:
        raise ValueError(f"{path}.keep_head: true か false にしてください")
    if t0 is not None and not (_finite_num(t0) and t0 >= 0.):
        raise ValueError(f"{path}.t: 0 以上の秒数にしてください")
    if secs is not None and not (_finite_num(secs) and secs > 0.):
        raise ValueError(f"{path}.seconds: 0 より大きい秒数にしてください")
    return dict(
        limbs=list(limbs), threshold=float(threshold), gain=float(gain),
        max_stretch=float(max_stretch), keep_head=keep_head,
        t=(float(t0) if t0 is not None else None),
        seconds=(float(secs) if secs is not None else None),
    )


def stretch_part(M, rig, amount, axis=(0, 0, 1), *, pivot=None, keep_head=True, part="body"):
    """全身または四肢（hand_l/hand_r/foot_l/foot_r）を体積保存で伸び縮みさせる。"""
    if abs(float(amount)) < 1e-6:
        return M
    if part == "body":
        return stretch(M, rig, amount, axis, pivot=pivot, keep_head=keep_head)
    if part not in LIMB:
        raise ValueError(f"stretch_part: 知らない部位 {part!r}")
    root_name = LIMB[part][0]
    if root_name not in rig.i:
        return M
    k = 1. + float(np.clip(amount, -.6, 1.))
    n = unit(axis)
    N = np.outer(n, n)
    S = N * k + (np.eye(3) - N) / np.sqrt(k)
    a = rig.i[root_name]
    H_a = np.append(rig.H[a], 1.)
    c = np.asarray(M[a] @ H_a if pivot is None else pivot, dtype=float)
    O = M.astype(float).copy()
    sub = _sub(rig, root_name)
    for idx in sub:
        O[idx, :, :3] = S @ M[idx, :, :3]
        O[idx, :, 3] = (M[idx, :, 3] - c) @ S.T + c
    return O.astype(M.dtype)


def _joint_world(rig, D, P, root, name, start, count):
    if name not in rig.i:
        return None
    idx = rig.i[name]
    h = np.append(rig.H[idx], 1.)
    pts = np.empty((count, 3), dtype=float)
    for j in range(count):
        M = rig.matrices(D, P, start + j, root[start + j])
        pts[j] = M[idx] @ h
    return pts


def _resolve_pivot(pivot, pelvis_pt, feet_pt):
    if pivot == "pelvis":
        return tuple(float(x) for x in pelvis_pt)
    if pivot == "feet":
        return tuple(float(x) for x in feet_pt)
    return tuple(float(x) for x in pivot)


def stretch_track(shots, fps, rig, D, P, root):
    """全カットの stretch 指定からコマごとの変形辞書リスト（該当なしなら None）を作る。"""
    if not any(q.get("stretch") for q in shots):
        return None
    fr = shot_frames(shots, fps)
    F = fr[-1][0] + fr[-1][1]
    out = [None] * F
    for q, (a, n) in zip(shots, fr):
        cfg = validate_stretch(q.get("stretch"))
        if cfg is None or n <= 0:
            continue
        pelvis_w = _joint_world(rig, D, P, root, "Pelvis", a, n)
        if pelvis_w is None:
            continue
        fl = _joint_world(rig, D, P, root, "Foot.L", a, n)
        fr_pt = _joint_world(rig, D, P, root, "Foot.R", a, n)
        if fl is not None and fr_pt is not None:
            feet_w = (fl + fr_pt) * .5
        else:
            feet_w = pelvis_w.copy()
            feet_w[:, 2] = root[a:a + n, 2, 3]

        if cfg["mode"] == "auto":
            if n > 1:
                v = np.gradient(pelvis_w, 1. / fps, axis=0)
                az = np.gradient(v[:, 2], 1. / fps)
            else:
                v = np.zeros_like(pelvis_w)
                az = np.zeros(n, dtype=float)
            amt_v, axis_v = auto_stretch(v, fps, cfg["amount"], cfg["reference"], cfg["recover"])
            sq_raw = np.zeros(n, dtype=float)
            if cfg["squash"] > 0. and n > 1:
                prev_vz = np.r_[v[0, 2], v[:-1, 2]]
                landing = (az > 0.) & ((prev_vz < -.05) | (v[:, 2] < -.05))
                raw = np.where(landing, cfg["squash"] * np.clip(az / max(cfg["reference"] * 3., 1e-3), 0., 1.), 0.)
                decay = math.exp(-1. / fps / cfg["recover"])
                sq_raw[0] = raw[0]
                for j in range(1, n):
                    sq_raw[j] = max(raw[j], raw[j] + (sq_raw[j - 1] - raw[j]) * decay)
            for j in range(n):
                if sq_raw[j] > amt_v[j] and sq_raw[j] >= 1e-4:
                    out[a + j] = dict(
                        amount=-float(sq_raw[j]),
                        axis=(0., 0., 1.),
                        pivot=_resolve_pivot("feet", pelvis_w[j], feet_w[j]),
                        keep_head=cfg["keep_head"],
                        part=cfg["part"],
                    )
                elif abs(amt_v[j]) >= 1e-4:
                    ax = cfg["axis"] if cfg["axis"] is not None else tuple(float(x) for x in axis_v[j])
                    out[a + j] = dict(
                        amount=float(amt_v[j]),
                        axis=ax,
                        pivot=_resolve_pivot(cfg["pivot"], pelvis_w[j], feet_w[j]),
                        keep_head=cfg["keep_head"],
                        part=cfg["part"],
                    )
        else:
            keys = cfg["keys"]
            kt = [k["t"] for k in keys]
            for j in range(n):
                tj = j / fps
                if len(keys) == 1 or tj <= kt[0]:
                    k0 = keys[0]
                    amt, ax, piv, kh, pt = k0["amount"], k0["axis"], k0["pivot"], k0["keep_head"], k0["part"]
                elif tj >= kt[-1]:
                    k1 = keys[-1]
                    amt, ax, piv, kh, pt = k1["amount"], k1["axis"], k1["pivot"], k1["keep_head"], k1["part"]
                else:
                    hi = int(np.searchsorted(kt, tj, "right"))
                    lo = hi - 1
                    k0, k1 = keys[lo], keys[hi]
                    span = max(k1["t"] - k0["t"], 1e-9)
                    u = float(ss(0., 1., (tj - k0["t"]) / span))
                    amt = k0["amount"] * (1. - u) + k1["amount"] * u
                    ax_raw = np.asarray(k0["axis"], float) * (1. - u) + np.asarray(k1["axis"], float) * u
                    ax = tuple(float(x) for x in (unit(ax_raw) if np.linalg.norm(ax_raw) > 1e-8 else k0["axis"]))
                    base_k = k0 if u < .5 else k1
                    piv, kh, pt = base_k["pivot"], base_k["keep_head"], base_k["part"]
                if abs(amt) >= 1e-4:
                    out[a + j] = dict(
                        amount=float(amt),
                        axis=ax,
                        pivot=_resolve_pivot(piv, pelvis_w[j], feet_w[j]),
                        keep_head=kh,
                        part=pt,
                    )
    return out if any(x is not None for x in out) else None


def smear_track(shots, fps, rig, D, P, root):
    """全カットの smear 指定からコマごとの 3D スミア変形リスト（該当なしなら None）を作る。"""
    if not any(q.get("smear") for q in shots):
        return None
    fr = shot_frames(shots, fps)
    F = fr[-1][0] + fr[-1][1]
    out = [None] * F
    for q, (a, n) in zip(shots, fr):
        cfg = validate_smear(q.get("smear"))
        if cfg is None or n <= 1:
            continue
        t_start = 0. if cfg["t"] is None else cfg["t"]
        t_end = (n / fps + 1.) if cfg["seconds"] is None else (t_start + cfg["seconds"])
        series = {}
        for limb in cfg["limbs"]:
            jname = _SMEAR_TIP[limb]
            pts = _joint_world(rig, D, P, root, jname, a, n)
            if pts is not None:
                series[limb] = pts
        for j in range(1, n):
            tj = j / fps
            if not (t_start - 1e-6 <= tj <= t_end + 1e-6):
                continue
            items = []
            for limb, pts in series.items():
                v = (pts[j] - pts[j - 1]) * fps
                speed = float(np.linalg.norm(v))
                if speed > cfg["threshold"]:
                    amt = min(cfg["max_stretch"], (speed - cfg["threshold"]) * cfg["gain"])
                    if amt >= 1e-4:
                        ax = tuple(float(x) for x in unit(v))
                        items.append((limb, float(amt), ax, cfg["keep_head"]))
            if items:
                out[a + j] = items
    return out if any(x is not None for x in out) else None


def smear_bones(M, rig, items):
    """smear_track の1コマ分を骨行列 M へ適用する。"""
    out = M
    for part, amount, axis, keep_head in items:
        out = stretch_part(out, rig, amount, axis, keep_head=keep_head, part=part)
    return out


def apply_deform(M, rig, plan, shot, f, *, eye=None, include_foreshorten=True):
    """カットの foreshorten / stretch / smear を骨行列 M へまとめて適用する。
    shot に各キーが無い場合は plan 側にデータがあってもスキップする（video=False 分離用）。"""
    out = M
    if include_foreshorten and shot.get("foreshorten") and eye is not None:
        out = foreshorten(out, rig, shot["foreshorten"], eye)
    st = getattr(plan, "stretch", None)
    if shot.get("stretch") and st is not None and 0 <= f < len(st) and st[f] is not None:
        q = st[f]
        out = stretch_part(
            out, rig, q["amount"], q["axis"],
            pivot=q["pivot"], keep_head=q["keep_head"], part=q["part"],
        )
    sm = getattr(plan, "smear", None)
    if shot.get("smear") and sm is not None and 0 <= f < len(sm) and sm[f] is not None:
        out = smear_bones(out, rig, sm[f])
    return out
