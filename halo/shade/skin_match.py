# Copyright (c) 2026 Lida
"""肌の色を、見本（動画・絵）の画面の色に合わせる。python -m halo skin <作品> --from 動画か絵 … [--write]

見本と今の描画を、同じ読み方で読む：肌の色あいの画素を Lab の細かい升に数え、いちばん多い色を日なた、それより暗い山を影、さらに暗い山を濃い影とする。
今の色は、部位（顔・首・胸・手・ひざ）ごとに寄って描いた図から読む。光のにじみ（look の bloom）は静止画・動画と同じにする：切って測ると日なたが約4%暗く出て、明るすぎる値を返してしまう。影は、同じ立ち姿を横からも描いて拾う。
値は face/look.json の skin（lit・shadow。どちらも画面に出る色）。--write で、今のずれの分を直した値を書く（次に halo face・notes --build で効く）"""
import json
from pathlib import Path
import numpy as np

PARTS = {"顔": ("Head", .24, (0, 60)), "胸元": ("UpperChest", .30, (0, 40)), "背中": ("UpperChest", .34, (180, 140)), "手": ("Hand.L", .22, (90, 0)), "もも": ("LowerLeg.L", .34, (0, 90))}
hexa = lambda c: "#" + "".join(f"{int(round(float(v))):02x}" for v in np.clip(c, 0, 255))


def lab(a):
    import cv2
    return cv2.cvtColor((np.asarray(a, np.float32) / 255).reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3)


def tones(pixels, step=1.2):
    """肌の画素 → [(色 rgb, 画素の割合)] 日なた・影・濃い影の順（無い物は出ない）。明るさ L が日なたと 9 も違わない山は、赤みや塗った淡い影なので数えない"""
    A = np.asarray(pixels, float).reshape(-1, 3); L = lab(A); hue = np.degrees(np.arctan2(L[:, 2], L[:, 1])); c = np.hypot(L[:, 1], L[:, 2]); m = (L[:, 0] > 26) & (c > 4.5) & (c < 40) & (hue > 8) & (hue < 72); A, L = A[m], L[m]
    if len(A) < 400: return []
    key = np.floor(L / step).astype(int); u, inv, n = np.unique(key, axis=0, return_inverse=True, return_counts=True); inv = inv.ravel(); mid = (u + .5) * step; o = np.argsort(-n)[:160]; w = np.array([n[(np.abs(u - k) <= 1).all(1)].sum() for k in u[o]]); out = []; last = 1e9
    for k in np.argsort(-w):
        v = mid[o[k]]
        if any(np.linalg.norm(v - q) < 5 for q, _ in out): continue
        if w[k] / len(A) < .012: break
        out.append((v, w[k] / len(A)))
    if not out: return []
    top = max(out[:3], key=lambda q: q[0][0] if q[1] > .25 * out[0][1] else -1); L_ = [top] + sorted([q for q in out if top[0][0] - 32 < q[0][0] < top[0][0] - 9 and q[0][1] > top[0][1]], key=lambda q: -q[1])[:2]; L_[1:] = sorted(L_[1:], key=lambda q: -q[0][0]); return [(np.median(A[np.linalg.norm(L - v, axis=1) < 2.2], 0), float(r)) for v, r in L_]


def sample(files, frames=16):
    """動画・絵の画素を集める"""
    import cv2
    P = []
    for f in files:
        f = Path(f)
        if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
            from PIL import Image
            a = Image.open(f).convert("RGB"); a.thumbnail((900, 900)); P.append(np.asarray(a).reshape(-1, 3)); continue
        v = cv2.VideoCapture(str(f)); n = int(v.get(cv2.CAP_PROP_FRAME_COUNT)); got = 0
        for k in np.linspace(0, max(n - 2, 0), frames).astype(int):
            v.set(cv2.CAP_PROP_POS_FRAMES, int(k)); ok, a = v.read()
            if ok: P.append(cv2.cvtColor(a[::2, ::2], cv2.COLOR_BGR2RGB).reshape(-1, 3)); got += 1
        v.release()
        if not got: raise ValueError(f"動画のコマを読めません：{f}")
    return np.concatenate(P)


def now(scene, px=420):
    """今の描画の、部位ごとの色。爪は肌の影と色が近いので外す"""
    import copy
    from .. import notes as N
    s = scene; whole = s.base; s.base = copy.copy(whole); s.base.parts = {n: p for n, p in whole.parts.items() if not all(getattr(m, "kind", None) == "nail" for m in p.mats)}; s.sent = False; keep = s.root, s.pose_name, s.look_name, set(s.hidden), s.bloom; o = {}; s.bloom = float(s.look.get("bloom", .25)); s.look_name = "toon"; s.pose_name = "立ち"; s.hidden = set(s.groups)
    try:
        for n, (bone, wide, yaws) in PARTS.items():
            at = np.asarray(s.poses["立ち"][1])[s.base.rig.i[bone]].reshape(-1, 3)[0]; s.target = s.root[:3, :3] @ at + s.root[:3, 3]; s.pitch, s.dist, P = 0., wide / 2 / np.tan(np.radians(N.FOV / 2)), []
            for y in yaws: s.yaw = float(y); P.append(np.asarray(s.draw((px, px)))[..., :3].reshape(-1, 3))
            o[n] = tones(np.concatenate(P))
    finally: s.root, s.pose_name, s.look_name, s.hidden, s.bloom = keep; s.base, s.sent = whole, False
    return o


def fit(want, have, old):
    """画面の色 have を want にするための、look.json の skin の新しい値。old 今の値（lit・shadow）"""
    from ..core.geom import lin
    enc = lambda v: np.where(v <= .0031308, v * 12.92, 1.055 * np.maximum(v, 1e-9) ** (1 / 2.4) - .055) * 255; L = lambda c: np.array(lin(hexa(c)))
    return {k: hexa(enc(np.clip(np.array(lin(old[k])) * L(w) / np.maximum(L(h), 1e-6), 0, 1))) for k, w, h in zip(("lit", "shadow"), want, have) if w is not None and h is not None}


def run(project, files, write=False, frames=16):
    from .. import notes as N
    s = N.Scene(project); f = s.folder / "face" / "look.json"; look = json.loads(f.read_text("utf8")) if f.is_file() else {}; old = look.get("skin") or {}; ref = tones(sample(files, frames)); T = now(s)
    if not ref: raise ValueError("見本から肌の色を読めませんでした（肌が大きく写った動画か絵を渡してください）")
    name = ("日なた", "影", "濃い影"); show = lambda L: {n: dict(色=hexa(c), 割合=round(r * 100, 1)) for n, (c, r) in zip(name, L)}; off = {}
    for n, L in T.items():
        off[n] = {k: dict(今=hexa(L[i][0]), 差=[int(round(v)) for v in L[i][0] - ref[i][0]]) for i, k in enumerate(name[:2]) if i < len(L) and i < len(ref)}
    have = [np.mean([L[i][0] for L in T.values() if i < len(L)], 0) if any(i < len(L) for L in T.values()) else None for i in range(2)]; want = [ref[i][0] if i < len(ref) else None for i in range(2)]; new = fit(want, have, old) if {"lit", "shadow"} <= set(old) else {}; r = dict(ok=True, 見本=show(ref), 部位ごと=off, いちばん大きいずれ=max((abs(v) for o in off.values() for x in o.values() for v in x["差"]), default=None), 今の値={k: old.get(k) for k in ("lit", "shadow")}, 合わせる値=new, 古い=s.old())
    if write:
        if not new: raise ValueError("face/look.json に skin（lit・shadow）がないので書けません")
        raw = f.read_text("utf8")
        for k, v in new.items():
            if raw.count(old[k]) != 1: raise ValueError(f"look.json の {k} の値 {old[k]} が1か所に決まりません。手で書いてください：{v}")
            raw = raw.replace(old[k], v)
        t = f.with_suffix(".new"); t.write_bytes(raw.encode("utf8")); t.replace(f); r["書いた"] = str(f)
    return r
