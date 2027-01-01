# Copyright (c) 2027 Lida
"""服の下まで面のある肌。組み立て済みの人物は、服に隠れる面を外し、縁の下の肌を引っ込めてあるので、脱いだ体には使えない。
作品の写しから服・髪・飾りを抜いて、同じ設定で体だけを組む（体の形・曲げの補正は作品と同じ）。"""
import copy, json, sys, tempfile, time
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d
from ..core.rig import Rig
from ..move.tools import ss5
from .mesh import biggest, edges, manifold, tidy
from .person import pack
ROOT = Path(__file__).resolve().parents[2]; DRESS = ("hair.json", "deco.json", "expressions.json", "luster.json", "slim.json", "dressing.json"); MENDS = ("edits.json", "bends.json", "mesh.json")      # 抜くファイル・体に掛かる行だけを残すファイル


def _mine(x, names): q = [*x.get("parts", ()), *([x["part"]] if "part" in x else [])]; return all(n in names for n in q)


def bare(folder):
    """→ 肌の部品（骨格の座標、T字の休止）と、骨の位置"""
    from .. import spec, trial
    from ..person import build
    folder = Path(folder).resolve(); inside = ROOT / "work/dressing"; inside.mkdir(parents=True, exist_ok=True); t = time.time(); tmp = Path(tempfile.mkdtemp(prefix="bare-", dir=inside))
    try:
        trial.copy(folder, tmp)
        for f in [*(tmp / "models").glob("*.json"), *(tmp / n for n in DRESS)]: f.unlink(missing_ok=True)
        d = json.loads((tmp / "project.json").read_text("utf8")); body = {p["name"] for p in json.loads((ROOT / "assets/base" / d["character"]["base"] / "base.json").read_text("utf8"))["parts"]}
        for f in (tmp / n for n in MENDS):
            if f.is_file(): L = json.loads(f.read_text("utf8")); f.write_text(json.dumps([x for x in L if _mine(x, body)], ensure_ascii=False), "utf8")
        q = spec.normalize({k: v for k, v in d.items() if k in ("character", "look", "world")})["character"]; b, r = build(q, tmp); p = b.face; print("服の無い体を組みました", round(time.time() - t), "秒、段", len(r["ran"]), file=sys.stderr, flush=True); return p, {n: np.asarray(b.rig.H[i], float) for n, i in b.rig.i.items()}
    finally: trial.drop(tmp, inside)


# ---- 着替えの計算に使う体 ----
WELD = 1e-6      # m。これより近い点は同じ点とみなす


def used(V, T): u, i = np.unique(T, return_inverse=True); return V[u], i.reshape(-1, 3), u


def weld(V, T):
    """同じ位置の点をまとめる → (残す点の番号, 面)。つぶれた面は外す"""
    _, f, w = np.unique(np.round(np.asarray(V, float) / WELD).astype(np.int64), axis=0, return_index=True, return_inverse=True); T = w.ravel()[T]; return f, T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 2] != T[:, 0])]


def grain(V, T, size=.0075):
    """計算用に粒をそろえる（つぶれた三角をなくし、点を減らす）"""
    return tidy(*manifold(*used(V, T)[:2]), size)


def trim(V, T, f):
    """f > 0 の側を残す。境目に近い点を境目の線へ寄せてから切るので、細長い三角が残らない"""
    V = V.copy(); s = f(V); e = edges(T); c = e[(s[e[:, 0]] > 0) != (s[e[:, 1]] > 0)]; a, b = np.where((s[c[:, 0]] > 0)[:, None], c, c[:, ::-1]).T; t = s[a] / (s[a] - s[b]); best = {}
    for i, j, u in sorted(zip(a, b, t), key=lambda x: -x[2]): best.setdefault(j, V[j] + (V[i] - V[j]) * (1 - u))      # 外側の点を、いちばん近い境目へ
    for j, q in best.items(): V[j] = q
    ok = s > 0; ok[list(best)] = True; T = T[ok[T].all(1) & (s[T] > 0).any(1)]; return biggest(V, T)


def keys(K, t, soft=2.):
    """{秒: 位置} をなめらかにつなぐ"""
    x = np.array(sorted(K)); return gaussian_filter1d(PchipInterpolator(x, np.array([K[a] for a in x], float))(np.clip(t, x[0], x[-1])), soft, 0, mode="nearest")


def bump(t, a, b, c, d): return ss5(a, b, t) * (1 - ss5(c, d, t))


def part(w, names): return sum(np.asarray(v, "f8") for k, v in w.items() if k.split(".")[0].rstrip("123") in names)


class Who:
    """着替えの間の体。首から下の、服の下まで面のある肌"""
    def __init__(s, d, bare, c):
        p, H = bare; s.rig = Rig(d["bones"]); s.rig.deep = True; s.drive = d["drive"]; s.high = np.asarray(c.hands["waist"], float); far = max(np.linalg.norm(H[n] - s.rig.H[i]) for n, i in s.rig.i.items() if n in H)
        if far > 1e-3: raise ValueError(f"服の無い体と、組み立て済みの人物で、骨の位置が {far * 1e3:.1f} mm 違います。python -m halo notes <作品> --build で組み直します")
        q = copy.copy(p); k = (q.V[q.T][..., 2] <= c.neck + .004).all(1); q.T, q.mat = q.T[k], np.asarray(q.mat)[k]; q.N = q.Nk = q.quads = q.lost = None; q.nkeys = {}; q.src = np.arange(len(q.V)); q.keys = {a: x for a, x in q.keys.items() if a.startswith("Pose")}; s.skin = pack(q); b = [x for x in s.skin.W if x in s.rig.i and np.any(s.skin.W[x])]; M = np.stack([np.asarray(s.skin.W[x], float) for x in b], 1); t = M.sum(1, keepdims=True); s.I = [s.rig.i[x] for x in b], M / np.where(t > 0, t, 1)

    def pose(s, D, P):
        """D (骨,F,3,3)・P (骨,F,3) → 1コマの形を返す関数"""
        K = s.drive(s.rig, D)
        def at(f, names=None):
            V = np.asarray(s.skin.V, float)
            for k, x in s.skin.keys.items():
                w = K.get(k); w = 0. if w is None else float(np.ravel(w)[f if np.size(w) > 1 else 0])
                if abs(w) > 1e-4: V = V + w * x
            o = np.zeros_like(V)
            for a, b in enumerate(s.I[0]): w = s.I[1][:, a]; m = np.flatnonzero(w > 1e-5); o[m] += w[m, None] * ((V[m] - s.rig.H[b]) @ D[b, f].T + P[b, f])
            return {"体の肌": o}
        return at


def _tilt(a): c, s = np.cos(a), np.sin(a); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def flat(who, G):
    """素足で立つ足首：ハイヒール用のつま先立ちを起こし、かかとと足の指の付け根を同じ高さにする"""
    r, b = who.rig, who.skin; V = np.asarray(b.V, float); out = dict(G)
    for s in "LR": A = r.H[r.i["Foot." + s]]; B = r.H[r.i["Toes." + s]]; q = V[np.asarray(b.W["Foot." + s], "f8") > .6] - A; heel = q[q[:, 0] < np.percentile(q[:, 0], 12)]; sole = (V[np.asarray(b.W["Toes." + s], "f8") > .6] - B)[:, 2].min(); best = min(np.radians(np.arange(0, 60, .5)), key=lambda a: abs((heel @ _tilt(-a).T)[:, 2].min() - ((_tilt(-a) @ (B - A))[2] + sole))); out["Foot." + s] = np.broadcast_to(_tilt(-best), G["Foot." + s].shape)
    return out
