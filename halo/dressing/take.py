# Copyright (c) 2026 Lida
"""撮り置き：計算した着脱を、動画・ゲーム・GLB で再生できる形にして残す。布の計算器も GPU も要らずに読める。

work/dressing/<作品>/take/<外す・留める>.npz に、体の骨の動き（髪の揺れ込み）と、実物の服の点を1コマずつ入れる。
面・色・材質は入れない（作品の人物から取るので、色を直しても撮り直しは要らない）。服の形か骨が変わったら、読むときに理由を出して止まる。"""
import copy, json, os, pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from ..core.geom import normals
from ..core.rig import Rig
from ..move.sway import sway
from . import act, person, show
ROOT = Path(__file__).resolve().parents[2]; NAMES = ("外す", "留める"); STEP = 2.5e-5      # STEP：点の位置の刻み m


def home(folder): return ROOT / "work/dressing" / Path(folder).resolve().name / "take"


_W = {}


def _open(project, out, file, X):
    from . import cmd
    w = cmd.Work(project, out, file).ready(); rig = Rig(w.d["bones"]); BV, BT, BW = w.B
    for p in w.d["parts"].values(): p.src = np.arange(len(p.V))      # 分ける前の点の番号
    _W.update(w=w, X=X, rig=rig, R=show.Real(w.d, w.clothes, w.o, act.Hands(w.d, rig).cut(BT, BW), None))


def _shape(a):
    f, D, P = a; w, R = _W["w"], _W["R"]; BV, _, BW = w.B; S = R.shapes([x[f].astype(float) for x in _W["X"]], act.lbs(_W["rig"], BV, BW, D[:, None], P[:, None], 0))
    return {n: (np.round(q / STEP).astype(np.int32), np.round(normals(q, R.P[n].T, R.P[n].weld) * 127).astype(np.int8)) for n, q in S.items()}


def bake(work, name, X, move, jobs=4):
    """→ 保存した場所と大きさ。X: 服ごとの (コマ, 点, 3)、move: 骨格と人物 → 体の動き"""
    d = work.d; rig = Rig(d["bones"]); n = len(X[0]); G, pel, _, _, _ = move(rig, d); sway(rig, d["chains"], G, pel, act.FPS, [(0, n)]); D, P = rig.fk(G, pel)
    with ProcessPoolExecutor(jobs, initializer=_open, initargs=(str(work.folder), str(work.out), str(work.file), X)) as pool: S = list(pool.map(_shape, [(f, D[:, f], P[:, f]) for f in range(n)], chunksize=8))
    for p in d["parts"].values(): p.src = np.arange(len(p.V))
    R = show.Real(d, work.clothes, work.o, None, None); A = dict(D=D.astype("f4"), P=P.astype("f4"), rest=np.asarray(rig.H, "f4")); parts = {}
    for k, (m, p) in enumerate(R.P.items()):
        V = np.stack([s[m][0] for s in S]); lo = (V.min((0, 1)) + V.max((0, 1))) // 2; V = V - lo
        if np.abs(V).max() > 32767: raise ValueError(f"{m}: 動く範囲が大きすぎて残せません（{np.abs(V).max() * STEP:.2f} m）")
        A |= {f"V{k}": V.astype(np.int16), f"N{k}": np.stack([s[m][1] for s in S]), f"o{k}": lo * STEP, f"T{k}": p.T.astype(np.int32), f"m{k}": np.asarray(p.mat), f"s{k}": p.src.astype(np.int32), f"w{k}": np.asarray(p.weld).astype(np.int32), f"r{k}": np.asarray(d["parts"][m].V, "f4")}; parts[m] = k
    f = work.out / "take" / f"{name}.npz"; f.parent.mkdir(exist_ok=True); t = f.with_name(f".{name}.{os.getpid()}.npz"); A["info"] = json.dumps(dict(name=name, fps=act.FPS, frames=n, bones=list(rig.names), parts=parts, floor=FLOOR), ensure_ascii=False); np.savez_compressed(t, **A); t.replace(f); under(work); return dict(ファイル=str(f), 大きさ_MB=round(f.stat().st_size / 1e6, 1), 秒=round((n - 1) / act.FPS, 2), 点=sum(len(s) for s in (A[f"s{k}"] for k in parts.values())))


FLOOR = -.075


def under(work):
    """スカートの下にはく物。中に着る服の GLB から、使う部品だけを残す"""
    q = work.c.under
    if not q: return
    w = person.wear(work.d, q["inner"]); f = work.out / "take/under.pkl"; t = f.with_name(f".under.{os.getpid()}.tmp"); L = {}
    for n in q["parts"]: p = L[n] = person.pack(w[n]); p.name = n
    with open(t, "wb") as h: pickle.dump(dict(parts=L, hide=q["hide"]), h)
    t.replace(f)


class Take:
    """1つの動き。at(秒) で、コマの間もなめらかに読む"""
    def __init__(s, file):
        Z = np.load(file); i = json.loads(str(Z["info"])); s.name, s.fps, s.n, s.bones, s.floor = i["name"], i["fps"], i["frames"], i["bones"], i["floor"]; s.D, s.P, s.rest = Z["D"].astype(float), Z["P"].astype(float), Z["rest"]; s.seconds = (s.n - 1) / s.fps; s.parts = {n: {a: Z[f"{b}{k}"] for a, b in dict(V="V", N="N", at="o", T="T", mat="m", src="s", weld="w", rest="r").items()} for n, k in i["parts"].items()}

    def fits(s, base):
        """作品の人物と、撮った時の人物が同じか。違えば理由"""
        r = base.rig; bad = [n for n in s.bones if n not in r.i]
        if bad: return f"骨 {bad[0]} がありません"
        e = np.linalg.norm(np.asarray(r.H, float)[[r.i[n] for n in s.bones]] - s.rest, axis=1).max() * 1e3
        if e > .5: return f"骨の位置が最大 {e:.1f} mm 違います"
        for n, q in s.parts.items():
            p = base.parts.get(n)
            if p is None or len(p.V) != len(q["rest"]): return f"服の部品 {n} の点の数が違います"
            e = np.abs(np.asarray(p.V, float) - q["rest"]).max() * 1e3
            if e > .5: return f"服の部品 {n} の形が最大 {e:.1f} mm 違います"

    def step(s, t): x = float(np.clip(t * s.fps, 0, s.n - 1)); i = min(int(x), s.n - 2); return i, x - i

    def points(s, n, t):
        """→ (点, 向き)。骨格の座標"""
        q = s.parts[n]; i, u = s.step(t); mix = lambda A: A[i] * np.float32(1 - u) + A[i + 1] * np.float32(u); return mix(q["V"]) * np.float32(STEP) + q["at"].astype("f4"), mix(q["N"]) * np.float32(1 / 127)


_KEEP = {}


def load(folder, base, name):
    f = home(folder) / f"{name}.npz"; how = f"python -m halo dressing {folder} --act 外す 留める --take"
    if not f.is_file(): raise ValueError(f"着脱の「{name}」の撮り置きがありません。先に {how}")
    k = str(f), f.stat().st_mtime_ns
    if k not in _KEEP: _KEEP[k] = Take(f)
    t = _KEEP[k]; why = t.fits(base)
    if why: raise ValueError(f"着脱の「{name}」の撮り置きが、今の人物と合いません：{why}。人物を組み直してから {how}")
    return t
