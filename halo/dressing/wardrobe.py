# Copyright (c) 2027 Lida
"""全身の着替え（手袋・胴着）の段取り：体を組む → 手袋と胴着とひもを解く → 検査 → 場面ごとに記録する。
途中の結果は work/dressing/<作品>/ に残り、元が変わった段から先だけをやり直す。再生は full.py"""
import inspect, os, pickle, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.spatial import cKDTree
from . import bodice, glove, lace, record, skin, take
from .act import FPS
from .mesh import crossing, edges
from .solver import say

PARTS = {"手袋": ("offL", "offR", "onL", "onR"), "胴着": ("skirt_off", "bodice_off", "bodice_on", "skirt_on")}


def _read(f):
    with open(f, "rb") as h: return pickle.load(h)


def _kept(f):
    """Work.keep が残した物（先頭に印が付いている）"""
    with open(f, "rb") as h: pickle.load(h); return pickle.load(h)


def _write(f, x):
    t = f.with_name(f".{f.name}.{os.getpid()}.tmp")
    with open(t, "wb") as h: pickle.dump(x, h, protocol=5)
    t.replace(f)


def _body(work):
    """服の下まで面のある体。作品の形の設定が同じ間は、組んだ物を使う"""
    from ..notes import stamps
    from . import cmd
    return work.keep("bare", lambda: skin.bare(work.folder), cmd.mark(sorted(x for x in stamps(work.folder).items() if x[0] not in skin.DRESS), inspect.getsource(skin.bare), skin.DRESS, skin.MENDS))


def _same(base, bare):
    """組み立て済みの人物と、服の無い体の形が同じか。服に隠れて引っ込めた所は違ってよい"""
    f, p = base.face, bare[0]
    if len(f.V) != len(p.V): raise ValueError(f"組み立て済みの人物と、今の作品の体で、肌の点の数が違います（{len(f.V)} と {len(p.V)}）。python -m halo notes <作品> --build で組み直します")
    e = np.linalg.norm(np.asarray(f.V, float) - p.V, axis=1); k = (e < 1e-4).mean()
    if k < .4: raise ValueError(f"組み立て済みの人物の体の形が、今の作品と違います（同じ位置の点が {k:.0%}）。python -m halo notes <作品> --build で組み直します")


class Dresser:
    def __init__(s, work):
        s.work, s.w = work, work.c.wardrobe
        if s.w is None: raise ValueError(f"{work.folder.name} の dressing.json に wardrobe がありません。書き方は docs/着脱.md です")
        s.base = _read(work.file)["base"]; b = s.base; s.bare = _body(work); _same(b, s.bare); lost = [n for n in [*s.w["glove"]["soft"], *s.w["glove"]["hard"], *s.w["bodice"]["follow"], *s.w["lower"]] if n not in b.parts]
        if lost: raise ValueError(f"人物に {'・'.join(lost)} がありません。dressing.json の wardrobe の名前を確かめます")
        s.who = skin.Who(dict(bones=b.rig.b, drive=b._drive), s.bare, work.c); s.log = []

    def run(s, scene, name):
        say("解く", name); r = s.work.solve(scene, s.work.out / name); s.log.append(r["report"]); return [r["clothes"][c.name] for c in scene.clothes]

    def calc(s, act):
        """→ 記録に使う、計算した物"""
        if act == "手袋": return dict(glove_off=glove.off(s.who, s.base.parts, s.w["glove"], s.run), glove_on=glove.on(s.who, s.base.parts, s.w["glove"], s.run))
        o = bodice.off(s.who, s.base.parts, s.w["bodice"], s.run); return dict(bodice=o, bodice_on=bodice.on(o, s.run), ropes=lace.ropes(o, s.run))

    def check(s, act, m):
        r = {}
        if act == "手袋":
            BT = m["glove_off"].arm.BT; be = edges(BT)
            for k, n in (("glove_off", "外す"), ("glove_on", "はめる")):
                o = m[k]; e = edges(o.T); X = o.X; B = o.body.astype(float); F = range(0, len(X), 3); bad = [f for f in F if crossing(B[f], BT, X[f], e) + crossing(X[f], o.T, B[f], be)]; L = np.linalg.norm(o.V0[e[:, 0]] - o.V0[e[:, 1]], axis=1); hand = B[-1][np.unique(BT)]; z = np.median(cKDTree(hand).query(X[-1])[0]) * 1e3; r[n] = dict(調べたコマ=len(F), 腕と交差したコマ=len(bad), 伸び最大=round(max(float((np.linalg.norm(X[f][e[:, 0]] - X[f][e[:, 1]], axis=1) / L).max()) for f in F), 2), 終わりの腕までの距離_mm=round(float(z), 1))
            r["ok"] = not any(r[n]["腕と交差したコマ"] for n in ("外す", "はめる")) and r["外す"]["終わりの腕までの距離_mm"] > 60 and r["はめる"]["終わりの腕までの距離_mm"] < 8; return r
        o = m["bodice"]
        for n, Q in (("外す", o.Q), ("着る", m["bodice_on"])):
            N = len(Q[0]); F = range(0, N, 3); bad = bodice.faults(o, Q, F); gap = max(float(np.linalg.norm(Q[0][f][i] - Q[k][f][j], axis=1).max()) for f in F for k, (i, j) in o.tack.items()) * 1e3; jump = max(float(np.linalg.norm(np.diff(q, axis=0), axis=2).max()) for q in Q) * 1e3; r[n] = dict(調べたコマ=len(F), 交差したコマ=len(bad), 交差=bad, 布と殻の間の最大_mm=round(gap, 1), 動きの最大_mm毎コマ=round(jump, 1))
        r["着終わりと元の差_mm"] = round(max(float(np.linalg.norm(q[0] - p.V, axis=1).max()) for q, p in zip(m["bodice_on"], o.P)) * 1e3, 2); r["ok"] = all(r[n]["交差したコマ"] <= LOOSE and r[n]["布と殻の間の最大_mm"] < 8 for n in ("外す", "着る")) and r["着終わりと元の差_mm"] < 5; return r


LOOSE = 3      # 殻を完全な板へ戻した分、1 mm 未満だけ体へ入るコマが少し残る


_W = {}


def _open(file, made, bare, c, folder):
    b = _read(file)["base"]; who = skin.Who(dict(bones=b.rig.b, drive=b._drive), _kept(bare), c); _W["s"] = record.Set(b, who, c, folder, _read(made))


def _one(name): s = _W["s"]; t = time.time(); mb, n = record.save(s.make(name), s.r, name, take.home(s.folder) / "全身"); return name, dict(コマ=n, 秒=round((n - 1) / FPS, 2), 大きさ_MB=mb, 作成_秒=round(time.time() - t))


def do(work, act, store=False, check=True, jobs=4):
    """act：手袋・胴着 → 報告"""
    if store and act == "胴着":
        lost = [n for n in take.NAMES if not (take.home(work.folder) / f"{n}.npz").is_file()]
        if lost: raise ValueError(f"胴着の記録には、スカートの撮り置き（{'・'.join(lost)}）が要ります。先に --act 外す 留める --take")
    s = Dresser(work); m = s.calc(act); L = s.log; r = dict(計算_秒=round(sum(x["solve_seconds"] for x in L)), CPU_コア=round(max(x["cpu_cores_used"] for x in L), 2), 解いた段=len(L), 前の結果を使った段=sum(bool(x.get("reused")) for x in L))
    if check: r["検査"] = s.check(act, m)
    if store:
        f = work.out / f"made_{'glove' if act == '手袋' else 'bodice'}.pkl"; _write(f, m); N = PARTS[act]; say("記録", *N)
        with ProcessPoolExecutor(min(jobs, len(N)), initializer=_open, initargs=(str(work.file), str(f), str(work.out / "bare.pkl"), work.c, str(work.folder))) as pool: r["記録"] = dict(pool.map(_one, N))
    return r
