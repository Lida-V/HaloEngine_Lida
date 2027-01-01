# Copyright (c) 2026 Lida
"""布の本計算の共通の窓口。場面はどの計算器でも同じ形で書き、計算する中身だけを差し替える。

座標は骨格の座標（正面 +X・左 +Y・上 +Z・m）、時刻は秒。計算器ごとの軸・素材の値・命令は、それぞれの受け持ち（*_worker.py）が直す。
場面はフォルダ1つ：scene.json（設定）と scene.npz（配列）。結果は result.npz と report.json。計算器は別のプロセスで動くので、
Python の版やライブラリの違いがエンジンへ混ざらず、計算器が落ちてもエンジンは止まらない。

CPU を使いすぎないため、計算器は使う本数（cores）を絞り、低い優先度で動かす。"""
import ctypes, hashlib, json, os, shutil, subprocess, sys, time
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
from .mesh import crossing, edges

HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]


def say(*a): print(*a, file=sys.stderr, flush=True)      # 途中経過。結果の JSON は標準出力へ


# 素材。数字の効き方は計算器で違うので、名前で指定し、値は計算器ごとに持つ
FABRICS = {"綿": {"ppf": {"young-mod": 5500, "poiss-rat": .35, "bend": 4.3, "strain-limit": .05}},
           "サテン": {"ppf": {"young-mod": 500, "poiss-rat": .4, "bend": 1.42, "strain-limit": .06}},
           "ウール": {"ppf": {"young-mod": 2000, "poiss-rat": .4, "bend": 3.67, "strain-limit": .08}},
           "タイツ": {"ppf": {"young-mod": 260, "poiss-rat": .3, "bend": .4, "strain-limit": 1.8, "ease-rest-shape": 1.}},      # よく伸びて、放すと戻る
           "伸びる綿": {"ppf": {"young-mod": 1500, "poiss-rat": .35, "bend": 2., "strain-limit": .25, "ease-rest-shape": 1.}},
           "ニット": {"ppf": {"young-mod": 500, "poiss-rat": .3, "bend": 1.5, "strain-limit": .9}},                # 首が伸びて頭を通る
           "絹": {"ppf": {"young-mod": 500, "poiss-rat": .4, "bend": .5, "strain-limit": .06}},
           "デニム": {"ppf": {"young-mod": 10000, "poiss-rat": .25, "bend": 40., "strain-limit": .03}},
           "金属": {"ppf": {"young-mod": 3e5, "poiss-rat": .3, "bend": 3e3, "strain-limit": 0.}},      # 厚みのある閉じた殻にして使う。rigid（ppf の PDRD）は1反復が約10倍重い
           "段スカート": {"ppf": {"young-mod": 2500, "poiss-rat": .3, "bend": 60., "bend-rest-from-geometry": 1., "strain-limit": .35, "stitch-stiffness": 10.}},
           "伸びる手袋": {"ppf": {"young-mod": 350, "poiss-rat": .3, "bend": .8, "strain-limit": 1.2}},      # 手の幅を、手首の口が通れるだけ伸びる
           "胴着の布": {"ppf": {"young-mod": 2500, "poiss-rat": .3, "bend": 6., "bend-rest-from-geometry": 1., "strain-limit": .6}},
           "硬い殻": {"ppf": {"young-mod": 2e5, "poiss-rat": .3, "bend": 2e5, "bend-rest-from-geometry": 1., "strain-limit": 0.}},      # 解いた後で、完全な板へ戻して使う
           "紐": {"ppf": {"young-mod": 1e7, "bend": 1.}}, "締めた紐": {"ppf": {"young-mod": 1e7, "bend": .4}}}


@dataclass
class Grip:
    """つかむ所。verts を track（コマ, 点, 3）に沿って strength の強さで引き、release 秒で放す"""
    name: str; verts: np.ndarray; times: np.ndarray; track: np.ndarray; release: float; strength: float = 1.


@dataclass
class Cloth:
    name: str; V: np.ndarray; T: np.ndarray; fabric: str = "綿"; density: float = .25; friction: float = .2; gap: float = .001; grips: list = field(default_factory=list)
    rest: np.ndarray = None      # 伸び縮みしていないときの形（点, 3）。体より小さく書くと、着た時に張る
    stitch: tuple = None         # 縫い付け (点の番号 (k,4), 重み (k,4))：1列目の点を、残り3点の面の上の位置へ留める
    over: bool = False           # 始めから重なっている所を許す（組んだ服は、段どうしが少し食い込んでいる）
    rigid: bool = False          # 形を変えない板。T は閉じた面
    thick: float = 0.            # 半分の厚み m。紐（T が辺）はこれが太さの半分


@dataclass
class Body:
    """動く体。track は times ごとの点の位置（コマ, 点, 3）"""
    name: str; T: np.ndarray; times: np.ndarray; track: np.ndarray; friction: float = .2; gap: float = .001


@dataclass
class Scene:
    clothes: list; bodies: list; seconds: float; fps: int = 30; dt: float = 1 / 120; floor: float | None = 0.; settle: float = .15; air: float = 0.              # 空気の抵抗の係数（1 で実物の布くらい。0 は計算器の既定）
    tacks: list = field(default_factory=list)      # 別の服どうしの留め (元, 先, 点の番号 (k,6), 重み (k,6), 強さ)
    sub: int = 4      # 1コマを sub 倍細かく書き出し、交差の無い形を選ぶ


def write(scene, folder):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True); A = {}; J = dict(seconds=scene.seconds, fps=scene.fps, dt=scene.dt, floor=scene.floor, air=scene.air, sub=scene.sub, settle=scene.settle, clothes=[], bodies=[])
    for i, c in enumerate(scene.clothes):
        if c.fabric not in FABRICS: raise ValueError(f"素材 {c.fabric} はありません。使えるのは {', '.join(FABRICS)}")
        A[f"c{i}_V"], A[f"c{i}_T"], A[f"c{i}_R"] = c.V.astype("f8"), c.T.astype("i4"), (np.zeros((0, 3)) if c.rest is None else c.rest.astype("f8")); G = []
        for g in c.grips:
            k = f"c{i}_g{len(G)}"; A[k + "_i"], A[k + "_t"], A[k + "_X"] = np.asarray(g.verts, "i4"), np.asarray(g.times, "f8"), np.asarray(g.track, "f4")
            if len(g.track) != len(g.times) or g.track.shape[1] != len(g.verts): raise ValueError(f"つかむ所 {g.name}: 時刻・点・位置の数が合いません")
            G.append(dict(name=g.name, release=g.release, strength=g.strength))
        J["clothes"].append(dict(name=c.name, fabric=FABRICS[c.fabric], density=c.density, friction=c.friction, gap=c.gap, thick=c.thick, over=c.over, rigid=c.rigid, grips=G))
        if c.stitch is not None: A[f'c{i}_SI'], A[f'c{i}_SW'] = np.asarray(c.stitch[0], 'i4'), np.asarray(c.stitch[1], 'f4'); A.update({f'c{i}_SR': np.asarray(c.stitch[2], 'f4')} if len(c.stitch) > 2 else {})      # 3つ目：縫い目の自然な長さ（省くと始めの形の長さ）
    for i, b in enumerate(scene.bodies):
        u, T_ = np.unique(b.T, return_inverse=True)      # 面で使わない点は渡さない（残すと、点だけが布に当たる）
        A[f"b{i}_T"], A[f"b{i}_t"], A[f"b{i}_X"] = T_.reshape(-1, 3).astype("i4"), np.asarray(b.times, "f8"), b.track[:, u].astype("f4"); J["bodies"].append(dict(name=b.name, friction=b.friction, gap=b.gap))
    J["tacks"] = [dict(a=x[0], b=x[1], k=float(x[4])) for x in scene.tacks]
    for i, x in enumerate(scene.tacks): A[f't{i}_I'], A[f't{i}_W'] = np.asarray(x[2], 'i4'), np.asarray(x[3], 'f4'); A.update({f't{i}_R': np.asarray(x[5], 'f4')} if len(x) > 5 else {})
    np.savez(folder / "scene.npz", **A); (folder / "scene.json").write_text(json.dumps(J, ensure_ascii=False, indent=1), "utf8")
    return folder


# ---- 計算器の表。足すときは、使えるかの判定と、起動の仕方だけを書く ----
def _nvidia():
    try: ctypes.WinDLL("nvcuda.dll") if sys.platform == "win32" else ctypes.CDLL("libcuda.so.1"); return True
    except OSError: return False


def _ppf(): r = Path(os.environ.get("HALO_PPF") or ROOT / "work/ppf"); return None if not (r / "frontend").is_dir() else "NVIDIA の GPU がありません" if not _nvidia() else r


BACKENDS = {"ppf": dict(find=_ppf, use="貫通を防ぐ本計算（映像・着脱）", device="GPU", cannot=())}


# 省いてよい項目：python（起動する Python）、worker（受け持ちのファイル）、env（足す環境変数）。cannot は、その計算器ができないこと（needs の名前）


def needs(scene):
    """この場面に要る機能 → 計算器の cannot と比べる"""
    C = scene.clothes; return {k for k, v in {"紐": any(c.T.shape[1] == 2 for c in C), "始めからの重なり": any(c.over for c in C), "縫い付け": any(c.stitch is not None for c in C) or bool(scene.tacks), "硬い板": any(c.rigid for c in C)}.items() if v}


def stop(p):
    """計算器を、その子も含めて止める"""
    if sys.platform == "win32": subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
    else: import signal; os.killpg(p.pid, signal.SIGKILL)


def available(): return {k: isinstance(b["find"](), Path) for k, b in BACKENDS.items()}


def clean(scene, S, sub):
    """計算器は、刻みの間を直線でつないでコマを書き出すので、まれに交差した形が混じる。全コマを自前で検査し、交差のあるコマは隣の細かいコマの交差の無い形へ替える"""
    B = scene.bodies; n = (len(S[0]) - 1) // sub + 1; tris = [i for i, c in enumerate(scene.clothes) if c.T.shape[1] == 3]; e = {i: edges(scene.clothes[i].T) for i in tris}; eb = [edges(b.T) for b in B]; swaps, left = {}, {}
    def count(k, q):
        t = k / scene.fps; bad = 0; P = [b.track[max(min(int(np.searchsorted(b.times, t + 1e-6) - 1), len(b.track) - 1), 0)].astype(float) for b in B]
        for i in tris:
            X, T = S[i][q].astype(float), scene.clothes[i].T; bad += crossing(X, T, X, e[i], True) + sum(crossing(p, b.T, X, e[i]) + crossing(X, T, p, E_) for p, b, E_ in zip(P, B, eb))
            for j in tris:
                if j != i: bad += crossing(X, T, S[j][q].astype(float), e[j])
        return bad
    base = count(0, 0) if any(c.over for c in scene.clothes) else 0      # 始めから重なっている服は、始めの数を超えなければよい
    pick = []
    for k in range(n):
        best = None
        for d in (0, -1, 1, -2, 2, -3, 3):
            q = k * sub + d
            if not 0 <= q < len(S[0]): continue
            c = count(k, q)
            if best is None or c < best[1]: best = (q, c)
            if c <= base: break
        pick.append(best[0])
        if best[0] != k * sub: swaps[k] = best[0] - k * sub
        if best[1] > base: left[k] = best[1]
    return [x[pick] for x in S], dict(替えたコマ=swaps, 残った交差=left, 始めの重なり=base, 検査したコマ=n)


def _key(folder, worker):
    """場面の中身と受け持ちの印。同じなら解き直さない"""
    h = hashlib.sha256((folder / "scene.json").read_bytes() + worker.read_bytes())
    with np.load(folder / "scene.npz") as z:
        for k in sorted(z.files): h.update(k.encode()); h.update(z[k].tobytes())
    return h.hexdigest()[:24]


def solve(scene, folder, backend="auto", cores=4, timeout=1500):
    """場面を解く → {"clothes": {名前: (コマ, 点, 3)}, "report": …}。場面と受け持ちが前と同じなら、残した結果を読む。選んだ計算器が使えない・失敗したときは、別の計算へ替えずに理由を返して止める"""
    have = available()
    if backend == "auto":
        backend = next((k for k, v in have.items() if v and not needs(scene) & set(BACKENDS[k]["cannot"])), None)
        if backend is None: raise RuntimeError("着脱の本計算に使える計算器がありません（ppf を work/ppf に置くか、HALO_PPF で場所を渡します。NVIDIA の GPU が要ります）")
    if backend not in BACKENDS: raise ValueError(f"計算器 {backend} はありません。使えるのは {', '.join(BACKENDS)}")
    if not have[backend]: raise RuntimeError(f"計算器 {backend} を使えません（{BACKENDS[backend]['find']() or '未導入'}）")
    lack = needs(scene) & set(BACKENDS[backend]["cannot"])
    if lack: raise RuntimeError(f"計算器 {backend} は {'・'.join(sorted(lack))} を扱えません。ほかの計算器を選んでください")
    folder = write(scene, folder); B = BACKENDS[backend]; root = B["find"](); out = folder / "result.npz"; note = folder / "report.json"; worker = Path(B.get("worker") or HERE / f"{backend}_worker.py"); key = _key(folder, worker)
    if out.is_file() and note.is_file():
        r = json.loads(note.read_text("utf8"))
        if r.get("key") == key:
            with np.load(out) as z: return {"clothes": {c.name: z[f"c{i}"] for i, c in enumerate(scene.clothes)}, "report": {**r, "reused": True}}
    [(folder / k).unlink(missing_ok=True) for k in ("result.npz", "report.json", "raw.npz", "raw.json")]; t = time.time()
    job = root / "halo_jobs" / f"{folder.name}-{key[:8]}"; shutil.rmtree(job, ignore_errors=True); job.mkdir(parents=True)      # 計算器は自分のフォルダの中だけに書く
    env = {**os.environ, "PYTHONPATH": str(root), "PYTHONUTF8": "1", "PATH": os.pathsep.join([str(root / "python"), str(root / "bin"), os.environ["PATH"]]), "HALO_CORES": str(cores),
           **{k: str(cores) for k in ("RAYON_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")}}
    env.update(B.get("env", {})); exe = B.get("python") or root / ("python/python.exe" if sys.platform == "win32" else "python/bin/python3")
    log = open(folder / "worker.log", "w", encoding="utf8")
    p = subprocess.Popen([str(exe), str(worker), str(folder), str(job)], env=env, stdout=log, stderr=log, creationflags=0x4000 if sys.platform == "win32" else 0, start_new_session=sys.platform != "win32")   # BELOW_NORMAL
    try: code = p.wait(timeout)
    except subprocess.TimeoutExpired: stop(p); raise RuntimeError(f"{timeout} 秒で終わらないので止めました。記録 {folder / 'worker.log'}")
    except BaseException: stop(p); raise      # 途中で止められたら、計算器も残さない
    finally: log.close()
    for f in job.iterdir(): shutil.move(str(f), str(folder / {"result.npz": "raw.npz", "report.json": "raw.json"}.get(f.name, f.name)))      # 検査が済むまで正式な名前にしない
    shutil.rmtree(job, ignore_errors=True)
    raw = folder / "raw.npz"
    if code or not raw.is_file(): raise RuntimeError(f"計算器 {backend} が失敗しました（{code}）。\n" + (folder / "worker.log").read_text("utf8", "replace")[-1500:])
    with np.load(raw) as z: S = [z[f"c{i}"] for i in range(len(scene.clothes))]
    X, swaps = clean(scene, S, scene.sub); np.savez(out, **{f"c{i}": x for i, x in enumerate(X)}); r = json.loads((folder / "raw.json").read_text("utf8")); r.update(key=key, check=swaps, backend=backend, total_seconds=round(time.time() - t, 1))
    raw.unlink()      # 細かいコマは大きいので残さない
    if not r["finished"]: raise RuntimeError(f"計算器 {backend} が {r['frames']} / {r['wanted']} コマで止まりました。記録 {folder / 'solver.log'}")
    note.write_text(json.dumps(r, ensure_ascii=False, indent=1), "utf8"); return {"clothes": {c.name: X[i] for i, c in enumerate(scene.clothes)}, "report": r}
