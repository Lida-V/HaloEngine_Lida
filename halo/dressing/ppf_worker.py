# Copyright (c) 2026 Lida
"""ZOZO's Contact Solver（ppf、Apache-2.0）の受け持ち。同梱の Python 3.11 で動く。軸は (x,y,z) → (y,z,x) で、上を +Y にそろえる。"""
import json, os, shutil, sys, time
from pathlib import Path
import numpy as np, psutil
F, O = Path(sys.argv[1]), Path(sys.argv[2]); J = json.loads((F / "scene.json").read_text("utf8")); Z = np.load(F / "scene.npz"); CORES = int(os.environ.get("HALO_CORES", 4))
me = psutil.Process(); me.cpu_affinity(list(range(psutil.cpu_count()))[-CORES:])      # 使う本数を絞る。子にも引き継がれる
t0 = time.time()
from frontend import App
to = lambda X: np.asarray(X, float)[..., [1, 2, 0]]; back = lambda X: X[..., [2, 0, 1]]
app = App.create("halo_" + O.name.encode("ascii", "ignore").decode()); scene = app.scene.create()
for i, b in enumerate(J["bodies"]):
    X = to(Z[f"b{i}_X"]); t = Z[f"b{i}_t"]; app.asset.add.tri(b["name"], X[0], Z[f"b{i}_T"]); o = scene.add(b["name"], b["name"]); o.param.set("friction", b["friction"]).set("contact-gap", b["gap"]); p = o.pin()
    for k in range(1, len(t)): p.move_to(X[k], float(t[k - 1]), float(t[k]))
for i, c in enumerate(J["clothes"]):
    cord = Z[f"c{i}_T"].shape[1] == 2; (app.asset.add.rod if cord else app.asset.add.tri)(c["name"], to(Z[f"c{i}_V"]), Z[f"c{i}_T"]); o = scene.add(c["name"], c["name"]); hard = c.get("rigid"); o = o.as_pdrd() if hard else o; q = o.param.set("density", c["density"]).set("friction", c["friction"]).set("contact-gap", c["gap"]).set("contact-offset", c.get("thick", 0.))
    if not cord and not hard: q.set("bend-rest-from-geometry", 1.)
    if c.get("over"): q.set("allow-existing-intersection", 1.)
    if f"c{i}_SI" in Z.files: app.asset.add.stitch(f"縫い{i}", (Z[f"c{i}_SI"], Z[f"c{i}_SW"])); o.stitch(f"縫い{i}", rest_length=Z[f"c{i}_SR"] if f"c{i}_SR" in Z.files else "initial")
    if len(Z[f"c{i}_R"]): o.set_rest_vert(to(Z[f"c{i}_R"])); q.set("ease-rest-shape", 1.)
    for k, v in c["fabric"]["ppf"].items(): q.set(k, v)
    for j, g in enumerate(c["grips"]):
        n = f"c{i}_g{j}"; X = to(Z[n + "_X"]); t = Z[n + "_t"]; p = o.pin([int(x) for x in Z[n + "_i"]]).pull(g["strength"])
        for k in range(1, len(t)): p.move_to(X[k], float(t[k - 1]), float(t[k]))
        p.unpin(g["release"])
for i, x in enumerate(J.get("tacks", [])): scene.cross_stitch(x["a"], x["b"], Z[f"t{i}_I"], Z[f"t{i}_W"], stiffness=x["k"], rest_length=Z[f"t{i}_R"] if f"t{i}_R" in Z.files else "initial")
if J["floor"] is not None: scene.add.invisible.wall([0, J["floor"], 0], [0, 1, 0])
fixed = scene.build(); SUB = J["sub"]; frames = round(J["seconds"] * J["fps"]) * SUB; s = app.session.create(fixed)
s.param.set("dt", J["dt"]).set("fps", J["fps"] * SUB).set("frames", frames).set("inactive-momentum").set("min-newton-steps", 4)
if J.get("air"): s.param.set("air-density", 1.2).set("air-drag-coefficient", J["air"])
s.param.dyn("inactive-momentum").time(J["settle"]).hold().change(False); s = s.build(); t1 = time.time()
# 付属の command.bat は UTF-8 で、日本語版 Windows の cmd が読み違える。計算器を直接起動する
root = Path(os.environ["PYTHONPATH"].split(os.pathsep)[0]); path = Path(s.info.path); (path / "output").mkdir(exist_ok=True)
with open(O / "solver.log", "wb") as a, open(O / "solver.err", "wb") as e:
    p = psutil.Popen([str(root / ("target/cuda/release/ppf-contact-solver" + (".exe" if sys.platform == "win32" else ""))), "--path", str(path), "--output", str(path / "output")], cwd=str(root), stdout=a, stderr=e); cpu = rss = 0.
    while p.poll() is None:
        try: c = p.cpu_times(); cpu = c.user + c.system; rss = max(rss, p.memory_info().rss)
        except psutil.Error: pass
        time.sleep(.25)
t2 = time.time(); done = (path / "output/finished.txt").is_file(); n = max((int(x.stem[5:]) for x in (path / "output").glob("vert_*.bin")), default=-1)
if n < 1: print(open(O / "solver.log", errors="replace").read()[-2500:], open(O / "solver.err", errors="replace").read()[-1500:]); sys.exit(1)
from frontend._cbor_bridge_ import loads_vertex_map
R = [np.fromfile(path / f"output/vert_{k}.bin", "f4").reshape(-1, 3) for k in range(n + 1)]; M = loads_vertex_map((path / "map.pickle").read_bytes())
np.savez(O / "result.npz", **{f"c{i}": np.stack([back(x[np.asarray(M[c["name"]], int)]) for x in R]).astype("f4") for i, c in enumerate(J["clothes"])})
adv = s.get.log.numbers("time-per-frame") or []
(O / "report.json").write_text(json.dumps(dict(finished=done, frames=n + 1, wanted=frames + 1, prepare_seconds=round(t1 - t0, 1), solve_seconds=round(t2 - t1, 1), solver_cpu_seconds=round(cpu, 1), cpu_cores_used=round(cpu / max(t2 - t1, .1), 2), prepare_cpu_seconds=round(sum(me.cpu_times()[:2]), 1), ram_mb=round(rss / 2**20), cores=CORES), ensure_ascii=False), "utf8")
home = path.parent
if home.name.startswith("halo_"): shutil.rmtree(home, ignore_errors=True)      # 計算器の途中のファイル
if not done: print("途中で止まりました", n, "/", frames, open(O / "solver.log", errors="replace").read()[-1500:])
