"""Step 1: the whole river.
python river.py SCENE [cell=.05] [warm=6] [save=1] [any option below]
Reads scene.json, ground.npz, animal.npz (optional). Writes water/w_FRAME.npz (skin, foam, spray) and water/box_FRAME.npz (what the fine box needs)."""
import os, time
import numpy as np
import common
from common import options, say, path, save_npz

folder, opt = options()
S = common.load_scene(folder)
num = lambda k, d: float(opt.get(k, d))
common.guard()
import flip, surf, white, view

wp = flip.wp
G, animal = common.Ground(folder), common.load_animal(folder, num("hit", 1)) if opt.get("animal", "1") == "1" else None
LO, HI, DX = S["lo"], S["hi"], num("cell", S["cell"])
F0, F1 = int(num("first", S["first"])), int(num("last", S["last"]))
STILL = num("level", S.get("level", 0.0))  # still water level; a running river stands higher, because rocks hold it back
level = lambda x, y: STILL + S.get("drop", 0.0) * (y - LO[1])  # and higher upstream
free = lambda x, y: np.ones_like(x)  # 0..1: how freely the water runs at a place (lower it for a calm bay)
speed = lambda x, y: np.full_like(x, S["speed"])

# ---- how many particles: 8 a cell
x, y = np.meshgrid(G.corner[0] + G.cell * np.arange(G.H.shape[0]), G.corner[1] + G.cell * np.arange(G.H.shape[1]), indexing="ij")
inside = (x > LO[0]) & (x < HI[0]) & (y > LO[1]) & (y < HI[1])
volume = float((np.clip(level(x, y) - np.maximum(G.H, LO[2]), 0, None) * inside).sum() * G.cell**2)
most = int(volume * 8 / DX**3 * 1.45) + 200_000
say("water %.1f m3, about %.1f million particles" % (volume, volume * 8 / DX**3 / 1e6))
sim = flip.Flip(LO, HI, DX, most, G.H, G.corner, G.cell, level, speed, STILL, slope=num("slope", 0.010), guide_time=num("guide", 3.0), body_on=animal is not None)
flow = sim.current(G.H, G.cell, G.corner, num("speed", S["speed"]), free)
sim.fill(True)
initial = sim.N
target = float(initial)
# 端の半端な区画は面積が違う。上下流端と浅い岸を除く列で遅い水位補正を行う。
deep = sim.depth > .5*sim.depth.max()
deep[-1,:] = False
deep[:,0] = deep[:,-1] = False
area = volume/max(float(sim.depth.max()), DX)

if not initial or not np.isfinite(flow).all():
    raise ValueError("水深または流入口を確認してください")
# 固定幅の深部標本では岩や移動物による局所的な盛り上がりまで給水に反映される。
# 全域の粒子在庫から、流入量を緩やかに補正する。
last_error = 0.
integral = 0.
nominal = max(float(np.median(flow)), .001)
unit = (DX/2)**3

say("grid", sim.n, "| particles %.2f million | flow %.1f to %.1f m3/s |" % (sim.N / 1e6, flow.min(), flow.max()), common.card())

foam = white.White(sim, cap=num("white", 4) * 1e6, kt=num("strain", 3.2e6), kc=num("crest", 8e6), kb=num("brake", 2.8e6), T=(num("t0", 10), num("t1", 34)), B=(num("b0", 9), num("b1", 25)))
SKIN = dict(fine=num("fine", 0.5), rounds=int(num("soft", 3)), R=num("R", 2.4))
fine = S.get("fine")
warm, save = int(num("warm", S["warm_seconds"]) * flip.HZ), int(num("save", 1))
now, begun, gain = 0, False, 1.0


def before_step(part, n):
    """before every small step: the animal moves to where it is at the end of the step, the foam does the step before"""
    global begun
    if animal:
        animal.put(sim, now - 1 + part)
    if begun and now > F0 - 4 * flip.HZ:
        foam.step(1 / flip.HZ / n)
    begun = True


def store(f):
    P, T, V = view.join_parts(surf.skin(sim, **SKIN))
    X, W, K, L, A, I = foam.get()
    h = np.float16
    losses = sim.why.numpy()[:3].astype(np.int64)
    if sim.born - losses.sum() != sim.N:
        raise ArithmeticError("粒子収支が一致しません")
    save_npz(path(folder, "w", f), balance=np.array([initial,sim.born-initial,*losses]), particles=sim.N, P=P, T=T, V=V.astype(h), X=X, W=W.astype(h), K=K, L=L.astype(h), I=I.astype(np.int32), lo=np.array(LO), hi=np.array(sim.hi), dx=DX)
    if fine and animal:  # speeds and fullness round the fine box, with a border of 6 cells
        a = [max(int((fine["lo"][i] - LO[i]) / DX) - 6, 0) for i in (0, 1)]
        b = [min(int((fine["hi"][i] - LO[i]) / DX) + 7, sim.n[i]) for i in (0, 1)]
        ph = 0.5 * DX
        n = tuple(int((fine["hi"][i] - fine["lo"][i]) / ph) + 2 for i in range(3))
        phi = surf.field(sim, fine["lo"], n, ph, rounds=SKIN["rounds"], R=SKIN["R"]).numpy().astype(h)
        part = {k: getattr(sim, k)[a[0] : b[0] + 1, a[1] : b[1] + 1].numpy().astype(h) for k in ("u", "v", "w", "rho")}
        save_npz(path(folder, "box", f), o=np.array(LO) + np.array((*a, 0)) * DX, dx=DX, phi=phi, po=np.array(fine["lo"]), ph=ph, **part)



t0 = time.time()
for k in range(-warm, F1 - F0 + 1):
    t, now = time.time(), F0 + k
    if k > -warm:
        if deep.any():
            deficit = float(np.median((sim.depth-sim.fillh)[deep]))
            correction = np.clip(deficit,-DX,DX)*area/(unit*flip.HZ*2)
            target = float(np.clip(target+correction,.90*initial,1.12*initial))
        error = (sim.N-target)*unit/nominal
        integral = float(np.clip(integral + error/flip.HZ, -.12, .25))
        gain = float(np.clip(1 - 4*error - integral - .35*(error-last_error)*flip.HZ, .12, 1.35))
        last_error = error
        sim.inflow(gain)
        sim.drive = float(np.clip(1 + error, .9, 1.3))
    sim.picture(least=2, before=before_step)
    wp.synchronize()
    if k % flip.HZ == 0 or k == F1 - F0:
        say("stock",sim.N,initial,"gain",gain)
        lack = 100 * float(np.median((sim.depth - sim.fillh)[sim.depth > 0.5 * sim.depth.max()]))
        say("frame", now, "| %.2f s, %d steps, solver %d rounds | %.2f million particles | water lacks %.0f cm | fastest %.1f m/s |" % (time.time() - t, sim.info["n"], sim.info["it"], sim.N / 1e6, lack, sim.quick()), foam.tell().split(";")[0])
    if k < 0:
        if common.STOP:
            break
        continue
    if save and k % save == 0:
        store(now)
    if common.STOP:
        break
say("done in %.1f minutes," % ((time.time() - t0) / 60), common.card())

if common.STOP: raise MemoryError()
