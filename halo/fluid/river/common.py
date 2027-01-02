"""Small shared things: options, scene folder, memory guard, PNG writer, quick camera."""
import ctypes, json, os, shutil, subprocess, sys, threading, time
import numpy as np

STOP = False  # becomes True when the computer runs out of memory: every script then stops cleanly


def options():
    """`script.py SCENE_FOLDER key=value ...`"""
    a = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else sys.argv[1:]
    if not a:
        sys.exit("usage: script.py SCENE_FOLDER [key=value ...]")
    return a[0], dict(q.split("=", 1) for q in a[1:])


def say(*q):
    print(time.strftime("%H:%M:%S"), *q, flush=True)


def load_scene(folder):
    s = json.load(open(os.path.join(folder, "scene.json"), encoding="utf8"))
    os.makedirs(os.path.join(folder, "water"), exist_ok=True)
    os.environ["HALO_RIVER_HZ"] = str(s["hz"])
    return s


def path(folder, name, frame):
    return os.path.join(folder, "water", "%s_%04d.npz" % (name, frame))


def free_memory():
    """free RAM in GB (Windows and Linux), None if unknown"""
    if os.name == "nt":

        class M(ctypes.Structure):
            _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong)]
            _fields_ += [(k, ctypes.c_ulonglong) for k in "tp ap tf af tv av ae".split()]

        m = M()
        m.l = ctypes.sizeof(M)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ap / 2**30
    try:
        return next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemAvailable")) / 2**20
    except Exception:
        return None


def card():
    q = ["nvidia-smi", "--query-gpu=memory.used,memory.total,temperature.gpu", "--format=csv,noheader,nounits"]
    try:
        u, t, c = subprocess.run(q, capture_output=True, text=True, timeout=8).stdout.strip().split("\n")[0].split(", ")
        return "card %.1f of %.1f GB, %s C" % (int(u) / 1024, int(t) / 1024, c)
    except Exception:
        return "card unknown"


def guard(low=2.5):
    def run():
        global STOP
        n = 0
        while True:
            a = free_memory()
            n = n + 1 if a is not None and a < low else 0
            if n == 3:
                STOP = True
                say("LOW MEMORY: only %.1f GB free, stopping after this frame" % a)
            time.sleep(2)

    threading.Thread(target=run, daemon=True).start()


def save_npz(fn, **d):
    """a half-written file never gets the real name"""
    if any(not np.isfinite(v).all() for v in d.values()):
        raise ValueError("nonfinite fluid data: " + fn)
    if shutil.disk_usage(os.path.dirname(fn)).free < sum(np.asarray(a).nbytes for a in d.values()) + 2**30:
        raise OSError("河川データの保存領域不足")
    np.savez(fn + ".part.npz", **d)
    os.replace(fn + ".part.npz", fn)


class Ground:
    """height of everything solid under the river, on a square map"""

    def __init__(s, folder):
        q = np.load(os.path.join(folder, "ground.npz"))
        s.H, s.corner, s.cell = q["H"].astype(np.float32), np.asarray(q["corner"], float), float(q["cell"])


class Animal:
    """a closed, animated mesh with the same triangles in every frame: animal.npz with first, v [frames, points, 3], t [triangles, 3]"""

    def __init__(s, folder, hit=1.0):
        import flip

        s.wp = wp = flip.wp
        q = np.load(os.path.join(folder, "animal.npz"))
        s.first, s.V, s.T, s.hit = int(q["first"]), q["v"].astype(np.float32), q["t"].astype(np.int32), hit
        s.x, s.v = wp.array(s.V[0], dtype=wp.vec3), wp.zeros(len(s.V[0]), dtype=wp.vec3)
        s.mesh = wp.Mesh(s.x, wp.array(s.T.ravel(), dtype=int), velocities=s.v, support_winding_number=True)

    def key(s, k):
        """before its first and after its last frame the animal stands still"""
        return s.V[min(max(k, 0), len(s.V) - 1)]

    def at(s, t):
        """puts the mesh where the animal is at frame t (with fraction) and gives it its real speed"""
        wp = s.wp
        k = int(np.floor(t - s.first))
        a = t - s.first - k
        p, q = s.key(k), s.key(k + 1)
        x, u = p * (1 - a) + q * a, (q - p) * int(os.environ["HALO_RIVER_HZ"])
        if s.hit != 1.0:  # strike the water harder than the real movement does (bigger splash), only where it moves down
            u = u * (1 + (s.hit - 1) * np.clip((0.55 - x[:, 2:]) / 0.25, 0, 1) * np.clip(-u[:, 2:] / 0.5, 0, 1))
        wp.copy(s.mesh.points, wp.array(x.astype(np.float32), dtype=wp.vec3))
        wp.copy(s.mesh.velocities, wp.array(u.astype(np.float32), dtype=wp.vec3))
        s.mesh.refit()
        return x

    def put(s, sim, t):
        x = s.at(t)
        sim.set_body(s.mesh, x.min(0), x.max(0))


def load_animal(folder, hit=1.0):
    return Animal(folder, hit) if os.path.exists(os.path.join(folder, "animal.npz")) else None
