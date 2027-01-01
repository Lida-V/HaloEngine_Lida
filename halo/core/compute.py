# Copyright (c) 2026 Lida
"""端末ごとの数値計算。CPU は常に利用でき、任意の GPU は転送を含めて比較する。"""
import atexit
import ctypes
import hashlib
import json
import os
import platform
from pathlib import Path
import sys
import threading
import time
from collections import Counter
from contextlib import contextmanager
import numpy as np

MiB = 1 << 20
CACHE = Path(__file__).resolve().parents[2] / "work/cache/compute"
_lock = threading.Lock()
_driver_init = threading.Lock()
_ready = threading.Event()
_started = False
_devices = []
_results = {}
_counts = Counter()
_errors = []
_fingerprint = ""


def ram():
    """今使える物理メモリの概算。取得できなければ None。"""
    try:
        if sys.platform == "win32":
            # MEMORYSTATUSEX の先頭は DWORD x 2。残りは DWORDLONG x 7。
            buf = (ctypes.c_uint64 * 8)(64)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(buf)):
                return int(buf[2])
        elif sys.platform.startswith("linux"):
            line = next(x for x in Path("/proc/meminfo").read_text().splitlines()
                        if x.startswith("MemAvailable:"))
            free = int(line.split()[1]) * 1024
            limit = Path("/sys/fs/cgroup/memory.max")
            if limit.is_file():
                maximum = limit.read_text().strip()
                if maximum.isdecimal():
                    used = int(limit.with_name("memory.current").read_text())
                    free = min(free, max(0, int(maximum) - used))
            return free
        elif sys.platform == "darwin":
            libc = ctypes.CDLL(None)
            host = libc.mach_host_self()
            stats = (ctypes.c_uint32 * 32)()
            count = ctypes.c_uint32(len(stats))
            try:
                if not libc.host_statistics(host, 2, stats, ctypes.byref(count)):
                    return (stats[0] + stats[2]) * os.sysconf("SC_PAGE_SIZE")
            finally:
                task = ctypes.c_uint32.in_dll(libc, "mach_task_self_")
                libc.mach_port_deallocate(task, host)
    except (OSError, ValueError, IndexError, AttributeError, StopIteration):
        pass
    return None


def budget():
    # 同時に動くほかの工程に余裕を残す。常駐データはこの予算に含めない。
    free = ram()
    return 32 * MiB if free is None else min(free // 5, max(0, free - 256 * MiB))


def workers(count, largest):
    cores = getattr(os, "process_cpu_count", os.cpu_count)() or 1
    return max(1, min(8, cores, count, budget() // max(largest, 8 * MiB)))


def _fits(device, size, largest, available):
    # 共有型では CPU の作業領域と GPU の割り当てを同じ空き RAM からまかなう。
    if largest > device.single or available < size * (2 if device.shared else 1):
        return False
    free = device.free()
    limit = min(128 * MiB, device.total // 16) if free is None else free // 4
    return size <= limit


@contextmanager
def d3d_startup():
    """Windows の OpenCL 列挙と描画器の初期化が重なるのを避ける。"""
    # 機器検出自体が応答しない場合は従来どおり描画を試す。計算の完了は待たない。
    acquired = _driver_init.acquire(timeout=0.25)
    try:
        yield
    finally:
        if acquired:
            _driver_init.release()


def _discover():
    global _fingerprint
    try:
        from . import opencl
        import scipy
        if sys.platform == "win32":
            # devices は遅延列挙。ドライバの呼び出しまでを保護し、重い prepare は外で行う。
            with _driver_init:
                devices = tuple(opencl.devices())
        else:
            devices = opencl.devices()
        for device in devices:
            if budget() < 64 * MiB: break
            try:
                device.prepare()
            except (RuntimeError, OSError, MemoryError) as exc:
                _errors.append(str(exc))
                continue
            _devices.append(device)
        # 端末名やパスは保存しない。別のドライバ・計算環境では比較し直す。
        info = (sys.platform, platform.machine(), os.cpu_count(), np.__version__, scipy.__version__,
                [(d.name, d.driver, d.total, d.shared) for d in _devices])
        _fingerprint = hashlib.sha256(opencl.SOURCE + repr(info).encode()).hexdigest()[:20]
    except (ImportError, OSError, RuntimeError, AttributeError, MemoryError) as exc:
        _errors.append(str(exc))
    finally:
        _ready.set()


def start(wait=False):
    """検出・コンパイルを制作の待ち時間に加えない。準備中は CPU で続行。"""
    global _started
    if os.environ.get("HALO_COMPUTE", "auto").lower() == "cpu": return False
    if not _started:
        with _lock:
            if not _started:
                if budget() < 64 * MiB: return False
                try:
                    threading.Thread(target=_discover, name="halo-compute", daemon=True).start()
                except RuntimeError as exc:
                    _errors.append(str(exc))
                    return False
                _started = True
    if wait: _ready.wait()
    return _ready.is_set() and bool(_devices)


@atexit.register
def _close():
    if _ready.is_set():
        for device in _devices: device.close()


def _read(key):
    try:
        p = CACHE / (key + ".json")
        if time.time() - p.stat().st_mtime > 30 * 86400: return None
        entry = json.loads(p.read_text("utf8"))
        if isinstance(entry, dict) and type(entry.get("choice")) is int and -1 <= entry["choice"] < len(_devices):
            return entry
    except (ValueError, OSError):
        pass


def _save(key, entry):
    tmp = CACHE / f"{key}.{os.getpid()}.tmp"
    try:
        CACHE.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(entry), "utf8")
        tmp.replace(CACHE / (key + ".json"))
    except OSError:
        try: tmp.unlink(missing_ok=True)
        except OSError: pass


_samples = {}


def _dispatch(operation, sizes, size, largest, cpu, gpu):
    if not start() or not _lock.acquire(False): return cpu()
    try:
        key = _fingerprint + "-" + operation + "-" + "-".join(str(int(k).bit_length()) for k in sizes)
        entry = _results.get(key) or _read(key)
        if entry is not None:
            _results[key] = entry
            i = entry["choice"]
            if i >= 0 and _fits(_devices[i], size, largest, budget()):
                try:
                    value = gpu(i)
                    _counts["gpu"] += 1
                    return value
                except (MemoryError, RuntimeError, OSError) as exc:
                    _errors.append(str(exc))
                    entry["choice"] = -1
            return cpu()

        # 1回の呼び出しにつき実入力を1回ずつ測定。計測目的でCPU計算を繰り返さない。
        capacity = budget()
        if capacity < 3 * size: return cpu()
        candidates = [i for i, d in enumerate(_devices) if _fits(d, size, largest, capacity)]
        if not candidates: return cpu()
        t = time.perf_counter()
        ref = cpu()
        cpu_ms = (time.perf_counter() - t) * 1000
        times = _samples.setdefault(key, [])
        trial = {}
        for i in candidates:
            try:
                t = time.perf_counter()
                value = gpu(i)
                trial[i] = (time.perf_counter() - t) * 1000
                if not np.array_equal(value, ref):
                    raise RuntimeError(f"GPU {i}: CPU result mismatch")
                del value
            except (RuntimeError, MemoryError, OSError) as exc:
                _errors.append(str(exc))
                trial.pop(i, None)
        times.append((cpu_ms, trial))
        if len(times) == 3:
            ms = float(np.median([t for t, _ in times]))
            speeds = {i: float(np.median([v[i] for _, v in times]))
                      for i in candidates if all(i in v for _, v in times)}
            best = min(speeds, key=speeds.get) if speeds else -1
            choice = best if best >= 0 and speeds[best] < ms * .9 else -1
            entry = dict(choice=choice, cpu_ms=ms, gpu_ms=speeds)
            _results[key] = entry
            del _samples[key]
            if len(speeds) == len(_devices): _save(key, entry)
        return ref
    finally:
        _lock.release()


# GPUへ送る面順は直近の1組だけを保持する。配列自体の書換えにも対応。
_adjacency = None


def _ordered(T, g, count):
    global _adjacency
    index = g[T.T].ravel()
    if _adjacency is not None:
        old, ptr, faces = _adjacency
        if len(ptr) == count + 1 and np.array_equal(old, index):
            return ptr, faces
        _adjacency = None
    ptr = np.empty(count + 1, np.int32)
    ptr[0] = 0
    np.cumsum(np.bincount(index, minlength=count), out=ptr[1:])
    faces = (np.argsort(index, kind="stable") % len(T)).astype(np.int32)
    if index.nbytes + ptr.nbytes + faces.nbytes <= min(32 * MiB, budget() // 8):
        _adjacency = index, ptr, faces
    return ptr, faces


def areas(V, T, g, count):
    """同じ頂点を共有する三角形の外積の和。メモリ不足時にも加算順を保つ。"""
    limit = budget() if len(T) > 8192 else 2 * MiB
    def cpu():
        _counts["cpu"] += 1
        def cross(t):
            p = V[t[:, 0]]
            return np.cross(V[t[:, 1]] - p, V[t[:, 2]] - p)
        if len(T) * 192 + count * 48 > limit:
            out = np.zeros((count, 3))
            block = max(1024, limit // 192)
            # 加算は列順のまま。出力と最低1ブロックを除いても余裕があれば、
            # 1列目で求めた外積を残し、2・3列目では同じ面を計算し直さない。
            normals = None
            remaining = limit - out.nbytes - len(T) * 3 * V.itemsize
            if V.dtype in (np.float32, np.float64) and remaining >= 1024 * 192:
                try:
                    normals = np.empty((len(T), 3), dtype=V.dtype)
                except MemoryError:
                    pass
                else:
                    block = remaining // 192
            for col in range(3):
                for i in range(0, len(T), block):
                    t = T[i:i+block]
                    if normals is None:
                        np.add.at(out, g[t[:, col]], cross(t))
                        continue
                    n = normals[i:i+block]
                    if col == 0:
                        n[:] = cross(t)
                    np.add.at(out, g[t[:, col]], n)
            return out
        n = cross(T)
        idx = g[T.T].ravel()
        out = np.empty((count, 3))
        for i in range(3): out[:, i] = np.bincount(idx, np.tile(n[:, i], 3), count)
        return out

    if (len(T) < 32768 or V.dtype != np.float64 or len(T) >= 2**29 or len(V) >= 2**31
            or T.dtype.kind not in "iu" or g.dtype.kind not in "iu" or count >= 2**31
            or g.min() < 0 or T.min() < 0 or T.max() >= len(V)):
        return cpu()
    def gpu(i):
        return _devices[i].normals(V, T, *_ordered(T, g, count))
    return _dispatch("areas", (len(T), len(V), count), len(T)*112 + count*32 + V.nbytes,
                     max(len(T)*12, count*24, V.nbytes), cpu, gpu)


def _cpu(M, X, rows, deg, steps, rounds, blend):
    out = X.copy()
    prefix = np.array_equal(rows, np.arange(len(rows)))
    take = slice(len(rows)) if prefix else rows
    for i in range(rounds):
        y = M @ out
        if blend:
            out[take] = .5 * out[take] + .5 * y
        else:
            if deg is not None: y /= deg
            out[take] += steps[i % 2] * (y - out[take])
    return out


def relax(M, X, steps, rounds, *, rows=None, deg=None, blend=False):
    """CSR 行ごとに 3 成分を更新する。rows は重複しない移動点、残りの点は固定。"""
    count = M.shape[0]
    if rows is None: rows = np.arange(count, dtype=np.int32)
    def cpu():
        _counts["cpu"] += 1
        return _cpu(M, X, rows, deg, steps, rounds, blend)
    if (rounds < 4 or count * rounds < 131072 or M.nnz == 0 or X.dtype != np.float64
            or M.dtype != np.float64 or M.format != "csr" or X.shape != (M.shape[1], 3)
            or max(M.shape + (M.nnz,)) >= 2**31 or not start()):
        return cpu()
    if (rows.shape != (count,) or rows.dtype.kind not in "iu" or min(rows.min(), M.indices.min()) < 0
            or max(rows.max(), M.indices.max()) >= len(X) or len(steps) != 2
            or any(v.shape != (count, 1) for v in steps)
            or (deg is not None and deg.shape != (count, 1))):
        return cpu()
    def gpu(i):
        divisor = np.ones(count) if deg is None else deg
        return _devices[i].run(M, X, rows, divisor, steps, rounds, blend)
    total = 2 * X.nbytes + 12 * M.nnz + 32 * count + 4
    largest = max(X.nbytes, M.nnz * 8, count * 8)
    return _dispatch("blend" if blend else "smooth", (count, len(X), M.nnz, rounds, int(deg is not None)),
                     total, largest, cpu, gpu)


def report():
    return dict(available_ram=ram(), scratch_budget=budget(), ready=_ready.is_set(),
                devices=[dict(name=d.name, shared=d.shared, total=d.total, free=d.free()) for d in _devices],
                calls=dict(_counts), comparisons=dict(_results), errors=_errors[-10:])


def diagnose():
    """CPUと各候補で計算し、この環境で保存した選択を返す。"""
    from scipy.sparse import eye
    start(wait=True)
    points = np.arange(96, dtype=float).reshape(-1, 3)
    matrix = eye(len(points), format="csr")
    steps = (np.ones((len(points), 1)),) * 2
    if not np.array_equal(relax(matrix, points, steps, 4), points):
        raise RuntimeError("CPUで頂点が一致しません")
    state = report()
    for device, row in zip(_devices, state["devices"]):
        try:
            result = device.run(matrix, points, np.arange(len(points)), np.ones(len(points)),
                                steps, 4, False)
            row["checked"] = bool(np.array_equal(result, points))
        except (RuntimeError, MemoryError, OSError) as exc:
            row.update(checked=False, error=str(exc))
    if state["devices"]:
        for path in CACHE.glob(_fingerprint + "-*.json"):
            entry = _read(path.stem)
            if entry is not None:
                state["comparisons"][path.stem.split("-", 1)[1]] = entry
    return state


if __name__ == "__main__":
    print(json.dumps(diagnose(), ensure_ascii=False, indent=2))
