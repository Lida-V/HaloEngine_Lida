"""NS15　立体カーネルの常駐プロセス。起動の約5秒を1回だけにし、編集中は形の計算だけを回す。

計算は制作CLIと同じ kernel.build と mesh.tessellate。窓の側はOCCTを読み込まない。
"""
import json
import multiprocessing as mp
import time

ARRAYS = ("V", "N", "T", "mat", "uv", "weld")


def _needs(rows, name):
    """その部品を作るのに要る操作。設計の順。"""
    found, wait = set(), [name]
    while wait:
        k = wait.pop()
        if k in found:
            continue
        found.add(k)
        # 値の中に出てくる操作IDは全部たどる。操作の種類が増えても、古い形を使い回さない。
        stack = [v for key, v in rows[k].items() if key not in ("id", "op", "color")]
        while stack:
            v = stack.pop()
            if isinstance(v, str) and v in rows:
                wait.append(v)
            elif isinstance(v, dict):
                stack += v.values()
            elif isinstance(v, list):
                stack += [x for x in v if isinstance(x, (str, list, dict))]
    return [k for k in rows if k in found]


def evaluate(doc, target, cache=None):
    """作業プロセス内。CLIの出力と同じ配列を返す。cache があれば、変わった部品だけを作り直す。"""
    from .design import parse
    from .kernel import build
    from .mesh import tessellate
    rows, values, outputs = parse(doc)
    old, new = {} if cache is None else cache, {}
    parts, bounds = {}, {}
    for name, color in outputs.items():
        needs = _needs(rows, name)
        key = json.dumps([target, doc["unit"], color, [rows[k] for k in needs]])
        if key not in old:
            bodies = build({k: rows[k] for k in needs}, values, doc["unit"])
            size = {k: b.stats["bounds_mm"] for k, b in bodies.items()}
            part = None
            if name in bodies:
                p, faces, info = tessellate(bodies[name], name, color, target)
                part = dict({k: getattr(p, k) for k in ARRAYS}, face_ids=faces, info=info, stats=bodies[name].stats)
            old[key] = part, size
        part, size = new[key] = old[key]
        if part:
            parts[name] = part
        bounds.update(size)
    # 出力につながらない操作も、CLIと同じく成り立つかを確かめる。
    loose = [k for k in rows if k not in {n for name in outputs for n in _needs(rows, name)}]
    if loose:
        chain = sorted({n for k in loose for n in _needs(rows, k)}, key=list(rows).index)
        key = json.dumps([doc["unit"], [rows[k] for k in chain]])
        if key not in old:
            old[key] = None, {k: b.stats["bounds_mm"] for k, b in build({k: rows[k] for k in chain}, values,
                                                                        doc["unit"]).items()}
        new[key] = old[key]
        bounds.update(old[key][1])
    if cache is not None:
        cache.clear()
        cache.update(new)
    return dict(parts=parts, bounds=bounds)


def serve(pipe):
    try:
        from . import kernel, mesh  # noqa: F401  起動時に一度だけ読む
    except Exception as exc:
        pipe.send(dict(ready=False, error=str(exc)))
        return
    pipe.send(dict(ready=True))
    caches = {}
    while True:
        try:
            n, doc, target = pipe.recv()
        except (EOFError, OSError):
            return
        start = time.perf_counter()
        try:
            reply = dict(ok=True, **evaluate(doc, target, caches.setdefault(target, {})))
        except Exception as exc:
            reply = dict(ok=False, error=str(exc))
        reply.update(n=n, target=target, seconds=time.perf_counter()-start)
        pipe.send(reply)


class Live:
    """いちばん新しい設計だけを計算する。途中の設計は送らずに捨てる。"""
    def __init__(self, timeout=60.):
        self.timeout = timeout
        self.n = 0
        self.wait = None
        self.restarts = 0
        self._start()

    def _start(self):
        ctx = mp.get_context("spawn")
        self.pipe, child = ctx.Pipe()
        self.process = ctx.Process(target=serve, args=(child,), daemon=True)
        self.process.start()
        child.close()
        self.ready, self.busy = False, None

    def submit(self, doc, target="game"):
        self.n += 1
        self.wait = (self.n, doc, target)
        self._send()
        return self.n

    def _send(self):
        if self.ready and self.busy is None and self.wait is not None:
            try:
                self.pipe.send(self.wait)
            except OSError:
                return                      # 落ちている。poll が立ち上げ直し、この設計を送り直す
            self.busy = (self.wait[0], time.monotonic())
            self.wait = None

    def _failed(self, message):
        """計算中だった設計だけを捨てて立ち上げ直す。まだ送っていない設計は、準備ができたら送る。"""
        n = self.busy[0] if self.busy else None
        self.process.terminate()
        self.process.join(5)
        self.pipe.close()
        self.restarts += 1
        self._start()
        return dict(ok=False, n=n, error=message) if n else None

    def poll(self):
        """届いた結果を1つ返す。無ければ None。"""
        try:
            if self.pipe.poll():
                reply = self.pipe.recv()
                if "ready" in reply:
                    if not reply["ready"]:
                        raise RuntimeError(reply["error"])
                    self.ready = True
                    self._send()
                    return None
                self.busy = None
                self._send()
                return reply
        except (EOFError, OSError):
            if not self.ready:
                raise RuntimeError("立体カーネルを起動できません") from None
            return self._failed("立体カーネルが異常終了しました。直前の形を残しています")
        if self.busy and time.monotonic()-self.busy[1] > self.timeout:
            return self._failed(f"{self.timeout:g}秒以内に終わりませんでした。直前の形を残しています")
        return None

    def solve(self, doc, target="game", timeout=90.):
        """窓を使わない呼び出し。結果が届くまで待つ。"""
        n = self.submit(doc, target)
        end = time.monotonic()+timeout
        while time.monotonic() < end:
            reply = self.poll()
            if reply and reply["n"] == n:
                return reply
            time.sleep(.004)
        raise TimeoutError("立体の計算が終わりません")

    def close(self):
        self.pipe.close()
        self.process.join(.5)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(5)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
