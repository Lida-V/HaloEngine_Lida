# Copyright (c) 2026 Lida
"""手順を段に分け、段ごとの結果を work/cache/stages に残す。次からは、変わった段より後だけを計算する（ENG-04）。

    c = Chain("人物", base=[入力…], folder=作品のフォルダ)
    c.add("体", lambda s: 体を作る(s["b"]), args=[設計値…])
    s = c.run()          # 段の間は、辞書 s を1つ渡していく

依存する物は人が書き並べない。段を初めて計算するときに、実際に開いたファイル・一覧を見たフォルダ・実行したコードを
記録し、次からその中身が同じかを見る。書き忘れで古い結果を返すことが無い。コードは、動いた関数と、それが使う定数の単位で見る（anatomy.py）。
同じファイルの別の関数や注記を直しても、結果は無効にならない。

- 鍵は「前の段の鍵・段の名前・設計値・依存する物の中身」。更新時刻でなく中身で見るので、書き直しても同じ物なら使う
- 作品のファイルは "@/…" と書くので、作品を写した先でも同じ結果を使える
- 重い所の後（初めは KEEP_S 秒、以後は保存時間に応じて調整）と指定した段・最後を保存する。大きい配列は中身ごとに1つだけ置き、段の間で分け合う
- 読んだ人物は毎回新しい物なので、書き換えてよい。壊れた保存・足りない保存は、無かったことにして計算し直す
- HALO_NO_CACHE=1 で使わない。HALO_CACHE_GB（既定 24。Temp に作った写しは 6）を超えたら、使っていない物から消す"""
import hashlib, json, os, pickle, shutil, sys, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
import numpy as np
from . import anatomy
from .geom import ROOT

DIR = ROOT / "work/cache/stages"
FORM = 1                # 保存の形を変えたら増やす
KEEP_S = 2.5            # 前の保存から、これだけ計算したら保存する
BIG = 1 << 16           # これより大きい配列は、別のファイルに置く
RECORDS = 12            # 同じ段・同じ設計値で、依存の違う記録を残す数
QUIET = {"HALO_DEBUG_SHADER", "HALO_RENDER", "HALO_NO_CACHE", "HALO_DISK_CACHE", "HALO_CACHE_GB", "HALO_TRACE", "HALO_COMPUTE", "HALO_COORD_SESSION"}       # 形に関わらない環境変数
MEMOS = ("halo.deco.metal._pic", "halo.deco.plume._memo", "halo.hair.paint._TONE", "halo.hair.bake._kept", "halo.shade.generated._LOADED",
         "halo.body.topo.cache_clear")      # 段の中で使い回す表。残っていると、開くはずのファイル・動くはずのコードが記録されない（tests/eng_stages.py が書き漏れを見つける）
RELOADED = [0.]         # モジュールを読み直した時刻（see.Board.reload が入れる）
_lock, _sink, _memo = threading.RLock(), None, {}


def enabled():
    from .cache import enabled as on
    return on()


# ---- 依存の記録 ----------------------------------------------------------------
class Sink:
    """units は保存した段から引き継ぐコード（ファイル, 単位）、sources は配布ライブラリのソース。"""
    def __init__(s):
        s.files, s.dirs, s.code, s.units, s.wrote, s.sources = set(), set(), set(), set(), set(), set()


def _audit(event, args):
    q = _sink
    if q is None: return
    if event == "open":
        name, mode, flags = args
        if isinstance(name, int) or name is None: return
        if (isinstance(mode, str) and any(c in mode for c in "wax+")) or (mode is None and flags & (os.O_WRONLY | os.O_RDWR)): q.wrote.add(os.fsdecode(name)); return
        q.files.add(os.fsdecode(name))
    elif event in ("os.scandir", "os.listdir"):
        if args[0] is None or isinstance(args[0], int): return
        by = sys._getframe(1).f_code.co_filename
        if by.startswith("<frozen importlib") or os.path.join("importlib", "metadata") in by: return      # import や版の照会が、部品を探して見た一覧（スクリプトの置き場など）は、結果に関わらない
        q.dirs.add(os.fsdecode(args[0]))
    elif event in ("os.rename", "shutil.copyfile", "shutil.move", "_winapi.CopyFile2"): q.wrote.add(os.fsdecode(args[1])); "opyfile" in event.lower() and q.files.add(os.fsdecode(args[0]))      # 別名で書いてから置き換える・写す
    elif event == "ctypes.dlopen" and args[0]: q.files.add(os.fsdecode(args[0]))
    elif event == "subprocess.Popen": q.files |= {x for x in map(str, args[1] if isinstance(args[1], (list, tuple)) else ()) if x.endswith((".py", ".json")) and os.path.isfile(x)}


_hooked, _tool = False, None


def _ran(code, _):
    q = _sink
    if q is not None and code.co_flags & 1 and code.co_filename != __file__: q.code.add((code.co_filename, code.co_qualname))       # モジュールやクラスの本文（読み込んだだけ）は数えない
    return sys.monitoring.DISABLE       # 同じ関数は、段ごとに1回だけ数える


def _watch():
    """記録の仕組みを1度だけ付ける。記録していない間の負担は、ほぼ無い"""
    global _hooked, _tool
    if not _hooked:
        sys.addaudithook(_audit); _hooked = True
    if _tool is None and hasattr(sys, "monitoring"):
        for n in (4, 3):
            if sys.monitoring.get_tool(n) in (None, "halo-stages"):
                if sys.monitoring.get_tool(n) is None: sys.monitoring.use_tool_id(n, "halo-stages")
                _tool = n; sys.monitoring.register_callback(n, sys.monitoring.events.PY_START, _ran); break


def _forget():
    for name in MEMOS:
        mod, _, what = name.rpartition("."); m = sys.modules.get(mod)
        if m is None: continue
        if what == "cache_clear": [f.cache_clear() for f in vars(m).values() if hasattr(f, "cache_clear")]
        elif isinstance(getattr(m, what, None), dict): getattr(m, what).clear()


class Record:
    """with Record() as r: … の間に触れた物を r.deps(folder) で返す"""
    def __enter__(s):
        global _sink
        _watch(); _forget(); s.q = Sink(); s.was, _sink = _sink, s.q
        if _tool is not None: sys.monitoring.restart_events(); sys.monitoring.set_events(_tool, sys.monitoring.events.PY_START)
        return s

    def __exit__(s, *_):
        global _sink
        _sink = s.was
        if _tool is not None and _sink is None: sys.monitoring.set_events(_tool, 0)
        if s.was is not None:
            s.was.files |= s.q.files; s.was.dirs |= s.q.dirs; s.was.code |= s.q.code
            s.was.units |= s.q.units; s.was.wrote |= s.q.wrote; s.was.sources |= s.q.sources

    def deps(s, now, own=None):
        """→ {触れた物: 中身の印}。コードは {ファイル: {単位: 印}}。own は、halo の外にあってもよいファイル（段の関数そのもの）"""
        out, start = {}, set(s.q.units)
        for path in s.q.sources:
            n = short(path, now.folder)
            if n: out[n] = now(n) or "?ライブラリの中身が不明"
        for f in s.q.files:
            n = short(f, now.folder)
            if n and not n.endswith((".py", ".pyc")) and not n.startswith("work/cache/"): out[n] = None
        for d in s.q.dirs:
            n = short(d, now.folder)
            if n and "__pycache__" not in n and not n.startswith("work/cache/") and not _package(n): out[n + "/"] = None
        # 作業フォルダに置いた配布版も、通常のインストールと同じく _world の版で照合する。
        # 作品・試験からの差し替えは引き続き保存を止める。
        numeric = tuple(os.path.dirname(m.__file__) + os.sep for k in ("numpy", "scipy")
                        if (m := sys.modules.get(k)) and getattr(m, "__file__", None))
        packages = _local_packages()
        for f, q in s.q.code:
            if f.startswith(numeric): continue
            n = short(f, now.folder)
            if n is None: continue
            if not n.startswith("halo/"):
                if n.endswith(".py") and os.path.normcase(os.path.abspath(f)).startswith(packages):
                    # エンジン内の仮想環境や同梱の画像ライブラリは、使ったソースの内容で照合する。
                    out[n] = now(n) or "?ライブラリの中身が不明"
                    continue
                if own is None or os.path.abspath(f) != os.path.abspath(own): out[n] = "?外のコード"       # 試験などが、halo の関数を差し替えている
                continue
            a = now(n); start.add((n, anatomy.unit(q, a) if isinstance(a, dict) else anatomy.ALL))
        out = {n: v or now(n) for n, v in out.items()}
        if _tool is None: start |= {(n, anatomy.ALL) for m in _modules().values() if (n := short(m.__file__, now.folder)) and n.startswith("halo/")}      # 動いた関数を記録できない Python では、読み込んだ物を全部
        s.units = anatomy.reach(start, lambda n: a if isinstance(a := now(n), dict) else None, _exists)
        for n, u in sorted(s.units):
            a = now(n); q = out.setdefault(n, {} if isinstance(a, dict) else a)
            if isinstance(q, dict): q[u] = a[u][0] if u in a else None
        return out


def trace(folder):
    """この処理が終わるまでに触れた物を folder へ書く（halo/regress.py が、試験の処理と、その子の処理に使う）。途中で落ちると .start だけが残る"""
    import atexit
    d = Path(folder); me = d / f"{os.getpid()}_{time.time_ns()}"; r = Record(); r.__enter__(); d.mkdir(parents=True, exist_ok=True); me.with_suffix(".start").write_bytes(b"")
    def end():
        r.__exit__(); q = r.q; me.with_suffix(".json").write_text(json.dumps(dict(files=sorted(q.files), dirs=sorted(q.dirs), wrote=sorted(q.wrote), code=sorted(map(list, q.code)), units=sorted(map(list, q.units))), ensure_ascii=False), "utf8")
    atexit.register(end)


_there = {}


def _local_packages():
    """実行中のPythonのライブラリだけ。work全体や試験の置き場は除外しない。"""
    root = os.path.normcase(os.path.abspath(ROOT)) + os.sep
    paths = [p for p in sys.path if p and os.path.basename(os.path.normpath(p)) in ("site-packages", "dist-packages")]
    paths += [os.path.dirname(m.__file__) for name in ("os", "PIL", "cv2")
              if (m := sys.modules.get(name)) and getattr(m, "__file__", None)]
    return tuple(p for path in paths if (p := os.path.normcase(os.path.abspath(path)) + os.sep).startswith(root) and p != root)


def _inherit(deps, folder):
    """保存した段を使ったので、その段の依存を、外側の記録（試験など）へ足す"""
    for n, v in deps.items():
        if isinstance(v, dict): _sink.units |= {(n, u) for u in v}; continue
        if n.endswith(".py") and not n.startswith("halo/"):
            # 部分計算だけ再利用した場合も、外側へライブラリの依存を渡す。
            _sink.sources.add(str(Path(folder) / n[2:] if n.startswith("@/") else ROOT / n))
            continue
        p = str(Path(folder) / n[2:]) if n.startswith("@/") else n if os.path.isabs(n) else str(ROOT / n); (_sink.dirs if n.endswith("/") else _sink.files).add(p)


def _exists(n):
    if n not in _there: _there[n] = (ROOT / n).is_file()
    return _there[n]


def _package(n): return n.startswith("halo/") or n == "halo"        # import のときに見るフォルダ


def short(path, folder=None):
    """→ "@/…"（作品の中）か、エンジンの中の場所。どちらでもなければ、絶対パス（Python・システムの物は None）"""
    p = str(path)
    if not p or p.startswith("<"): return None
    p = os.path.normcase(os.path.abspath(p)) if os.name == "nt" else os.path.abspath(p); real = os.path.abspath(str(path)).replace("\\", "/")
    for root, head in ((folder, "@"), (ROOT, "")):
        if root is None: continue
        r = os.path.abspath(str(root)); r = os.path.normcase(r) if os.name == "nt" else r
        if p == r: return head or "."
        if p.startswith(r + os.sep): return (head + "/" if head else "") + real[len(r) + 1:]
    if p.startswith(_SYSTEM): return None
    return real


_SYSTEM = tuple({(os.path.normcase(os.path.abspath(x)) if os.name == "nt" else os.path.abspath(x)) for x in (sys.prefix, sys.base_prefix, sys.exec_prefix, *(p for p in sys.path if "site-packages" in p or "dist-packages" in p), "/usr", "/etc", "/proc", "/sys", "/dev", os.environ.get("SystemRoot", "/usr"))})


# ---- 中身の印 ------------------------------------------------------------------
def _file(p):
    """ファイルの中身の印。無ければ None"""
    try: t = os.stat(p)
    except OSError: return None
    k = (str(p), t.st_mtime_ns, t.st_size); v = _memo.get(k)
    if v is None:
        try: v = hashlib.blake2b(Path(p).read_bytes(), digest_size=12).hexdigest()
        except OSError: return None
        if len(_memo) > 20000: _memo.clear()
        _memo[k] = v
    return v


def _modules(): return {n: m for n, m in list(sys.modules.items()) if (n == "halo" or n.startswith("halo.")) and getattr(m, "__file__", None)}


def _started():
    import halo
    return max(halo.STARTED, RELOADED[0])


_looked = [0.]      # 前に、読み込み済みのモジュールを一巡して見た時刻


def _sight(m, name):
    """モジュールの、読み込んだときの中身。初めて見たときに控えるので、後からファイルが書き換わっても分かる。
    見る前に書き換わっていて、どちらを読み込んだか分からない物は None"""
    d = m.__dict__
    if "__halo_text__" not in d:
        try: d["__halo_text__"] = (ROOT / name).read_bytes() if os.stat(ROOT / name).st_mtime <= max(_started(), _looked[0]) else None
        except OSError: d["__halo_text__"] = None
    return d["__halo_text__"]


def _parts(v, text):
    """中身（印 v）を単位に分けた物。中身ごとに置き場へ残す。読めないときは None"""
    k = ("anatomy", v)
    if k not in _memo:
        p = DIR / "code" / f"{anatomy.VERSION}_{v}"
        try: _memo[k] = json.loads(p.read_text("utf8"))
        except (OSError, ValueError):
            from . import anatomy_bank
            try:
                source = text().decode("utf8")
                parts = anatomy_bank.lookup(source)
                if parts is not None:
                    _memo[k] = parts
                    return parts
                _memo[k] = anatomy.read(source)
            except (SyntaxError, OSError, UnicodeDecodeError): return None
            try: _write(p, json.dumps(_memo[k], ensure_ascii=False).encode())
            except OSError: pass
    return _memo[k]


def _anatomy(name):
    """今のファイルを単位に分けた物"""
    v = _file(ROOT / name); return None if v is None else _parts(v, (ROOT / name).read_bytes)


def _code(name, loaded):
    """コードを単位に分けた物。読み込み済みなら、読み込んだときの中身（ファイルだけ後から直しても、動くのは古い方なので）。分からなければ "?…" """
    m = loaded.get(name)
    if m is None: return _anatomy(name)
    if "__halo_code__" not in m.__dict__:
        t = _sight(m, name); m.__dict__["__halo_code__"] = f"?{name}" if t is None else _parts(hashlib.blake2b(t, digest_size=12).hexdigest(), lambda: t)
    return m.__dict__["__halo_code__"]


def _same(now, was):
    """記録した印と、今の中身が同じか"""
    if isinstance(was, dict): return isinstance(now, dict) and all((now[u][0] if u in now else None) == v for u, v in was.items())
    return now == was


class Now:
    """今の中身の印。1回の組み立ての間、同じファイルは1度だけ見る"""
    def __init__(s, folder): s.folder, s.got, s.paths, s.loaded = Path(folder) if folder is not None else None, {}, {}, {}; s.fresh()

    def __call__(s, n):
        if n not in s.got: s.got[n] = s.look(n)
        return s.got[n]

    def look(s, n):
        p = s.folder / n[2:] if n.startswith("@/") else ROOT / n if not os.path.isabs(n) else Path(n)
        if n.endswith("/"):
            try: return hashlib.blake2b("\n".join(sorted(x.name for x in os.scandir(p) if x.name not in ("__pycache__",) and not x.name.endswith((".tmp", ".log")))).encode(), digest_size=12).hexdigest()
            except OSError: return None
        return _code(n, s.loaded) if n.startswith("halo/") and n.endswith(".py") else _file(p)

    def fresh(s):
        """段を1つ計算した後：読み込んだモジュールが増え、作品のファイルは途中で書き換わったかもしれない。コードの印は、読み込んだときの物なので変わらない"""
        s.got = {n: v for n, v in s.got.items() if n.endswith(".py")}
        t = time.time()
        for m in _modules().values():
            if s.loaded.get(s.paths.get(m.__file__)) is not m: n = short(m.__file__); s.paths[m.__file__] = n; s.loaded[n] = m; s.got.pop(n, None); _sight(m, n)
        _looked[0] = t      # ここまでに見なかったモジュールは、この後で読み込んだ物


def plain(x):
    """鍵にする設計値を、決まった形の文字にする"""
    from .cache import json_key
    return json_key(x)


def _key(*parts):
    h = hashlib.blake2b(digest_size=16)
    for p in parts: b = p.encode() if isinstance(p, str) else p; h.update(f"{len(b)}:".encode()); h.update(b)
    return h.hexdigest()


def _world():
    """結果に関わる、コードでない物"""
    import scipy
    from . import geom
    L = [f"{FORM}", ".".join(map(str, sys.version_info[:2])), np.__version__, scipy.__version__, sys.platform]
    lib = getattr(geom.dll(), "_name", None) or getattr(getattr(geom.dll(), "calc", None), "_name", None)
    L.append(str(_file(lib)) if lib else ""); L += [f"{k}={v}" for k, v in sorted(os.environ.items()) if k.startswith("HALO_") and k not in QUIET]
    return L


# ---- 置き場 --------------------------------------------------------------------
@contextmanager
def index_lock(path, timeout=3.):
    """置換する索引とは別の固定ファイルを使う。先頭2桁ごと、最大256個。"""
    lock = path.parent.parent / "locks" / path.name[:2]
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            def take():
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            def take():
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        end = time.monotonic() + timeout
        while True:
            try:
                take()
                break
            except (PermissionError, BlockingIOError) as exc:
                if time.monotonic() >= end:
                    raise TimeoutError("索引の更新待ちが上限に達しました") from exc
                time.sleep(.01)
        yield  # ファイルを閉じると解除。プロセス終了時もOSが解放する。


def _write(p, data, *, index=False):
    p.parent.mkdir(parents=True, exist_ok=True); t = p.with_name(f"{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(t, "wb") as f: f.write(data)
        for attempt in range(21):
            try:
                os.replace(t, p)
                break
            except PermissionError:
                if not index or attempt == 20: raise
                time.sleep(.01)
    except PermissionError:      # 同じ物を、別の処理が読んでいる・書いた
        for _ in range(20):
            try: t.unlink(missing_ok=True); break
            except PermissionError: time.sleep(.02)       # ウイルス対策などが、書いた直後に見ている
        if index or not p.exists(): raise


def _blob(h): return DIR / "blob" / h[:2] / h


def _buffers(items, fn):
    """配列の順を保ち、大きいものから8本までに分ける。配列ごとの Future は作らない。"""
    if len(items) < 2: return [fn(x) for x, _ in items]
    from .compute import workers
    threads = workers(len(items), max(n for _, n in items))
    if threads == 1: return [fn(x) for x, _ in items]
    result = [None] * len(items)
    loads = [0] * threads
    groups = [[] for _ in loads]
    for i in sorted(range(len(items)), key=lambda i: -items[i][1]):
        j = loads.index(min(loads))
        groups[j].append(i)
        loads[j] += items[i][1]
    def batch(group):
        for i in group: result[i] = fn(items[i][0])
    with ThreadPoolExecutor(len(groups)) as pool: list(pool.map(batch, groups))
    return result


def dump(key, state):
    """段の結果を保存する。段の間で同じ配列は、1つだけ置く"""
    big = []
    def out(b):
        r = b.raw()
        if r.nbytes < BIG: return True
        big.append((r, r.nbytes))
    body = pickle.dumps(state, 5, buffer_callback=out)
    seen, lock = set(), threading.Lock()
    def put(r):
        # 大配列だけは CPU の SHA-256 命令を使える実装に任せる。
        # 見出しはファイル名を保持するため、従来の32文字の保存もそのまま読める。
        h = hashlib.sha256(r).hexdigest()
        with lock:
            if h in seen: return [h, r.nbytes]
            seen.add(h)
        p = _blob(h)
        try: stat = p.stat()
        except FileNotFoundError: stat = None
        if stat is None or stat.st_size != r.nbytes:
            _write(p, r)
        elif time.time() - stat.st_mtime > 60:
            # 整理時に直近600秒の配列は残る。短時間に同じ配列を何度も開き直さない。
            os.utime(p)
        return [h, r.nbytes]
    L = _buffers(big, put)
    head = json.dumps(dict(form=FORM, blobs=L, body=hashlib.blake2b(body, digest_size=16).hexdigest())).encode()
    _write(DIR / "state" / key, len(head).to_bytes(8, "little") + head + body); return sum(n for _, n in L) + len(body)


def fetch(key):
    """保存した結果 → 新しい写し。無い・壊れているときは None"""
    p = DIR / "state" / key
    try:
        raw = p.read_bytes(); n = int.from_bytes(raw[:8], "little"); head = json.loads(raw[8:8 + n]); body = memoryview(raw)[8 + n:]
        if head["form"] != FORM or hashlib.blake2b(body, digest_size=16).hexdigest() != head["body"]: return None
        sizes = {}
        for h, size in head["blobs"]:
            if sizes.setdefault(h, size) != size: return None
        def get(h):
            with _blob(h).open("rb", buffering=0) as f:
                if os.fstat(f.fileno()).st_size != sizes[h]: raise OSError(h)
                a = np.empty(sizes[h], np.uint8)
                if f.readinto(a) != len(a): raise OSError(h)
            return a
        data = dict(zip(sizes, _buffers(list(sizes.items()), get)))
        # 同じ配列を指す参照は pickle が復元する。別々の配列で中身だけ同じなら書き込みを分離する。
        used = set()
        L = []
        for h, _ in head["blobs"]:
            L.append(data[h].copy() if h in used else data[h])
            used.add(h)
        r = pickle.loads(body, buffers=L); os.utime(p); return r
    except (OSError, ValueError, KeyError, TypeError, OverflowError, EOFError, pickle.UnpicklingError, AttributeError, ImportError, IndexError): return None


def cap(root=ROOT):
    """置き場の上限（バイト）。Temp に作った写しは一時的なのに写しの数だけ置き場ができるので、小さくする"""
    root, temp = (Path(os.path.realpath(x)) for x in (root, tempfile.gettempdir()))
    return float(os.environ.get("HALO_CACHE_GB") or (6 if root.is_relative_to(temp) else 24)) * 1e9


def sweep(limit=None, spare=600):
    """置き場が上限を超えたら、長く使っていない結果から消す → 消したバイト数。spare 秒より新しい物は、別の処理が使う途中かもしれないので残す"""
    limit = cap() if limit is None else limit; now = time.time()
    def files(folder):
        # Windows の一覧にはサイズと更新時刻も入っている。1件ずつ開き直さない。
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
                    try:
                        if not entry.name.endswith(".tmp") and entry.is_file(follow_symlinks=False):
                            yield entry.name, entry.stat(follow_symlinks=False)
                    except OSError: pass
        except OSError: pass
    blobs = DIR / "blob"
    B = {k: t for sub in blobs.glob("*") for k, t in files(sub)}
    states = list(files(DIR / "state"))
    for f in DIR.rglob("*.tmp") if DIR.is_dir() else ():
        try: now - f.stat().st_mtime > 3600 and _remove(f)
        except OSError: pass
    total = sum(t.st_size for _, t in states) + sum(t.st_size for t in B.values())
    if total <= limit: return 0      # 上限内なら大きな保存の見出しを読む必要がない
    held, size, freed = set(), 0, 0
    unknown = False
    for name, t in sorted(states, key=lambda x: -x[1].st_mtime):
        f = DIR / "state" / name
        try:
            with open(f, "rb") as q:
                n = int.from_bytes(q.read(8), "little")
                if n > t.st_size - 8: raise ValueError("保存が途中で切れています")
                head = json.loads(q.read(n))
            keys = {h for h, _ in head["blobs"]}
        except OSError:
            unknown = True
            continue
        except (ValueError, KeyError, TypeError):
            if now - t.st_mtime > spare and _remove(f, t): freed += t.st_size
            else: unknown = True
            continue
        more = t.st_size + sum(B[h].st_size for h in keys - held if h in B)
        if size + more > limit * .8 and now - t.st_mtime > spare:
            if _remove(f, t):
                freed += t.st_size
                continue
        size += more
        held.update(keys)
    if unknown: return freed      # 読めなかった保存から参照されているかもしれないので、配列は次回に回す
    for h, t in B.items():
        if h not in held and now - t.st_mtime > spare and _remove(_blob(h), t): freed += t.st_size
    return freed


def _remove(p, seen=None):
    try:
        if seen is not None and p.stat().st_mtime_ns != seen.st_mtime_ns: return False
        p.unlink()
        return True
    except OSError: return False


_swept = [0.]


def _tidy():
    if time.time() - _swept[0] > 900: _swept[0] = time.time(); sweep()


# ---- 段の列 --------------------------------------------------------------------
class Chain:
    """name 置き場の中の名前、base 最初の入力（JSON にできる物）、folder 作品のフォルダ"""
    def __init__(s, name, base=(), folder=None):
        s.name, s.base, s.folder, s.steps, s.report = name, base, Path(folder).resolve() if folder is not None else None, [], {}; s.unsure = None

    light = False       # True：最後の段だからといって保存しない（速報のように、すぐ別の値で計算し直す物）

    def add(s, name, fn, args=(), keep=False):
        """fn(状態の辞書) は、辞書の中身を書き換える。args は鍵にする設計値、keep=True は必ず保存する段"""
        s.steps.append((name, fn, plain(args), keep)); return s

    def _index(s, parent, i): return DIR / "index" / _key(parent, s.steps[i][0], s.steps[i][2])

    def _find(s, parent, i, now):
        """→ 今の中身と合う記録の列（新しい順）"""
        try: L = json.loads(s._index(parent, i).read_text("utf8"))
        except (OSError, ValueError): return []
        return [q for q in L if all(_same(now(n), v) for n, v in q["deps"].items())]

    def _note(s, parent, i, key, deps, sec):
        p = s._index(parent, i)
        with index_lock(p):
            try: L = [q for q in json.loads(p.read_text("utf8")) if q["key"] != key]
            except (FileNotFoundError, ValueError): L = []
            record = dict(key=key, step=s.steps[i][0], seconds=round(sec, 2), deps=deps)
            _write(p, json.dumps([record, *L][:RECORDS], ensure_ascii=False).encode(), index=True)

    def walk(s):
        """変わっていない段の鍵の列（計算も読み込みもしない）"""
        now = Now(s.folder); parent = _key(s.name, plain(s.base), *_world())
        s.first = parent; n, ways = len(s.steps), []
        layer = {parent: None}      # 段ごとに、たどり着ける鍵 → (1つ前の鍵, 記録)。同じ段に合う記録がいくつあっても、1つの鍵は1度しか調べない
        for i in range(n):
            here = {}
            for k in layer:
                for q in s._find(k, i, now): here.setdefault(q["key"], (k, q))
            if not here: break
            ways.append(here); layer = here
        L = []
        if ways:
            def path(k):
                r = []
                for here in reversed(ways): k, q = here[k]; r.append(q)
                return r[::-1]
            def far(r): return next((i for i in range(len(r) - 1, -1, -1) if (DIR / "state" / r[i]["key"]).is_file()), -1)
            L = max((path(k) for k in list(ways[-1])[:32]), key=far)      # いちばん先まで続いた中で、保存が後ろの段まで残っている物。同じなら新しい記録
        if _sink is not None: [_inherit(q["deps"], s.folder) for q in L]
        return [q["key"] for q in L]

    def ready(s):
        """最後の段まで、今の中身と合う物が保存されているか"""
        if not enabled() or not s.steps: return False
        k = s.walk(); return len(k) == len(s.steps) and (DIR / "state" / k[-1]).is_file()

    def run(s, state=None, cached=True):
        """→ 最後の段までの状態。s.report に、使った段・計算した段・秒。cached=False は、読みも残しもしない"""
        t0 = time.time(); state = {} if state is None else state; n = len(s.steps); names = [q[0] for q in s.steps]
        if not cached or not enabled() or not n:
            for q in s.steps: q[1](state)
            s.report = dict(used=None, ran=names, seconds=round(time.time() - t0, 2)); return state
        with _lock:
            keys, at = s.walk(), -1
            for i in range(len(keys) - 1, -1, -1):
                if not (DIR / "state" / keys[i]).is_file(): continue
                got = fetch(keys[i])
                if got is not None: state, at = got, i; break
            parent, late, safe, lost = keys[at] if at >= 0 else s.first, 0., True, {}
            # walk で照合済み。保存を読み戻した後に依存を取り直すのは、計算する段がある時だけ。
            if at + 1 < n:
                now = Now(s.folder)
            interval = KEEP_S
            for i in range(at + 1, n):
                name, fn, _, keep = s.steps[i]; t = time.perf_counter()
                with Record() as r: fn(state)
                sec = time.perf_counter() - t; late += sec
                if not safe: continue
                now.fresh(); deps = r.deps(now, getattr(getattr(fn, "__code__", None), "co_filename", None))
                late_code = [n for n, v in deps.items() if isinstance(v, str) and v.startswith("?")]
                if late_code: safe = False; s.unsure = late_code; continue      # 動いたコードの版が分からないので、残さない
                try:
                    key = _key(s._index(parent, i).name, plain(deps)); s._note(parent, i, key, deps, sec)
                    if keep or late >= interval or i == n - 1 and not s.light:
                        if shutil.disk_usage(DIR).free < 8e9: safe = False; continue
                        try:
                            start = time.perf_counter()
                            dump(key, state)
                            # 大きな人物を数秒ごとに丸ごと保存しない。直前の保存の6倍を目安に、最長でも従来の4倍。
                            interval = max(KEEP_S, min(4 * KEEP_S, 6 * (time.perf_counter() - start)))
                            late = 0.
                        except (pickle.PicklingError, AttributeError, TypeError) as e: lost[name] = f"{type(e).__name__}: {e}"      # 関数など、保存できない物が残っている段。計算は続け、後の段で残す
                    parent = key
                except OSError as exc:
                    lost[name] = f"{type(exc).__name__}: {exc}"
                    safe = False      # 置き場に書けなくても、計算は続ける
            if at + 1 < n and safe and not getattr(s, "_inner", False): _tidy()
        s.report = dict(used=names[at] if at >= 0 else None, ran=names[at + 1:], saved=safe, **(dict(unsure=s.unsure) if s.unsure else {}), **(dict(lost=lost) if lost else {}), seconds=round(time.time() - t0, 2)); return state


def recording():
    """部分計算の保存と照合を行うときだけ、照合用の入力を用意する。"""
    return _sink is not None and enabled()


def product(name, fn, args, folder=None):
    """段の中で、前段の一部だけで決まる計算を独立に保存する。

    fn は args と読み込んだファイルだけを使い、引数を変更しない。
    再利用時も Chain.walk が元のコードとファイルの依存を外の記録に渡す。
    """
    if not recording(): return fn(*args)
    q = Chain("部分計算", folder=folder)
    q._inner = True
    q.add(name, lambda s: s.update(value=fn(*args)), args)
    return q.run()["value"]
