# Copyright (c) 2026 Lida
"""入力の正規化JSON・依存段階キー・関連ファイルの更新時刻/サイズに基づく安全な段階キャッシュ。

- 既定でメモリキャッシュ（LRU）が有効。`HALO_NO_CACHE=1` で完全に無効化。
- ディスクキャッシュは任意（`disk=True` または `HALO_DISK_CACHE=1`）。原子書き込みで破損を防ぐ。
- `Material` など部品間で共有されるオブジェクトの副作用を防ぐため、保存時・返却時の両方で
  同一グラフ内の共有関係を保ったまま deepcopy する（`clone()`）。
"""
from collections import OrderedDict
import copy, hashlib, json, os, pickle, sys, time, types
from pathlib import Path
import numpy as np
from .geom import ROOT, Tree

DIR = ROOT / "work/cache/stage"
_TRUTHY = ("1", "true", "yes", "on")


def enabled():
    """キャッシュが有効か（HALO_NO_CACHE=1 等で無効）"""
    return os.environ.get("HALO_NO_CACHE", "").strip().lower() not in _TRUTHY


def disk_enabled():
    """ディスクキャッシュを既定で使うか（HALO_DISK_CACHE=1 等で有効）"""
    return os.environ.get("HALO_DISK_CACHE", "").strip().lower() in _TRUTHY


def _json_default(x):
    if isinstance(x, np.ndarray):
        return {"__ndarray__": x.dtype.str, "shape": list(x.shape), "sha1": hashlib.sha1(np.ascontiguousarray(x).tobytes()).hexdigest()}
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, set):
        return sorted(x, key=str)
    if isinstance(x, tuple):
        return list(x)
    raise TypeError(f"キャッシュキー化できない型です: {type(x).__name__}")


def json_key(obj):
    """オブジェクトを正規化JSON文字列へ変換する（キー順・空白を固定）"""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=_json_default)


def digest(*parts):
    """複数の文字列・バイト列・JSON対象から安定したSHA1キー（24文字）を作る"""
    h = hashlib.sha1()
    for p in parts:
        if isinstance(p, bytes):
            b = p
        elif isinstance(p, str):
            b = p.encode("utf-8")
        else:
            b = json_key(p).encode("utf-8")
        h.update(f"{len(b)}:".encode("ascii"))
        h.update(b)
    return h.hexdigest()[:24]


def file_stamps(paths):
    """ファイル群の {絶対パス文字列: (mtime_ns, size)} を返す。存在しない物は None"""
    out = {}
    seen = set()
    for raw in paths:
        if raw is None:
            continue
        p = Path(raw)
        try:
            key = str(p.resolve())
        except OSError:
            key = str(p)
        if key in seen:
            continue
        seen.add(key)
        try:
            st = p.stat()
            out[key] = (st.st_mtime_ns, st.st_size)
        except OSError:
            out[key] = None
    return out


def stamp_files(paths):
    """ファイル群の (相対または絶対パス, mtime_ns, size) からSHA1ダイジェストを返す"""
    st = file_stamps(paths)
    h = hashlib.sha1()
    for k in sorted(st):
        v = st[k]
        h.update(f"{k}|{v!r}\n".encode("utf-8"))
    return h.hexdigest()[:20]


def changed_files(paths, prev_stamps):
    """前回の file_stamps と比較し、更新・追加・削除されたパス文字列の一覧と最新 stamps を返す"""
    now = file_stamps(paths)
    prev = prev_stamps or {}
    diff = sorted(k for k in set(now) | set(prev) if now.get(k) != prev.get(k))
    return diff, now


_IMMUTABLE_TYPES = frozenset((
    int, float, bool, str, bytes, type(None), complex, range,
    types.ModuleType, types.FunctionType, types.BuiltinFunctionType,
    types.CodeType, type, type(Ellipsis), type(NotImplemented),
    np.bool_, np.int8, np.int16, np.int32, np.int64,
    np.uint8, np.uint16, np.uint32, np.uint64,
    np.float16, np.float32, np.float64,
    np.complex64, np.complex128,
))
_DICT_CLONE_CACHE = {}


def _can_dict_clone(cls):
    """__new__ + __dict__ の高速複製が安全なクラスか判定（カスタム __deepcopy__ / __slots__ / 特殊基底は除外）"""
    res = _DICT_CLONE_CACHE.get(cls)
    if res is not None:
        return res
    if cls.__new__ is not object.__new__:
        ok = False
    else:
        ok = True
        for c in cls.__mro__:
            if c is object:
                break
            d = c.__dict__
            if "__deepcopy__" in d or "__getstate__" in d or "__setstate__" in d or "__slots__" in d:
                ok = False
                break
    if len(_DICT_CLONE_CACHE) > 4096:
        _DICT_CLONE_CACHE.clear()
    _DICT_CLONE_CACHE[cls] = ok
    return ok


def _freeze_immutable_arrays(obj):
    """キャッシュ保存済みオブジェクト内の不変配列（Material画像・Part.keys/W）へ read-only を設定する。
    呼び出し元の元オブジェクトには絶対に適用せず、StageCache.put の保存用クローンまたは
    ディスク復号直後の新規インスタンスにのみ呼ぶこと。"""
    from .geom import Material, Part
    seen = set()
    stack = [obj]
    while stack:
        x = stack.pop()
        oid = id(x)
        if oid in seen:
            continue
        seen.add(oid)
        t = type(x)
        if t in _IMMUTABLE_TYPES or t is np.ndarray:
            continue
        if isinstance(x, Material):
            for attr in ("texture", "normal", "orm"):
                a = getattr(x, attr, None)
                if type(a) is np.ndarray and not a.dtype.hasobject and a.flags.writeable:
                    a.setflags(write=False)
            continue
        if isinstance(x, Part):
            for d in (x.keys, x.W):
                if isinstance(d, dict):
                    for a in d.values():
                        if type(a) is np.ndarray and not a.dtype.hasobject and a.flags.writeable:
                            a.setflags(write=False)
            # Part.mats 内の Material も走査する
            if x.mats:
                stack.extend(x.mats)
            continue
        if t is dict:
            stack.extend(x.values())
        elif t in (list, tuple, set, frozenset):
            stack.extend(x)
        elif hasattr(x, "__dict__"):
            stack.append(x.__dict__)


def _fast_clone(x, memo):
    """単一パス再帰クローン。共有参照・循環参照を memo で保持し、Tree の C++ double-free を防ぐ。
    read-only かつ object dtype でない np.ndarray は Copy-on-Write としてコピーせず共有返却する。"""
    t = type(x)
    if t in _IMMUTABLE_TYPES:
        return x
    oid = id(x)
    hit = memo.get(oid)
    if hit is not None:
        return hit
    if oid in memo:
        return None
    if t is np.ndarray:
        if x.dtype.hasobject:
            y = copy.deepcopy(x, memo)
            memo[oid] = y
            return y
        if not x.flags.writeable:
            # Read-Only CoW: キャッシュ内の不変配列（texture/normal/orm/keys/W）はコピーせず共有
            memo[oid] = x
            return x
        y = x.copy()
        memo[oid] = y
        return y
    if t is dict:
        y = {}
        memo[oid] = y
        imm = _IMMUTABLE_TYPES
        for k, v in x.items():
            kk = k if type(k) in imm else _fast_clone(k, memo)
            vv = v if type(v) in imm else _fast_clone(v, memo)
            y[kk] = vv
        return y
    if t is list:
        y = []
        memo[oid] = y
        imm = _IMMUTABLE_TYPES
        app = y.append
        for v in x:
            app(v if type(v) in imm else _fast_clone(v, memo))
        return y
    if t is tuple:
        if not x:
            return x
        imm = _IMMUTABLE_TYPES
        all_imm = True
        for v in x:
            if type(v) not in imm:
                all_imm = False
                break
        if all_imm:
            return x
        y = tuple(v if type(v) in imm else _fast_clone(v, memo) for v in x)
        memo[oid] = y
        return y
    if t is set:
        y = set()
        memo[oid] = y
        imm = _IMMUTABLE_TYPES
        add = y.add
        for v in x:
            add(v if type(v) in imm else _fast_clone(v, memo))
        return y
    if t is frozenset:
        if not x:
            return x
        imm = _IMMUTABLE_TYPES
        y = frozenset(v if type(v) in imm else _fast_clone(v, memo) for v in x)
        memo[oid] = y
        return y
    if isinstance(x, (types.ModuleType, types.FunctionType)):
        memo[oid] = x
        return x
    if isinstance(x, Tree):
        # 独立した新しい Tree(V, T) を生成し、C++ ハンドルの double-free (0xC0000374) を防ぐ
        y = Tree(x.V.copy(), x.T.copy())
        memo[oid] = y
        return y
    if _can_dict_clone(t) and hasattr(x, "__dict__"):
        xd = x.__dict__
        y = t.__new__(t)
        memo[oid] = y
        yd = y.__dict__
        memo[id(xd)] = yd
        imm = _IMMUTABLE_TYPES
        for k, v in xd.items():
            kk = k if type(k) in imm else _fast_clone(k, memo)
            vv = v if type(v) in imm else _fast_clone(v, memo)
            yd[kk] = vv
        return y
    y = copy.deepcopy(x, memo)
    memo[oid] = y
    return y


def clone(obj):
    """共有参照（同一Base内のMaterial共有など）を保ちつつ、キャッシュ本体から完全に分離したコピーを返す"""
    return _fast_clone(obj, {})


def _is_disk_safe(obj):
    """module / C++ 生ハンドル（Tree）を含まない場合のみディスク pickle を許可する"""
    seen = set()
    stack = [obj]
    while stack:
        x = stack.pop()
        oid = id(x)
        if oid in seen:
            continue
        seen.add(oid)
        if isinstance(x, (types.ModuleType, Tree)):
            return False
        if isinstance(x, dict):
            stack.extend(x.keys())
            stack.extend(x.values())
        elif isinstance(x, (list, tuple, set, frozenset)):
            stack.extend(x)
        elif isinstance(x, (np.ndarray, str, bytes, int, float, bool, type(None))):
            continue
        elif hasattr(x, "__dict__"):
            stack.append(x.__dict__)
    return True


def _disk_path(namespace, key):
    safe_ns = "".join(ch if ch.isalnum() or ch in ("_", "-", ".") else "_" for ch in namespace)
    return DIR / f"{safe_ns}_{key}.pkl"


def _sink():
    """段の依存を記録している最中なら、その入れ物（stages.Sink）"""
    m = sys.modules.get(f"{__package__}.stages")
    return None if m is None else m._sink


_TOUCH = ("files", "dirs", "code", "units", "sources")
_STRICT = "char."       # 何に触れたか分からない値を、記録の最中には使い回さない名前空間（人物の段が、抜けた依存のまま保存されるため）


def _touched(q):
    """値を作るまでに触れた物と、その時のファイルの印"""
    t = {k: frozenset(getattr(q, k)) for k in _TOUCH}
    return t, file_stamps(f for f in t["files"] if not f.endswith((".py", ".pyc")) and "work/cache/" not in f.replace("\\", "/"))


class StageCache:
    """名前空間ごとのLRUメモリキャッシュ＋任意ディスクキャッシュ"""

    def __init__(self, max_mem=24, max_disk=96):
        self.max_mem = max_mem
        self.max_disk = max_disk
        self._mem = {}
        self._from = {}       # (名前空間, 鍵) → 作ったときに触れた物。使い回すときに、段の依存の記録へ足す
        self._hits = {}
        self._misses = {}
        self.last = {}

    def _bucket(self, namespace):
        b = self._mem.get(namespace)
        if b is None:
            b = OrderedDict()
            self._mem[namespace] = b
        return b

    def get(self, namespace, key, *, copy=True, disk=None):
        """一致があれば（既定でdeepcopyした）値を返す。無ければ None"""
        if not enabled():
            return None
        q, strict = _sink(), namespace.startswith(_STRICT)
        b = self._mem.get(namespace)
        if b is not None and key in b and self._recall(namespace, key, q, strict):
            b.move_to_end(key)
            val = b[key]
            self._hits[namespace] = self._hits.get(namespace, 0) + 1
            return clone(val) if copy else val
        use_disk = disk_enabled() if disk is None else bool(disk)
        if use_disk and not (strict and q is not None):
            p = _disk_path(namespace, key)
            try:
                val = pickle.loads(p.read_bytes())
                os.utime(p)
                _freeze_immutable_arrays(val)
                self._store_mem(namespace, key, val)
                self._hits[namespace] = self._hits.get(namespace, 0) + 1
                return clone(val) if copy else val
            except (OSError, EOFError, pickle.UnpicklingError, AttributeError, ModuleNotFoundError):
                pass
        self._misses[namespace] = self._misses.get(namespace, 0) + 1
        return None

    def _recall(self, namespace, key, q, strict):
        """記録の最中なら、値を作ったときに触れた物を記録へ足す → 使い回してよいか"""
        if q is None:
            return True
        got = self._from.get((namespace, key))
        if got is None:
            return not strict
        touched, stamps = got
        if strict and file_stamps(stamps) != stamps:         # 作った後で、読んだファイルが変わった
            return False
        for k, v in touched.items():
            getattr(q, k).update(v)
        return True

    def _store_mem(self, namespace, key, val):
        q = _sink()
        if q is None:
            self._from.pop((namespace, key), None)
        else:
            self._from[namespace, key] = _touched(q)
        b = self._bucket(namespace)
        b[key] = val
        b.move_to_end(key)
        limit = self.max_mem.get(namespace, 24) if isinstance(self.max_mem, dict) else self.max_mem
        while len(b) > limit:
            self._from.pop((namespace, b.popitem(last=False)[0]), None)

    def put(self, namespace, key, value, *, copy=True, disk=None):
        """値をキャッシュへ保存する（既定でdeepcopyを保存し、呼び出し側の後続変更を防ぐ）"""
        if not enabled():
            return value
        if copy:
            stored = clone(value)
            _freeze_immutable_arrays(stored)
        else:
            stored = value
        self._store_mem(namespace, key, stored)
        use_disk = disk_enabled() if disk is None else bool(disk)
        if use_disk and _is_disk_safe(stored):
            tmp = None
            try:
                DIR.mkdir(parents=True, exist_ok=True)
                p = _disk_path(namespace, key)
                tmp = p.with_suffix(f".{os.getpid()}.tmp")
                tmp.write_bytes(pickle.dumps(stored, protocol=5))
                tmp.replace(p)
                old = sorted(DIR.glob("*.pkl"), key=lambda q: q.stat().st_mtime)
                for q in old[:max(0, len(old) - self.max_disk)]:
                    q.unlink(missing_ok=True)
            except (OSError, pickle.PicklingError, TypeError, AttributeError):
                # モジュール参照など pickle 不可のオブジェクトはメモリキャッシュのみで継続する
                if tmp is not None:
                    try:
                        tmp.unlink(missing_ok=True)
                    except OSError:
                        pass
        return value

    def has(self, namespace, key, *, disk=None):
        if not enabled():
            return False
        b = self._mem.get(namespace)
        if b is not None and key in b:
            return True
        use_disk = disk_enabled() if disk is None else bool(disk)
        return use_disk and _disk_path(namespace, key).is_file()

    def clear(self, namespace=None):
        """メモリキャッシュを消去する（namespace指定時はその名前空間のみ）"""
        if namespace is None:
            self._mem.clear()
            self._from.clear()
            self._hits.clear()
            self._misses.clear()
            self.last.clear()
        else:
            self._mem.pop(namespace, None)
            self._from = {k: v for k, v in self._from.items() if k[0] != namespace}
            self._hits.pop(namespace, None)
            self._misses.pop(namespace, None)
            self.last.pop(namespace, None)

    def clear_prefix(self, prefix):
        """指定接頭辞の名前空間のみ消去する"""
        for ns in [k for k in self._mem if k.startswith(prefix)]:
            self.clear(ns)

    def stats(self):
        return {
            "enabled": enabled(),
            "disk_enabled": disk_enabled(),
            "entries": {ns: len(b) for ns, b in self._mem.items()},
            "hits": dict(self._hits),
            "misses": dict(self._misses),
            "last": clone(self.last),
        }


CACHE = StageCache(max_mem={
    "char.base": 12,
    "char.outfit": 12,
    "char.hair": 12,
    "char.decor": 12,
    "char.shade": 12,
    "world.build": 8,
})
