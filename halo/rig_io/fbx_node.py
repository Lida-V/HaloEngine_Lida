# Copyright (c) 2026 Lida
"""FBX（バイナリ 7.x）の節の読み書き。標準ライブラリと numpy だけ。FBX SDK は使わない。

節は Node(名前, 値の列, 子の列)。値の型は、Python の型で決まる（足りないときは T(型, 値) で書く）：
  bool→C  int→I か L  float→D  str→S  bytes→R  numpy の int32→i int64→l float32→f float64→d bool→b の配列"""
import struct
import zlib
import numpy as np

MAGIC = b"Kaydara FBX Binary  \x00\x1a\x00"
ARRAYS = {"i": np.dtype("<i4"), "l": np.dtype("<i8"), "f": np.dtype("<f4"), "d": np.dtype("<f8"), "b": np.dtype("u1"), "c": np.dtype("u1")}
CODES = {np.dtype("int32"): "i", np.dtype("int64"): "l", np.dtype("float32"): "f", np.dtype("float64"): "d", np.dtype("bool"): "b"}
SCALARS = {"Y": "<h", "C": "<B", "I": "<i", "F": "<f", "D": "<d", "L": "<q"}
# 終わりの印。どの書き出し器の FBX も同じ並びを持つ（tests/rig_io_check.py の「実物」で、手元のファイルと比べる）
FOOT = bytes.fromhex("fabcab09d0c8d466b176fb831cf7267e")
FOOT_ID = bytes.fromhex("f85a8c6adef5d97eece90ce3758f290b")
FILE_ID = bytes.fromhex("28b32aebb624ccc2bfc8b02aa92bfcf1")
CREATED = "1970-01-01 10:00:00:000"


class T:
    """型を指定した値"""
    def __init__(s, code, value): s.code, s.value = code, value


class Node:
    def __init__(s, name, *props, kids=()): s.name, s.props, s.kids = name, list(props), list(kids)
    def add(s, name, *props, kids=()): k = Node(name, *props, kids=kids); s.kids.append(k); return k
    def get(s, name): return next((k for k in s.kids if k.name == name), None)
    def all(s, name): return [k for k in s.kids if k.name == name]
    def value(s, name, default=None): k = s.get(name); return k.props[0] if k is not None and k.props else default
    def __repr__(s): return f"<{s.name} {[x if not isinstance(x, np.ndarray) else f'{x.dtype}[{len(x)}]' for x in s.props]} 子{len(s.kids)}>"


def _prop(v):
    if isinstance(v, T):
        if v.code in SCALARS: return v.code.encode() + struct.pack(SCALARS[v.code], v.value)
        v = np.asarray(v.value, ARRAYS[v.code])
    if isinstance(v, (bool, np.bool_)): return b"C" + struct.pack("<B", bool(v))
    if isinstance(v, (int, np.integer)): return b"I" + struct.pack("<i", v) if -2 ** 31 <= v < 2 ** 31 else b"L" + struct.pack("<q", v)
    if isinstance(v, (float, np.floating)): return b"D" + struct.pack("<d", v)
    if isinstance(v, str): b = v.encode("utf8"); return b"S" + struct.pack("<I", len(b)) + b
    if isinstance(v, bytes): return b"R" + struct.pack("<I", len(v)) + v
    if isinstance(v, np.ndarray):
        if v.dtype not in CODES: raise ValueError(f"FBX に書けない配列の型 {v.dtype}")
        code = CODES[v.dtype]; b = np.ascontiguousarray(v).ravel().astype(ARRAYS[code]).tobytes(); enc = 1 if len(b) > 128 else 0; z = zlib.compress(b, 1) if enc else b
        return code.encode() + struct.pack("<III", v.size, enc, len(z)) + z
    raise ValueError(f"FBX に書けない値 {type(v).__name__}")


def _write(node, at, wide, last):
    """節をバイト列にする。at: ファイルの頭からの位置"""
    h = "<QQQB" if wide else "<IIIB"; null = b"\0" * struct.calcsize(h); name = node.name.encode("ascii"); props = b"".join(map(_prop, node.props)); body = [props]; o = at + struct.calcsize(h) + len(name) + len(props)
    for i, k in enumerate(node.kids): b = _write(k, o, wide, i == len(node.kids) - 1); body.append(b); o += len(b)
    if node.kids or not node.props: body.append(null); o += len(null)      # 子を持つ節と、値の無い節は、空の節で閉じる
    return struct.pack(h, o, len(node.props), len(props), len(name)) + name + b"".join(body)


def save(path, tops, version=7400):
    wide = version >= 7500; out = [MAGIC, struct.pack("<I", version)]; at = 27
    for i, n in enumerate(tops): b = _write(n, at, wide, i == len(tops) - 1); out.append(b); at += len(b)
    null = b"\0" * (25 if wide else 13); out.append(null); at += len(null); out.append(FOOT); at += 16; pad = -at % 16 or 16; out += [b"\0" * pad, b"\0" * 4, struct.pack("<I", version), b"\0" * 120, FOOT_ID]
    data = b"".join(out)
    if not wide and len(data) >= 2 ** 31: raise ValueError("2GB を超えるので version=7500 で書いてください")
    with open(path, "wb") as f: f.write(data)
    return len(data)


def load(path):
    """→ (版, 根の節)。根の節の子が、最上段の節"""
    with open(path, "rb") as f: d = f.read()
    if d[:23] != MAGIC: raise ValueError(f"{path}: FBX のバイナリではありません")
    v = struct.unpack_from("<I", d, 23)[0]; wide = v >= 7500; h = "<QQQB" if wide else "<IIIB"; hs = struct.calcsize(h); root = Node("")
    def prop(o):
        c = chr(d[o]); o += 1
        if c in SCALARS: x = struct.unpack_from(SCALARS[c], d, o)[0]; return (bool(x & 1) if c == "C" else x), o + struct.calcsize(SCALARS[c])
        if c in "SR": n = struct.unpack_from("<I", d, o)[0]; b = d[o + 4:o + 4 + n]; return (b.decode("utf8", "replace") if c == "S" else b), o + 4 + n
        if c in ARRAYS:
            n, enc, size = struct.unpack_from("<III", d, o); b = d[o + 12:o + 12 + size]
            if enc == 1: b = zlib.decompress(b)
            elif enc: raise ValueError(f"{path}: 未対応の配列の詰め方 {enc}")
            if len(b) != n * ARRAYS[c].itemsize: raise ValueError(f"{path}: 配列の長さが合いません")
            return np.frombuffer(b, ARRAYS[c]).copy(), o + 12 + size
        raise ValueError(f"{path}: 未知の値の型 {c!r}（位置 {o - 1}）")
    def node(o, stop):
        end, n, size, ln = struct.unpack_from(h, d, o)
        if end == 0: return None, o + hs
        if not o + hs <= end <= stop: raise ValueError(f"{path}: 節の終わりの位置が不正です（位置 {o}）")
        k = Node(d[o + hs:o + hs + ln].decode("ascii")); p = o + hs + ln; q = p + size
        for _ in range(n): x, p = prop(p); k.props.append(x)
        if p != q: raise ValueError(f"{path}: {k.name} の値の長さが合いません")
        while p < end:
            c, p = node(p, end)
            if c is None: break
            k.kids.append(c)
        if p != end: raise ValueError(f"{path}: {k.name} の終わりが合いません")
        return k, p
    o = 27
    while o + hs <= len(d):
        k, o = node(o, len(d))
        if k is None: break
        root.kids.append(k)
    root.tail = d[o:]; return v, root


def name_of(p):
    """物の名前の欄（名前 \\0 \\1 種類）→ (名前, 種類)"""
    a, _, b = p.partition("\x00\x01"); return a, b


def props70(node):
    """Properties70 → {名前: 値の列}"""
    q = node.get("Properties70"); return {} if q is None else {p.props[0]: p.props[4:] for p in q.kids if p.name == "P"}
