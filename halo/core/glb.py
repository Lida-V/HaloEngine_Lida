# Copyright (c) 2026 Lida
"""GLB の読み書き（標準ライブラリと numpy だけ）。"""
import io, json, struct
import numpy as np
CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_CT_REV = {v: k for k, v in CT.items()}
NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


_SPARSE_INDEX_TYPES = {5121, 5123, 5125}


def _nonneg_int(v, ctx):
    if not isinstance(v, int) or isinstance(v, bool) or v < 0:
        raise ValueError(f"{ctx}: 非負の整数が必要です（実際: {v!r}）")
    return v


def _pos_int(v, ctx):
    if not isinstance(v, int) or isinstance(v, bool) or v <= 0:
        raise ValueError(f"{ctx}: 正の整数が必要です（実際: {v!r}）")
    return v


class Glb:
    def __init__(s, path):
        with open(path, "rb") as f: d = f.read()
        if len(d) < 12: raise ValueError(f"{path}: GLB ヘッダが 12 バイト未満です（実長 {len(d)}）")
        m, v, n = struct.unpack_from("<4sII", d)
        if m != b"glTF" or v != 2: raise ValueError(f"{path}: GLB 2.0 ではありません")
        if n < 12 or n > len(d): raise ValueError(f"{path}: GLB 宣言長 {n} が不正です（実長 {len(d)}）")
        o = 12; s.j = None; s.bin = b""
        while o < n:
            if o + 8 > n: raise ValueError(f"{path}: GLB チャンクヘッダが途中で切れています")
            l, t = struct.unpack_from("<II", d, o)
            if o + 8 + l > n: raise ValueError(f"{path}: GLB チャンク本体が途中で切れています（offset={o}, length={l}, total={n}）")
            c = d[o + 8:o + 8 + l]; o += 8 + l
            if t == 0x4E4F534A:
                try: parsed = json.loads(c)
                except (ValueError, UnicodeDecodeError) as e: raise ValueError(f"{path}: JSON チャンクの解析に失敗しました: {e}") from e
                if not isinstance(parsed, dict): raise ValueError(f"{path}: JSON ルートがオブジェクトではありません")
                s.j = parsed
            elif t == 0x004E4942: s.bin = c
        if s.j is None: raise ValueError(f"{path}: GLB に JSON チャンクがありません")
        buffers = s.j.get("buffers")
        if isinstance(buffers, list) and buffers and isinstance(buffers[0], dict) and "byteLength" in buffers[0]:
            bl = _nonneg_int(buffers[0]["byteLength"], f"{path}: buffers[0].byteLength")
            if bl > len(s.bin): raise ValueError(f"{path}: buffers[0].byteLength ({bl}) が BIN 長 ({len(s.bin)}) を超えています")
            # 4バイトパディングを許容しつつ宣言長を上限に保持する
            s._bin_limit = bl
        else:
            s._bin_limit = len(s.bin)
        ext_req = s.j.get("extensionsRequired", [])
        need = (set(ext_req) if isinstance(ext_req, list) else set()) & {"EXT_meshopt_compression", "KHR_draco_mesh_compression", "KHR_mesh_quantization"}
        if need: raise ValueError(f"{path}: 圧縮された GLB（{', '.join(sorted(need))}）は読めません。圧縮なしで書き出してください")

    def view(s, i):
        ctx = f"bufferView[{i}]"
        bvs = s.j.get("bufferViews")
        if not isinstance(bvs, list): raise ValueError(f"{ctx}: bufferViews 配列がありません")
        _nonneg_int(i, ctx)
        if i >= len(bvs): raise ValueError(f"{ctx}: 範囲外です（件数 {len(bvs)}）")
        b = bvs[i]
        if not isinstance(b, dict): raise ValueError(f"{ctx}: オブジェクトではありません")
        buf_idx = _nonneg_int(b.get("buffer", 0), f"{ctx}.buffer")
        if buf_idx != 0: raise ValueError(f"{ctx}.buffer: buffer 0 以外は未対応です（実際: {buf_idx}）")
        o = _nonneg_int(b.get("byteOffset", 0), f"{ctx}.byteOffset")
        if "byteLength" not in b: raise ValueError(f"{ctx}.byteLength: 必須項目がありません")
        bl = _nonneg_int(b["byteLength"], f"{ctx}.byteLength")
        bin_limit = min(getattr(s, "_bin_limit", len(s.bin)), len(s.bin))
        if o + bl > bin_limit: raise ValueError(f"{ctx}: 範囲 [{o}, {o + bl}) が BIN 上限 {bin_limit} を超えています")
        st = b.get("byteStride")
        if st is not None: _pos_int(st, f"{ctx}.byteStride")
        return s.bin[o:o + bl], st

    def acc(s, i):
        ctx = f"accessor[{i}]"
        try:
            accs = s.j.get("accessors")
            if not isinstance(accs, list): raise ValueError("accessors 配列がありません")
            _nonneg_int(i, "添字")
            if i >= len(accs): raise ValueError(f"範囲外です（件数 {len(accs)}）")
            a = accs[i]
            if not isinstance(a, dict): raise ValueError("オブジェクトではありません")
            ct = a.get("componentType")
            if not isinstance(ct, int) or isinstance(ct, bool) or ct not in CT:
                raise ValueError(f"未対応の componentType: {ct!r}")
            tp = a.get("type")
            if not isinstance(tp, str) or tp not in NC:
                raise ValueError(f"未対応の type: {tp!r}")
            if "count" not in a: raise ValueError("count がありません")
            n = _nonneg_int(a["count"], "count")
            norm = a.get("normalized", False)
            if not isinstance(norm, bool): raise ValueError(f"normalized は真偽値が必要です（実際: {norm!r}）")
            if norm and ct == 5126: raise ValueError("float32 に normalized=True は指定できません")
            t, k = CT[ct], NC[tp]
            w = np.dtype(t).itemsize * k

            has_bv = "bufferView" in a
            d = st = None
            o = 0
            if has_bv:
                d, st = s.view(a["bufferView"])
                o = _nonneg_int(a.get("byteOffset", 0), "byteOffset")
                if st is not None and st < w:
                    raise ValueError(f"byteStride ({st}) が要素サイズ ({w}) 未満です")
                if n == 0:
                    if o > len(d): raise ValueError(f"byteOffset ({o}) が bufferView 長 ({len(d)}) を超えています")
                elif not st or st == w:
                    if o + n * w > len(d): raise ValueError(f"密データの範囲 [{o}, {o + n * w}) が bufferView 長 ({len(d)}) を超えています")
                else:
                    if o + (n - 1) * st + w > len(d): raise ValueError(f"ストライドデータの末尾 ({o + (n - 1) * st + w}) が bufferView 長 ({len(d)}) を超えています")

            has_sp = "sparse" in a
            idx = dv = None
            c = ov = 0
            if has_sp:
                q = a["sparse"]
                if not isinstance(q, dict): raise ValueError("sparse がオブジェクトではありません")
                if "count" not in q: raise ValueError("sparse.count がありません")
                c = _nonneg_int(q["count"], "sparse.count")
                if c > n: raise ValueError(f"sparse.count ({c}) が accessor count ({n}) を超えています")
                qi, qv = q.get("indices"), q.get("values")
                if not isinstance(qi, dict) or not isinstance(qv, dict):
                    raise ValueError("sparse.indices / sparse.values はオブジェクトが必要です")
                ict = qi.get("componentType")
                if not isinstance(ict, int) or isinstance(ict, bool) or ict not in _SPARSE_INDEX_TYPES:
                    raise ValueError(f"sparse.indices.componentType が不正です: {ict!r}")
                if "bufferView" not in qi or "bufferView" not in qv:
                    raise ValueError("sparse.indices / sparse.values に bufferView が必要です")
                di, st_i = s.view(qi["bufferView"])
                if st_i is not None: raise ValueError("sparse.indices の bufferView に byteStride は指定できません")
                dv, st_v = s.view(qv["bufferView"])
                if st_v is not None: raise ValueError("sparse.values の bufferView に byteStride は指定できません")
                oi = _nonneg_int(qi.get("byteOffset", 0), "sparse.indices.byteOffset")
                ov = _nonneg_int(qv.get("byteOffset", 0), "sparse.values.byteOffset")
                iw = np.dtype(CT[ict]).itemsize
                if oi + c * iw > len(di):
                    raise ValueError(f"sparse.indices の範囲 [{oi}, {oi + c * iw}) が bufferView 長 ({len(di)}) を超えています")
                if ov + c * w > len(dv):
                    raise ValueError(f"sparse.values の範囲 [{ov}, {ov + c * w}) が bufferView 長 ({len(dv)}) を超えています")
                if c > 0:
                    idx = np.frombuffer(di, CT[ict], c, oi)
                    if c > 1 and not bool(np.all(idx[1:] > idx[:-1])):
                        raise ValueError("sparse.indices が厳密単調増加ではありません")
                    if int(idx[-1]) >= n:
                        raise ValueError(f"sparse index ({int(idx[-1])}) が count ({n}) 以上です")

            # 全検証通過後にのみバッファ生成・疎反映・正規化を実行
            if has_bv and n > 0:
                if not st or st == w:
                    r = np.frombuffer(d, t, n * k, o).reshape(n, k).copy()
                else:
                    r = np.lib.stride_tricks.as_strided(np.frombuffer(d, np.uint8, offset=o), (n, w), (st, 1)).copy().view(t).reshape(n, k)
            else:
                r = np.zeros((n, k), t)
            if has_sp and c > 0:
                r[idx] = np.frombuffer(dv, t, c * k, ov).reshape(c, k)
            if norm:
                r = np.maximum(r / np.iinfo(t).max, -1.)
            return r
        except ValueError as e:
            msg = str(e)
            if msg.startswith(f"{ctx}: "): raise
            raise ValueError(f"{ctx}: {msg}") from e

    def globals(s):
        N = s.j["nodes"]; G = [None] * len(N); par = {c: i for i, n in enumerate(N) for c in n.get("children", [])}
        def loc(n):
            if "matrix" in n: return np.array(n["matrix"], float).reshape(4, 4).T
            x, y, z, w = n.get("rotation", [0, 0, 0, 1]); M = np.eye(4); M[:3, :3] = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]) * np.array(n.get("scale", [1, 1, 1])); M[:3, 3] = n.get("translation", [0, 0, 0]); return M
        def get(i):
            if G[i] is None: G[i] = (get(par[i]) if i in par else np.eye(4)) @ loc(N[i])
            return G[i]
        for i in range(len(N)): get(i)
        return G, par

    def image(s, i):
        ctx = f"image[{i}]"
        imgs = s.j.get("images")
        if not isinstance(imgs, list): raise ValueError(f"{ctx}: images 配列がありません")
        _nonneg_int(i, ctx)
        if i >= len(imgs): raise ValueError(f"{ctx}: 範囲外です（件数 {len(imgs)}）")
        im = imgs[i]
        if not isinstance(im, dict) or "bufferView" not in im:
            raise ValueError(f"{ctx}: bufferView がありません")
        return s.view(im["bufferView"])[0]


class Writer:
    """部品を足して GLB にする"""
    def __init__(s): s.j = dict(asset=dict(version="2.0", generator="LidaHaloEngine"), scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[], materials=[], accessors=[], bufferViews=[], buffers=[{}]); s.b = io.BytesIO()
    def blob(s, d, target=None):
        pad = (-s.b.tell()) & 3
        if pad: s.b.write(b"\0" * pad)
        v = dict(buffer=0, byteOffset=s.b.tell(), byteLength=len(d)); s.b.write(d)
        if target: v["target"] = target
        s.j["bufferViews"].append(v); return len(s.j["bufferViews"]) - 1
    def acc(s, a, kind, target=None, mm=False, norm=False):
        a = np.ascontiguousarray(a); t = _CT_REV[a.dtype.type]; r = dict(bufferView=s.blob(a.tobytes(), target), componentType=t, count=len(a), type=kind)
        if mm: r["min"], r["max"] = np.atleast_1d(a.min(0)).tolist(), np.atleast_1d(a.max(0)).tolist()
        if norm: r["normalized"] = True
        s.j["accessors"].append(r); return len(s.j["accessors"]) - 1
    def sparse(s, d):
        """動いた点だけを持つ変形"""
        d = np.asarray(d)
        # 全配列の abs().max(1) を避けつつ、元判定 (> 1e-7) と完全一致で非ゼロ行を抽出
        if d.ndim == 2 and d.shape[1] == 3:
            i = np.flatnonzero((np.abs(d[:, 0]) > 1e-7) | (np.abs(d[:, 1]) > 1e-7) | (np.abs(d[:, 2]) > 1e-7))
        else:
            i = np.flatnonzero(np.abs(d).max(1) > 1e-7)
        if not len(i):
            i = np.zeros(1, dtype=np.int64)
            di = np.zeros((1, d.shape[1] if d.ndim == 2 else 3), dtype=np.float32)
            mn = np.zeros(di.shape[1], dtype=float)
            mx = np.zeros(di.shape[1], dtype=float)
        else:
            di = np.ascontiguousarray(d[i], dtype=np.float32)
            # 抽出した非ゼロ要素と非指定点の 0 だけから min/max を求める（全配列2回走査を削減）
            mn = np.minimum(di.min(0), 0.0)
            mx = np.maximum(di.max(0), 0.0)
        a = dict(
            componentType=5126, count=len(d), type="VEC3",
            min=mn.astype(float).tolist(), max=mx.astype(float).tolist(),
            sparse=dict(
                count=len(i),
                indices=dict(bufferView=s.blob(i.astype(np.uint32).tobytes()), componentType=5125),
                values=dict(bufferView=s.blob(di.tobytes())),
            ),
        )
        s.j["accessors"].append(a); return len(s.j["accessors"]) - 1
    def to_bytes(s):
        """保存先を開く前に、長さと配置を確定したGLBを返す。"""
        b = s.b.getvalue()
        b += b"\0" * (-len(b) % 4)
        s.j["buffers"][0]["byteLength"] = len(b)
        j = json.dumps({k: v for k, v in s.j.items() if v != []}, ensure_ascii=False, separators=(",", ":")).encode()
        j += b" " * (-len(j) % 4)
        return (struct.pack("<4sII", b"glTF", 2, 28 + len(j) + len(b))
                + struct.pack("<II", len(j), 0x4E4F534A) + j
                + struct.pack("<II", len(b), 0x004E4942) + b)

    def save(s, path):
        data = s.to_bytes()
        with open(path, "wb") as f:
            f.write(data)
