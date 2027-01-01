"""RS04 GLBの配列を検査して読み込む比較経路。既定は従来のGlb。"""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from .core.glb import CT, NC, Glb, _nonneg_int
from .native_rs import target

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'engine/rs_glb.rs'


def directory():
    return ROOT/'work/RS04'/target()


def filename():
    return {'win32':'rs_glb.dll', 'darwin':'librs_glb.dylib'}.get(sys.platform, 'librs_glb.so')


def _load(place):
    info = json.loads((place/'build.json').read_text('utf8'))
    path = place/filename()
    if not isinstance(info, dict) or info.get('source') != hashlib.sha256(SOURCE.read_bytes().replace(b'\r\n', b'\n')).hexdigest():
        raise ValueError('異なるソースのビルド')
    if 'target' in info and info['target'] != target():
        raise ValueError('異なるOSまたはCPUのビルド')
    data = path.read_bytes()
    if type(info.get('bytes')) is not int or info['bytes'] != len(data):
        raise ValueError('ライブラリの長さがビルド記録と一致しません')
    if info.get('binary') != hashlib.sha256(data).hexdigest():
        raise ValueError('ライブラリとビルド記録の不一致')
    dll = ct.CDLL(str(path.resolve()))
    dll.rs_glb_version.argtypes = []
    dll.rs_glb_version.restype = ct.c_uint32
    if dll.rs_glb_version() != 1:
        raise ValueError('ABIの版違い')
    fn = dll.rs_glb_expand
    fn.argtypes = [ct.POINTER(ct.c_uint64), ct.c_char_p, ct.c_char_p, ct.c_char_p, ct.c_void_p]
    fn.restype = ct.c_int32
    return fn


class ReadBatch:
    """一括検査の間だけ同じ検証済みライブラリを使う。GLB本体と配列は共有しない。"""
    def __init__(self, backend='python', *, place=None):
        if backend not in ('rust', 'python'):
            raise ValueError('backend は python または rust')
        self.backend, self.reason, self.expand = backend, None, None
        if backend == 'rust':
            try:
                self.expand = _load(directory() if place is None else Path(place))
            except (OSError, AttributeError, ValueError) as e:
                self.backend, self.reason = 'python', str(e)

    def read(self, path):
        return Reader(path, backend=self)


class Reader(Glb):
    """明示指定時だけRustを選ぶ。計算開始後のエラーは代替処理しない。"""
    def __init__(self, path, *, backend='python', place=None):
        super().__init__(path)
        if isinstance(backend, ReadBatch):
            if place is not None:
                raise ValueError('一括検査ではライブラリの場所を途中で変更できません')
            batch = backend
        else:
            batch = ReadBatch(backend, place=place)
        self.backend, self.reason, self._expand = batch.backend, batch.reason, batch.expand

    def _block(self, entry, sparse=False):
        data, stride = self.view(entry['bufferView'])
        offset = _nonneg_int(entry.get('byteOffset', 0), 'byteOffset')
        if offset > len(data) or (sparse and stride is not None):
            raise ValueError('範囲外のbyteOffsetまたは疎データのbyteStride')
        return data[offset:], stride

    def acc(self, i):
        if self.backend == 'python':
            return super().acc(i)
        try:
            _nonneg_int(i, '添字')
            rows = self.j['accessors']
            if not isinstance(rows, list) or not isinstance(rows[i], dict):
                raise ValueError('accessorsの形式')
            a = rows[i]
            ct_id, kind = a['componentType'], a['type']
            if type(ct_id) is not int or ct_id not in CT or not isinstance(kind, str) or kind not in NC:
                raise ValueError('componentTypeまたはtype')
            dtype, k = CT[ct_id], NC[kind]
            width = np.dtype(dtype).itemsize*k
            n = _nonneg_int(a['count'], 'count')
            norm = a.get('normalized', False)
            if type(norm) is not bool or (norm and ct_id == 5126):
                raise ValueError('normalizedの指定')
            src = indices = values = b''
            stride = count = 0
            iw = 1
            if 'bufferView' in a:
                src, step = self._block(a)
                stride = width if step is None else step
            if 'sparse' in a:
                sp = a['sparse']
                count = _nonneg_int(sp['count'], 'sparse.count')
                ict = sp['indices']['componentType']
                if type(ict) is not int or ict not in (5121,5123,5125):
                    raise ValueError('sparse.indices.componentType')
                iw = np.dtype(CT[ict]).itemsize
                indices, _ = self._block(sp['indices'], True)
                values, _ = self._block(sp['values'], True)
            fields = [n, width, stride, count, iw, len(src), len(indices), len(values), n*width]
            if max(fields) > sys.maxsize:
                raise ValueError('配列長または間隔が大きすぎます')
            args = (ct.c_uint64*9)(*fields)
            def execute(dst):
                rc = self._expand(args, src, indices, values, dst)
                if rc:
                    raise ValueError({1:'長さ・件数', 2:'密データの範囲・間隔', 3:'疎データの範囲',
                                      4:'疎な添字の範囲・順序'}.get(rc, f'Rust計算失敗 {rc}'))
            execute(None)
            data = np.empty((n,k), dtype)
            execute(data.ctypes.data)
            return np.maximum(data/np.iinfo(dtype).max, -1.) if norm else data
        except (KeyError, IndexError, TypeError, ValueError) as e:
            raise ValueError(f'accessor[{i}]: {e}') from e


def inspect(path, backend):
    g = Reader(path, backend=backend)
    rows = g.j.get('accessors', [])
    if not isinstance(rows, list):
        raise ValueError('accessorsは配列です')
    size = sum(g.acc(i).nbytes for i in range(len(rows)))
    return dict(ok=True, backend=g.backend, fallback=g.reason, accessors=len(rows),
                decoded_bytes=size, scope='accessors', quality_checked=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path)
    parser.add_argument('--backend', choices=['python','rust'], default='python')
    args = parser.parse_args()
    try:
        result = inspect(args.path, args.backend)
    except (OSError, ValueError, OverflowError, MemoryError) as error:
        result = dict(ok=False, error=str(error))
    print(json.dumps(result, ensure_ascii=False))
    sys.exit(0 if result['ok'] else 1)
