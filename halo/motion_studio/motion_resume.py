"""AP11。姿勢・揺れの計算の境目で、数値配列と検査記録を保存する。"""
from hashlib import file_digest, sha256
import json
import math
import os
import stat

import numpy as np

from .. import move
from ..file_move import move_new
from ..graphics import read_for_save


def _pack(value,write):
    if isinstance(value,np.ndarray):
        if value.dtype.kind not in "biuf" or value.dtype.itemsize>8 or not np.isfinite(value).all():
            raise ValueError("保存できない動作配列です")
        write(value.tobytes())
        return {"@array":[value.dtype.str,list(value.shape)]}
    if isinstance(value,dict):
        if any(not isinstance(k,str) or k.startswith("@") for k in value):
            raise ValueError("動作の検査記録に未対応のキーがあります")
        return {k:_pack(v,write) for k,v in value.items()}
    if isinstance(value,(list,tuple)):
        seq = [_pack(v,write) for v in value]
        return {"@tuple":seq} if isinstance(value,tuple) else seq
    return value.item() if isinstance(value,np.generic) else value


def _unpack(fields,raw):
    # 許す型と長さを確かめてから読む。復旧元にあるPythonのオブジェクトは読み込まない。
    offset = 0
    def decode(x):
        nonlocal offset
        if isinstance(x,list):
            return [decode(v) for v in x]
        if not isinstance(x,dict):
            return x
        if set(x)=={"@array"}:
            dtype,shape = x["@array"]
            if (dtype not in ("|b1","|u1","|i1","<u2","<i2","<u4","<i4","<u8","<i8","<f2","<f4","<f8")
                    or not isinstance(shape,list) or len(shape)>5
                    or any(type(n) is not int or n<0 or n>len(raw) for n in shape)):
                raise ValueError("動作の型または配列の大きさが不正です")
            count = math.prod(shape)
            end = offset+count*np.dtype(dtype).itemsize
            if end>len(raw):
                raise ValueError("動作の配列が途中で切れています")
            result = np.frombuffer(raw,dtype=dtype,count=count,offset=offset).copy().reshape(shape)
            if not np.isfinite(result).all():
                raise ValueError("動作の配列に非有限値があります")
            offset = end
            return result
        if set(x)=={"@tuple"} and isinstance(x["@tuple"],list):
            return tuple(decode(v) for v in x["@tuple"])
        if any(k.startswith("@") for k in x):
            raise ValueError("動作に未対応の保存形式があります")
        return {k:decode(v) for k,v in x.items()}
    data = decode(fields)
    if offset!=len(raw) or set(data)!=set(move.Motion.__dataclass_fields__):
        raise ValueError("動作の保存項目が一致しません")
    return move.Motion(**data)


def verify(m,rig,cuts):
    n = cuts[-1][1]
    if (m.cuts!=cuts or m.D.shape!=(len(rig.names),n,3,3) or m.P.shape!=(len(rig.names),n,3)
            or m.pel.shape!=(n,3) or set(m.touch)!={"L","R"} or "Pelvis" not in m.G
            or any(k not in rig.i or v.shape!=(n,3,3) for k,v in m.G.items())
            or any(v.shape!=(n,) for v in (*m.keys.values(),*m.touch.values()))
            or any(len(v)!=len(cuts) for v in (m.series,m.props,m.winds,m.report["shots"]))):
        raise ValueError("保存した骨、カット、接地または検査記録が一致しません")


def _checksum(data):
    # 配列の並び順も照合対象。キーは並べ替えない。
    return sha256(json.dumps(data,ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def _version(path,expected,*,moved=False):
    now = path.lstat()
    if (not stat.S_ISREG(now.st_mode) or now.st_nlink!=1 or not os.path.samestat(now,expected)
            or now.st_size!=expected.st_size or now.st_mtime_ns!=expected.st_mtime_ns
            or (not moved and os.name!="nt" and now.st_ctime_ns!=expected.st_ctime_ns)):
        raise ValueError("動作の一時ファイルが変更されました "+path.name)
    return now


class Checkpoint:
    def __init__(self,folder,prior,identity,info,progress):
        self.folder = folder/"partial"
        self.prior = prior/"partial" if prior else None
        self.identity = identity
        self.info = info
        self.progress = progress
        self.created = {}
        self.directory = None

    def _check_folder(self):
        if self.folder.resolve()!=self.folder or not os.path.samestat(self.folder.lstat(),self.directory):
            raise ValueError("動作の一時保存先が別の場所を参照しています")

    def save(self,kind,m,key):
        if self.directory is None:
            if self.folder.resolve()!=self.folder:
                raise ValueError("動作の一時保存先が別の場所を参照しています")
            self.folder.mkdir()
            self.directory = self.folder.lstat()
        self._check_folder()
        data = self.folder/(kind+".bin")
        with data.open("x+b") as stream:
            expected = sha256()
            def write(raw):
                if stream.write(raw)!=len(raw):
                    raise OSError("動作の配列を最後まで保存できません")
                expected.update(raw)
            fields = _pack(vars(m),write)
            stream.flush()
            os.fsync(stream.fileno())
            stream.seek(0)
            digest = file_digest(stream,"sha256").hexdigest()
            if digest!=expected.hexdigest():
                raise ValueError("保存した動作の配列が計算結果と異なります")
            written = os.fstat(stream.fileno())
        self._check_folder()
        self.created[data] = _version(data,written)
        meta = dict(key=key,digest=digest,fields=fields)
        tmp = data.with_suffix(".tmp")
        payload = json.dumps(dict(meta,checksum=_checksum(meta)),ensure_ascii=False,allow_nan=False).encode()
        with tmp.open("x+b") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
            stream.seek(0)
            if stream.read(len(payload)+1)!=payload:
                raise ValueError("保存した動作の検査記録が一致しません")
            written = os.fstat(stream.fileno())
        final = data.with_suffix(".json")
        self._check_folder()
        self.created[tmp] = _version(tmp,written)
        _version(data,self.created[data])
        move_new(tmp,final)
        self.created[final] = _version(final,self.created.pop(tmp),moved=True)

    def load(self,kind,key,rig,cuts):
        def read(suffix,limit):
            path = self.prior/(kind+suffix)
            before = path.lstat()
            if path.resolve()!=path or not stat.S_ISREG(before.st_mode) or before.st_size>limit:
                raise ValueError("動作の保存先または容量を確認してください")
            flags = getattr(os,"O_NOFOLLOW",0) | getattr(os,"O_NONBLOCK",0)
            with open(path,"rb",opener=lambda p,f:os.open(p,f|flags)) as stream:
                _version(path,before)
                _version(path,os.fstat(stream.fileno()))
                raw = stream.read(before.st_size+1)
            _version(path,before)
            if len(raw)!=before.st_size:
                raise ValueError("動作の一時ファイルの長さが変わりました")
            return raw
        meta = read_for_save(read(".json",16*1024**2).decode("utf8"))
        if meta.pop("checksum")!=_checksum(meta) or meta["key"]!=key:
            raise ValueError("姿勢・揺れの入力または検査記録が一致しません")
        raw = read(".bin",4*1024**2+384*len(rig.names)*cuts[-1][1])
        if sha256(raw).hexdigest()!=meta["digest"]:
            raise ValueError("動作の配列が保存後に変わりました")
        m = _unpack(meta["fields"],raw)
        verify(m,rig,cuts)
        return m

    def step(self,kind,stage,body,frames,solve,heading=None):
        rig = stage.rig
        cuts = [(a,a+n) for a,n in frames]
        h = sha256(self.identity.encode())
        for a in (rig.H,rig.p,stage.scale,heading):
            if a is not None:
                h.update(np.ascontiguousarray(a).tobytes())
        key = _checksum([kind,h.hexdigest(),list(rig.names),cuts])
        label = "姿勢" if kind=="pose" else "髪と布の揺れ"
        m = None
        if self.prior and (kind=="pose" or "pose" in self.info["reused"]):
            try:
                if (self.prior/(kind+".json")).is_file():
                    m = self.load(kind,key,rig,cuts)
                else:
                    self.progress(label+"の計算から再開")
            except (OSError,RuntimeError,ValueError,TypeError,AttributeError,KeyError,IndexError,ArithmeticError) as exc:
                self.progress(label+"を再計算　"+str(exc))
        if m is None:
            m = solve()
        else:
            # move.solve が次の工程へ渡す、骨に付く計測値も再構成する。
            rig.shape = move.shape.measure(rig,body)
            rig.mass = None
            rig.swing = {b for c in stage.base.chains for b in c["bones"]}
            self.info["reused"].append(kind)
            self.progress(label+"の計算を再利用")
        try:
            verify(m,rig,cuts)
            self.save(kind,m,key)
            self.progress(label+"の計算を保存")
        except (OSError,RuntimeError,ValueError,TypeError,AttributeError,KeyError,ArithmeticError) as exc:
            self.progress(label+"の一時保存を見送り　"+str(exc))
        return m

    def clear(self):
        """GLBまで完了した場合、今回書いた中間ファイルだけを外す。"""
        if self.directory is None:
            return
        for path,version in self.created.items():
            try:
                self._check_folder()
                _version(path,version)
                path.unlink()
            except FileNotFoundError:
                pass
            except (OSError,RuntimeError,ValueError) as exc:
                self.progress("動作の一時ファイルを残しました　"+str(exc))
        try:
            self._check_folder()
            self.folder.rmdir()
        except (OSError,RuntimeError,ValueError) as exc:
            self.progress("動作の一時フォルダを残しました　"+str(exc))
        self.created.clear()
        self.directory = None
