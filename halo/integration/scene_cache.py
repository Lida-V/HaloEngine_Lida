"""EI16 固定設計用。入力前の基本動作と、描いたことのある局所効果を再利用する。"""
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile
import numpy as np
from .. import play

_NAMES=('idle','walk','run','jump')
_BAD=(OSError,BadZipFile,KeyError,ValueError,TypeError,IndexError,EOFError,OverflowError)

def _save(path,arrays):
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(dir=path.parent,suffix='.npz',delete=False) as fp:
        temp=Path(fp.name)
    try:
        np.savez(temp,**arrays)
        os.replace(temp,path)
    finally:
        temp.unlink(missing_ok=True)

def _version():
    root=Path(play.__file__).parent
    h=hashlib.sha256(b'EI16.1')
    for p in [root/'play.py',Path(__file__),*sorted((root/'move').glob('*.py')),*sorted((root/'vfx').glob('*.py'))]:
        h.update(p.read_bytes())
    core=Path(play.dll(game=True)._name)
    h.update(str((core.name,core.stat().st_mtime_ns,core.stat().st_size,np.__version__)).encode())
    return h.hexdigest()

def _read_clips(path,version):
    # キーは比較専用。保存データからPythonオブジェクトを復元しない。
    try:
        with np.load(path,allow_pickle=False) as a:
            if a['version'].item()!=version:return
            time=a['time']
            if time.shape!=(6,) or not np.isfinite(time).all() or (time[:4]<=0).any():return
            kind={}
            for name in _NAMES:
                D,P=a[name+'D'],a[name+'P']
                if D.ndim!=4 or D.shape[-2:]!=(3,3) or P.shape!=D.shape[:-1]:return
                if not np.isfinite(D).all() or not np.isfinite(P).all():return
                kind[name]=(D,P)
            return SimpleNamespace(_key=a['key'].tobytes(),kind=kind,
                time=dict(zip(_NAMES,time[:4].tolist())),lift=float(time[4]),off=float(time[5]))
    except _BAD:return None

class CachedGame(play.Game):
    """本体の再開と同じ骨・体格・衣装の照合を通す。動作の位相は持ち越さない。"""
    def __init__(self,folder,size,display,cache):
        self.cache=Path(cache)
        self.version=_version()
        self.initial=_read_clips(self.cache/'clips.npz',self.version)
        super().__init__(folder,size,display)

    def load(self,spawn=None):
        if self.initial is None:return super().load(spawn)
        self.clips,self.initial=self.initial,None
        self.slot.busy=True
        try:super().load(spawn)
        finally:self.slot.busy=False
        self.happen('start')

    def store(self,reusers):
        if not self.clips.reused:
            c=self.clips
            arrays=dict(version=self.version,key=np.frombuffer(c._key,np.uint8),
                        time=[*(c.time[n] for n in _NAMES),c.lift,c.off])
            for name,(D,P) in c.kind.items():
                arrays[name+'D'],arrays[name+'P']=D,P
            _save(self.cache/'clips.npz',arrays)
        if any(len(r.frames)>getattr(r,'restored',0) for r in reusers):
            save_effects(self.cache/'local.npz',self.effect_key(),reusers)

    def effect_key(self):
        return hashlib.sha256(json.dumps([self.version,self.raw['vfx'],
            [c.sim.design for c in self.effects.clips.values()]],sort_keys=True).encode()).hexdigest()

    def restore(self,reusers):
        return restore_effects(self.cache/'local.npz',self.effect_key(),reusers)

def save_effects(path,key,clips):
    # 復元時の小さなファイル読み込みを減らすため同じ型のデータを連結する。
    buffer=bytearray()
    def pack(a):
        a=np.ascontiguousarray(a)
        if a.dtype.kind not in 'uif':raise ValueError('数値の配列が必要です')
        start=len(buffer)
        buffer.extend(a.tobytes())
        return start,a.dtype.str,a.shape
    rows=[]
    for clip in clips:
        rows.append([(k,[(pack(p),pack(d)) for p,d in group],
                      pack([(*l[:3],*l[3],*l[4:]) for l in group.lamps]))
                     for k,group in clip.frames.items()])
    _save(path,dict(key=key,rows=json.dumps(rows),data=np.frombuffer(buffer,np.uint8)))

def restore_effects(path,key,clips):
    from ..vfx.light import Layers
    try:
        with np.load(path,allow_pickle=False) as a:
            if a['key'].item()!=key:return 0
            rows=json.loads(a['rows'].item())
            if len(rows)!=len(clips):return 0
            data=a['data']
            if data.dtype!=np.uint8 or data.ndim!=1:return 0
        def unpack(desc):
            start,kind,shape=desc
            dtype=np.dtype(kind)
            if dtype.kind not in 'uif':raise ValueError
            return np.ndarray(tuple(shape),dtype,buffer=data,offset=start)
        restored=[]
        for clip,items in zip(clips,rows):
            if len(items)>600:return 0
            frames={}
            size=0
            for stamp,pairs,lights in items:
                group=Layers()
                for params,mesh in pairs:
                    p,d=unpack(params),unpack(mesh)
                    group.append((p,d))
                    size+=p.nbytes+d.nbytes
                group.lamps=[(*l[:3],l[3:6],l[6],l[7],bool(l[8])) for l in unpack(lights)]
                size+=len(group.lamps)*160
                frames[tuple(stamp)]=group
            if size>clip.max_bytes:return 0
            restored.append((frames,size))
    except _BAD:return 0
    for clip,(frames,size) in zip(clips,restored):
        clip.frames,clip.bytes,clip.restored=frames,size,len(frames)
    return sum(len(r.frames) for r in clips)
