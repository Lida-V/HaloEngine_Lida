# Copyright (c) 2027 Lida
"""映像専用。肌と服の最終的な局所変位を、接触の履歴がリセットされるカットごとに保存する。"""
from hashlib import sha256
import json
from pathlib import Path
import struct

import numpy as np

from ..core import film_bake as store
from ..move import audit_fast
from ..move.audit import frame_data
from .follow import LOOSE


def _feed(h, x):
    # 骨の重みや表情の積算順も入力の一部。丸めない。
    if isinstance(x, dict):
        _feed(h, list(x.items()))
    elif isinstance(x, (list, tuple)):
        h.update(b"[")
        for v in x:
            _feed(h, v)
        h.update(b"]")
    elif isinstance(x, np.ndarray):
        a = np.ascontiguousarray(x)
        if a.dtype.hasobject:
            raise TypeError
        h.update(repr((a.shape,a.dtype.str)).encode())
        h.update(a.view(np.uint8))
    else:
        h.update(repr(x).encode()+b"\0")


def _version(config, regions):
    here = Path(__file__).resolve().parent
    files = [here/(name+".py") for name in
             ("__init__","actor","chest","contact","elastic","follow","hands","press","support","film_bake")]
    files += [here.parent/name for name in
              ("core/geom.py","core/coords.py","core/rig.py","film/output_match.py","film/effects.py","move/audit.py",
               "move/audit_fast.py","pick.py","modeling/weights.py")]
    lib = audit_fast.native()
    if lib:
        files.append(lib._name)
    if any("chest" in r for r in regions):
        from .chest import library
        package = Path(library().__file__).parent
        files += sorted(package.glob("*.py"))
        files += sorted(p for p in (package/"data").rglob("*") if p.is_file())
    return store.signature("softbody", config, files)


class Cuts:
    def __init__(self, stage, plan, config, regions, triangles, names, version):
        self.stage, self.plan = stage, plan
        self.stats = plan.sim_plan["film_cache"]
        self.driven = {k:np.broadcast_to(np.ravel(a),(plan.F,)) for k,a in stage.base.drive(plan.D).items()}
        base, rig = stage.base, stage.rig
        h = self.common = sha256(version.encode())
        _feed(h, (stage.scale, base.height, rig.names, rig.p, rig.H, plan.fps, regions, triangles))
        self.skin = base.face.name
        _feed(h, self.skin)
        self.parts = {}
        self.shapes = {}
        auto = config.get("follow") and not names
        for n,p in base.parts.items():
            if n != self.skin and n not in names and not (auto and p.W and not LOOSE.search(n)):
                continue
            self.parts[n] = p
            _feed(h, (n, p.V, p.T, p.mat, [m.visible for m in p.mats], p.W, getattr(p,"fitted_skin",None)))

    def key(self, index, start, count):
        try:
            return self._key(index,start,count)
        except (MemoryError, TypeError, ValueError, AttributeError, IndexError):
            return None

    def _key(self, index, start, count):
        plan = self.plan
        shot = plan.shots[index]
        end = start+count
        h = self.common.copy()
        _feed(h, (start,count,plan.D[:,start:end],plan.P[:,start:end],plan.root[start:end]))
        clock = getattr(plan,"motion_clock",None)
        active = set()
        if clock is not None:
            _feed(h, np.asarray(clock)[start:end])
            # 補間コマでは表情と骨に連動した変形を個別に補間してから合算する。
            for weights in (plan.w,self.driven):
                for k,v in weights.items():
                    a = np.asarray(v)[start:end]
                    if np.any(a):
                        _feed(h,(k,a))
                        active.add(k)
        # 首の向き、遠近の誇張、伸縮と残像を反映した実際の行列で判定する。
        for f in range(start,end):
            m,w = frame_data(self.stage,plan,shot,f,self.driven)
            _feed(h,(m,w))
            active.update(k for k,v in w.items() if v != 0)
        if shot.get("foreshorten"):
            _feed(h,(shot["foreshorten"],plan.cams[index].eye))
        for k in sorted(active):
            if k not in self.shapes:
                shape = sha256()
                for n,p in self.parts.items():
                    if k in p.keys:
                        _feed(shape,(n,p.keys[k]))
                self.shapes[k] = shape.digest()
            _feed(h,(k,self.shapes[k]))
        return h.hexdigest()

    def load(self, key, start, count):
        raw = store.load_bytes(key)
        if raw is not None:
            try:
                result = _decode(raw, start, count, self.skin, self.parts)
            except (ValueError, KeyError, IndexError, TypeError, OverflowError, struct.error, RecursionError):
                pass
            else:
                self.stats["softbody_disk_hits"] = self.stats.get("softbody_disk_hits",0)+1
                return result
        self.stats["softbody_misses"] = self.stats.get("softbody_misses",0)+1
        return None


def prepare(stage,plan,config,regions,triangles,names):
    policy = getattr(plan,"sim_plan",None) or {}
    if policy.get("purpose") != "film" or not policy.get("film_cache",{}).get("reuse_physics_bake"):
        return None
    try:
        version = _version(config,regions)
        if version:
            return Cuts(stage,plan,config,regions,triangles,names,version)
    except (MemoryError, OSError, TypeError, ValueError, AttributeError):
        pass
    return None


def save(key, rows, report, names, presses, stretch):
    # 行ごとの部品順と空のキーを維持。配列をJSONの小数に変換しない。
    try:
        blocks, counts = [], []
        for row in rows:
            sizes = {}
            for name,(ids,values) in row.items():
                sizes[name] = None if values is None else len(ids)
                if len(ids):
                    blocks.extend((np.asarray(ids,dtype="<i8"),np.asarray(values,dtype="<f4")))
            counts.append(sizes)
        meta = [counts,report,names,presses,stretch]
        payload = json.dumps(meta,ensure_ascii=False,allow_nan=False,
                             default=lambda x:x.tolist(),separators=(",",":")).encode()
        if 4+len(payload)+sum(a.nbytes for a in blocks) <= store.MAX_ITEM:
            head = np.frombuffer(struct.pack("<I",len(payload))+payload,dtype=np.uint8)
            store.save(key,[head,*blocks])
    except (MemoryError, TypeError, ValueError, AttributeError):
        pass


def _decode(raw, start, count, skin, parts):
    end = 4+struct.unpack_from("<I",raw)[0]
    counts,report,names,presses,stretch = json.loads(raw[4:end].tobytes())
    if (not isinstance(names,list) or len(set(names))!=len(names) or skin in names or
        any(n not in parts for n in names) or not isinstance(presses,list) or
        not isinstance(stretch,dict) or not set(stretch)<=set(names) or
        report["start"]!=start or report["frames"]!=count or len(counts)!=count or
        [r["frame"] for r in report["samples"]]!=list(range(start,start+count))):
        raise ValueError
    rows = []
    for sizes in counts:
        if not isinstance(sizes,dict) or set(sizes)!={skin,*names}:
            raise ValueError
        row = {}
        for name,n in sizes.items():
            if n is None:
                row[name] = ((),None)
                continue
            limit = len(parts[name].V)
            if type(n)!=int or not 0<=n<=limit or end+20*n>len(raw):
                raise ValueError
            ids = np.frombuffer(raw,"<i8",n,end).astype(np.intp)
            values = np.frombuffer(raw,"<f4",n*3,end+8*n).reshape(n,3).copy()
            end += 20*n
            if (n and (ids[0]<0 or ids[-1]>=limit or np.any(ids[1:]<=ids[:-1]))) or not np.isfinite(values).all():
                raise ValueError
            row[name] = ids,values
        rows.append(row)
    if end!=len(raw):
        raise ValueError
    return rows,report,names,presses,stretch
