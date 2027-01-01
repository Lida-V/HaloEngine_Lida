# Copyright (c) 2026 Lida
"""貫通の補正（unpierce）の結果の使い回し。動き・人物の形・足の下の地面・守る指定・計算のコードが同じなら、work/cache から読む。

カメラ・光・字幕・色だけを直したときに、同じ補正を最初から計算し直さないため。補正の採否にはカメラを使っていない。
カメラから見える量は、読んだ後に今のカメラで数え直す（unpierce.apply）。
顔の形をカメラの角度に合わせる重みだけは、カメラで変わる。違うときは全コマを1回測り直し、新しい交差やつぶれが出れば使わない。
中身を確かめられない物が混ざる場面では、使い回さずに計算する。
"""
import hashlib
import os
import pickle
from copy import copy
from pathlib import Path
import numpy as np
from ..core.geom import ROOT
from ..film.view import weights

DIR = ROOT/"work/cache"
MOST,ROOM = 40,3e9          # 残す数と、全部の大きさ（バイト）。超えたら、使っていない物から消す
HERE = Path(__file__).parent
CODE = [HERE/f"{n}.py" for n in ("aside","checks","contact","ground","joints","limbs","pierce","pierce_fast","pierce_hold","pierce_keep","pierce_state","pierce_swing","restore","shaping","unpierce")]
CODE += [ROOT/"halo"/f for f in ("move/audit.py","move/audit_fast.py","move/tools.py","body/hands.py","move/body.py","move/shape.py","move/cup_contact.py","move/retake.py","move/check.py",
                                 "core/geom.py","core/rig.py","core/base.py","core/coords.py","film/__init__.py")]
CODE += [ROOT/"engine"/f for f in ("halo_tree.inl","halo_scan.cpp","halo_pierce.cpp")]
OUTSIDE = {"camera","caption","captions","transition","out","light","grade","name","vfx","sakuga"}     # カットの項目のうち、体の形に関わらない物

VIEW = set(weights(0.,0.))|{"鼻の印を消す"}              # カメラの角度で決まる、顔の形の重み


class Unknown(TypeError):
    pass


def mix(h,x):
    """中身を順に混ぜる。知らない種類の物があれば止める"""
    if x is None or isinstance(x,(bool,int,float,str,bytes,np.generic)):
        h.update(f"|{type(x).__name__}:{x!r}".encode())
    elif isinstance(x,np.ndarray):
        if x.dtype==object:
            mix(h,x.tolist())
        else:
            h.update(f"{x.dtype}{x.shape}".encode())
            h.update(np.ascontiguousarray(x))
    elif isinstance(x,dict):
        h.update(b"{")
        for k in sorted(x,key=str):
            mix(h,k)
            mix(h,x[k])
        h.update(b"}")
    elif isinstance(x,(list,tuple)):
        h.update(b"[")
        for v in x:
            mix(h,v)
        h.update(b"]")
    elif isinstance(x,(set,frozenset)):
        mix(h,sorted(x,key=str))
    else:
        raise Unknown(type(x).__name__)


def floor(h,s,p):
    """足の下の地面。設定と、足の通る所の高さ（2 cm おき）と、乗れる物の形"""
    w = s.world
    mix(h,[None if w is None else s.spec.get("world")])
    if w is None:
        return
    at = np.concatenate([p.P[s.rig.i[n]] for n in ("Foot.L","Foot.R","Toes.L","Toes.R") if n in s.rig.i])
    root = np.tile(p.root,(len(at)//p.F,1,1))
    at = (np.einsum("fij,fj->fi",root[:,:3,:3],at)+root[:,:3,3])[:,:2]
    lo,hi = np.floor(at.min(0)/.02)*.02-.4,np.ceil(at.max(0)/.02)*.02+.4
    x,y = (np.arange(a,b,.02) for a,b in zip(lo,hi))
    if len(x)*len(y)>4e6:
        raise Unknown("足の通る範囲が広すぎる")
    x,y = (v.ravel() for v in np.meshgrid(x,y))
    mix(h,np.asarray(w.height(x,y),float))
    parts = {v.name:v for v in w.parts}
    for obj in w.objects:
        if obj.get("platform"):
            mix(h,{k:v for k,v in obj.items() if isinstance(v,(str,int,float,list,tuple,dict,np.ndarray))})
            for n,_,_ in obj["spans"]:
                q = parts[n]
                mix(h,[q.V,q.T,list(getattr(q,"platform_mesh",()))])


def place(x,p,protect,watch):
    """この補正の保存先。中身を確かめられない物があれば None"""
    if os.environ.get("HALO_NO_CACHE") or os.environ.get("HALO_FRESH"):       # HALO_FRESH：作り直して照合する回（halo short）
        return None
    s,h = x.s,hashlib.blake2b(digest_size=20)
    try:
        for f in CODE:
            h.update(f.name.encode()+f.read_bytes())
        base = s.base
        mix(h,[s.scale,base.height,base.info.get("face"),base.roles,base.helpers,base.chains,base.rig.b,list(base.rig.names),{k:v for k,v in base.landmarks.items()}])
        for n,q in base.parts.items():
            mix(h,[n,q.V,q.T,q.mat,q.W,q.weld,q.quads,[[getattr(m,a,None) for a in ("name","role","kind","visible","double","alpha","cutout")] for m in q.mats]])
            for k,v in q.keys.items():          # 足す順で最後の桁が変わるので、並びのまま混ぜる
                mix(h,k)
                mix(h,v)
        shots = [{k:v for k,v in q.items() if k not in OUTSIDE or k=="camera" and q.get("foreshorten")} for q in p.shots]
        mix(h,[p.D,p.P,p.root,{k:v for k,v in p.w.items() if k not in VIEW},[k for k in p.w if k in VIEW],p.fps,p.F,p.touch,p.report,shots,[None if q is None else str(type(q)) for q in p.props],sorted(protect)])
        if any(q is not None for q in p.props) or getattr(s,"tool",None) is not None:       # 道具を持つ手の補正は、道具の形も読む
            t = s.tool
            mix(h,[vars(t) if hasattr(t,"__dict__") else t])
        floor(h,s,p)
        if watch is not None:
            mix(h,[type(watch).__name__,watch.solids,watch.most])
    except (Unknown,AttributeError,KeyError,OSError,ValueError) as e:
        x.say(f"補正の使い回しなし（{e}）")
        return None
    return DIR/f"pierce_{h.hexdigest()}.pkl"


def _thin(v):
    use = np.flatnonzero(v.any(1))
    return v.shape,use.astype(np.int32),v[use]


def _full(q):
    v = np.zeros(q[0],q[2].dtype)
    v[q[1]] = q[2]
    return v


def load(at,x,p,worse=None):
    """→ (直した動き, はじめの行, 残りの行) か None。人物の部品へ、補正のキーを同じ順で足す。
    worse(前の残りの行, 今の残りの行) は、別の所の悪化を返す（unpierce.grown）"""
    if at is None:
        return None
    try:
        r = pickle.loads(at.read_bytes())
        os.utime(at)
    except (OSError,EOFError,pickle.UnpicklingError,AttributeError,ValueError):
        return None
    q = copy(p)
    vars(q).update(r["plan"])
    q.w = dict(p.w,**r["w"])
    for part,key,v in r["keys"]:
        x.s.base.parts[part].keys[key] = _full(v)
        x.shapes.made.append((part,key))
    x.steps,x.blocked,x.swing = r["steps"],r["blocked"],r["swing"]
    q,rows = q if x.steps else p,r["rows"]
    if not all(k in p.w and np.array_equal(p.w[k],v) for k,v in r["view"].items()):
        x.say("前と同じ動き。カメラの角度が違うので、直した形を1回測り直す")
        rows = x.scan(q)
        old,now = x.shapes_of(p)[0],x.shapes_of(q)[0]
        more = [n for n,k in now.items() if k>1.05*max(old.get(n,0),r["faces"].get(n,0))+4*p.F]
        if more or worse is not None and worse(r["rows"],rows):
            x.shapes.drop()
            x.steps,x.blocked,x.swing = None,None,None
            x.say("この角度では新しい崩れが出るので、使い回さずに計算する")
            return None
    x.say(f"前と同じ動きなので、補正 {len(x.steps)} 件を使い回す")
    return q,r["first"],rows


def save(at,x,p,q,first,rows):
    if at is None:
        return
    new = {k:v for k,v in vars(q).items() if getattr(p,k,None) is not v}
    if {"cams","shots","fx"}&set(new):      # カメラまで変わる補正は、別のカメラで使えない
        x.say("補正を保存しない（カメラかカットの設定まで変わった）")
        return
    parts = x.s.base.parts
    new.pop("w",None)
    r = dict(plan=new,w={k:v for k,v in q.w.items() if p.w.get(k) is not v},view={k:v for k,v in p.w.items() if k in VIEW},faces=x.shapes_of(q)[0],keys=[(a,k,_thin(parts[a].keys[k])) for a,k in x.shapes.made],steps=x.steps,blocked=x.blocked,swing=x.swing,first=first,rows=rows)
    t = at.with_suffix(f".{os.getpid()}.tmp")
    try:
        DIR.mkdir(parents=True,exist_ok=True)
        t.write_bytes(pickle.dumps(r,5))
        t.replace(at)
        old = sorted(DIR.glob("pierce_*.pkl"),key=lambda f:f.stat().st_mtime,reverse=True)
        size = np.cumsum([f.stat().st_size for f in old])
        for f,total,k in zip(old,size,range(len(old))):
            if k and (k>=MOST or total>ROOM):
                f.unlink(missing_ok=True)
    except (OSError,pickle.PicklingError,TypeError,AttributeError) as e:      # 書けなくても、結果はそのまま返す
        t.unlink(missing_ok=True)
        x.say(f"補正を保存できない（{e}）")
