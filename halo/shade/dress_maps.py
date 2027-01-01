"""動く衣装に、同じ人物から書き出した表地の色・法線・陰影を載せる。"""
from contextlib import contextmanager
from copy import copy
from pathlib import Path
import numpy as np

from . import apply_maps as am, tailor
from .weave_strain import stretches


def load(source,names):
    """同時に貼った3枚を読む。GLBからエンジンへ法線のXYを戻す。"""
    g = am._load_glb(Path(source))
    am._check_container(g)
    out = {}
    for name in names:
        i,_ = am._find_target(g,name)
        mat = g.j["materials"][i]
        p = mat["pbrMetallicRoughness"]
        if (p.get("metallicFactor",1)!=1 or p.get("roughnessFactor",1)!=1
                or mat.get("occlusionTexture")!=p.get("metallicRoughnessTexture")):
            raise ValueError(f"{name} の金属度・粗さ・陰影を確認してください")
        refs = [p.get("baseColorTexture"),mat.get("normalTexture"),mat.get("occlusionTexture")]
        if any(not ref or ref.get("texCoord",0)!=0 or ref.get("extensions") for ref in refs):
            raise ValueError(f"{name} のUV0の画像が不足しています")
        a,n,o = (tailor.texture(g,r).copy() for r in refs)
        if n.shape!=o.shape or n.shape!=(*a.shape[:2],3):
            raise ValueError(f"{name} の画像寸法が合いません")
        n[:,:,:2] = 255-n[:,:,:2]
        out[name] = a,n,o
    return out


def slots(parts,names):
    """表地だけに限定し、別の部品と共有している材質も部品単位で扱う。"""
    if not names or len(set(names))!=len(names):
        raise ValueError("表地の部品名を一度ずつ指定してください")
    result = {}
    for name in names:
        p = parts[name]
        candidates = [i for i,m in enumerate(p.mats) if m.name==name]
        if len(candidates)!=1 or p.uv is None:
            raise ValueError(f"{name} の表地またはUVを特定できません")
        i = candidates[0]
        if not np.any(p.mat==i):
            raise ValueError(f"{name} には表地の面がありません")
        result[name] = i
    return result


@contextmanager
def dressed(parts,images):
    """画像を差し替えた材質の一覧を一時使用。例外でも元の一覧に戻す。"""
    changed = {}
    for name,i in slots(parts,list(images)).items():
        p = parts[name]
        a,n,o = images[name]
        mat = copy(p.mats[i])
        if mat.texture is None or mat.texture.shape[:2]!=a.shape[:2]:
            raise ValueError(f"{name} の元画像と縦横が一致しません")
        mat.texture,mat.normal,mat.orm = a,n,o
        mat.rough = mat.metal = 1.
        mat.relief,mat.solid = ("none",1.,0.),None
        mats = list(p.mats)
        mats[i] = mat
        changed[name] = p.mats,mats
    try:
        for name,(_,new) in changed.items():
            parts[name].mats = new
        yield
    finally:
        for name,(old,_) in changed.items():
            parts[name].mats = old


def measure(rest,posed,faces):
    """表地の面数による分位点。破れの判定はしない。"""
    ratios = stretches(rest,posed)
    ok = np.isfinite(ratios).all(axis=1)
    if not ok.any():
        raise ValueError("測れる三角形がありません")
    lo,hi = ratios[ok].T
    ids = np.asarray(faces)[ok]
    return dict(faces=len(lo),skipped=int((~ok).sum()),collapsed=int((lo==0).sum()),
                minimum=float(lo.min()),maximum=float(hi.max()),
                p01=float(np.quantile(lo,.01)),p99=float(np.quantile(hi,.99)),
                min_face=int(ids[lo.argmin()]),max_face=int(ids[hi.argmax()]))


def sample(frames,names):
    parts = frames.stage.base.parts
    indices = slots(parts,names)
    selected = {q.part.name:q for q in frames.person if q.part.name in indices}
    results = {}
    for name,i in indices.items():
        q = selected[name]
        ids = q.faces[q.part.mat[q.faces]==i]
        tri = q.part.T[ids]
        rest = q.part.V[tri]*frames.stage.scale
        rows = []
        for f in range(frames.plan.F):
            xyz = q.vertices(*frames.pose(f))
            rows.append(dict(frame=f,**measure(rest,xyz[tri],ids)))
        results[name] = rows
    return results
