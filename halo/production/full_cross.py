"""AP08。GLBの全表示三角形の自己交差と部品間交差を休止時と区別する。"""
from pathlib import Path
import argparse
import json

import numpy as np

from ..core.replay import Replay
from ..motion_studio.pierce_fast import Faces


class Index:
    def __init__(self,mesh,*,ignored=()):
        self.names = list(mesh.parts)
        sizes = np.array([len(p.V) for p in mesh.parts.values()])
        self.offset = dict(zip(self.names,np.cumsum(sizes)-sizes))
        counts = np.array([len(p.T) for p in mesh.parts.values()])
        self.first = np.cumsum(counts)-counts
        self.part = np.repeat(np.arange(len(counts)),counts)
        self.tri = np.vstack([p.T+self.offset[k] for k,p in mesh.parts.items()])
        # 除外する組の部品だけを分類し、その他は同一領域。自己交差は調べる。
        groups = {}
        for a,b in ignored:
            if a==b:
                raise ValueError("同一部品の自己交差は除外できません")
            if a in mesh.parts and b in mesh.parts:
                groups.setdefault(a,len(groups)+1)
                groups.setdefault(b,len(groups)+1)
        allow = np.ones((len(groups)+1,)*2,bool)
        for a,b in ignored:
            if a in groups and b in groups:
                allow[groups[a],groups[b]] = allow[groups[b],groups[a]] = False
        group = np.repeat([groups.get(name,0) for name in self.names],counts)
        self.faces = Faces(self.tri,group,allow,threads=4)

    def ids(self,h):
        return h["i"].astype(np.int64)*len(self.tri)+h["j"]

    def row(self,h,rest,f):
        ids = self.ids(h)
        pos = np.searchsorted(rest,ids)
        new = np.ones(len(ids),bool)
        valid = pos<len(rest)
        new[valid] = rest[pos[valid]]!=ids[valid]
        i,j = h["i"],h["j"]
        a,b = self.part[i],self.part[j]
        n = len(self.names)
        group = a*n+b
        counts = np.bincount(group,minlength=n*n)
        added = np.bincount(group[new],minlength=n*n)
        pairs = []
        for code in np.flatnonzero(counts):
            k,l = divmod(int(code),n)
            pairs.append([self.names[k],self.names[l],int(counts[code]),int(added[code])])
        peaks = []
        active = np.flatnonzero(new)
        for z in active[np.argsort(-h["length"][active])[:8]]:
            peaks.append(dict(parts=[self.names[a[z]],self.names[b[z]]],
                              triangles=[int(i[z]-self.first[a[z]]),int(j[z]-self.first[b[z]])],
                              length_mm=round(float(h["length"][z])*1000,5),
                              center_m=((h["p0"][z]+h["p1"][z])*.5).round(6).tolist()))
        return dict(frame=f,total=len(ids),self_pairs=int((a==b).sum()),between=int((a!=b).sum()),
                    new=int(new.sum()),new_between=int((new&(a!=b)).sum()),pairs=pairs,peaks=peaks)


def scan(path,out,*,ignored=(),progress=print):
    mesh = Replay(Path(path))
    out = Path(out)
    out.mkdir(parents=True,exist_ok=False)
    ignored = list(ignored)
    idx = Index(mesh,ignored=ignored)
    hit = idx.faces.run(np.vstack([p.V for p in mesh.parts.values()]))
    rest = np.sort(idx.ids(hit))
    rows = []
    for f in range(mesh.frames):
        hit = idx.faces.run(np.vstack(list(mesh.vertices(f).values())))
        row = idx.row(hit,rest,f)
        rows.append(row)
        (out/f"{f:06}.json").write_text(json.dumps(row,ensure_ascii=False),"utf8")
        if progress is not None:
            progress(f,row["total"],row["new"],row["new_between"],flush=True)
    result = dict(file=str(Path(path).resolve()),frames=len(rows),parts=len(idx.names),
                  triangles=len(idx.tri),rest=len(rest),timeline=rows,
                  method="GLBの非共面交差。new は休止時にない三角形の組。面番号は部品内の0始まり。",
                  limits=["コマ間","完全な内包","接するだけの面","意図した重なりとの区別"])
    if ignored:
        result["ignored"] = ignored
    (out/"cross.json").write_text(json.dumps(result,ensure_ascii=False),"utf8")
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("glb",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    scan(args.glb,args.out)
