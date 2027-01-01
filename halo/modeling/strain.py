# Copyright (c) 2026 Lida
"""制作面の辺を基準にした変形の追跡。描画用の対角線は除く。"""
from hashlib import sha256
import numpy as np
from .mesh import Mesh


def version(part):
    h = sha256()
    def put(a):
        v = np.ascontiguousarray(a)
        h.update(str((v.dtype.str,v.shape)).encode())
        h.update(v.tobytes())
    h.update(part.name.encode())
    for field in ("V","T","mat","weld","uv"):
        a = getattr(part,field,None)
        if a is not None:
            h.update(field.encode())
            put(a)
    if part.quads is not None:
        for face in part.quads:
            put(np.asarray(face,dtype="<i8"))
    for group in (part.W,part.keys):
        for k,v in sorted(group.items()):
            h.update(k.encode())
            put(v)
    return h.hexdigest()


def resolve(part,selection):
    """番号だけで別版を開かない。選択された辺と面が今も接しているか照合。"""
    if version(part)!=selection["version"] or part.name!=selection["part"]:
        raise ValueError("計測時と部品の版が違います。再計測してください")
    mesh,refs = Mesh.read(part.V,part.T,part.mat,part.quads)
    f = selection["face"]
    edge = tuple(selection["edge"])
    if (type(f) is not int or not 0<=f<len(refs) or
            not any(j==f for j,_ in mesh.edges.get(edge,())) or
            tuple(selection["triangles"])!=refs[f] or
            list(selection["vertices"])!=list(mesh.faces[f])):
        raise ValueError("計測時の面と辺が対応しません")
    if "copies" in selection:
        weld = getattr(part,"weld",None)
        copies = [[j] if weld is None else np.flatnonzero(np.asarray(weld)==weld[j]).tolist()
                  for j in edge]
        if selection["copies"]!=copies:
            raise ValueError("選択端点とUVの縫い目が一致しません")
    for name in ("weights","rest_m"):
        if name in selection and len(selection[name])!=(2 if name=="weights" else len(mesh.faces[f])):
            raise ValueError("計測した端点または休止面の記録が不正です")
    return mesh,f


class Strain:
    def __init__(self,part,visible,scale,minimum,region=None):
        self.part = part
        self.version = version(part)
        self.mesh,self.refs = Mesh.read(part.V,part.T,part.mat,part.quads)
        all_edges = np.array(list(self.mesh.edges),dtype=int).reshape(-1,2)
        length = np.linalg.norm(part.V[all_edges[:,0]]-part.V[all_edges[:,1]],axis=1)*scale
        ok = length>=minimum
        if region is not None:
            ok &= np.asarray(region)[all_edges].any(axis=1)
        self.omitted = int((~ok).sum())
        self.edges,self.rest = all_edges[ok],length[ok]
        mask = np.zeros(len(part.T),bool)
        mask[visible] = True
        self.drawn = np.array([any(mask[t] for t in ref) for ref in self.refs],bool)
        self.shown = np.array([any(self.drawn[f] for f,_ in self.mesh.edges[tuple(e)])
                               for e in self.edges],bool)

    def selection(self,i):
        edge = tuple(self.edges[i])
        f = max((j for j,_ in self.mesh.edges[edge]),key=lambda j:self.drawn[j])
        return dict(part=self.part.name,version=self.version,edge=list(map(int,edge)),
                    face=f,triangles=list(self.refs[f]),vertices=list(self.mesh.faces[f]),
                    shown=bool(self.drawn[f]))

    def measure(self,xyz):
        if not len(self.edges):
            return None
        a,b = self.edges.T
        ratio = np.linalg.norm(xyz[a]-xyz[b],axis=1)/self.rest
        if not np.isfinite(ratio).all():
            raise ValueError("辺の伸びが有限値ではありません")
        i = int(ratio.argmax())
        return dict(max=round(float(ratio[i]),6),p995=round(float(np.percentile(ratio,99.5)),6),
                    visible_max=round(float(ratio[self.shown].max()),6) if self.shown.any() else None,
                    index=i)


def glb_order(materials):
    """export.glb と同じ材質順。材質内の三角形の順序は保つ。"""
    return np.argsort(materials,kind="stable")


def descendants(history,face,cursor=None):
    """履歴の指定位置で元面から分岐した面と、GLBの材質別三角形までを引く。"""
    if type(face) is not int or not 0<=face<len(history.source.fid):
        raise ValueError("元の面番号が範囲外です")
    pos = history.cursor if cursor is None else cursor
    if type(pos) is not int or not 0<=pos<=len(history.steps):
        raise ValueError("履歴の位置が範囲外です")
    state = history.evaluate(history.steps[:pos])
    keys = set(state.resolve(history.source.fid[face],many=True))
    selected = np.array([k in keys for k in state.fid])
    tri,owners = state.mesh().triangulate()
    mat = state.mat[owners]
    order = glb_order(mat)
    slots = np.flatnonzero(selected[owners[order]])
    if not len(slots):
        raise ValueError("選択面の対応が失われました")
    _,first,batches = np.unique(mat[order],return_index=True,return_inverse=True)
    groups = batches.ravel()[slots]
    return dict(cursor=pos,source=face,faces=np.flatnonzero(selected).tolist(),
                ids=[k for k in state.fid if k in keys],triangles=order[slots].tolist(),
                glb=slots.tolist(),primitives=groups.tolist(),within=(slots-first[groups]).tolist(),
                vertices=tri[order[slots]].tolist())


class FaceProbe:
    """任意の制作面の輪郭辺と三角形を固定する。最大辺が変わっても同じ順で返す。"""
    def __init__(self,model,face,scale):
        if type(face) is not int or not 0<=face<len(model.refs):
            raise ValueError("制作面の番号が範囲外です")
        self.face = face
        self.vertices = list(map(int,model.mesh.faces[face]))
        self.triangles = list(map(int,model.refs[face]))
        self.tri = model.part.T[self.triangles]
        self.edges = np.array([sorted((a,b)) for a,b in zip(self.vertices,self.vertices[1:]+self.vertices[:1])])
        self.rest,self.area = self.dimensions(model.part.V*scale)
        self.info = dict(part=model.part.name,face=face,version=model.version,vertices=self.vertices,
                         triangles=self.triangles,edges=self.edges.tolist(),shown=bool(model.drawn[face]))

    def dimensions(self,xyz):
        a,b = self.edges.T
        x,y,z = xyz[self.tri].transpose(1,0,2)
        return np.linalg.norm(xyz[a]-xyz[b],axis=1),np.linalg.norm(np.cross(y-x,z-x),axis=1).sum()/2

    def refine(self,part,length):
        """局所細分の試算。選択面の元の三角形と、輪郭辺の分割点を対応づける。"""
        from .refine import split_edges
        if version(part)!=self.info["version"] or not np.isfinite(length) or length<=0:
            raise ValueError("部品の版または細分の長さが不正です")
        protect = np.ones(len(part.V),bool)
        protect[self.vertices] = False
        split = split_edges(part.V,part.T,part.mat,part.quads,length,
                            weld=getattr(part,"weld",None),protected=protect)
        if split is None:
            return None,dict(triangles=self.triangles,source=self.triangles,outline=self.vertices)
        ids = np.flatnonzero(np.isin(split.source,self.triangles))
        added = {tuple(sorted(pair)):len(part.V)+i for i,pair in enumerate(split.parents)}
        outline = []
        for v,e in zip(self.vertices,self.edges):
            outline.append(v)
            if tuple(e) in added:
                outline.append(added[tuple(e)])
        return split,dict(triangles=ids.tolist(),source=split.source[ids].tolist(),outline=outline)

    def sample(self,xyz):
        length,area = self.dimensions(xyz)
        ratios = [round(float(v/u),6) if u>1e-8 else None for u,v in zip(self.rest,length)]
        return dict(edge_ratios=ratios,area_ratio=round(float(area/self.area),6) if self.area>1e-12 else None,
                    max=max((x for x in ratios if x is not None),default=None))
