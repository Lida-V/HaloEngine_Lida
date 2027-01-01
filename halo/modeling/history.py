# Copyright (c) 2026 Lida
"""番号固定の粗い網目から、名前を持つ操作列を毎回再生する。描画器には依存しない。"""
from copy import deepcopy
import re
import numpy as np
from .mesh import Mesh
from .seam import merge_seam, bevel_seam


def edge(a, b):
    a, b = sorted((a, b))
    return f"e({a},{b})"


def average(x, rows):
    """点数が異なる面の中心。空の配列も同じ末尾形状で返す。"""
    if not rows:
        return x[:0]
    sizes = np.fromiter(map(len, rows), int)
    idx = np.fromiter((i for f in rows for i in f), int)
    return np.add.reduceat(x[idx], np.r_[0, sizes.cumsum()[:-1]]) / sizes.reshape((-1,)+(1,)*(x.ndim-1))


class Surface:
    """同じ頂点IDを持つ角は形と変形を共有し、UVや色は別スロットのまま残す。"""
    def __init__(self, mesh, *, weld=None, deformation=None, attributes=None):
        self.faces = list(mesh.faces)
        self.mat = mesh.materials.copy()
        self.fid = [f"f{i}" for i in range(len(self.faces))]
        self.values = mesh.vertices.copy()
        if deformation is not None:
            self.values = np.column_stack((self.values, deformation))
        self.data = {k:np.array(x,copy=True) for k,x in (attributes or {}).items()}
        n = len(self.values)
        if any(len(a)!=n for a in self.data.values()):
            raise ValueError("頂点の属性数が一致しません")
        self.ids = []
        first = {}
        for i in range(n):
            # 明示された継ぎ目でも表情・骨の重みが違う場合はつながない。
            key = i if weld is None else (int(weld[i]), self.values[i].tobytes())
            self.ids.append(f"v{first.setdefault(key,i)}")
        self.children = {}

    def mesh(self):
        return Mesh(self.values[:,:3], self.faces, self.mat)

    def edges(self):
        result = {}
        for i, f in enumerate(self.faces):
            for j, a in enumerate(f):
                b = f[(j+1)%len(f)]
                key = edge(self.ids[a], self.ids[b])
                result.setdefault(key, []).append((i,a,b))
        return result

    def _disconnected(self, edges):
        """点だけでつながる別の面群。閉じた塊が2個の場合は辺数だけでは判別できない。"""
        fans = {}
        for rows in edges.values():
            _,a,b = rows[0]
            for v in (self.ids[a],self.ids[b]):
                groups = fans.setdefault(v,[])
                joined = {i for i,_,_ in rows}
                for j in range(len(groups)-1,-1,-1):
                    if not joined.isdisjoint(groups[j]):
                        joined.update(groups.pop(j))
                groups.append(joined)
        return [v for v,groups in fans.items() if len(groups)>1]

    def audit_faces(self):
        """分割を拒否された面は監査時だけ切り分けて、元の面IDを残す。"""
        mesh = self.mesh()
        collapsed, invalid = [], []
        try:
            tri, src = mesh.triangulate()
        except ValueError:
            from .triangulate import triangulate_polygon
            rows, source = [], []
            for i, face in enumerate(mesh.faces):
                try:
                    pieces = triangulate_polygon(mesh.vertices, face)
                except ValueError:
                    pts = mesh.vertices[list(face)]
                    if not np.isfinite(pts).all():
                        raise
                    # 法線の和は自己交差でも0になる。最遠点への線上に全頂点があるかを調べる。
                    delta = pts - pts[0]
                    axis = delta[np.argmax(np.linalg.norm(delta, axis=1))]
                    if np.all(np.linalg.norm(np.cross(axis, delta), axis=1) < 1e-15):
                        collapsed.append(i)
                    else:
                        invalid.append(self.fid[i])
                    continue
                rows.extend(pieces)
                source.extend([i] * len(pieces))
            tri = np.asarray(rows, dtype=np.int64).reshape(-1, 3)
            src = np.asarray(source, dtype=np.int64)
        a,b,c = mesh.vertices[tri].transpose(1,0,2)
        flat = np.linalg.norm(np.cross(b-a,c-a),axis=1)<1e-15
        ids = sorted(set(collapsed).union(src[flat])) if collapsed else np.unique(src[flat])
        report = dict(flat_faces=[self.fid[i] for i in ids])
        if invalid:
            report["invalid_faces"] = invalid
        return report

    def audit(self, edges=None):
        """元の選択IDで問題箇所を返す。自動で面を削除・反転しない。"""
        edges = self.edges() if edges is None else edges
        return dict(**self.audit_faces(),
                    disconnected_vertices=self._disconnected(edges),
                    crowded_edges=[k for k,r in edges.items() if len(r)>2],
                    winding_edges=[k for k,r in edges.items() if len(r)==2 and
                                   self.ids[r[0][1]]==self.ids[r[1][1]]])

    def resolve(self, key, many=False, *, _base=None, _edges=None):
        """分岐・削除を区別。消失した選択を近傍の点で置き換えない。"""
        base = (set(self.fid) | {self.ids[a] for f in self.faces for a in f}) if _base is None else _base
        holder = [None] if _edges is None else (_edges if isinstance(_edges, list) else [_edges])
        def get_edges():
            if holder[0] is None:
                holder[0] = self.edges()
            return holder[0]
        def active(k):
            if k.startswith("e("):
                if k in get_edges():
                    return [k]
            elif k in base:
                return [k]
            return [item for child in self.children.get(k, ()) for item in active(child)]
        ids = list(dict.fromkeys(active(key)))
        if not ids:
            raise ValueError(f"{key}: 削除済み、または存在しない要素です")
        if len(ids)>1 and not many:
            raise ValueError(f"{key}: 分岐した要素を選んでください {ids[:8]} (全{len(ids)}件)")
        return ids

    def _select_with_edges(self, keys, many):
        """1操作内でのみ present 基盤と遅延 edges 辞書を共有し、(選択集合, edges または None) を返す。"""
        if not isinstance(keys,list) or not keys or not all(isinstance(x,str) for x in keys):
            raise ValueError("ids に要素IDの配列が必要です")
        base = set(self.fid) | {self.ids[a] for f in self.faces for a in f}
        holder = [None]
        selected = {x for key in keys for x in self.resolve(key,many,_base=base,_edges=holder)}
        return selected, holder[0]

    def select(self, keys, many):
        return self._select_with_edges(keys, many)[0]

    def move(self, keys, delta, *, _edges=None):
        vec = np.asarray(delta,float)
        if vec.shape != (3,) or not np.isfinite(vec).all():
            raise ValueError("delta は有限の3成分（m）です")
        selected = set(self.ids) if keys is None else set(keys)
        if keys is not None:
            for k, f in zip(self.fid,self.faces):
                if k in keys:
                    selected.update(self.ids[i] for i in f)
            if any(k.startswith("e(") for k in keys):
                edges = self.edges() if _edges is None else _edges
                for k, rows in edges.items():
                    if k in keys:
                        selected.update(self.ids[i] for i in rows[0][1:])
        self.values[[k in selected for k in self.ids],:3] += vec

    def _append(self, rows, ids, values):
        """元の頂点を詰めずに追加。整数は部品タグなどの分類値。"""
        for key, data in self.data.items():
            extra = (average(data, rows) if data.dtype.kind=="f"
                     else data[[row[0] for row in rows]])
            self.data[key] = np.concatenate((data, extra.astype(data.dtype)))
        self.ids.extend(ids)
        self.values = np.concatenate((self.values, values))

    def _smooth(self, edges, rep, faces, centers, ev, mid):
        """Catmull–Clark。滑らかにする場合だけ、面に囲まれた頂点を移動する。"""
        v = self.values
        n = len(v)
        for key, rows in edges.items():
            if len(rows)>2 or len(rows)==2 and rep[rows[0][1]]==rep[rows[1][1]]:
                raise ValueError(f"{key}: 三面以上の辺または向きの不一致")
        ends = np.array([[r[0][0],r[-1][0]] for r in edges.values()])
        border = ends[:,0]==ends[:,1]
        ep = (mid + centers[ends].mean(1))*.5
        ep[border] = mid[border]
        fs, es, bs = (np.zeros_like(v) for _ in range(3))
        sizes = np.array(list(map(len,faces)))
        vs = np.fromiter((i for f in faces for i in f),int)
        np.add.at(fs,vs,np.repeat(centers,sizes,axis=0))
        for j in (0,1):
            np.add.at(es, ev[:,j], mid)
            np.add.at(bs, ev[border,j], v[ev[border,1-j]])
        count = np.bincount(ev.ravel(),minlength=n)
        bc = np.bincount(ev[border].ravel(),minlength=n)
        disconnected = self._disconnected(edges)
        if disconnected:
            raise ValueError(f"{disconnected[0]}: 頂点を囲む面が不連続です")
        if np.any((bc!=0)&(bc!=2)) or np.any(np.bincount(vs,minlength=n)!=count-bc//2):
            raise ValueError("頂点を囲む面が不連続です")
        vp = v.copy()
        mask = (count>0)&(bc==0)
        if np.any(count[mask]<3):
            raise ValueError("閉じた頂点の接続が不足しています")
        d = count[mask,None]
        vp[mask] = ((fs[mask]+2*es[mask])/d+(d-3)*v[mask])/d
        vp[bc==2] = (v[bc==2]*6+bs[bc==2])/8
        return vp[rep], ep

    def subdivide(self, label, scheme="catmull_clark"):
        """linear は元の点を固定。面の中心と辺の中点だけを追加し、隣の面と混ぜない。"""
        edges = self.edges()
        v = self.values
        n = len(v)
        indices = {}
        rep = np.array([indices.setdefault(k,i) for i,k in enumerate(self.ids)])
        faces = [tuple(rep[list(f)]) for f in self.faces]
        if not faces or any(len(set(f))!=len(f) for f in faces):
            raise ValueError("空の網目または同じ頂点を含む面です")
        centers = average(v, faces)
        ev = rep[np.array([rows[0][1:] for rows in edges.values()])]
        ep = (v[ev[:,0]]+v[ev[:,1]])*.5
        if scheme=="catmull_clark":
            self.values, ep = self._smooth(edges,rep,faces,centers,ev,ep)
        elif scheme!="linear":
            raise ValueError(f"不明な細分方式 {scheme}")
        # 同一の論理辺でもUVの切れ目には別々の格納先を作る。
        slots, pairs, owners, ids = {}, [], [], []
        for i,(key,rows) in enumerate(edges.items()):
            name = f"{label}.{key}"
            a,b = rows[0][1:]
            self.children[key] = (edge(self.ids[a],name),edge(name,self.ids[b]))
            for _,a,b in rows:
                pair = tuple(sorted((a,b)))
                if pair not in slots:
                    slots[pair] = n+len(pairs)
                    pairs.append(pair)
                    owners.append(i)
                    ids.append(name)
        start = n+len(pairs)
        self._append(pairs+self.faces, ids+[f"{label}.{k}" for k in self.fid],
                     np.concatenate((ep[owners],centers)))
        out, names = [], []
        for i,(f,k) in enumerate(zip(self.faces,self.fid)):
            children = []
            for j,a in enumerate(f):
                b,c = f[(j+1)%len(f)],f[j-1]
                out.append((a,slots[tuple(sorted((a,b)))],start+i,slots[tuple(sorted((a,c)))]))
                children.append(f"{k}/{label}:{self.ids[a]}")
            names.extend(children)
            self.children[k] = tuple(children)
        self.mat = np.repeat(self.mat,list(map(len,self.faces)))
        self.faces,self.fid = out,names

    def merge(self, keys):
        """指定辺を中点へ縮める。元のスロットと残存面のIDを保つ。"""
        merge_seam(self, keys)

    def bevel(self, key, fraction, label):
        """閉じた頂点の角を各辺の同じ比率で切り、切り口に面を張る。"""
        bevel_seam(self, key, fraction, label)

    def split_edge(self,key,label,*,_edges=None):
        """指定した論理辺の中点を両側で共有。UVの縫い目では格納先を分ける。"""
        edges = self.edges() if _edges is None else _edges
        rows = edges.get(key,[])
        if not 1<=len(rows)<=2 or len({i for i,_,_ in rows})!=len(rows):
            raise ValueError("split_edge は1面か2面に属する辺を指定してください")
        _,a,b = rows[0]
        if self.ids[a]==self.ids[b] or np.array_equal(self.values[a,:3],self.values[b,:3]):
            raise ValueError("長さのない辺は分割できません")
        name = f"{label}.{key}"
        slots = {}
        affected = {}
        for i,u,v in rows:
            if len(set(self.faces[i]))!=len(self.faces[i]):
                raise ValueError("頂点を重複して含む面は分割できません")
            pair = tuple(sorted((u,v)))
            slot = slots.setdefault(pair,len(self.ids)+len(slots))
            affected[i] = (u,v,slot)
        pairs = list(slots)
        self.children[key] = (edge(self.ids[a],name),edge(name,self.ids[b]))
        self._append(pairs,[name]*len(pairs),average(self.values,pairs))
        faces,names,owners = [],[],[]
        for i,(face,fid) in enumerate(zip(self.faces,self.fid)):
            if i not in affected:
                faces.append(face)
                names.append(fid)
                owners.append(i)
                continue
            u,v,slot = affected[i]
            # 元の扇形分割の対角線を変えず、指定辺を含む三角形だけを二分。
            children = []
            for j in range(1,len(face)-1):
                tri = (face[0],face[j],face[j+1])
                if u in tri and v in tri:
                    w = next(k for k in tri if k not in (u,v))
                    children.extend(((u,slot,w),(slot,v,w)))
                else:
                    children.append(tri)
            refs = tuple(f"{fid}/{label}:{j}" for j in range(len(children)))
            self.children[fid] = refs
            faces.extend(children)
            names.extend(refs)
            owners.extend([i]*len(children))
        self.faces,self.fid,self.mat = faces,names,self.mat[owners]

    def apply(self, step):
        op, label = step["op"], step["id"]
        if "ids" in step:
            keys, op_edges = self._select_with_edges(step["ids"],step.get("all_children",False))
        else:
            keys, op_edges = None, None
        if op=="subdiv":
            self.subdivide(label,step.get("scheme","catmull_clark"))
        elif op=="split_edge":
            if len(keys)!=1:
                raise ValueError("split_edge は1辺を指定してください")
            self.split_edge(next(iter(keys)),label,_edges=op_edges)
        elif op=="move":
            self.move(keys,step["delta"],_edges=op_edges)
        elif op=="merge":
            self.merge(keys)
        elif op=="bevel":
            if len(keys)!=1:
                raise ValueError("bevel は1頂点を指定してください")
            self.bevel(next(iter(keys)),step["fraction"],label)
        elif op=="delete":
            if not keys.issubset(self.fid) or len(keys)==len(self.fid):
                raise ValueError("delete は面を指定し、1枚以上残してください")
            keep = [i for i,k in enumerate(self.fid) if k not in keys]
            self.faces,self.fid = [self.faces[i] for i in keep],[self.fid[i] for i in keep]
            self.mat = self.mat[keep]
            self.children.update({k:() for k in keys})


TARGETS = ("film","game","physics")


def checked(steps):
    if not isinstance(steps,list):
        raise ValueError("操作は配列で指定してください")
    seen = set()
    for i,s in enumerate(steps):
        if not isinstance(s,dict) or not isinstance(s.get("id"),str) or not re.fullmatch(
                r"[A-Za-z_][A-Za-z_0-9]*",s["id"]) or s["id"] in seen:
            raise ValueError(f"操作{i+1}: 重複しない英数字と下線のidが必要です（先頭は数字以外）")
        label = s["id"]
        seen.add(label)
        op = s.get("op")
        required = {"subdiv":set(),"move":{"delta"},"merge":{"ids"},
                    "bevel":{"ids","fraction"},"delete":{"ids"},"split_edge":{"ids"}}
        if not isinstance(op,str) or op not in required:
            raise ValueError(f"{label}: op は {list(required)} のいずれかです")
        fields = required[op] | {"id","op","targets"}
        if op=="subdiv":
            fields.add("scheme")
            if s.get("scheme","catmull_clark") not in ("catmull_clark","linear"):
                raise ValueError(f"{label}: scheme は catmull_clark または linear です")
        if op in ("move","delete"):
            fields.update(("ids","all_children"))
        if not required[op].issubset(s) or set(s)-fields:
            raise ValueError(f"{label}: 不足 {required[op]-s.keys()}、未知 {set(s)-fields}")
        if "ids" in s and (not isinstance(s["ids"],list) or not s["ids"]
                           or not all(isinstance(x,str) and x for x in s["ids"])):
            raise ValueError(f"{label}: ids に空でないIDの配列が必要です")
        if type(s.get("all_children",False)) is not bool:
            raise ValueError(f"{label}: all_children は真偽値です")
        if op=="split_edge" and (len(s["ids"])!=1 or not s["ids"][0].startswith("e(")):
            raise ValueError(f"{label}: split_edge には辺IDが1つ必要です")
        if "targets" in s and (not isinstance(s["targets"],list) or not s["targets"]
                               or any(t not in TARGETS for t in s["targets"])):
            raise ValueError(f"{label}: targets は {TARGETS} の配列です")
        if op=="bevel" and (type(s["fraction"]) not in (int,float) or not 0<s["fraction"]<.5):
            raise ValueError(f"{label}: fraction は0より大きく0.5未満です")
        if op=="move" and (not isinstance(s["delta"],list) or len(s["delta"])!=3 or
                           not all(type(d) in (float,int) and np.isfinite(d) for d in s["delta"])):
            raise ValueError(f"{label}: delta は有限の3成分（m）です")
    return steps


class History:
    """入力を保存し、指定した履歴の位置まで評価する。失敗しても直前の履歴を保持。"""
    def __init__(self, source, steps=None, target="film"):
        if target not in TARGETS:
            raise ValueError(f"用途が不明です {target}")
        self.source = source
        self.target = target
        self.steps = deepcopy(checked([] if steps is None else steps))
        self.cursor = len(self.steps)

    def evaluate(self, steps=None):
        result = deepcopy(self.source)
        for step in self.steps[:self.cursor] if steps is None else checked(steps):
            if self.target in step.get("targets",TARGETS):
                try:
                    result.apply(step)
                except ValueError as e:
                    raise ValueError(f"{step['id']}: {e}") from e
        return result

    def commit(self, step):
        new = self.steps[:self.cursor]+[deepcopy(step)]
        result = self.evaluate(new)
        self.steps,self.cursor = new,len(new)
        return result

    def reorder(self, labels):
        by_label = {x["id"]:x for x in self.steps[:self.cursor]}
        if len(labels)!=len(by_label) or set(labels)!=set(by_label):
            raise ValueError("有効な操作のidを1回ずつ並べてください")
        steps = [by_label[k] for k in labels]
        result = self.evaluate(steps)
        self.steps = steps
        return result

    def seek(self, cursor):
        if type(cursor) is not int or not 0<=cursor<=len(self.steps):
            raise ValueError("履歴の位置が範囲外です")
        result = self.evaluate(self.steps[:cursor])
        self.cursor = cursor
        return result
