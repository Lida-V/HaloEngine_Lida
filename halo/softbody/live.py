"""毎フレームの骨行列で接触を解き、描画中だけ肌と服の局所頂点を更新する。"""
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

from ..core.coords import skel_to_world
from ..core.geom import Tree, unit
from ..core.render import MAX_BONES
from .actor import skin_faces
from .contact import dot, number
from .hands import AREAS, DIGITS, region


@dataclass(frozen=True)
class Link:
    """押す人物・手、受ける人物・部位・左右、任意の衣服部品。"""
    source: str
    hand: str
    target: str
    area: str
    side: str
    garment: str = ""


class Cast:
    """ゲームの主役と追加人物を同じ骨パレットへ配置。人物ごとの部品名を分離する。"""
    def __init__(self, stage, name):
        self.R = stage.R
        self.main = name
        self.stages = {name:stage}
        self.parts = {name:stage.base.parts}
        self.offset = {name:0}
        self.count = len(stage.rig.names)
        self.skin = {}
        self.extra = []
        self.covered = {}
        self.palette = None
        self.last = None

    def add(self, name, stage, *, cpu_overflow=False):
        overflow = self.count+len(stage.rig.names)>MAX_BONES
        if not name or name in self.stages or (overflow and cpu_overflow is not True):
            raise ValueError("人物名の重複または描画の骨数上限を確認してください")
        parts = {}
        index = {k:i+self.count for k,i in stage.rig.i.items()}
        if overflow:
            from ..play_network import ExtraBones
            from ..modeling.weights import output_skin
            # 接触は全骨を使う。描画だけ、影響する頂点の多い順に残りの枠を配る。
            skins = {k:output_skin(p,stage.rig.i) for k,p in stage.base.parts.items() if p.W and len(p.T)}
            influence = np.zeros(len(index),np.int64)
            for j,w in skins.values():
                influence += np.bincount(j[w>0],minlength=len(index))
            room = max(0,MAX_BONES-self.count)
            keep = np.argsort(-influence,kind="stable")[:room]
            remap = np.full(len(index),-1,dtype=int)
            remap[keep] = self.count+np.arange(len(keep))
            if self.palette is None:
                self.palette = np.r_[np.arange(self.count),self.count+keep]
        for k,p in stage.base.parts.items():
            if not p.W or not len(p.T):
                continue
            q = copy(p)
            q.name = f"live.{name}.{k}"
            if q.name in self.R.mesh:
                raise ValueError(f"既に登録された部品です {q.name}")
            if overflow:
                j,w = skins[k]
                self.skin[q.name] = np.where(w>0,j.astype(int)+self.count,0),w
                mapped = np.where(w>0,remap[j],0)
                rows = np.flatnonzero((mapped<0).any(axis=1))
                mapped[rows] = 0
                gpu_w = w.copy()
                gpu_w[rows] = 0
                q.fitted_skin = mapped,gpu_w
            elif getattr(p,"fitted_skin",None) is not None:
                j,w = p.fitted_skin
                q.fitted_skin = (np.where(w>0,j.astype(int)+self.count,0),w)
            self.R.add(q,index)
            if overflow and len(rows):
                extra = ExtraBones(self.R,q.name,rows,j,w)
                self.extra.append((self.count,self.count+len(index),extra))
                self.covered[extra.mesh] = extra.ranges
            parts[k] = q
        self.offset[name] = self.count
        self.stages[name],self.parts[name] = stage,parts
        self.count += len(stage.rig.names)

    def pose(self, main, others):
        """主役は Renderer.pose の返り値、他の人物は {名前: (骨行列, 表情・姿勢補正)}。"""
        if set(others)!=set(self.stages)-{self.main}:
            raise ValueError("追加人物の姿勢が登録と一致しません")
        matrices = [main]
        for name in self.stages:
            if name!=self.main:
                m,w = others[name]
                self.R.apply_shapes(self.parts[name].values(),w)
                matrices.append(m)
        for name,m in zip(self.stages,matrices):
            if m.shape!=(len(self.stages[name].rig.names),3,4) or not np.isfinite(m).all():
                raise ValueError(f"骨行列を確認してください {name}")
        joined = np.concatenate(matrices) if others else main
        self.last = joined
        if others:
            self.R.bones(joined if self.palette is None else joined[self.palette])
        return joined

    def weights(self,name,part):
        key = self.parts[name][part.name].name
        if key in self.skin:
            return self.skin[key]
        a = self.R.mesh[key][1]
        return a["j"],a["w"]

    def upload_extra(self):
        # 部分更新・接触の後でのみ世界座標へ。次の表情処理に変形済みの点を残さない。
        for lo,hi,extra in self.extra:
            try:
                extra.upload(self.R,self.last[lo:hi])
            finally:
                extra.reset()


class Slice:
    """描画器の4骨の重みを起動時に整理。表情・姿勢補正を含む現在の座標だけ読む。"""
    def __init__(self, cast, name, part, ids):
        self.mesh,self.v = cast.R.mesh[cast.parts[name][part.name].name]
        self.ids = ids
        j,w = cast.weights(name,part)
        self.j = j[ids].astype(int)
        self.w = w[ids].copy()
        if not (self.w.sum(1)>.99).all():
            raise ValueError(f"{part.name} に骨が割り当てられていません")
        combos = np.column_stack((self.j,self.w))
        _,self.pick,self.inv = np.unique(combos,axis=0,return_index=True,return_inverse=True)
        self.inv = self.inv.ravel()
        self.j,self.w = self.j[self.pick],self.w[self.pick]

    def points(self,M):
        transforms = np.einsum("ij,ijkl->ikl",self.w,M[self.j])
        self.axes = transforms[:,:,:3]
        if len(transforms)==1:
            # 頭の骨だけの面では全頂点へ同じ行列を複製しない。表情は毎回読む。
            return np.einsum("ij,kj->ki",self.axes[0],self.v["p"][self.ids])+transforms[0,:,3]
        return np.einsum("ijk,ik->ij",self.axes[self.inv],self.v["p"][self.ids])+transforms[self.inv,:,3]


class Hand(Slice):
    def __init__(self,cast,name,side):
        stage = cast.stages[name]
        p = stage.base.face
        j,w = cast.weights(name,p)
        group = np.full(cast.count,-1)
        for i,k in enumerate(stage.rig.names):
            stem,_,suffix = k.partition(".")
            digit = stem.rstrip("0123456789")
            if suffix==side and digit in DIGITS:
                group[cast.offset[name]+i] = DIGITS.index(digit)
        labels = group[j[np.arange(len(j)),w.argmax(1)]]
        ids = np.flatnonzero(labels>=0)
        if not len(ids):
            raise ValueError(f"{name} に手の頂点がありません {side}")
        super().__init__(cast,name,p,ids)
        self.labels = labels[ids]
        self.anchor = anchor(cast,name,"Hand."+side)
        self.radius = np.linalg.norm(p.V[ids]-self.anchor[1][:3],axis=1).max()*stage.scale+.03


def anchor(cast,name,bone):
    rig = cast.stages[name].rig
    j = rig.i[bone]
    return cast.offset[name]+j,np.r_[rig.H[j],1.]


def center(M,item):
    i,h = item.anchor
    return M[i]@h


class Surface(Slice):
    def __init__(self,cast,name,area,side,garment="",skin=None,*,contact=True):
        stage = cast.stages[name]
        p = stage.base.parts[garment] if garment else stage.base.face
        v = skel_to_world(p.V,stage.scale)
        mask = region(stage,v,area,side)
        t = p.T if garment else skin_faces(stage)
        tri = t[mask[t].all(axis=1)]
        if not len(tri):
            raise ValueError(f"{name} の {area}.{side} に対象面がありません {p.name}")
        ids,inv = np.unique(tri.ravel(),return_inverse=True)
        super().__init__(cast,name,p,ids)
        self.faces = inv.reshape(-1,3).astype(np.int32)
        self.vectors = np.zeros((len(ids),3))
        self.strength = np.zeros(len(ids))
        self.rest = v[ids]
        if garment and contact:
            # 袖の内壁も変形させるが、接触検出には肌と同じ向きの外面を使う。
            ref = Tree(skin.rest,skin.faces)
            a,b,c = self.rest[self.faces].transpose(1,0,2)
            _,face = ref.near((a+b+c)/3)
            outer = dot(unit(np.cross(b-a,c-a)),ref.normal(face))>.25
            self.faces = self.faces[outer]
            if not len(self.faces):
                raise ValueError(f"衣服の外面を確認してください {garment}")
        bone = {"face":"Head","upper_arm":"UpperArm."+side,"thigh":"UpperLeg."+side,
                "seat":"Pelvis","skin":"Chest","chest":"UpperChest"}[area]
        self.anchor = anchor(cast,name,bone)
        self.radius = np.linalg.norm(p.V[ids]-self.anchor[1][:3],axis=1).max()*stage.scale+.045
        self.active = False
        self.area = area
        self.part = p.name
        self.groups = None
        self.held = None
        if not contact:
            return
        self.held = np.zeros(len(ids),bool)
        if not garment:
            # 口の内側など、肌と近くてもつながらない面に圧力を伝えない。
            # 静止位置が同じUVの継ぎ目は連結して扱う。衣服は内外の壁が一緒に動く。
            from scipy.sparse.csgraph import connected_components
            from .press import graph
            xyz,split = np.unique(self.rest,axis=0,return_inverse=True)
            split = split.ravel()
            count,groups = connected_components(graph(xyz,split[self.faces]),directed=False)
            if count>1:
                self.groups = groups[split]
        # 最近頂点の周囲だけで面を調べる。袖は外側を構成する点だけが候補。
        self.sample_ids = np.unique(self.faces)
        a,b,c = self.rest[self.faces].transpose(1,0,2)
        # 粗い面の中心では頂点までの距離が押し込み量を上回る。
        self.edge = max(np.linalg.norm(d,axis=1).max() for d in (a-b,b-c,c-a))
        self.incident = np.zeros((len(ids),np.bincount(self.faces.ravel()).max()),np.int32)
        counts = np.zeros(len(ids),int)
        for i,tri in enumerate(self.faces):
            self.incident[tri,counts[tri]] = i+1
            counts[tri] += 1

    def begin(self,M,decay):
        self.xyz = None
        self.tree = None
        if self.held is not None:
            self.held.fill(False)
        if self.active:
            self.vectors *= decay
            self.strength *= decay
            if self.strength.max()<3e-7:
                self.vectors.fill(0)
                self.strength.fill(0)
                self.active = False

    def positions(self,M):
        if self.xyz is None:
            self.xyz = self.points(M)
        return self.xyz

    def near(self,M,x):
        if self.tree is None:
            self.tree = Tree(self.positions(M),self.faces)
        q,f = self.tree.near(x)
        return q,self.tree.normal(f),f

    def hits(self,M,x,labels,margin):
        pts = self.positions(M)
        keep = ((x>=pts.min(0)-margin)&(x<=pts.max(0)+margin)).all(axis=1)
        if not keep.any():
            return []
        ids = np.flatnonzero(keep)
        tree = cKDTree(pts[self.sample_ids],balanced_tree=False,compact_nodes=False)
        distance,index = tree.query(x[ids],distance_upper_bound=np.hypot(margin,self.edge))
        found = np.isfinite(distance)
        if not found.any():
            return []
        rows = self.sample_ids[index[found]]
        faces = np.unique(self.incident[rows])
        faces = faces[faces>0]-1
        y = x[ids[found]]
        patch = Tree(pts,self.faces[faces])
        q,local = patch.near(y)
        n = patch.normal(local)
        f = faces[local]
        offset = q-y
        depth = dot(n,offset)
        valid = (f>=0)&(depth>0)&(depth<margin)&(depth**2>=.60*dot(offset,offset))
        groups = labels[ids[found]]
        hits = []
        for g in np.unique(groups[valid]):
            i = np.argmax(np.where(valid&(groups==g),depth,0))
            hits.append((DIGITS[g],q[i],n[i],float(depth[i]),int(f[i])))
        return hits

    def press(self,M,point,n,depth,radius,face):
        pts = self.positions(M)
        d = pts-point
        # 接触面を支える3頂点を一緒に動かし、外周を滑らかにゼロへ落とす。
        d2 = dot(d,d)
        support = self.faces[face]
        self.held[support] = True
        inner2 = d2[support].max()
        # 粗い面では元の半径内に3頂点が収まらない。支持点まで押し、外周に減衰帯を残す。
        outer2 = max(radius**2,inner2+(.5*radius)**2)
        falloff = np.clip((outer2-d2)/(outer2-inner2),0,1)
        size = depth*falloff**2*(3-2*falloff)
        use = size>self.strength
        if self.groups is not None:
            use &= self.groups==self.groups[support[0]]
        if use.any():
            # 緩和中の変位は肌のローカル座標で保持し、腕の回転に追従させる。
            rows = np.flatnonzero(use)
            if len(self.axes)==1:
                local = np.linalg.solve(self.axes[0],-n)
            else:
                combo,inv = np.unique(self.inv[rows],return_inverse=True)
                local = np.linalg.solve(self.axes[combo],-n[:,None])[...,0][inv]
            self.vectors[rows] = size[rows,None]*local
            self.strength[rows] = size[rows]
            self.active = True

    def delta(self):
        return np.einsum("ijk,ik->ij",self.axes[self.inv],self.vectors)


def transmitted(amount,distance,alignment,slack,transfer):
    """近接した布が肌を通過しないよう、法線方向で使い切ったすき間を補う。"""
    if not transfer or distance<-.001 or distance>.045 or alignment<.3:
        return 0.
    response = max(0.,amount-max(0.,distance-slack))*transfer
    required = amount*min(1.,alignment)-max(0.,distance)
    return max(response,required)


class Contacts:
    """姿勢の更新後に step、描画中だけ applied。形状キーやフレーム列を増やさない。"""
    def __init__(self,cast,links,*,max_mm=8,release_ms=60,slack_mm=1.5,transfer=.85):
        self.cast = cast
        cfg = locals()
        self.limit = number(cfg,"max_mm",8,.1,15)*.001
        self.release = number(cfg,"release_ms",60,5,500)*.001
        self.slack = number(cfg,"slack_mm",1.5,0,20)*.001
        self.transfer = number(cfg,"transfer",.85,0,1)
        self.surfaces,self.hands,self.routes = {},{},{}
        self.busy = False
        self._pending = None
        self._merged = {}
        self._ranges = {}
        self.last_ms = 0.
        for link in links:
            a,b = link.source,link.target
            if (link in self.routes or link.area not in AREAS or link.side not in ("L","R")
                    or link.hand not in ("L","R") or a not in cast.stages or b not in cast.stages
                    or (a==b and link.area=="upper_arm" and link.hand==link.side)):
                raise ValueError(f"接触の対象を確認してください {link}")
            if (a,link.hand) not in self.hands:
                self.hands[a,link.hand] = Hand(cast,a,link.hand)
            key = (b,link.area,link.side)
            if key not in self.surfaces:
                self.surfaces[key] = Surface(cast,*key)
            skin = self.surfaces[key]
            outer = skin
            if link.garment:
                if link.garment not in cast.parts[b] or link.garment==skin.part:
                    raise ValueError(f"衣服部品を確認してください {link.garment}")
                layer = key+(link.garment,)
                if layer not in self.surfaces:
                    self.surfaces[layer] = Surface(cast,*layer,skin)
                outer = self.surfaces[layer]
            self.routes[link] = self.hands[a,link.hand],skin,outer
        self._contacts = tuple(self.surfaces.values())

    def reset(self):
        for part in self.surfaces.values():
            part.begin(None,0.)

    def step(self,M,dt):
        if self.busy or not np.isfinite(dt) or dt<0 or M.shape!=(self.cast.count,3,4):
            raise ValueError("接触の更新順・時間・骨数を確認してください")
        decay = np.exp(-dt/self.release)
        for part in self._contacts:
            part.begin(M,decay)
        events = []
        samples = {}
        for link,(hand,skin,outer) in self.routes.items():
            gap = center(M,hand)-center(M,outer)
            if gap@gap>(hand.radius+outer.radius)**2:
                continue
            if hand not in samples:
                samples[hand] = hand.points(M)
            hits = outer.hits(M,samples[hand],hand.labels,self.limit+.007)
            if not hits:
                continue
            if outer is not skin:
                points,normals,faces = skin.near(M,np.array([hit[1] for hit in hits]))
            for i,(digit,q,n,depth,f) in enumerate(hits):
                radius = (.040 if digit=="Hand" else .025)*(.78 if link.area=="face" else 1.25)
                amount = min(depth,self.limit)
                outer.press(M,q,n,amount,radius,f)
                moved = amount
                if outer is not skin:
                    # 布と肌のすき間を使い切ってから圧力を伝える。
                    distance = (q-points[i])@normals[i]
                    moved = transmitted(amount,distance,normals[i]@n,self.slack,self.transfer)
                    if moved:
                        skin.press(M,points[i],normals[i],moved,radius*1.1,faces[i])
                events.append(dict(source=link.source,hand=link.hand,digit=digit,target=link.target,
                                   area=link.area,side=link.side,garment=link.garment,
                                   depth_mm=depth*1000,outer_mm=amount*1000,skin_mm=moved*1000))
        return events

    def _upload(self,part,row,*,covered=None):
        if not len(row):
            return
        R = self.cast.R
        R._bind()
        old,ranges = self._ranges.get(part.mesh,(None,None))
        if old is not row:
            cuts = np.flatnonzero(np.diff(row)>512)
            ranges = []
            first = int(row[0])
            for i in cuts:
                ranges.append((first,int(row[i])+1))
                first = int(row[i+1])
            ranges.append((first,int(row[-1])+1))
            self._ranges[part.mesh] = row,ranges
        for first,end in ranges:
            if covered is None:
                R._upload(part.mesh,part.v,None,first,end)
            else:
                # 枠外の骨の処理が同じ変形済み配列を送る区間は二重転送しない。
                for lo,hi in covered:
                    if end <= lo:
                        break
                    if first < lo:
                        R._upload(part.mesh,part.v,None,first,lo)
                    first = max(first,hi)
                if first < end:
                    R._upload(part.mesh,part.v,None,first,end)

    def _combine(self,items):
        # 対象点が同じなら前回の並び順だけ再利用。変位そのものは毎回計算する。
        mesh = items[0][0].mesh
        key = tuple((id(p),i.tobytes()) for p,i in items)
        cache = self._merged.get(mesh)
        if cache is None or cache[0]!=key:
            row,first = np.unique(np.concatenate([p.ids[i] for p,i in items]),return_index=True)
            self._merged[mesh] = key,row,first
        else:
            _,row,first = cache
        return row,np.concatenate([p.vectors[i] for p,i in items])[first]

    @contextmanager
    def stream(self):
        """同じ描画器で連続するゲーム専用。GPU側の復元を次の変形とまとめる。"""
        if self._pending is not None or self.busy:
            raise RuntimeError("連続描画の重複")
        self._pending = {}
        try:
            yield self
        finally:
            previous,self._pending = self._pending,None
            for part,row in previous.values():
                self._upload(part,row)

    @contextmanager
    def applied(self,*,game=False):
        """姿勢補正済みの頂点を一時更新する。例外とカット変更でも原本に戻す。"""
        if self.busy:
            raise RuntimeError("接触の描画を二重に開始できません")
        self.busy = True
        saved = []
        previous = self._pending
        pending = {}
        ok = False
        try:
            groups = {}
            for part in self.surfaces.values():
                if not part.active:
                    continue
                ids = np.flatnonzero(part.strength>1e-7)
                if len(ids):
                    groups.setdefault(part.mesh,[]).append((part,ids))
            for items in groups.values():
                part,ids = items[0]
                if len(items)==1:
                    row,delta = part.ids[ids],part.vectors[ids]
                else:
                    # 同じメッシュの左右をまとめて転送。境界は最初の部位を優先する。
                    row,delta = self._combine(items)
                p = part.v["p"]
                old = p[row]
                saved.append((part,row,old))
                p[row] = old+delta
                if previous is not None:
                    pending[part.mesh] = part,row
                    if part.mesh in previous:
                        last = previous[part.mesh][1]
                        if last is not row and not np.array_equal(last,row):
                            row = np.union1d(last,row)
                if game and self.cast.extra:
                    self._upload(part,row,covered=self.cast.covered.get(part.mesh))
                else:
                    self._upload(part,row)
            if previous:
                for mesh,(part,row) in previous.items():
                    if mesh not in pending:
                        self._upload(part,row)
            if game and self.cast.extra:
                self.cast.upload_extra()
            yield
            ok = True
        finally:
            self.busy = False
            for part,row,old in reversed(saved):
                part.v["p"][row] = old
            if previous is None or not ok:
                for part,row,_ in saved:
                    self._upload(part,row)
                if previous:
                    for part,row in previous.values():
                        self._upload(part,row)
                    previous.clear()
            else:
                self._pending = pending

    def draw_game(self, game, others, dt, *, read=False):
        """ローカル Game.draw の複数人描画に参加。戻り値は画像とその時刻の接触一覧。"""
        if game.st is not self.cast.stages[self.cast.main]:
            raise ValueError("場面変更後は新しい Game.st で人物を登録し直してください")
        if getattr(game,"network",None) is not None:
            raise ValueError("通信中の描画ではローカル人物用の骨枠を共有できません")
        from contextlib import ExitStack
        events = []
        self.last_ms = 0.
        with ExitStack() as stack:
            def deform(local):
                M = self.cast.pose(local,others)
                start = perf_counter()
                events.extend(self.step(M,dt))
                stack.enter_context(self.applied(game=True))
                self.last_ms = (perf_counter()-start)*1000
            try:
                return game._draw(read=read,deform=deform),events
            finally:
                start = perf_counter()
                stack.close()
                self.last_ms += (perf_counter()-start)*1000
