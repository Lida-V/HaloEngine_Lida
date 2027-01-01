"""背中の羽。肌に取り付けた境界を追従させ、スカートに近づく羽先を逃がす。"""
import numpy as np

from ..core.coords import m_to_mm
from ..move.audit import Surface
from ..motion_studio.pierce_fast import Faces
from .clearance import envelope
from .rain_wings import Pair
from .rain_check import compare

WINGS = ("背中の羽.L","背中の羽.R")
PREFIX = "Pose.Rain.Back."


def basis(rest, tri, points):
    """交線端の位置を各部品の三角形の重みで記録する。"""
    a,b,c = rest[tri].transpose(1,0,2)
    inv = np.linalg.pinv(np.stack([b-a,c-a],axis=2))
    uv = np.einsum("ijk,ik->ij",inv,points-a)
    ids,index = np.unique(tri,return_inverse=True)
    mat = np.zeros((len(tri),len(ids)))
    mat[np.arange(len(tri))[:,None],index.reshape(-1,3)] = np.c_[1-uv.sum(1),uv]
    return ids,mat


def rotation(a,b):
    """取り付け面の回転。裏返しは許さない。"""
    u,_,t = np.linalg.svd(a.T@b)
    if np.linalg.det(u@t)<0:
        u[:,-1] *= -1
    return u@t


def falloff(x, inner, outer):
    u = np.clip((outer-x)/(outer-inner),0.,1.)
    return u*u*(3-2*u)


class Mount:
    """休止時に交差する連結成分の根元だけを肌に追従させる。"""
    def __init__(self, skin, wing, scale):
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components
        self.pair = Pair(skin,wing,scale)
        a,b = skin.part.V*scale, wing.part.V*scale
        h,_ = self.pair.hits(a,b)
        if not len(h["i"]):
            raise ValueError("羽と肌の取り付け位置を特定できません")
        pts = np.vstack([h["p0"],h["p1"]])
        self.skin,C = basis(a,skin.part.T[np.tile(h["i"],2)],pts)
        bind,B = basis(b,wing.part.T[np.tile(h["j"],2)],pts)
        self.C = C
        self.B = B
        self.solve = np.linalg.solve(B.T@B+.015*np.eye(B.shape[1]),B.T)
        edges = wing.tri
        graph = csr_matrix((np.ones(edges.size),(edges.ravel(),np.roll(edges,1,axis=1).ravel())),
                           shape=(len(b),len(b)))
        _,labels = connected_components(graph,directed=False)
        self.origin = a[self.skin].mean(0)
        self.a = a[self.skin]-self.origin
        distance = np.linalg.norm(b-self.origin,axis=1)
        if np.max(distance[bind])>.03 or len(np.unique(labels[bind]))!=1:
            raise ValueError("取り付け以外の部分が肌に触れています")
        self.ids = np.flatnonzero((labels==labels[bind[0]]) & (distance<.09))
        self.bind = np.searchsorted(self.ids,bind)
        # 肌の接平面に対して厚みを少し減らす。中心から50 mmで元の厚み。
        normal = np.linalg.svd(self.a,full_matrices=False)[2][-1]
        d = distance[self.ids]
        v = b[self.ids]-self.origin
        self.rest = v-.34*(falloff(d,.02,.05)*(v@normal))[:,None]*normal
        self.weight = falloff(d,.033,.09)[:,None]

    def move(self, va, vb):
        target = va[self.skin]
        center = target.mean(0)
        fit = center+self.rest@rotation(self.a,target-center)
        x = vb[self.ids]
        y = x+(fit-x)*self.weight
        # 交線両端で肌と根元が同じ位置になるよう、局所の残差を解く。
        y[self.bind] += self.solve@(self.C@target-self.B@y[self.bind])
        return y-x


def keys(prefix, ids, offsets, count):
    """全コマの局所変位を少数の形状キーに分ける。重みは0〜1。"""
    flat = offsets.reshape(len(offsets),-1)
    mean = flat.mean(0)
    u,s,v = np.linalg.svd(flat-mean,full_matrices=False)
    shapes,weights = {},{}
    approx = np.broadcast_to(mean,flat.shape).copy()
    origin = mean.copy()
    for i,value in enumerate(s):
        if np.max(np.linalg.norm((flat-approx).reshape(-1,3),axis=1))<.000002:
            break
        if i>=48:
            raise ValueError("羽の動きを48個の補正キーで再現できません")
        w = u[:,i]*value
        extent = np.ptp(w)
        name = prefix+str(i)
        weights[name] = (w-w.min())/extent
        origin += w.min()*v[i]
        shapes[name] = np.zeros((count,3))
        shapes[name][ids] = (extent*v[i]).reshape(-1,3)
        approx += w[:,None]*v[i]
    weights[prefix+"base"] = np.ones(len(flat))
    shapes[prefix+"base"] = np.zeros((count,3))
    shapes[prefix+"base"][ids] = origin.reshape(-1,3)
    return shapes,weights


def mount_keys(mount, poses, skin, side):
    wing = mount.pair.b
    ids = mount.ids
    if wing.weights is None or wing.unbound[ids].any():
        raise ValueError("取り付け部分の骨の重みがありません")
    mix = wing.weights[ids]
    offsets = []
    for (matrix,w),va in zip(poses,skin,strict=True):
        vb = wing.vertices(matrix,w)
        world = mount.move(va,vb)
        rot = (mix@matrix.reshape(len(matrix),12)).reshape(-1,3,4)[:,:,:3]
        offsets.append(np.linalg.solve(rot,world[:,:,None])[:,:,0])
    offsets = np.stack(offsets)
    peak = float(m_to_mm(np.linalg.norm(offsets,axis=2).max()))
    if not np.isfinite(peak) or peak>20:
        raise ValueError(f"取り付け位置の移動が過大です {peak:.3f} mm")
    delta,curves = keys(PREFIX+side+".",ids,offsets,len(wing.part.V))
    return delta,curves,peak



class ContactMesh:
    """肌とスカート各段から左右の羽への面の交差だけを求める。"""
    def __init__(self, surfaces, scale):
        self.parts = surfaces
        self.names = [s.part.name for s in surfaces]
        triangles,owner,local = [],[],[]
        start = 0
        for i,q in enumerate(surfaces):
            keep = np.ones(len(q.faces),bool)
            if i==0:
                keep = np.array([m.role=="skin" for m in q.part.mats])[q.part.mat[q.faces]]
            triangles.append(q.tri[keep]+start)
            owner.append(np.full(int(keep.sum()),i))
            local.append(q.faces[keep])
            start += len(q.part.V)
        self.owner = np.concatenate(owner)
        self.local = np.concatenate(local)
        self.faces = Faces(np.vstack(triangles),self.owner>=len(surfaces)-2,[[0,1],[1,0]],threads=4)
        h,ids = self.scan([q.part.V*scale for q in surfaces])
        order = np.argsort(ids)
        self.rest = ids[order],m_to_mm(h["depth"][order])

    def scan(self, vertices):
        h = self.faces.run(np.vstack(vertices))
        return h,h["i"].astype(np.int64)*len(self.owner)+h["j"]


def inspect(stage,plan,skirts):
    from .output_match import Frames,Scene
    from .rain_wings import camera_labels
    frames = Frames(stage,plan)
    view = Scene(frames)
    surfaces = {q.part.name:q for q in frames.person}
    parts = [surfaces[k] for k in (stage.base.face.name,*skirts,*WINGS)]
    mesh = ContactMesh(parts,stage.scale)
    rows = []
    for f in range(plan.F):
        pose = frames.pose(f)
        hit,ids = mesh.scan([q.vertices(*pose) for q in parts])
        depth = m_to_mm(hit["depth"])
        _,growth = compare(mesh.rest,ids,depth)
        candidates = np.flatnonzero((depth>.5)&(growth>.1))
        labels = camera_labels(view,f,hit,candidates)
        row = {}
        for i,(a,b) in enumerate(zip(mesh.owner[hit["i"]],mesh.owner[hit["j"]])):
            pair = mesh.names[a]+"/"+mesh.names[b]
            item = row.setdefault(pair,dict(total=0,candidates=0,visible=0,peak_mm=0.))
            item["total"] += 1
            item["candidates"] += int(i in labels)
            item["visible"] += int(labels.get(i)=="visible")
            item["peak_mm"] = max(item["peak_mm"],float(depth[i]))
        rows.append(row)
        if f%48==47:
            print("背中の羽",f+1,"/",plan.F,flush=True)
    return rows


def summary(before,after,cuts):
    from .wing_intervals import compare as intervals
    if len(before)!=len(after) or not before:
        raise ValueError("検査コマ数が一致しません")
    pairs = sorted({pair for row in before+after for pair in row})
    report = {}
    for pair in pairs:
        def count(rows,k):
            return [row.get(pair,{}).get(k,0) for row in rows]
        item = {k:intervals(count(before,k),count(after,k),cuts)
                for k in ("total","candidates","visible")}
        item["peak_mm"] = [max(count(rows,"peak_mm")) for rows in (before,after)]
        report[pair] = item
    return report



def planes(side):
    """腰から見て奥・外側・上に向いたスカートの支持平面。"""
    if side not in ("L","R"):
        raise ValueError("左右の指定を確認してください")
    sign = 1 if side=="L" else -1
    rows = [(-np.cos(a),sign*np.sin(a),s)
            for a in np.radians([0,18,36,54,72,90]) for s in (0,.24,.5,.85,1.4)]
    m = np.array([*rows,(0,0,1.)])
    return (m/np.linalg.norm(m,axis=1)[:,None])[[30,11,16,21,*[i for i in range(30) if i not in (11,16,21)]]]


def need(cloth, v, direction, tri, normals, limit, gap=.002):
    """各三角形を丸ごと布の外に出す最小量。より大きく動いても同じ面の外にある。"""
    # まず上・奥・外の平面で分離できた三角形を除く。
    active = tri
    best = np.full(len(tri),np.inf)
    for n in normals:
        left = np.max(cloth@n)+gap-v@n
        speed = direction@n
        bound = np.zeros(len(v))
        np.divide(left,speed,out=bound,where=(left>0)&(speed>0))
        bound[left>limit*speed] = np.inf
        i,j,k = active.T
        best = np.minimum(best,np.maximum(np.maximum(bound[i],bound[j]),bound[k]))
        keep = best>0
        if not keep.any():
            return 0.
        if not keep.all():
            active,best = active[keep],best[keep]
    return float(best.max())


def feather(v,side):
    """羽の上部を固定し、下部を奥と外へ開く。回転の接線方向に沿わせる。"""
    sign = 1 if side=="L" else -1
    axis = np.array([-.7,sign*.714,0.])
    axis /= np.linalg.norm(axis)
    arm = v-[-.21,sign*.30,1.45]
    tangent = -arm[:,2:3]*axis
    tangent[:,2] = arm@axis
    return falloff(v[:,2],1.,1.23)[:,None]*tangent


LIMIT = .232
STEP = .006


def check_limit(skirt,tri,v,wing_tri,d,limit):
    """支持平面で覆われたひだの凹みは、上限とその手前で実際の面を調べる。"""
    mesh = Faces(np.vstack([tri,wing_tri+len(skirt)]),
                 np.repeat([0,1],[len(tri),len(wing_tri)]),[[0,1],[1,0]],threads=2)
    return all(not len(mesh.run(np.vstack([skirt,v+d*t]))["i"])
               for t in (limit,limit-.002,limit-.004))


def avoid(wing,side,cloth,poses,roots,cuts,pelvis,tri):
    """各姿勢で骨の重みを通した実際の移動方向を用いる。"""
    axis = feather(wing.part.V,side)
    normals = planes(side)
    required = []
    exact = []
    for f,((m,w),skirt,root) in enumerate(zip(poses,cloth,roots,strict=True)):
        inv = np.linalg.inv(root[:3,:3])
        rot = (wing.weights@m.reshape(len(m),12)).reshape(-1,3,4)[:,:,:3]
        d = np.einsum("nij,nj->ni",rot,axis)@inv.T
        v = (wing.vertices(m,w)-root[:3,3])@inv.T
        dist = need(skirt,v,d,wing.tri,normals@(inv@m[pelvis,:,:3]).T,LIMIT)
        if not np.isfinite(dist) or dist>LIMIT:
            if not check_limit(skirt,tri,v,wing.tri,d,LIMIT):
                raise ValueError(f"{side} {f}コマで羽先の移動が上限を超えます")
            dist = LIMIT
            exact.append(f)
        required.append(dist)
    curve = envelope(required,cuts,step=STEP,limit=LIMIT)
    name = PREFIX+side+".open"
    return {name:axis*LIMIT},{name:np.array(curve)/LIMIT},required,curve,exact


def validate(before,after,cuts,skin):
    result = summary(before,after,cuts)
    for wing in WINGS:
        pair = skin+"/"+wing
        for f,row in enumerate(after):
            if row.get(pair,{}).get("total",0)<1:
                raise ValueError(f"{f}コマで{wing}の取り付けが外れました")
            if row[pair]["candidates"]:
                raise ValueError(f"{f}コマで{wing}と肌の交差が深くなりました")
    for name,item in result.items():
        if not name.startswith(skin+"/") and item["total"]["after"]["total"]:
            raise ValueError(f"{name}の交差が残っています")
    return result


def mounted(mount, poses, skin, side, scale, rig):
    """同じ取り付けで拘束の強さを選ぶ。姿勢ごとに設定を切り替えない。"""
    wing = mount.pair.b
    for trial in range(2):
        if trial:
            # 回転の大きな動きでは交線をより強く追わせ、根元の厚みを少し抑える。
            b = mount.B
            mount.solve = np.linalg.solve(b.T@b+.001*np.eye(b.shape[1]),b.T)
            v = wing.part.V[mount.ids]*scale-mount.origin
            mount.rest = v+(mount.rest-v)*(.39/.34)
        delta,curves,peak = mount_keys(mount,poses,skin,side)
        if trial:
            return delta,curves,peak,trial
        # 補正キーを入れた場合の頂点を調べる。原本のキーを置き換えない。
        from copy import copy
        part = copy(wing.part)
        part.keys = part.keys|delta
        q = Surface(part,rig,scale)
        for f,((m,w),va) in enumerate(zip(poses,skin,strict=True)):
            vb = q.vertices(m,w|{k:float(t[f]) for k,t in curves.items()})
            _,hits,stats = mount.pair.evaluate(va,vb)
            if len(hits) or not stats["total"]:
                break
        else:
            return delta,curves,peak,trial


def solve(stage,plan,skirts,cuts):
    from .output_match import Frames
    frames = Frames(stage,plan)
    poses = [frames.pose(f) for f in range(plan.F)]
    parts = {s.part.name:s for s in frames.person}
    skin = parts[stage.base.face.name]
    body = [skin.vertices(*pose) for pose in poses]
    cloth = []
    offsets = np.cumsum([0]+[len(parts[k].part.V) for k in skirts])
    tri = np.vstack([parts[k].tri+a for k,a in zip(skirts,offsets[:-1])])
    for pose,root in zip(poses,plan.root,strict=True):
        v = np.vstack([parts[k].vertices(*pose) for k in skirts])
        cloth.append(((v-root[:3,3])@np.linalg.inv(root[:3,:3]).T).astype(np.float32))
    changes = {}
    for name in WINGS:
        q = parts[name]
        mount = Mount(skin,q,stage.scale)
        side = name[-1]
        delta,w,peak,trial = mounted(mount,poses,body,side,stage.scale,stage.rig)
        print(name,"取り付け",len(w),round(peak,3),"mm",flush=True)
        shift,mix,required,curve,exact = avoid(q,side,cloth,poses,plan.root,cuts,
                                              stage.rig.i["Pelvis"],tri)
        changes[name] = (delta|shift,w|mix,dict(mount_mm=peak,keys=len(w),refit=bool(trial),
                         required_mm=m_to_mm(required).tolist(),curve_mm=m_to_mm(curve).tolist(),
                         exact_frames=exact))
    return changes


def correct(stage,plan,*,proof=None):
    from . import shot_frames
    cuts = [int(a) for a,_ in shot_frames(plan.shots,plan.fps)]
    parts = stage.base.parts
    skirts = [k for k in parts if k.startswith("段") and k[1:].isdigit()]
    if not skirts or not all(k in parts for k in WINGS):
        raise ValueError("この場面には両翼とスカートが必要です")
    original = {k:parts[k].keys for k in WINGS}
    old = plan.w
    if any(k.startswith(PREFIX) for group in [old,*original.values()] for k in group):
        raise ValueError("背中の羽は補正済みです")
    changes = solve(stage,plan,skirts,cuts)
    before = inspect(stage,plan,skirts)
    try:
        plan.w = old.copy()
        for name,(delta,w,_) in changes.items():
            parts[name].keys = original[name]|delta
            plan.w.update(w)
        after = inspect(stage,plan,skirts)
        report = validate(before,after,cuts,stage.base.face.name)
        if proof is not None:
            comparison(stage,plan,skirts,proof,before)
    except BaseException:
        plan.w = old
        for name,keys0 in original.items():
            parts[name].keys = keys0
        raise
    return dict(cuts=cuts,skirts=skirts,before=before,after=after,summary=report,
                wings={k:v[2] for k,v in changes.items()},step_mm=m_to_mm(STEP),
                limit_mm=m_to_mm(LIMIT),depth_mm=.5,growth_mm=.1)


def comparison(stage,plan,skirts,out,before):
    """干渉数の最も多い姿勢で、画角と配色を固定して比較する。"""
    from PIL import Image, ImageDraw
    from .. import spec
    from ..core.geom import Material,make
    from ..core.render import Renderer,orbit,perspective
    from .output_match import Frames
    from .video import font
    def score(f):
        return sum(r["total"] for k,r in before[f].items() if k.split("/")[0] in skirts)
    f = max(range(plan.F),key=score)
    frames = Frames(stage,plan)
    m,w = frames.pose(f)
    old = {k:v for k,v in w.items() if not k.startswith(PREFIX)}
    data = spec.normalize({})
    renderer = Renderer()
    colors = [(1.,.44,.16),(.94,.24,.08),(.98,.72,.2),(.94,.32,.06)]
    parts = []
    for q in frames.person:
        name = q.part.name
        if name not in WINGS and name not in skirts:
            continue
        color = (.07,.46,.85) if name in WINGS else colors[skirts.index(name)%len(colors)]
        def model(weights):
            root = m[stage.rig.i["Pelvis"]]
            p = (q.vertices(m,weights)-root[:3,3])@np.linalg.inv(root[:3,:3]).T
            return p[:,[1,0,2]]*[1,-1,1]
        a,b = model(old),model(w)
        part = make(name,a,q.tri,[Material(name,color)],orient=False)
        parts.append((part,a,b))
    size = (360,364)
    for preset in ("toon","clay"):
        data["look"]["preset"] = preset
        sheet = Image.new("RGB",(1440,858),"#10192a")
        pen = ImageDraw.Draw(sheet)
        pen.text((16,10),f"背中の羽とスカート    ｜    {f} コマ    交差 {score(f)} 組 → 0 組",
                 font=font(23),fill="white")
        for row in range(2):
            for part,a,b in parts:
                renderer.add(part,V=b if row else a)
            for col,(yaw,label) in enumerate([(0,"正面"),(-48,"右斜め"),(-90,"右側"),(180,"後ろ")]):
                target = (0.,.04,.8)
                _,view = orbit(target,yaw,5.,3.95)
                image = renderer.frame(view,perspective(28,size[0]/size[1]),data["world"]["sky"],
                                       data["look"],size,focus=target,radius=1.,vignette=0.)
                x,y = col*360,49+row*404
                sheet.paste(Image.fromarray(image),(x,y))
                pen.text((x+15,y+369),("補正後" if row else "補正前")+"    "+label,
                         font=font(18),fill="#91e9c2" if row else "#ffd497")
        sheet.save(out/f"back_{preset}.png")
