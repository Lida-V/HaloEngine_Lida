# Copyright (c) 2026 Lida
"""映像で露出した交線を短くする。頂点の移動案を本番カメラと周囲の面で比較する。"""
from copy import copy
import numpy as np
from .cloth_patch import Patch,history,recipe
from .core.coords import mm_to_m,m_to_mm
from .modeling.clearance import tip_offsets
from .quality.cross import crossing,EPS
from .model_crossings import hits,exposure,intervals
from .film.output_match import Scene


def directions(limit):
    k = np.arange(1,385)[:,None]
    x = 2*((k*np.sqrt([2.,3.,5.]))%1.)-1
    unit = x/np.linalg.norm(x,axis=1)[:,None]
    return np.vstack([unit*(limit/s) for s in (1,2,4,8,16,32)])


def proposals(patch,slot):
    """共有点では全方向、自由端では辺へ寄せる移動も試す。"""
    rest = patch.frame(-1)
    rows,cols = np.where(rest.ix==slot)
    d = directions(patch.limit)
    if len(rows)==1:
        t = rest.v[rows[0]]
        e,p = np.delete(t,cols[0],axis=0),t[cols[0]]
        d = np.vstack([d,tip_offsets(e,p,patch.limit)[::4]])
    return d


def screen_geometry(w,slot,d,targets,floor):
    """同じ点を動かす案を一括で検査。今回動かない面との新規交差も除く。"""
    rows,cols = np.where(w.ix==slot)
    if len(set(rows))!=len(rows):
        return np.zeros(len(d),bool),{}
    keep = np.ones(len(d),bool)
    lengths = {}
    lo,hi = w.v.min(1),w.v.max(1)
    for i,c in zip(rows,cols):
        ids = np.flatnonzero(keep)
        if not len(ids):
            break
        tri = w.v[i]
        v = np.broadcast_to(tri,(len(ids),3,3)).copy()
        v[:,c] += d[ids]@w.R[i,c].T
        n = np.cross(tri[1]-tri[0],tri[2]-tri[0])
        keep[ids] &= np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0])@n >= floor*(n@n)
        near = np.flatnonzero(((lo<=v.max((0,1)))&(hi>=v.min((0,1)))).all(1))
        # 共有辺のある面を含めた自己交差は、候補を絞った後で元の論理IDを使って再検査。
        near = np.setdiff1d(near,rows)
        h = crossing(w.v.reshape(-1,3),w.faces[near],v.reshape(-1,3),np.arange(3*len(v)).reshape(-1,3))
        other = near[h["i"]]
        for k in np.unique(other):
            pair = tuple(sorted((w.names[i],w.names[k])))
            take = other==k
            ix = ids[h["j"][take]]
            if pair not in w.before:
                keep[ix] = False
            elif pair in targets:
                lengths.setdefault(pair,np.zeros(len(d)))[ix] = h["length"][take]
    return keep,lengths


def shortlist(patch,slot,seen):
    name = patch.keys[slot][1]
    w = patch.frame(-1)
    faces = {w.names[i] for i in np.where(w.ix==slot)[0]}
    targets = {t for t in patch.targets if t[1] in faces}
    floor = .2 if len(faces)==1 else .5
    d = proposals(patch,slot)
    # 各組の露出区間から代表姿勢を選ぶ。最終選択では全コマを再評価する。
    sample = sorted({seen[t][len(seen[t])//2] for t in targets})
    score = np.zeros(len(d))
    cleared = np.zeros(len(d),int)
    for f in [-1,*sample]:
        w = patch.frame(f)
        keep,values = screen_geometry(w,slot,d,targets,floor)
        if not keep.any():
            return []
        for t in sorted(targets):
            if f>=0 and f not in seen[t]:
                continue
            length = values.get(t,np.zeros(len(d)))
            old = w.lengths.get(t,0.)
            if f<0:
                cleared += length==0
            # 過度な伸びを避け、見えていた時間の長い交線を優先する。
            score += (length-old+3*np.maximum(length-old,0.))*len(seen[t])
        d,score,cleared = d[keep],score[keep],cleared[keep]
        if len(d)>160:
            best = np.lexsort((score,-cleared))[:80]
            ix = np.union1d(best,np.argsort(score,kind="stable")[:80])
            d,score,cleared = d[ix],score[ix],cleared[ix]
    candidates = []
    for i in np.lexsort((score,-cleared)):
        if not cleared[i] and score[i]>=0:
            continue
        if any(np.linalg.norm(d[i]-v)<patch.limit*.035 for v in candidates):
            continue
        candidates.append(d[i])
        if len(candidates)==5:
            break
    # 長い移動が周辺の面を露出させることがあるので、同方向の小さな移動も試す。
    if candidates:
        candidates.extend([candidates[0]*s for s in (.25,.0625)])
    return [(name,v) for v in candidates]


class Camera:
    """各コマで変わらない遮蔽物の探索木を候補間で共用する。"""
    def __init__(self,patch):
        from .core.geom import Tree
        self.tree = Tree
        self.scene = Scene(patch.frames)
        self.offset = self.scene.offset[patch.pair[1]]
        moved = np.zeros(sum(len(q.part.V) for q in patch.frames.person)+
                         sum(len(p.V) for p in patch.frames.moving),bool)
        moved[self.offset+np.flatnonzero(patch.idx[1]>=0)] = True
        self.changed = moved[self.scene.tri].any(1)

    def update(self,f):
        s = self.scene
        s.update(f)
        self.view,self.proj = s.view,s.proj
        keep = ~self.changed & (s.behind | ((s.low<=1)&(s.high>=-1)).all(1))
        self.static = self.tree(s.V,s.tri[keep]) if keep.any() else None

    def first(self,eye,d,lo,hi,far):
        s = self.scene
        dist = np.full(len(d),np.inf)
        if self.changed.any():
            tree = self.tree(s.V,s.tri[self.changed])
            dist = tree.ray(eye,d)[0]
        for other in (self.static,s.back):
            if other is not None:
                dist = np.minimum(dist,other.ray(eye,d)[0])
        return dist,None,None


def observed(camera,y,pairs,h):
    camera.scene.V[camera.offset:camera.offset+len(y)] = y
    labels = exposure(camera,h,range(len(pairs)))
    return {pairs[i] for i,label in labels.items() if label=="visible"}


def updated(a,b,x,y,faces,before,base):
    # 交線の端点は動かした面だけ引き直す。遮蔽の検査は元からある全組に掛ける。
    keep = np.array([j not in faces for _,j in before],bool)
    pick = np.isin(b.faces,list(faces))
    side = copy(b)
    side.faces,side.tri = b.faces[pick],b.tri[pick]
    changed,h = hits(a,side,x,y)
    keys = [t for t,k in zip(before,keep) if k]+changed
    return keys,{k:np.concatenate([base[k][keep],h[k]]) for k in ("p0","p1","flat","length")}


def trial(patch,offsets):
    b = copy(patch.parts[1])
    b.part = copy(b.part)
    b.part.V = b.part.V.copy()
    delta = patch.initial.copy()
    for key,v in offsets:
        slot = patch.keys.index((patch.pair[1],key))
        b.part.V[patch.idx[1]==slot] += v/patch.frames.stage.scale
        delta[slot] = v
    slots = np.flatnonzero(delta.any(1))
    moving = np.isin(patch.idx[1][b.tri],slots).any(1)
    return dict(b=b,delta=delta,faces=set(b.faces[moving].tolist()),slots=slots,
                seen=set(),removed=set(),length={},reason=None,
                ids=[key for key,v in offsets],offsets=offsets,minimum=1.)


def validate(w,f,item,y,indices,triangles,free):
    v = w.v.copy()
    v[indices] = y[triangles]
    area = (w.normal*w.normal).sum(1)
    projected = (w.normals(v)*w.normal).sum(1)
    floor = np.where(np.isin(w.ix[w.active],[k for k in item["slots"] if k in free]).any(1),.2,.5)
    if np.any(projected<area*floor):
        return "area"
    ratio = projected[area>0]/area[area>0]
    item["minimum"] = min(item["minimum"],float(ratio.min(initial=1.)))
    # 動いた三角形だけを周辺へ当てる。これらの面の自己交差も含む。
    moving = np.isin(w.ix,item["slots"]).any(1)
    h = crossing(v.reshape(-1,3),w.faces,GA=w.groups,labelA=-moving.astype(int))
    pairs = {tuple(sorted((w.names[i],w.names[j]))) for i,j in zip(h["i"],h["j"])}
    if pairs-w.before:
        return "new_contact"
    if f<0:
        item["removed"] = {t for t in w.before-pairs if t[0][0]==0 and t[1][0]==1 and t[1][1] in item["faces"]}
    elif item["removed"] & pairs:
        return "returned"
    return None


def compare(patch,seen,expected,options,*,preserve=False):
    """同じ面の組・コマで新規露出を検査。露出が消えても元のコマで交線を測る。"""
    a,b = patch.parts[:2]
    camera = Camera(patch)
    reference = {}
    frames = patch.frames
    free = set() if preserve else {i for i in np.unique(patch.idx[1]) if i>=0 and
            np.count_nonzero((patch.idx[1][b.tri]==i).any(1))==1}
    queue = [trial(patch,offsets) for offsets in options]
    first = sorted({i for fs in seen.values() for i in (min(fs),max(fs),fs[len(fs)//2])})
    for f in [-1,*first,*(i for i in range(frames.plan.F) if i not in first)]:
        active = [item for item in queue if not item["reason"]]
        if not active:
            break
        w = patch.frame(f)
        indices = np.array([i for i,(side,j) in enumerate(w.names) if side==1])
        triangles = b.part.T[[w.names[i][1] for i in indices]]
        if f>=0:
            pose = frames.pose(f)
            x,original = a.vertices(*pose),b.vertices(*pose)
            before,base = hits(a,b,x,original)
            camera.update(f)
            if observed(camera,original,before,base)!=expected[f]:
                raise ValueError(f"{f}コマ目の基準の露出が一致しません")
            reference.update({(f,t):value for t,value in zip(before,base["length"]) if f in seen.get(t,())})
        for item in active:
            q = item["b"]
            y = q.part.V*frames.stage.scale if f<0 else q.vertices(*pose)
            item["reason"] = validate(w,f,item,y,indices,triangles,free)
            if item["reason"] or f<0:
                continue
            pairs,h = updated(a,q,x,y,item["faces"],before,base)
            if set(pairs)-set(before) or any(((0,i),(1,j)) in item["removed"] for i,j in pairs):
                item["reason"] = "changed_contact"
                continue
            visible = observed(camera,y,pairs,h)
            if visible-expected[f]:
                item.update(reason="new_exposure",frame=f,added=sorted(visible-expected[f]))
                continue
            item["seen"].update((f,t) for t in visible if t in seen)
            item["length"].update({(f,t):v for t,v in zip(pairs,h["length"]) if f in seen.get(t,())})
    return queue,reference

def rank(item,seen,ref):
    # 見えていたコマを固定して交線長を比較。別の組を長くして帳尻を合わせない。
    log = dict(ids=item["ids"],reason=item["reason"],min_area=item["minimum"])
    if item["reason"]:
        if "added" in item:
            log.update(frame=item["frame"],added=item["added"])
        return log
    rows = []
    for t,frames in sorted(seen.items()):
        after = [f for f in frames if (f,t) in item["seen"]]
        old = sum(ref[f,t] for f in frames)
        new = sum(item["length"].get((f,t),0.) for f in frames)
        rows.append(dict(triangles=t,before=intervals(frames),after=intervals(after),
                         before_mm=float(m_to_mm(old)),after_mm=float(m_to_mm(new))))
    before = sum(row["before_mm"] for row in rows)
    after = sum(row["after_mm"] for row in rows)
    count = sum(bool(row["after"]) for row in rows)
    log.update(visible=count,exposure=len(item["seen"]),length_mm=after)
    if any(row["after_mm"]-row["before_mm"]>float(m_to_mm(EPS)) for row in rows):
        log["reason"] = "longer"
    elif before-after<=float(m_to_mm(EPS)):
        log["reason"] = "no_gain"
    else:
        item["rows"] = rows
        item["score"] = (count,len(item["seen"]),after,float(np.linalg.norm(item["delta"])))
    return log


def coupled(patch,contacts):
    """各組が見える代表姿勢で交線長を微分し、同じ面の複数点を一緒に動かす。"""
    from scipy.optimize import linprog
    keys = [i for i,(part,key) in enumerate(patch.keys) if part==patch.pair[1]]
    targets = sorted(contacts)
    h = mm_to_m(.002)
    grad = np.zeros((len(targets),len(keys),3))
    support = {}
    for k,(a,b) in enumerate(targets):
        frames = contacts[a,b]
        w = patch.frame(frames[len(frames)//2])
        i,j = w.lookup[a],w.lookup[b]
        slots = w.ix[j]
        support[b] = sorted({keys.index(int(slot)) for slot in slots})
        # 3頂点×3成分の両側差分を一度に評価する。
        v = np.broadcast_to(w.v[j],(18,3,3)).copy()
        for corner,slot in enumerate(slots):
            delta = h*w.R[j,corner].T
            v[3*corner:3*corner+3,corner] += delta
            v[9+3*corner:12+3*corner,corner] -= delta
        hit = crossing(w.v[i],np.array([[0,1,2]]),v.reshape(-1,3),np.arange(54).reshape(-1,3))
        lengths = np.zeros(18)
        lengths[hit["j"]] = hit["length"]
        for c,slot in enumerate(slots):
            grad[k,keys.index(int(slot))] += (lengths[:9]-lengths[9:]).reshape(3,3)[c]/(2*h)

    moves = []
    choices = [*support.items(),(None,list(range(len(keys))))]
    # 多数の交線が重なる面では、周囲への波及を避けるため1点または1辺を固定した解も比較。
    for face,cols in support.items():
        if sum(t[1]==face for t in targets)>1:
            choices.extend((face,[i]) for i in cols)
            choices.extend((face,[i for i in cols if i!=j]) for j in cols)
    unique = set()
    for face,cols in choices:
        g = grad[:,cols].reshape(len(targets),-1)
        cost = np.array([len(contacts[t]) if face in (None,t[1]) else 0 for t in targets])@g
        if not np.any(cost):
            continue
        # 変位量にも小さな費用をつけ、目的に無関係な頂点を動かさない。
        result = linprog(np.r_[cost,-cost]+np.max(abs(cost))*.001,
                         A_ub=np.c_[g,-g],b_ub=np.zeros(len(targets)),bounds=(0.,1.))
        if not result.success or result.fun>=0:
            continue
        v = (result.x[:len(cost)]-result.x[len(cost):]).reshape(-1,3)
        v /= np.linalg.norm(v,axis=1).max()
        direction = tuple((c,*vec.round(8)) for c,vec in zip(cols,v) if np.linalg.norm(vec)>1.e-9)
        if direction in unique:
            continue
        unique.add(direction)
        for step in (1.,.25,.0625,.015625,.00390625):
            moves.append([(patch.keys[keys[c]][1],vec*patch.limit*step)
                          for c,vec in zip(cols,v) if np.linalg.norm(vec)>1.e-9])
    return moves


def suggest(stage,plan,pair,report,limit_mm,*,preserve=False):
    if not np.isfinite(limit_mm) or limit_mm<=0 or len(report["frames"])!=plan.F:
        raise ValueError("正の移動上限と全コマの検査結果が必要です")
    spec = history(stage,pair)
    seen = {tuple(row["triangles"]):[f for start,end in row["visible"] for f in range(start,end+1)]
            for group in report["rest_regions"] for row in group["pairs"] if row.get("visible")}
    result = dict(mode="camera",visible=len(seen),exposure=sum(map(len,seen.values())),
                  attempts=[],steps=[],removed=[],removed_visible=[],max_mm=0.)
    if not seen:
        return dict(result,reason="no_visible_contacts")
    expected = [{t for t,fs in seen.items() if f in fs}|set(map(tuple,row["visible_triangles"]))
                for f,row in enumerate(report["frames"])]
    patch = Patch(stage,plan,pair,sorted(seen),mm_to_m(limit_mm))
    contacts = {((0,a),(1,b)):fs for (a,b),fs in seen.items()}
    if preserve:
        result.update(mode="camera_folds",area_floor=.5)
        options = coupled(patch,contacts)
    else:
        options = [[move] for i,(part,key) in enumerate(patch.keys) if part==pair[1]
                   for move in shortlist(patch,i,contacts)]

    def evaluate(candidates):
        queue,ref = compare(patch,seen,expected,candidates,preserve=preserve)
        for item in queue:
            result["attempts"].append(rank(item,seen,ref))
        return sorted((item for item in queue if "score" in item),key=lambda q:q["score"])

    good = evaluate(options)
    if not good:
        return dict(result,reason="no_improvement")
    best = good[0]
    combined = []
    used = set()
    for item in good:
        faces = item["faces"]
        if used & faces:
            continue
        used.update(faces)
        combined.append(item["offsets"])
    if len(combined)>1:
        # 個別案が通っても、同時に動かすと遮蔽や自己交差が変わるため組み直して検査。
        good.extend(evaluate([sum(combined[:n],[]) for n in range(len(combined),1,-1)]))
        best = min(good,key=lambda item:item["score"])
    result.update(after_visible=best["score"][0],after_exposure=best["score"][1],
                  min_area=best["minimum"],pairs=best["rows"])
    return recipe(stage,patch,spec,result,best["delta"],best["removed"])
