"""NS09・11　トリム内の面から内向きに法線を延ばし最初の対向面までを測る。OCCT内はmm。"""
import numpy as np
from .kernel import explore, BRepAdaptor_Surface, bounds, gp_Pnt, gp_Pnt2d, gp_Vec, gp_Dir
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.BRepTools import BRepTools
from OCP.gp import gp_Lin
from OCP.IntCurvesFace import IntCurvesFace_ShapeIntersector
from OCP.TopAbs import TopAbs_IN, TopAbs_REVERSED


def point_normal(surface,face,u,v):
    p,a,b = gp_Pnt(),gp_Vec(),gp_Vec()
    surface.D1(u,v,p,a,b)
    n = a.Crossed(b)
    if n.Magnitude()<1.e-12:
        return p,None
    if face.Orientation()==TopAbs_REVERSED:
        n.Reverse()
    return p,n.Normalized()


def check_seams(faces,join='smooth'):
    """連続した開いた殻向け。鋭い折れ目を単純オフセットで潰さない。"""
    from OCP.BRepAdaptor import BRepAdaptor_Curve2d
    from .kernel import TopAbs_EDGE, TopoDS
    found = {}
    pairs = []
    for i,f in enumerate(faces):
        for raw in explore(f,TopAbs_EDGE):
            edge = TopoDS.Edge(raw)
            key = hash(edge)
            for j,other in found.get(key,()):
                if i==j or not edge.IsSame(other):
                    continue
                curves = [BRepAdaptor_Curve2d(e,faces[k]) for e,k in [(other,j),(edge,i)]]
                surfaces = [BRepAdaptor_Surface(faces[k]) for k in (j,i)]
                angle = 0.
                for t in np.linspace(curves[0].FirstParameter(),curves[0].LastParameter(),11)[1:-1]:
                    (p,a),(q,b) = [point_normal(s,faces[k],*c.Value(t).Coord())
                                   for s,c,k in zip(surfaces,curves,(j,i))]
                    if a is None or b is None or p.Distance(q)>1.e-5:
                        raise ValueError("継ぎ目で曲面の位置と法線を照合できません")
                    angle = max(angle,float(np.degrees(a.Angle(b))))
                if angle>.01 and join=="smooth":
                    raise ValueError(f"面{j}と{i}の継ぎ目で法線差 {angle:.6g} 度。滑らかに接続してください")
                pairs.append(dict(faces=[j,i],angle_deg=angle))
            found.setdefault(key,[]).append((i,edge))
    if len(pairs)<len(faces)-1:
        raise ValueError("全ての曲面の継ぎ目を確認できません")
    return pairs


def check_offset(face,offset):
    """オフセット中に主方向の長さ倍率 1 - offset*k が0を通らないか調べる。"""
    from scipy.linalg import eigvalsh
    surface = BRepAdaptor_Surface(face)
    u0,u1,v0,v1 = BRepTools.UVBounds_s(face)
    classifier = BRepClass_FaceClassifier()
    p,du,dv,duu,dvv,duv = gp_Pnt(),gp_Vec(),gp_Vec(),gp_Vec(),gp_Vec(),gp_Vec()
    low = np.inf
    count = 0
    for u in np.linspace(u0,u1,21):
        for v in np.linspace(v0,v1,21):
            classifier.Perform(face,gp_Pnt2d(u,v),1e-8)
            if classifier.State()!=TopAbs_IN:
                continue
            surface.D2(u,v,p,du,dv,duu,dvv,duv)
            n = du.Crossed(dv)
            if n.Magnitude()<=1e-12:
                raise ValueError("厚みの基準面に特異点があります")
            n.Normalize()
            if face.Orientation()==TopAbs_REVERSED:
                n.Reverse()
            metric = [[du.Dot(du),du.Dot(dv)],[du.Dot(dv),dv.Dot(dv)]]
            second = [[n.Dot(duu),n.Dot(duv)],[n.Dot(duv),n.Dot(dvv)]]
            k = eigvalsh(second,metric)
            factor = float((1-offset*k).min())
            if factor<=1.e-6:
                raise ValueError(f"厚みが曲率半径に達します。面上の位置 {p.Coord()} mm")
            low = min(low,factor)
            count += 1
    if not count:
        raise ValueError("トリム内で曲率を確認できません")
    return dict(samples=count,min_scale=low,offset_mm=offset)


def opposed_ids(x,n,backend):
    """各標本に対向する点の番号を返す。採否は後で元の立体上で検査する。"""
    x,n = [np.require(a,dtype=np.float64,requirements=["C","A"]) for a in (x,n)]
    if (x.ndim!=2 or x.shape[1]!=3 or x.shape!=n.shape or len(x)>1024
            or not np.isfinite(x).all() or not np.isfinite(n).all()):
        raise ValueError("曲面上の点または法線が不正です")
    result = np.full(len(x),-1,np.int32)
    if backend=="rust":
        from .edges import library
        import ctypes as ct
        try:
            fn = library().ns_opposed_v1
        except AttributeError as exc:
            raise RuntimeError("対向点探索には python engine/build_cad_edges.py で再ビルドしてください") from exc
        fn.argtypes = [ct.c_void_p,ct.c_void_p,ct.c_size_t,ct.c_void_p]
        fn.restype = ct.c_int32
        if fn(x.ctypes.data,n.ctypes.data,len(x),result.ctypes.data):
            raise RuntimeError("Rustの対向点探索に失敗しました")
        return result
    if backend!="numpy":
        raise ValueError("対向点探索はnumpyまたはrustです")
    i,j = np.nonzero(np.triu(n@n.T<-.55,1))
    d = x[j]-x[i]
    length = np.sqrt((d*d).sum(1))
    valid = ((length>1.e-6)&((d*n[i]).sum(1)<-.45*length)&((d*n[j]).sum(1)>.45*length))
    error = 2+((n[i]-n[j])*d).sum(1)/np.maximum(length,1.e-12)
    score = length*(1+4*error)
    best = np.full(len(x),np.inf)
    for k in np.flatnonzero(valid):
        for a,b in ((i[k],j[k]),(j[k],i[k])):
            if score[k]<best[a]:
                best[a],result[a] = score[k],b
    return result


def surface_pairs(surface,face,extended=False,backend="numpy"):
    """測線が反対側へ抜けない場合にも、対向する二つの面上の点を探す。"""
    kind = surface.GetType().name
    if kind in ("GeomAbs_Plane","GeomAbs_Cylinder","GeomAbs_Cone","GeomAbs_Sphere"):
        return []
    u,U,v,V = BRepTools.UVBounds_s(face)
    if kind=="GeomAbs_Torus":
        # トーラスの内側の赤道。切り取った範囲は後で実際の面との交点で確認する。
        if U-u<=np.pi:
            return []
        result = []
        for t in np.arange(np.ceil(v/np.pi),np.floor(V/np.pi)+1)*np.pi:
            for a in u+(U-u-np.pi)*np.array([.5,.25,.75,.125,.875]):
                b = a+np.pi
                result.append((surface.Value(a,t).Distance(surface.Value(b,t)),(a,t),(b,t)))
        return result

    # 自由曲面では法線の向きが反対で、互いの内側にある組を選ぶ。
    # 端点はトリムの外に出る場合があるので、最終判定を必ず立体上で行う。
    count = 24 if extended else 14
    grid = (np.arange(count)+.5)/count
    uv,xyz,normals = [],[],[]
    for a in u+(U-u)*grid:
        for b in v+(V-v)*grid:
            p,n = point_normal(surface,face,a,b)
            if n is not None:
                uv.append((a,b))
                xyz.append(p.Coord())
                normals.append(n.Coord())
    if len(uv)<2:
        return []
    x,n = np.asarray(xyz),np.asarray(normals)
    partners = opposed_ids(x,n,backend)
    pairs = sorted({(min(i,j),max(i,j)) for i,j in enumerate(partners.tolist()) if j>=0})
    result = []
    for i,j in pairs:
        d = x[j]-x[i]
        length = np.linalg.norm(d)
        score = length*(1+4*(2+(n[i]-n[j])@d/length))
        result.append((score,uv[i],uv[j]))
    return result


def folded_pairs(surface,points,limit,stationary=False,extended=False):
    """同じ面上で両端のUVを動かし、共通法線または局所最小を探す。"""
    from scipy.optimize import minimize,least_squares
    u,U,v,V = (surface.FirstUParameter(),surface.LastUParameter(),
               surface.FirstVParameter(),surface.LastVParameter())
    origin,span = np.array([u,v]),np.array([U-u,V-v])
    if not points or np.any(span<=0):
        return
    def evaluate(x):
        p,du,dv = gp_Pnt(),gp_Vec(),gp_Vec()
        surface.D1(*(origin+x*span),p,du,dv)
        return np.array(p.Coord()),np.array([du.Coord(),dv.Coord()])*span[:,None]
    def objective(x):
        a,da = evaluate(x[:2])
        b,db = evaluate(x[2:])
        d = a-b
        return .5*(d@d),np.r_[da@d,-db@d]
    def residual(x):
        a,da = evaluate(x[:2])
        b,db = evaluate(x[2:])
        tangents = np.vstack([da,db])
        scale = np.linalg.norm(tangents,axis=1)*np.linalg.norm(a-b)
        return (tangents@(a-b))/np.maximum(scale,1.e-20)
    seen = []
    for _,a,b in sorted(points,key=lambda row:row[0]):
        x = np.clip((np.array([a,b])-origin)/span,0.,1.)
        if any(min(np.max(abs(x-y)),np.max(abs(x[::-1]-y)))<(.035 if extended else .09) for y in seen):
            continue
        if len(seen)>=(64 if extended else 16):
            break
        seen.append(x)
        # 最も離れた軸で領域を分け、同じ点へ収束する自明な解を除く。
        k = int(np.argmax(abs(x[1]-x[0])))
        if x[0,k]>x[1,k]:
            x = x[::-1]
        split = x[:,k].mean()
        gap = .02*(x[1,k]-x[0,k])
        bounds = [(0.,1.)]*4
        bounds[k],bounds[k+2] = (0.,split-gap),(split+gap,1.)
        if stationary:
            # くびれの直径は軸方向では最小、周方向では最大。距離の最小化だけでは短い弦に潰れる。
            opt = least_squares(residual,x.ravel(),bounds=np.asarray(bounds).T,max_nfev=32,
                                ftol=1.e-12,xtol=1.e-12,gtol=1.e-10)
            if np.max(abs(opt.fun))>1.e-5:
                continue
        else:
            opt = minimize(objective,x.ravel(),jac=True,bounds=bounds,method="L-BFGS-B",
                           options=dict(maxiter=60,gtol=1.e-10,ftol=1.e-14))
        p,_ = evaluate(opt.x[:2])
        q,_ = evaluate(opt.x[2:])
        if 1.e-6<np.linalg.norm(q-p)<limit:
            yield p,q


def extra_grid(surface,lo,hi,axis,base):
    """整数倍で一致しない格子と各ノット区間。短い区間も独立に調べる。"""
    knots = [lo,hi]
    if surface.GetType().name=="GeomAbs_BSplineSurface":
        spline = surface.BSpline()
        count,value = ((spline.NbUKnots,spline.UKnot) if axis==0 else (spline.NbVKnots,spline.VKnot))
        knots += [value(i) for i in range(1,count()+1) if lo<value(i)<hi]
    knots = np.unique(knots)
    count = min(37,2*len(base)+1)
    uniform = lo+(hi-lo)*(np.arange(count)+.5)/count
    spans = np.diff(knots)
    parameters = np.unique(np.r_[knots[1:-1],uniform,
                                 *(knots[:-1]+f*spans for f in (.25,.5,.75))])
    # 大量のノットを持つ取り込み面でも処理量を制限し、省いた点数を残す。
    skipped = max(0,len(parameters)-81)
    if skipped:
        parameters = parameters[np.linspace(0,len(parameters)-1,81,dtype=int)]
    return np.unique(np.r_[base,parameters]),skipped


def refine_opposed(a,b,rows,limit):
    """共有辺への最短距離は常に0。各面の内部で対向する点を探す。"""
    from scipy.optimize import least_squares
    limits = np.array([[s.FirstUParameter(),s.FirstVParameter(),s.LastUParameter(),s.LastVParameter()]
                       for s in (a,b)])
    origin,span = limits[:,:2],limits[:,2:]-limits[:,:2]
    if np.any(span<=0):
        return
    def points(x):
        for s,uv in zip((a,b),origin+x.reshape(2,2)*span):
            p,du,dv = gp_Pnt(),gp_Vec(),gp_Vec()
            s.D1(*uv,p,du,dv)
            yield np.array(p.Coord()),np.array([du.Coord(),dv.Coord()])
    def residual(x):
        (p,da),(q,db) = points(x)
        derivatives = np.vstack((da,db))
        scale = np.linalg.norm(derivatives,axis=1)*np.linalg.norm(p-q)
        return (derivatives@(p-q))/np.maximum(scale,1.e-20)
    seen = []
    for _,uv in sorted(rows,key=lambda r:r[0]):
        x = np.clip((np.asarray(uv)-origin)/span,0.,1.).ravel()
        if any(np.max(abs(x-y))<.06 for y in seen):
            continue
        if len(seen)>=12:
            break
        seen.append(x)
        opt = least_squares(residual,x,bounds=(0.,1.),max_nfev=30,gtol=1.e-10)
        if max(abs(opt.fun))<1.e-5:
            (p,_),(q,_) = points(opt.x)
            if 1.e-6<np.linalg.norm(p-q)<limit:
                yield p,q


def local_minima(shape,faces,surfaces,ray,limit,seeds,opposed,extended,backend):
    """非隣接面の近接位置を探す。距離だけでは空洞・別部品のすき間も拾う。"""
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.BRepClass3d import BRepClass3d_SolidClassifier
    from .kernel import TopAbs_EDGE
    boxes = np.array([bounds(f) for f in faces])
    edges = [list(explore(f,TopAbs_EDGE)) for f in faces]
    result = dict(pairs=0,confirmed=0,same_face_trials=0,same_face_hits=0,unresolved=[],search_mm=float(limit))
    inside = BRepClass3d_SolidClassifier(shape)
    candidates = []
    def confirm(i,j,p,q):
        n = (q-p)/np.linalg.norm(q-p)
        # 極値が端にある場合、同じ法線方向のまま少し内側から測り直す。
        a = np.cross(n,np.eye(3)[np.argmin(abs(n))])
        a /= np.linalg.norm(a)
        b = np.cross(a,n)
        shifts = (np.zeros(3),a,-a,b,-b,a+b,a-b,b-a,-a-b)
        for shift in (shifts[:1] if i==j else shifts):
            mid = (p+q)/2+shift*min(1.e-3,np.linalg.norm(q-p)*.02)
            ray.Perform(gp_Lin(gp_Pnt(*mid),gp_Dir(*n)),-limit,limit)
            if not ray.IsDone():
                continue
            hits = sorted((ray.WParameter(h),h) for h in range(1,ray.NbPnt()+1))
            left = [h for h in hits if h[0]<0]
            right = [h for h in hits if h[0]>0]
            if not left or not right:
                continue
            (t0,l),(t1,r) = left[-1],right[0]
            if not (ray.Face(l).IsSame(faces[i]) and ray.Face(r).IsSame(faces[j])):
                continue
            if ray.State(l)!=TopAbs_IN or ray.State(r)!=TopAbs_IN:
                continue
            def alignment(index,h):
                _,normal = point_normal(surfaces[index],faces[index],ray.UParameter(h),ray.VParameter(h))
                return 0. if normal is None else np.dot(n,normal.Coord())
            if alignment(i,l)>-.985 or alignment(j,r)<.985:
                continue
            # 微小な自由曲面の内外判定は高コスト。対向面が確定した測線だけを判定する。
            inside.Perform(gp_Pnt(*mid),1.e-7)
            if inside.State()!=TopAbs_IN:
                continue
            candidates.append((t1-t0,i,j,ray.Pnt(l).Coord(),ray.Pnt(r).Coord()))
            result["confirmed"] += 1
            return True

    for i,(low,high) in enumerate(boxes):
        gaps = np.maximum(boxes[:i,0]-high,low-boxes[:i,1])
        for j in np.flatnonzero(np.linalg.norm(gaps.clip(min=0),axis=1)<limit).tolist():
            if any(a.IsSame(b) for a in edges[i] for b in edges[j]):
                continue
            result["pairs"] += 1
            ex = BRepExtrema_DistShapeShape(faces[i],faces[j])
            if not ex.IsDone():
                result["unresolved"].append([i,j])
                continue
            if not 1.e-6<ex.Value()<limit:
                continue
            for k in range(1,ex.NbSolution()+1):
                p = np.array(ex.PointOnShape1(k).Coord())
                q = np.array(ex.PointOnShape2(k).Coord())
                confirm(i,j,p,q)
    result.update(normal_seeds=sum(map(len,seeds.values())),surface_seeds=0,surface_hits=0)
    for i,surface in enumerate(surfaces):
        points = surface_pairs(surface,faces[i],extended,backend)
        result["surface_seeds"] += len(points)
        for p,q in folded_pairs(surface,points,limit,stationary=True,extended=extended):
            result["same_face_trials"] += 1
            if confirm(i,i,p,q):
                result["same_face_hits"] += 1
                result["surface_hits"] += 1
        for p,q in folded_pairs(surface,seeds.get(i,[]),limit,extended=extended):
            result["same_face_trials"] += 1
            if confirm(i,i,p,q):
                result["same_face_hits"] += 1
    if extended:
        result.update(adjacent_pairs=0,opposed_hits=0,opposed_pairs=len(opposed))
        for (i,j),rows in opposed.items():
            if any(a.IsSame(b) for a in edges[i] for b in edges[j]):
                result["adjacent_pairs"] += 1
            for p,q in refine_opposed(surfaces[i],surfaces[j],rows,limit):
                if confirm(i,j,p,q):
                    result["opposed_hits"] += 1
    return result,candidates


def probe(shape,samples,required,search="standard",backend="numpy"):
    """厚みの最小観測点と面番号を返す。斜めにかする角・接線は除く。"""
    # 微小な立体ではOCCTの絶対許容差に近づき、面間の極値が大量に重複する。
    # 検査用の複製だけを中心まわりで拡大し、出力と合否判定を元のmmに戻す。
    box = bounds(shape)
    extent = np.max(box[1]-box[0])
    factor = 1.
    center = box.mean(axis=0)
    if 0<extent<.1:
        from OCP.gp import gp_Trsf
        from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
        factor = 1./extent
        tr = gp_Trsf()
        tr.SetScale(gp_Pnt(*center),factor)
        transform = BRepBuilderAPI_Transform(shape,tr,True)
        enlarged = transform.Shape()
        original = list(explore(shape))
        expanded = list(explore(enlarged))
        if len(original)!=len(expanded) or any(not transform.ModifiedShape(f).IsSame(g)
                                                  for f,g in zip(original,expanded)):
            raise ValueError("拡大した検査形状の面を対応付けられません")
        shape = enlarged
    if search not in ("standard","extended"):
        raise ValueError("肉厚の探索はstandardかextendedです")
    info = measure(shape,samples,required*factor,search=="extended",backend)
    info["pair_backend"] = backend
    info["search"] = search
    if factor!=1.:
        for key in ("minimum_mm","grid_minimum_mm"):
            if info[key] is not None:
                info[key] /= factor
        for key in ("points_mm","lines_mm"):
            info[key] = (center+(np.asarray(info[key])-center)/factor).tolist()
        info["local"]["search_mm"] /= factor
        info["required_mm"] = required
        info["probe_scale"] = float(factor)
    if info["minimum_mm"] < required-1.e-5:
        raise ValueError(f'肉厚不足 {info["minimum_mm"]:.6g} mm < {required:g} mm、面{info["faces"]}、位置{info["points_mm"][0]}')
    return info


def measure(shape,samples,required,extended=False,backend="numpy"):
    ray = IntCurvesFace_ShapeIntersector()
    ray.Load(shape,1e-7)
    check = BRepClass_FaceClassifier()
    faces = list(explore(shape))
    surfaces = [BRepAdaptor_Surface(f) for f in faces]
    hi = np.linalg.norm(np.subtract(*bounds(shape)))+1.
    distances = []
    gauges = []
    seeds,opposed = {},{}
    grid_min,skipped,added = None,0,0
    best = None
    hits = []
    grid = (np.arange(samples)+.5)/samples
    grid = np.unique(np.r_[grid,.01,.25,.5,.75,.99])
    for i,(face,surface) in enumerate(zip(faces,surfaces)):
        u0,u1,v0,v1 = BRepTools.UVBounds_s(face)
        start = len(distances)
        base_u,base_v = u0+(u1-u0)*grid,v0+(v1-v0)*grid
        points = ((u,v,True) for u in base_u for v in base_v)
        if extended:
            us,a = extra_grid(surface,u0,u1,0,base_u)
            vs,b = extra_grid(surface,v0,v1,1,base_v)
            skipped += a+b
            old_u,old_v = set(base_u),set(base_v)
            points = ((u,v,u in old_u and v in old_v) for u in us for v in vs)
        for u,v,baseline in points:
            check.Perform(face,gp_Pnt2d(u,v),1e-8)
            if check.State()!=TopAbs_IN:
                continue
            p,n = point_normal(surface,face,u,v)
            if n is None:
                continue
            ray.Perform(gp_Lin(p,gp_Dir(n.Reversed())),1.e-6,hi)
            if not ray.IsDone():
                raise ValueError(f"面{i}の肉厚検査に失敗しました")
            if not ray.NbPnt():
                continue
            k = min(range(1,ray.NbPnt()+1),key=ray.WParameter)
            other = ray.Face(k)
            j = next(j for j,f in enumerate(faces) if f.IsSame(other))
            _,nout = point_normal(surfaces[j],other,ray.UParameter(k),ray.VParameter(k))
            if nout is None or n.Dot(nout)>-.5:
                continue
            d = ray.WParameter(k)
            if baseline:
                grid_min = d if grid_min is None else min(grid_min,d)
            else:
                added += 1
            if extended and i!=j and (surface.GetType().name=="GeomAbs_BSplineSurface"
                                      or surfaces[j].GetType().name=="GeomAbs_BSplineSurface"):
                coords = [(u,v),(ray.UParameter(k),ray.VParameter(k))]
                pair = min(i,j),max(i,j)
                opposed.setdefault(pair,[]).append((d,coords if i<j else coords[::-1]))
            if i==j and surface.GetType().name not in ("GeomAbs_Cylinder","GeomAbs_Sphere"):
                seeds.setdefault(i,[]).append((d,(u,v),(ray.UParameter(k),ray.VParameter(k))))
            distances.append(d)
            if n.Dot(nout)<-.985:
                gauges.append((d,i,j,p.Coord(),ray.Pnt(k).Coord()))
            if best is None or d<best["minimum_mm"]:
                best = dict(minimum_mm=d,faces=[i,j],points_mm=[p.Coord(),ray.Pnt(k).Coord()])
        hits.append(len(distances)-start)
    limit = best["minimum_mm"] if best else required*2
    local,extra = local_minima(shape,faces,surfaces,ray,limit,seeds,opposed,extended,backend)
    if extended:
        local.update(extra_hits=added,skipped_parameters=skipped)
    for d,i,j,p,q in extra:
        gauges.append((d,i,j,p,q))
        if best is None or d<best["minimum_mm"]:
            best = dict(minimum_mm=d,faces=[i,j],points_mm=[p,q])
    if best is None:
        raise ValueError("対向面が見つからず肉厚を確認できません")
    # 同じ壁の中でも曲がった所を残し、報告用の測線数を抑える。
    gauges = [g for g in gauges if g[0]<=1.5*best["minimum_mm"]]
    keep = {}
    for k,g in enumerate(gauges):
        if g[1:3] not in keep or g[0]<gauges[keep[g[1:3]]][0]:
            keep[g[1:3]] = k
    ids = set(keep.values())
    if gauges:
        ids.update(np.linspace(0,len(gauges)-1,min(len(gauges),192),dtype=int))
    lines = [g[3:] for k,g in enumerate(gauges) if k in ids]
    # 最小位置が斜めの対向面にあっても、分割前後の比較から外さない。
    if not any(all(np.array_equal(a,b) for a,b in zip(line,best["points_mm"])) for line in lines):
        lines.append(best["points_mm"])
    return dict(**best,grid_minimum_mm=grid_min,local=local,required_mm=required,rays=len(distances),hits_by_face=hits,lines_mm=lines,
                unmeasured_faces=[i for i,n in enumerate(hits) if not n],scope="normal_samples_and_face_pairs")
