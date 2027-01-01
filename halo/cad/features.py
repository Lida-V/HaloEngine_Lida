"""断面列、軌道の検査。OCCTの初期化前にも実行できる。"""
import numpy as np
from scipy.spatial import cKDTree


def spline_loop(row):
    """2次元有理曲線。座標は入力の単位（断面寸法またはUV）のまま。"""
    from .design import fields
    from .nurbs import Curve, homogeneous, numeric, period
    fields(row,"points degree knots","weights periodic")
    p = numeric(row["points"])
    if p.ndim!=2 or p.shape[1]!=2 or len(p)<3:
        raise ValueError("境界には2次元の制御点が3個以上必要です")
    h = homogeneous(np.c_[p,np.zeros(len(p))],row.get("weights"))
    t,k = row["knots"],row["degree"]
    if type(row.get("periodic",False)) is not bool:
        raise ValueError("周期指定は真偽値です")
    if row.get("periodic"):
        h,t = period(h,t,k)
    elif not np.array_equal(p[0],p[-1]):
        raise ValueError("曲線境界を始点で閉じてください")
    return Curve(h,t,k)


def loop_points(loop):
    """向き・接近の事前検査。立体化時は標本を結ばず元の曲線を使う。"""
    from .nurbs import numeric
    if isinstance(loop,dict):
        c = spline_loop(loop)
        knots = np.unique(c.knots)
        t = np.unique(np.linspace(knots[:-1],knots[1:],33))
        pts = c.evaluate(t)[0][:,:2]
    else:
        pts = numeric(loop)
        if pts.ndim!=2 or pts.shape[1]!=2 or len(pts)<4 or not np.array_equal(pts[0],pts[-1]):
            raise ValueError("輪を始点で閉じてください")
    if np.any(np.linalg.norm(np.diff(pts,axis=0),axis=1)==0):
        raise ValueError("長さ0の辺があります")
    return pts


def section_radius(q):
    """断面の指定を検証し、経路検査用の包含半径を設計単位で返す。"""
    from .design import coord,number,fields
    if "section" not in q:
        if "x_axis" in q or "roll" in q or "radius" not in q:
            raise ValueError("円断面はradius、向きを決める断面はsectionを指定してください")
        r = number(q["radius"],True)
        if "inner" in q and number(q["inner"],True)>=r:
            raise ValueError("内半径は外半径より小さく指定してください")
    else:
        if "inner" in q or "radius" in q:
            raise ValueError("sectionと円断面の指定が重複しています")
        section = q["section"]
        fields(section,"outer","holes bores")
        if not isinstance(section.get("holes",[]),list) or not isinstance(section.get("bores",[]),list):
            raise ValueError("断面の内周は配列で指定してください")
        outer = section["outer"]
        points = loop_points(outer)
        if isinstance(outer,dict):
            points = np.array(outer["points"])
        r = float(np.linalg.norm(points,axis=1).max())
        for hole in section.get("holes",[]):
            loop_points(hole)
        for bore in section.get("bores",[]):
            fields(bore,"center radius")
            coord(bore["center"],(2,))
            number(bore["radius"],True)
    return r


def sweep_frame(q,curve,scale):
    from .design import coord,number
    start,z,closed = rail(curve,section_radius(q)*scale)
    axis = (coord(q["x_axis"],(3,)) if "x_axis" in q
            else np.eye(3)[np.argmin(np.abs(z))])
    x = axis-np.dot(axis,z)*z
    if np.linalg.norm(x)<1e-10:
        raise ValueError("断面のX軸が経路の接線と平行です")
    x /= np.linalg.norm(x)
    angle = np.radians(number(q.get("roll",0)))
    return start,z,x*np.cos(angle)+np.cross(z,x)*np.sin(angle),closed


def station_frames(q,curve,scale):
    return station_layout(q,curve,scale)[1]


def station_layout(q,curve,scale):
    """断面の軸を経路に沿って平行移動し、各位置の追加回転を適用する。"""
    from .design import number
    from .station_positions import resolve
    if any(k in q for k in ("radius","inner","section")):
        raise ValueError("stationsと固定断面は併用できません")
    rows = q["stations"]
    times = resolve(rows,curve,scale)
    signatures,radii = [],[]
    for item in rows:
        radii.append(section_radius(item))
        spec = item["section"]
        loops = [spec["outer"],*spec.get("holes",[])]
        signatures.append(([len(v) if isinstance(v,list) else "spline" for v in loops],
                           len(spec.get("bores",[]))))
    if any(s!=signatures[0] for s in signatures):
        raise ValueError("断面の輪の種類・辺数・穴数を合わせてください")
    ref = dict(q,section=rows[int(np.argmax(radii))]["section"])
    _,z,x,closed = sweep_frame(ref,curve,scale)
    if closed:
        if len(rows)<3 or rows[0]["section"]!=rows[-1]["section"]:
            raise ValueError("閉路には中間断面と同じ形の始終断面が必要です")
        roll = number(rows[-1].get("roll",0))-number(rows[0].get("roll",0))
        if abs(roll-360*round(roll/360))>1.e-8:
            raise ValueError("閉路の始終断面の回転角を合わせてください")
    # ノットと全指定位置を含む経路上で、前後の接線を結ぶ最小回転を合成する。
    grid = np.unique(np.r_[times,curve.knots,np.linspace(times[0],times[-1],257)])
    p,d = curve.evaluate(grid)
    d /= np.linalg.norm(d,axis=1)[:,None]
    at = dict(zip(times,rows))
    result = []
    for t,pos,n in zip(grid,p,d):
        if 1+z@n<1.e-8:
            raise ValueError("断面方向を運べない折返しです")
        x = x-(x@n)/(1+z@n)*(z+n)
        x /= np.linalg.norm(x)
        z = n
        if t in at:
            a = np.radians(number(at[t].get("roll",0)))
            result.append((pos,z,x*np.cos(a)+np.cross(z,x)*np.sin(a)))
    if closed:
        # 平行移動で一周したときの残留回転を弧長に比例して全体へ配る。
        _,n,first = result[0]
        last = result[-1][2]
        twist = np.arctan2(n@np.cross(last,first),last@first)
        lengths = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
        for i,t in enumerate(times):
            point,n,x = result[i]
            a = twist*lengths[np.searchsorted(grid,t)]/lengths[-1]
            result[i] = (point,n,x*np.cos(a)+np.cross(n,x)*np.sin(a))
        result[-1] = result[0]
    return times, result


def _section_check(path,check,*args):
    """共通検査の診断に断面の位置を付ける。"""
    try:
        return check(*args)
    except (ValueError,TypeError,ArithmeticError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def _section_number(value,path):
    """NumPyへ渡す前に、JSONの有限な実数だけを通す。"""
    if type(value) not in (int,float):
        raise ValueError(f"{path}: 数値で指定してください（真偽値・文字列は不可）")
    try:
        finite = np.isfinite(float(value))
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"{path}: 有限の実数で指定してください")


def _section_vector(value,size,path,message):
    if not isinstance(value,(list,tuple)) or len(value)!=size:
        raise ValueError(f"{path}: {message}")
    for k,component in enumerate(value):
        _section_number(component,f"{path}[{k}]")


def _section_finite(path,*values):
    """有限の入力どうしの演算で生じた桁あふれを拒否する。"""
    bad = np.flatnonzero(~np.isfinite(values).all(axis=0))
    if len(bad):
        raise ValueError(f"{path}[{bad[0]}]: 座標が大きすぎて断面を計算できません")


def sections(items):
    if not isinstance(items,list):
        raise ValueError("sections: ロフトには2断面以上が必要です")
    if len(items)<2:
        raise ValueError(f"sections[{len(items)}]: ロフトには2断面以上が必要です")
    from .design import coord, fields
    last, previous = None, None
    kind = "radius" if isinstance(items[0],dict) and "radius" in items[0] else "profile"
    for i,row in enumerate(items):
        path = f"sections[{i}]"
        where = path
        if isinstance(row,dict):
            wrong = [k for k in ("at",kind) if k not in row]
            wrong += [k for k in row if k not in ("at",kind)]
            if wrong:
                where = f"{path}.{wrong[0]}"
        _section_check(where, fields, row, "at "+kind)
        where = path+".at"
        _section_vector(row["at"],3,where,"座標は3成分の配列で指定してください")
        z = _section_check(where, coord, row["at"], (3,))[2]
        if last is not None and z <= last:
            raise ValueError(f"{where}[2]: 断面はZの昇順で指定してください")
        last = z
        where = f"{path}.{kind}"
        if kind == "radius":
            _section_number(row[kind],where)
            if row[kind] <= 0:
                raise ValueError(f"{where}: 半径は正の数で指定してください")
            continue
        from .nurbs import numeric
        profile = row[kind]
        if not isinstance(profile,(list,tuple)):
            raise ValueError(f"{where}: 断面を点の配列で指定してください")
        for j,point in enumerate(profile):
            _section_vector(point,2,f"{where}[{j}]",
                            "断面の各点は2成分の配列で指定してください")
        if len(profile)<4:
            raise ValueError(f"{where}: 断面の輪を閉じてください（始点の再掲を含め4点以上必要です）")
        pts = _section_check(where, numeric, profile)
        if not np.array_equal(pts[0],pts[-1]):
            k = np.flatnonzero(pts[0]!=pts[-1])[0]
            raise ValueError(f"{where}[{len(pts)-1}][{k}]: 断面の輪を閉じてください")
        with np.errstate(over="ignore", invalid="ignore"):
            edges = np.diff(pts,axis=0)
            a,b = edges,np.roll(edges,-1,axis=0)
            cross = a[:,0]*b[:,1]-a[:,1]*b[:,0]
            dot = (a*b).sum(1)
            _section_finite(where,cross,dot)
            turns = np.arctan2(cross,dot)
        if np.any(cross <= 0) or not np.isclose(turns.sum(),2*np.pi):
            bad = np.flatnonzero(cross <= 0)
            if len(bad):
                where += f"[{(bad[0]+1)%len(edges)}]"
            raise ValueError(f"{where}: 多角形は反時計回りの凸断面を指定してください")
        if previous is not None:
            if len(previous)!=len(edges):
                raise ValueError(f"{where}: 輪の開始点、向き、辺数を合わせてください")
            with np.errstate(over="ignore", invalid="ignore"):
                match = (previous*edges).sum(1)
            _section_finite(where,match)
            bad = np.flatnonzero(match <= 0)
            if len(bad):
                raise ValueError(f"{where}[{bad[0]}]: 輪の開始点、向き、辺数を合わせてください")
        previous = edges


def rail(curve,radius):
    knots = np.unique(curve.knots)
    # 短いノット区間も検査する。浮動小数点の末尾だけ異なる重複標本を除く。
    steps_per_span = max(16,int(np.ceil(512/(len(knots)-1))))
    t = np.unique(np.linspace(knots[:-1],knots[1:],steps_per_span+1))
    for k in knots[1:-1]:
        _,der = curve.evaluate(np.array([np.nextafter(k,-np.inf),k]))
        if der[0]@der[1] < (1-1e-8)*np.prod(np.linalg.norm(der,axis=1)):
            raise ValueError("ノットで経路の接線が不連続です")
    p,d = curve.evaluate(t)
    length = np.linalg.norm(d,axis=1)
    if length.min()<1e-10:
        raise ValueError("経路の接線が消えます")
    tangent = d/length[:,None]
    closed = np.linalg.norm(p[0]-p[-1]) < 1e-9
    if closed and tangent[0]@tangent[-1] < 1-1e-8:
        raise ValueError("閉じた経路の始点と終点で接線を合わせてください")
    steps = np.linalg.norm(np.diff(p,axis=0),axis=1)
    if np.any(steps < 1e-13) or np.any(np.linalg.norm(np.diff(tangent,axis=0),axis=1)*radius >= steps):
        raise ValueError("経路が断面半径に対して急に曲がっています")
    distance = np.r_[0.,np.cumsum(steps)]
    pairs = cKDTree(p).query_pairs(2*radius,output_type="ndarray")
    span = np.diff(distance[pairs],axis=1).ravel()
    if closed:
        span = np.minimum(span,distance[-1]-span)
    if np.any(span > np.pi*radius):
        raise ValueError("経路の離れた部分で管が重なります")
    return p[0],tangent[0],closed
