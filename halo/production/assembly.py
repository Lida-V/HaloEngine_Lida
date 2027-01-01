"""AP11。小物の編集前後で、保存精度の三角形どうしが実際に接するか確認する。"""
import numpy as np

from ..core.coords import m_to_mm, mm_to_m
from ..geo.contact_times import relation


class _Limit(Exception):
    pass


class _Budget:
    """多数の部品や密な網目でも計画を長時間止めず、残りは未確認とする。"""
    boxes = 8_000_000
    exact = 12_000
    distances = 120_000

    def take(self,kind,n):
        remaining = getattr(self,kind)-n
        if remaining<0:
            raise _Limit
        setattr(self,kind,remaining)


def _dot(a,b):
    return np.einsum("...i,...i->...",a,b)


def _points(p,q,edges):
    """3つの頂点それぞれと相手の面・3辺との距離の二乗。"""
    n = np.cross(edges[:,0],edges[:,1])[:,None]
    inside = np.ones(p.shape[:2],bool)
    dist = np.full(p.shape[:2],np.inf)
    for i in range(3):
        w = p-q[:,i:i+1]
        edge = edges[:,i:i+1]
        inside &= _dot(np.cross(edge,w),n)>=0
        t = np.clip(_dot(w,edge)/_dot(edge,edge),0,1)
        d = w-t[...,None]*edge
        dist = np.minimum(dist,_dot(d,d))
    plane = _dot(p-q[:,:1],n)**2/_dot(n,n)
    return np.where(inside,plane,dist).min(1)


def _distance(a,b):
    """非交差の三角形の最短距離。辺の内部どうしが最近になる場合も含む。"""
    u,v = np.roll(a,-1,axis=1)-a,np.roll(b,-1,axis=1)-b
    best = np.minimum(_points(a,b,v),_points(b,a,u))
    for i in range(3):
        e = u[:,i:i+1]
        w = b-a[:,i:i+1]
        n = np.cross(e,v)
        den = _dot(n,n)
        t,s = _dot(np.cross(w,v),n),_dot(np.cross(w,e),n)
        # 平行、または最近点が辺の外なら端点を調べた結果をそのまま使う。
        inside = (0<t)&(t<den)&(0<s)&(s<den)
        dist = np.where(inside,_dot(w,n)**2/np.where(inside,den,1),np.inf)
        best = np.minimum(best,dist.min(1))
    return np.sqrt(best)


def _surface(a,b,budget,tolerance):
    """保存された頂点の2進値で交差を判定。距離は倍精度で測る。"""
    budget.take("boxes",len(a)*len(b))
    lo,hi = a.min(1),a.max(1)
    q,r = b.min(1),b.max(1)
    # 頂点どうしの距離は最短距離の上界。標本は候補を減らすためだけに使う。
    x,y = (t[::max(1,len(t)//48),0] for t in (a,b))
    upper = np.linalg.norm(x[:,None]-y,axis=-1).min()
    witness = None
    contact = None
    batch = max(1,100_000//len(b))
    for start in range(0,len(a),batch):
        end = start+batch
        gap = np.maximum(lo[start:end,None]-r,q-hi[start:end,None]).max(2)
        # XYZそれぞれの外接区間が内側で重なる組だけが横断できる。
        # 辺や頂点の接触を先に見つけても、別の場所の横断を調べ続ける。
        for strict in (True,False):
            if not strict and contact:
                break
            ii,jj = np.nonzero(gap<0 if strict else gap==0)
            for i,j in zip(ii+start,jj):
                budget.take("exact",1)
                hit = relation(np.concatenate([a[i],b[j]]))
                if hit=="cross":
                    return dict(state="crossing",distance_mm=0.,faces=[int(i),int(j)])
                if hit=="degenerate":
                    return dict(state="unknown",reason="つぶれた面があります")
                if hit in ("touch","overlap"):
                    contact = dict(state="contact",distance_mm=0.,faces=[int(i),int(j)])
                    if not strict:
                        break
        if contact:
            continue
        ii,jj = np.nonzero(gap<=np.nextafter(upper,np.inf))
        for k in range(0,len(ii),4096):
            i,j = ii[k:k+4096]+start,jj[k:k+4096]
            budget.take("distances",len(i))
            dist = _distance(a[i],b[j])
            index = dist.argmin()
            if witness is None or dist[index]<upper:
                upper = dist[index]
                witness = [int(i[index]),int(j[index])]
    if contact:
        return contact
    if not witness or not np.isfinite(upper) or upper<=0:
        return dict(state="unknown",reason="最短距離を確定できません")
    return dict(state="near" if upper<=tolerance else "gap",distance_mm=m_to_mm(upper),faces=witness)


def _check(a,b,budget,tolerance):
    if len(b)>len(a):
        # 内側の配列を小さくし、1行だけで上限を超える組合せを避ける。
        result = _check(b,a,budget,tolerance)
        if "faces" in result:
            result["faces"].reverse()
        return result
    try:
        with np.errstate(invalid="raise",divide="raise",over="raise"):
            return _surface(a,b,budget,tolerance)
    except _Limit:
        return dict(state="unknown",reason="組み付けの計算上限に達しました")
    except FloatingPointError:
        return dict(state="unknown",reason="面間距離の数値精度が不足しています")


def _box(vertices):
    return vertices.min(0),vertices.max(0)


def _gap(a,b):
    return np.maximum(a[0]-b[1],b[0]-a[1]).max()


def _below_base(parts,edited,old,new,tolerance):
    """未編集部品全体の最低点を基準に、編集で新たに下へ出る部品を調べる。"""
    fixed = (i for i in range(len(parts)) if i not in edited)
    base = min(fixed,key=lambda i:old[i][0][2],default=None)
    if base is None:
        return []
    notes = []
    for i in sorted(edited):
        before = old[i][0][2]-old[base][0][2]
        after = new[i][0][2]-new[base][0][2]
        if after < -tolerance <= before:
            name,reference = parts[i].name,parts[base].name
            notes.append(dict(part=name,reference=reference,before_mm=m_to_mm(before),after_mm=m_to_mm(after),
                              reason=f"「{name}」の最下点が「{reference}」の底面より {m_to_mm(-after):.3f} mm 下に出ます。"))
    return notes


def _candidates(count,edited):
    for i in sorted(edited):
        for j in range(count):
            if i!=j and (i<j or j not in edited):
                yield min(i,j),max(i,j)


def _require_contact(names,phase,measure):
    pair = " と ".join(names)
    state = measure["state"]
    if state=="unknown":
        raise ValueError(f"{pair} の{phase}の接触を確定できません。{measure['reason']}")
    if state!="contact":
        why = ("面が交差しています" if state=="crossing" else
               f"表面が {measure['distance_mm']:.6g} mm 離れています")
        raise ValueError(f"{pair} の接触を維持できません。{phase}の{why}。穴や曲面、移動量を確認してください")


def compare(original,changed,job,vertices=None):
    """各編集部品と隣接する全部品を照合。実行時は検証済みGLBの座標から再測定。"""
    edited = {e["index"] for e in job.get("edits",[job])}
    links = {frozenset((e["resized"],e["moved"])) for e in job.get("alignments",[])}
    budget = _Budget()
    tolerance = mm_to_m(job["tolerance_mm"])
    before = [p.V.astype(np.float32).astype(float) for p in original]
    after = vertices if vertices is not None else [p.V.astype(np.float32).astype(float) for p in changed]
    old,new = list(map(_box,before)),list(map(_box,after))
    pending = len(edited)*(len(original)-len(edited))+len(edited)*(len(edited)-1)//2
    pairs = []
    ignored = 0
    for i,j in _candidates(len(original),edited):
        if len(pairs)>=128 or ignored>=10_000:
            break
        pending -= 1
        if min(_gap(old[i],old[j]),_gap(new[i],new[j]))>tolerance:
            ignored += 1
            continue
        names = [original[i].name,original[j].name]
        a = _check(before[i][original[i].T],before[j][original[j].T],budget,tolerance)
        b = _check(after[i][changed[i].T],after[j][changed[j].T],budget,tolerance)
        key = frozenset(names)
        if key in links:
            _require_contact(names,"編集前",a)
            _require_contact(names,"編集後",b)
            links.remove(key)
        item = dict(parts=names,before=a,after=b)
        if "unknown" in (a["state"],b["state"]):
            item["review"] = "接触を判定できない組です"
        elif b["state"]=="near":
            item["review"] = "許容差内でも面は接していません"
        elif b["state"]=="crossing":
            item["review"] = "元から面が交差しています" if a["state"]=="crossing" else "面が交差するようになります"
        elif a["state"]!=b["state"]:
            item["review"] = "面の接触関係が変わります"
        elif b["state"]=="gap" and _gap(new[i],new[j])<=tolerance:
            item["review"] = "外接箱は近くても面は離れています。曲面や穴を確認してください"
        elif b["state"]=="contact" and _gap(new[i],new[j])<0:
            item["review"] = "外接箱が重なり、面が接しています"
        pairs.append(item)
    if links:
        raise ValueError("指定した全組の接触を確認できません。対象を絞ってください")
    complete = not pending and all(p[k]["state"]!="unknown" for p in pairs for k in ("before","after"))
    result = dict(scope="編集部品と近接部品の三角形表面。GLB精度。立体の包含と組み付けの意図は判定外",
                  complete=complete,review=not complete or any("review" in p for p in pairs),
                  pairs=pairs,distant=ignored,pending=pending)
    # 部品が離れていても、また元から交差していても、底面を越えたことは別に知らせる。
    if notes := _below_base(original,edited,old,new,tolerance):
        result.update(below_base=notes,review=True)
    return result
