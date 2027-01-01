"""有限三角面の鏡像反射と、時間で開閉する室間の透過経路。"""
import numpy as np
from . import fields,num,vector


def validate(space):
    zones=space.get("zones",{})
    portals=space.get("portals",[])
    if not isinstance(zones,dict) or "outside" in zones or not isinstance(portals,list):
        raise ValueError("空間名 outside は屋外用です。zones は辞書、portals は配列")
    for name,z in zones.items():
        fields(z,("min","max"),name)
        if any(a>=b for a,b in zip(vector(z.get("min"),name),vector(z.get("max"),name))):
            raise ValueError("空間の最小・最大を確認してください")
    for p in portals:
        fields(p,("a","b","open","closed","keys"),"portal")
        if any(p.get(k) not in (*zones,"outside") for k in ("a","b")) or p["a"]==p["b"]:
            raise ValueError("別々の空間名が必要です")
        num(p.setdefault("closed",.08),"closed",0,1)
        num(p.setdefault("open",1.),"open",0,1)
        last=-1
        if not isinstance(p.get("keys",[]),list): raise ValueError("開度は時刻と値の配列")
        for pair in p.get("keys",[]):
            if not isinstance(pair,list) or len(pair)!=2: raise ValueError("開度は [秒, 開度]")
            t=num(pair[0],"秒",0,86400)
            if t<=last: raise ValueError("開度キーは時刻の昇順")
            last=t
            num(pair[1],"開度",0,1)
    if type(space.get("edge_paths",1))!=int or not 1<=space.get("edge_paths",1)<=4:
        raise ValueError("edge_paths は1〜4")
    if space.get("edge_paths",1)>1 and not space["paths"]: raise ValueError("回折には paths が必要です")
    if num(space.get("surfaces",0),"surfaces",0,1) and not (space["geometry"] and space["paths"]):
        raise ValueError("三角面の反射には geometry と paths が必要です")


def transmission(s,a,b,t):
    def zone(pos):
        for name,z in s["zones"].items():
            if np.all(pos>=z["min"]) and np.all(pos<z["max"]): return name
        return "outside"
    start,end=zone(a),zone(b)
    if start==end: return 1.
    # 最大透過の経路。閉路を何度も加算しない。
    edges=[]
    for p in s.get("portals",[]):
        opening=p["open"]
        if p.get("keys"): opening=np.interp(t,*np.asarray(p["keys"]).T)
        edges.append((p["a"],p["b"],p["closed"]+(1-p["closed"])*opening))
    strength={start:1.}
    for _ in range(len(s["zones"])):
        for i,j,g in edges:
            strength[i]=max(strength.get(i,0),strength.get(j,0)*g)
            strength[j]=max(strength.get(j,0),strength.get(i,0)*g)
    return strength.get(end,0.)


def surfaces(tree):
    tri=tree.V[tree.T].astype(float)
    a,b,c=tri.transpose(1,0,2)
    normal=np.cross(b-a,c-a)
    area=np.linalg.norm(normal,axis=1)
    ids=np.argsort(-area)[:512]
    ids=ids[area[ids]>1.e-7]
    return tri[ids],normal[ids]/area[ids,None]


def reflections(space,ear,src,t,walls):
    from .paths import blocks
    from .space import crosses
    tri,normal=space.facets
    a,b,c=tri.transpose(1,0,2)
    sa=np.einsum("ij,ij->i",src-a,normal)
    ea=np.einsum("ij,ij->i",ear-a,normal)
    mirror=src-2*sa[:,None]*normal
    fraction=ea/np.where(abs(ea+sa)>1.e-9,ea+sa,1.)
    q=ear+(mirror-ear)*fraction[:,None]
    inside=sa*ea>1.e-8
    for x,y in ((a,b),(b,c),(c,a)):
        inside&=np.einsum("ij,ij->i",np.cross(y-x,q-x),normal)>=-1.e-8
    seen=set()
    for i in np.flatnonzero(inside):
        r=q[i]
        key=tuple(np.round(r,5))
        if key in seen or blocks(space,ear,r,t) or blocks(space,src,r,t): continue
        if any(crosses(ear,r,w) or crosses(src,r,w) for w in walls): continue
        length=np.linalg.norm(ear-mirror[i])
        if length-np.linalg.norm(ear-src)>171: continue
        seen.add(key)
        yield r,length,space.s["surfaces"],np.ones(1),0
        if len(seen)==12: break
