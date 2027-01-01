# Copyright (c) 2026 Lida
"""立体の線と殻。プレビューとD3Dが同じ区間と面を使う。"""
import numpy as np
from . import figure
from .sim import origin, rotation, orientation, trim

TAU = 2*np.pi


def texture(u, v):
    """両軸を周期1でつなげられる歪みと濃淡。"""
    a,b = TAU*u,TAU*v
    swirl = np.sin(2*a + np.sin(b)*1.7 + b)
    noise = (.46*swirl+.29*np.cos(5*a-3*b+swirl)+.17*np.sin(11*a+7*b)
             +.08*np.sin(19*a-13*b+2*swirl))
    return noise, np.cos(a+2*b+noise)


def materials(out, size=512):
    from PIL import Image
    from pathlib import Path
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    v,u = np.indices((size,size))/size
    a,b = texture(u,v)
    band = np.maximum(0,1-abs(2*v-1+.18*a))
    maps = {"noise":.5+.5*a, "distortion":np.stack([.5+.5*a,.5+.5*b,np.full_like(a,.5)],2),
            "ribbon":band**3, "rim":np.broadcast_to((1-u)**3, a.shape)}
    for name, pixels in maps.items():
        Image.fromarray(np.rint(pixels*255).astype(np.uint8)).save(out/(name+".png"))
    return dict(out=str(out), size=size, maps=list(maps))


def stroke(q,t,flow=False):
    """N 段の両端 [XYZ,半幅]。乱数を時刻と層内の種から復元する。flow は5列目へ道のりの割合を足す"""
    u = t/q.get("life",1)
    limit = min(1.,t/q["draw_in"]) if "draw_in" in q else 1.
    begin,stop = trim(q,t)
    limit = min(limit,stop)
    if limit<=begin:
        return np.empty((0,2,5 if flow else 4)),0.
    taper_by = q.get("material",{}).get("taper") if flow else None
    seed = [q.get("seed",0),int(t*q.get("flicker",0))]
    rng = np.random.default_rng(seed)
    pts = np.asarray(q["points"],float)
    spans = np.linalg.norm(np.diff(pts,axis=0),axis=1)
    length = spans.sum()
    coord = np.r_[0,spans.cumsum()]/length
    s = np.linspace(0,1,max(65,len(pts)))
    if flow and not any(q.get(k) for k in ("jitter","branches","warp","dissolve")):
        # 太さの変わる四角が大きいと、流した模様が両端で波打つ。乱れのない線だけ、端ほど細かく割る
        s = np.unique(np.r_[(1-np.cos(np.linspace(0,np.pi,193)))/2,coord].clip(0,1).round(9))
    line = np.stack([np.interp(s,coord,c) for c in pts.T],1)
    if q.get("smooth"):                                  # VX38 通る点を折れずにつなぐ
        fine = figure.smooth(pts,max(len(pts)*8,512))
        far = np.r_[0,np.linalg.norm(np.diff(fine,axis=0),axis=1).cumsum()]
        length = far[-1]
        line = np.stack([np.interp(s,far/length,c) for c in fine.T],1)
    pivot = origin(q,t)
    base = orientation(q,t)
    count = q.get("rays",1)
    chunks = []

    def path(points, amp, head, end, w, phase):
        x = s if len(points)==len(s) else np.linspace(0,1,len(points))
        a,b = texture(x, phase+t*q.get("scroll",0))
        taper = np.sin(x*np.pi)
        offset = (figure.fractal(rng,x,q["rough"]) if "rough" in q else rng.normal(size=points.shape))*amp*q.get("jitter",0)
        offset[:,2] *= q.get("depth",.32)
        p = points + (offset+np.stack([a,b,a*.4],1)*q.get("warp",0))*taper[:,None]
        width = q.get("width",.03)*w*(1-.89*x)*(.78+.22*b)
        if taper_by:                                   # 材質の taper。[0,0] で最後まで同じ太さ
            c,e = taper_by
            top = (c/(c+e))**c*(e/(c+e))**e if c+e else 1.
            width = q.get("width",.03)*w*x**c*(1-x)**e/top
        along = head+(end-head)*x
        if flow and limit<1:                           # 伸びている先端を細くする
            width = width*np.clip((limit-along)/.16,0,1)**.6
        erase = q.get("dissolve",0)
        if erase:
            width *= np.clip((.56+.36*a+.08*b-erase)*10,0,1)
        # 先端を時間で切る。別の枝とつながる区間を作らない。
        visible = (along[:-1]<limit) & (along[1:]>begin) & (np.maximum(width[:-1],width[1:])>1e-7)
        if visible.any():
            strip = np.column_stack((p@base.T+pivot,width,along) if flow else (p@base.T+pivot,width))
            segments = np.stack((strip[:-1],strip[1:]),axis=1)[visible]
            progress = np.clip((limit-along[:-1])/np.diff(along),0,1)[visible]
            delta = segments[:,1]-segments[:,0]
            segments[:,1] = segments[:,0]+delta*progress[:,None]
            if begin:
                cut = np.clip((begin-along[:-1])/np.diff(along),0,1)[visible]
                segments[:,0] += delta*cut[:,None]
            chunks.append(segments)
        return p

    for ray in range(count):
        phi = TAU*ray/count+np.radians(q.get("spin",0)*t)
        rot = rotation([0,0,np.degrees(phi)])
        main = path(line@rot.T,length,0,1,1.,ray*.173)
        for j in range(q.get("branches",0)):
            i = rng.integers(6,len(s)-9)
            side = (-1 if j%2 else 1)*rng.uniform(24,72)
            branch = (line[i+5]-line[i])@rot.T@rotation([0,0,side]).T
            branch *= length*rng.uniform(.3,1)*q.get("branch_length",.33)/max(np.linalg.norm(branch),1e-8)
            path(main[i]+np.linspace(0,1,18)[:,None]*branch,length*.32,
                 s[i],min(1.,s[i]+.25),.44,j*.317)
    return (np.concatenate(chunks) if chunks else np.empty((0,2,5 if flow else 4))),min(1.,(1-u)*3)


def shell(q,t):
    """緯度・経度で変形し、四隅と法線を返す。"""
    u = t/q.get("life",1)
    lat, lon = np.mgrid[0:1:19j,0:1:49j]
    if q.get("cover",1)==0:
        return np.empty((0,4,3)),np.empty((0,3)),0.
    if "cover" in q:
        lat = 1-(1-lat)*q["cover"]
    lon = lon*(q.get("sector",360)/360)+q.get("angle",0)/360
    a,b = texture(lon,lat+t*q.get("scroll",0))
    r = q.get("radius",1)*(1-q.get("growth",.8)*(1-u)**3)
    h = np.sin(lat*np.pi)
    unit = np.stack([h*np.cos(lon*TAU),h*np.sin(lon*TAU),np.cos(lat*np.pi)],2)
    scale = r*(1+q.get("warp",0)*a*h)
    p = unit*scale[...,None]*q.get("stretch",[1,1,1])
    p = p@orientation(q,t).T+origin(q,t)
    faces = np.stack([p[:-1,:-1],p[:-1,1:],p[1:,:-1],p[1:,1:]],axis=2)
    faces = faces[(.5+.38*a+.12*b)[:-1,:-1]>q.get("dissolve",0)]
    normals = np.cross(faces[:,3]-faces[:,0],faces[:,2]-faces[:,1])
    normals /= np.maximum(1e-12,np.linalg.norm(normals,axis=1,keepdims=True))
    return faces,normals,min(1.,(1-u)*3)
