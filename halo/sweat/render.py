# Copyright (c) 2027 Lida
"""エンジンの描画用頂点を読み、汗と反射点を奥行き付きで描く。"""
import numpy as np
from scipy.spatial import ConvexHull
from ..core.geom import Material, Part
from ..core.render import perspective
from .surface import sample, unit, dot
from .optics import liquid, gloss
from .art import Track
import csv


def sphere(n):
    i = np.arange(n)
    z = (i+.5)*2/n-1
    a = i*2.399963
    r = np.sqrt(1-z*z)
    v = np.stack([r*np.cos(a),r*np.sin(a),z],1)
    t = ConvexHull(v).simplices.copy()
    x,y,b = v[t].transpose(1,0,2)
    flip = dot(x,np.cross(y-x,b-x))<0
    t[flip] = t[flip,::-1]
    return v,t


def mesh(name, count, n, mat):
    v,t = sphere(n)
    faces = (t[None,:,:]+n*np.arange(count)[:,None,None]).reshape(-1,3)
    return v, Part(name,np.zeros((count*n,3)),faces,[mat])


class Layer:
    def __init__(self, s, plan, track, seed, physics, symbol=False):
        self.s, self.plan, self.track = s, plan, track
        self.symbol, self.seed = symbol,seed
        parts = [p for p in s.base.parts.values() if p.W and p.name in s.R.mesh
                 and p.name not in getattr(s.base,"helpers",())
                 and any(m.visible and m.role=="skin" for m in p.mats)]
        if not parts: raise ValueError("描画できる肌がありません")
        self.part = max(parts,key=lambda p:sum(np.count_nonzero(p.mat==i)
                        for i,m in enumerate(p.mats) if m.role=="skin" and m.visible))
        self.drops = sample(self.part,seed,s.marks)
        self.drops.law = physics
        self.coat = Part("sweat.coat",self.part.V.copy(),self.drops.tri,
                         [Material("Film",(1.,1.,1.),role="flat",vcol=True,
                                   alpha=.18,ink=0.,shadow=False,double=False)])
        n = len(self.drops.face)
        mat = Material("Sweat",(1.,1.,1.),role="flat",vcol=True,
                       alpha=.88,ink=0.,shadow=False,double=False)
        light = Material("Glint",(1.,1.,1.),role="flat",shadow=False,ink=0.,emit=.35)
        self.bead = mesh("sweat.bead",n,162,mat)
        self.light = mesh("sweat.glint",n,18,light)

    def draw(self,f,wet,temp):
        s,P = self.s,self.plan
        for _,part in (self.bead,self.light):
            s.R.show(part.name,False)
        s.R.show(self.coat.name,False)
        dry = s._picture(P,f,None,None,True)
        M = s.R._shade_pose
        a = s.R.mesh[self.part.name][1]
        skin = np.einsum("ij,ijab->iab", a["w"],M[a["j"]])
        v = np.einsum("ijk,ik->ij",skin[:,:,:3],a["p"])+skin[:,:,3]
        art,directed = self.track.evaluate(f/P.fps,wet)
        p,n,r = self.drops.advance(v,directed,1/P.fps,temp,art.flow)
        self.stats = dict(frame=f,head_physical=wet[0],head_shown=directed[0],
                          **vars(art),**self.drops.film.balance(self.drops.mass))
        c = next(c for c in P.cams if c.start<=f<c.start+c.n)
        i = f-c.start
        up = np.cross(n,np.cross([0,0,1],n))
        up[np.linalg.norm(up,axis=1)<1.e-7] = [1.,0.,0.]
        up = unit(up)
        right = np.cross(up,n)
        k = art.style
        radius = (r*art.gain*(1+.55*k))[:,None,None]
        aspect = np.divide(self.drops.height,r,out=np.ones_like(r),where=r>0)[:,None,None]
        stretch = self.drops.stretch[:,None,None]
        vp = perspective(c.fov(i),P.size[0]/P.size[1])@c.view[i]
        sky = s.climate.sky(f/P.fps,s.sky,s.look) if s.climate else s.sky
        if art.shine and np.any(self.drops.film.kg):
            gloss(self.coat,v,self.drops.film.thickness,vp,c.eye[i],sky,dry,art.shine)
            if self.coat.name in s.R.mesh:
                s.R.mesh[self.coat.name][1]["c"][:,:3] = self.coat.col
            s.R.add(self.coat,skip_weld=True)
            s.R.show(self.coat.name,True)
        for (base,part),highlight in [(self.bead,False),(self.light,True)]:
            if not np.any(radius>=.00006) or (highlight and not art.shine): continue
            x,y,z = base.T
            if highlight:
                x,y,z = x*.16-.36, y*.22+.37,z*.09+.86
            taper = 1-(k*.30+.27*stretch)*y[None,:,None]
            d = (right[:,None,:]*x[None,:,None]*taper/(1+.22*stretch) +
                 up[:,None,:]*y[None,:,None]*(1.09+.46*k+.58*stretch) +
                 n[:,None,:]*aspect*(.05+z*.95)[None,:,None]/(1+.17*stretch))
            vertices = p[:,None,:]+radius*d
            vertices[radius[:,0,0]<.00006] = [0.,0.,-100.]
            part.V = vertices.reshape(-1,3)
            if not highlight:
                part.col = liquid(part,p,n,radius.ravel(),vp,c.eye[i],sky,dry,art)
                if part.name in s.R.mesh:
                    s.R.mesh[part.name][1]["c"][:,:3] = part.col
            s.R.add(part,skip_weld=True)
            s.R.show(part.name,True)
        image = s.draw(P,f)
        if self.symbol:
            from ..film.manga import Paper, symbol
            w,h = P.size
            proj = perspective(c.fov(i),w/h)
            q = proj@c.view[i]@np.r_[s.point(P,f,"head_center"),1]
            if q[3]>.03:
                center = (1+q[:2]/q[3]*[1,-1])*[w/2,h/2]
                paper = Paper(image)
                symbol(paper,"sweat",center,.105*s.scale*proj[1,1]*h/(2*q[3]),
                       (0,-1),.18+i/P.fps,.36+c.n/P.fps,self.seed,offset=(.85,-.32),size=.67)
                image = paper.image()
        return image


def render(args,body,out):
    from ..cli import load
    from ..stage import Stage
    from ..film.video import write, movie_size
    from ..core.geom import ROOT
    from PIL import Image
    folder,spec = load(args.project)
    if not spec["character"]: raise ValueError("人物のある作品を指定してください")
    spec["look"]["preset"] = args.look or ("real" if args.style<.35 else "toon")
    s = Stage(spec,folder,world=args.scene)
    if args.scene:
        movie = spec.get("movie")
        if not movie: raise ValueError("--scene は movie のある作品用です")
        shots,fps,size = movie["shots"],movie["fps"],movie_size(movie,1.)
    else:
        fps,size = 24,(args.size,args.size)
        camera = dict(target="face",size=args.framing,yaw=args.yaw)
        if args.video: camera["to"] = dict(yaw=-args.yaw)
        shots = [dict(name="sweat",seconds=args.seconds,camera=camera)]
    plan = s.plan(shots,fps,size)
    layer = Layer(s,plan,body.track,args.seed,body.physics,args.symbol)
    times = np.array([0.]+[row["seconds"] for row in body.history])
    values = np.vstack([np.zeros(17)]+[row["wet"] for row in body.history])
    temperatures = np.vstack([body.history[0]["skin_C"]]+[row["skin_C"] for row in body.history])
    rows = []
    def frames():
        for f in range(plan.F if args.video else 1):
            t = body.time if args.timeline is None else args.timeline+f*args.rate/fps
            wet = np.array([np.interp(t,times,col) for col in values.T])
            temp = np.array([np.interp(t,times,col) for col in temperatures.T])
            image = layer.draw(f,wet,temp)
            rows.append(dict(time_s=f/fps,thermal_s=min(t,body.time),**layer.stats))
            if f==0 or (args.video and f in (plan.F//2,plan.F-1)):
                Image.fromarray(image).save(out/("preview.png" if f==0 else f"frame_{f}.png"))
            yield image
    if args.video:
        write(out/"sweat.mp4",frames(),fps,new=True)
    else:
        next(frames())
    with (out/"surface.csv").open("w",newline="",encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    credit = None
    if s.actor.resolve()==(ROOT/"projects/lida").resolve():
        credit = "Lida / LidaHaloEngine"
    elif str(spec["character"].get("base","")).startswith("elyse") or s.actor.name=="elyse":
        credit = "Elyse / LidaHaloEngine"
    return dict(part=layer.part.name,frames=plan.F if args.video else 1,credit=credit,
                look=s.look["preset"],surface=layer.drops.film.balance(layer.drops.mass),**layer.drops.count)
