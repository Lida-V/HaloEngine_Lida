# Copyright (c) 2027 Lida
"""懸垂滴と水平な着水面。下見のカメラだけを追跡用に動かす。"""
import numpy as np
from ..core.geom import Part, Material
from ..core.render import orbit
from .optics import liquid


def plate(ground):
    color = np.array(dict(tile=(.18,.26,.31),wood=(.31,.17,.096),fabric=(.23,.16,.22))[ground.kind])
    verts,tri,colors = [],[],[]
    for i in range(-13,13):
        for j in range(-13,13):
            x,y = i*.24,j*.24
            a = len(verts)
            verts.extend([[x+u*.239,y+v*.239,ground.z] for u,v in ((0,0),(1,0),(1,1),(0,1))])
            tri.extend([[a,a+1,a+2],[a,a+2,a+3]])
            colors.extend([color*(1+.07*((i+j)%2))]*4)
    verts.extend([[-8,-8,ground.z-.0002],[8,-8,ground.z-.0002],[8,8,ground.z-.0002],[-8,8,ground.z-.0002]])
    tri.extend([[a+4,a+5,a+6],[a+4,a+6,a+7]])
    colors.extend([color*.52]*4)
    mat = Material("Floor",tuple(color),role="flat",vcol=True,ink=0.,shadow=False)
    part = Part("sweat.floor",np.array(verts),np.array(tri),[mat])
    part.col = np.array(colors)
    return part


class View:
    def __init__(self,layer,args):
        from .render import mesh
        self.d = layer.drops
        self.src = getattr(layer,"water",None)
        self.shot,self.yaw,self.framing = args.shot,args.yaw,args.framing
        self.target = None
        self.parts = {}
        # Contact が布・髪を頂点色対応にした後の再登録を先に済ませる。
        layer.s._ensure_scene()
        self.R = layer.s.R
        if self.d.pendant:
            self.parts["tip"] = mesh("sweat.tip",1,720,layer.free_mat)
        if self.d.ground:
            if not args.scene:
                self.R.add(plate(self.d.ground),skip_weld=True)
            self.parts["pool"] = mesh("sweat.pool",128,110,layer.free_mat)
            self.parts["spray"] = mesh("sweat.spray",128,42,layer.free_mat)
            stain = Material("Soaked",(.046,.032,.028),role="flat",alpha=.5,ink=0.,shadow=False)
            self.parts["stain"] = mesh("sweat.stain",128,56,stain)

    def hide(self):
        for _,part in self.parts.values(): self.R.show(part.name,False)
        self.R.show("sweat.neck",False)

    def camera(self,P,f,p):
        if self.shot=="face": return
        tip,g = self.d.pendant,self.d.ground
        if self.src and self.shot=="floor" and self.src.level is None:
            src = self.src
            focus = (src.nozzle if src.opt.shower else src.head).copy()
            focus[2] = g.z+.14
            c = P.cams[0]
            dist = .32/(self.framing*np.tan(np.radians(.5*c.fov(f))))
            c.eye[f],c.view[f] = orbit(focus,self.yaw,32.,dist)
            c.point[f] = focus
            return
        if tip:
            center,anchor,angle = p[tip.j],tip.anchor,tip.angle
            sources = ("nose","chin")
        else:
            pool = self.d.tears
            k = int(pool.factor[0]==0)
            slots = pool.slots[k]
            active = slots[self.d.mass[slots]>0]
            anchor = pool.root_point(k,self.d.last)
            center = p[active[0]] if len(active) else anchor
            angle = np.degrees(np.arcsin(np.clip(-pool.forward[2],-1,1)))
            sources = (("tear_left","tear_right")[k],)
        if self.target is None:
            for e in g.events:
                if e["source"] in sources:
                    self.target = np.array([e["x_m"],e["y_m"],g.z])
                    break
        focus = self.target.copy() if self.target is not None else center.copy()
        if self.shot=="floor":
            focus[2] = g.z
        t = np.clip((focus[2]-g.z)/max(.01,anchor[2]-g.z),0.,1.)
        focus[2] += .010+.016*t
        c = P.cams[0]
        height = (.10+.095*t)*.7/self.framing
        dist = .5*height/np.tan(np.radians(.5*c.fov(f)))
        pitch = 30.-t*min(77.,30.+max(0.,angle*.75))
        c.eye[f],c.view[f] = orbit(focus,self.yaw,pitch,dist)

    @staticmethod
    def glint(centers,eye,normal,art):
        from .surface import unit
        view = unit(eye-centers)
        right = unit(np.cross(view,[0,0,1.]))
        up = np.cross(right,view)
        half = unit(view-.44*right+.49*up)
        light = np.maximum(0.,half@normal.T)**45
        return light.reshape(-1,1)*art.shine*[1.75,1.95,2.]

    def show(self,key,vertices,centers,radii,vp,eye,sky,dry,art):
        _,part = self.parts[key]
        part.V = vertices.reshape(-1,3)
        if key!="stain":
            axis = np.tile([0.,0.,1.],(len(centers),1))
            if key=="tip": axis *= -1
            part.col = liquid(part,centers,axis,radii,vp,eye,sky,dry,art)
            # 薄い水面では側壁が画素より細い。水際の反射と上方光源の映り込みを補う。
            base = self.parts[key][0]
            x,y,z = base.T
            if key=="pool":
                rim = np.exp(-12*z*z)
                light = rim*(.10+.92*np.maximum(0.,.68*y-.73*x)**4)
                light += .12*np.maximum(0.,.45*x+.89*y)**2
                part.col += np.tile(light,len(centers))[:,None]*art.shine*[.6,.85,1.]
            elif key=="tip" or key=="spray":
                # 球の左上に小さな面光源を反射させ、暗い背景でも輪郭を残す。
                part.col += self.glint(centers,eye,base,art)
            if part.name in self.R.mesh:
                self.R.mesh[part.name][1]["c"][:,:3] = part.col
        self.R.add(part,skip_weld=True)
        self.R.show(part.name,True)

    def paint(self,p,radius,vp,eye,sky,dry,art):
        tip,g = self.d.pendant,self.d.ground
        if tip and radius[tip.j]>.00001 and getattr(tip,"sections",None) is not None:
            from ..wetting.view import revolve,upload
            from ..core.geom import normals
            s = tip.sections.copy()
            factor = art.gain*(1+.55*art.style)
            s[:,:3] = tip.anchor+(s[:,:3]-tip.anchor)*factor
            s[:,3] *= factor
            v,t = revolve(s)
            piece = Part("sweat.neck",v,t,self.parts["tip"][1].mats)
            center = (s[0,:3]+s[-1,:3])*.5
            normal = normals(v,t)
            col = liquid(piece,center[None],np.array([[0.,0.,-1.]]),radius[[tip.j]],vp,eye,sky,dry,art,
                         normal=normal)
            col += self.glint(center[None],eye,normal,art)
            upload(self.R,piece.name,v,t,col,.9)
        elif tip and radius[tip.j]>.00001:
            j = tip.j
            r = radius[j]
            base = self.parts["tip"][0].copy()
            center = p[j].copy()
            if self.d.interface is not None:
                from .meniscus import pendant
                base,offset = pendant(base,tip.progress,self.d.oscillation[j],self.d.free[j]>0)
                if offset: center = tip.anchor-[0,0,r*offset]
            elif self.d.free[j]<=0:
                # 球の上端を接触点まで伸ばし、離脱直前に首を絞る。
                progress = tip.progress
                z = base[:,2]
                t = np.clip((z-.25)/.75,0,1)
                base[:,:2] *= (1-(.24+.74*progress**5)*t**1.4)[:,None]
                length = .68+1.12*progress**4
                base[:,2] += (length-.93)*t*t
                center = tip.anchor-[0,0,r*length]
            self.show("tip",center+base*r,center[None],np.array([r]),vp,eye,sky,dry,art)
        if not g or not art.gain: return
        for key in ("pool","spray","stain"):
            base,part = self.parts[key]
            count = len(part.V)//len(base)
            centers = np.zeros((count,3))
            centers[:,2] = -200.
            sizes = np.zeros((count,3))
            rows = g.spray if key=="spray" else g.spots
            used = 0
            for row in reversed(rows):
                age = g.time-row[0]
                if key=="spray":
                    _,origin,v,m = row
                    centers[used] = origin+age*v-[0,0,4.905*age**2]
                    sizes[used] = np.cbrt(.75*m/(997*np.pi))*art.gain
                else:
                    _,x,y,m,r,soaked = row
                    if (soaked if key=="stain" else m)<1.e-11: continue
                    ratio = soaked/(soaked+m)
                    spread = .32+.68*(1-np.exp(-max(0.,age)/.022))
                    width = r*spread*np.sqrt(art.gain)
                    z = g.z+.00008
                    if key=="stain":
                        width *= 1.45*ratio**.32
                        height = .00004
                    else:
                        width *= (1-ratio)**.23
                        height = min(width,.00012+1.5*m/(997*np.pi*width**2))
                        z += .00009
                    centers[used] = [x,y,z]
                    sizes[used] = [width,width,height]
                used += 1
                if used==count: break
            if used:
                vertices = centers[:,None,:]+sizes[:,None,:]*base
                self.show(key,vertices,centers,sizes[:,0],vp,eye,sky,dry,art)
