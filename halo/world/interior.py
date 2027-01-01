"""建物内の階と家具。生成に使った局所座標で壁・玄関・踏面を扱う。"""
import math
import numpy as np

from .building_gen import _wall_frame, validate_spec
from .mesh import rotz


def layout(spec):
    # 背面の直階段。両端に踊り場を残し、同じ吹き抜けを全階で共有する。
    run = min(4.6, spec.width-2.2)
    if spec.floors < 2 or run<2.5 or spec.depth<3.6:
        return None
    return run/2, spec.depth/2-1.45, spec.depth/2-.23, math.ceil(spec.floor_height/.18)


def storey(m, spec, top, wood):
    from .mesh import box
    half, a,b,n = layout(spec)
    w,d = spec.width/2+.12,spec.depth/2+.12
    def plank(size,at,shade=1.):
        m.add(*box(size,at),"wood",wood*shade,orient=False,ink=.5)
    for l,r,lo,hi in [(-w,-half,-d,d),(half,w,-d,d),(-half,half,-d,a),(-half,half,b,d)]:
        plank((r-l,hi-lo,.14),((r+l)/2,(hi+lo)/2,top-.07),.9)
    h = spec.floor_height/n
    t = 2*half/n
    for j in range(n):
        x,z = -half+(j+.5)*t,top-(n-1-j)*h
        plank((t,b-a,h),(x,(a+b)/2,z-h/2),.69)
        plank((t+.012,b-a,.027),(x-.006,(a+b)/2,z-.0135),.96)
        if j%2==0:
            plank((.045,.045,.86),(x,a+.025,z+.43),.6)
    angle = math.atan2(h,t)
    c,s = math.cos(angle),math.sin(angle)
    m.add(*box((2*half/c,.065,.065),(0,a+.025,top-(n-1)*h/2+.87),
               np.array([[c,0,-s],[0,1,0],[s,0,c]])),"wood",wood*.65,orient=False)
    # 上階の開口脇。昇り口と降り口には手すりを渡さない。
    for x in np.linspace(-half,half,8):
        plank((.04,.04,.88),(x,a-.04,top+.44),.7)
    plank((2*half,.065,.06),(0,a-.04,top+.88),.78)


def interior_parts(room, row, palette):
    from .mesh import Mesh, box
    rot = rotz(room.spec.yaw_deg)
    base = [*room.origin,0]
    prefix = "world.studio_"+room.spec.name
    def build(m, name):
        m.done()
        m.set(V=m.V@rot.T+base)
        return m.part(prefix+name,palette)
    furniture = row.get("furniture",[])
    if not isinstance(furniture,list) or len(furniture)>64:
        raise ValueError("家具は64件以内の配列です")
    m = Mesh()
    for item in furniture:
        if not isinstance(item,dict) or set(item)-{"kind","floor","at"}:
            raise ValueError("家具は kind, floor, at を指定してください")
        k,fl,pos = item.get("kind"),item.get("floor",1),item.get("at")
        sizes = {"table":(1.35,.75,.76),"chair":(.46,.47,.46),"cabinet":(1.15,.48,1.8)}
        if not isinstance(k,str) or k not in sizes or type(fl)!=int or not 1<=fl<=room.spec.floors:
            raise ValueError("家具の種類または階が不正です")
        if not isinstance(pos,list) or len(pos)!=2 or any(type(q) not in (int,float) or not math.isfinite(q) for q in pos):
            raise ValueError("家具のatは建物中心からの位置[x,y]です")
        x,y=pos
        w,d,h=sizes[k]
        z=room.floor+(fl-1)*room.fh
        rect=(x-w/2,y-d/2,x+w/2,y+d/2)
        if abs(x)+w/2>room.hx-.18 or abs(y)+d/2>room.hy-.18 or (room.flight and rect[3]>room.flight[1]-.3):
            raise ValueError("家具が壁または階段の通路に重なります")
        for l,a,r,b in room.objects[fl-1]:
            if l<rect[2] and a<rect[3] and r>rect[0] and b>rect[1]:
                raise ValueError("家具同士が重なります")
        room.objects[fl-1].append(rect)
        def board(size,at,col="#926137"):
            m.add(*box(size,at),"wood",col,orient=False)
        if k=="cabinet":
            board((w,d,h),(x,y,z+h/2),"#573625")
            for side in [-1,1]:
                board((w*.48,.025,h-.1),(x+side*w/4,y-d/2,z+h/2))
                board((.036,.045,.16),(x+side*.05,y-d/2-.03,z+h*.52),"#dfad69")
        else:
            board((w,d,.065),(x,y,z+h-.0325))
            for sx in [-1,1]:
                for sy in [-1,1]:
                    board((.055,.055,h-.065),(x+sx*(w/2-.052),y+sy*(d/2-.052),z+(h-.065)/2),"#533628")
            if k=="chair":
                board((w,.05,.46),(x,y+d/2-.025,z+h+.23))
    if furniture:
        yield build(m,"_furniture")
    opened=row.get("door_open",True)
    if type(opened)!=bool:
        raise ValueError("door_open は真偽値です")
    for i,(entry,tangent,normal,op) in enumerate(room.panels):
        w,h = op["width"],op["height"]
        pos = entry+.16*normal
        orient = np.eye(3)
        orient[:2,0] = tangent
        orient[:2,1] = [-tangent[1],tangent[0]]
        m=Mesh()
        for j in range(7):
            xy=pos+tangent*w*((j-3)/7)
            m.add(*box((w/7-.002,.045,h-.025),(*xy,room.floor+op["sill"]+h/2),orient),
                  "wood",("#704328","#825030")[j%2],orient=False)
        for sign in [-1,1]:
            m.add(*box((.04,.04,.23),(*(pos+normal*.04*sign+tangent*w*.39),room.floor+1),orient),
                  "wood","#d2ad75",orient=False)
        part=build(m,"_door_"+str(i))
        slide=rot@np.r_[tangent*(w+.06)*(-1 if op["u_center"]>0 else 1),0.]
        room.sliders.append((part,part.V.copy(),slide))
        room.opened.append(opened)
        room.slide(i,opened)
        yield part


class Interior:
    def __init__(self, result):
        spec = result.spec
        self.spec,self.fh=spec,spec.floor_height
        self.level,self.on=0,None
        self.flight=layout(spec)
        self.objects=[[] for _ in range(spec.floors)]
        self.panels,self.sliders,self.opened=[],[],[]
        self.origin = tuple(spec.origin)
        self.c, self.s = rotz(spec.yaw_deg)[:2, 0]
        self.hx, self.hy = spec.width/2, spec.depth/2
        self.floor = result.floor0_z
        self.walls, self.stairs, self.doors = [], [], []
        stairs = {q["door_id"]:q for q in result.stairs_info}
        tops = {q["id"]:q["top_z"] for q in result.collider.walkable_surfaces}
        openings = validate_spec(spec)
        for name in ("front", "back", "left", "right"):
            rotation, center, length, normal = _wall_frame(name, spec.width, spec.depth)
            tangent = rotation[:2, 0]
            def slab(a, b):
                # 壁・柱・桟の厚みを含む。回転した建物をワールド軸の箱に広げない。
                p = center[:2] + tangent*a
                q = center[:2] + tangent*b
                return (*np.minimum(p, q)-.135, *np.maximum(p, q)+.135)

            gap = -length/2
            for op in sorted((q for q in openings if q["wall"] == name and
                              q["floor"] == 0 and q["kind"] == "door"), key=lambda q:q["u_center"]):
                u, half = op["u_center"], op["width"]/2
                # 間口だけは厚みで狭めず、枠の内側まで開ける。
                self.walls.append(slab(gap, u-half-.135))
                gap = u+half+.135
                self.doors.append((slab(u-half, u+half), op["height"], op["sill"]))
                step = stairs[op["id"]]
                tread = step["tread_m"]
                entry = center[:2] + tangent*u
                self.panels.append((entry,tangent,normal[:2],op))
                for i in range(step["steps"]):
                    p = entry + normal[:2]*(.09+(i+.5)*tread)
                    extent = abs(tangent)*(half+.18) + abs(normal[:2])*(tread/2+.01)
                    self.stairs.append((*p-extent, *p+extent,
                                        tops[f"step_{op['id']}_{i}"]))
            self.walls.append(slab(gap, length/2))
        self.reach = math.hypot(self.hx, self.hy)+.3

    def slide(self,i,opened):
        part,closed,delta=self.sliders[i]
        part.V[:]=closed+delta*float(opened)
        self.opened[i]=opened
        return part

    def toggle(self,p,radius=.22,others=()):
        if self.level or self.on is not None:
            return
        x,y=self.local(*p)
        for i,(entry,tangent,normal,op) in enumerate(self.panels):
            offset=np.array([x,y])-entry
            if np.linalg.norm(offset)>1.65:
                continue
            if abs(offset@normal)<radius+(.2 if self.opened[i] else .11):
                return  # 人を挟まない
            for other in others:
                v=np.asarray(self.local(*other))-entry
                if abs(v@normal)<radius+.2 and abs(v@tangent)<op["width"]/2+radius:
                    return
            return self.slide(i,not self.opened[i])

    def travel(self,p):
        if not self.flight:
            return
        x,y=self.local(*p)
        half,a,b,n=self.flight
        if self.on is None:
            if a<y<b and -half<x<half:
                self.on=max(0,min(self.spec.floors-2,self.level-int(x>0)))
        elif x>=half or x<=-half:
            self.level=self.on+int(x>=half)
            self.on=None
        if abs(y)>self.hy+.35 or abs(x)>self.hx+.35:
            self.level=0
            self.on=None

    def _height(self,x):
        if self.on is None:
            return self.floor+self.level*self.fh
        half,_,_,n=self.flight
        step=np.clip(np.floor((x+half)*n/(2*half))+1,0,n)
        return self.floor+(self.on+step/n)*self.fh

    def local(self, x, y):
        x, y = x-self.origin[0], y-self.origin[1]
        return x*self.c+y*self.s, y*self.c-x*self.s

    def __call__(self, x, y):
        x, y = self.local(x, y)
        # 基礎の張り出しと階段の外端はメッシュの寸法そのもの。
        if np.ndim(x) == np.ndim(y) == 0:
            if abs(x) <= self.hx+.08 and abs(y) <= self.hy+.08:
                return self._height(x)
            for a,b,c,d,z in self.stairs:
                if a <= x <= c and b <= y <= d:
                    return z
            return -math.inf
        z = np.where((abs(x) <= self.hx+.08) & (abs(y) <= self.hy+.08), self._height(x), -np.inf)
        for a,b,c,d,h in self.stairs:
            z = np.where((x>=a)&(x<=c)&(y>=b)&(y<=d), np.maximum(z,h), z)
        return z

    def push(self, p, radius, height, lift):
        if max(abs(p[0]-self.origin[0]), abs(p[1]-self.origin[1])) > self.reach+radius:
            return p
        x, y = self.local(*p)
        blocks = self.walls.copy()
        for i,(bounds, headroom, sill) in enumerate(self.doors):
            if self.level or self.on is not None or (self.opened and not self.opened[i]) or height+lift > headroom+sill or sill > .22+lift:
                blocks.append(bounds)
        blocks.extend(self.objects[self.level])
        if self.flight:
            half,a,b,n=self.flight
            blocks.extend([(-half,a-.06,half,a+.04),(-half,b,half,self.hy)])
            # 1階の高い端と最上階の低い端からは進入できない。
            if self.on is None:
                if self.level==0:
                    blocks.append((half-.08,a,half,b))
                if self.level==self.spec.floors-1:
                    blocks.append((-half,a,-half+.08,b))
        start = x, y
        for a,b,c,d in blocks:
            dx, dy = x-min(c,max(a,x)), y-min(d,max(b,y))
            dist = math.hypot(dx,dy)
            if dist >= radius:
                continue
            if dist > 1.e-9:
                x += dx*(radius/dist-1)
                y += dy*(radius/dist-1)
            else:
                _,x,y = min((x-a,a-radius,y),(c-x,c+radius,y),(y-b,x,b-radius),(d-y,x,d+radius))
        if start == (x,y):
            return p
        return np.array([self.origin[0]+x*self.c-y*self.s, self.origin[1]+x*self.s+y*self.c])
