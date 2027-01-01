"""LT17〜23 材質の指定、屈折による光束の投影、視錐台内の灯りの分割。"""
from functools import lru_cache
import numpy as np
from . import check,fields,fail,number
from ..core.geom import unit,lin,ptr

FEATURES=("caustic","bokeh","clustered","indirect")
def validate_features(obj,p):
    c=obj.get("caustic",{})
    if isinstance(c,dict) and c.get("shape")=="mesh":
        if not isinstance(c.get("part"),str) or not c["part"].strip():fail(p+".caustic.part","屈折する部品の名前が必要です")
        if type(c.get("smooth",True)) is not bool:fail(p+".caustic.smooth","true または false")
        c={k:v for k,v in c.items() if k not in ("part","smooth")}
    check(c,dict(shape=("flat","wave","lens","mesh"),center=3,span=(.05,200),distance=(.001,100),
                 ior=(1.,2.6),slope=(0,1.),cycles=(1,24),speed=(-10,10),color=str,
                 strength=(0,10),tolerance=(.001,5)),p+".caustic")
    a=obj.get("bokeh",{})
    check(a,dict(blades=(3,16),angle=(-360,360),roundness=(0,1),near=(0,2),far=(0,2),
                 samples=(32,512)),p+".bokeh")
    for k in ("blades","samples"):
        if k in a and type(a[k]) is not int: fail(p+".bokeh."+k,"整数が必要です")
    if "clustered" in obj and type(obj["clustered"]) is not bool: fail(p+".clustered","true または false")
    n=obj.get("indirect",1)
    if type(n) is not int or not 1<=n<=5: fail(p+".indirect","1〜5回の整数")
    materials=obj.get("materials",{})
    if not isinstance(materials,dict): fail("materials","材質名の対応表が必要です")
    for name,mat in materials.items():
        path="materials."+str(name)
        if not isinstance(name,str) or not name.strip(): fail(path,"材質名が必要です")
        check(mat,dict(anisotropy=(0,1),angle=(-360,360),axis=3,roughness=(.05,1),
                       scatter=(0,1),surface=3,deep=3,thickness=2,diffusion_mm=(.01,50)),path)
        if "diffusion_mm" in mat and not mat.get("scatter"):
            fail(path+".scatter","diffusion_mm には0より大きく1以下の散乱強度を指定してください")
        if "axis" in mat and np.linalg.norm(mat["axis"])<1e-6: fail(path,"軸が短すぎます")
        for k in ("surface","deep","thickness"):
            if k in mat and not all(number(x,.001,200) for x in mat[k]):
                fail(path+"."+k,"光の減衰距離と厚みは0.001〜200mmです")

def material(d):
    t=d.get("thickness",[.35,1.4])
    return np.array([[d.get("anisotropy",0),np.radians(d.get("angle",0)),d.get("roughness",0),"axis" in d],
                     [*unit(d.get("axis",[1,0,0])),d.get("scatter",0)],
                     [*d.get("surface",[.75,.49,.31]),t[0]],
                     [*d.get("deep",[4.8,2.1,1.1]),-1. if "diffusion_mm" in d else t[1]]],np.float32)

@lru_cache(maxsize=4)
def flux(shape,ior,slope,distance,span,cycles,phase):
    # 垂直入射。光束を4点へ配り、境界は周期的に折り返す。強度の平均は1。
    size=256
    y,x=(np.mgrid[0:size*2,0:size*2].astype(np.float32)+.5)/(size*2)-.5
    if shape=="wave":
        k=2*np.pi*cycles
        dx=slope*(np.cos(k*x+phase)+.35*np.sin(k*(x+y)-phase))
        dy=slope*(np.cos(k*y-phase*.6)+.35*np.sin(k*(x+y)-phase))
    elif shape=="lens":
        dx,dy=-2*slope*x,-2*slope*y
    else: return np.ones((size,size),np.float32)
    # 法線=(-dx,-dy,1)。Snellの式で屈折方向を求める。
    cos_i=1/np.sqrt(1+dx*dx+dy*dy)
    eta=1/ior
    offset=(np.sqrt(1-eta*eta*(1-cos_i*cos_i))-eta*cos_i)*cos_i
    shift=distance/span*offset/(eta+offset)
    u,v=(x+shift*dx+.5)*size-.5,(y+shift*dy+.5)*size-.5
    i,j=np.floor(u).astype(int),np.floor(v).astype(int)
    a,b=u-i,v-j
    image=np.zeros(size*size)
    for di,dj,w in ((0,0,(1-a)*(1-b)),(0,1,(1-a)*b),(1,0,a*(1-b)),(1,1,a*b)):
        indices=((j+dj)%size)*size+(i+di)%size
        image+=np.bincount(indices.ravel(),weights=w.ravel(),minlength=size*size)
    from scipy.ndimage import gaussian_filter
    return gaussian_filter((image.reshape(size,size)*.25).astype(np.float32),.9,mode="wrap")

def mesh_flux(r,c):
    """上面の実三角形で屈折し、下の水平面へ投影。範囲外の光は戻さない。"""
    from ..core.geom import Tree
    from scipy.ndimage import gaussian_filter
    name=c['part']
    faces=r._mesh_cache.get(name,{}).get('optical_faces')
    if faces is None or not len(faces):fail("caustic.part","骨を持たない登録済み三角形の部品名が必要です")
    vertices=r.mesh[name][1]['p']
    center=np.asarray(c.get('center',[0,0,0]),float)
    span=c.get('span',4.)
    ior=c.get('ior',1.33)
    smooth=c.get('smooth',True)
    key=(name,tuple(center),span,ior,smooth)
    saved=getattr(r,'_flux_geometry',None)
    if saved is not None and saved[0]==key and saved[1] is faces and np.array_equal(vertices,saved[2]):
        return saved[3]
    tree=Tree(vertices,faces)
    y,x=(np.mgrid[0:512,0:512].reshape(2,-1)+.5)/512-.5
    top=float(vertices[:,2].max())+.01
    o=np.column_stack((center[0]+span*x,center[1]+span*y,np.full(len(x),top)))
    distance,tri=tree.ray(o,[0,0,-1])
    hit=(tri>=0)&(top-distance>center[2])
    normal=tree.normal(tri[hit])
    if smooth and hit.any():
        # XY投影上の重心座標。変形後の頂点で法線を補間して網目の筋を防ぐ。
        from ..core.geom import normals
        indices=faces[tri[hit]]
        a,b,d=tree.V[indices,:2].transpose(1,0,2)
        ab,ad,aq=b-a,d-a,o[hit,:2]-a
        def cross(u,v):return u[:,0]*v[:,1]-u[:,1]*v[:,0]
        det=cross(ab,ad)
        valid=abs(det)>1e-15
        det[~valid]=1.
        s,t=cross(aq,ad)/det,cross(ab,aq)/det
        weights=np.stack((1-s-t,s,t),axis=1)
        n=normals(tree.V,faces,None)
        interpolated=np.einsum("ij,ijk->ik",weights,n[indices])
        valid&=np.linalg.norm(interpolated,axis=1)>.001
        normal[valid]=unit(interpolated[valid])
    normal[normal[:,2]<0]*=-1
    eta=1./ior
    cos=normal[:,2]
    coeff=eta*cos-np.sqrt(np.maximum(0,1-eta*eta*(1-cos*cos)))
    offset=coeff*(top-distance[hit]-center[2])/(eta-coeff*cos)
    points=(o[hit,:2]-center[:2]+offset[:,None]*normal[:,:2])/span
    u,v=((points+.5)*256-.5).T
    i,j=np.floor(u).astype(int),np.floor(v).astype(int)
    a,b=u-i,v-j
    image=np.zeros(256*256)
    for di,dj,weight in ((0,0,(1-a)*(1-b)),(0,1,(1-a)*b),(1,0,a*(1-b)),(1,1,a*b)):
        valid=(i+di>=0)&(i+di<256)&(j+dj>=0)&(j+dj<256)
        pixels=(j[valid]+dj)*256+i[valid]+di
        image+=np.bincount(pixels,weights=weight[valid],minlength=image.size)
    tex=gaussian_filter((image.reshape(256,256)*.25).astype(np.float32),.9,mode='constant')
    r._flux_geometry=(key,faces,vertices.copy(),tex)
    return tex

def mask_grid(lights,view,proj):
    # 投影箱の各面と球の距離を照合。境界の両側に登録して取りこぼしを防ぐ。
    masks=np.zeros((8,9,16,4),np.uint32)
    if not lights:return masks
    data=np.asarray([[*l[:3],l[5]] for l in lights],float)
    x,y,z=(data[:,:3]@view[:3,:3].T+view[:3,3]).T
    depth=-z[:,None]
    radius=data[:,3:4]+.0001
    def slabs(coord,m,axis):
        edges=(np.linspace(-1,1,m+1)+proj[axis,2])/proj[axis,axis]
        d=(coord[:,None]-depth*edges)/np.sqrt(1+edges**2)
        return (d[:,:-1]>=-radius)&(d[:,1:]<=radius)
    slices=2.**np.arange(-3,6)
    gz=(depth+radius>=slices[:-1]) & (depth-radius<=slices[1:])
    cells=gz[:,:,None,None] & slabs(x,16,0)[:,None,None,:] & slabs(y,9,1)[:,None,:,None]
    packed=np.packbits(cells,axis=0,bitorder="little")
    masks.view(np.uint8)[:,:,:,:len(packed)]=np.moveaxis(packed,0,-1)
    return masks

def bind(r,a,data,view,proj,mode):
    b=data.get("bokeh")
    if b:
        a[544]=[b.get("blades",6),np.radians(b.get("angle",0)),b.get("near",1),b.get("far",1)]
        a[545,:2]=[b.get("roundness",.12),b.get("samples",192)]
    c=data.get("caustic")
    if mode==1 and c and c.get("strength",1)>0:
        a[546]=[*c.get("center",[0,0,0]),c.get("strength",1)]
        a[547,:2]=[c.get("span",4),c.get("tolerance",.03)]
        a[548,:3]=lin(c.get("color","#d5faff"))
        shape=c.get("shape","wave")
        phase=data["seconds"]*c.get("speed",1) if shape=="wave" else 0.
        tex=mesh_flux(r,c) if shape=="mesh" else flux(shape,c.get("ior",1.33),c.get("slope",.22),c.get("distance",.6),
                 c.get("span",4),c.get("cycles",5),phase)
        if getattr(r,"_caustic",None) is not tex:
            if not r.d.hr_caustic(ptr(tex)):raise RuntimeError(r._err())
            r._caustic=tex
    if data.get("clustered") and len(r._lt_lights):
        a[549]=[*(-view[:3,:3].T@view[:3,3]),1]
        grid=mask_grid(r._lt_lights,view,proj)
        a[640:1792].view(np.uint32)[:]=grid.reshape(-1,4)
        r.light_stats["mean_candidates"]=float(np.unpackbits(grid.view(np.uint8)).sum()/1152.)
    a[550,0]=data.get("indirect",1)
