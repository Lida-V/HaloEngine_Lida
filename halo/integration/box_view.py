"""簡易確認図。箱の姿勢、透視投影、深度、地面への影をCPUで更新する。"""
import ctypes as ct
import numpy as np
from ..physics.rapier import D,P


class BoxView:
    def __init__(self,wall,size=(960,540),yaw=22,clay=False):
        w,h=size
        if not all(type(i)==int and 16<=i<=4096 for i in size) or not np.isfinite(yaw):
            raise ValueError("描画寸法かカメラ角が不正です")
        self.half=np.ascontiguousarray(wall.wall.a[:wall.count,18:21]-.002)
        self.lib=wall.lib
        self.lib.ei_box_preview.argtypes=[D,D,ct.c_int,D,ct.c_int,ct.c_int,P,P,ct.c_int]
        self.lib.ei_box_preview.restype=ct.c_int
        self.clay=int(clay)
        self.size=size
        boxes=wall.wall.initial[:wall.count]
        low=(boxes[:,:3]-boxes[:,18:21]).min(0)
        high=(boxes[:,:3]+boxes[:,18:21]).max(0)
        center=(low+high)*.5
        yaw=np.radians(yaw)
        distance=max(5.,1.08*(high[0]-low[0]),1.8*(high[2]-low[2]))
        eye=center+[distance*np.sin(yaw),-distance*np.cos(yaw),max(3.,distance*.25)]
        forward=center-eye
        forward/=np.linalg.norm(forward)
        right=np.cross(forward,[0.,0.,1.])
        right/=np.linalg.norm(right)
        down=np.cross(forward,right)
        f=h*.5/np.tan(np.radians(23.))
        axes=np.stack([w*.5*forward+f*right,h*.5*forward+f*down,forward])
        self.camera=np.r_[np.column_stack([axes,-axes@eye]).ravel(),eye]
        # The camera is fixed for the view's lifetime. Prepare just the empty floor and sky.
        y,x=np.ogrid[:h,:w]
        u=(x+.5-w*.5)/f
        v=(y+.5-h*.5)/f
        t=-eye[2]/np.minimum(-1e-6,forward[2]+down[2]*v)
        a,b=(eye[k]+t*(forward[k]+u*right[k]+v*down[k]) for k in range(2))
        seam=np.minimum(abs(a-np.round(a)),abs(b-np.round(b)))
        grid=np.clip(1-seam*f/t,0,1)
        fade=np.exp(-np.minimum(t,150)*.027)
        self.background=np.empty((h,w,3),np.uint8)
        for k,(sky,ground) in enumerate(zip([207,221,231],[133,147,151])):
            self.background[:,:,k]=np.clip(sky+(ground-18*grid-sky)*fade,0,255)
        self.depth=np.zeros((h,w),np.float32)

    def draw(self,poses):
        p=np.ascontiguousarray(poses,dtype=np.float64)
        if p.shape!=(len(self.half),12) or not np.isfinite(p).all():
            raise ValueError("姿勢を確認してください")
        out=self.background.copy()
        self.depth.fill(0)
        if self.lib.ei_box_preview(p,self.half,len(p),self.camera,*self.size,
                                  out.ctypes.data,self.depth.ctypes.data,self.clay):
            raise RuntimeError("箱の確認図を描画できません")
        return out
