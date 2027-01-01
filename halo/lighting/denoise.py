"""LT28 OIDNのCPUフィルター。制作機だけで遅延ロードする。"""
import ctypes as ct
import os
import numpy as np
from ..core.geom import ROOT

BIN=ROOT/'work/lighting/oidn-2.5.1.x64.windows/bin'
def detail(image,filtered):
    """反射率が急変する線の近くだけ、元の色を一部残す。"""
    guide=image[:,:,1]
    edge=np.zeros(guide.shape[:2],np.float32)
    for axis in (0,1):
        d=np.abs(np.diff(guide,axis=axis)).max(2)
        a=edge if axis==0 else edge.T
        if axis:d=d.T
        np.maximum(a[1:],d,out=a[1:])
        np.maximum(a[:-1],d,out=a[:-1])
    keep=np.clip((edge-.05)*.8,0,.4)
    return filtered+keep[:,:,None]*(image[:,:,0]-filtered)

def clean(image):
    if image.ndim!=4 or image.shape[2:]!=(3,3) or not np.isfinite(image).all():
        raise ValueError('線形色、反射率、法線の3組が必要です')
    h,w=image.shape[:2]
    planes=[np.ascontiguousarray(image[:,:,i],np.float32) for i in range(3)]
    planes.append(np.empty_like(planes[0]))
    if not (BIN/'OpenImageDenoise.dll').is_file():
        raise RuntimeError('python engine/setup_oidn.py を実行してください')
    with os.add_dll_directory(str(BIN)):
        lib=ct.CDLL(str(BIN/'OpenImageDenoise.dll'))
        P,I,C,S=ct.c_void_p,ct.c_int,ct.c_char_p,ct.c_size_t
        def fn(name,ret,*args):
            f=getattr(lib,'oidn'+name)
            f.restype=ret
            f.argtypes=args
            return f
        error=fn('GetDeviceError',I,P,ct.POINTER(C))
        dev=fn('NewDevice',P,I)(1)
        def check():
            msg=C()
            code=error(dev,ct.byref(msg))
            if code:raise RuntimeError(f'OIDN {code}: {msg.value!r}')
        flt=None
        try:
            check()
            if not dev:raise RuntimeError('OIDN CPUデバイスの作成失敗')
            fn('CommitDevice',None,P)(dev)
            check()
            flt=fn('NewFilter',P,P,C)(dev,b'RT')
            check()
            bind=fn('SetSharedFilterImage',None,P,C,P,I,S,S,S,S,S)
            for key,a in zip((b'color',b'albedo',b'normal',b'output'),planes):
                bind(flt,key,a.ctypes.data,3,w,h,0,0,0)
            fn('SetFilterBool',None,P,C,ct.c_bool)(flt,b'hdr',True)
            fn('CommitFilter',None,P)(flt)
            check()
            fn('ExecuteFilter',None,P)(flt)
            check()
            if not np.isfinite(planes[-1]).all():raise RuntimeError('OIDNの出力が有限でありません')
            return planes[-1]
        finally:
            if flt:fn('ReleaseFilter',None,P)(flt)
            if dev:fn('ReleaseDevice',None,P)(dev)
