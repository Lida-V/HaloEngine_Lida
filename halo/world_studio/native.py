"""任意の操作用ライブラリ。作品の保存内容と制作出力は変更しない。"""
import ctypes as ct
import math
import os
import sys
import numpy as np
from ..core.geom import ROOT


def load():
    if os.getenv("HALO_STUDIO_NATIVE")=="0":return None
    ext={"win32":"dll","darwin":"dylib"}.get(sys.platform,"so")
    path=ROOT/"work"/"studio_pose"/("studio_pose."+ext)
    try:
        if (ROOT/"engine"/"studio_pose.cpp").stat().st_mtime>path.stat().st_mtime:return None
        lib=ct.CDLL(str(path))
        i,p,d=ct.c_int,ct.c_void_p,ct.c_double
        lib.ws_mix.argtypes=[i]+[p]*7
        lib.ws_pose.argtypes=[i]+[p]*5
        lib.ws_mix.restype=lib.ws_pose.restype=None
        lib.ws_pair.argtypes=[i,p,p,i,p,p,d,d,p,p]
        lib.ws_skin.argtypes=[i,p,p,p]
        lib.ws_skin.restype=None
        lib.ws_faces.argtypes=[i,p,p,i,p,p,d,d,p]
        lib.ws_faces.restype=d
        lib.ws_submit.argtypes=[p,p,i,p,i,p]
        return lib
    except (AttributeError,OSError):return None


LIB=load()


def accelerate(clips):
    """待機・歩き・走りをフレーム順に並べ、3周期の補間と骨の配置を一括処理。"""
    if not LIB or getattr(clips,"gait_lead",0.):return
    from ..play import WALK,RUN,Clips
    names=("idle","walk","run")
    n=len(clips.par)
    frames=[]
    layout=[]
    offset=0
    for name in names:
        d,p=clips.kind[name]
        k=d.shape[1]
        frames.append(np.concatenate((d.reshape(n,k,9),p),axis=2).transpose(1,0,2))
        layout.append((name,offset,k))
        offset+=k
    bank=np.ascontiguousarray(np.concatenate(frames),np.float64)
    placed=[(int(j),int(clips.par[j])) for level in clips.levels for j in level]
    done={j for j,_ in placed}
    hierarchy=np.asarray(placed+[(j,-1) for j in range(n) if j not in done],np.int32)
    H=np.ascontiguousarray(clips.rig.H,np.float64)
    ix=(ct.c_int*6)()
    w=(ct.c_double*6)()
    args=(n,bank.ctypes.data,ix,w,hierarchy.ctypes.data,H.ctypes.data)
    def step(dt,speed):
        if clips.air is not None:return Clips.step(clips,dt,speed)
        # 先に位相を更新し、歩きと走りの接地の時刻をそろえる。
        r=min(1.,max(0.,(speed-WALK)/(RUN-WALK)))
        v=min(1.,max(0.,speed/WALK))
        mix=clips.mix
        a=1-math.exp(-dt*9)
        for name,target in zip(names,(1-v,v*(1-r),v*r)):
            mix[name]+=(target-mix[name])*a
        idle=clips.t["idle"]=(clips.t["idle"]+dt/clips.time["idle"])%1
        g=mix["walk"]+mix["run"]
        if g>1.e-3:
            f=mix["run"]/g
            stride=WALK*clips.time["walk"]*(1-f)+RUN*clips.time["run"]*f
            clips.move=(clips.move+dt*max(speed,.35*WALK)/stride)%1
        for k,(name,start,count) in enumerate(layout):
            amount=mix[name] if mix[name]>1.e-3 else 0.
            x=(clips.move if k else idle)*count
            j=int(x)
            ix[k*2]=start+j%count
            ix[k*2+1]=start+(j+1)%count
            w[k*2]=amount*(1-(x-j))
            w[k*2+1]=amount*(x-j)
        # 生存期間は呼出側のD,Pに従う。前コマの足や布が参照する間は再利用しない。
        d=np.empty((n,3,3))
        p=np.empty((n,3))
        LIB.ws_mix(*args,d.ctypes.data,p.ctypes.data)
        return d,p
    clips._studio_buffers=(bank,hierarchy,H)
    clips.step=step


def pose(rig,d,p,root):
    if not LIB:return rig.matrices(d[:,None],p[:,None],0,root)
    d,p,h,root=[np.ascontiguousarray(q,np.float64) for q in (d,p,rig.H,root)]
    n=len(h)
    if d.shape!=(n,3,3) or p.shape!=(n,3) or h.shape!=(n,3) or root.shape!=(4,4):
        raise ValueError("人物の骨配列の寸法が一致しません")
    out=np.empty((n,3,4),np.float32)
    LIB.ws_pose(n,d.ctypes.data,p.ctypes.data,h.ctypes.data,root.ctypes.data,out.ctypes.data)
    return out


class Command(ct.Structure):
    _fields_=[("mesh",ct.c_int),("first",ct.c_int),("count",ct.c_int),("pad",ct.c_int),("data",ct.c_void_p)]


def batch(g):
    """人物を描く直前の頂点部分更新と骨パレット送信を、順序を保って一度で発行。"""
    if not LIB:return
    r=g.st.R
    if not all(isinstance(getattr(r.d,k,None),ct._CFuncPtr) for k in ("hr_update_part","hr_bones")):return
    upload,send,original=r._upload,r.bones,r.pose
    commands=(Command*256)()
    refs=[]
    g.studio_batches=0
    g.studio_commands=0
    def queue(mesh,vertices,old,lo,hi):
        nonlocal commands
        if hi<=lo:return
        if old is not None:raise ValueError("差分転送は個別更新で行ってください")
        if len(refs)==len(commands):
            larger=(Command*(2*len(commands)))()
            ct.memmove(larger,commands,ct.sizeof(commands))
            commands=larger
        size=vertices.dtype.itemsize
        commands[len(refs)]=Command(mesh,lo,hi-lo,0,vertices.ctypes.data+lo*size)
        refs.append(vertices)
        stats=r.upload_stats
        stats["calls"]+=1
        stats["bytes"]+=(hi-lo)*size
        stats["previous_bytes"]+=(hi-lo)*size
    def flush(table):
        if not refs:return send(table)
        r._bind()
        m=np.ascontiguousarray(table,np.float32)
        if m.shape[1:]!=(3,4):raise ValueError("骨行列の形が違います")
        if not LIB.ws_submit(r.d.hr_update_part,r.d.hr_bones,len(refs),commands,len(m),m.ctypes.data):
            raise RuntimeError(r._err())
        g.studio_batches+=1
        g.studio_commands+=len(refs)+1
        r._shade_pose=m
        refs.clear()
    def submit(fn,*a,**kw):
        if r.partial_uploads is True or not g.studio_batch_enabled:return fn(*a,**kw)
        r._upload=queue
        try:
            result=fn(*a,**kw)
            if refs:raise RuntimeError("人物の頂点命令が残っています")
            return result
        finally:
            r._upload=upload
            refs.clear()
    g.studio_batch_enabled=True
    r._submit_pose=submit
    r.pose=lambda *a,**kw:submit(original,*a,**kw)
    r.bones=flush
