# Copyright (c) 2026 Lida
"""操作中の固定ステップ用。engine/live_pose.inl の配列と引数に対応。"""
import ctypes as ct
from functools import lru_cache
import numpy as np
from ..core.geom import dll,unit

enabled=True


@lru_cache(None)
def _function(name,signature,result=None):
    f=getattr(dll(),"hl_"+name,None)
    if f:
        f.argtypes=[dict(i=ct.c_int,p=ct.c_void_p,d=ct.c_double)[k] for k in signature]
        f.restype=result
    return f


def _pose(D,P):
    return (D.dtype==P.dtype==np.float64 and D.flags.c_contiguous and P.flags.c_contiguous
            and D.flags.writeable and P.flags.writeable and D.shape==(len(P),3,3) and P.shape==(len(P),3))


def place(c,D,P):
    if not enabled or not _pose(D,P):return False
    fn=_function('place','ipppp')
    if not fn:return False
    if not hasattr(c,'_links'):
        ids=np.concatenate(c.levels)
        c._links=np.column_stack((ids,c.par[ids])).astype(np.int32)
        c._rest=np.ascontiguousarray(c.rig.H[ids]-c.rig.H[c.par[ids]],float)
    fn(len(c._links),c._links.ctypes.data,c._rest.ctypes.data,D.ctypes.data,P.ctypes.data)
    return True


def swing(q,D,P):
    fn=_function('swing','ippppppppp') if enabled else None
    if not fn:return q.pose(D,P)
    F=D.shape[1]
    if not hasattr(q,'_swing'):
        i=q.rig.i
        H=q.rig.H
        hip=i['Pelvis']
        legs=[i['UpperLeg.'+s] for s in 'LR']
        data=np.zeros((q.N+2,3))
        for k,s in enumerate('LR'):
            v=H[i['LowerLeg.'+s]]-H[legs[k]]
            data[k]=v/(np.linalg.norm(v)+1e-12)
        v=H[q.K[q.sk,0]]-H[hip]
        angle=np.arctan2(v[:,1],v[:,0])
        data[2+q.sk]=np.c_[np.cos(angle),np.sin(angle),np.ones(len(angle))]
        links=np.c_[q.K[:,0],q.par%len(H)]
        ids=np.r_[q.N,len(q.cap_ids),hip,legs,q.cap_ids,links.ravel()].astype(np.int32)
        q._swing=(ids,data,np.ascontiguousarray(q.cap_ends,float))
        q._frames={}
    if F not in q._frames:
        q._frames[F]=dict(A=np.empty((F,len(q.cap_ids),3)),B=np.empty((F,len(q.cap_ids),3)),
                          root=np.empty((q.N,F,3)),drive=np.empty((q.N,F,3,3)))
    result=q._frames[F]
    D,P=np.ascontiguousarray(D,float),np.ascontiguousarray(P,float)
    fn(F,*(x.ctypes.data for x in (*q._swing,D,P,*result.values())))
    q.lean(D,P,result['drive'])      # 体の側に残る髪（snug）だけ
    if q.guard:return result|dict(gD=D[q.guard.all],gP=P[q.guard.all])
    return result


def clearance(arm,cloth,sign,scale,reference):
    fn=_function('clear','ipipdd',ct.c_double) if enabled else None
    if not fn:return reference(arm,cloth,sign,scale)
    a,b=np.ascontiguousarray(arm,float),np.ascontiguousarray(cloth,float)
    return fn(len(b),b.ctypes.data,len(a),a.ctypes.data,sign,scale)


def _helpers(rig,D):
    from ..body.rig import BodyRig
    fn=_function('helpers','ppp',ct.c_int)
    from ..core.rig import Rig
    if fn and type(rig) is Rig and 'KneeBend.L' in rig.i and 'KneeBend.R' in rig.i:
        if not hasattr(rig,'_knee_ids'):
            rig._knee_ids=np.array([rig.i[n+'.'+s] for s in 'LR' for n in
                                    ('UpperLeg','LowerLeg','KneeBend')],np.int32)
        if fn(D.ctypes.data,rig._knee_ids.ctypes.data,None):return
    if fn and type(rig) is BodyRig:
        if not hasattr(rig,'_twists'):
            ids,axes=[],[]
            for side in 'LR':
                ids.extend(rig.i[n+'.'+side] for n in ('UpperLeg','LowerLeg','KneeBend'))
            for s in ('.L','.R'):
                for a,b,name in [('Shoulder'+s,'UpperArm'+s,'UpperArm'),('Pelvis','UpperLeg'+s,'UpperLeg'),
                                 ('Forearm'+s,'Hand'+s,'Forearm')]:
                    ids.extend(rig.i[n] for n in (a,b,name+'Twist1'+s,name+'Twist2'+s))
                    j=rig.i[a if name=='Forearm' else b]
                    axes.append(unit(rig.T[j]-rig.H[j]))
            rig._twists=np.array(ids,np.int32),np.array(axes,float)
        if fn(D.ctypes.data,*(a.ctypes.data for a in rig._twists)):return
    rig.helpers(D,{'ElbowBend.L','ElbowBend.R'})


def sole(fit,game,D,P,dt,root,plant):
    if not enabled or dt<=0 or not _pose(D,P):return False
    feet=fit.work.feet
    if feet is not None and (len(feet)!=2 or any(not x or x[-1] is not None for x in feet)):return False
    fn=_function('ground','iippppddpppppd',ct.c_int)
    if not fn:return False
    if not hasattr(fit,'_shoes'):
        ids=np.array([[*bones,len(points[0]),tip] for (bones,_,points),tip in zip(fit.legs,fit.contact)],np.int32)
        lengths=np.array([x[1] for x in fit.legs],float)
        shoe=np.ascontiguousarray(np.concatenate([np.stack(x[2],1) for x in fit.legs]),float)
        fit._shoes=ids,lengths,shoe
        fit._state=np.zeros((2,5))
        fit._turn=np.empty((2,23))
    state=fit._state
    state[:,3:]=fit.shift
    for i,pin in enumerate(fit.pins):
        if pin is not None and pin.deck is not None:return False
        state[i,0]=-1 if pin is None else pin.point
        if pin is not None:state[i,1:3]=pin.xy
    root=np.ascontiguousarray(root,float)
    steps=idle_ptr=None
    if feet is not None:
        if not hasattr(fit,'_idle'):
            fit._idle=np.ascontiguousarray(game.clips.kind['idle'][0][:,0],float)
        for row,(xy,angle,lift,old,blend,_) in zip(fit._turn,feet):
            row[:5]=xy[0],xy[1],angle,lift,blend
            row[5:]=old.ravel()
        steps=fit._turn.ctypes.data
        idle_ptr=fit._idle.ctypes.data
    adjusted=fn(len(P),fit.rig.i['Pelvis'],*(x.ctypes.data for x in fit._shoes),root.ctypes.data,
                fit.scale,dt,state.ctypes.data,D.ctypes.data,P.ctypes.data,steps,idle_ptr,fit.half)
    fit.work.feet=None
    fit.shift[:]=state[:,3:]
    for i,row in enumerate(state):
        fit.supports[i]=None
        fit.pins[i]=None if row[0]<0 else plant(None,int(row[0]),row[1:3].copy())
    if adjusted:
        _helpers(fit.rig,D)
        game.clips.place(D,P)
    return True
