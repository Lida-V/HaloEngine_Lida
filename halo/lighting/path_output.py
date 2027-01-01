"""LT27・28 作品の静止画、映像設計から線形EXRと確認PNGを出力する。"""
from pathlib import Path
import json
import numpy as np
from ..core.geom import lin
from . import resolve,output
from .tracer import Scene

def surfaces(pf,materials,*,dielectrics=False):
    """三角形ごとに重心の色を取得。半透明は中心のαで選別。"""
    from ..pick import _srgb_to_lin01
    count=len(pf.T)
    base=np.zeros((count,3))
    emit=np.zeros_like(base)
    metal=np.zeros(count)
    rough=np.zeros(count)
    valid=np.ones(count,bool)
    actor=np.empty(count,bool)
    ior=np.zeros(count) if dielectrics else None
    profiles=[]
    offset=0
    for part,mats in zip(pf.parts,pf.part_mats):
        n=np.count_nonzero(np.array([m.visible for m in mats])[part.mat])
        section=pf.tri_mat[offset:offset+n]
        for j,m in enumerate(mats):
            idx=np.flatnonzero(section==j)+offset
            if not len(idx):continue
            T=pf.T[idx]
            actor[idx]=pf.base is not None and pf.base.parts.get(part.name) is part
            base[idx]=m.color[:3]
            valid[idx]=m.alpha>=.5
            if m.vcol:base[idx]*=pf.col[T].mean(1)
            if m.texture is not None:
                tex=np.asarray(m.texture)
                uv=pf.uv[T].mean(1)%1.
                h,w=tex.shape[:2]
                rgba=tex[(uv[:,1]*h).astype(int)%h,(uv[:,0]*w).astype(int)%w]
                base[idx]*=_srgb_to_lin01(rgba[:,:3]/255.)
                if rgba.shape[1]>3:valid[idx]&=rgba[:,3]*m.alpha>=127.5
            if dielectrics:
                optical=getattr(m,"pt_ior",1.52 if m.name=="glass" else 0.)
                if optical:
                    ior[idx]=optical
                    valid[idx]=True
            metal[idx]=float(m.role=='metal') if m.metal is None else m.metal
            rough[idx]=materials.get(m.name,{}).get('roughness',m.rough if m.rough is not None else .24)
            emit[idx]=base[idx]*(m.emit+float(m.role=='flat'))
            if m.role=='flat':base[idx]=0
            if "diffusion_mm" in materials.get(m.name,{}):
                profiles.append((idx,materials[m.name]))
        offset+=n
    if offset!=count or not valid.any():raise ValueError('光線追跡に使える不透明面がありません')
    data=dict(V=pf.world_V,T=pf.T[valid],albedo=base[valid],emission=emit[valid],metal=metal[valid],
              rough=rough[valid],actor=actor[valid])
    if dielectrics:data["ior"]=ior[valid]
    if profiles:
        index=np.cumsum(valid)-1
        data["profiles"]=[(index[idx[valid[idx]]],profile) for idx,profile in profiles if valid[idx].any()]
    return data

def frame(st,plan,f,backend):
    from ..pick import build_frame_from_stage
    c=next(c for c in plan.cams if c.start<=f<c.start+c.n)
    i=f-c.start
    shot=plan.shots[plan.cams.index(c)]
    # 世界の更新で移動する灯りも変わる。現在のコマを組み立ててから解決する。
    pf=build_frame_from_stage(st,plan,f,shot_spec=shot,cache_tag="trace")
    sky,_,lamps,report=resolve(st.lighting,st.sky,st.look,st.world.lights,f/plan.fps,shot.get("name"),i/plan.fps)
    data=surfaces(pf,report.get('materials',{}))
    y,p=np.radians([sky['sun_yaw'],sky['sun_pitch']])
    sun=[np.sin(y)*np.cos(p),-np.cos(y)*np.cos(p),np.sin(p)]
    solar=lin(sky["sun_color"])*sky["sun_power"]
    scene=Scene(**data,lamps=lamps,sun=sun,solar=solar,sky=lin(sky['horizon']),backend=backend)
    return scene,(plan.size,c.eye[i],c.view[i],c.fov(i)),report.get('grade',{})

def run(folder,spec,a):
    from ..stage import Stage,ground_color
    from ..pick import clear_cache
    out=Path(a.trace)
    if a.seed<0 or a.spp<1 or not 0<=a.bounces<=32:raise ValueError('spp>=1、seed>=0、bounces=0〜32')
    if a.sequence and a.cut:raise ValueError('--cut は静止画のみ')
    if out.exists() and not a.resume:raise FileExistsError('新しい出力先を指定してください')
    output.tools()
    st=Stage(spec,folder,plan_only=True)
    st.ground=ground_color(st.world)
    if a.sequence:
        m=spec.get('movie')
        if not m:raise ValueError('movie がありません')
        plan=st.plan(m["shots"],m["fps"],tuple(m["size"]))
        if not 0<=a.start<plan.F:raise ValueError('開始コマが範囲外です')
        # 途中出力でも自動露出の履歴を同じカットの先頭から積む。
        c=next(c for c in plan.cams if c.start<=a.start<c.start+c.n)
        shot=plan.shots[plan.cams.index(c)]
        design=st.lighting or {}
        grade=design.get("grade",{})|design.get("cuts",{}).get(shot.get("name"),{}).get("grade",{})
        frames=range(c.start if grade.get("auto") else a.start,plan.F)
    else:
        q=next((q for q in spec['stills'] if not a.cut or q['name']==a.cut),None)
        if not q:raise ValueError('該当する静止画がありません')
        t=float(q.get('t',.5))
        shot={k:v for k,v in q.items() if k not in ('t','size')}
        shot['seconds']=max(float(q.get('seconds',2.5)),t+1/24)
        plan=st.plan([shot],24,tuple(q.get('size',(1280,720))))
        frames=[min(round(t*24),plan.F-1)]
    marker=out/'trace.json'
    params=dict(version=1,sequence=a.sequence,cut=a.cut,seed=a.seed,bounces=a.bounces,folder=str(Path(folder).resolve()))
    if a.resume:
        if not marker.exists() or json.loads(marker.read_text('utf8'))!=params:raise ValueError('再開条件または保存先が違います')
    else:
        out.mkdir(parents=True)
        marker.write_text(json.dumps(params,indent=2,ensure_ascii=False),'utf8')
    ev=None
    written=0
    starts={cam.start for cam in plan.cams}
    for f in frames:
        if f in starts:ev=None
        warming=a.sequence and f<a.start
        base=out/f'{f if a.sequence else 0:06d}'
        scene,camera,cfg=frame(st,plan,f,a.backend)
        try:
            state=None if warming else base.with_suffix('.npz')
            samples=scene.integrate(camera,a.spp,a.seed,a.bounces,state,a.resume)
            rgb=samples[:,:,0]
            meter=rgb@np.array([.2126,.7152,.0722],np.float32)
            ev=output.expose(meter,cfg,ev,1./plan.fps if a.sequence else 0.)
            if warming:continue
            written+=1
            output.write(base,np.dstack((rgb,meter)),cfg,ev,folder)
            if a.denoise:
                from .denoise import clean,detail
                filtered=clean(samples)
                if a.preserve_lines:filtered=detail(samples,filtered)
                output.write(base.with_name(base.name+'_clean'),np.dstack((filtered,meter)),cfg,ev,folder)
            result=dict(frame=f,spp=a.spp,bounces=a.bounces,seed=a.seed,ev=ev,denoised=a.denoise,preserve_lines=a.denoise and a.preserve_lines,
                        backend=scene.rays.backend,fallback=scene.rays.reason,triangles=len(scene.rays.T))
            base.with_suffix('.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),'utf8')
        finally:
            scene.rays.close()
            clear_cache()
    return dict(output=str(out),frames=written,last=result)
