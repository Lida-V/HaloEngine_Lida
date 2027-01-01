"""EI13〜14 物理を一度だけ計算し、描画と音は同じ記録を読む。"""
from pathlib import Path
import argparse, hashlib, json, subprocess, wave
import numpy as np
from .events import Timeline
from .rubble import Collapse
from ..vfx.fracture import Structure
from ..acoustics import load
from ..acoustics.synth import Synth, SR

ROOT=Path(__file__).resolve().parents[2]
DEFAULT=ROOT/"projects/ei_storm/storm.json"
TOTAL=720


def bake(d,out,portable=False):
    s=Collapse(d["wall"],d["hit"],portable=portable)
    if s.start!=240: raise ValueError("EI13の落雷は2秒目に固定")
    names=s.names
    poses=[s.poses()]
    rows=[]
    seen=set()
    for tick in range(s.start,TOTAL):
        for event in s.step():
            if (event["kind"]=="contact.begin" and event["b"].startswith("ground")
                    and event["a"] not in seen and s.broken[names.index(event["a"])]):
                rows.append(event)
                seen.add(event["a"])
        poses.append(s.poses())
    s.world.close()
    if not rows: raise ValueError("地上の接触がありません")
    np.save(out/"poses.npy",np.array(poses))
    data=dict(portable=portable,poses_sha256=hashlib.sha256((out/"poses.npy").read_bytes()).hexdigest(),
              start=s.start,ids=["wall",*names],events=rows,wall=d["wall"],hit=d["hit"])
    (out/"events.json").write_text(json.dumps(data,indent=2),"utf8")
    return data


def transport(data,fps,pause=None):
    t=Timeline(data["ids"])
    t.insert(data["events"])
    log=[[],[]]
    sinks={"particles":lambda e:log[0].append(e.payload),"audio":lambda e:log[1].append(e.payload)}
    for frame in range(6*fps):
        tick=(frame+1)*(120//fps)-1
        if pause is not None and t.tick<pause<=tick:
            t.advance(pause,sinks)
            t=Timeline.restore(json.loads(json.dumps(t.snapshot())))
            t.insert(data["events"])
        t.advance(tick,sinks)
    if log[0]!=log[1] or len(log[0])!=len(data["events"]):
        raise RuntimeError("音と火花の接触が不一致")
    return log[0]


def audio(d,out,events):
    synth=Synth(load(out,design={"device":"cpu"}),out)
    mix=np.zeros((SR*6,2))
    stamps=[]
    def send(e,x):
        index=round(e["t"]*SR)
        signal=synth.render(e)[:max(0,len(mix)-index)]
        pan=np.clip(x/5,-1,1)
        mix[index:index+len(signal)]+=signal[:,None]*np.sqrt([1-pan,1+pan])
        return index
    thunder=send(dict(kind="blast",t=d["hit"]["t"]+d["thunder_delay"],gain=1.35),0)
    for e in events:
        t=(e["tick"]+e["fraction"])/120
        index=send(dict(kind="hit",t=t,material="stone",size=.43,
                        gain=.35*min(1,(e["impulse_Ns"]/60)**.4)),e["point_m"][0])
        stamps.append(dict(body=e["a"],tick=e["tick"],sample=index))
    mix*=.85/max(.01,abs(mix).max())
    with wave.open(str(out/"audio.wav"),"wb") as wav:
        wav.setparams((2,2,SR,0,"NONE",""))
        wav.writeframes(np.rint(32767*mix).astype("<i2").tobytes())
    return dict(thunder_sample=thunder,hits=stamps)


def bake_or_read(d,out,reuse,portable=False):
    data=json.loads((out/"events.json").read_text("utf8")) if reuse else bake(d,out,portable)
    if reuse and portable and not data.get("portable",False):
        raise ValueError("この姿勢は --portable で計算されていません")
    if d["wall"]!=data["wall"] or d["hit"]!=data["hit"]:
        raise ValueError("物理の入力が変更されました。再計算してください")
    if hashlib.sha256((out/"poses.npy").read_bytes()).hexdigest()!=data.get("poses_sha256"):
        raise ValueError("姿勢とイベントの組み合わせが違います。再計算してください")
    if not 0<=d["thunder_delay"]<4:
        raise ValueError("雷鳴の遅延は0秒以上4秒未満です")
    events=transport(data,24)
    for fps in (24,30,60):
        for pause in (None,239,events[0]["tick"]):
            if events!=transport(data,fps,pause):
                raise RuntimeError("保存復元または再生速度で接触列が変化しました")
    report=audio(d,out,events)
    report.update(first=events[0]["tick"],count=len(events),checks=9)
    (out/"sync.json").write_text(json.dumps(report,indent=2),"utf8")
    print("EI13",len(events),events[0]["tick"],flush=True)
    return events


def render(d,out,events,style,fps,size,stills):
    from ..core.render import Renderer,perspective,look_at,save
    from ..spec import normalize
    from ..vfx.setting import box,floor
    from ..vfx import read,light
    from ..vfx.scene import Clip
    from ..pipeline import make_flat_box
    from ..core.geom import Material
    from ..physics.shapes import quat_to_mat
    from ..core.geom import lin
    poses=np.load(out/"poses.npy",allow_pickle=False)
    wall=Structure(dict(d["wall"],hits=[d["hit"]]))
    setup=normalize(dict(world=dict(sky=d["sky"]),look=dict(preset=style,bloom=.34,reflect=0.)))
    r=Renderer()
    pavement=floor(28,36)
    for i,m in enumerate(pavement.mats):
        m.color=(.17+.02*i,.18+.02*i,.205+.02*i)
        m.relief=("stone",.32,.004)
    r.add(pavement)
    for i,x in enumerate((-5.5,5.5)):
        for j in range(6):
            y=-2+2.65*j
            r.add(box(f"column{i}_{j}",[x-.34,y-.3,0],[x+.34,y+.3,3.7],(.24,.27,.38)))
            r.add(box(f"capital{i}_{j}",[x-.49,y-.45,3.65],[x+.49,y+.45,3.9],(.65,.43,.21)))
    for j in range(21):
        x=(j-10)*2
        r.add(box(f"far{j}",[x-1,18,0],[x+.98,21,1.2+(j*7%11)*.41],(.16,.20,.29)))
    r.add(box("foundation",[-35,-30,-.22],[35,35,-.015],(.18,.20,.27)))
    parts=[]
    for i,row in enumerate(wall.a[:wall.n]):
        role=wall.kinds[i]
        color={"cap":"#33445e","trim":"#c99443"}.get(role,["#967358","#b99779","#ad8464","#caab83"][i%4])
        p=make_flat_box(f"shard{i}",row[18:21]*.98,Material(name=f"brick{i}",color=tuple(lin(color)),role="world",world=True,ink=.5))
        p.mats[0].relief=("stone",.23,.003)
        parts.append(p)
    bolt=Clip(read("bolt"))
    spark=Clip(dict(seed=72,fps=24,frames=24,columns=6,size=128,target=[0,0,0],height=2,yaw=0,pitch=0,
        layers=[dict(type="particles",name="spark",count=12,life=.42,width=.038,speed=2.8,
                     lift=3.8,colors=d["sparks"],floor=0,bounce=.16,trail=4,glow=.86),
                dict(type="particles",name="dust",count=6,life=.97,width=.32,speed=.68,lift=.94,
                     gravity=[0,0,-.08],opacity=.39,colors=["#85756e","#e5d2b3"],
                     material=dict(map="puff",blend="over",size=[[0,.13],[1,1.4]]))]))
    spark.prepare(16000000)
    proj=perspective(45,size[0]/size[1])
    def draw(tick,angle=None):
        seconds=tick/120
        pose=poses[max(0,tick-240)]
        for p,row in zip(parts,pose):
            v=p.V@row[3:].reshape(3,3).T+row[:3]
            r.add(p,V=v)
        if angle is not None:
            ang=np.radians(angle)
            distance=4.85 if angle==90 else 8
            view=look_at([distance*np.sin(ang),-distance*np.cos(ang),2.25],[0,0,1.4])
        elif tick<480:
            view=look_at([2.8-seconds*.3,-9+seconds*.53,1.3],[0,0,2.09-seconds*.16])
        else:
            view=look_at([-4,-5.5,2.1],[0,-.4,.78])
        layers=light.Layers()
        lamps=[]
        if 2<=seconds<2.62:
            group=bolt.sample(seconds-2+.15,[-.55,-.45,.55],1.85)
            layers.extend(group)
            lamps.extend(group.lamps)
        for e in events:
            elapsed=seconds-(e["tick"]+e["fraction"])/120
            if 0<=elapsed<1:
                at=e["point_m"].copy()
                at[2]=max(.015,at[2])
                layers.extend(spark.sample(elapsed,at,float(np.clip((e["impulse_Ns"]/40)**.22,.45,1.4))))
        layers.lamps=light.limit(lamps)
        return r.frame(view,proj,setup["world"]["sky"],setup["look"],size,ss=1,time=seconds,
                       focus=[0,0,1],radius=7,vfx=layers,flash=max(0,1-abs(seconds-2)*7)*.6)
    picks=[0,210,245,288,355,515]
    images=[draw(i) for i in picks]
    save(out/(style+".png"),np.vstack([np.hstack(images[:3]),np.hstack(images[3:])]))
    save(out/(style+"_views.png"),np.vstack([np.hstack([draw(t,a) for a in (0,45,90,180)]) for t in (180,320)]))
    if stills: return
    args=["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{size[0]}x{size[1]}",
          "-r",str(fps),"-i","-","-i",str(out/"audio.wav"),"-c:v","libx264","-threads","3","-preset","fast",
          "-crf","17","-pix_fmt","yuv420p","-c:a","aac","-movflags","+faststart",str(out/(style+".mp4"))]
    with subprocess.Popen(args,stdin=subprocess.PIPE) as pipe:
        try:
            for frame in range(6*fps):
                pipe.stdin.write(draw(frame*(120//fps)).tobytes())
        finally:
            pipe.stdin.close()
        if pipe.wait(): raise RuntimeError("動画の作成に失敗")


if __name__=="__main__":
    cmd=argparse.ArgumentParser()
    cmd.add_argument("--design",type=Path,default=DEFAULT)
    cmd.add_argument("--out",type=Path,default=ROOT/"work/EI13")
    cmd.add_argument("--portable",action="store_true",help="破断直後の速度を小数12桁にそろえてOS間で比較")
    cmd.add_argument("--reuse",action="store_true")
    cmd.add_argument("--look",choices=("real","toon","clay"))
    cmd.add_argument("--stills",action="store_true")
    cmd.add_argument("--fps",type=int,choices=(24,30,60),default=24)
    a=cmd.parse_args()
    import sys, shutil
    from .runtime import verify
    try:
        verify()
    except (ValueError,KeyError,RuntimeError,OSError) as exc:
        cmd.error(str(exc))
    if a.look and sys.platform!="win32":
        cmd.error("描画にはWindowsのDirect3D 11が必要です。--look を外すと姿勢と音を生成できます")
    if a.look and not a.stills and not shutil.which("ffmpeg"):
        cmd.error("動画にはFFmpegが必要です。--stills で静止画だけ生成できます")
    d=json.loads(a.design.read_text("utf8"))
    a.out.mkdir(exist_ok=True,parents=True)
    events=bake_or_read(d,a.out,a.reuse,a.portable)
    if a.look: render(d,a.out,events,a.look,a.fps,(640,360),a.stills)
