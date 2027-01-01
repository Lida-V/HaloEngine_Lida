"""リダが歩く同じ96コマで表地3案を比較し、伸びと布の交差を記録する。"""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image,ImageDraw

from ..shade import dress_maps
from .rain_walk import scene,LIDA
from .tailor_show import LOOKS,OUTER,versions
from .output_match import Frames,write_glb

SIZE = (480,640)
FPS = 24


def design():
    from .. import spec
    src = scene(SIZE)
    src["world"] = dict(items=[],ground=dict(type="stone",color="#717c90",
                                             size=45,hills=0,flat=15))
    src["look"].update(preset="real",bloom=.04,reflect=0.,angle_fix=0.,bounce=0.,aperture=0.)
    src["movie"]["shots"] = [dict(name="衣装",seconds=4,place=[0,1.8],
        motion=dict(type="walk",speed=1.05,stop=True),
        camera=dict(target="body",yaw=-25,pitch=4,lens=45,size=.68,
                    to=dict(yaw=135,pitch=4,size=.69)))]
    return spec.normalize(src)


def save(path,data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),"utf8")


def refresh(stage):
    # 表地登録時に描画器が持つ材質と時間方向の履歴を揃えてリセット。
    head = stage.R.face_fill_head
    stage._cleared = True
    stage._ensure_scene()
    stage.R.face_fill_head = head


def render(stage,plan,out):
    from .video import font,write
    label = font(22)
    width,height = SIZE
    with TemporaryDirectory(dir=out) as tmp:
        def path(k,f):
            return Path(tmp)/f"{k}-{f:03}.png"
        for key in LOOKS:
            print("撮影",key,flush=True)
            context = nullcontext()
            if key!="original":
                images = dress_maps.load(out/(key+".glb"),OUTER)
                context = dress_maps.dressed(stage.base.parts,images)
            with context:
                refresh(stage)
                for f,image in enumerate(stage.frames(plan,range(plan.F))):
                    Image.fromarray(image).save(path(key,f),compress_level=1)
        refresh(stage)
        def panels():
            for f in range(plan.F):
                frame = Image.new("RGB",(width*3,height+56),"#131b28")
                d = ImageDraw.Draw(frame)
                for i,(key,text) in enumerate(LOOKS.items()):
                    with Image.open(path(key,f)) as src:
                        frame.paste(src,(width*i,0))
                    d.text((width*(i+.5),height+26),text,font=label,anchor="mm",fill="#fff4de")
                if f in (0,24,48,72,95):
                    frame.save(out/f"walk-{f:02}.png")
                yield np.asarray(frame)
        write(out/"walk.mp4",panels(),FPS,crf=16)


def margins(frames):
    """撮影カメラから見た全身の表示頂点と画面端の余白。単位は画素。"""
    w,h = frames.plan.size
    result = []
    for f in range(frames.plan.F):
        view,proj,_ = frames.camera(f)
        m = proj@view
        v = np.vstack([v[s.used] for s,v in zip(frames.person,frames.vertices(f))])
        clip = v@m[:,:3].T+m[:,3]
        if (clip[:,3]<=0).any():
            raise ValueError(f"{f} コマで人物がカメラの後ろにあります")
        u = clip[:,:2]/clip[:,3:]
        result.append(dict(frame=f,side=float((1-np.abs(u[:,0]).max())*w/2),
                           vertical=float((1-np.abs(u[:,1]).max())*h/2)))
    return result


def strain_sheet(folder):
    """部品ごとの最大伸長コマをGLBで再生し、表地のUVに色分けする。"""
    from .video import font
    from ..core.replay import Replay
    replay = Replay(folder/"gold.glb")
    rows = json.loads((folder/"strain.json").read_text("utf8"))
    colors = ["#364860","#42769a","#39b9b4","#f3c663","#ee794e","#ed435c"]
    labels = ["≤ 1.02","≤ 1.10","≤ 1.25","≤ 1.50","≤ 2.00","> 2.00"]
    canvas = Image.new("RGB",(1296,1200),"#111925")
    d = ImageDraw.Draw(canvas)
    title,body,small = font(29),font(22),font(17)
    d.text((28,18),"表地の伸び   /   部品ごとの最大コマ",font=title,fill="#fff3dc")
    for i,col in enumerate(colors):
        x = 30+i*168
        d.rectangle((x,83,x+26,99),fill=col)
        d.text((x+36,78),labels[i],font=small,fill="white")
    d.text((1258,78),"白い円は最大の面",anchor="rt",font=small,fill="white")
    # 検査用の再生では対象の8部品だけを動かす。元のファイルは変えない。
    replay.parts = {k:replay.parts[k] for k in OUTER}
    peaks = {}
    for i,(key,index) in enumerate(dress_maps.slots(replay.parts,OUTER).items()):
        peak = max(rows[key],key=lambda r:r["maximum"])
        f = peak["frame"]
        p = replay.parts[key]
        tri = p.T[p.mat==index]
        posed = replay.vertices(f)[key]
        values = dress_maps.stretches(p.V[tri],posed[tri])[:,1]
        j = int(np.nanargmax(values))
        if abs(peak["maximum"]-values[j])>.002 or len(tri)!=peak["faces"]+peak["skipped"]:
            raise ValueError(f"{key} のGLBと撮影時の伸びが一致しません")
        uv = p.uv[tri]
        x,y = 28+632*(i%2),132+262*(i//2)
        points = uv*[600,182]+[x,y+46]
        d.text((x,y),key,font=body,fill="#fff3dc")
        d.text((x+600,y+5),f"{f:02} コマ   /   最大 {values[j]:.3f} 倍",
               anchor="rt",font=small,fill="#d9e8f5")
        bands = np.searchsorted([1.02,1.10,1.25,1.50,2.00],values)
        for k in np.argsort(values):
            if np.isfinite(values[k]):
                d.polygon(points[k].ravel().tolist(),fill=colors[bands[k]])
        cx,cy = points[j].mean(axis=0)
        d.ellipse((cx-10,cy-10,cx+10,cy+10),outline="white",width=2)
        peaks[key] = dict(frame=f,engine_face=peak["max_face"],uv=uv[j].mean(axis=0).tolist(),
                          engine=peak["maximum"],replay=float(values[j]))
    d.text((28,1172),"各部品のUVを同じ枠に拡大。倍率は静止時の長さを1として計算。コマ番号は0から。",font=small,fill="#cad9ea")
    canvas.save(folder/"strain.png")
    save(folder/"peaks.json",peaks)


def outer_contacts(audit):
    """対象の部品と接する可視候補。裏面や装飾との接触も含む。"""
    pairs = [r for r in audit["visible_pairs"] if set(r["parts"]).intersection(OUTER)]
    return dict(frames=sorted({f for r in pairs for f in r["frames"]}),
                count=sum(r["count"] for r in pairs),pairs=pairs)


def contact_sheet(folder,audit):
    """部品の組ごとに最も深いコマを、試写から金糸の列だけ切り出して並べる。"""
    import subprocess
    from .video import ffmpeg,font
    report = outer_contacts(audit)
    save(folder/"contacts.json",report)
    pairs = report["pairs"]
    if not pairs:
        return
    w,h = SIZE
    cmd = [ffmpeg(),"-v","error","-xerror","-i",str(folder/"walk.mp4"),
           "-vf",f"crop={w}:{h}:{w}:0","-pix_fmt","rgb24","-f","rawvideo","-"]
    frames = np.frombuffer(subprocess.check_output(cmd),np.uint8).reshape(audit["frames"],h,w,3)
    n = min(3,len(pairs))
    canvas = Image.new("RGB",(w*n,(h+84)*((len(pairs)+n-1)//n)),"#111925")
    d = ImageDraw.Draw(canvas)
    label = font(20)
    for i,r in enumerate(pairs):
        x,y = i%n*w,i//n*(h+84)
        f = r["peak_frame"]
        canvas.paste(Image.fromarray(frames[f]),(x,y))
        d.text((x+16,y+h+10)," × ".join(r["parts"]),font=label,fill="white")
        text = f'{f:02} コマ   /   交差候補   最大 {r["peak_mm"]:.2f} mm'
        d.text((x+16,y+h+43),text,font=label,fill="#f3c663")
    canvas.save(folder/"contacts.png")


def run(dest,fit=False):
    from ..stage import Stage
    from . import rain_check
    out = Path(dest)
    out.mkdir()
    data = design()
    print("人物",flush=True)
    stage = Stage(data,LIDA,detail="元")
    print("歩行",flush=True)
    plan = stage.plan(data["movie"]["shots"],FPS,SIZE)
    frames = Frames(stage,plan)
    if fit:
        from ..shade import dress_fit
        print("歩行に合わせて衣装を補正",flush=True)
        changes,report = dress_fit.prepare(frames)
        stage.base.parts.update(changes)
        frames = Frames(stage,plan)
        save(out/"fit.json",report)
    print("出力",plan.F,flush=True)
    original = out/"original.glb"
    write_glb(frames,original)
    versions(original,out)
    print("伸び",flush=True)
    save(out/"strain.json",dress_maps.sample(frames,OUTER))
    strain_sheet(out)
    render(stage,plan,out)
    print("余白",flush=True)
    save(out/"margins.json",margins(frames))
    print("交差",flush=True)
    audit = rain_check.inspect(stage,plan)
    save(out/"cloth.json",audit)
    contact_sheet(out,audit)
    print("完了",flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest",type=Path)
    parser.add_argument("--fit",action="store_true",help="リダの歩行に合わせて試写用の衣装を補正")
    run(**vars(parser.parse_args()))
