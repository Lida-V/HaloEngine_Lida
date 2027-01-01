"""全身の画面占有率を全コマで測る。画面の外も残る再読込頂点と動画の両方を使う。"""
from pathlib import Path
import subprocess

import numpy as np

from ..core.replay import Replay
from ..film import video, camera


def picture_check(path, frames):
    # 低解像度の輝度を順に読み、空白や欠落を投影の成功と区別する。
    exe = video.ffmpeg()
    args = [str(exe),"-v","error","-nostdin","-i",str(path),"-an","-vf","scale=96:64",
            "-vsync","0","-pix_fmt","gray","-f","rawvideo","-"]
    empty = []
    n = 0
    with subprocess.Popen(args,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL) as proc:
        while chunk := proc.stdout.read(96*64):
            if len(chunk)!=96*64 or np.ptp(np.frombuffer(chunk,np.uint8))<4:
                empty.append(n)
            n += 1
        failed = proc.wait()!=0
    return dict(decoded=n,blank=empty,ok=not failed and not empty and n==frames)


def occupancy(points,view,fov,aspect):
    lens = 13.5/np.tan(np.deg2rad(fov)*.5)
    if not np.isfinite(points).all() or not len(points):
        raise ValueError("投影する頂点が空か非有限値です")
    view = np.asarray(view)
    if np.any(points @ view[2,:3] + view[2,3] >= 0):
        raise ValueError("カメラ後方に人物の頂点があります")
    xy = camera.project(view,lens,aspect,points)
    low,high = xy.min(0),xy.max(0)
    if not np.isfinite(xy).all():
        raise ValueError("投影に失敗しました")
    return float(max((.5-low).max(),(high-.5).max())*2)


def inspect(studio,record,*,mesh=None):
    path = Path(studio)
    camera_data = record["camera"]
    size = camera_data["size"]
    n = record["frames"]
    pixels = picture_check(path/"preview.mp4",n)
    glb = record["glb"]["main"]
    if not glb.get("ground") or glb["result"]!="合格" or any(s.get("foreshorten") for s in record["plan"]["shots"]):
        raise ValueError("カメラと同じ座標の人物GLBが必要です")
    mesh = mesh if mesh is not None else Replay(path/"motion.glb")
    if mesh.frames!=n or len(camera_data["views"])!=n:
        raise ValueError("カメラとGLBのコマ数が一致しません")
    values = []
    for f,(view,fov) in enumerate(camera_data["views"]):
        points = np.concatenate(list(mesh.vertices(f).values()))
        values.append(occupancy(points,view,fov,size[0]/size[1]))
    # 画面中央から最遠の頂点までの距離。1を超えると画面外。縦横の厳しい側を使う。
    cuts = []
    for start,count in record["cuts"]:
        samples = values[start:start+count]
        peak = max(samples)
        cuts.append(dict(first=start,peak=round(peak,6),frame=start+samples.index(peak),
                         factor=round(.84/peak,6) if peak>0 and not .78<=peak<=.90 else 1.))
    return dict(cuts=cuts,pixels=pixels,outside=[i for i,v in enumerate(values) if v>1],
                loss=round(sum(abs(c["peak"]-.84) for c in cuts),6))


def evaluate(studio,record):
    try:
        return inspect(studio,record)
    except (ValueError,RuntimeError,IndexError,KeyError,OSError,ImportError,ArithmeticError) as exc:
        return dict(error=str(exc))


def warnings(result):
    if "error" in result:
        return ["全身の構図を測定できません "+result["error"]]
    issues = []
    if not result["pixels"]["ok"]:
        issues.append("試写動画の読み戻しに失敗、空白またはコマ数不一致")
    if result["outside"]:
        issues.append("人物が画面から外れる候補 "+str(len(result["outside"]))+" コマ")
    return issues
