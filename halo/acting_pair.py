# Copyright (c) 2026 Lida
"""MP11。カメラ・作業・尺を合わせ、左右を抽選した比較動画と回答用HTMLを作る。"""
import argparse
import json
from pathlib import Path
import random

import numpy as np

from .core.glb import Glb
from .film import video
from .performance import write
from .performance_review import read_transform


def sample(folder):
    r=json.loads((folder/"review.json").read_bytes())
    p=json.loads((folder/"performance.json").read_bytes())
    if not r["output_ok"] or not p["ok"] or "intent" not in p:
        raise ValueError("出力照合と演技の拘束検査を通った2案が必要です")
    g=p["grasp"]
    info=p["intent"]
    scene=Glb(folder/"scene.glb")
    index,=[i for i,n in enumerate(scene.j["nodes"]) if "camera" in n]
    lens=scene.j["cameras"][scene.j["nodes"][index]["camera"]]
    times=np.arange(r["frames"])/r["fps"]
    tracks=read_transform(scene,index,times)
    anchors=[g["frames"][info["fixed"][k]]["object_m"] for k in ("触れる","置く")]
    identity=(r["frames"],r["fps"],r["size"],lens,info["fixed"],g["side"],g["object"],anchors)
    return identity,tracks,dict(狙い=info["request"]["狙い"],決め=info["key_frame"],
                               注目先=info["target"],全編の可視率判定=r["visibility"]["result"])


def combine(folders,out,seed=None):
    order=list(folders)
    random.Random(seed).shuffle(order)
    (a,x,left),(b,y,right)=map(sample,order)
    if a!=b or not all(np.allclose(i,j,atol=1e-6,rtol=0) for i,j in zip(x,y)):
        raise ValueError("カメラ、尺、作業の時刻、道具の始点と終点をそろえてください")
    count,fps,size=a[:3]
    render_pair(order,out,count,fps,size)
    key=dict(A=left,B=right,fps=fps,frames=count)
    write(out/"key.json",key)
    page=Path(__file__).with_suffix(".html.in").read_text("utf8")
    data=json.dumps(key,ensure_ascii=False,allow_nan=False).replace("<",r"\u003c")
    (out/"index.html").write_text(page.replace("__KEY__",data),"utf8")
    return key


def render_pair(order,out,count,fps,size):
    import cv2
    out.mkdir(parents=True,exist_ok=True)
    captures=[cv2.VideoCapture(str(p/"preview.mp4")) for p in order]
    def pairs():
        for _ in range(count):
            images=[c.read()[1] for c in captures]
            if any(im is None or list(im.shape[1::-1])!=size for im in images):
                raise ValueError("動画の大きさまたは長さが一致しません")
            yield np.hstack(images)[:,:,::-1]
        if any(c.read()[0] for c in captures):
            raise ValueError("動画が検査した尺より長くなっています")
    try:
        if any(not c.isOpened() or abs(c.get(cv2.CAP_PROP_FPS)-fps)>.001 for c in captures):
            raise ValueError("動画を読めないか、fpsが一致しません")
        video.write(out/"pair.mp4",pairs(),fps)
    finally:
        for c in captures:
            c.release()


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folders",type=Path,nargs=2)
    ap.add_argument("out",type=Path)
    ap.add_argument("--seed",type=int)
    args=ap.parse_args()
    combine(args.folders,args.out,args.seed)
