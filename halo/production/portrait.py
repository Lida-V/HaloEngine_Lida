"""AP08。見本と同じ画角で目の形と頭の動きを読む。入力は動画の画素だけ。"""
from pathlib import Path

import numpy as np
from ..core.replay import Replay
from ..face import net
from . import visual


def regions(folder,record):
    replay = Replay(Path(folder)/"motion.glb")
    return [visual.region(replay,f,record) for f in range(record["frames"])]


def features(p,ref,scale):
    if p.shape!=(28,3) or not np.isfinite(p).all():
        raise ValueError("顔の目印が不正です")
    left,right = p[11:17],p[17:23]
    eyes = np.array([left.mean(0),right.mean(0)])
    mid = eyes[:,:2].mean(0)
    axis = eyes[1,:2]-eyes[0,:2]
    gap = float(np.linalg.norm(axis))
    nose = p[23]
    width = np.mean([np.ptp(group[:,:2]@axis) for group in (left,right)])/max(1.,gap)
    confidence = float(min(eyes[0,2],eyes[1,2],nose[2]))
    offset = float((nose[:2]-mid)@axis/max(1.,gap**2))
    return dict(gap=round(gap,4),width=round(float(width),4),confidence=round(confidence,4),
                offset=round(offset,5),x=round(float(mid[0]),4),y=round(float(mid[1]),4),
                drift=round(float(np.linalg.norm(mid-ref.mean(0))/scale),4))


def read(path,record,boxes):
    import cv2
    if not net.weights():
        raise ValueError("アニメ顔の目印モデルがありません")
    w,h = record["camera"]["size"]
    cap = cv2.VideoCapture(str(path))
    rows = []
    try:
        if not cap.isOpened() or not abs(cap.get(cv2.CAP_PROP_FPS)-record["fps"])<.001:
            raise ValueError("見本動画と試写のfpsを合わせてください")
        for f,(ref,scale,box) in enumerate(boxes):
            ok,bgr = cap.read()
            if not ok or bgr.shape[:2]!=(h,w):
                raise ValueError(f"動画の{f}コマを同じ解像度で読めません")
            points = net.landmarks28(bgr[:,:,::-1].copy(),[box])
            if points is None:
                raise ValueError("顔の画像評価にはTorchとanimefaceが必要です")
            rows.append(features(points[0],ref,scale))
        if cap.read()[0] or len(rows)!=record["frames"]:
            raise ValueError("見本と試写のコマ数が違います")
    except cv2.error as exc:
        raise ValueError("顔の推定または動画の読み込みに失敗しました") from exc
    finally:
        cap.release()
    return rows
