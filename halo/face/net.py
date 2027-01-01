# Copyright (c) 2026 Lida
"""アニメ顔の目印 28 点（あれば使う）。
重みは hysts/anime-face-detector（MIT）の mmpose_anime-face_hrnetv2.pth。このエンジンは配らない。python -m halo models get animeface で本人が取得する（以前からの ~/.cache/torch/hub/checkpoints も見る）。
PC に無いときは landmarks28() が None を返す。look.read() は、位置（seed）が渡されていなければ、理由を書いて止まる。mmpose は使わず、同じ形の網を torch だけで組む。
並び：0-4 輪郭（2 があご先）、5-7・8-10 眉、11-16・17-22 目、23 鼻、24-27 口（絵の左から）"""
import os
from pathlib import Path
import numpy as np
NAME = "mmpose_anime-face_hrnetv2.pth"


def weights():
    from ..ai import store
    d = store.find("animeface")
    for p in (os.environ.get("HALO_FACE_NET"), d and d / NAME):
        if p and Path(p).is_file(): return Path(p)


def build():
    import torch; from torch import nn; import torch.nn.functional as F
    cv = lambda i, o, k=3, s=1: nn.Conv2d(i, o, k, s, k // 2, bias=False)
    class Block(nn.Module):
        def __init__(s, i, c, neck):
            super().__init__(); o = c * 4 if neck else c; s.neck = neck; s.conv1, s.bn1 = cv(i, c, 1 if neck else 3), nn.BatchNorm2d(c); s.conv2, s.bn2 = cv(c, c), nn.BatchNorm2d(c)
            if neck: s.conv3, s.bn3 = cv(c, o, 1), nn.BatchNorm2d(o)
            s.downsample = nn.Sequential(cv(i, o, 1), nn.BatchNorm2d(o)) if i != o else None
        def forward(s, x):
            y = s.bn2(s.conv2(F.relu(s.bn1(s.conv1(x))))); y = s.bn3(s.conv3(F.relu(y))) if s.neck else y; return F.relu(y + (x if s.downsample is None else s.downsample(x)))
    class Mod(nn.Module):
        def __init__(s, C):
            super().__init__(); n = len(C); s.branches = nn.ModuleList(nn.Sequential(*[Block(c, c, False) for _ in range(4)]) for c in C); s.fuse_layers = nn.ModuleList()
            for i in range(n):
                r = nn.ModuleList()
                for j in range(n):
                    if j == i: r.append(nn.Identity())
                    elif j > i: r.append(nn.Sequential(cv(C[j], C[i], 1), nn.BatchNorm2d(C[i]), nn.Upsample(scale_factor=2 ** (j - i))))
                    else: r.append(nn.Sequential(*[nn.Sequential(cv(C[j], C[i] if k == i - j - 1 else C[j], 3, 2), nn.BatchNorm2d(C[i] if k == i - j - 1 else C[j]), *([] if k == i - j - 1 else [nn.ReLU()])) for k in range(i - j)]))
                s.fuse_layers.append(r)
        def forward(s, X): X = [b(x) for b, x in zip(s.branches, X)]; return [F.relu(sum(f(x) for f, x in zip(r, X))) for r in s.fuse_layers]
    class Net(nn.Module):
        def __init__(s):
            super().__init__(); C = [18, 36, 72, 144]; cr = lambda i, o, st: nn.Sequential(cv(i, o, 3, st), nn.BatchNorm2d(o), nn.ReLU()); b = s.backbone = nn.Module(); b.conv1, b.bn1, b.conv2, b.bn2 = cv(3, 64, 3, 2), nn.BatchNorm2d(64), cv(64, 64, 3, 2), nn.BatchNorm2d(64); b.layer1 = nn.Sequential(Block(64, 64, True), *[Block(256, 64, True) for _ in range(3)])
            b.transition1 = nn.ModuleList([cr(256, 18, 1), nn.Sequential(cr(256, 36, 2))]); b.stage2 = nn.Sequential(Mod(C[:2])); b.transition2 = nn.ModuleList([nn.Identity(), nn.Identity(), nn.Sequential(cr(36, 72, 2))]); b.stage3 = nn.Sequential(*[Mod(C[:3]) for _ in range(4)]); b.transition3 = nn.ModuleList([nn.Identity()] * 3 + [nn.Sequential(cr(72, 144, 2))]); b.stage4 = nn.Sequential(*[Mod(C) for _ in range(3)])
            s.keypoint_head = nn.Module(); s.keypoint_head.final_layer = nn.Sequential(nn.Conv2d(270, 270, 1), nn.BatchNorm2d(270), nn.ReLU(), nn.Conv2d(270, 28, 1))
        def forward(s, x):
            b = s.backbone; x = F.relu(b.bn2(b.conv2(F.relu(b.bn1(b.conv1(x)))))); x = b.layer1(x); X = b.stage2([b.transition1[0](x), b.transition1[1](x)]); X = b.stage3(X + [b.transition2[2](X[-1])]); X = b.stage4(X + [b.transition3[3](X[-1])]); return s.keypoint_head.final_layer(torch.cat([X[0]] + [F.interpolate(q, X[0].shape[2:], mode="bilinear", align_corners=False) for q in X[1:]], 1))
    n = Net(); c = torch.load(weights(), map_location="cpu", weights_only=True)["state_dict"]; n.load_state_dict(c, strict=True); return n.eval().to("cuda" if torch.cuda.is_available() else "cpu")


_net = None
def ready():
    """目印モデルを使えるか（重みと torch の両方があるか）"""
    import importlib.util
    return weights() is not None and importlib.util.find_spec("torch") is not None


def landmarks28(rgb, boxes):
    """rgb (h,w,3) uint8、boxes = 顔の四角 (x0,y0,x1,y1) の並び。戻り値 (n,28,3)：x, y, 確かさ"""
    global _net
    if weights() is None: return None
    try: import torch
    except ImportError: return None
    import cv2
    if _net is None: _net = build()
    X, MM = [], []
    for box in boxes:
        c = np.array([box[0] + box[2], box[1] + box[3]]) / 2; s = max(box[2] - box[0], box[3] - box[1]) * 1.25; M = np.array([[256 / s, 0, 128 - c[0] * 256 / s], [0, 256 / s, 128 - c[1] * 256 / s]]); im = cv2.warpAffine(rgb, M, (256, 256), flags=cv2.INTER_AREA if s > 256 else cv2.INTER_LINEAR, borderValue=(255, 255, 255)); X.append(((im / 255. - [.485, .456, .406]) / [.229, .224, .225]).transpose(2, 0, 1)); MM.append(M)
    X = torch.tensor(np.array(X), dtype=torch.float32)
    dev = next(_net.parameters()).device
    with torch.no_grad(): h = torch.cat([_net(X[i:i + 16].to(dev)).cpu() for i in range(0, len(X), 16)]).numpy()
    out = np.empty((len(boxes), 28, 3))
    for a, M in enumerate(MM):
        for k, m in enumerate(h[a]):
            j, i = np.unravel_index(m.argmax(), m.shape); w = np.maximum(m[max(j - 2, 0):j + 3, max(i - 2, 0):i + 3], 0); yy, xx = np.mgrid[max(j - 2, 0):max(j - 2, 0) + w.shape[0], max(i - 2, 0):max(i - 2, 0) + w.shape[1]]; t = w.sum() + 1e-9; out[a, k] = ((xx * w).sum() / t * 4 + 2 - M[0, 2]) / M[0, 0], ((yy * w).sum() / t * 4 + 2 - M[1, 2]) / M[1, 1], m.max()
    return out
