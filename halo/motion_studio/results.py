# Copyright (c) 2026 Lida
"""同じ秒の姿勢を比べる。時刻・測定範囲が異なる場合は同じ試験として扱わない。"""
import math
from pathlib import Path
from .design import DEFAULTS,read


def load(folder):
    r = read(Path(folder)/"result.json")
    if r.get("studio") != 1 or r.get("frames",0) < 1 or len(r.get("timeline",[])) != r["frames"]:
        raise ValueError("Motion Studio の完了した結果フォルダを指定してください")
    return r


def names(r):
    return [shot.get("name",f"s{i+1:02}") for i,shot in enumerate(r["plan"]["shots"])]


def trajectories(x,y):
    from ..creature.human import CORE,LIMB
    from ..core.coords import m_to_mm
    peaks,missing = {},[]
    keys = ["com_m",*CORE]+[k+"."+sd for sd in "LR" for k in LIMB]
    for key in keys:
        distances = [m_to_mm(math.dist(i[key],j[key])) for i,j in zip(x["timeline"],y["timeline"])
                     if key in i and key in j]
        if len(distances)!=x["frames"]:
            missing.append(key)
            continue
        f = max(range(len(distances)),key=distances.__getitem__)
        peaks[key] = dict(mm=round(distances[f],3),frame=f,
                          rms_mm=round(math.sqrt(math.fsum(v*v for v in distances)/len(distances)),3))
    return peaks,missing


def compare(a,b):
    x,y = load(a),load(b)
    metrics = {}
    same = x["fps"]==y["fps"] and x["cuts"]==y["cuts"] and x["frames"]==y["frames"]
    aligned = same and names(x)==names(y)
    notes = []
    if not same:
        notes.append("fps またはカット長が違うため同期しません")
    elif not aligned:
        notes.append("カット名または順序が違うため同期しません")
    if x["project"]!=y["project"]:
        notes.append("別作品間の世界位置差です。体格や初期配置の影響を含みます")
    for k in sorted(x["metrics"].keys() | y["metrics"].keys()):
        l,r = x["metrics"].get(k),y["metrics"].get(k)
        reason = None
        if l is None or r is None:
            reason = "未測定"
        elif not aligned:
            reason = "時間軸またはカットが異なる"
        elif k.startswith("sole_") and x.get("sole_method")!=y.get("sole_method"):
            reason = "足の計測法が異なる"
        elif k in ("notices","muscle_peak") and x.get("muscle",{}).get("mass_kg")!=y.get("muscle",{}).get("mass_kg"):
            reason = "体重条件が異なる"
        elif k in ("notices","muscle_peak","grip_peak_N") and (
                bool(x.get("muscle",{}).get("payload"))!=bool(y.get("muscle",{}).get("payload"))):
            reason = "道具荷重の計算条件が異なる"
        metrics[k] = dict(A=l,B=r,change=None if reason else round(r-l,6),reason=reason)
    peaks,missing = trajectories(x,y) if aligned else ({},[])
    if missing:
        notes.append("一部に記録がない関節・重心は除外")
    return dict(A=str(a),B=str(b),same_clock=same,aligned=aligned,same_project=x["project"]==y["project"],
                different_inputs=[k for k in sorted(x["plan"].keys()|y["plan"].keys())
                                  if x["plan"].get(k,DEFAULTS.get(k))!=y["plan"].get(k,DEFAULTS.get(k))],
                metrics=metrics,peak_distance=peaks,missing=missing,quality="未確認",
                note="差はB−A。"+"。".join(notes+["採否は映像で確認。"]))
